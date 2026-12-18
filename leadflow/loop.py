"""Production loop: weekly routing under a rule that is refitted on a schedule, and the labels the
rule can see at each refit."""
from __future__ import annotations

from collections.abc import Callable
from datetime import date

import numpy as np
import pandas as pd

from .policies import ScorePolicy
from .types import ProductionLog, ProductionState, RawTables, RoutingPolicy, Selection
from .uplift import t_learner
from .world import HORIZON, World

MakePolicy = Callable[[ProductionLog, ProductionState], RoutingPolicy]


def retrain_schedule(start: date, end: date, every: str) -> list[date]:
    """Refit dates: `start`, then the first day of each quarter ("Q") or month ("M") up to `end`."""
    if every == "never":
        return [start]
    months = {"Q": (1, 4, 7, 10), "M": tuple(range(1, 13))}[every]
    dates = [date(y, m, 1) for y in range(start.year, end.year + 1) for m in months]
    return [start] + [d for d in dates if start < d <= end]


class _Retraining:
    """Routes with the current rule and asks for a new one at each scheduled date."""

    name = "retraining"

    def __init__(self, make_policy: MakePolicy, schedule: list[date], log: ProductionLog):
        self.make_policy, self.pending, self.log = make_policy, sorted(schedule), log
        self.inner: RoutingPolicy | None = None

    def select(self, state: ProductionState, eligible: pd.DataFrame, k: int, rng: np.random.Generator) -> Selection:
        due = False
        while self.pending and self.pending[0] <= state.week:
            self.pending.pop(0)
            due = True
        if self.inner is None or due:
            self.log.observed = state.observed
            self.log.retrain_dates.append(state.week)
            self.inner = self.make_policy(self.log, state)
        sel = self.inner.select(state, eligible, k, rng)
        scores = getattr(self.inner, "last_scores", None)
        if scores is not None:
            self.log.scores[state.week] = scores
        return sel


def run_production(world: World, make_policy: MakePolicy, retrain_every: str = "Q",
                   start: date = date(2024, 1, 1), end: date = date(2025, 12, 31),
                   tail_weeks: int = HORIZON) -> ProductionLog:
    """Run the world with the legacy rule before `start` and, from `start` to `end`, a rule rebuilt by
    `make_policy(log_so_far, state)` on each date of the schedule."""
    log = ProductionLog(start=start, end=end)
    rule = _Retraining(make_policy, retrain_schedule(start, end, retrain_every), log)
    run = world.run(rule, start, end, tail_weeks=tail_weeks, recorder=log.record)
    log.run, log.observed = run, run.observed
    return log


def decision_outcomes(raw: RawTables, rows: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Outcomes of decisions `rows` (account_id, week) as the observed tables show them on `as_of`.

    - `opp90`: an opportunity created within 90 days of the decision Monday;
    - `won180`, `arr180`: won, and its ARR, for opportunities created on or after the decision Monday
      and closed within 180 days of it;
    - `matured90`, `matured180`: whether `as_of` is late enough for the label to be final.
    """
    week = pd.to_datetime(rows.week).to_numpy()
    r = pd.DataFrame({"row": np.arange(len(rows)), "account_id": rows.account_id.to_numpy(), "week": week})
    o = raw.opportunities[["account_id", "created_date", "close_date", "is_closed", "is_won", "amount"]]
    m = r.merge(o, on="account_id", how="inner")
    dc = (m.created_date - m.week).dt.days
    dz = (m.close_date - m.week).dt.days
    after = dc >= 0
    won = after & m.is_closed & m.is_won.fillna(False).astype(bool) & (dz <= 180)
    agg = pd.DataFrame({"row": m.row, "opp90": (after & (dc < 91)).astype(int), "won180": won.astype(int),
                        "arr180": np.where(won, m.amount, 0.0)}).groupby("row")
    lab = pd.DataFrame({"opp90": agg.opp90.max(), "won180": agg.won180.max(), "arr180": agg.arr180.sum()})
    lab = lab.reindex(np.arange(len(rows)), fill_value=0)
    out = rows.reset_index(drop=True).copy()
    out["opp90"] = lab.opp90.astype(int).to_numpy()
    out["won180"] = lab.won180.astype(int).to_numpy()
    out["arr180"] = lab.arr180.astype(float).to_numpy()
    age = (pd.Timestamp(as_of) - pd.to_datetime(out.week)).dt.days
    out["matured90"] = (age > 90).to_numpy()
    out["matured180"] = (age > 180).to_numpy()
    return out


def log_rows(log: ProductionLog, as_of: date, weeks: list[date] | None = None) -> pd.DataFrame:
    """Account-weeks the rule saw, with the arm, as of `as_of`.

    `t` is 1 for accounts called or explored that week and 0 for every other eligible account
    (holdout or not picked); `holdout` flags the randomized controls.
    """
    frames = []
    for w in (log.weeks() if weeks is None else weeks):
        if w >= as_of:
            continue
        el, sel = log.features[w], log.selections[w]
        ids = el.account_id.to_numpy()
        f = el.copy()
        f.insert(0, "week", pd.Timestamp(w))
        f["t"] = np.isin(ids, list(sel.called) + list(sel.explore)).astype(int)
        f["holdout"] = np.isin(ids, list(sel.holdout)).astype(int)
        frames.append(f)
    if not frames:
        return pd.DataFrame()
    rows = pd.concat(frames, ignore_index=True)
    raw = log.observed()
    if raw is None:
        raise RuntimeError("the log has no observed tables yet")
    return decision_outcomes(raw, rows, as_of)


def uplift_rule(featurize: Callable[[pd.DataFrame], pd.DataFrame], explore: float, holdout: float = 0.10,
                seed: int = 0, outcome: str = "arr180", min_arm: int = 200, n_jobs: int = 4) -> MakePolicy:
    """Route by a T-learner CATE on `outcome`, refitted only on matured data the production rule
    generated. The first fit, before any production label matures, uses the legacy period. A refit
    with fewer than `min_arm` matured rows in either arm keeps the current rule."""
    current: dict[str, RoutingPolicy] = {}
    mature = "matured180" if outcome in ("arr180", "won180") else "matured90"

    def make_policy(log: ProductionLog, state: ProductionState) -> RoutingPolicy:
        as_of = state.week
        rows = log_rows(log, as_of, log.weeks("production"))
        rows = rows[rows[mature]] if len(rows) else rows
        enough = len(rows) and rows.t.sum() >= min_arm and (1 - rows.t).sum() >= min_arm
        if enough:
            note = f"fit on {len(rows)} production rows ({int(rows.t.sum())} treated)"
        elif "rule" not in current:
            rows = log_rows(log, as_of, log.weeks("legacy"))
            rows = rows[rows[mature]]
            note = f"fit on {len(rows)} legacy rows ({int(rows.t.sum())} treated)"
        else:
            log.models[as_of] = "kept"
            return current["rule"]
        fit = t_learner(featurize(rows), rows[outcome], rows.t, seed=seed + 7 * len(log.retrain_dates), n_jobs=n_jobs)
        rule = ScorePolicy(scorer=fit.cate, featurize=lambda st, el: featurize(el), holdout=holdout,
                           explore=explore, name="uplift_t")
        current["rule"] = rule
        log.models[as_of] = note
        return rule

    return make_policy

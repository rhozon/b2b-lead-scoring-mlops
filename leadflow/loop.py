"""Production loop: weekly routing under a rule that is refitted on a schedule, and the labels the
rule can see at each refit."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from .policies import ScorePolicy
from .types import Est, ProductionLog, ProductionState, RawTables, RoutingPolicy, Selection
from .uplift import CATE_PARAMS, qini, t_learner
from .world import HORIZON, World

MakePolicy = Callable[[ProductionLog, ProductionState], RoutingPolicy]
Controls = Literal["all", "holdout", "explored_vs_holdout"]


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
        prop = getattr(self.inner, "last_propensity", None)
        if prop is not None:
            self.log.propensity[state.week] = prop
        top = getattr(self.inner, "last_top_chance", None)
        if top is not None:
            self.log.top_chance[state.week] = top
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
    (holdout or not picked); `explored` flags the accounts drawn at random from outside the top
    list; `holdout` flags the randomized controls drawn from the top list; `e` is the account's known
    chance of being called that week (missing for weeks of a rule that randomizes nothing);
    `in_top` flags the top list (called from it or held out of it) and `pi` is the account's chance of
    being put on it.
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
        f["explored"] = np.isin(ids, list(sel.explore)).astype(int)
        f["holdout"] = np.isin(ids, list(sel.holdout)).astype(int)
        f["e"] = log.propensity[w].reindex(ids).to_numpy(dtype=float) if w in log.propensity else np.nan
        f["in_top"] = np.isin(ids, list(sel.called) + list(sel.holdout)).astype(int)
        f["pi"] = log.top_chance[w].reindex(ids).to_numpy(dtype=float) if w in log.top_chance else np.nan
        frames.append(f)
    if not frames:
        return pd.DataFrame()
    rows = pd.concat(frames, ignore_index=True)
    raw = log.observed()
    if raw is None:
        raise RuntimeError("the log has no observed tables yet")
    return decision_outcomes(raw, rows, as_of)


def choose_controls(rows: pd.DataFrame, controls: Controls) -> pd.DataFrame:
    """Production rows an uplift model learns from:
    - `all`: called or explored accounts against every other eligible account (some of which the
      rule calls in later weeks, inside their outcome window);
    - `holdout`: the same treated accounts against the holdout only (drawn at random from the top
      list and locked out of calls for 26 weeks);
    - `explored_vs_holdout`: explored accounts (drawn at random from outside the top list) against
      the holdout; the two arms come from disjoint groups of accounts."""
    if controls == "all" or not len(rows):
        return rows
    if controls == "holdout":
        return rows[(rows.t == 1) | (rows.holdout == 1)]
    out = rows[(rows.explored == 1) | (rows.holdout == 1)].copy()
    out["t"] = out.explored
    return out


def _cate_rows(log: ProductionLog, as_of: date, mature: str, min_arm: int,
               current: dict[str, RoutingPolicy], controls: Controls = "all") -> tuple[pd.DataFrame | None, str]:
    """Rows to fit an uplift model on at `as_of`: matured production rows (see `choose_controls`)
    when both arms have at least `min_arm`; otherwise, for the first fit only, the matured legacy
    rows; otherwise None (keep the current rule)."""
    rows = log_rows(log, as_of, log.weeks("production"))
    rows = choose_controls(rows[rows[mature]], controls) if len(rows) else rows
    if len(rows) and rows.t.sum() >= min_arm and (1 - rows.t).sum() >= min_arm:
        return rows, f"fit on {len(rows)} production rows ({int(rows.t.sum())} treated, controls: {controls})"
    if "rule" not in current:
        rows = log_rows(log, as_of, log.weeks("legacy"))
        rows = rows[rows[mature]]
        return rows, f"fit on {len(rows)} legacy rows ({int(rows.t.sum())} treated)"
    return None, "kept"


def uplift_rule(featurize: Callable[[pd.DataFrame], pd.DataFrame], explore: float, holdout: float = 0.10,
                seed: int = 0, outcome: str = "arr180", min_arm: int = 200, n_jobs: int = 4,
                controls: Controls = "all") -> MakePolicy:
    """Route by a T-learner CATE on `outcome`, refitted only on matured data the production rule
    generated (`controls` picks which accounts it learns from, see `choose_controls`). The first fit,
    before any production label matures, uses the legacy period. A refit with fewer than `min_arm`
    matured rows in either arm keeps the current rule."""
    current: dict[str, RoutingPolicy] = {}
    mature = "matured180" if outcome in ("arr180", "won180") else "matured90"

    def make_policy(log: ProductionLog, state: ProductionState) -> RoutingPolicy:
        rows, note = _cate_rows(log, state.week, mature, min_arm, current, controls)
        log.models[state.week] = note
        if rows is None:
            return current["rule"]
        fit = t_learner(featurize(rows), rows[outcome], rows.t, seed=seed + 7 * len(log.retrain_dates), n_jobs=n_jobs)
        rule = ScorePolicy(scorer=fit.cate, featurize=lambda st, el: featurize(el), holdout=holdout,
                           explore=explore, name="uplift_t")
        current["rule"] = rule
        return rule

    return make_policy


def value_uplift_rule(featurize: Callable[[pd.DataFrame], pd.DataFrame], explore: float, holdout: float = 0.10,
                      seed: int = 0, min_arm: int = 200, n_jobs: int = 4) -> MakePolicy:
    """Route by the uplift in the chance of a win within 180 days (T-learner) times the expected ARR
    of a win (lognormal value model on company size and sector), refitted like `uplift_rule`."""
    from .accounts import value_model

    current: dict[str, RoutingPolicy] = {}

    def make_policy(log: ProductionLog, state: ProductionState) -> RoutingPolicy:
        rows, note = _cate_rows(log, state.week, "matured180", min_arm, current)
        log.models[state.week] = note
        if rows is None:
            return current["rule"]
        X = featurize(rows)
        fit = t_learner(X, rows.won180, rows.t, seed=seed + 7 * len(log.retrain_dates), n_jobs=n_jobs)
        vm = value_model(X, rows.won180, rows.arr180.where(rows.won180 > 0))

        def score(Z: pd.DataFrame) -> pd.Series:
            return fit.cate(Z) * vm.arr_if_won(Z)

        rule = ScorePolicy(scorer=score, featurize=lambda st, el: featurize(el), holdout=holdout, explore=explore,
                           name="value_uplift")
        current["rule"] = rule
        return rule

    return make_policy


def propensity_rule(featurize: Callable[[pd.DataFrame], pd.DataFrame], explore: float, holdout: float = 0.10,
                    seed: int = 0, n_jobs: int = 4, window_weeks: int = 104) -> MakePolicy:
    """Route by the chance of an opportunity within 90 days (LightGBM on the account's engagement,
    size and sector, S2), refitted on the matured rows of the last `window_weeks` weeks."""
    from .scoring import fit_lgbm

    def make_policy(log: ProductionLog, state: ProductionState) -> RoutingPolicy:
        as_of = state.week
        rows = log_rows(log, as_of, [w for w in log.weeks() if w >= as_of - timedelta(weeks=window_weeks)])
        rows = rows[rows.matured90]
        fit = fit_lgbm(featurize(rows), rows.opp90, seed=seed + 7 * len(log.retrain_dates), n_jobs=n_jobs)
        log.models[as_of] = f"fit on {len(rows)} rows"
        return ScorePolicy(scorer=fit.predict, featurize=lambda st, el: featurize(el), holdout=holdout,
                           explore=explore, name="propensity")

    return make_policy


def static_rule(scorer: Callable[[pd.DataFrame], pd.Series],
                featurize: Callable[[ProductionState, pd.DataFrame], pd.DataFrame], explore: float,
                holdout: float = 0.10, name: str = "score", top_is_random: bool = False) -> MakePolicy:
    """A score rule that is never refitted (points, or a random score)."""
    rule = ScorePolicy(scorer=scorer, featurize=featurize, holdout=holdout, explore=explore, name=name,
                       top_is_random=top_is_random)

    def make_policy(log: ProductionLog, state: ProductionState) -> RoutingPolicy:
        log.models[state.week] = "static"
        return rule

    return make_policy


def _top_rows(log: ProductionLog, as_of: date, weeks: list[date] | None, outcome: str) -> pd.DataFrame:
    rows = log_rows(log, as_of, weeks)
    rows = rows[rows["matured90" if outcome == "opp90" else "matured180"]].reset_index(drop=True)
    if rows.pi.isna().any():
        raise ValueError("some weeks have no top list (a rule without a locked holdout)")
    return rows


def _est(value: float, var: float, note: str) -> Est:
    se = float(np.sqrt(var))
    return Est(float(value), se, (value - 1.96 * se, value + 1.96 * se), note)


def holdout_value(log: ProductionLog, as_of: date, weeks: list[date] | None = None, outcome: str = "arr180") -> Est:
    """Incremental `outcome` of the accounts the rule called from its top list in `weeks`, against
    the accounts held out of that list (locked out of calls for 26 weeks, so they stay clean
    controls): the sum of y over called accounts minus the sum of y e / (1 - e) over held-out ones,
    with e the week's share of the list that was called. Explored accounts are not included: their
    controls are accounts the rule may still call later. Weeks whose list had no held-out account
    are left out (named in the note)."""
    rows = _top_rows(log, as_of, weeks, outcome)
    top = rows[rows.in_top == 1]
    e_all = top.groupby("week").t.transform("mean")
    n_out = int(top.week[e_all >= 1].nunique())
    top, e = top[e_all < 1], e_all[e_all < 1].to_numpy()
    t, y = top.t.to_numpy(), top[outcome].to_numpy(dtype=float)
    d = np.where(t == 1, y, -y * e / (1 - e))
    var = float(((d - d.mean()) ** 2).sum()) if len(d) else float("nan")
    note = f"called against held out on {len(top)} top-list account-weeks ({int(t.sum())} called)"
    if n_out:
        note += f"; {n_out} weeks with no held-out account left out"
    return _est(d.sum(), var, note)


def policy_value_estimate(log: ProductionLog, scorer: Callable[[pd.DataFrame], pd.Series], k: int, as_of: date,
                          weeks: list[date] | None = None, outcome: str = "arr180",
                          featurize: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
                          seed: int = 0, n_jobs: int = 4) -> Est:
    """Doubly robust off-policy value: the incremental `outcome` a rule calling the top `k` eligible
    accounts by `scorer(eligible frame)` each week would have produced, from the logged rule's top
    list (called against held out, the clean randomized contrast).

    Outcome models per arm, fitted on the top-list rows (cross-fitted there), give m = mu1 - mu0 for
    every pick. Picks that were on the logged top list add the doubly robust correction
    t (y - mu1) / e - (1 - t) (y - mu0) / (1 - e) divided by their chance pi of being on that list;
    with a random logged list (pi the list share) the estimate is unbiased, with a score list
    (pi = 0 off the list) those picks rest on the outcome models alone (share given in the note).
    The variance counts the correction only, not the outcome models' error. The candidate is
    evaluated on the accounts the logged rule left eligible, so the effect of its own past calls on
    later weeks is not included."""
    from sklearn.model_selection import GroupKFold

    from .scoring import account_features

    fz = featurize or account_features
    rows = _top_rows(log, as_of, weeks, outcome)
    X, y, t = fz(rows), rows[outcome].to_numpy(dtype=float), rows.t.to_numpy()
    top = rows.in_top.to_numpy() == 1
    e = np.where(top, rows.groupby(["week", "in_top"]).t.transform("mean").to_numpy(), np.nan)

    def fit(idx: np.ndarray) -> tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]:
        ti = t[idx] == 1
        m0 = lgb.LGBMRegressor(**CATE_PARAMS, random_state=seed, n_jobs=n_jobs).fit(X.iloc[idx[~ti]], y[idx[~ti]])
        m1 = lgb.LGBMRegressor(**CATE_PARAMS, random_state=seed + 1, n_jobs=n_jobs).fit(X.iloc[idx[ti]], y[idx[ti]])
        return m0, m1

    mu0, mu1 = np.zeros(len(rows)), np.zeros(len(rows))
    top_idx = np.flatnonzero(top)
    for a, b in GroupKFold(2).split(top_idx, groups=rows.account_id.to_numpy()[top_idx]):
        m0, m1 = fit(top_idx[a])
        mu0[top_idx[b]], mu1[top_idx[b]] = m0.predict(X.iloc[top_idx[b]]), m1.predict(X.iloc[top_idx[b]])
    off = np.flatnonzero(~top)
    if len(off):
        m0, m1 = fit(top_idx)
        mu0[off], mu1[off] = m0.predict(X.iloc[off]), m1.predict(X.iloc[off])
    m = mu1 - mu0
    corr = np.zeros(len(rows))
    ee = np.where(top, e, 0.5)
    corr[top] = (t * (y - mu1) / ee - (1 - t) * (y - mu0) / (1 - ee))[top]
    picks = []
    for w in sorted(rows.week.unique()):
        el = log.features[pd.Timestamp(w).date()]
        s = pd.Series(np.asarray(scorer(el), dtype=float), index=el.account_id.to_numpy())
        picks.append(pd.DataFrame({"week": pd.Timestamp(w), "account_id": s.sort_values(
            ascending=False, kind="mergesort").index[:k]}))
    sel = rows[["week", "account_id"]].reset_index().merge(pd.concat(picks), on=["week", "account_id"])["index"]
    i = sel.to_numpy()
    pi = rows.pi.to_numpy()[i]
    on = top[i] & (pi > 0)
    h = np.where(on, (corr[i] - 0.0) / np.where(on, pi, 1.0), 0.0)
    value = float(m[i].sum() + h.sum())
    var = float((h[on] ** 2 * (1 - pi[on])).sum())
    unsupported = float((pi == 0).mean()) if len(i) else float("nan")
    return _est(value, var, f"doubly robust over {len(i)} picks, {int(on.sum())} on the logged top list; "
                            f"{unsupported:.0%} of picks could not have been on it (outcome models only)")


@dataclass
class LoopResult:
    kind: str
    explore: float
    weekly: pd.DataFrame
    log: ProductionLog


def run_loop(world: World, scorer_kind: Literal["uplift", "value_uplift", "propensity"], explore: float,
             quarters: int = 8, holdout: float = 0.10, seed: int = 0, n_jobs: int = 4,
             start: date = date(2024, 1, 1), controls: Controls = "all") -> LoopResult:
    """Run `quarters` production quarters from `start` under a rule refitted each quarter only on the
    data it generated, and record by week, against the world's truth:

    - `qini`: the rule's ranking against the true ARR uplift of the eligible accounts;
    - `inc_arr`: the true ARR uplift of the accounts called and explored;
    - `explore_cost`: true ARR uplift of the best-ranked accounts the exploration displaced, minus
      that of the explored accounts (pipeline given up to learn);
    - `holdout_cost`: true ARR uplift of the accounts held out.

    `controls` applies to the uplift rule only (see `choose_controls`).
    """
    from .scoring import account_features
    from .truth import true_uplift

    end = (pd.Period(start, "Q") + quarters - 1).end_time.date()
    make = {"uplift": lambda: uplift_rule(account_features, explore, holdout, seed, n_jobs=n_jobs, controls=controls),
            "value_uplift": lambda: value_uplift_rule(account_features, explore, holdout, seed, n_jobs=n_jobs),
            "propensity": lambda: propensity_rule(account_features, explore, holdout, seed, n_jobs=n_jobs)}[scorer_kind]()
    log = run_production(world, make, "Q", start, end)
    recs = []
    for wk in log.weeks("production"):
        sel, s = log.selections[wk], log.scores[wk]
        tu = true_uplift(log.run, wk)
        top = set(sel.called) | set(sel.holdout)
        rest = s.drop(index=[i for i in top if i in s.index]).sort_values(ascending=False, kind="mergesort")
        displaced = rest.index[: len(sel.explore)]
        recs.append({"week": pd.Timestamp(wk), "quarter": str(pd.Period(wk, "Q")), "qini": qini(s, tu),
                     "inc_arr": float(tu.reindex(list(sel.called) + list(sel.explore)).sum()),
                     "explore_cost": float(tu.reindex(displaced).sum() - tu.reindex(sel.explore).sum()),
                     "holdout_cost": float(tu.reindex(sel.holdout).sum()),
                     "n_called": len(sel.called), "n_explore": len(sel.explore), "n_holdout": len(sel.holdout)})
    return LoopResult(scorer_kind, explore, pd.DataFrame(recs), log)

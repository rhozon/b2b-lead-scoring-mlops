"""Retraining policies driven by the monitors.

| Policy | When it retrains |
|---|---|
| R0 | never |
| R1 | every quarter (first decision week of January, April, July and October) |
| R2 | when M1 (input drift) or M3 (data quality) alarms |
| R3 | when M4 (estimated performance) or M5 (sequential risk on partial labels) alarms |
| R4 | a challenger trained each quarter runs in shadow and is promoted only when it beats the
|    | champion on matured labels |

The model deployed at the start counts as the latest retrain, so no policy refits on the day it was
deployed. Alarm-driven policies wait `min_gap_days` after a retrain, or after the deployment, before
acting on a new alarm.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd

from .monitor import MonitorState
from .tasks import ALPHA_LOOK, M1_FEATURES, QUALITY_DAYS, REF_WEEKS, TOP_SHARE, quality_window

Decision = Literal["keep", "retrain", "promote_challenger"]


@dataclass
class RetrainPolicy:
    name: str
    triggers: tuple[str, ...] = ()
    quarterly: bool = False
    challenger: bool = False
    min_gap_days: int = 28
    last: date | None = None

    def start(self, deployed: date) -> None:
        """A model trained on `deployed` goes into force: it counts as the latest retrain."""
        self.last = deployed

    def decide(self, states: list[MonitorState], day: date) -> Decision:
        if self.challenger:
            win = any(s.name == "challenger" and s.alarm for s in states)
            if win:
                self.last = day
            return "promote_challenger" if win else "keep"
        if self.quarterly:
            due = day.month in (1, 4, 7, 10) and day.day <= 7
        else:
            due = any(s.name in self.triggers and s.alarm for s in states)
        if due and self.last is not None and (day - self.last).days < self.min_gap_days:
            due = False
        if due:
            self.last = day
        return "retrain" if due else "keep"


POLICIES: dict[str, Callable[[], RetrainPolicy]] = {
    "R0": lambda: RetrainPolicy("R0"),
    "R1": lambda: RetrainPolicy("R1", quarterly=True),
    "R2": lambda: RetrainPolicy("R2", triggers=("m1", "m3")),
    "R3": lambda: RetrainPolicy("R3", triggers=("m4", "m5")),
    "R4": lambda: RetrainPolicy("R4", challenger=True),
}


# ---------------------------------------------------------------- monitoring Monte Carlo

SCENARIOS = ["null", "d1_consent", "d2_paid_social", "d3_title_optional", "d4_budget_freeze", "d5_price"]
MONITORS = ["m1", "m2", "m3", "m4", "m5", "m6"]
PROD = (date(2024, 1, 1), date(2025, 12, 29))
FIRST_WEEK = date(2023, 1, 2)
__all__ = ["ALPHA_LOOK", "M1_FEATURES", "QUALITY_DAYS", "REF_WEEKS", "TOP_SHARE"]


def scenario_config(scale: str, name: str):
    """World config with only drift `name` on ("all": every drift; "null": none)."""
    from .truth import NEUTRAL
    from .world import load_world_config

    cfg = load_world_config(scale=scale, drifts=True).model_copy(deep=True)
    for d in list(cfg.drifts):
        if name != "all" and d != name:
            cfg.drifts[d] = {**cfg.drifts[d], **dict(NEUTRAL[d])}
    return cfg


def _quarter_start(d: date) -> bool:
    return d.month in (1, 4, 7, 10) and d.day <= 7


class WorldData:
    """One world under the status quo, exported, in the warehouse: the lead frames of the production
    feature path (leads with no open opportunity, the population the model scores) on every Monday
    from 2023 and on the first Monday of each month before, with labels read on the first day they
    are final."""

    def __init__(self, cfg, seed: int, base: WorldData | None = None, reuse_before: date | None = None):
        from .features import attach_raw, features_asof
        from .scoring import monthly_dates
        from .world import World, _sf_account

        self.cfg, self.seed = cfg, seed
        self.w = World(cfg, seed)
        self.run = self.w.run(self.w.legacy_policy(), cfg.production_start, cfg.end)
        self.con = attach_raw(self.run.raw_full(), materialize=True)
        if os.environ.get("LEADS_DUCKDB_THREADS"):   # one thread per worker when replicates run in parallel
            self.con.execute(f"SET threads={int(os.environ['LEADS_DUCKDB_THREADS'])}")
        self.weeks = [d for d in self.w.mondays if FIRST_WEEK <= d <= PROD[1]]
        self.prod = [d for d in self.weeks if d >= PROD[0]]
        self.months = monthly_dates(date(2021, 12, 1), PROD[0])
        self.frames: dict[date, pd.DataFrame] = {}
        self._y: dict[tuple[date, int], pd.Series] = {}
        self._won: dict[date, pd.Series] = {}
        self._quality: dict[date, tuple[pd.DataFrame, float, date | None]] = {}
        self._deploys: dict[tuple[date, int], Deployed] = {}
        if base is not None and reuse_before is not None:   # the same world up to the drift start
            self.frames = {d: f for d, f in base.frames.items() if d < reuse_before}
            self._y = {k: v for k, v in base._y.items() if k[0] + timedelta(days=k[1] + 1) <= reuse_before}
            self._won = {k: v for k, v in base._won.items() if k + timedelta(days=181) <= reuse_before}
            self._quality = {k: v for k, v in base._quality.items() if k <= reuse_before}
        for d in sorted(set(self.months) | set(self.weeks)):
            if d not in self.frames:
                f = features_asof(self.con, d, "lead")
                self.frames[d] = f[(f.open_opp == 0) & f.account_id.notna()].reset_index(drop=True)
        self.sf_to_int = {_sf_account(i): i for i in range(cfg.n_accounts)}

    def weeks_between(self, lo: date, hi: date) -> list[date]:
        return [d for d in self.weeks if lo <= d < hi]

    def y_account(self, day: date, horizon: int) -> pd.Series:
        """Per account seen on `day`: an opportunity within `horizon` days, read when final."""
        key = (day, horizon)
        if key not in self._y:
            from .scoring import labels

            lab = labels(self.con, day + timedelta(days=horizon + 1), "naive", [day], horizon)
            self._y[key] = lab.groupby("account_id").y.max()
        return self._y[key]

    def won_account(self, day: date) -> pd.Series:
        """Per account seen on `day`: an opportunity created within 180 days and won by then (L2)."""
        if day not in self._won:
            hi = pd.Timestamp(day) + pd.Timedelta(days=180)
            won = self.con.execute(
                "select distinct account_id from stg_crm_opportunity where created_at >= $lo and created_at < $hi "
                "and is_won and close_date < $hid", {"lo": pd.Timestamp(day).to_pydatetime(), "hi": hi.to_pydatetime(),
                                                     "hid": hi.date()}).df().account_id
            seen = self.y_account(day, 90).index
            self._won[day] = pd.Series(seen.isin(set(won)).astype(float), index=seen)
        return self._won[day]

    def quality(self, day: date) -> tuple[pd.DataFrame, float, date | None]:
        """Leads created in the `QUALITY_DAYS` before `day` (title, source), GA4 sessions in those
        days and the newest GA4 event before `day`."""
        if day not in self._quality:
            self._quality[day] = quality_window(self.con, day, QUALITY_DAYS)
        return self._quality[day]


@dataclass
class Deployed:
    """A lead model with the references its monitors compare against, fixed when it was deployed."""

    model: Any
    deployed: date
    fit_seconds: float
    ref_profile: Any = None
    ref_scores: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ref_n_eff: float = 0.0
    ref_chunks: list[np.ndarray] = field(default_factory=list)
    ref_auc: float | None = None
    ref_matured: pd.DataFrame = field(default_factory=pd.DataFrame)
    ref_l2: pd.DataFrame = field(default_factory=pd.DataFrame)
    src_loss: np.ndarray = field(default_factory=lambda: np.zeros(0))
    src_seg: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=str))
    ref_quality: pd.DataFrame = field(default_factory=pd.DataFrame)
    ref_volume: float = 0.0
    _lead: dict[date, np.ndarray] = field(default_factory=dict)
    _acc: dict[date, pd.DataFrame] = field(default_factory=dict)
    _states: dict[date, list[MonitorState]] = field(default_factory=dict)

    def rebase(self, start: date) -> Deployed:
        """The same model and references in a world that equals this one before `start`: cached
        scores before `start` are kept, the rest are recomputed."""
        from dataclasses import replace

        return replace(self, _lead={d: v for d, v in self._lead.items() if d < start},
                       _acc={d: v for d, v in self._acc.items() if d < start}, _states={})

    def lead_scores(self, wd: WorldData, day: date) -> np.ndarray:
        if day not in self._lead:
            self._lead[day] = np.asarray(self.model.predict(wd.frames[day]), dtype=float)
        return self._lead[day]

    def accounts(self, wd: WorldData, day: date) -> pd.DataFrame:
        """One row per account on `day`: its best lead's score and its sector."""
        if day not in self._acc:
            F = wd.frames[day]
            df = pd.DataFrame({"account_id": F.account_id.to_numpy(), "score": self.lead_scores(wd, day),
                               "naics2": F.naics2.astype(str).to_numpy()})
            self._acc[day] = (df.sort_values("score", ascending=False, kind="mergesort")
                              .drop_duplicates("account_id").set_index("account_id"))
        return self._acc[day]


def _top_accounts(wd: WorldData, dep: Deployed, day: date) -> pd.DataFrame:
    a = dep.accounts(wd, day)
    return a.iloc[: max(1, int(round(TOP_SHARE * len(a))))]


def _first_entry_rows(wd: WorldData, dep: Deployed, weeks: list[date], horizon: int) -> pd.DataFrame:
    """Accounts entering the top share in `weeks`, each kept at its first entry: account, week,
    sector and the `horizon`-day label of that week (missing when not final or not seen)."""
    seen: set[str] = set()
    rows = []
    for d in weeks:
        top = _top_accounts(wd, dep, d)
        new = top[~top.index.isin(seen)]
        seen.update(new.index)
        y = wd.y_account(d, horizon).reindex(new.index).to_numpy(dtype=float)
        rows.append(pd.DataFrame({"account_id": new.index.to_numpy(), "week": [d] * len(new),
                                  "naics2": new.naics2.to_numpy(), "y": y}))
    if not rows:
        return pd.DataFrame({"account_id": [], "week": [], "naics2": [], "y": []})
    return pd.concat(rows, ignore_index=True)


def _first_entries(wd: WorldData, dep: Deployed, weeks: list[date], horizon: int) -> pd.DataFrame:
    """The labelled first entries as losses (a miss is no opportunity), with their sector."""
    r = _first_entry_rows(wd, dep, weeks, horizon)
    out = pd.DataFrame({"loss": 1.0 - r.y.to_numpy(dtype=float), "naics2": r.naics2.to_numpy()})
    return out[np.isfinite(out.loss.to_numpy(dtype=float))].reset_index(drop=True)


def _matured(wd: WorldData, dep: Deployed, weeks: list[date], l2: bool = False) -> pd.DataFrame:
    """Each account once (its first week in `weeks`), with its score, sector and 90-day label (or,
    with `l2`, its 180-day won label)."""
    rows = []
    for d in weeks:
        a = dep.accounts(wd, d)
        y = wd.won_account(d) if l2 else wd.y_account(d, 90)
        rows.append(a.assign(y=y.reindex(a.index).to_numpy(dtype=float)))
    if not rows:
        return pd.DataFrame({"score": [], "naics2": [], "y": []})
    df = pd.concat(rows)
    df = df[~df.index.duplicated(keep="first")]
    return df[np.isfinite(df.y.to_numpy(dtype=float))]


def deploy(wd: WorldData, day: date, seed: int) -> Deployed:
    """`train_and_fix`, once per (day, seed) in a world: policies that retrain on the same day with
    the same seed share the model."""
    if (day, seed) not in wd._deploys:
        wd._deploys[(day, seed)] = train_and_fix(wd, day, seed)
    return wd._deploys[(day, seed)]


def train_and_fix(wd: WorldData, day: date, seed: int) -> Deployed:
    """Train S2 on monthly lead snapshots of the 18 months up to 26 weeks before `day` (90-day labels
    final by then) and fix its references: the 52 weeks before `day` for inputs, scores, data quality
    and expected precision (a full year, so seasonality is not read as drift); the 13 weeks from 26
    to 13 weeks before `day`, after the training data, for matured-label AUC and sector calibration;
    the 52 weeks from 78 to 26 weeks before `day` for the 180-day AUC; the weeks from 13 to 5 weeks
    before `day` for the 30-day source risk."""
    import time

    from .monitor import _auc, m1_profile
    from .scoring import fit_s2, labels

    t0 = time.time()
    end = day - timedelta(weeks=26)
    dates = [d for d in wd.months if end - timedelta(days=548) <= d <= end]
    X = pd.concat([wd.frames[d].assign(as_of=pd.Timestamp(d)) for d in dates], ignore_index=True)
    lab = labels(wd.con, day, "censored", dates)
    tr = X.merge(lab.drop(columns="account_id"), on=["as_of", "lead_id"], how="inner")
    tr = tr[tr.y.notna()]
    dep = Deployed(fit_s2(tr, tr.y, seed=seed, n_jobs=1, folds=3), day, 0.0)
    dep.fit_seconds = time.time() - t0
    ref_w = wd.weeks_between(day - timedelta(weeks=REF_WEEKS), day)
    ref_frame = pd.concat([wd.frames[d][M1_FEATURES] for d in ref_w], ignore_index=True)
    dep.ref_profile = m1_profile(ref_frame, M1_FEATURES)
    dep.ref_n_eff = len(ref_frame) / len(ref_w)
    dep.ref_scores = np.concatenate([dep.lead_scores(wd, d) for d in ref_w])
    dep.ref_chunks = [dep.accounts(wd, d).score.to_numpy() for d in ref_w]
    dep.ref_matured = _matured(wd, dep, wd.weeks_between(day - timedelta(weeks=26), day - timedelta(weeks=13)))
    dep.ref_auc = _auc(dep.ref_matured.y.to_numpy(), dep.ref_matured.score.to_numpy())
    dep.ref_l2 = _matured(wd, dep, wd.weeks_between(day - timedelta(weeks=78), day - timedelta(weeks=26)), l2=True)
    src = _first_entries(wd, dep, wd.weeks_between(day - timedelta(weeks=13), day - timedelta(weeks=4)), 30)
    dep.src_loss, dep.src_seg = src.loss.to_numpy(dtype=float), src.naics2.to_numpy()
    q = [wd.quality(d) for d in ref_w[:: QUALITY_DAYS // 7]]
    dep.ref_quality = pd.concat([x[0] for x in q], ignore_index=True)
    dep.ref_volume = float(np.mean([x[1] for x in q]))
    return dep


def weekly_states(wd: WorldData, dep: Deployed, day: date) -> list[MonitorState]:
    """The six monitors on Monday `day` for the deployed model, using only what is known that day."""
    if day not in dep._states:
        dep._states[day] = _states(wd, dep, day)
    return dep._states[day]


def _states(wd: WorldData, dep: Deployed, day: date) -> list[MonitorState]:
    from .monitor import (
        auc_drop_test,
        m1_input_drift,
        m2_score_drift,
        m3_data_quality,
        m4_estimated_performance,
        m5_sequential_risk,
        m6_matured,
    )

    F = wd.frames[day]
    leads, vol, last = wd.quality(day)
    tgt = _first_entries(wd, dep, wd.weeks_between(dep.deployed, day - timedelta(days=30)), 30)
    mat = _matured(wd, dep, wd.weeks_between(max(dep.deployed, day - timedelta(days=90 + 91)),
                                            day - timedelta(days=90)))
    l2 = _matured(wd, dep, wd.weeks_between(max(dep.deployed, day - timedelta(days=180 + 91)),
                                           day - timedelta(days=180)), l2=True)
    m6 = m6_matured(mat.score.to_numpy(), mat.y.to_numpy(), mat.naics2.to_numpy(), day,
                    dep.ref_matured.score.to_numpy(), dep.ref_matured.y.to_numpy(), dep.ref_matured.naics2.to_numpy(),
                    alpha=ALPHA_LOOK)
    if len(l2) and len(dep.ref_l2) and m6.status != "insufficient_data":
        t2 = auc_drop_test(dep.ref_l2.y, dep.ref_l2.score, l2.y, l2.score, alpha=ALPHA_LOOK)
        m6.detail["auc_l2"], m6.detail["reference_auc_l2"], m6.detail["auc_l2_z"] = t2["auc"], t2["reference_auc"], t2["z"]
        if t2["alarm"]:
            m6.alarm, m6.status = True, "alarm"
            m6.detail["alarm_segments"].append("auc_l2")
    return [m1_input_drift(dep.ref_profile, F[M1_FEATURES], day, alpha=ALPHA_LOOK, reference_n_eff=dep.ref_n_eff),
            m2_score_drift(dep.ref_scores, dep.lead_scores(wd, day), day, alpha=ALPHA_LOOK),
            m3_data_quality(dep.ref_quality, leads, day, required=["title", "lead_source"],
                            volume_reference=dep.ref_volume, volume_current=vol, last_event=last),
            m4_estimated_performance(dep.ref_chunks, dep.accounts(wd, day).score.to_numpy(), day, TOP_SHARE),
            m5_sequential_risk(dep.src_loss, tgt.loss.to_numpy(dtype=float), day, dep.src_seg, tgt.naics2.to_numpy()),
            m6]


def detection(wd: WorldData, start: date | None, seed: int, dep: Deployed | None = None) -> list[dict]:
    """Weekly states of the model deployed on the first production Monday, never retrained, in one
    scenario world: for each monitor, the first alarm on or after the drift start (delay in days)
    and the alarm onsets before it. With `dep` given (the null world's model, rebased), only the
    weeks from the drift start are monitored, since before it the world is the null world, and
    false alarms are left to the null world."""
    rebased = dep is not None
    dep = dep if dep is not None else deploy(wd, PROD[0], seed)
    first_week = start if rebased and start is not None else PROD[0]
    rows: dict[str, list[tuple[date, bool, str]]] = {m: [] for m in MONITORS}
    for d in wd.prod:
        if d >= first_week:
            for st in weekly_states(wd, dep, d):
                rows[st.name].append((d, st.alarm, st.status))
    years_pre = 0.0 if rebased else ((start or PROD[1]) - PROD[0]).days / 365.25
    out = []
    for m, rec in rows.items():
        pre = [a for d, a, _ in rec if start is None or d < start]
        onsets = sum(1 for i, a in enumerate(pre) if a and (i == 0 or not pre[i - 1]))
        first = next((d for d, a, _ in rec if a and start is not None and d >= start), None)
        out.append({"monitor": m, "delay_days": (first - start).days if first and start else None,
                    "detected": first is not None, "false_onsets": onsets if years_pre > 0 else None,
                    "years_pre": years_pre, "false_per_year": onsets / years_pre if years_pre > 0 else None,
                    "insufficient_weeks": sum(1 for _, _, s_ in rec if s_ == "insufficient_data"),
                    "alarm_weeks": [str(d) for d, a, _ in rec if a]})
    return out


def _queue_value(wd: WorldData, dep: Deployed, day: date) -> float:
    """True ARR uplift of the K eligible accounts the model would queue on `day` (accounts ranked by
    their best lead's score)."""
    a = dep.accounts(wd, day)
    elig = set(wd.run.eligible_at(day).tolist())
    ids = [wd.sf_to_int[x] for x in a.index if x in wd.sf_to_int and wd.sf_to_int[x] in elig]
    if not ids:
        return 0.0
    po = wd.run.potential_outcomes(day, np.array(ids[: wd.cfg.k]))
    return float((po.arr180_1 - po.arr180_0).sum())


def _challenger_wins(wd: WorldData, champ: Deployed, chal: Deployed, day: date) -> tuple[bool, float | None]:
    """Precision of each model's top share on matured 90-day labels (accounts at their first entry)
    since the challenger was trained; the challenger wins when it is higher by more than two
    standard errors."""
    weeks = wd.weeks_between(chal.deployed, day - timedelta(days=90))
    if len(weeks) < 4:
        return False, None
    a = 1.0 - _first_entries(wd, champ, weeks, 90).loss.to_numpy(dtype=float)
    b = 1.0 - _first_entries(wd, chal, weeks, 90).loss.to_numpy(dtype=float)
    if len(a) < 2 or len(b) < 2:
        return False, None
    diff = float(b.mean() - a.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    return se > 0 and diff > 2 * se, diff


def policy_run(wd: WorldData, policy: RetrainPolicy, seed: int, trace: list[dict] | None = None) -> dict:
    """One retraining policy in the all-drift world: weekly monitors on the model in force, the
    policy's decisions, the true ARR uplift of the weekly queue that model would build, and the
    minutes spent fitting. With `trace`, each week that retrains or promotes is appended to it."""
    dep = deploy(wd, PROD[0], seed)
    policy.start(dep.deployed)
    minutes, n_retrain, n_fit, inc = dep.fit_seconds / 60, 0, 1, 0.0
    chal: Deployed | None = None
    for d in wd.prod:
        states = list(weekly_states(wd, dep, d))
        if policy.challenger:
            if _quarter_start(d) and d > PROD[0]:
                chal = deploy(wd, d, seed + n_fit)
                n_fit += 1
                minutes += chal.fit_seconds / 60
            if chal is not None:
                win, diff = _challenger_wins(wd, dep, chal, d)
                states.append(MonitorState("challenger", d, diff, win, "alarm" if win else "ok"))
        decision = policy.decide(states, d)
        if decision == "retrain":
            dep = deploy(wd, d, seed + n_fit)
            n_fit += 1
            minutes += dep.fit_seconds / 60
            n_retrain += 1
        elif decision == "promote_challenger" and chal is not None:
            dep, chal = chal, None
            n_retrain += 1
        if trace is not None and decision != "keep":
            trace.append({"week": str(d), "decision": decision,
                          "alarms": [st.name for st in states if st.alarm]})
        inc += _queue_value(wd, dep, d)
    return {"policy": policy.name, "inc_arr": inc, "compute_minutes": minutes, "n_retrain": n_retrain}


def timeline(scale: str, seed: int, rep: int = 0) -> dict[str, Any]:
    """The app's monitoring timeline, from one world with every drift: the model deployed on the
    first production Monday and never retrained, its six monitors each Monday (status, alarm,
    value), its true performance that Monday on the eligible accounts (expected AUC against the
    no-call chance of an opportunity, and the true chance among its top share) next to M4's
    label-free estimate of that chance, and the weeks each retraining policy retrains or promotes."""
    from .rng import rep_seed
    from .truth import expected_auc

    s = rep_seed(seed, rep)
    cfg = scenario_config(scale, "all")
    wd = WorldData(cfg, s)
    dep = deploy(wd, PROD[0], s)
    weeks = []
    for d in wd.prod:
        states = weekly_states(wd, dep, d)
        a = dep.accounts(wd, d)
        elig = set(wd.run.eligible_at(d).tolist())
        ids = [(sf, wd.sf_to_int[sf]) for sf in a.index if sf in wd.sf_to_int and wd.sf_to_int[sf] in elig]
        row: dict[str, Any] = {"week": str(d)}
        row.update({st.name: {"status": st.status, "alarm": st.alarm, "value": st.value} for st in states})
        row["est_precision_top"] = next(st.value for st in states if st.name == "m4")
        if ids:
            score = a.score.reindex([x for x, _ in ids]).to_numpy()
            p = wd.run.potential_outcomes(d, np.array([i for _, i in ids])).p_opp90_0.to_numpy()
            n_top = max(1, int(round(TOP_SHARE * len(ids))))
            row["truth_auc"] = expected_auc(score, p)
            row["truth_precision_top"] = float(p[:n_top].mean())
        weeks.append(row)
    policies = {}
    for name, make in POLICIES.items():
        trace: list[dict] = []
        res = policy_run(wd, make(), s, trace=trace)
        policies[name] = {"events": trace, "truth_inc_arr": res["inc_arr"], "n_retrain": res["n_retrain"]}
    drifts = [{"name": n, "start": str(v["start"]), "kind": DRIFT_KIND.get(n, "")} for n, v in cfg.drifts.items()]
    return {"scale": scale, "seed": s, "k": cfg.k, "drifts": drifts, "weeks": weeks, "policies": policies}


DRIFT_KIND = {"d1_consent": "benign", "d2_paid_social": "harmful", "d3_title_optional": "benign",
              "d4_budget_freeze": "harmful", "d5_price": "harmful"}


def excess_delay(drift_alarms: list[str], null_alarms: list[str], start: date) -> int | None:
    """Days from the drift start to the first week on or after it when the monitor rings in the
    drift world and not in its null twin (same seed, the drift switched off): an alarm the twin also
    raises that week is not caused by the drift."""
    twin = set(null_alarms)
    hit = next((d for d in sorted(drift_alarms) if date.fromisoformat(d) >= start and d not in twin), None)
    return None if hit is None else (date.fromisoformat(hit) - start).days


REUSE = {"d1_consent", "d3_title_optional", "d4_budget_freeze", "d5_price"}   # equal to null before start


def run_rep(scale: str, seed: int, rep: int) -> list[dict]:
    """One replicate: detection in the null world and in each single-drift world (others neutral),
    then the five retraining policies in the world with every drift. A drift world that equals the
    null world before its start reuses the null world's frames, model and references, and is
    monitored from the start; false alarms are counted in the null world only."""
    import time

    from .rng import rep_seed

    t0 = time.time()
    s = rep_seed(seed, rep)
    starts = scenario_config(scale, "all").drifts
    null = WorldData(scenario_config(scale, "null"), s)
    rows: list[dict] = [{"rep": rep, "seed": s, "kind": "detection", "scenario": "null", **r}
                        for r in detection(null, None, s)]
    dep0 = deploy(null, PROD[0], s)
    for name in SCENARIOS[1:]:
        start = date.fromisoformat(str(starts[name]["start"]))
        if name in REUSE:
            wd = WorldData(scenario_config(scale, name), s, base=null, reuse_before=start)
            found = detection(wd, start, s, dep=dep0.rebase(start))
        else:
            wd = WorldData(scenario_config(scale, name), s)
            found = detection(wd, start, s)
        twin = {r["monitor"]: r["alarm_weeks"] for r in rows if r["scenario"] == "null"}
        for r in found:   # delay against the null twin; the first alarm of any kind is kept as delay_days_raw
            r["delay_days_raw"] = r["delay_days"]
            r["delay_days"] = excess_delay(r["alarm_weeks"], twin[r["monitor"]], start)
            r["detected"] = r["delay_days"] is not None
        rows += [{"rep": rep, "seed": s, "kind": "detection", "scenario": name, **r} for r in found]
        del wd
    del null, dep0
    wd = WorldData(scenario_config(scale, "all"), s)
    for make in POLICIES.values():
        rows.append({"rep": rep, "seed": s, "kind": "policy", **policy_run(wd, make(), s)})
    for r in rows:
        r["rep_seconds"] = round(time.time() - t0, 1)
    return rows

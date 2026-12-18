"""Estimands from the simulator's truth. Only truth and evaluation code imports this module."""
from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .policies import NoCall
from .rng import rep_seed
from .scoring import account_features, calibration, fit_lgbm, lift_at_k
from .types import DriftEvent, ProductionLog, RoutingPolicy, Truth
from .world import HORIZON, Run, World, WorldConfig

PROD_START, PROD_END = date(2024, 1, 1), date(2025, 12, 31)

DRIFT_KIND: dict[str, Literal["benign", "harmful"]] = {
    "d1_consent": "benign", "d2_paid_social": "harmful", "d3_title_optional": "benign",
    "d4_budget_freeze": "harmful", "d5_price": "harmful",
}
DRIFT_NOTE = {
    "d1_consent": "web analytics export only: no input of a model on marketing-automation and CRM data moves",
    "d2_paid_social": "low-intent leads inflate form counts: calibration of the accounts they join breaks",
    "d3_title_optional": "missing titles: harm depends on how a model treats a missing seniority signal",
    "d4_budget_freeze": "conversion falls in NAICS 52 and 44-45 while the inputs stay as they were",
    "d5_price": "deal value +15%: harms the value model and ARR forecasts, not the opportunity model",
}
NEUTRAL: dict[str, dict[str, Any]] = {  # each drift switched off in its twin world
    "d1_consent": {"unseen_share": 0.0}, "d2_paid_social": {"start": date(2099, 1, 1)},
    "d3_title_optional": {"missing_share": 0.0}, "d4_budget_freeze": {"hazard_mult": 1.0, "win_mult": 1.0},
    "d5_price": {"value_mult": 1.0},
}
OBSERVATION_ONLY = {"d1_consent", "d3_title_optional"}  # never touch the engine: the twin is the same world


def true_uplift(run: Run, week: date, outcome: Literal["arr180", "opp90", "won180"] = "arr180") -> pd.Series:
    """True effect of one call this week on each eligible account (intention to treat)."""
    po = run.potential_outcomes(week)
    col = {"arr180": ("arr180_1", "arr180_0"), "opp90": ("p_opp90_1", "p_opp90_0"),
           "won180": ("p_won180_1", "p_won180_0")}[outcome]
    v = po[col[0]].to_numpy() - po[col[1]].to_numpy()
    return pd.Series(v, index=po.account_id.to_numpy(), name=f"uplift_{outcome}")


def won_arr(run: Run, start: date, end: date) -> float:
    """ARR of won opportunities created from `start` to 26 weeks after `end`."""
    o = run.opps_all
    lo, hi = pd.Timestamp(start), pd.Timestamp(end + timedelta(weeks=HORIZON))
    m = (o.created_date >= lo) & (o.created_date <= hi) & o.is_won
    return float(o.amount[m].sum())


def truth_policy_value(cfg: WorldConfig, seed: int, policy: RoutingPolicy, start: date, end: date,
                       n_rep: int) -> Truth:
    """Incremental won ARR of `policy` over no calls from `start` to `end`, with common random
    numbers: each replicate world runs both rules on the same draws."""
    diffs = []
    for r in range(n_rep):
        w = World(cfg, rep_seed(seed, r))
        diffs.append(won_arr(w.run(policy, start, end), start, end) - won_arr(w.run(NoCall(), start, end), start, end))
    return _truth(diffs)


def _truth(v) -> Truth:
    d = np.asarray(v, dtype=float)
    mcse = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    return Truth(float(d.mean()), mcse)


# ---------------------------------------------------------------------------- E1: true probabilities
def true_probs(run: Run, day: date) -> pd.DataFrame:
    """True probabilities of the leads of every account eligible on the decision Monday of `day`:
    opportunity within 90 days and win within 180 days, with no call (the propensity a lead score
    estimates) and with one call now."""
    w = run.world
    t = w.week_index(day)
    week = w.mondays[t]
    po = run.potential_outcomes(week).set_index("account_id")
    p = run.people()
    p = p[~p.is_duplicate & p.true_account_id.isin(po.index) & (p.CreatedDate < pd.Timestamp(week))]
    a = p.true_account_id.to_numpy()
    return pd.DataFrame({
        "lead_id": p.Id.to_numpy(), "account_id": a,
        "p_opp90": po.p_opp90_0.reindex(a).to_numpy(), "p_won180": po.p_won180_0.reindex(a).to_numpy(),
        "p_opp90_called": po.p_opp90_1.reindex(a).to_numpy(), "p_won180_called": po.p_won180_1.reindex(a).to_numpy(),
    }).reset_index(drop=True)


# ---------------------------------------------------------------------------- E3: model performance
def expected_auc(score, p) -> float:
    """AUC of `score` when each outcome is Bernoulli(p): the probability that a random positive
    outranks a random negative, in expectation over the outcomes. Ties count one half."""
    s, pp = np.asarray(score, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(s, kind="mergesort")
    s, pp = s[order], pp[order]
    q = 1 - pp
    _, first = np.unique(s, return_index=True)
    P, Q, PQ = np.add.reduceat(pp, first), np.add.reduceat(q, first), np.add.reduceat(pp * q, first)
    q_below = np.concatenate([[0.0], np.cumsum(Q)[:-1]])
    num = float(np.sum(P * q_below) + 0.5 * np.sum(P * Q - PQ))
    den = float(pp.sum() * q.sum() - np.sum(pp * q))
    return num / den if den > 0 else float("nan")


def true_performance(run: Run, scorer: Callable[[pd.DataFrame], Any], day: date,
                     target: Literal["p_opp90", "p_won180"] = "p_opp90") -> dict[str, float]:
    """A frozen model against the truth on the decision Monday of `day`: expected AUC, calibration
    and lift at K on the eligible accounts, where the truth is the no-call probability."""
    w = run.world
    t = w.week_index(day)
    week = w.mondays[t]
    idx = run.eligible_at(week)
    el = w.eligible_frame(t, idx)
    pred = pd.Series(np.asarray(scorer(el), dtype=float), index=el.account_id.to_numpy())
    po = run.potential_outcomes(week, idx).set_index("account_id")
    p = po[f"{target}_0"].reindex(pred.index)
    icpt, slope = calibration(pred.to_numpy(), p.to_numpy())
    return {"auc": expected_auc(pred.to_numpy(), p.to_numpy()), "calibration_intercept": icpt,
            "calibration_slope": slope, "lift_at_k": lift_at_k(pred, p, w.cfg.k),
            "observed_over_expected": float(p.sum() / pred.sum()), "n": float(len(pred))}


# ---------------------------------------------------------------------------- E2: policy values
def realized_by_quarter(run: Run, start: date, end: date) -> pd.Series:
    """Won ARR of opportunities created in each quarter from `start` to `end`; the last quarter also
    takes those created in the 26-week tail after `end`."""
    quarters = pd.period_range(start, end, freq="Q")
    last = quarters[-1]
    o = run.opps_all
    o = o[o.is_won & (o.created_date >= pd.Timestamp(start))
          & (o.created_date <= pd.Timestamp(end + timedelta(weeks=HORIZON)))]
    q = o.created_date.dt.to_period("Q")
    q = q.where(q <= last, last)
    return o.amount.groupby(q).sum().reindex(quarters, fill_value=0.0)


def expected_by_quarter(run: Run, picks: list[tuple[date, list[int]]], start: date, end: date) -> pd.Series:
    """Sum of the true one-shot ARR uplift of the accounts called each week, by quarter."""
    exp = pd.Series(0.0, index=pd.period_range(start, end, freq="Q"))
    for week, ids in picks:
        if ids:
            po = run.potential_outcomes(week, np.asarray(ids, dtype=int))
            exp[pd.Period(week, "Q")] += float((po.arr180_1 - po.arr180_0).sum())
    return exp


def _rep_values(cfg: WorldConfig, seed: int, policies: dict[str, RoutingPolicy], start: date, end: date) -> list[dict]:
    w = World(cfg, seed)
    quarters = pd.period_range(start, end, freq="Q")
    base = realized_by_quarter(w.run(NoCall(), start, end), start, end)
    rows = []
    for name, pol in policies.items():
        picks: list[tuple[date, list[int]]] = []

        def rec(t, week, feats, sel, phase, picks=picks):
            if phase == "production":
                picks.append((week, list(sel.called) + list(sel.explore)))

        run = w.run(pol, start, end, recorder=rec)
        real = realized_by_quarter(run, start, end) - base
        exp = expected_by_quarter(run, picks, start, end)
        for q in quarters:
            rows.append({"seed": seed, "policy": name, "quarter": str(q), "realized": float(real[q]),
                         "expected": float(exp[q])})
    return rows


def policy_values(cfg: WorldConfig, seed: int, policies: dict[str, RoutingPolicy], n_rep: int,
                  start: date = PROD_START, end: date = PROD_END, n_jobs: int = 1) -> dict[str, pd.DataFrame]:
    """Incremental won ARR of each rule over no calls, by quarter of production, on common worlds.

    `realized`: won ARR of opportunities created in the quarter (the last quarter takes the 26-week
    tail) minus the same under no calls. `expected`: the sum of the true one-shot uplift in ARR of the
    accounts the rule called or explored in the quarter's weeks.
    """
    seeds = [rep_seed(seed, r) for r in range(n_rep)]
    out = Parallel(n_jobs=n_jobs)(delayed(_rep_values)(cfg, s, policies, start, end) for s in seeds)
    per = pd.DataFrame([row for rep in out for row in rep])

    def agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        g = df.groupby(keys, sort=False)
        res = g[["realized", "expected"]].mean()
        se = g[["realized", "expected"]].std(ddof=1) / np.sqrt(g.size().to_numpy()[:, None])
        res["realized_mcse"], res["expected_mcse"] = se.realized, se.expected
        return res.reset_index()

    by_q = agg(per, ["policy", "quarter"])
    tot = per.groupby(["policy", "seed"], sort=False)[["realized", "expected"]].sum().reset_index()
    totals = agg(tot, ["policy"])
    return {
        "by_quarter": by_q, "per_rep": per,
        "realized_total": totals[["policy", "realized", "realized_mcse"]].rename(
            columns={"realized": "mean", "realized_mcse": "mcse"}),
        "expected_total": totals[["policy", "expected", "expected_mcse"]].rename(
            columns={"expected": "mean", "expected_mcse": "mcse"}),
    }


# ---------------------------------------------------------------------------- E4: drift harm
def status_quo(w: World) -> tuple[Run, ProductionLog]:
    log = ProductionLog(PROD_START, PROD_END)
    run = w.run(w.legacy_policy(), PROD_START, PROD_END, recorder=log.record)
    log.run, log.observed = run, run.observed
    return run, log


def champion_2023(log: ProductionLog, seed: int, n_jobs: int = 4):
    """The model a team would ship on 2024-01-01: LightGBM on matured 2022-2023 account-weeks."""
    from .loop import log_rows

    tr = log_rows(log, PROD_START, [x for x in log.weeks() if x < PROD_START])
    tr = tr[tr.matured90]
    return fit_lgbm(account_features(tr), tr.opp90, seed, n_jobs)


def _window(run: Run, log: ProductionLog, model, weeks: list[date]) -> pd.DataFrame:
    """Champion prediction and true opp90 probability under the status quo (called accounts take
    their with-call probability), for the eligible accounts of each week."""
    frames = []
    for wk in weeks:
        el = log.features[wk]
        ids = el.account_id.to_numpy()
        po = run.potential_outcomes(wk, ids)
        called = np.isin(ids, list(log.selections[wk].called))
        p = np.where(called, po.p_opp90_1.to_numpy(), po.p_opp90_0.to_numpy())
        frames.append(pd.DataFrame({"account_id": ids, "pred": model.predict(account_features(el)).to_numpy(), "p": p}))
    return pd.concat(frames, ignore_index=True)


def _oe(df: pd.DataFrame, mask: np.ndarray | None = None) -> float:
    d = df if mask is None else df[mask]
    return float(d.p.sum() / d.pred.sum())


def drift_truth(cfg: WorldConfig, seed: int, weeks: int = 8, n_jobs: int = 4) -> list[DriftEvent]:
    """Harm of each planted drift to the 2023 champion over the `weeks` after its start, against a
    twin world where only that drift is neutralized. harm_auc = true AUC in the twin minus in the
    factual world; harm_oe = log(O/E factual / O/E twin) in the segment the drift hits minus the same
    in the other accounts (pooled when the drift has no segment)."""
    w = World(cfg, seed)
    run, log = status_quo(w)
    model = champion_2023(log, seed, n_jobs)
    events = []
    for name, spec in cfg.drifts.items():
        start = spec["start"]
        t0 = w.week_index(start)
        after = [w.mondays[t] for t in range(t0, t0 + weeks)]
        fact = _window(run, log, model, after)
        if name in OBSERVATION_ONLY or not cfg.drifts_on:
            events.append(DriftEvent(name, start, DRIFT_KIND[name], 0.0, 0.0, DRIFT_NOTE[name]))
            continue
        tcfg = cfg.model_copy(deep=True)
        tcfg.drifts[name] = {**tcfg.drifts[name], **dict(NEUTRAL[name])}
        tw = World(tcfg, seed)
        trun, tlog = status_quo(tw)
        twin = _window(trun, tlog, model, after)
        harm_auc = expected_auc(twin.pred, twin.p) - expected_auc(fact.pred, fact.p)
        seg = _segment(name, w, start, weeks)
        if seg is None:
            harm_oe = float(np.log(_oe(fact) / _oe(twin)))
        else:
            hf, ht = np.isin(fact.account_id, seg), np.isin(twin.account_id, seg)
            harm_oe = float(np.log(_oe(fact, hf) / _oe(twin, ht)) - np.log(_oe(fact, ~hf) / _oe(twin, ~ht)))
        events.append(DriftEvent(name, start, DRIFT_KIND[name], float(harm_auc), harm_oe, DRIFT_NOTE[name]))
    return events


def _segment(name: str, w: World, start: date, weeks: int) -> np.ndarray | None:
    if name == "d4_budget_freeze":
        return np.flatnonzero(w.frozen_sector)
    if name == "d2_paid_social":
        p = w.people()
        lo, hi = pd.Timestamp(start), pd.Timestamp(start) + pd.Timedelta(weeks=weeks)
        m = (p.LeadSource == "Paid Social") & (p.CreatedDate >= lo) & (p.CreatedDate < hi)
        return np.unique(p.true_account_id[m].to_numpy())
    return None

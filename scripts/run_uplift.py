"""Uplift: the five routing rules at the same capacity, the uplift learners against the truth, how much
an opportunity uplift overstates the revenue uplift, and the holdout planner.

    python -m scripts.run_uplift --scale pilot --reps 20 --jobs 4

On each world, production (2024 and 2025) runs once per rule, every rule with the same locked
10% holdout and 5% exploration:

- random, points (S0), propensity (S2 on p_opp90), uplift (T-learner on arr180) and value-weighted
  uplift (uplift in the chance of a win times the expected ARR of a win);
- by quarter: true incremental ARR (expected from the one-shot truth of the calls, realized against
  no calls), the rule's own holdout estimate, and the Qini of its ranking.

On the random rule's log (a random top list, so a random sample of accounts with a clean called
against held-out contrast):

- doubly robust off-policy estimates of the other rules' scorers against their truth;
- T-, X-, DR-learners and the causal forest, fitted on that randomized data and on the legacy
  2022-2023 calls alone, scored by Qini against the true ARR uplift in 2025 Q3;
- the opportunity against ARR inflation, the overlap of the propensity and uplift top lists, how
  often an account outside the list is called later anyway, and the holdout planner (power and
  duration, CUPED, always-valid interval).

Writes results/uplift.json, and on the first world the data for R/grf_parity.R.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from leadflow.accounts import value_model
from leadflow.anchors import data_dir
from leadflow.holdout import always_valid_ci, cuped, power_duration
from leadflow.loop import (
    holdout_value,
    log_rows,
    policy_value_estimate,
    propensity_rule,
    run_production,
    static_rule,
    uplift_rule,
    value_uplift_rule,
)
from leadflow.policies import NoCall
from leadflow.rng import rep_seed, stream
from leadflow.runinfo import commit_id, peak_memory_mb
from leadflow.scoring import account_features, fit_lgbm
from leadflow.truth import expected_by_quarter, realized_by_quarter, true_uplift
from leadflow.uplift import causal_forest, dr_learner, qini, t_learner, x_learner
from leadflow.world import FEATURES, HORIZON, World, load_world_config

ROOT = Path(__file__).resolve().parents[1]
START, END = date(2024, 1, 1), date(2025, 12, 31)
AS_OF = END + timedelta(weeks=HORIZON)
FIT_WEEKS = (date(2024, 1, 1), date(2025, 7, 1))   # randomized rows with matured 180-day labels
EVAL = (date(2025, 7, 1), date(2025, 10, 1))
RULES = ["random", "points", "propensity", "uplift", "value_uplift"]


def _rules(cfg, seed: int) -> dict:
    h, ex = cfg.capacity["holdout"], cfg.capacity["explore"]
    g = stream(seed, "random-rule")
    ties = stream(seed, "points-ties")
    return {
        "random": static_rule(lambda el: pd.Series(g.random(len(el)), index=el.index), lambda st, el: el, ex, h,
                              name="random", top_is_random=True),
        "points": static_rule(lambda el: el.points + 1e-6 * ties.random(len(el)), lambda st, el: el, ex, h,
                              name="points"),
        "propensity": propensity_rule(account_features, ex, h, seed=seed, n_jobs=1),
        "uplift": uplift_rule(account_features, ex, h, seed=seed, n_jobs=1),
        "value_uplift": value_uplift_rule(account_features, ex, h, seed=seed, n_jobs=1),
    }


def _weeks(log, lo: date, hi: date) -> list[date]:
    return [w for w in log.weeks("production") if lo <= w < hi]


def _picks(log) -> list[tuple[date, list[int]]]:
    return [(w, list(log.selections[w].called) + list(log.selections[w].explore)) for w in log.weeks("production")]


def _scorers(rows: pd.DataFrame, seed: int) -> dict:
    """Candidate scorers fitted on the random rule's clean top-list rows (and all rows for propensity)."""
    top = rows[rows.in_top == 1]
    X = account_features(top)
    prop = fit_lgbm(account_features(rows), rows.opp90, seed=seed, n_jobs=1)
    upl = t_learner(X, top.arr180, top.t, seed=seed, n_jobs=1)
    won = t_learner(X, top.won180, top.t, seed=seed + 1, n_jobs=1)
    vm = value_model(account_features(rows), rows.won180, rows.arr180.where(rows.won180 > 0))
    return {
        "points": lambda el: el.points.astype(float),
        "propensity": lambda el: prop.predict(account_features(el)),
        "uplift": lambda el: upl.cate(account_features(el)),
        "value_uplift": lambda el: won.cate(account_features(el)) * vm.arr_if_won(account_features(el)),
    }


def _learner_qini(fits: dict, log, weeks: list[date]) -> dict:
    out = {}
    for name, f in fits.items():
        q = []
        for wk in weeks:
            el = log.features[wk]
            tu = true_uplift(log.run, wk).reindex(el.account_id.to_numpy())
            q.append(qini(pd.Series(f.cate(account_features(el)).to_numpy(), index=tu.index), tu))
        out[name] = float(np.mean(q))
    return out


def one_rep(scale: str, seed: int, rep: int, cf_reps: int, parity_dir: str | None) -> dict:
    t0 = time.time()
    cfg = load_world_config(scale=scale, drifts=True)
    w = World(cfg, seed)
    k = cfg.k
    base = realized_by_quarter(w.run(NoCall(), START, END), START, END)
    rules, logs, by_q = _rules(cfg, seed), {}, []
    for name, make in rules.items():
        log = run_production(w, make, "Q", START, END)
        logs[name] = log
        real = realized_by_quarter(log.run, START, END) - base
        exp = expected_by_quarter(log.run, _picks(log), START, END)
        for q in exp.index:
            weeks = _weeks(log, q.start_time.date(), (q.end_time + pd.Timedelta(days=1)).date())
            est = holdout_value(log, AS_OF, weeks)
            truth_top = sum(float(true_uplift(log.run, x).reindex(log.selections[x].called).sum()) for x in weeks)
            qs = [qini(log.scores[x], true_uplift(log.run, x)) for x in weeks]
            by_q.append({"seed": seed, "rule": name, "quarter": str(q), "expected": float(exp[q]),
                         "realized": float(real[q]), "holdout_estimate": est.value, "holdout_se": est.se,
                         "truth_called_from_list": truth_top, "qini": float(np.nanmean(qs))})

    rl = logs["random"]
    rows = log_rows(rl, AS_OF, _weeks(rl, *FIT_WEEKS))
    rows = rows[rows.matured180].reset_index(drop=True)
    top = rows[rows.in_top == 1]
    eval_weeks = _weeks(rl, *EVAL)

    # off-policy: each candidate scorer, fitted on the first half, evaluated on 2025 H1 of the random log
    half = rows[rows.week < pd.Timestamp(2025, 1, 1)]
    scorers = _scorers(half[half.matured180], seed)
    ope_weeks = _weeks(rl, date(2025, 1, 1), date(2025, 7, 1))
    ope = []
    for name, sc in scorers.items():
        est = policy_value_estimate(rl, sc, k, AS_OF, ope_weeks, outcome="arr180", seed=seed, n_jobs=1)
        truth = 0.0
        for wk in ope_weeks:
            el = rl.features[wk]
            s = pd.Series(np.asarray(sc(el), dtype=float), index=el.account_id.to_numpy())
            truth += float(true_uplift(rl.run, wk).reindex(s.sort_values(ascending=False, kind="mergesort").index[:k]).sum())
        ope.append({"seed": seed, "rule": name, "estimate": est.value, "se": est.se, "truth": truth, "note": est.note})

    # learners: randomized top list against legacy calls alone
    Xr, e_r = account_features(top), pd.Series(top.groupby("week").t.transform("mean").to_numpy())
    legacy = log_rows(rl, START, rl.weeks("legacy"))
    legacy = legacy[legacy.matured180]
    Xo = account_features(legacy)
    fits_r: dict[str, Any] = {"T": t_learner(Xr, top.arr180, top.t, seed=seed, n_jobs=1),
              "X": x_learner(Xr, top.arr180, top.t, seed=seed, propensity=e_r, n_jobs=1),
              "DR": dr_learner(Xr, top.arr180, top.t, seed=seed, propensity=e_r, n_jobs=1)}
    fits_o: dict[str, Any] = {"T": t_learner(Xo, legacy.arr180, legacy.t, seed=seed, n_jobs=1),
              "X": x_learner(Xo, legacy.arr180, legacy.t, seed=seed, n_jobs=1),
              "DR": dr_learner(Xo, legacy.arr180, legacy.t, seed=seed, n_jobs=1)}
    if rep < cf_reps:
        fits_r["causal_forest"] = causal_forest(Xr, top.arr180, top.t, seed=seed, propensity=e_r, n_jobs=1)
        fits_o["causal_forest"] = causal_forest(Xo, legacy.arr180, legacy.t, seed=seed, n_jobs=1)
    learners = {"randomized": _learner_qini(fits_r, rl, eval_weeks), "observational": _learner_qini(fits_o, rl, eval_weeks),
                "n_randomized": int(len(top)), "n_randomized_held_out": int((top.t == 0).sum()),
                "n_observational": int(len(legacy)), "n_observational_called": int(legacy.t.sum())}
    if parity_dir is not None and "causal_forest" in fits_r:
        Xe = pd.concat([account_features(rl.features[wk]) for wk in eval_weeks], ignore_index=True)
        d = Path(parity_dir)
        d.mkdir(parents=True, exist_ok=True)
        num = Xr.assign(naics2=Xr.naics2.cat.codes)
        num.assign(y=top.arr180.to_numpy(), y_opp=top.opp90.to_numpy(), t=top.t.to_numpy(),
                   e=e_r.to_numpy()).to_parquet(d / "train.parquet", index=False)
        Xe.assign(naics2=Xe.naics2.cat.codes,
                  cate_econml=fits_r["causal_forest"].cate(Xe).to_numpy(),
                  cate_econml_opp=causal_forest(Xr, top.opp90, top.t, seed=seed, propensity=e_r,
                                                n_jobs=1).cate(Xe).to_numpy()).to_parquet(d / "eval.parquet", index=False)

    # inflation, list overlap, spillover of later calls
    po = pd.concat([rl.run.potential_outcomes(wk) for wk in _weeks(rl, *FIT_WEEKS)], ignore_index=True)
    rel_opp = float((po.p_opp90_1 - po.p_opp90_0).sum() / po.p_opp90_0.sum())
    rel_arr = float((po.arr180_1 - po.arr180_0).sum() / po.arr180_0.sum())
    c, h = top[top.t == 1], top[top.t == 0]
    est_rel_opp = float((c.opp90.mean() - h.opp90.mean()) / h.opp90.mean()) if h.opp90.mean() > 0 else float("nan")
    est_rel_arr = float((c.arr180.mean() - h.arr180.mean()) / h.arr180.mean()) if h.arr180.mean() > 0 else float("nan")
    overlap, overlap_true = [], []
    for wk in eval_weeks:
        el = rl.features[wk]
        ids = el.account_id.to_numpy()
        sp = pd.Series(np.asarray(scorers["propensity"](el), dtype=float), index=ids).nlargest(k).index
        su = pd.Series(np.asarray(scorers["uplift"](el), dtype=float), index=ids).nlargest(k).index
        overlap.append(len(set(sp) & set(su)) / k)
        p = rl.run.potential_outcomes(wk).set_index("account_id")
        overlap_true.append(len(set(p.p_won180_1.nlargest(k).index) & set((p.arr180_1 - p.arr180_0).nlargest(k).index)) / k)
    called_at: dict[int, list[date]] = {}
    for wk in rl.weeks("production"):
        for a in list(rl.selections[wk].called) + list(rl.selections[wk].explore):
            called_at.setdefault(a, []).append(wk)
    rest = rows[(rows.in_top == 0) & (rows.t == 0)]
    later = [any(wk.date() < x <= wk.date() + timedelta(days=180) for x in called_at.get(a, []))
             for a, wk in zip(rest.account_id, rest.week, strict=True)]
    po_t = po.assign(week=pd.to_datetime(po.week))[["week", "account_id", "p_opp90_0", "arr180_0"]]
    m_rest = rest.merge(po_t, on=["week", "account_id"])
    m_held = h.merge(po_t, on=["week", "account_id"])
    spill = {"outside_list_called_within_180d": float(np.mean(later)) if later else float("nan"),
             "outside_list_opp90_observed": float(m_rest.opp90.mean()), "outside_list_opp90_no_call_truth":
             float(m_rest.p_opp90_0.mean()), "held_out_opp90_observed": float(m_held.opp90.mean()),
             "held_out_opp90_no_call_truth": float(m_held.p_opp90_0.mean())}

    # holdout planner inputs: clean contrast in opp90, CUPED with engagement before the decision
    eng = top[[c for c in FEATURES if c.endswith("_13w")]].sum(axis=1)
    y = top.opp90.astype(float)
    adj = cuped(y, eng)
    sequential = []
    for wk in sorted(top.week.unique()):
        s = top[top.week <= wk]
        a, b = s.opp90[s.t == 1], s.opp90[s.t == 0]
        if len(b) > 1:
            diff, var = float(a.mean() - b.mean()), float(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            if not var > 0:
                continue
            lo, hi = always_valid_ci(diff, var, tau2=0.05**2)
            sequential.append({"week": str(pd.Timestamp(wk).date()), "diff": diff, "lo": lo, "hi": hi,
                               "fixed_lo": diff - 1.96 * np.sqrt(var), "fixed_hi": diff + 1.96 * np.sqrt(var)})
    return {"seed": seed, "by_quarter": by_q, "off_policy": ope, "learners": learners,
            "inflation": {"true_rel_opp": rel_opp, "true_rel_arr": rel_arr, "est_rel_opp": est_rel_opp,
                          "est_rel_arr": est_rel_arr},
            "overlap": {"learned": float(np.mean(overlap)), "true": float(np.mean(overlap_true))},
            "spillover": spill,
            "planner": {"base_rate_opp90": float(h.opp90.mean()), "effect_opp90": float(c.opp90.mean() - h.opp90.mean()),
                        "cuped_variance_ratio": float(adj[top.t == 0].var() / y[top.t == 0].var()),
                        "sequential": sequential},
            "seconds": round(time.time() - t0, 1)}


def stat(v) -> dict:
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    return {"mean": float(a.mean()), "mcse": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None,
            "n": int(len(a))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="pilot")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--cf-reps", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results" / "uplift.json"))
    args = ap.parse_args()
    t0 = time.time()
    parity = str(data_dir() / "grf-parity")
    seeds = [rep_seed(args.seed + 1, r) for r in range(args.reps)]
    per = Parallel(n_jobs=args.jobs)(delayed(one_rep)(args.scale, s, r, args.cf_reps, parity if r == 0 else None)
                                     for r, s in enumerate(seeds))
    bq = pd.DataFrame([x for p in per for x in p["by_quarter"]])
    ope = pd.DataFrame([x for p in per for x in p["off_policy"]])
    rules = {}
    for rule, g in bq.groupby("rule"):
        rules[rule] = {"by_quarter": {q: {c: stat(gq[c]) for c in ("expected", "realized", "holdout_estimate",
                                                                      "truth_called_from_list", "qini")}
                                      for q, gq in g.groupby("quarter")},
                       "total": {c: stat(g.groupby("seed")[c].sum()) for c in ("expected", "realized",
                                                                              "holdout_estimate", "truth_called_from_list")}}
    lr = {src: {m: stat([p["learners"][src].get(m, np.nan) for p in per])
                for m in ("T", "X", "DR", "causal_forest")} for src in ("randomized", "observational")}
    cfg = load_world_config(scale=args.scale, drifts=True)
    pl = [p["planner"] for p in per]
    base, eff = float(np.mean([x["base_rate_opp90"] for x in pl])), float(np.mean([x["effect_opp90"] for x in pl]))
    full = load_world_config(scale="full", drifts=True)
    grid = pd.concat([power_duration(e, [0.05, 0.10, 0.20], base, cycle, full.k).assign(effect=e, cycle_days=cycle)
                      for e in (0.5 * eff, eff, 2 * eff) for cycle in (90, 180)], ignore_index=True)
    out = {
        "meta": {"scale": args.scale, "n_accounts": cfg.n_accounts, "k": cfg.k, "reps": args.reps, "seed": args.seed,
                 "holdout": cfg.capacity["holdout"], "explore": cfg.capacity["explore"], "commit": commit_id(ROOT),
                 "seconds": round(time.time() - t0, 1), "peak_memory_mb_main": peak_memory_mb(),
                 "rep_seconds": stat([p["seconds"] for p in per])},
        "rules": rules,
        "off_policy": {r: {"estimate": stat(g.estimate), "truth": stat(g.truth),
                           "z": stat((g.estimate - g.truth) / g.se), "note": g.note.iloc[0]}
                       for r, g in ope.groupby("rule")},
        "learners": lr,
        "learner_rows": {k_: stat([p["learners"][k_] for p in per]) for k_ in
                         ("n_randomized", "n_randomized_held_out", "n_observational", "n_observational_called")},
        "inflation": {k_: stat([p["inflation"][k_] for p in per]) for k_ in per[0]["inflation"]},
        "overlap_propensity_uplift_top_k": {k_: stat([p["overlap"][k_] for p in per]) for k_ in ("learned", "true")},
        "spillover": {k_: stat([p["spillover"][k_] for p in per]) for k_ in per[0]["spillover"]},
        "planner": {"base_rate_opp90": base, "effect_opp90": eff, "k_full": full.k,
                    "cuped_variance_ratio": stat([x["cuped_variance_ratio"] for x in pl]),
                    "grid": grid.to_dict("records"), "sequential_first_world": pl[0]["sequential"]},
        "per_rep": [{k_: v for k_, v in p.items() if k_ != "by_quarter"} for p in per],
        "by_quarter_rows": bq.to_dict("records"),
    }
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"totals": {r: {c: round(v["total"][c]["mean"]) for c in v["total"]} for r, v in rules.items()},
                      "learners": {s: {m: round(x["mean"], 3) for m, x in d.items() if x["n"]} for s, d in lr.items()},
                      "seconds": out["meta"]["seconds"]}, default=float))


if __name__ == "__main__":
    main()

"""Monitoring Monte Carlo: detection delay and false alarms of the six monitors, and the five
retraining policies, on reduced worlds.

    python -m scripts.run_monitoring_mc --reps 100 --jobs 4

Each replicate builds a null world, one world per drift (the other drifts switched off), and one
world with every drift, all under the status quo and all read through the production feature path
of their own export. A lead model (S2) is deployed on 2024-01-01; its six monitors run every Monday
of 2024 and 2025. Detection: the first alarm on or after each drift's start. False alarms: alarm
onsets in the null world, per year. Policies: in the world with every drift, each policy decides
every Monday from the monitors of the model in force; its value is the true ARR uplift of the K
accounts that model would put in the week's queue, summed over the two years.

Rows of each replicate are kept in LEADS_DATA/monitoring/<scale>-seed<seed>/<code key>/rep-<r>.json, so
a run that stops can be resumed; the key changes with the code, so a rerun after a change starts over.
results/monitoring.json holds the summary and every row.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from leadflow.retrain import (
    ALPHA_LOOK,
    MONITORS,
    PROD,
    QUALITY_DAYS,
    REF_WEEKS,
    SCENARIOS,
    TOP_SHARE,
    run_rep,
    scenario_config,
)
from leadflow.runinfo import commit_id, peak_memory_mb, rep_folder

ROOT = Path(__file__).resolve().parents[1]
PREDICTION = ("Design 5.7, written before running: M1 rings on the tracking change (D1, benign) and not on the "
              "budget freeze (D4, harmful); M5 catches the freeze a few weeks late.")
DRIFT_KIND = {"d1_consent": "benign", "d2_paid_social": "harmful", "d3_title_optional": "benign",
              "d4_budget_freeze": "harmful", "d5_price": "harmful"}


def _one(scale: str, seed: int, rep: int, folder: str) -> list[dict]:
    os.environ.setdefault("LEADS_DUCKDB_THREADS", "1")
    path = Path(folder) / f"rep-{rep}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = run_rep(scale, seed, rep)
    path.write_text(json.dumps(rows, default=str), encoding="utf-8")
    return rows


def stat(v) -> dict:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "mcse": None, "median": None}
    return {"n": int(len(a)), "mean": float(a.mean()),
            "mcse": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None, "median": float(np.median(a))}


def share(v) -> dict:
    """Share of True with its binomial Monte Carlo standard error."""
    a = np.asarray(list(v), dtype=bool)
    if len(a) == 0:
        return {"n": 0, "share": None, "mcse": None}
    p = float(a.mean())
    return {"n": int(len(a)), "share": p, "mcse": float(np.sqrt(p * (1 - p) / len(a)))}


def summarize(df: pd.DataFrame) -> dict:
    det = df[df.kind == "detection"]
    null = det[det.scenario == "null"]
    false_alarms = {m: stat(null[null.monitor == m].false_per_year) for m in MONITORS}
    detection: dict[str, dict] = {}
    for name in SCENARIOS[1:]:
        g = det[det.scenario == name]
        detection[name] = {"kind": DRIFT_KIND[name], "start": str(scenario_config("mc", "all").drifts[name]["start"])}
        for m in MONITORS:
            h = g[g.monitor == m]
            d = h.delay_days.astype(float)
            detection[name][m] = {"detected_share": share(h.detected),
                                  "within_28d": share(d <= 28), "within_91d": share(d <= 91),
                                  "delay_days_if_detected": stat(d[h.detected]),
                                  "insufficient_weeks": stat(h.insufficient_weeks)}
    pol = df[df.kind == "policy"]
    wide = pol.pivot(index="rep", columns="policy", values="inc_arr")
    policies: dict[str, dict[str, Any]] = {p: {"inc_arr": stat(pol[pol.policy == p].inc_arr),
                    "minus_R0": stat(wide[p] - wide["R0"]) if "R0" in wide else None,
                    "compute_minutes": stat(pol[pol.policy == p].compute_minutes),
                    "n_retrain": stat(pol[pol.policy == p].n_retrain)}
                for p in sorted(pol.policy.unique())}
    best = max(policies, key=lambda p: policies[p]["inc_arr"]["mean"] or -np.inf)
    return {"false_alarms_per_year_null": false_alarms, "detection": detection, "policies": policies,
            "best_policy_by_mean_inc_arr": best}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="mc")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=34)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--project", type=int, default=100, help="reps to project the run time for")
    ap.add_argument("--out", default=str(ROOT / "results" / "monitoring.json"))
    args = ap.parse_args()
    t0 = time.time()
    folder = rep_folder("monitoring", args.scale, args.seed, Path(__file__), ROOT)
    if args.jobs == 1:
        per = [_one(args.scale, args.seed, r, str(folder)) for r in range(args.reps)]
    else:
        from joblib import Parallel, delayed

        per = Parallel(n_jobs=args.jobs)(delayed(_one)(args.scale, args.seed, r, str(folder)) for r in range(args.reps))
    df = pd.DataFrame([r for rows in per for r in rows])
    wall = time.time() - t0
    rep_seconds = df.groupby("rep").rep_seconds.max()
    cfg = scenario_config(args.scale, "all")
    out = {"meta": {"scale": args.scale, "n_accounts": cfg.n_accounts, "k": cfg.k, "reps": args.reps, "seed": args.seed,
                    "jobs": args.jobs, "commit": commit_id(ROOT), "wall_seconds": round(wall, 1),
                    "seconds_per_rep": stat(rep_seconds),
                    "projection_hours": {"reps": args.project, "jobs": args.jobs,
                                         "hours": round(args.project * float(rep_seconds.mean()) / args.jobs / 3600, 2)},
                    "peak_memory_mb_main": peak_memory_mb()},
           "design": {"production": [str(PROD[0]), str(PROD[1])], "deployed": str(PROD[0]),
                      "reference_weeks": REF_WEEKS, "quality_window_days": QUALITY_DAYS, "top_share": TOP_SHARE,
                      "alpha_per_weekly_look": ALPHA_LOOK, "m5_alpha_over_all_looks": 0.05,
                      "partial_label": "opportunity created within 30 days (the simulated CRM records no meetings)",
                      "prediction": PREDICTION},
           "summary": summarize(df), "rows": df.to_dict("records")}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"meta": out["meta"], "best_policy": out["summary"]["best_policy_by_mean_inc_arr"]}, default=str))


if __name__ == "__main__":
    main()

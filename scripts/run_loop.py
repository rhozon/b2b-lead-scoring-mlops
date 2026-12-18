"""Feedback loop: the uplift rule refitted each quarter only on the data it generated, with 0%, 5%,
10% and 20% of the weekly capacity given to random exploration, on common worlds.

    python -m scripts.run_loop --scale pilot --reps 20 --explore 0 0.05 0.10 0.20 --jobs 4

Writes results/loop.json: by exploration share and quarter, the Qini against the true ARR uplift,
the true incremental ARR (expected and realized against no calls), the cost of exploration and of
the holdout, and the holdout's own estimate of the rule's incremental ARR; plus the exploration
check (Qini of the 8th quarter with 10% exploration minus without, paired by world) beside the
loop prediction it replaced.

    python -m scripts.run_loop --controls holdout --explore 0.05 0.10 0.20

Exploratory diagnostic: the same loop, worlds and seeds with the uplift rule learning from a
different set of controls (leadflow.loop.choose_controls); writes results/loop_controls_<name>.json
with each quarter's Qini paired against the same world in results/loop.json.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from leadflow.loop import holdout_value, run_loop
from leadflow.policies import NoCall
from leadflow.rng import rep_seed
from leadflow.runinfo import commit_id, peak_memory_mb
from leadflow.truth import realized_by_quarter
from leadflow.world import HORIZON, World, load_world_config

ROOT = Path(__file__).resolve().parents[1]
START = date(2024, 1, 1)
CHECK_EXPLORE = (0.10, 0.0)
CRITERION = ("After 8 production quarters, the Qini of the uplift rule with explore = 0.10 minus the Qini "
             "with explore = 0, paired on the same worlds and averaged over the weeks of the 8th quarter, "
             "is above zero by more than 2 MCSE.")


DIAGNOSTIC = ("Exploratory, written before running: the uplift rule learns from the called and explored "
              "accounts against the holdout accounts only (controls: holdout) or the explored against the holdout "
              "(controls: explored_vs_holdout), on the same worlds and seeds as results/loop.json. Read: the "
              "8th-quarter Qini at explore 0.10 minus the same world's Qini in results/loop.json, paired; above zero "
              "by more than 2 MCSE supports the hypothesis that contaminated controls hold the rule back; within 2 "
              "MCSE does not support it at this scale; below zero by more than 2 MCSE means the clean controls are "
              "too few to learn from. No result changes the checks or the world.")


def one_rep(scale: str, seed: int, explores: list[float], quarters: int, controls: str = "all") -> list[dict]:
    t0 = time.time()
    cfg = load_world_config(scale=scale, drifts=True)
    w = World(cfg, seed)
    end = (pd.Period(START, "Q") + quarters - 1).end_time.date()
    base = realized_by_quarter(w.run(NoCall(), START, end), START, end)
    as_of = end + timedelta(weeks=HORIZON)
    rows = []
    for ex in explores:
        res = run_loop(w, "uplift", explore=ex, quarters=quarters, holdout=cfg.capacity["holdout"], seed=seed, n_jobs=1,
                       controls=controls)  # type: ignore[arg-type]
        real = realized_by_quarter(res.log.run, START, end) - base
        wk = res.weekly
        for q, g in wk.groupby("quarter"):
            weeks = [x.date() for x in g.week]
            est = holdout_value(res.log, as_of, weeks)
            rows.append({"seed": seed, "explore": ex, "quarter": q, "qini": float(g.qini.mean()),
                         "inc_arr": float(g.inc_arr.sum()), "realized": float(real[pd.Period(q)]),
                         "explore_cost": float(g.explore_cost.sum()), "holdout_cost": float(g.holdout_cost.sum()),
                         "holdout_estimate": est.value, "holdout_estimate_se": est.se,
                         "n_called": int(g.n_called.sum()), "n_explore": int(g.n_explore.sum()),
                         "models": "; ".join(f"{d}: {m}" for d, m in res.log.models.items())})
    for r in rows:
        r["seconds"] = round(time.time() - t0, 1)
    return rows


def stat(v) -> dict:
    a = np.asarray(v, dtype=float)
    return {"mean": float(a.mean()), "mcse": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None,
            "min": float(a.min()), "max": float(a.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="pilot")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quarters", type=int, default=8)
    ap.add_argument("--explore", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.20])
    ap.add_argument("--controls", choices=["all", "holdout", "explored_vs_holdout"], default="all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--paired-with", default=str(ROOT / "results" / "loop.json"),
                    help="run with every eligible account as control, to pair the diagnostic with")
    args = ap.parse_args()
    out_path = Path(args.out) if args.out else ROOT / "results" / (
        "loop.json" if args.controls == "all" else f"loop_controls_{args.controls}.json")
    t0 = time.time()
    seeds = [rep_seed(args.seed, r) for r in range(args.reps)]
    per = Parallel(n_jobs=args.jobs)(delayed(one_rep)(args.scale, s, args.explore, args.quarters, args.controls)
                                     for s in seeds)
    df = pd.DataFrame([r for rows in per for r in rows])
    cols = ["qini", "inc_arr", "realized", "explore_cost", "holdout_cost", "holdout_estimate"]
    by = {str(ex): {q: {c: stat(g[c]) for c in cols} for q, g in d.groupby("quarter")}
          for ex, d in df.groupby("explore")}
    last = sorted(df.quarter.unique())[-1]
    if args.controls != "all":
        main_rows = pd.DataFrame(json.loads(Path(args.paired_with).read_text(encoding="utf-8"))["per_rep"])
        pair = df.merge(main_rows[["seed", "explore", "quarter", "qini"]], on=["seed", "explore", "quarter"],
                        suffixes=("", "_all_controls"), validate="one_to_one")
        diag: dict = {"label": "exploratory", "controls": args.controls, "criterion": DIAGNOSTIC, "quarter": last,
                      "by_explore": {}}
        for ex, d in pair.groupby("explore"):
            diff = {q: stat(g.qini - g.qini_all_controls) for q, g in d.groupby("quarter")}
            diag["by_explore"][str(ex)] = {"qini": {q: stat(g.qini) for q, g in d.groupby("quarter")},
                                           "minus_all_controls": diff}
        if 0.10 in set(pair.explore):
            s = diag["by_explore"]["0.1"]["minus_all_controls"][last]
            diag["reading"] = ("supports" if s["mean"] > 2 * s["mcse"] else
                               "too few clean controls" if s["mean"] < -2 * s["mcse"] else "not supported")
        out = {"meta": {"scale": args.scale, "reps": args.reps, "seed": args.seed, "quarters": args.quarters,
                        "explore": args.explore, "controls": args.controls, "commit": commit_id(ROOT),
                        "seconds": round(time.time() - t0, 1), "peak_memory_mb_main": peak_memory_mb()},
               "by_explore": by, "diagnostic": diag, "per_rep": df.to_dict("records")}
        out_path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
        print(json.dumps({"reading": diag.get("reading"), "seconds": out["meta"]["seconds"]}, default=float))
        return
    check: dict = {"criterion": CRITERION, "quarter": last}
    if set(CHECK_EXPLORE) <= set(args.explore):
        q8 = df[df.quarter == last].pivot(index="seed", columns="explore", values="qini")
        diff = q8[CHECK_EXPLORE[0]] - q8[CHECK_EXPLORE[1]]
        s = stat(diff)
        check.update({"qini_explore_010": stat(q8[CHECK_EXPLORE[0]]), "qini_explore_0": stat(q8[CHECK_EXPLORE[1]]),
                      "difference": s, "pass": bool(s["mcse"] is not None and s["mean"] > 2 * s["mcse"])})
    pilot = ROOT / "results" / "pilot.json"
    original = json.loads(pilot.read_text(encoding="utf-8"))["checks"]["3_loop_qini_falls"] if pilot.exists() else None
    cfg = load_world_config(scale=args.scale, drifts=True)
    out = {"meta": {"scale": args.scale, "n_accounts": cfg.n_accounts, "k": cfg.k, "reps": args.reps,
                    "seed": args.seed, "quarters": args.quarters, "explore": args.explore,
                    "holdout": cfg.capacity["holdout"], "commit": commit_id(ROOT),
                    "seconds": round(time.time() - t0, 1), "peak_memory_mb_main": peak_memory_mb()},
           "by_explore": by, "check_3_revised": check, "check_3_original": original,
           "per_rep": df.to_dict("records")}
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"check": check, "seconds": out["meta"]["seconds"]}, default=float))


if __name__ == "__main__":
    main()

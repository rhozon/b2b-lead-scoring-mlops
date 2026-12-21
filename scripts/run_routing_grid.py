"""Routing grid for the app's simulator: incremental ARR of three routing rules over weekly capacity K
and exploration share, as the holdout estimates it and as it truly is.

    python -m scripts.run_routing_grid --scale mc --reps 20 --jobs 4

Rules: points (the legacy points, never refitted), propensity (S2 on the chance of an opportunity,
refitted each quarter) and uplift (T-learner on ARR from the randomized rows, refitted each quarter).
Each rule runs 2024-2025 production in the same world at each K (half to twice the scale's K) and
each exploration share, with the 10% holdout. Estimated: the holdout estimate of the incremental
ARR of the accounts called from the rule's list. Truth: the true ARR uplift of those same accounts
(and, as truth_inc_arr_all, of every account called or explored). Common random numbers: within a
replicate every cell shares one world seed.

Rows of each replicate go to LEADS_DATA/routing/<scale>-seed<seed>/<code key>/rep-<r>.json (a stopped
run resumes; after a change of code the key is new and it starts over); results/routing_grid.json holds
the grid means, their Monte Carlo errors and every row.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from leadflow.loop import holdout_value, propensity_rule, run_production, static_rule, uplift_rule
from leadflow.rng import rep_seed, stream
from leadflow.runinfo import commit_id, peak_memory_mb, rep_folder
from leadflow.scoring import account_features
from leadflow.truth import true_uplift
from leadflow.world import HORIZON, World, load_world_config

ROOT = Path(__file__).resolve().parents[1]
START, END = date(2024, 1, 1), date(2025, 12, 31)
AS_OF = END + timedelta(weeks=HORIZON)
K_MULT = (0.5, 0.75, 1.0, 1.5, 2.0)
EXPLORE = (0.0, 0.05, 0.10, 0.20)
RULES = ("points", "propensity", "uplift")


def make_rule(name: str, explore: float, holdout: float, seed: int):
    if name == "points":
        ties = stream(seed, "points-ties")
        return static_rule(lambda el: el.points + 1e-6 * ties.random(len(el)), lambda st, el: el, explore, holdout,
                           name="points")
    if name == "propensity":
        return propensity_rule(account_features, explore, holdout, seed=seed, n_jobs=1)
    return uplift_rule(account_features, explore, holdout, seed=seed, n_jobs=1)


def grid_k(base_k: int, mult: tuple[float, ...] = K_MULT) -> list[int]:
    return sorted({max(2, round(base_k * m)) for m in mult})


def one_rep(scale: str, seed: int, rep: int, rules: tuple[str, ...] = RULES, k_mult: tuple[float, ...] = K_MULT,
            explore: tuple[float, ...] = EXPLORE) -> list[dict]:
    s = rep_seed(seed, rep)
    cfg = load_world_config(scale=scale, drifts=True)
    holdout = cfg.capacity["holdout"]
    rows = []
    for k in grid_k(cfg.k, k_mult):
        t0 = time.time()
        w = World(cfg.model_copy(update={"k": k}), s)
        for name in rules:
            for ex in explore:
                log = run_production(w, make_rule(name, ex, holdout, s), "Q", START, END)
                weeks = log.weeks("production")
                est = holdout_value(log, AS_OF, weeks)
                called = all_picks = 0.0
                for x in weeks:
                    tu = true_uplift(log.run, x)
                    sel = log.selections[x]
                    called += float(tu.reindex(sel.called).sum())
                    all_picks += float(tu.reindex(list(sel.called) + list(sel.explore)).sum())
                rows.append({"rep": rep, "seed": s, "k": k, "rule": name, "explore": ex, "estimated": est.value,
                             "estimated_se": est.se, "truth_inc_arr": called, "truth_inc_arr_all": all_picks,
                             "seconds": round(time.time() - t0, 1)})
                t0 = time.time()
    return rows


def _one(scale: str, seed: int, rep: int, folder: str) -> list[dict]:
    os.environ.setdefault("LEADS_DUCKDB_THREADS", "1")
    path = Path(folder) / f"rep-{rep}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = one_rep(scale, seed, rep)
    path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def summarize(df: pd.DataFrame) -> dict:
    ks = sorted(df.k.unique().tolist())
    exs = sorted(df.explore.unique().tolist())
    out: dict = {"k": ks, "explore": exs, "policies": {}}
    for rule in sorted(df.rule.unique()):
        g = df[df.rule == rule]
        block = {}
        for col in ("estimated", "truth_inc_arr", "truth_inc_arr_all"):
            mean = g.pivot_table(index="k", columns="explore", values=col, aggfunc="mean").reindex(index=ks, columns=exs)
            sd = g.pivot_table(index="k", columns="explore", values=col, aggfunc="std").reindex(index=ks, columns=exs)
            n = g.pivot_table(index="k", columns="explore", values=col, aggfunc="count").reindex(index=ks, columns=exs)
            block[col] = mean.to_numpy().tolist()
            block[f"{col}_mcse"] = (sd / np.sqrt(n)).to_numpy().tolist()
        out["policies"][rule] = block
    return out


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="mc")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=3207)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "routing_grid.json"))
    args = ap.parse_args()
    t0 = time.time()
    folder = rep_folder("routing", args.scale, args.seed, Path(__file__), ROOT)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        parts = list(ex.map(_one, [args.scale] * args.reps, [args.seed] * args.reps, range(args.reps),
                            [str(folder)] * args.reps))
    df = pd.DataFrame([r for p in parts for r in p])
    cfg = load_world_config(scale=args.scale, drifts=True)
    out = {"meta": {"scale": args.scale, "n_accounts": cfg.n_accounts, "base_k": cfg.k, "reps": args.reps,
                    "seed": args.seed, "holdout": cfg.capacity["holdout"], "rules": list(RULES),
                    "estimated": "holdout estimate of the incremental ARR of the accounts called from the list",
                    "truth_inc_arr": "true ARR uplift of those accounts; truth_inc_arr_all adds the explored ones",
                    "commit": commit_id(ROOT), "seconds": round(time.time() - t0, 1),
                    "peak_memory_mb_main": peak_memory_mb()},
           **summarize(df), "rows": df.to_dict(orient="records")}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["meta"]))


if __name__ == "__main__":
    main()

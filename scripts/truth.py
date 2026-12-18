"""Truth by intervention on replicate worlds: policy values by quarter of production and drift harm.

    python -m scripts.truth --scale full --reps 20 --jobs 3

Writes results/truth/policy_values.json, results/truth/drift_truth.json and results/truth/meta.json.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from leadflow.policies import LegacyPoints, OracleTopK, RandomPolicy
from leadflow.rng import rep_seed
from leadflow.truth import drift_truth, policy_values
from leadflow.types import RoutingPolicy
from leadflow.world import load_world_config

ROOT = Path(__file__).resolve().parents[1]


def _commit() -> str:
    import subprocess

    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "leadflow", "scripts"],
                               cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+uncommitted" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="full")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_world_config(scale=args.scale, drifts=True)
    out = ROOT / "results" / "truth"
    out.mkdir(parents=True, exist_ok=True)

    policies: dict[str, RoutingPolicy] = {
        "random": RandomPolicy(),
        "legacy_points": LegacyPoints(cutoff=cfg.legacy["cutoff"], cherry_pick=cfg.legacy["cherry_pick"]),
        "oracle_p_called": OracleTopK("p_called"),
        "oracle_uplift_arr": OracleTopK("uplift_arr"),
    }
    pv = policy_values(cfg, args.seed, policies, args.reps, n_jobs=args.jobs)
    t_pv = time.time() - t0
    per = pv["per_rep"]
    tot = per.groupby(["policy", "seed"])["realized"].sum().unstack("policy")
    diff = tot["oracle_uplift_arr"] - tot["oracle_p_called"]
    (out / "policy_values.json").write_text(json.dumps({
        "unit": "US$ of incremental won ARR over no calls, 2024-01-01 to 2025-12-31 (last quarter takes the 26-week tail)",
        "k": cfg.k, "reps": args.reps,
        "realized_total": _records(pv["realized_total"]), "expected_total": _records(pv["expected_total"]),
        "by_quarter": _records(pv["by_quarter"]),
        "oracle_uplift_minus_oracle_propensity": {"mean": float(diff.mean()),
                                                  "mcse": float(diff.std(ddof=1) / np.sqrt(len(diff)))},
        "per_rep": _records(per),
    }, indent=2), encoding="utf-8")

    inner = 1 if args.jobs > 1 else 4
    seeds = [rep_seed(args.seed, r) for r in range(args.reps)]
    ev = Parallel(n_jobs=args.jobs)(delayed(drift_truth)(cfg, s, 8, inner) for s in seeds)
    rows = pd.DataFrame([{**asdict(e), "seed": s} for s, evs in zip(seeds, ev, strict=True) for e in evs])
    summary = []
    for name, g in rows.groupby("name", sort=False):
        n = len(g)
        summary.append({
            "name": name, "start": str(g.start.iloc[0]), "kind": g.kind.iloc[0], "note": g.note.iloc[0],
            "harm_auc": float(g.harm_auc.mean()), "harm_auc_mcse": float(g.harm_auc.std(ddof=1) / np.sqrt(n)),
            "harm_oe": float(g.harm_oe.mean()), "harm_oe_mcse": float(g.harm_oe.std(ddof=1) / np.sqrt(n)),
        })
    rows["start"] = rows.start.astype(str)
    (out / "drift_truth.json").write_text(json.dumps({
        "definition": "harm to the 2023 champion over the 8 weeks after each start, against a twin world where "
                      "only that drift is neutralized: harm_auc = true AUC twin - factual; harm_oe = log(O/E "
                      "factual / twin) in the hit segment minus the same in the other accounts (pooled when the "
                      "drift has no segment)",
        "events": summary, "per_rep": _records(rows),
    }, indent=2), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "scale": args.scale, "n_accounts": cfg.n_accounts, "k": cfg.k, "seed": args.seed, "reps": args.reps,
        "config_hash": cfg.config_hash, "commit": _commit(),
        "seconds": {"policy_values": round(t_pv, 1), "total": round(time.time() - t0, 1)},
    }, indent=2), encoding="utf-8")
    print(json.dumps({"realized_total": _records(pv["realized_total"]), "drift": summary,
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()

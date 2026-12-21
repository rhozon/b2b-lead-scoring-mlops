"""Why M5 stayed silent on the budget freeze (D4): a diagnostic run after the monitoring Monte Carlo.

    python -m scripts.run_m5_diagnostic --reps 10 --jobs 4

Declared before running: the first ten worlds of the monitoring Monte Carlo (seed 34), the D4 world
and its null twin, the null world's model deployed on 2024-01-01 and never retrained, the monitors
unchanged. On two Mondays (the first 91 days after the start, and the last production Monday) it
reads (a) the freeze's true effect on the 30-day label among top-list first entries after the start,
the same accounts and weeks labelled in the D4 world and in its null twin; (b) M5's own decision,
split into the excess miss rate it saw and the excess it needed; (c) how many of the hit sectors'
labelled first entries fall after the start.

Rows of each replicate are kept in LEADS_DATA/m5_diagnostic/<scale>-seed<seed>/<code key>/rep-<r>.json,
so a run that stops can be resumed; the key changes with the code, so a rerun after a change starts
over. results/m5_diagnostic.json holds the summary and every row.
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

from leadflow.diagnostics import entries_around, m5_margin, matched_drop
from leadflow.retrain import (
    PROD,
    WorldData,
    _first_entries,
    _first_entry_rows,
    deploy,
    scenario_config,
    weekly_states,
)
from leadflow.runinfo import commit_id, peak_memory_mb, rep_folder
from scripts.run_monitoring_mc import share, stat

ROOT = Path(__file__).resolve().parents[1]
DRIFT = "d4_budget_freeze"
HORIZON = 30
DECLARED = ("Declared before running, after the monitoring Monte Carlo found M5 silent on the budget freeze: "
            "the first ten worlds of that run, the D4 world and its null twin, the null world's model never "
            "retrained, the monitors unchanged. Reading fixed in advance: a clear true drop with the excess seen "
            "below the excess needed in every world means M5 lacked power at that sample size; a drop near zero "
            "means the 30-day label among top accounts barely moves under the freeze. The prediction stays failed "
            "either way.")


def checkpoints(mondays: list[date], start: date) -> list[date]:
    """The first Monday 91 days or more after `start`, and the last Monday."""
    return [next(d for d in mondays if d >= start + timedelta(days=91)), mondays[-1]]


def _twin_labels(twin: WorldData, rows: pd.DataFrame) -> np.ndarray:
    """The `HORIZON`-day label of each (account, week) of `rows` in the twin world."""
    out = np.full(len(rows), np.nan)
    for w, idx in rows.groupby("week").groups.items():
        pos = np.asarray(idx)
        out[pos] = twin.y_account(w, HORIZON).reindex(rows.account_id.to_numpy()[pos]).to_numpy(dtype=float)
    return out


def run_rep(scale: str, seed: int, rep: int) -> list[dict]:
    from leadflow.rng import rep_seed

    t0 = time.time()
    s = rep_seed(seed, rep)
    cfg = scenario_config(scale, DRIFT)
    start = date.fromisoformat(str(cfg.drifts[DRIFT]["start"]))
    hit = [str(x) for x in cfg.drifts[DRIFT]["sectors"]]
    null = WorldData(scenario_config(scale, "null"), s)
    dep0 = deploy(null, PROD[0], s)
    wd = WorldData(cfg, s, base=null, reuse_before=start)
    dep = dep0.rebase(start)
    out = []
    for cp in checkpoints(wd.prod, start):
        weeks = wd.weeks_between(dep.deployed, cp - timedelta(days=HORIZON))
        rows = _first_entry_rows(wd, dep, weeks, HORIZON)
        stream = _first_entries(wd, dep, weeks, HORIZON)
        labelled = rows.y.to_numpy(dtype=float)
        if not np.array_equal(1.0 - labelled[np.isfinite(labelled)], stream.loss.to_numpy(dtype=float)):
            raise RuntimeError("the entry rows do not reproduce M5's target stream")
        m5 = next(st for st in weekly_states(wd, dep, cp) if st.name == "m5")
        m5_twin = next(st for st in weekly_states(null, dep0, cp) if st.name == "m5")
        post = rows[pd.to_datetime(rows.week) >= pd.Timestamp(start)].reset_index(drop=True)
        out.append({"rep": rep, "seed": s, "checkpoint": str(cp), "start": str(start), "hit_sectors": hit,
                    "drop": matched_drop(post.y.to_numpy(dtype=float), _twin_labels(null, post),
                                         post.naics2.to_numpy(), hit),
                    "entries": entries_around(rows, start, hit), "m5_alarm": bool(m5.alarm),
                    "m5_twin_alarm": bool(m5_twin.alarm), "m5": m5_margin(m5), "m5_twin": m5_margin(m5_twin)})
    for r in out:
        r["rep_seconds"] = round(time.time() - t0, 1)
    return out


def _one(scale: str, seed: int, rep: int, folder: str) -> list[dict]:
    os.environ.setdefault("LEADS_DUCKDB_THREADS", "1")
    path = Path(folder) / f"rep-{rep}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = run_rep(scale, seed, rep)
    path.write_text(json.dumps(rows, default=str), encoding="utf-8")
    return rows


def summarize(rows: list[dict]) -> dict:
    """Per checkpoint, over worlds: the paired drop of the label (hit sectors, rest, all), the share of
    the hit sectors' entries after the start, and M5's excess seen and needed for every group it
    tracked in every world (the hit sectors one by one, and the pooled stream)."""
    out: dict[str, dict] = {}
    for cp in sorted({r["checkpoint"] for r in rows}):
        g = [r for r in rows if r["checkpoint"] == cp]
        hit = g[0]["hit_sectors"]
        s: dict = {"worlds": len(g), "m5_alarm": share(r["m5_alarm"] for r in g),
                   "m5_twin_alarm": share(r["m5_twin_alarm"] for r in g)}
        for part in ("hit", "rest", "all"):
            s[f"drop_{part}"] = {k: stat(r["drop"][part][k] for r in g) for k in ("drop", "rate_twin", "rate_drift", "n")}
        s["entries_after_share"] = stat(r["entries"]["share_after"] for r in g)
        s["entries_after"] = stat(r["entries"]["after"] for r in g)
        s["entries_before"] = stat(r["entries"]["before"] for r in g)
        s["diluted_shift"] = stat((r["entries"]["share_after"] or 0.0) * (r["drop"]["hit"]["drop"] or 0.0) for r in g)
        for side in ("m5", "m5_twin"):
            for grp in [*hit, "all"]:
                have = [r[side][grp] for r in g if grp in r[side]]
                s[f"{side}_{grp}"] = {"tracked": len(have),
                                      **{k: stat(v[k] for v in have) for k in
                                         ("n_target", "source_risk", "target_risk", "excess_seen", "excess_needed")},
                                      "rings": share(v["rings"] for v in have),
                                      "seen_below_needed": share(v["excess_seen"] < v["excess_needed"] for v in have)}
        out[cp] = s
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="mc")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=34)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "m5_diagnostic.json"))
    args = ap.parse_args()
    t0 = time.time()
    folder = rep_folder("m5_diagnostic", args.scale, args.seed, Path(__file__), ROOT)
    if args.jobs == 1:
        per = [_one(args.scale, args.seed, r, str(folder)) for r in range(args.reps)]
    else:
        from joblib import Parallel, delayed

        per = Parallel(n_jobs=args.jobs)(delayed(_one)(args.scale, args.seed, r, str(folder)) for r in range(args.reps))
    rows = [r for rep in per for r in rep]
    out = {"meta": {"scale": args.scale, "reps": args.reps, "seed": args.seed, "jobs": args.jobs,
                    "commit": commit_id(ROOT), "wall_seconds": round(time.time() - t0, 1),
                    "seconds_per_rep": stat(max(r["rep_seconds"] for r in rep) for rep in per),
                    "peak_memory_mb_main": peak_memory_mb()},
           "declared": DECLARED, "label_horizon_days": HORIZON, "summary": summarize(rows), "rows": rows}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out["meta"], default=str))


if __name__ == "__main__":
    main()

"""Write app/data.json for the browser app.

    python -m scripts.export_app --deploy-report deploy_report.json --ci-run <url> --promote-pr <url>

Two blocks are computed here (and kept in LEADS_DATA/app/, so a rerun only rebuilds the file;
--recompute computes them again):

- the sales-queue sample: a pilot world (seed 32) runs 2024-2025 with the uplift rule (the
  configured exploration and holdout); a lead scorer (S2) is trained for 2024-01-01 on that world's
  export; the eligible accounts of the last decision week of October 2025 are ranked by account
  score, with the uplift rule's estimate that week and the true uplift;
- the monitoring timeline (leadflow.retrain.timeline, mc scale, seed 34, replicate 0: the first world
  of the monitoring study).

The funnel, the routing grid and the monitoring study come from results/; a study that has not run
leaves its block null. Whether the Kubeflow pipeline ran on a cluster is read from results/ci_kfp.json,
the report of the kubeflow workflow.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

from leadflow.anchors import data_dir
from leadflow.export import build, export, queue_sample, strict_json

ROOT = Path(__file__).resolve().parents[1]
START, END = date(2024, 1, 1), date(2025, 12, 31)
QUEUE_WEEK = date(2025, 10, 27)
QUEUE_SEED = 32
TIMELINE = ("mc", 34, 0)


def compute_queue(jobs: int) -> dict:
    from leadflow.features import attach_raw
    from leadflow.loop import run_production, uplift_rule
    from leadflow.scoring import account_features
    from leadflow.tasks import train_scorer
    from leadflow.world import World, _sf_account, load_world_config

    cfg = load_world_config(scale="pilot", drifts=True)
    w = World(cfg, QUEUE_SEED)
    rule = uplift_rule(account_features, cfg.capacity["explore"], cfg.capacity["holdout"], seed=QUEUE_SEED, n_jobs=jobs)
    log = run_production(w, rule, "Q", START, END)
    con = attach_raw(log.run.raw_full(), materialize=True)
    scorer, _ = train_scorer(con, START, seed=QUEUE_SEED, n_jobs=jobs, version=f"pilot-seed{QUEUE_SEED}",
                             with_references=False)
    week = max(d for d in log.scores if d <= QUEUE_WEEK)
    est = log.scores[week].copy()
    est.index = [_sf_account(int(a)) for a in est.index]
    q = queue_sample(con, scorer, week, run=log.run, n=200, k=cfg.k, est_uplift=lambda f: est)
    q["world"] = f"pilot-seed{QUEUE_SEED}"
    q["rule"] = {"name": "uplift", "explore": cfg.capacity["explore"], "holdout": cfg.capacity["holdout"]}
    return q


def compute_timeline() -> dict:
    from leadflow.retrain import timeline

    return timeline(*TIMELINE)


def kfp_block(path: Path) -> dict:
    """The Kubeflow run for the architecture tab: executed only when every run in the report succeeded."""
    if not path.exists():
        return {"kfp_executed": False, "kfp_run": None}
    rep = json.loads(path.read_text(encoding="utf-8"))
    done = bool(rep["runs"]) and all(r["state"] == "SUCCEEDED" and not r["problems"] for r in rep["runs"])
    return {"kfp_executed": done, "kfp_run": rep["run"]}


def _cached(path: Path, make, recompute: bool) -> dict:
    if path.exists() and not recompute:
        return json.loads(path.read_text(encoding="utf-8"))
    t0 = time.time()
    obj = json.loads(strict_json(make()))
    obj["seconds"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return obj


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deploy-report", type=Path, default=None)
    ap.add_argument("--ci-run", default=None)
    ap.add_argument("--promote-pr", default=None, help="URL of the promote workflow run (the gate run by hand on challenger v2)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "app" / "data.json")
    args = ap.parse_args(argv)
    folder = data_dir() / "app"
    folder.mkdir(parents=True, exist_ok=True)
    queue = _cached(folder / "queue.json", lambda: compute_queue(args.jobs), args.recompute)
    tl = _cached(folder / "timeline.json", compute_timeline, args.recompute)
    report = json.loads(args.deploy_report.read_text(encoding="utf-8")) if args.deploy_report else None
    data = build(ROOT, queue, tl, report, args.ci_run, args.promote_pr)
    data["ci"].update(kfp_block(ROOT / "results" / "ci_kfp.json"))
    size = export(args.out, data)
    print(json.dumps({"out": str(args.out), "bytes": size, "queue_seconds": queue.get("seconds"),
                      "timeline_seconds": tl.get("seconds")}))


if __name__ == "__main__":
    main()

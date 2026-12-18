"""Command line entry points: the tasks the DAGs run, callable without an orchestrator.

    python -m leadflow.cli daily --date 2024-03-04
    python -m leadflow.cli weekly-monitor --date 2024-03-04
    python -m leadflow.cli retrain --date 2024-07-01 --register
    python -m leadflow.cli export-model --version 1 --out dist
    python -m leadflow.cli funnel --scale full --seed 32

Tasks read the raw export of a world (LEADS_DATA/raw/<scale>-seed<seed>/, or --raw). The model is
--model (an MLflow model folder, its zip or a scorer file), else LEADS_MODEL_DIR, else the
registry's champion. `daily` scores the eligible leads, writes them back to the CRM when --crm-url
is given, and writes scores_<date>.parquet and queue_<date>.csv; `weekly-monitor` writes
monitor_<date>.json; `retrain` trains a challenger, runs the promotion gate against the champion
and writes promotion_<date>.json (with --register it is logged and registered; with no champion it
is trained and registered without a gate, which is how the first champion is made).

`funnel` builds the staging views and writes results/funnel.json (stage conversion, time to
opportunity, pipeline by campaign) and results/matching.json (lead-to-account matching against the
world's hidden key: evaluation only).
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .anchors import data_dir
from .features import attach_raw, ensure_matches
from .funnel import funnel_tables, pipeline_by_campaign
from .runinfo import commit_id, peak_memory_mb
from .scorer import LeadScorer, load_scorer

ROOT = Path(__file__).resolve().parents[1]


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def hidden_lead_key(scale: str, seed: int) -> pd.DataFrame:
    """The world's true account of every lead record. Read only by evaluation code."""
    from .world import World, _sf_account, load_world_config

    p = World(load_world_config(scale=scale, drifts=True), seed).people()
    return pd.DataFrame({"lead_id": p.Id.to_numpy(),
                         "true_account_id": [_sf_account(int(a)) for a in p.true_account_id]})


def funnel(scale: str, seed: int, raw: Path | None = None) -> dict:
    from .matching import matching_report

    t0 = time.time()
    world_id = f"{scale}-seed{seed}"
    folder = raw or data_dir() / "raw" / world_id
    if not (folder / "crm_lead.parquet").exists():
        raise FileNotFoundError(f"{folder}: run python -m scripts.world --scale {scale} --seed {seed} first")
    con = attach_raw(folder)
    ensure_matches(con)
    tables = funnel_tables(con)
    pipe = pipeline_by_campaign(con)
    meta: dict[str, object] = {"world_id": world_id, "commit": commit_id(ROOT)}
    out = {"meta": meta, "summary": _records(tables["summary"])[0],
           **{k: _records(tables[k]) for k in ("by_source", "by_cohort_month", "by_naics2", "km")},
           "pipeline_by_campaign": _records(pipe),
           "notes": {"windows": "rates use leads old enough at the data cut to have the full 90 or 180 days",
                     "attribution": "first and last touch credit is bookkeeping, not an effect; the holdout gives "
                                    "the incremental number"}}
    matched = con.execute("select lead_id, account_id, method from lead_account_match").df()
    rep = matching_report(matched, hidden_lead_key(scale, seed))
    meta["seconds"] = round(time.time() - t0, 1)
    meta["peak_memory_mb"] = peak_memory_mb()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "funnel.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (ROOT / "results" / "matching.json").write_text(json.dumps({"meta": meta, **rep}, indent=2), encoding="utf-8")
    return {"summary": out["summary"], "matching": {k: rep[k] for k in ("precision", "recall", "unmatched_share")},
            **meta}


def resolve_scorer(path: Path | None, required: bool = True) -> LeadScorer | None:
    """--model, else LEADS_MODEL_DIR, else the registry's champion."""
    if path is not None:
        return load_scorer(path)
    if os.environ.get("LEADS_MODEL_DIR"):
        return load_scorer(os.environ["LEADS_MODEL_DIR"])
    from .registry import MODEL_NAME, _mlflow

    mlflow = _mlflow()
    try:
        local = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{MODEL_NAME}@champion",
                                                    dst_path=tempfile.mkdtemp(prefix="champion_"))
    except Exception as e:
        if required:
            raise SystemExit(f"no model: pass --model, set LEADS_MODEL_DIR or register a champion ({e})") from e
        return None
    return load_scorer(local)


def _connect(args) -> duckdb.DuckDBPyConnection:
    folder = args.raw or data_dir() / "raw" / f"{args.scale}-seed{args.seed}"
    if not (Path(folder) / "crm_lead.parquet").exists():
        raise SystemExit(f"{folder}: no raw export (python -m scripts.world --scale {args.scale} --seed {args.seed})")
    return attach_raw(folder, materialize=True)


def _out(args) -> Path:
    out = Path(args.out or data_dir() / "runs")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _k(args) -> int:
    from .world import load_world_config

    return args.k or load_world_config(scale=args.scale, drifts=True).k


def main(argv: list[str] | None = None) -> None:
    from . import tasks

    ap = argparse.ArgumentParser(prog="leadflow")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("funnel", help="funnel analytics and matching report from a raw export")
    f.add_argument("--scale", default="full")
    f.add_argument("--seed", type=int, default=32)
    f.add_argument("--raw", type=Path, default=None)
    for name, text in (("daily", "score eligible leads, write back to the CRM, write the sales queue"),
                       ("weekly-monitor", "label-free monitors against the model's references"),
                       ("retrain", "train a challenger and run the promotion gate")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--date", type=date.fromisoformat, required=True)
        p.add_argument("--scale", default="full")
        p.add_argument("--seed", type=int, default=32)
        p.add_argument("--raw", type=Path, default=None)
        p.add_argument("--model", type=Path, default=None)
        p.add_argument("--out", type=Path, default=None)
        p.add_argument("--k", type=int, default=None)
        if name == "daily":
            p.add_argument("--crm-url", default=None)
        if name == "retrain":
            p.add_argument("--jobs", type=int, default=4)
            p.add_argument("--register", action="store_true")
            p.add_argument("--alias", choices=["challenger", "champion"], default="challenger")
    e = sub.add_parser("export-model", help="zip a registered model version (the release asset)")
    e.add_argument("--version", type=int, required=True)
    e.add_argument("--out", type=Path, default=Path("dist"))
    args = ap.parse_args(argv)

    if args.cmd == "funnel":
        print(json.dumps(funnel(args.scale, args.seed, args.raw), default=str))
    elif args.cmd == "daily":
        scorer = resolve_scorer(args.model)
        assert scorer is not None
        res = tasks.daily(_connect(args), args.date, scorer, _out(args), _k(args), crm_url=args.crm_url)
        print(json.dumps(res, default=str))
    elif args.cmd == "weekly-monitor":
        scorer = resolve_scorer(args.model)
        assert scorer is not None
        res = tasks.weekly_monitor(_connect(args), args.date, scorer)
        path = _out(args) / f"monitor_{args.date}.json"
        path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        print(json.dumps({"report": str(path), "alarms": res["alarms"]}))
    elif args.cmd == "retrain":
        con = _connect(args)
        champion = resolve_scorer(args.model, required=False)
        if champion is None:
            chal, _ = tasks.train_scorer(con, args.date, seed=args.seed, n_jobs=args.jobs)
            report: dict[str, Any] = {"date": str(args.date), "champion": None, "gate": None,
                                      "challenger_data_hash": chal.data_hash}
        else:
            chal, report = tasks.retrain(con, args.date, champion, _k(args), seed=args.seed, n_jobs=args.jobs)
        if args.register:
            from .registry import register_scorer, set_alias

            v, run_id = register_scorer(chal, {}, f"S2 for {args.date}")
            set_alias("lead_scorer", v, args.alias)
            report.update({"registered_version": v, "run_id": run_id, "alias": args.alias})
        path = _out(args) / f"promotion_{args.date}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps({"report": str(path), "gate": report.get("gate"), "version": report.get("registered_version")}))
    elif args.cmd == "export-model":
        from .registry import export_model

        print(export_model(args.version, args.out))


if __name__ == "__main__":
    main()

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

The run_* functions are the same tasks with keyword arguments; the Airflow DAGs and the Kubeflow
components call them (LEADS_RAW and LEADS_OUT stand in for --raw and --out).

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
from typing import Any, Literal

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


def _day(day: date | str) -> date:
    return day if isinstance(day, date) else date.fromisoformat(str(day)[:10])


def _connect(raw: Path | str | None, scale: str, seed: int) -> duckdb.DuckDBPyConnection:
    folder = Path(raw or os.environ.get("LEADS_RAW") or data_dir() / "raw" / f"{scale}-seed{seed}")
    if not (folder / "crm_lead.parquet").exists():
        raise SystemExit(f"{folder}: no raw export (python -m scripts.world --scale {scale} --seed {seed})")
    return attach_raw(folder, materialize=True)


def _out(out: Path | str | None) -> Path:
    folder = Path(out or os.environ.get("LEADS_OUT") or data_dir() / "runs")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _k(k: int | None, scale: str) -> int:
    from .world import load_world_config

    return k or load_world_config(scale=scale, drifts=True).k


def run_daily(day: date | str, raw: Path | str | None = None, scale: str = "full", seed: int = 32,
              model: Path | str | None = None, out: Path | str | None = None, k: int | None = None,
              crm_url: str | None = None) -> dict:
    """Score the eligible leads of `day`, write them back to the CRM and write the sales queue."""
    from . import tasks

    scorer = resolve_scorer(Path(model) if model else None)
    assert scorer is not None
    return tasks.daily(_connect(raw, scale, seed), _day(day), scorer, _out(out), _k(k, scale), crm_url=crm_url)


def run_weekly_monitor(day: date | str, raw: Path | str | None = None, scale: str = "full", seed: int = 32,
                       model: Path | str | None = None, out: Path | str | None = None) -> dict:
    """Label-free monitors of the week ending `day`; writes monitor_<day>.json."""
    from . import tasks

    scorer = resolve_scorer(Path(model) if model else None)
    assert scorer is not None
    d = _day(day)
    res = tasks.weekly_monitor(_connect(raw, scale, seed), d, scorer)
    path = _out(out) / f"monitor_{d}.json"
    path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return {"report": str(path), "alarms": res["alarms"], "retrain": res["retrain"]}


def run_retrain(day: date | str, raw: Path | str | None = None, scale: str = "full", seed: int = 32,
                model: Path | str | None = None, out: Path | str | None = None, k: int | None = None,
                jobs: int = 4, register: bool = False,
                alias: Literal["challenger", "champion"] = "challenger") -> dict:
    """Train a challenger on data before `day` and run the promotion gate against the champion;
    writes promotion_<day>.json. With no champion the model is trained without a gate."""
    from . import tasks

    d = _day(day)
    con = _connect(raw, scale, seed)
    champion = resolve_scorer(Path(model) if model else None, required=False)
    if champion is None:
        chal, _ = tasks.train_scorer(con, d, seed=seed, n_jobs=jobs)
        report: dict[str, Any] = {"date": str(d), "champion": None, "gate": None,
                                  "challenger_data_hash": chal.data_hash}
    else:
        chal, report = tasks.retrain(con, d, champion, _k(k, scale), seed=seed, n_jobs=jobs)
    if register:
        from .registry import MODEL_NAME, register_scorer, set_alias

        v, run_id = register_scorer(chal, {}, f"S2 for {d}")
        set_alias(MODEL_NAME, v, alias)
        report.update({"registered_version": v, "run_id": run_id, "alias": alias})
    path = _out(out) / f"promotion_{d}.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return {"report": str(path), "gate": report.get("gate"), "version": report.get("registered_version")}


def run_export(version: int, out: Path | str = "dist") -> str:
    """Zip a registered model version: the release asset."""
    from .registry import export_model

    return str(export_model(int(version), Path(out)))


def main(argv: list[str] | None = None) -> None:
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
        if name != "weekly-monitor":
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

    common = {} if args.cmd in ("funnel", "export-model") else dict(
        raw=args.raw, scale=args.scale, seed=args.seed, model=args.model, out=args.out)
    if args.cmd == "funnel":
        res: object = funnel(args.scale, args.seed, args.raw)
    elif args.cmd == "daily":
        res = run_daily(args.date, k=args.k, crm_url=args.crm_url, **common)
    elif args.cmd == "weekly-monitor":
        res = run_weekly_monitor(args.date, **common)
    elif args.cmd == "retrain":
        res = run_retrain(args.date, k=args.k, jobs=args.jobs, register=args.register, alias=args.alias, **common)
    else:
        res = run_export(args.version, args.out)
    print(res if isinstance(res, str) else json.dumps(res, default=str))


if __name__ == "__main__":
    main()

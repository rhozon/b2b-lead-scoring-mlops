"""Command line entry points.

    python -m leadflow.cli funnel --scale full --seed 32

`funnel` reads the raw export of a world (LEADS_DATA/raw/<scale>-seed<seed>/), builds the staging
views, and writes results/funnel.json (stage conversion, time to opportunity, pipeline by campaign)
and results/matching.json (lead-to-account matching against the world's hidden key: evaluation only).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .anchors import data_dir
from .features import attach_raw, ensure_matches
from .funnel import funnel_tables, pipeline_by_campaign
from .runinfo import commit_id, peak_memory_mb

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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="leadflow")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("funnel", help="funnel analytics and matching report from a raw export")
    f.add_argument("--scale", default="full")
    f.add_argument("--seed", type=int, default=32)
    f.add_argument("--raw", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "funnel":
        print(json.dumps(funnel(args.scale, args.seed, args.raw), default=str))


if __name__ == "__main__":
    main()

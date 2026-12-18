"""Real data: UCI Bank Marketing, for temporal validation and for the monitors on real drift.

    python -m scripts.run_bank

Downloads the UCI zip (about 1 MB) into LEADS_DATA/bank/ if it is not there, keeps
bank-additional-full.csv, and writes results/bank.json:
- temporal against shuffled AUC (first 70% of the rows in time order against 20 random splits);
- the six monitors month by month, from every possible deployment month, with the month the
  model's calibration broke and how many months earlier each monitor rang.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from leadflow.anchors import data_dir
from leadflow.bank import DOI, PAPER_DOI, URL, bank_file, bank_temporal, load_bank
from leadflow.retrain import ALPHA_LOOK
from leadflow.runinfo import commit_id, peak_memory_mb

ROOT = Path(__file__).resolve().parents[1]
MONITORS = ["m1", "m2", "m3", "m4", "m5", "m6"]


def fetch(folder: Path) -> Path:
    found = bank_file(folder)
    if found is not None:
        return found
    folder.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "data-fetch/1.0"})
    data = urllib.request.urlopen(req, timeout=120).read()
    (folder / "bank+marketing.zip").write_bytes(data)
    inner = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(io.BytesIO(data)).read("bank-additional.zip")))
    (folder / "bank-additional-full.csv").write_bytes(inner.read("bank-additional/bank-additional-full.csv"))
    return folder / "bank-additional-full.csv"


def summarize(origins: list[dict]) -> dict:
    rows = []
    for o in origins:
        rows.append({"origin": o["origin"], "train_rows": o["train_rows"], "broke": o["calibration_broke"],
                     **{f"warn_{m}": o["months_of_warning"][m] for m in MONITORS},
                     **{f"first_{m}": o["first_alarm"][m] for m in MONITORS}})
    t = pd.DataFrame(rows)
    broke = t[t.broke.notna()]
    out: dict = {"origins": len(t), "origins_where_calibration_broke": int(len(broke))}
    for m in MONITORS:
        w = broke[f"warn_{m}"].astype(float)
        out[m] = {"rang_before_break": int((w > 0).sum()), "rang_same_month": int((w == 0).sum()),
                  "rang_after_break": int((w < 0).sum()), "never_rang": int(w.isna().sum()),
                  "median_months_of_warning": float(np.nanmedian(w)) if w.notna().any() else None}
    out["table"] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "bank.json"))
    args = ap.parse_args()
    t0 = time.time()
    path = fetch(data_dir() / "bank")
    df = load_bank(path)
    res = bank_temporal(df, ALPHA_LOOK, seed=args.seed, n_jobs=args.jobs)
    monthly = df.groupby("period").agg(n=("y", "size"), rate=("y", "mean"), euribor3m=("euribor3m", "mean"),
                                       emp_var_rate=("emp.var.rate", "mean"))
    out = {"meta": {"source": URL, "doi": DOI, "paper_doi": PAPER_DOI, "license": "CC BY 4.0", "rows": len(df),
                    "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "commit": commit_id(ROOT),
                    "seed": args.seed, "alpha_per_monthly_look": ALPHA_LOOK, "seconds": round(time.time() - t0, 1),
                    "peak_memory_mb": peak_memory_mb(),
                    "notes": ["duration dropped: known only after the call",
                              "year rebuilt from row order (file ordered by date, May 2008 to November 2010)",
                              "no randomized contact: the effect of a call is not identified, no uplift estimated",
                              "labels of a month are read one month later (M5, M6 and the calibration break)"]},
           "monthly": {str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in monthly.to_dict("index").items()},
           "temporal_vs_shuffled": res["temporal_vs_shuffled"], "monitors": summarize(res["origins"]),
           "origins": res["origins"]}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"temporal_vs_shuffled": out["temporal_vs_shuffled"],
                      "monitors": {k: v for k, v in out["monitors"].items() if k != "table"},
                      "seconds": out["meta"]["seconds"]}, default=str))


if __name__ == "__main__":
    main()

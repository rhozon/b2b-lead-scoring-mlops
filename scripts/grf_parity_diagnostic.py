"""Causal forest parity at more trees: refit econml's CausalForestDML with 2000 trees on the parity data,
compare it with grf through R/grf_parity.R, and measure econml's agreement with itself across seeds.

    python -m scripts.grf_parity_diagnostic [--trees 2000] [--jobs 4]
    python -m scripts.grf_parity_diagnostic --repeatability

Reads LEADS_DATA/grf-parity (written by scripts/run_uplift.py), writes a copy whose evaluation file
carries the refitted CATEs to LEADS_DATA/grf-parity-<trees>, runs R/grf_parity.R on it (Rscript from
the RSCRIPT variable) and writes results/grf_parity_econml<trees>.json. The parity check and its
criterion are in results/grf_parity.json; this file is a diagnostic of that check."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from leadflow.anchors import data_dir
from leadflow.uplift import causal_forest

OUTCOMES = {"arr180": ("y", "cate_econml"), "opp90": ("y_opp", "cate_econml_opp")}


def parity_features(train: pd.DataFrame) -> list[str]:
    """The model inputs, chosen as R/grf_parity.R chooses them."""
    return [c for c in train.columns if not c.startswith("__") and c not in ("y", "y_opp", "t", "e")]


def econml_refit(train: pd.DataFrame, evaluation: pd.DataFrame, n_estimators: int,
                 seeds: tuple[int, int] = (32, 7), n_jobs: int = 4) -> tuple[pd.DataFrame, dict]:
    """The evaluation frame with both econml CATEs refitted at `n_estimators` trees (first seed), and
    each outcome's Pearson and Spearman correlation between the fits of the two seeds."""
    feats = parity_features(train)
    out = evaluation.copy()
    agree = {}
    for name, (ycol, ccol) in OUTCOMES.items():
        fits = [causal_forest(train[feats], train[ycol], train.t, seed=s, propensity=train.e, n_jobs=n_jobs,
                              n_estimators=n_estimators).cate(evaluation[feats]).to_numpy() for s in seeds]
        out[ccol] = fits[0]
        agree[name] = {"pearson": float(np.corrcoef(fits[0], fits[1])[0, 1]),
                       "spearman": float(spearmanr(fits[0], fits[1]).statistic)}
    return out, agree


def repeatability(train: pd.DataFrame, evaluation: pd.DataFrame, econml_trees: tuple[int, ...], grf: dict,
                  n_jobs: int = 4) -> dict:
    """Each package against itself on the parity data: econml at each tree count (seed 32 against 7) and
    grf's result from R/grf_repeat.R, with the data facts that limit any agreement."""
    econ = {str(t): econml_refit(train, evaluation, t, n_jobs=n_jobs)[1] for t in econml_trees}
    return {"grf": {k: grf[k] for k in ("grf_version", "trees", "seeds", "arr180", "opp90")},
            "econml": econ, "econml_seeds": [32, 7],
            "share_zero_arr180": grf["share_zero_arr180"], "share_zero_opp90": grf["share_zero_opp90"],
            "controls": grf["controls"], "n_train": int(len(train)), "n_eval": int(len(evaluation))}


def run_repeatability(jobs: int) -> None:
    t0 = time.time()
    src = data_dir() / "grf-parity"
    train = pd.read_parquet(src / "train.parquet")
    evaluation = pd.read_parquet(src / "eval.parquet")
    with tempfile.TemporaryDirectory() as tmp:
        r_out = Path(tmp) / "grf_repeat.json"
        subprocess.run([os.environ.get("RSCRIPT", "Rscript"), "R/grf_repeat.R", str(src), str(r_out)], check=True)
        grf = json.loads(r_out.read_text(encoding="utf-8"))
    res = repeatability(train, evaluation, (400,), grf, n_jobs=jobs)
    res["seconds"] = round(time.time() - t0, 1)
    out = Path("results/parity_repeatability.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"grf": res["grf"], "econml": res["econml"]}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--repeatability", action="store_true",
                    help="each package against itself (grf, econml at 400 trees): results/parity_repeatability.json")
    a = ap.parse_args()
    if a.repeatability:
        run_repeatability(a.jobs)
        return
    t0 = time.time()
    src = data_dir() / "grf-parity"
    dst = data_dir() / f"grf-parity-{a.trees}"
    dst.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(src / "train.parquet")
    evaluation = pd.read_parquet(src / "eval.parquet")
    refit, agree = econml_refit(train, evaluation, a.trees, n_jobs=a.jobs)
    train.to_parquet(dst / "train.parquet")
    refit.to_parquet(dst / "eval.parquet")
    out = Path(f"results/grf_parity_econml{a.trees}.json")
    subprocess.run([os.environ.get("RSCRIPT", "Rscript"), "R/grf_parity.R", str(dst), str(out)], check=True)
    res = json.loads(out.read_text(encoding="utf-8"))
    res.pop("pass_arr180", None)
    res.pop("pass_opp90", None)
    res.update({
        "econml_trees": a.trees,
        "econml_self_agreement": agree,
        "criterion": "Diagnostic, not a check: grf against econml refitted at more trees on the same data, and "
                     "econml against itself (seed 32 against seed 7). The parity check stays as in "
                     "results/grf_parity.json.",
        "seconds": round(time.time() - t0, 1),
    })
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("arr180", "opp90", "econml_self_agreement")}, indent=1))


if __name__ == "__main__":
    main()

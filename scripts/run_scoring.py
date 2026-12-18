"""Lead scoring S0 to S3 trained on 2022-2023 and tested on 2024 Q1 against the world's truth.

    python -m scripts.run_scoring --scale full --seed 32

Reads the raw export in LEADS_DATA/raw/<scale>-seed<seed>/ (python -m scripts.world first) and
writes results/scoring.json: per model AUC, AUC-PR, calibration, lift at K and error against the true
probability; the naive against censored gap on the last training months; the account score; the
value model; the marketing segments; the S1 points table and example reasons.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from leadflow.accounts import account_score, segments, value_model
from leadflow.anchors import data_dir
from leadflow.features import attach_raw, features_asof, training_frame
from leadflow.reasons import reasons
from leadflow.runinfo import commit_id, peak_memory_mb
from leadflow.scoring import (
    HORIZON_DAYS,
    calibration,
    fit_s0,
    fit_s1,
    fit_s2,
    fit_s3,
    labels,
    lead_categories,
    lead_design,
    lift_at_k,
    monthly_dates,
    person_period,
)
from leadflow.truth import expected_auc, true_probs
from leadflow.world import World, load_world_config

ROOT = Path(__file__).resolve().parents[1]
CUT = date(2024, 1, 1)
TRAIN = (date(2022, 4, 1), date(2023, 12, 31))
TEST = (date(2024, 1, 1), date(2024, 3, 31))
SEG_COLS = ["log_employees", "sessions_13w", "map_visits_13w", "email_clicks_13w", "forms_13w", "webinars_13w",
            "roles_engaged", "n_leads", "legacy_points"]


def _merge(X: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    return X.merge(lab.drop(columns="account_id"), on=["as_of", "lead_id"], how="inner", validate="one_to_one")


def metrics(pred: pd.Series, p_true: np.ndarray, y: np.ndarray, k: int, probability: bool) -> dict:
    out = {"auc_vs_truth": expected_auc(pred.to_numpy(), p_true), "auc_observed": float(roc_auc_score(y, pred)),
           "auc_pr_observed": float(average_precision_score(y, pred)),
           "lift_at_k_truth": lift_at_k(pred.reset_index(drop=True), pd.Series(p_true), k)}
    if probability:
        icpt, slope = calibration(pred.to_numpy(), p_true)
        out.update({"calibration_intercept_vs_truth": icpt, "calibration_slope_vs_truth": slope,
                    "mae_vs_truth": float(np.abs(pred.to_numpy() - p_true).mean()),
                    "mean_pred": float(pred.mean()), "mean_truth": float(p_true.mean()),
                    "mean_observed": float(y.mean())})
        oi, os_ = calibration(pred.to_numpy(), y)
        out.update({"calibration_intercept_observed": oi, "calibration_slope_observed": os_})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="full")
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_world_config(scale=args.scale, drifts=True)
    folder = data_dir() / "raw" / f"{args.scale}-seed{args.seed}"
    con = attach_raw(folder, materialize=True)
    row = con.execute("select max(created_at) from stg_crm_task").fetchone()
    assert row is not None
    export_cut = pd.Timestamp(row[0]).date()

    train_dates, test_dates = monthly_dates(*TRAIN), monthly_dates(*TEST)
    X = training_frame(con, train_dates, "lead")
    naive = _merge(X, labels(con, CUT, "naive", train_dates))
    cens = _merge(X, labels(con, CUT, "censored", train_dates))
    naive, cens = naive[naive.open_opp == 0], cens[cens.open_opp == 0]
    # matured rows only: every 90-day window ended by the cut, so no label is open and none is dropped
    complete = cens[cens.as_of <= pd.Timestamp(CUT) - pd.Timedelta(days=HORIZON_DAYS)]
    assert complete.y.notna().all()
    cats = lead_categories(X)

    def design(F: pd.DataFrame) -> pd.DataFrame:
        return lead_design(F, cats)

    models: dict[str, Any] = {
        "S0": fit_s0(cfg),
        "S1": fit_s1(complete, complete.y),
        "S2_naive": fit_s2(naive, naive.y, seed=args.seed, n_jobs=args.jobs),
        "S2": fit_s2(complete, complete.y, seed=args.seed, n_jobs=args.jobs),
        "S3": fit_s3(person_period(cens, design(cens)), design=design),
    }
    t_fit = time.time() - t0

    # test: 2024 Q1 snapshots, truth = no-call chance of an opportunity within 90 days
    w = World(cfg, args.seed)
    run = w.run(w.legacy_policy(), cfg.production_start, cfg.end)
    T = training_frame(con, test_dates, "lead")
    T = _merge(T, labels(con, export_cut, "naive", test_dates))
    T = T[T.open_opp == 0]
    truth = pd.concat([true_probs(run, d).assign(as_of=pd.Timestamp(d)) for d in test_dates], ignore_index=True)
    T = T.merge(truth[["as_of", "lead_id", "p_opp90"]], on=["as_of", "lead_id"], how="inner")
    res_models = {}
    for name, m in models.items():
        pred = m.predict(T).reset_index(drop=True)
        res_models[name] = metrics(pred, T.p_opp90.to_numpy(), T.y.to_numpy(), cfg.k, probability=name != "S0")

    # naive against censored on the last three training months, against what those leads did
    recent_dates = [d for d in train_dates if d >= date(2023, 10, 1)]
    R = X[X.as_of >= pd.Timestamp(2023, 10, 1)]
    R = _merge(R, labels(con, export_cut, "naive", recent_dates))
    R = R[R.open_opp == 0]
    gap = {"observed_rate_matured": float(R.y.mean()),
           "naive_label_rate_at_cut": float(naive[naive.as_of >= pd.Timestamp(2023, 10, 1)].y.mean())}
    for name in ("S2_naive", "S2", "S3"):
        gap[f"{name}_mean_pred"] = float(models[name].predict(R).mean())

    # account score from S2 lead scores on the first test Monday, against the account truth
    d0 = test_dates[0]
    L = T[T.as_of == pd.Timestamp(d0)].copy()
    L["p_opp90_pred"] = models["S2"].predict(L).to_numpy()
    acc = account_score(L[["lead_id", "account_id", "p_opp90_pred"]].rename(columns={"p_opp90_pred": "p_opp90"}),
                        L[["lead_id", "account_id", "role_family", "active_13w"]])
    po = run.potential_outcomes(d0)
    from leadflow.world import _sf_account

    po["account_id"] = [_sf_account(int(a)) for a in po.account_id]
    acc = acc.merge(po[["account_id", "p_opp90_0", "arr180_0"]], on="account_id", how="inner")
    res_acc = {"n_accounts": int(len(acc)),
               "auc_vs_truth": expected_auc(acc.p_opp90.to_numpy(), acc.p_opp90_0.to_numpy()),
               "lift_at_k_truth": lift_at_k(acc.p_opp90.reset_index(drop=True), acc.p_opp90_0.reset_index(drop=True),
                                            cfg.k),
               "roles_engaged_mean": float(acc.roles_engaged.mean())}

    # value model: accounts at quarterly snapshots of 2022-2023 with full 180-day windows
    vdates = [d for d in monthly_dates(date(2022, 4, 1), date(2023, 6, 30)) if d.month in (1, 4, 7, 10)]
    opp = con.execute("select account_id, created_at, amount, is_won from stg_crm_opportunity").df()
    rows = []
    for d in vdates:
        A = features_asof(con, d, "account")
        A = A[A.open_opp == 0][["account_id", "log_employees", "naics2"]]
        o = opp[(opp.created_at >= pd.Timestamp(d)) & (opp.created_at < pd.Timestamp(d) + pd.Timedelta(days=180))
                & opp.is_won]
        won_arr = o.groupby("account_id").amount.sum()
        A["won"] = A.account_id.isin(won_arr.index).astype(int)
        A["arr"] = A.account_id.map(won_arr)
        rows.append(A)
    V = pd.concat(rows, ignore_index=True)
    vf = value_model(V, V.won, V.arr)
    A0 = features_asof(con, d0, "account").merge(po[["account_id", "arr180_0"]], on="account_id", how="inner")
    ev = vf.predict(A0)
    res_value = {"size_elasticity": vf.size_elasticity, "sigma": float(np.sqrt(vf.sigma2)),
                 "train_rows": int(len(V)), "train_won": int(V.won.sum()),
                 "test_auc_vs_true_arr": expected_auc(ev.to_numpy(), (A0.arr180_0 > A0.arr180_0.median()).astype(float)),
                 "test_spearman_vs_true_arr": float(pd.Series(ev.to_numpy()).corr(A0.arr180_0.reset_index(drop=True),
                                                                                 method="spearman")),
                 "mean_pred": float(ev.mean()), "mean_true": float(A0.arr180_0.mean())}

    # segments on the accounts known at the first test Monday
    S = features_asof(con, d0, "account")
    seg = segments(S[["account_id", *SEG_COLS]], k_range=(4, 6), seed=args.seed)
    res_seg = seg.groupby(["segment", "description"]).size().rename("accounts").reset_index().to_dict("records")

    top = L.sort_values("p_opp90_pred", ascending=False).head(10)
    rs = reasons(models["S2"], top, top=3)
    out = {
        "meta": {"world_id": f"{args.scale}-seed{args.seed}", "commit": commit_id(ROOT), "k": cfg.k,
                 "train_dates": [str(d) for d in train_dates], "test_dates": [str(d) for d in test_dates],
                 "label_cut": str(CUT), "export_cut": str(export_cut), "train_rows_naive": int(len(naive)),
                 "train_rows_complete": int(len(complete)), "test_rows": int(len(T)),
                 "truth": "no-call chance of an opportunity on the lead's account within 90 days (true_probs)",
                 "seconds": {"fit": round(t_fit, 1), "total": round(time.time() - t0, 1)},
                 "peak_memory_mb": peak_memory_mb()},
        "models": res_models, "naive_vs_censored": gap, "account_score": res_acc, "value_model": res_value,
        "segments": res_seg,
        "s1_points_table": models["S1"].points_table.table.round(2).to_dict("records"),
        "s1_points_scale": {"base": models["S1"].points_table.base, "offset": models["S1"].points_table.offset,
                            "points_to_double_odds": 20},
        "example_reasons": [{"lead_id": lid, "score": float(s), "reasons": r}
                            for lid, s, r in zip(top.lead_id, top.p_opp90_pred, rs, strict=True)],
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "scoring.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"models": {k: {m: round(v, 3) for m, v in d.items()} for k, d in res_models.items()},
                      "gap": gap, "seconds": out["meta"]["seconds"]}, default=float))


if __name__ == "__main__":
    main()

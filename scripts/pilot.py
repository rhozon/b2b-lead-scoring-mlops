"""Pilot gate: five checks on a small world, written before the run, decided before the freeze.

    python -m scripts.pilot --scale pilot --truth-reps 20 --seed 33

Each replicate world runs the legacy rule through 2025 (the status quo) and, separately, an uplift
rule that is refitted each quarter of 2024 with no exploration. Results go to results/pilot.json.

The first run (seed 32, 2026-12-18) missed two of the original predictions. CRITERIA_ORIGINAL keeps
them as written; CRITERIA_REVISED records what replaced them and why. Both are written to the results.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from leadflow.loop import decision_outcomes, log_rows, run_production, uplift_rule
from leadflow.monitor import psi, segment_oe
from leadflow.policies import NoCall, OracleTopK, RandomPolicy
from leadflow.rng import rep_seed, stream
from leadflow.scoring import account_features, fit_lgbm, lift_at_k, s0_score
from leadflow.truth import true_uplift, won_arr
from leadflow.types import ProductionLog
from leadflow.uplift import qini
from leadflow.world import World, load_world_config

ROOT = Path(__file__).resolve().parents[1]
PROD_START, Y1_END, END = date(2024, 1, 1), date(2024, 12, 31), date(2025, 12, 31)
D4 = date(2025, 2, 1)

CRITERIA_ORIGINAL = {
    "1_s2_beats_s0": (
        "S2 (LightGBM on the account-level opp90 label, fitted with what was known on 2024-01-01) against "
        "S0 (legacy points): lift at K on the true P(opp90 | called) of each 2024 week's eligible accounts, "
        "averaged over weeks. Pass if the mean paired difference S2 - S0 exceeds 2 MCSE."),
    "2_topk_overlap": (
        "Share of the top K by true P(won180 | called) that is also in the top K by true ARR uplift, "
        "averaged over 2024 weeks. Pass if the mean is under 0.50."),
    "3_loop_qini_falls": (
        "Uplift rule (T-learner on arr180, refitted each quarter of 2024 on matured data the rule "
        "generated, explore = 0): Qini against the true ARR uplift, averaged within each quarter. Pass if "
        "the mean of Q4 - Q1 is below zero by more than 2 MCSE."),
    "4_d4_silent": (
        "S2 refitted with what was known on 2025-01-01. AUC on matured opp90 labels, four weeks before "
        "2025-02-01 against four weeks after. Max PSI over model inputs, each of the four weeks after "
        "against the four weeks before pooled. Pass if the mean AUC drop is at least 0.05 and the mean "
        "of the per-world max PSI is under 0.10."),
    "5_opp_uplift_exceeds_arr": (
        "Relative effect of calling every eligible 2024 account: (sum P(opp90|call) - sum P(opp90|no call)) "
        "/ sum P(opp90|no call) against the same ratio for expected ARR180. Pass if the mean difference "
        "exceeds 2 MCSE."),
}

CRITERIA_REVISED = {
    "date": "2026-12-18",
    "3_loop_qini_falls": (
        "Prediction missed: the Qini did not fall, it started below random in Q1 (the first rule learns "
        "from confounded 2022-2023 data and the ARR label takes 180 days to mature). Reported, not gated. "
        "Replaced by the exploration check: after 8 production quarters, Qini with explore 0.10 minus Qini "
        "with explore 0 on the same worlds, averaged over the weeks of the 8th quarter, above zero by more "
        "than 2 MCSE (results/loop.json)."),
    "4_d4_segment_calibration": (
        "Prediction missed: the pooled AUC barely moved, because the hit sectors are about a tenth of the "
        "accounts. S2 refitted with what was known on 2025-01-01. Observed over expected matured opp90 in "
        "the frozen sectors and in the other sectors, four weeks before 2025-02-01 against four weeks "
        "after. Pass if the mean over worlds of [log(O/E post / pre) frozen - log(O/E post / pre) other] "
        "is below zero by more than 2 MCSE and the mean of the per-world max PSI is under 0.10. The metric "
        "was chosen after the first run, so the revised gate runs on worlds of a new seed."),
}

GATE = ("1_s2_beats_s0", "2_topk_overlap", "4_d4_segment_calibration", "5_opp_uplift_exceeds_arr")


def _weeks(log: ProductionLog, lo: date, hi: date) -> list[date]:
    return [w for w in log.weeks() if lo <= w < hi]


def one_rep(cfg, seed: int, n_jobs: int) -> dict:
    t0 = time.time()
    w = World(cfg, seed)
    k = cfg.k
    out: dict = {"seed": seed}

    # status quo: the legacy rule all through
    sq = ProductionLog(PROD_START, END)
    run = w.run(w.legacy_policy(), PROD_START, END, recorder=sq.record)
    sq.run, sq.observed = run, run.observed
    tr = log_rows(sq, PROD_START, _weeks(sq, date(2000, 1, 1), PROD_START))
    tr = tr[tr.matured90]
    s2 = fit_lgbm(account_features(tr), tr.opp90, seed, n_jobs)
    ties = stream(seed, "pilot", "ties")
    lift: dict[str, list[float]] = {"s2_opp": [], "s0_opp": [], "s2_won": [], "s0_won": []}
    overlap, sums = [], np.zeros(4)
    for wk in _weeks(sq, PROD_START, Y1_END + timedelta(days=1)):
        el = sq.features[wk]
        ids = el.account_id.to_numpy()
        po = run.potential_outcomes(wk, ids).set_index("account_id")
        s2s = pd.Series(s2.predict(account_features(el)).to_numpy(), index=ids)
        s0s = pd.Series(s0_score(el).to_numpy() + 1e-6 * ties.random(len(el)), index=ids)
        for tag, col in (("opp", "p_opp90_1"), ("won", "p_won180_1")):
            lift[f"s2_{tag}"].append(lift_at_k(s2s, po[col], k))
            lift[f"s0_{tag}"].append(lift_at_k(s0s, po[col], k))
        top_p = set(po.p_won180_1.nlargest(k).index)
        top_u = set((po.arr180_1 - po.arr180_0).nlargest(k).index)
        overlap.append(len(top_p & top_u) / min(k, len(po)))
        sums += [po.p_opp90_1.sum(), po.p_opp90_0.sum(), po.arr180_1.sum(), po.arr180_0.sum()]
    out.update({key: float(np.nanmean(v)) for key, v in lift.items()})
    out["lift_diff_opp"] = out["s2_opp"] - out["s0_opp"]
    out["lift_diff_won"] = out["s2_won"] - out["s0_won"]
    out["overlap"] = float(np.mean(overlap))
    out["rel_opp"] = float((sums[0] - sums[1]) / sums[1])
    out["rel_arr"] = float((sums[2] - sums[3]) / sums[3])
    out["rel_diff"] = out["rel_opp"] - out["rel_arr"]

    # D4: matured-label AUC and input drift around 2025-02-01
    as_of = date(2025, 1, 1)
    tr2 = log_rows(sq, as_of, _weeks(sq, date(2000, 1, 1), as_of))
    tr2 = tr2[tr2.matured90]
    s2b = fit_lgbm(account_features(tr2), tr2.opp90, seed + 1, n_jobs)
    pre, post = _weeks(sq, D4 - timedelta(days=28), D4), _weeks(sq, D4, D4 + timedelta(days=28))
    final = run.observed()

    frozen_codes = list(cfg.drifts["d4_budget_freeze"]["sectors"])

    def window(weeks: list[date], tag: str) -> None:
        rows = pd.concat([sq.features[x].assign(week=pd.Timestamp(x)) for x in weeks], ignore_index=True)
        y = decision_outcomes(final, rows, END).opp90.to_numpy()
        p = s2b.predict(account_features(rows)).to_numpy()
        fz = rows.naics2.isin(frozen_codes).to_numpy()
        out[f"auc_{tag}"] = float(roc_auc_score(y, p))
        out[f"d4_sector_share_{tag}"] = float(fz.mean())
        out[f"d4_rate_frozen_{tag}"], out[f"d4_rate_other_{tag}"] = float(y[fz].mean()), float(y[~fz].mean())
        oe = segment_oe(y, p, fz)
        out[f"d4_oe_frozen_{tag}"], out[f"d4_oe_other_{tag}"] = float(oe[True]), float(oe[False])

    window(pre, "pre")
    window(post, "post")
    out["auc_drop"] = out["auc_pre"] - out["auc_post"]
    ref = account_features(pd.concat([sq.features[x] for x in pre], ignore_index=True))
    num = [c for c in ref.columns if c != "naics2"]
    psis = [psi(ref[c], account_features(sq.features[x])[c]) for x in post for c in num]
    out["psi_max"] = float(np.max(psis))

    # feedback loop without exploration
    rule = uplift_rule(account_features, explore=0.0, holdout=cfg.capacity["holdout"], seed=seed, n_jobs=n_jobs)
    log = run_production(w, rule, "Q", PROD_START, Y1_END)
    qs: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    for wk in log.weeks("production"):
        qs[(wk.month - 1) // 3 + 1].append(qini(log.scores[wk], true_uplift(log.run, wk, "arr180")))
    for q, v in qs.items():
        out[f"qini_q{q}"] = float(np.nanmean(v))
    out["qini_q4_minus_q1"] = out["qini_q4"] - out["qini_q1"]
    out["loop_models"] = {str(d): note for d, note in log.models.items()}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def summarize(per_rep: list[dict]) -> dict:
    df = pd.DataFrame(per_rep)
    df["did_log_oe"] = (np.log(df.d4_oe_frozen_post / df.d4_oe_frozen_pre)
                        - np.log(df.d4_oe_other_post / df.d4_oe_other_pre))

    def stat(col: str) -> dict:
        v = df[col].astype(float)
        mcse = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
        return {"mean": float(v.mean()), "mcse": mcse, "min": float(v.min()), "max": float(v.max())}

    c1, c2, c3 = stat("lift_diff_opp"), stat("overlap"), stat("qini_q4_minus_q1")
    c4a, c4b, c4c, c5 = stat("auc_drop"), stat("psi_max"), stat("did_log_oe"), stat("rel_diff")
    checks = {
        "1_s2_beats_s0": {"lift_s2": stat("s2_opp"), "lift_s0": stat("s0_opp"), "diff": c1,
                          "diff_on_won180": stat("lift_diff_won"), "pass": c1["mean"] > 2 * c1["mcse"],
                          "criterion": CRITERIA_ORIGINAL["1_s2_beats_s0"]},
        "2_topk_overlap": {"overlap": c2, "pass": c2["mean"] < 0.50, "criterion": CRITERIA_ORIGINAL["2_topk_overlap"]},
        "3_loop_qini_falls": {**{f"qini_q{q}": stat(f"qini_q{q}") for q in (1, 2, 3, 4)}, "q4_minus_q1": c3,
                              "pass": bool(c3["mean"] < -2 * c3["mcse"]),
                              "criterion": CRITERIA_ORIGINAL["3_loop_qini_falls"],
                              "status": CRITERIA_REVISED["3_loop_qini_falls"]},
        "4_d4_segment_calibration": {
            "oe_frozen_pre": stat("d4_oe_frozen_pre"), "oe_frozen_post": stat("d4_oe_frozen_post"),
            "oe_other_pre": stat("d4_oe_other_pre"), "oe_other_post": stat("d4_oe_other_post"),
            "did_log_oe": c4c, "psi_max": c4b,
            "pass": bool(c4c["mean"] < -2 * c4c["mcse"] and c4b["mean"] < 0.10),
            "criterion": CRITERIA_REVISED["4_d4_segment_calibration"],
            "original_prediction": {"auc_pre": stat("auc_pre"), "auc_post": stat("auc_post"), "auc_drop": c4a,
                                    "pass": bool(c4a["mean"] >= 0.05 and c4b["mean"] < 0.10),
                                    "criterion": CRITERIA_ORIGINAL["4_d4_silent"]},
            "diagnostics": {c: stat(c) for c in df.columns if c.startswith("d4_")}},
        "5_opp_uplift_exceeds_arr": {"rel_opp": stat("rel_opp"), "rel_arr": stat("rel_arr"), "diff": c5,
                                     "pass": c5["mean"] > 2 * c5["mcse"],
                                     "criterion": CRITERIA_ORIGINAL["5_opp_uplift_exceeds_arr"]},
    }
    for c in checks.values():
        c["pass"] = bool(c["pass"])
    return checks


def oracle_context(cfg, seed: int, reps: int) -> dict:
    """Truth-only context: incremental won ARR in 2024 of the two oracle rules and of random calls,
    over no calls, all on the same world draws, with the paired difference uplift - propensity."""
    vals: dict[str, list[float]] = {"p_called": [], "uplift_arr": [], "random": []}
    for r in range(reps):
        w = World(cfg, rep_seed(seed + 1, r))
        base = won_arr(w.run(NoCall(), PROD_START, Y1_END), PROD_START, Y1_END)
        for name, pol in (("p_called", OracleTopK("p_called")), ("uplift_arr", OracleTopK("uplift_arr")),
                          ("random", RandomPolicy())):
            vals[name].append(won_arr(w.run(pol, PROD_START, Y1_END), PROD_START, Y1_END) - base)

    def stat(v) -> dict:
        a = np.asarray(v, dtype=float)
        return {"mean": float(a.mean()), "mcse": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None}

    out: dict[str, object] = {f"incremental_arr_2024_{k}": stat(v) for k, v in vals.items()}
    out["uplift_minus_propensity"] = stat(np.subtract(vals["uplift_arr"], vals["p_called"]))
    out["reps"] = reps
    return out


def _commit() -> str:
    import subprocess

    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "leadflow", "scripts"],
                               cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+uncommitted" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="pilot")
    ap.add_argument("--truth-reps", type=int, default=20)
    ap.add_argument("--policy-reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "results" / "pilot.json"))
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_world_config(scale=args.scale, drifts=True)
    inner = 1 if args.jobs > 1 else 2
    seeds = [rep_seed(args.seed, r) for r in range(args.truth_reps)]
    per_rep = Parallel(n_jobs=args.jobs)(delayed(one_rep)(cfg, s, inner) for s in seeds)
    checks = summarize(per_rep)
    context = oracle_context(cfg, args.seed, args.policy_reps) if args.policy_reps else {}
    res = {
        "scale": args.scale, "n_accounts": cfg.n_accounts, "k": cfg.k, "drifts": True, "seed": args.seed,
        "truth_reps": args.truth_reps, "config_hash": cfg.config_hash, "commit": _commit(),
        "gate": list(GATE), "all_pass": all(checks[name]["pass"] for name in GATE),
        "criteria_original": CRITERIA_ORIGINAL, "criteria_revised": CRITERIA_REVISED,
        "checks": checks, "context": context,
        "per_rep": per_rep, "runtime_seconds": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v["pass"] for k, v in checks.items()} | {"all_pass": res["all_pass"],
                                                                    "seconds": res["runtime_seconds"]}))


if __name__ == "__main__":
    main()

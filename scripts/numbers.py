"""Headline numbers for the README and the pages, read from results/ and never typed by hand.

    python -m scripts.numbers                      # writes results/numbers.json
    python -m scripts.numbers --fill docs/templates/README.in.md README.md --lang en

Each number has a value and its EN and PT text. `--fill` replaces every {{key}} in a template with the
text in the chosen language and stops with an error if a key is unknown, so a page never ships a
number that results/ does not hold.
"""
from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def _read(name: str) -> Any:
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _num(x: float, d: int, lang: str) -> str:
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".") if lang == "pt" else s


def money(x: float, lang: str) -> str:
    a, sign = abs(x), "-" if x < 0 else ""
    if a >= 1e6:
        return sign + ("US$ " + _num(a / 1e6, 2, lang) + " mi" if lang == "pt" else "$" + _num(a / 1e6, 2, lang) + "M")
    if a >= 1e3:
        return sign + ("US$ " + _num(a / 1e3, 0, lang) + " mil" if lang == "pt" else "$" + _num(a / 1e3, 0, lang) + "K")
    return sign + ("US$ " if lang == "pt" else "$") + _num(a, 0, lang)


def pct(x: float, lang: str, d: int = 1) -> str:
    return _num(100 * x, d, lang) + "%"


def plain(d: int) -> Callable[[float, str], str]:
    return lambda x, lang: _num(x, d, lang)


class Numbers:
    def __init__(self) -> None:
        self.items: dict[str, dict[str, Any]] = {}

    def add(self, key: str, value: float | None, fmt: Callable[[float, str], str]) -> None:
        if value is None:
            return
        self.items[key] = {"value": float(value), "en": fmt(float(value), "en"), "pt": fmt(float(value), "pt")}

    def text(self, key: str, value: str, pt: str | None = None) -> None:
        self.items[key] = {"value": None, "en": value, "pt": pt if pt is not None else value}


def collect() -> Numbers:
    n = Numbers()
    pv = _read("truth/policy_values.json")
    if pv:
        names = {"random": "random", "legacy_points": "legacy", "oracle_p_called": "oracle_propensity",
                 "oracle_uplift_arr": "oracle_uplift"}
        tot = {r["policy"]: r for r in pv["realized_total"]}
        for pol, key in names.items():
            n.add(f"truth_{key}_arr", tot[pol]["mean"], money)
            n.add(f"truth_{key}_arr_mcse", tot[pol]["mcse"], money)
        d = pv["oracle_uplift_minus_oracle_propensity"]
        n.add("truth_uplift_minus_propensity", d["mean"], money)
        n.add("truth_uplift_minus_propensity_mcse", d["mcse"], money)
        n.add("truth_legacy_loss", tot["oracle_uplift_arr"]["mean"] - tot["legacy_points"]["mean"], money)
        n.add("truth_reps", pv["reps"], plain(0))
    m = _read("matching.json")
    if m:
        n.add("match_precision", m["precision"], pct)
        n.add("match_recall", m["recall"], pct)
        n.add("match_unmatched_share", m["unmatched_share"], pct)
    p = _read("pilot.json")
    if p:
        c = p["checks"]
        n.add("check1_diff", c["1_s2_beats_s0"]["diff"]["mean"], plain(3))
        n.add("check1_diff_mcse", c["1_s2_beats_s0"]["diff"]["mcse"], plain(3))
        n.add("check2_overlap", c["2_topk_overlap"]["overlap"]["mean"], pct)
        n.add("check3_q4_minus_q1", c["3_loop_qini_falls"]["q4_minus_q1"]["mean"], plain(3))
        n.add("check3_q4_minus_q1_mcse", c["3_loop_qini_falls"]["q4_minus_q1"]["mcse"], plain(3))
        n.add("check3_qini_q1", c["3_loop_qini_falls"]["qini_q1"]["mean"], plain(3))
    u = _read("uplift.json")
    if u:
        for rule, block in u["rules"].items():
            t = block["total"]
            n.add(f"rule_{rule}_truth", t["truth_called_from_list"]["mean"], money)
            n.add(f"rule_{rule}_truth_mcse", t["truth_called_from_list"]["mcse"], money)
            n.add(f"rule_{rule}_holdout", t["holdout_estimate"]["mean"], money)
            n.add(f"rule_{rule}_holdout_mcse", t["holdout_estimate"]["mcse"], money)
        ov = u["overlap_propensity_uplift_top_k"]
        n.add("overlap_learned", ov["learned"]["mean"], pct)
        n.add("overlap_true", ov["true"]["mean"], pct)
        inf = u["inflation"]
        n.add("inflation_opp", inf["true_rel_opp"]["mean"], plain(2))
        n.add("inflation_arr", inf["true_rel_arr"]["mean"], plain(2))
        n.add("spill_outside_called", u["spillover"]["outside_list_called_within_180d"]["mean"], pct)
        for group, fits in u["learners"].items():
            for learner, s in fits.items():
                n.add(f"qini_{group}_{learner}", s["mean"], plain(3))
                n.add(f"qini_{group}_{learner}_mcse", s["mcse"], plain(3))
        n.add("uplift_reps", u["meta"]["reps"], plain(0))
    if p:
        c4 = p["checks"]["4_d4_segment_calibration"]
        n.add("check4r_did", c4["did_log_oe"]["mean"], plain(3))
        n.add("check4r_did_mcse", c4["did_log_oe"]["mcse"], plain(3))
        n.add("check4r_psi", c4["psi_max"]["mean"], plain(3))
        c5 = p["checks"]["5_opp_uplift_exceeds_arr"]
        n.add("check5_rel_opp", c5["rel_opp"]["mean"], plain(2))
        n.add("check5_rel_arr", c5["rel_arr"]["mean"], plain(2))
        n.add("gate_seed", p["seed"], plain(0))
    first = _read("pilot_seed32_first_run.json")
    if first:
        c4o = first["checks"]["4_d4_silent"]
        n.add("check4_auc_pre", c4o["auc_pre"]["mean"], plain(3))
        n.add("check4_auc_post", c4o["auc_post"]["mean"], plain(3))
        n.add("check4_auc_rise", -c4o["auc_drop"]["mean"], plain(3))
        n.add("check4_auc_rise_mcse", c4o["auc_drop"]["mcse"], plain(3))
        n.add("check4_psi", c4o["psi_max"]["mean"], plain(3))
    sc = _read("scoring.json")
    if sc:
        for model in ("S0", "S1", "S2_naive", "S2", "S3"):
            mm = sc["models"][model]
            key = model.lower()
            n.add(f"{key}_auc_truth", mm["auc_vs_truth"], plain(3))
            n.add(f"{key}_lift_truth", mm["lift_at_k_truth"], plain(2))
            if "calibration_slope_observed" in mm:
                n.add(f"{key}_slope_obs", mm["calibration_slope_observed"], plain(2))
                n.add(f"{key}_mean_pred", mm["mean_pred"], pct)
        n.add("observed_rate_matured", sc["naive_vs_censored"]["observed_rate_matured"], pct)
        n.add("naive_rate_at_cut", sc["naive_vs_censored"]["naive_label_rate_at_cut"], pct)
        n.add("account_lift_truth", sc["account_score"]["lift_at_k_truth"], plain(2))
        n.add("account_auc_truth", sc["account_score"]["auc_vs_truth"], plain(3))
        n.add("value_spearman", sc["value_model"]["test_spearman_vs_true_arr"], plain(3))
        n.add("value_auc", sc["value_model"]["test_auc_vs_true_arr"], plain(3))
        n.add("value_size_elasticity", sc["value_model"]["size_elasticity"], plain(2))
        n.add("train_rows_scoring", sc["meta"]["train_rows_complete"], plain(0))
    gp = _read("grf_parity.json")
    gd = _read("grf_parity_econml2000.json")
    if gp and gd:
        for outcome in ("arr180", "opp90"):
            n.add(f"parity_{outcome}", gp[outcome]["pearson"], plain(2))
            n.add(f"parity2000_{outcome}", gd[outcome]["pearson"], plain(2))
            n.add(f"econml_self_{outcome}", gd["econml_self_agreement"][outcome]["pearson"], plain(2))
        n.add("parity_controls", gp["n_train"] - gp["n_train_called"], plain(0))
    rp = _read("parity_repeatability.json")
    if rp:
        for outcome in ("arr180", "opp90"):
            n.add(f"grf_self_{outcome}", rp["grf"][outcome]["pearson"], plain(3))
            n.add(f"econml400_self_{outcome}", rp["econml"]["400"][outcome]["pearson"], plain(3))
        n.add("share_zero_arr180", rp["share_zero_arr180"], pct)
    lp = _read("loop.json")
    if lp:
        r = lp["check_3_revised"]
        n.add("check3r_qini_010", r["qini_explore_010"]["mean"], plain(3))
        n.add("check3r_qini_010_mcse", r["qini_explore_010"]["mcse"], plain(3))
        n.add("check3r_qini_0", r["qini_explore_0"]["mean"], plain(3))
        n.add("check3r_qini_0_mcse", r["qini_explore_0"]["mcse"], plain(3))
        for key in ("diff", "difference"):
            if key in r:
                n.add("check3r_diff", r[key]["mean"], plain(3))
                n.add("check3r_diff_mcse", r[key]["mcse"], plain(3))
        for ex, block in lp["by_explore"].items():
            tag = str(int(round(100 * float(ex))))
            n.add(f"loop_inc_arr_{tag}", sum(q["inc_arr"]["mean"] for q in block.values()), money)
            n.add(f"loop_explore_cost_{tag}", sum(q["explore_cost"]["mean"] for q in block.values()), money)
            last = sorted(block)[-1]
            n.add(f"loop_qini_last_{tag}", block[last]["qini"]["mean"], plain(3))
            n.add(f"loop_qini_last_{tag}_mcse", block[last]["qini"]["mcse"], plain(3))
    dg = _read("loop_controls_holdout.json")
    if dg:
        diag = dg["diagnostic"]
        q = diag["quarter"]
        for ex, block in diag["by_explore"].items():
            tag = str(int(round(100 * float(ex))))
            n.add(f"diag_qini_{tag}", block["qini"][q]["mean"], plain(3))
            n.add(f"diag_minus_all_{tag}", block["minus_all_controls"][q]["mean"], plain(3))
            n.add(f"diag_minus_all_{tag}_mcse", block["minus_all_controls"][q]["mcse"], plain(3))
        reading = {"supports": ("supports the hypothesis", "apoia a hipótese"),
                   "not supported": ("does not support the hypothesis at this scale", "não apoia a hipótese nesta escala"),
                   "too few clean controls": ("says the clean controls are too few to learn from",
                                              "diz que os controles limpos são poucos para aprender")}
        en, pt = reading.get(diag.get("reading", ""), (str(diag.get("reading")), str(diag.get("reading"))))
        n.text("diag_reading", en, pt)
    timings = {"world": ("world_full.json", lambda d: d["seconds"]["total"]),
               "truth": ("truth/meta.json", lambda d: d["seconds"]["total"]),
               "scoring": ("scoring.json", lambda d: d["meta"]["seconds"]["total"]),
               "uplift": ("uplift.json", lambda d: d["meta"]["seconds"]),
               "loop": ("loop.json", lambda d: d["meta"]["seconds"]),
               "diagnostic": ("loop_controls_holdout.json", lambda d: d["meta"]["seconds"]),
               "monitoring": ("monitoring.json", lambda d: d["meta"]["wall_seconds"]),
               "bank": ("bank.json", lambda d: d["meta"]["seconds"]),
               "routing": ("routing_grid.json", lambda d: d["meta"]["seconds"])}
    for key, (name, get) in timings.items():
        d = _read(name)
        if d is not None:
            try:
                n.add(f"minutes_{key}", max(1.0, round(get(d) / 60)), plain(0))
            except (KeyError, TypeError):
                pass
    return n


def fill(template: Path, out: Path, lang: str, numbers: dict[str, dict[str, Any]]) -> list[str]:
    text = template.read_text(encoding="utf-8")
    missing = sorted({k for k in re.findall(r"\{\{(\w+)\}\}", text) if k not in numbers})
    if missing:
        raise SystemExit(f"{template}: no number for {', '.join(missing)}")
    out.write_text(re.sub(r"\{\{(\w+)\}\}", lambda m: numbers[m.group(1)][lang], text), encoding="utf-8")
    return sorted(set(re.findall(r"\{\{(\w+)\}\}", text)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill", nargs=2, metavar=("TEMPLATE", "OUT"), default=None)
    ap.add_argument("--lang", choices=["en", "pt"], default="en")
    args = ap.parse_args(argv)
    items = collect().items
    (RES / "numbers.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.fill:
        used = fill(Path(args.fill[0]), Path(args.fill[1]), args.lang, items)
        print(f"{args.fill[1]}: {len(used)} numbers")
    else:
        print(f"results/numbers.json: {len(items)} numbers")


if __name__ == "__main__":
    main()

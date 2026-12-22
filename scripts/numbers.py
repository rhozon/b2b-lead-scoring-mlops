"""Headline numbers for the README and the pages, read from results/ and never typed by hand.

    python -m scripts.numbers                      # writes results/numbers.json
    python -m scripts.numbers --fill templates/README.md README.md --lang en
    python -m scripts.numbers --fill templates/memo.md docs/memo.md --lang en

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


def points(x: float, lang: str, d: int = 1) -> str:
    """A difference of two rates, in percentage points."""
    return _num(100 * x, d, lang) + (" pontos" if lang == "pt" else " points")


def collected_count(summary: str) -> int:
    """Number of tests selected in pytest's collection summary: 145 in "145 tests collected", 2 in
    "2/146 tests collected (144 deselected)"."""
    m = re.search(r"(\d+)(?:/\d+)? tests? collected", summary)
    if not m:
        raise ValueError(f"no collection summary in: {summary[-200:]}")
    return int(m.group(1))


def count_tests() -> dict[str, int]:
    """Collect every test, slow ones included, and count them; written to results/tests.json."""
    import subprocess
    import sys

    def run(marker: str) -> int:
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                              "-m", marker], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return collected_count(out)

    return {"collected": run("slow or not slow"), "slow": run("slow")}


SEGMENT_PT = {"company size": "porte", "web visits": "visitas ao site", "recent web visits": "visitas recentes ao site",
              "pricing page views": "visitas à página de preços", "tracked page visits": "visitas a páginas rastreadas",
              "e-mail clicks": "cliques em e-mail", "form fills": "formulários preenchidos",
              "webinar attendance": "presença em webinars", "roles engaged": "cargos engajados",
              "known contacts": "contatos conhecidos", "marketing points": "pontos de marketing",
              "recent calls": "ligações recentes", "existing customers": "clientes"}


def segment_text(description: str) -> tuple[str, str]:
    """A segment's description without its share, in EN and PT: "High form fills, low webinar
    attendance (17% of accounts)" gives "High form fills, low webinar attendance" and "Acima da média
    em formulários preenchidos; abaixo em presença em webinars". An unknown measure stops the run."""
    body = description.rsplit(" (", 1)[0]
    if body.lower().startswith("close to the average"):
        return body, "Perto da média em todas as medidas"
    high: list[str] = []
    low: list[str] = []
    for part in body.split(", "):
        level, label = part.split(" ", 1)
        if label not in SEGMENT_PT:
            raise SystemExit(f"segment measure without a PT label: {label}")
        (high if level.lower() == "high" else low).append(SEGMENT_PT[label])

    def joined(xs: list[str]) -> str:
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " e " + xs[-1]

    pt = []
    if high:
        pt.append("acima da média em " + joined(high))
    if low:
        pt.append(("abaixo em " if high else "abaixo da média em ") + joined(low))
    s = "; ".join(pt)
    return body, s[0].upper() + s[1:]


def detection_cell(share: float, median_days: float | None, lang: str) -> str:
    """Share of worlds where a monitor saw a drift, with the median delay in days when it did."""
    s = pct(share, lang, 0)
    return s if not share or median_days is None else f"{s} ({_num(median_days, 0, lang)} d)"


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
    first = _read("pilot_seed32_first_run.json")
    if first:
        # The gate's table shows the five predictions as first run (seed 32); the revised checks come
        # from pilot.json, run later on a new seed.
        c = first["checks"]
        n.add("check1_diff", c["1_s2_beats_s0"]["diff"]["mean"], plain(3))
        n.add("check1_diff_mcse", c["1_s2_beats_s0"]["diff"]["mcse"], plain(3))
        n.add("check2_overlap", c["2_topk_overlap"]["overlap"]["mean"], pct)
        n.add("check3_q4_minus_q1", c["3_loop_qini_falls"]["q4_minus_q1"]["mean"], plain(3))
        n.add("check3_q4_minus_q1_mcse", c["3_loop_qini_falls"]["q4_minus_q1"]["mcse"], plain(3))
        n.add("check3_qini_q1", c["3_loop_qini_falls"]["qini_q1"]["mean"], plain(3))
        n.add("check5_rel_opp", c["5_opp_uplift_exceeds_arr"]["rel_opp"]["mean"], lambda x, lang: pct(x, lang, 0))
        n.add("check5_rel_arr", c["5_opp_uplift_exceeds_arr"]["rel_arr"]["mean"], lambda x, lang: pct(x, lang, 0))
        n.add("gate_first_seed", first["seed"], plain(0))
        n.add("gate_first_reps", len(first["per_rep"]), plain(0))
    u = _read("uplift.json")
    if u:
        for rule, block in u["rules"].items():
            t = block["total"]
            n.add(f"rule_{rule}_truth", t["truth_called_from_list"]["mean"], money)
            n.add(f"rule_{rule}_truth_mcse", t["truth_called_from_list"]["mcse"], money)
            n.add(f"rule_{rule}_holdout", t["holdout_estimate"]["mean"], money)
            n.add(f"rule_{rule}_holdout_mcse", t["holdout_estimate"]["mcse"], money)
            n.add(f"rule_{rule}_realized", t["realized"]["mean"], money)
            n.add(f"rule_{rule}_realized_mcse", t["realized"]["mcse"], money)
        import pandas as pd

        tot = pd.DataFrame(u["by_quarter_rows"]).groupby(["seed", "rule"]).realized.sum().unstack()
        for rule in ("uplift", "value_uplift", "propensity"):
            d = tot[rule] - tot["points"]
            key = "real_uplift" if rule == "uplift" else f"real_{rule}"
            n.add(f"{key}_minus_points", d.mean(), money)
            n.add(f"{key}_minus_points_mcse", d.std(ddof=1) / len(d) ** 0.5, money)
        ov = u["overlap_propensity_uplift_top_k"]
        n.add("overlap_learned", ov["learned"]["mean"], pct)
        n.add("overlap_true", ov["true"]["mean"], pct)
        inf = u["inflation"]
        n.add("inflation_opp", inf["true_rel_opp"]["mean"], lambda x, lang: pct(x, lang, 0))
        n.add("inflation_arr", inf["true_rel_arr"]["mean"], lambda x, lang: pct(x, lang, 0))
        n.add("spill_outside_called", u["spillover"]["outside_list_called_within_180d"]["mean"], pct)
        for group, fits in u["learners"].items():
            for learner, s in fits.items():
                n.add(f"qini_{group}_{learner}", s["mean"], plain(3))
                n.add(f"qini_{group}_{learner}_mcse", s["mcse"], plain(3))
        n.add("uplift_reps", u["meta"]["reps"], plain(0))
        n.add("forest_reps", u["learners"]["randomized"]["causal_forest"]["n"], plain(0))
        # the holdout: CUPED, the always-valid interval on the first world, and what one quarter of
        # holdout can tell apart
        pl = u["planner"]
        cr = pl["cuped_variance_ratio"]
        n.add("cuped_cut", 1 - cr["mean"], pct)
        n.add("cuped_cut_mcse", cr["mcse"], pct)
        seq = pl["sequential_first_world"]
        def stays_above_zero(lo: list[float]) -> int:
            """The first look (from 1) after which the interval's lower end never falls to zero again."""
            last_down = max((i for i, x in enumerate(lo, 1) if x <= 0), default=0)
            return last_down + 1

        end = seq[-1]
        n.add("seq_looks", len(seq), plain(0))
        n.add("seq_stay_av", stays_above_zero([s["lo"] for s in seq]), plain(0))
        n.add("seq_stay_fixed", stays_above_zero([s["fixed_lo"] for s in seq]), plain(0))
        n.add("seq_diff_end", end["diff"], points)
        n.add("seq_lo_end", end["lo"], lambda x, lang: _num(100 * x, 1, lang))   # "10.2 to 15.8 points"
        n.add("seq_hi_end", end["hi"], points)
        n.add("seq_width_ratio", (end["hi"] - end["lo"]) / (end["fixed_hi"] - end["fixed_lo"]), plain(1))
        n.add("holdout_base_rate", pl["base_rate_opp90"], pct)
        bqr = pd.DataFrame(u["by_quarter_rows"])
        nq = bqr.quarter.nunique()
        gap = tot["points"] - tot["uplift"]
        n.add("voi_gap_q", gap.mean() / nq, money)
        n.add("voi_gap_q_mcse", gap.std(ddof=1) / len(gap) ** 0.5 / nq, money)
        se_q = float(bqr[bqr.rule.isin(["points", "uplift"])].holdout_se.median())
        n.add("voi_hold_se_q", se_q, money)
        n.add("voi_se_over_gap", se_q / (gap.mean() / nq), plain(0))
        n.add("uplift_quarters", nq, plain(0))
    if p:
        c4 = p["checks"]["4_d4_segment_calibration"]
        n.add("check4r_did", c4["did_log_oe"]["mean"], plain(3))
        n.add("check4r_did_mcse", c4["did_log_oe"]["mcse"], plain(3))
        n.add("check4r_psi", c4["psi_max"]["mean"], plain(3))
        n.add("gate_seed", p["seed"], plain(0))
        n.add("gate_reps", len(p["per_rep"]), plain(0))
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
        segs = sorted(sc["segments"], key=lambda s: s["segment"])
        total = sum(s["accounts"] for s in segs)
        rows_en, rows_pt = [], []
        for s in segs:
            en, pt = segment_text(s["description"])
            share = s["accounts"] / total
            rows_en.append(f"| {s['segment']} | {en} | {pct(share, 'en', 0)} |")
            rows_pt.append(f"| {s['segment']} | {pt} | {pct(share, 'pt', 0)} |")
        n.text("seg_rows", "\n".join(rows_en), "\n".join(rows_pt))
        n.add("seg_count", len(segs), plain(0))
        n.add("seg_accounts", total, plain(0))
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
            n.add(f"loop_holdout_cost_q_{tag}", sum(q["holdout_cost"]["mean"] for q in block.values()) / len(block), money)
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
    wf = _read("world_full.json")
    if wf:
        import yaml

        cfg = yaml.safe_load((ROOT / "configs" / "world.yaml").read_text(encoding="utf-8"))
        n.add("k_full", cfg["capacity"]["per_30000_accounts"] * wf["n_accounts"] / 30000, plain(0))
    old = _read("scoring_before_label_fix.json")
    if old:
        n.add("s2_slope_obs_before_fix", old["models"]["S2"]["calibration_slope_observed"], plain(2))
        n.add("s2_lift_truth_before_fix", old["models"]["S2"]["lift_at_k_truth"], plain(2))
    mo = _read("monitoring.json")
    if mo:
        s = mo["summary"]
        n.add("mon_reps", mo["meta"]["reps"], plain(0))
        n.add("mon_accounts", mo["meta"]["n_accounts"], plain(0))
        n.add("mon_hours", mo["meta"]["wall_seconds"] / 3600, plain(1))
        n.add("mon_jobs", mo["meta"]["jobs"], plain(0))
        for m, fa in s["false_alarms_per_year_null"].items():
            n.add(f"fa_{m}", fa["mean"], plain(2))
            n.add(f"fa_{m}_mcse", fa["mcse"], plain(2))
        for drift, block in s["detection"].items():
            d = drift.split("_")[0]
            shares = []
            for m in ("m1", "m2", "m3", "m4", "m5", "m6"):
                if m not in block:
                    continue
                share = block[m]["detected_share"]["share"]
                shares.append(share)
                med = block[m]["delay_days_if_detected"].get("median") if share else None
                n.add(f"det_{d}_{m}", share, lambda x, lang: pct(x, lang, 0))
                n.add(f"det91_{d}_{m}", block[m]["within_91d"]["share"], lambda x, lang: pct(x, lang, 0))
                if med is not None:
                    n.add(f"delay_{d}_{m}", med, plain(0))
                # D2's twin differs before the start (duplicate leads are drawn over the whole
                # history), so cells of monitors that read the retrained model or its labels carry a mark.
                mark = "\u2020" if d == "d2" and m in ("m2", "m4", "m6") else ""
                n.text(f"cell_{d}_{m}", detection_cell(share, med, "en") + mark, detection_cell(share, med, "pt") + mark)
            n.add(f"det_{d}_max", max(shares), lambda x, lang: pct(x, lang, 0))
        for pol, b in s["policies"].items():
            n.add(f"pol_{pol}_inc_arr", b["inc_arr"]["mean"], money)
            n.add(f"pol_{pol}_inc_arr_mcse", b["inc_arr"]["mcse"], money)
            n.add(f"pol_{pol}_minus_r0", b["minus_R0"]["mean"], money)
            n.add(f"pol_{pol}_minus_r0_mcse", b["minus_R0"]["mcse"], money)
            n.add(f"pol_{pol}_retrains", b["n_retrain"]["mean"], plain(1))
        best_pol = s["best_policy_by_mean_inc_arr"]
        n.text("pol_best", best_pol)
        n.add("pol_best_minus_r0", s["policies"][best_pol]["minus_R0"]["mean"], money)
        n.add("pol_best_minus_r0_mcse", s["policies"][best_pol]["minus_R0"]["mcse"], money)
    md = _read("m5_diagnostic.json")
    if md:
        import inspect

        from leadflow.diagnostics import m5_headroom
        from leadflow.monitor import m5_sequential_risk

        s = md["summary"]
        c91, end = sorted(s)
        rows = [r for r in md["rows"] if r["checkpoint"] == end]
        hit = rows[0]["hit_sectors"]
        paired = [r["drop"]["hit"] for r in rows if r["drop"]["hit"]["n"]]
        n.add("m5d_reps", md["meta"]["reps"], plain(0))
        n.add("m5d_min_n", inspect.signature(m5_sequential_risk).parameters["min_n"].default, plain(0))
        n.add("m5d_hit_tracked", len({r["rep"] for r in md["rows"] if any(g in r["m5"] for g in hit)}), plain(0))
        n.add("m5d_pairs", sum(p["n"] for p in paired), plain(0))
        n.add("m5d_pair_worlds", len(paired), plain(0))
        n.add("m5d_drop_hit", s[end]["drop_hit"]["drop"]["mean"], points)
        n.add("m5d_drop_hit_max", max(abs(p["drop"]) for p in paired), points)
        pos = sum(round(p["rate_twin"] * p["n"]) for p in paired)
        n.add("m5d_pos", pos, plain(0))
        n.add("m5d_rate_hit", pos / sum(p["n"] for p in paired), lambda x, lang: pct(x, lang, 0))
        groups = [g for r in rows for g in r["m5"].values()]
        n.add("m5d_groups", len(groups), plain(0))
        n.add("m5d_short", sum(not m5_headroom(g)["can_ring"] for g in groups), plain(0))
        pooled = [r["m5"]["all"] for r in rows if "all" in r["m5"]]
        heads = [m5_headroom(g)["headroom"] for g in pooled]
        n.add("m5d_head_lo", min(heads), points)
        n.add("m5d_head_hi", max(heads), points)
        n.add("m5d_src_alone", sum(g["radius_source"] > m5_headroom(g)["headroom"] for g in pooled), plain(0))
        n.add("m5d_src_lo", min(g["source_risk"] for g in pooled), lambda x, lang: pct(x, lang, 0))
        n.add("m5d_src_hi", max(g["source_risk"] for g in pooled), lambda x, lang: pct(x, lang, 0))
        n.add("m5d_drop_rest", s[end]["drop_rest"]["drop"]["mean"], lambda x, lang: points(x, lang, 2))
        n.add("m5d_drop_rest_mcse", s[end]["drop_rest"]["drop"]["mcse"], lambda x, lang: points(x, lang, 2))
        n.add("m5d_before", s[end]["entries_before"]["mean"], plain(1))
        n.add("m5d_after", s[end]["entries_after"]["mean"], plain(1))
        n.add("m5d_after_91", s[c91]["entries_after"]["mean"], plain(1))
        n.add("m5d_after_share", s[end]["entries_after_share"]["mean"], lambda x, lang: pct(x, lang, 0))
        n.add("m5d_seen", s[end]["m5_all"]["excess_seen"]["mean"], points)
        n.add("m5d_seen_twin", s[end]["m5_twin_all"]["excess_seen"]["mean"], points)
        n.add("m5d_needed", s[end]["m5_all"]["excess_needed"]["mean"], points)
        n.add("m5d_seconds", md["meta"]["wall_seconds"], plain(0))
    bk = _read("bank.json")
    if bk:
        t = bk["temporal_vs_shuffled"]
        n.add("bank_rows", bk["meta"]["rows"], plain(0))
        n.add("bank_auc_temporal", t["auc_temporal"], plain(3))
        n.add("bank_auc_shuffled", t["auc_shuffled"]["mean"], plain(3))
        n.add("bank_auc_shuffled_sd", t["auc_shuffled"]["sd"], plain(3))
        n.add("bank_shuffle_reps", t["auc_shuffled"]["reps"], plain(0))
        n.add("bank_train_rate", t["train_rate_temporal"], pct)
        n.add("bank_test_rate", t["test_rate_temporal"], pct)
        n.add("bank_train_share", t["train_share"], lambda x, lang: pct(x, lang, 0))
        mon = bk["monitors"]
        n.add("bank_origins", mon["origins"], plain(0))
        n.add("bank_broke", mon["origins_where_calibration_broke"], plain(0))
        for m in ("m1", "m2", "m3", "m4", "m5", "m6"):
            for when in ("rang_before_break", "rang_same_month", "rang_after_break", "never_rang"):
                n.add(f"bank_{m}_{when.replace('rang_', '').replace('_break', '').replace('_month', '')}",
                      mon[m][when], plain(0))
            if mon[m]["median_months_of_warning"] is not None:
                n.add(f"bank_{m}_warning", mon[m]["median_months_of_warning"], plain(1))
    rg = _read("routing_grid.json")
    if rg:
        ks, ex, pols = rg["k"], rg["explore"], rg["policies"]
        n.add("rg_reps", rg["meta"]["reps"], plain(0))
        n.add("rg_accounts", rg["meta"]["n_accounts"], plain(0))
        n.add("rg_k_min", min(ks), plain(0))
        n.add("rg_k_max", max(ks), plain(0))
        n.add("rg_explore_max", max(ex), lambda x, lang: pct(x, lang, 0))
        n.add("rg_base_k", rg["meta"]["base_k"], plain(0))
        cells = [(i, j) for i in range(len(ks)) for j in range(len(ex))]
        best = [max(pols, key=lambda r: pols[r]["truth_inc_arr"][i][j]) for i, j in cells]
        n.add("rg_cells", len(cells), plain(0))
        for rule in pols:
            n.add(f"rg_{rule}_best", best.count(rule), plain(0))
        i, j = ks.index(rg["meta"]["base_k"]), ex.index(0.05)
        for rule, b in pols.items():
            n.add(f"rg_{rule}_truth", b["truth_inc_arr"][i][j], money)
            n.add(f"rg_{rule}_truth_mcse", b["truth_inc_arr_mcse"][i][j], money)
            n.add(f"rg_{rule}_est", b["estimated"][i][j], money)
            n.add(f"rg_{rule}_est_mcse", b["estimated_mcse"][i][j], money)
        est = [b["estimated_mcse"][a][c] for b in pols.values() for a, c in cells]
        tru = [b["truth_inc_arr_mcse"][a][c] for b in pols.values() for a, c in cells]
        n.add("rg_se_ratio", sum(est) / sum(tru), plain(1))
    ci = _read("ci_deploy.json")
    if ci:
        ld = ci["load"]
        for q in ("p50", "p95", "p99"):
            n.add(f"ci_{q}", ld[f"{q}_ms"], plain(0))
        n.add("ci_requests", ld["requests"], plain(0))
        n.add("ci_errors", ld["errors"], plain(0))
        n.add("ci_concurrency", ld["concurrency"], plain(0))
        n.text("ci_duration", ld["duration"].replace("s", " s"))
        n.add("ci_replicas", ci["cluster"]["replicas_ready"], plain(0))
        n.add("ci_smoke_scored", ci["smoke"]["scored"], plain(0))
        n.add("ci_smoke_warnings", ci["smoke"]["with_warnings"], plain(0))
        n.text("ci_run", ci["run"])
        n.text("ci_image", ci["image_id"].split(":")[-1][:12])
    tc = _read("tests.json")
    if tc:
        n.add("test_count", tc["collected"], plain(0))
        n.add("test_count_slow", tc["slow"], plain(0))
    timings = {"world": ("world_full.json", lambda d: d["seconds"]["total"]),
               "truth": ("truth/meta.json", lambda d: d["seconds"]["total"]),
               "scoring": ("scoring.json", lambda d: d["meta"]["seconds"]["total"]),
               "uplift": ("uplift.json", lambda d: d["meta"]["seconds"]),
               "loop": ("loop.json", lambda d: d["meta"]["seconds"]),
               "diagnostic": ("loop_controls_holdout.json", lambda d: d["meta"]["seconds"]),
               "monitoring": ("monitoring.json", lambda d: d["meta"]["wall_seconds"]),
               "m5d": ("m5_diagnostic.json", lambda d: d["meta"]["wall_seconds"]),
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
    ap.add_argument("--count-tests", action="store_true", help="collect the test suite into results/tests.json first")
    args = ap.parse_args(argv)
    if args.count_tests:
        (RES / "tests.json").write_text(json.dumps(count_tests(), indent=2) + "\n", encoding="utf-8")
    items = collect().items
    (RES / "numbers.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.fill:
        used = fill(Path(args.fill[0]), Path(args.fill[1]), args.lang, items)
        print(f"{args.fill[1]}: {len(used)} numbers")
    else:
        print(f"results/numbers.json: {len(items)} numbers")


if __name__ == "__main__":
    main()

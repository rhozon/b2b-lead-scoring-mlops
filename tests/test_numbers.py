import pytest

from scripts.numbers import fill, money, pct


def test_money_and_pct_in_both_languages():
    assert money(1114805.0, "en") == "$1.11M" and money(1114805.0, "pt") == "US$ 1,11 mi"
    assert money(-45200.0, "en") == "-$45K" and money(45200.0, "pt") == "US$ 45 mil"
    assert pct(0.2394, "en") == "23.9%" and pct(0.2394, "pt") == "23,9%"


def test_fill_replaces_known_keys_and_refuses_unknown(tmp_path):
    nums = {"a": {"value": 1.0, "en": "$1.00M", "pt": "US$ 1,00 mi"}}
    src, out = tmp_path / "t.md", tmp_path / "o.md"
    src.write_text("Gain {{a}}.", encoding="utf-8")
    assert fill(src, out, "pt", nums) == ["a"] and out.read_text(encoding="utf-8") == "Gain US$ 1,00 mi."
    src.write_text("Gain {{a}} and {{b}}.", encoding="utf-8")
    with pytest.raises(SystemExit, match="b"):
        fill(src, out, "en", nums)


def test_detection_cell_reads_share_and_median_delay():
    from scripts.numbers import detection_cell

    assert detection_cell(1.0, 80.0, "en") == "100% (80 d)" and detection_cell(1.0, 80.0, "pt") == "100% (80 d)"
    assert detection_cell(0.37, 265.0, "pt") == "37% (265 d)"
    assert detection_cell(0.0, None, "en") == "0%"


def test_segment_descriptions_in_both_languages():
    from scripts.numbers import segment_text

    en, pt = segment_text("High form fills, low webinar attendance, high roles engaged (17% of accounts)")
    assert en == "High form fills, low webinar attendance, high roles engaged"
    assert pt == "Acima da média em formulários preenchidos e cargos engajados; abaixo em presença em webinars"
    assert segment_text("Low form fills (63% of accounts)")[1] == "Abaixo da média em formulários preenchidos"
    with pytest.raises(SystemExit, match="mystery"):
        segment_text("High mystery score (5% of accounts)")


@pytest.mark.parametrize("name", ["README.md", "memo.md", "page.en.qmd", "page.pt.qmd"])
def test_templates_have_a_number_for_every_key(name):
    import re

    from scripts.numbers import ROOT, collect

    text = (ROOT / "templates" / name).read_text(encoding="utf-8")
    items = collect().items
    assert sorted({k for k in re.findall(r"\{\{(\w+)\}\}", text) if k not in items}) == []


def test_collected_count_reads_pytest_summary():
    from scripts.numbers import collected_count

    assert collected_count("tests/test_a.py::t\n\n145 tests collected in 9.04s\n") == 145
    assert collected_count("2/146 tests collected (144 deselected) in 9.04s") == 2
    assert collected_count("1 test collected in 0.10s") == 1


def test_page_labels_and_differences_come_from_results():
    import json

    import numpy as np
    import pandas as pd

    from scripts.numbers import ROOT, collect

    it = collect().items
    res = ROOT / "results"
    first = json.loads((res / "pilot_seed32_first_run.json").read_text(encoding="utf-8"))
    c3 = first["checks"]["3_loop_qini_falls"]["q4_minus_q1"]["mean"]
    assert it["check3_q4_minus_q1"]["value"] == c3 and it["gate_first_reps"]["value"] == len(first["per_rep"])
    assert it["check1_diff"]["value"] == first["checks"]["1_s2_beats_s0"]["diff"]["mean"]
    up = json.loads((res / "uplift.json").read_text(encoding="utf-8"))
    assert it["forest_reps"]["value"] == up["learners"]["randomized"]["causal_forest"]["n"]
    tot = pd.DataFrame(up["by_quarter_rows"]).groupby(["seed", "rule"]).realized.sum().unstack()
    d = tot.uplift - tot.points
    assert abs(it["real_uplift_minus_points"]["value"] - d.mean()) < 1e-6
    assert abs(it["real_uplift_minus_points_mcse"]["value"] - d.std(ddof=1) / np.sqrt(len(d))) < 1e-6
    assert abs(it["rule_points_realized"]["value"] - up["rules"]["points"]["total"]["realized"]["mean"]) < 1e-6
    assert it["inflation_opp"]["en"].endswith("%") and it["check5_rel_opp"]["en"].endswith("%")
    for m in ("m2", "m4", "m6"):
        assert it[f"cell_d2_{m}"]["en"].endswith("\u2020")
    assert not it["cell_d2_m1"]["en"].endswith("\u2020")


def test_m5_numbers_state_what_the_sample_allowed():
    import json

    from leadflow.diagnostics import m5_headroom
    from scripts.numbers import ROOT, collect

    it = collect().items
    md = json.loads((ROOT / "results" / "m5_diagnostic.json").read_text(encoding="utf-8"))
    end = max(md["summary"])
    rows = [r for r in md["rows"] if r["checkpoint"] == end]
    groups = [g for r in rows for g in r["m5"].values()]
    assert it["m5d_groups"]["value"] == len(groups)
    assert it["m5d_short"]["value"] == sum(not m5_headroom(g)["can_ring"] for g in groups)
    pairs = [r["drop"]["hit"] for r in rows if r["drop"]["hit"]["n"]]
    pos = sum(round(p["rate_twin"] * p["n"]) for p in pairs)
    assert it["m5d_pos"]["value"] == pos
    assert abs(it["m5d_rate_hit"]["value"] - pos / sum(p["n"] for p in pairs)) < 1e-12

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

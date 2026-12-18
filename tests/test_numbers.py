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

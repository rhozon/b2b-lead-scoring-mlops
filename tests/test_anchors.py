from datetime import date

from leadflow.anchors import load_calendar, load_firms

SIZES = {"20-99", "100-499", "500-999", "1000-4999", "5000-9999", "10000+"}


def test_firms_shares():
    f = load_firms()
    assert set(f.size_class) == SIZES
    assert f.naics2.nunique() >= 15 and (f.firms > 0).all()
    assert {"naics2", "size_class", "firms", "employees"} <= set(f.columns)


def test_firms_small_classes_dominate():
    f = load_firms()
    share = f.groupby("size_class").firms.sum() / f.firms.sum()
    assert share["20-99"] > share["100-499"] > share["10000+"]


def test_calendar():
    c = load_calendar()
    assert date(2024, 11, 28) in c.holidays  # Thanksgiving 2024
    assert date(2025, 3, 31) in c.quarter_ends
    assert c.fiscal_year_ends.get("default", 12) == 12
    assert all(date(2022, 1, 1) <= d <= date(2025, 12, 31) for d in c.holidays)


def test_data_folder_defaults_to_the_home_folder(monkeypatch):
    from pathlib import Path

    from leadflow.anchors import data_dir

    monkeypatch.delenv("LEADS_DATA", raising=False)
    assert data_dir() == Path.home() / "data" / "b2b-leads"
    monkeypatch.setenv("LEADS_DATA", "elsewhere")
    assert data_dir() == Path("elsewhere")


def test_no_machine_paths_in_code():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    files = [p for d in ("leadflow", "scripts", "R", "warehouse", "dags", "pipelines", "app", "deploy", ".github")
             if (root / d).exists() for p in (root / d).rglob("*")
             if p.is_file() and p.suffix in (".py", ".R", ".yml", ".yaml", ".sql", ".js", ".html", ".sh")]
    bad = [str(p.relative_to(root)) for p in files
           if re.search(r"[A-Za-z]:[/\\\\]Users[/\\\\]", p.read_text(encoding="utf-8", errors="replace"))]
    assert not bad, bad

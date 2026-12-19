"""The docs describe the code: score and monitor names as the code and README use them."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORDS = {"M1": "input", "M2": "score", "M3": "quality", "M4": "precision", "M5": "partial", "M6": "matured"}


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_model_card_names_the_scores_as_the_readme_does():
    card = _text("docs/model_card.md")
    assert "S0 (random)" not in card and re.search(r"S0 \([^)]*points", card)
    assert re.search(r"S1 \([^)]*fitted", card)


def test_monitor_numbers_match_their_names():
    for doc in ("docs/model_card.md", "docs/runbook.md"):
        text = _text(doc).lower()
        for m, word in WORDS.items():
            for hit in re.finditer(rf"\({m.lower()}\)", text):
                before = text[max(0, hit.start() - 60):hit.start()]
                assert word in before, (doc, m, before)


def test_runbook_says_where_the_label_monitors_run():
    run = _text("docs/runbook.md")
    assert "monitoring study" in run and "M1 to M4" in run
    assert "label monitors as labels mature" not in _text("templates/README.md")


RETRACTED = {
    "templates/README.md": ["before any estimator touched them", "never dropped", "none is typed by hand", "by a factor of",
                            "pull/1", "the true lead-to-account key) never reaches", "label it reads does not move"],
    "templates/page.en.qmd": ["before any estimator touched them", "never dropped", "by a factor of",
                              "label cannot show", "reaches an\nestimator, the API or the app"],
    "templates/page.pt.qmd": ["antes que\nqualquer estimador", "nunca descartados", "multiplica a chance",
                              "constrói um vendedor", "rótulo não mostra"],
    "app/data.json": ["pull/1", "not a customer yet"],
}


def test_retracted_claims_stay_out():
    for name, phrases in RETRACTED.items():
        text = _text(name)
        assert [p for p in phrases if p in text] == [], name

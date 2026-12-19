"""Real anchors of the synthetic world: U.S. firm counts by sector and size, and the U.S. calendar."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SIZE_CLASSES = ["20-99", "100-499", "500-999", "1000-4999", "5000-9999", "10000+"]
# Midpoint headcount used to place a simulated firm inside its SUSB size class.
SIZE_BOUNDS = {
    "20-99": (20, 99),
    "100-499": (100, 499),
    "500-999": (500, 999),
    "1000-4999": (1000, 4999),
    "5000-9999": (5000, 9999),
    "10000+": (10000, 60000),
}


def data_dir() -> Path:
    """Where generated worlds, the warehouse and Monte Carlo outputs live (outside the repo)."""
    return Path(os.environ["LEADS_DATA"]) if os.environ.get("LEADS_DATA") else Path.home() / "data" / "b2b-leads"


def load_firms(path: Path | None = None) -> pd.DataFrame:
    """SUSB 2022 firm counts by NAICS sector and enterprise employment size (20+ employees)."""
    path = path or ROOT / "public" / "susb_firms.csv"
    f = pd.read_csv(path, dtype={"naics2": str})
    f["size_class"] = pd.Categorical(f["size_class"], categories=SIZE_CLASSES, ordered=True)
    return f.sort_values(["naics2", "size_class"]).reset_index(drop=True)


@dataclass
class Calendar:
    holidays: list[date]
    quarter_ends: list[date]
    fiscal_year_ends: dict[str, int] = field(default_factory=lambda: {"default": 12})

    def fiscal_month(self, naics2: str) -> int:
        return int(self.fiscal_year_ends.get(naics2, self.fiscal_year_ends.get("default", 12)))


def load_calendar(path: Path | None = None) -> Calendar:
    path = path or ROOT / "configs" / "calendar.yaml"
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    hol = sorted(date.fromisoformat(str(d)) for year in raw["holidays"].values() for d in year.values())
    qe = sorted(date.fromisoformat(str(d)) for d in raw["quarter_ends"])
    fye = {str(k): int(v) for k, v in raw["fiscal_year_end_month"].items()}
    return Calendar(holidays=hol, quarter_ends=qe, fiscal_year_ends=fye)

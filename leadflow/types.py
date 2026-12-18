"""Shared data types."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd


@dataclass
class RawTables:
    """Observed tables only. Hidden state of the world never appears here."""

    accounts: pd.DataFrame
    leads: pd.DataFrame
    engagement: pd.DataFrame
    opportunities: pd.DataFrame
    decisions: pd.DataFrame
    extra: dict[str, Any] = field(default_factory=dict)  # source-system exports: DataFrames, GA4 as Arrow


@dataclass
class Selection:
    called: list[int]
    holdout: list[int]
    explore: list[int]

    def __post_init__(self) -> None:
        ids = list(self.called) + list(self.holdout) + list(self.explore)
        if len(ids) != len(set(ids)):
            raise ValueError("an account appears in more than one list")


@dataclass
class ProductionState:
    """What a routing policy may see on the Monday of `week`.

    `observed()` returns the observed tables up to the end of the previous day. `oracle` is set only
    by the simulator for truth-only policies (oracle rankings, the reps' judgement in the legacy
    period); estimators never receive it.
    """

    week: date
    observed: Callable[[], RawTables | None]
    oracle: Callable[[str], pd.Series] | None = None


class RoutingPolicy(Protocol):
    name: str

    def select(self, state: ProductionState, eligible: pd.DataFrame, k: int,
               rng: np.random.Generator) -> Selection: ...


@dataclass
class Truth:
    value: float
    mcse: float


@dataclass
class DriftEvent:
    """A planted drift and the harm it does to the 2023 champion, measured against a twin world where
    only that drift is neutralized (same seed, same draws)."""

    name: str
    start: date
    kind: Literal["benign", "harmful"]
    harm_auc: float
    harm_oe: float
    note: str = ""


@dataclass
class Est:
    """An estimate with its standard error and 95% interval."""

    value: float
    se: float
    ci: tuple[float, float]
    note: str = ""


@dataclass
class ProductionLog:
    """What a production run leaves behind, week by week.

    - `features[week]`: the eligible frame the rule saw (observable columns only);
    - `selections[week]`: what it chose;
    - `scores[week]`: the scores it ranked by, indexed by account (production weeks of score rules);
    - `propensity[week]`: each eligible account's known chance of being called that week, for rules
      that randomize (holdout, exploration or a random draw);
    - `top_chance[week]`: each eligible account's chance of being put on the top list, whose held-out
      accounts are locked out of calls for 26 weeks (1 or 0 for a score rule, the list share for a
      random score);
    - `phase[week]`: "legacy" or "production";
    - `retrain_dates` and `models[date]`: when a model was fitted or kept, and a short note on it.

    `observed()` returns the observed tables as of the latest retrain while the run goes on, and as
    of the end of the run afterwards. `run` is the simulator's handle, set after the run: truth code
    may use it, estimators may not.
    """

    start: date
    end: date
    retrain_dates: list[date] = field(default_factory=list)
    features: dict[date, pd.DataFrame] = field(default_factory=dict)
    selections: dict[date, Selection] = field(default_factory=dict)
    scores: dict[date, pd.Series] = field(default_factory=dict)
    propensity: dict[date, pd.Series] = field(default_factory=dict)
    top_chance: dict[date, pd.Series] = field(default_factory=dict)
    phase: dict[date, str] = field(default_factory=dict)
    models: dict[date, str] = field(default_factory=dict)
    observed: Callable[[], RawTables | None] = field(default=lambda: None)
    run: Any = None

    def record(self, t: int, week: date, eligible: pd.DataFrame, selection: Selection, phase: str) -> None:
        self.features[week] = eligible
        self.selections[week] = selection
        self.phase[week] = phase

    def weeks(self, phase: str | None = None) -> list[date]:
        return [w for w in self.features if phase is None or self.phase[w] == phase]

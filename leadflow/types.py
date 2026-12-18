"""Shared data types."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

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
    extra: dict[str, pd.DataFrame] = field(default_factory=dict)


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
class Est:
    value: float
    se: float
    ci: tuple[float, float]
    note: str = ""

"""Routing policies: who sales calls this week, under a weekly capacity of k accounts."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from .types import ProductionState, Selection


def _z(x: pd.Series) -> pd.Series:
    sd = x.std()
    return (x - x.mean()) / sd if sd and np.isfinite(sd) else x * 0.0


@dataclass
class NoCall:
    name: str = "no_call"

    def select(self, state, eligible, k, rng) -> Selection:
        return Selection([], [], [])


@dataclass
class RandomPolicy:
    """k accounts drawn at random from the eligible ones; every eligible account has chance k / n."""

    name: str = "random"
    last_propensity: pd.Series | None = field(default=None, init=False, repr=False)

    def select(self, state, eligible, k, rng) -> Selection:
        n = min(k, len(eligible))
        ids = rng.choice(eligible.account_id.to_numpy(), size=n, replace=False) if n else []
        if len(eligible):
            self.last_propensity = pd.Series(n / len(eligible), index=eligible.account_id.to_numpy())
        return Selection([int(i) for i in ids], [], [])


@dataclass
class LegacyPoints:
    """The marketing automation points rule: an account with a lead above the cutoff joins the queue.

    Reps pick from the queue, preferring the most engaged accounts and using their own judgement
    (`cherry_pick` is the weight of that judgement, a noisy view of intent that the data never
    record). Nothing is randomized.
    """

    cutoff: float
    cherry_pick: float
    name: str = "legacy_points"

    def select(self, state, eligible, k, rng) -> Selection:
        q = eligible[eligible.points >= self.cutoff]
        if q.empty:
            return Selection([], [], [])
        pick = (1 - self.cherry_pick) * _z(q.points)
        if self.cherry_pick > 0 and state.oracle is not None:
            pick = pick + self.cherry_pick * _z(state.oracle("rep_signal").reindex(q.account_id).set_axis(q.index))
        pick = pick + 1e-6 * rng.normal(size=len(q))
        top = q.loc[pick.sort_values(ascending=False).index[:k]]
        return Selection([int(i) for i in top.account_id], [], [])


@dataclass
class OracleTopK:
    """Truth only: the k accounts with the highest true probability of winning if called
    (`p_called`) or the highest true uplift in ARR (`uplift_arr`)."""

    by: Literal["p_called", "uplift_arr", "uplift_opp", "uplift_won"]
    name: str = field(default="")

    def __post_init__(self) -> None:
        self.name = self.name or f"oracle_{self.by}"

    def select(self, state, eligible, k, rng) -> Selection:
        if state.oracle is None:
            raise RuntimeError("oracle policies need the simulator's truth hook")
        s = state.oracle(self.by).reindex(eligible.account_id)
        top = s.sort_values(ascending=False).index[:k]
        return Selection([int(i) for i in top], [], [])


@dataclass
class ScorePolicy:
    """Production rule: the top accounts by a score, minus a randomized holdout, plus exploration.

    `explore` is a share of the week's capacity given to accounts drawn at random from all eligible
    accounts outside the top list. `holdout` is the share of the top list drawn not to be called.
    Both are computed on the week's actual queue size. `top_is_random` says the scorer is a random
    draw, so every eligible account had the same chance of making the top list.
    """

    scorer: Callable[[pd.DataFrame], pd.Series]
    featurize: Callable[[ProductionState, pd.DataFrame], pd.DataFrame]
    holdout: float = 0.10
    explore: float = 0.05
    name: str = "score"
    top_is_random: bool = False
    last_scores: pd.Series | None = field(default=None, init=False, repr=False)
    last_propensity: pd.Series | None = field(default=None, init=False, repr=False)
    last_top_chance: pd.Series | None = field(default=None, init=False, repr=False)

    def select(self, state, eligible, k, rng) -> Selection:
        n = len(eligible)
        if n == 0:
            return Selection([], [], [])
        size = min(k, n)
        n_explore = int(round(self.explore * size))
        n_top = size - n_explore
        X = self.featurize(state, eligible)
        s = pd.Series(np.asarray(self.scorer(X), dtype=float), index=eligible.index)
        s = s.fillna(-np.inf)
        self.last_scores = pd.Series(s.to_numpy(), index=eligible.account_id.to_numpy())
        order = s.sort_values(ascending=False, kind="mergesort").index
        top_idx, rest_idx = order[:n_top], order[n_top:]
        top_ids = eligible.loc[top_idx, "account_id"].to_numpy()
        n_hold = int(round(self.holdout * len(top_ids)))
        hold = rng.choice(top_ids, size=n_hold, replace=False) if n_hold else np.array([], dtype=int)
        called = [int(i) for i in top_ids if i not in set(hold.tolist())]
        rest_ids = eligible.loc[rest_idx, "account_id"].to_numpy()
        n_explore = min(n_explore, len(rest_ids))
        expl = rng.choice(rest_ids, size=n_explore, replace=False) if n_explore else np.array([], dtype=int)
        e = np.full(n, n_explore / len(rest_ids) if len(rest_ids) else 0.0)
        e[: len(top_ids)] = (len(top_ids) - n_hold) / len(top_ids) if len(top_ids) else 0.0
        ids = np.concatenate([top_ids, rest_ids])
        self.last_propensity = pd.Series(e, index=ids)
        pi = np.full(n, len(top_ids) / n) if self.top_is_random else (np.arange(n) < len(top_ids)).astype(float)
        self.last_top_chance = pd.Series(pi, index=ids)
        return Selection(called, [int(i) for i in hold], [int(i) for i in expl])


def count_featurize(state: ProductionState, eligible: pd.DataFrame) -> pd.DataFrame:
    """Minimal count-based features used in the pilot (the simulator attaches them to `eligible`)."""
    from .world import FEATURES

    X = eligible[FEATURES].astype(float).copy()
    X["log_employees"] = np.log(eligible.employees.astype(float))
    return X

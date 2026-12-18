"""Estimands from the simulator's truth. Only truth and evaluation code imports this module."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

import numpy as np
import pandas as pd

from .policies import NoCall
from .rng import rep_seed
from .types import RoutingPolicy, Truth
from .world import HORIZON, Run, World, WorldConfig


def true_uplift(run: Run, week: date, outcome: Literal["arr180", "opp90", "won180"] = "arr180") -> pd.Series:
    """True effect of one call this week on each eligible account (intention to treat)."""
    po = run.potential_outcomes(week)
    col = {"arr180": ("arr180_1", "arr180_0"), "opp90": ("p_opp90_1", "p_opp90_0"),
           "won180": ("p_won180_1", "p_won180_0")}[outcome]
    v = po[col[0]].to_numpy() - po[col[1]].to_numpy()
    return pd.Series(v, index=po.account_id.to_numpy(), name=f"uplift_{outcome}")


def won_arr(run: Run, start: date, end: date) -> float:
    """ARR of won opportunities created from `start` to 26 weeks after `end`."""
    o = run.opps_all
    lo, hi = pd.Timestamp(start), pd.Timestamp(end + timedelta(weeks=HORIZON))
    m = (o.created_date >= lo) & (o.created_date <= hi) & o.is_won
    return float(o.amount[m].sum())


def truth_policy_value(cfg: WorldConfig, seed: int, policy: RoutingPolicy, start: date, end: date,
                       n_rep: int) -> Truth:
    """Incremental won ARR of `policy` over no calls from `start` to `end`, with common random
    numbers: each replicate world runs both rules on the same draws."""
    diffs = []
    for r in range(n_rep):
        w = World(cfg, rep_seed(seed, r))
        diffs.append(won_arr(w.run(policy, start, end), start, end) - won_arr(w.run(NoCall(), start, end), start, end))
    d = np.asarray(diffs, dtype=float)
    mcse = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    return Truth(float(d.mean()), mcse)

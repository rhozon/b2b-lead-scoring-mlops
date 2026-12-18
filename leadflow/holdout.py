"""Holdout design for the sales experiment: how long a holdout share takes to reach 80% power, CUPED
variance reduction with a pre-period covariate, and always-valid confidence intervals (mixture SPRT)
for looking at the result every week."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm


def power_duration(effect: float, holdout: float | Sequence[float], base_rate: float, cycle_days: int, k: int,
                   alpha: float = 0.05, power: float = 0.80) -> pd.DataFrame:
    """Weeks until a holdout share of the weekly call list detects an absolute lift `effect` on a
    conversion with control rate `base_rate`, at the given power and two-sided alpha, plus the weeks
    the outcome takes to mature (`cycle_days`). Each week `k` accounts are listed: a share `holdout`
    is held out, the rest are called."""
    p0, p1 = base_rate, base_rate + effect
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    rows = []
    for h in np.atleast_1d(np.asarray(holdout, dtype=float)):
        per_week = p1 * (1 - p1) / ((1 - h) * k) + p0 * (1 - p0) / (h * k)
        enroll = math.ceil(z**2 * per_week / effect**2)
        rows.append({"holdout": float(h), "weeks_enrolling": enroll, "weeks_to_80pct": enroll + math.ceil(cycle_days / 7),
                     "n_control": int(enroll * h * k), "n_called": int(enroll * (1 - h) * k)})
    return pd.DataFrame(rows)


def cuped(y: pd.Series, x_pre: pd.Series) -> pd.Series:
    """CUPED (Deng et al. 2013): y minus theta times the centred pre-period covariate, with theta the
    regression slope; the mean is unchanged and the variance falls by the squared correlation."""
    x = np.asarray(x_pre, dtype=float)
    yy = np.asarray(y, dtype=float)
    theta = np.cov(yy, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    return pd.Series(yy - theta * (x - x.mean()), index=y.index, name="cuped")


def always_valid_ci(diff: float, var: float, alpha: float = 0.05, tau2: float = 0.01) -> tuple[float, float]:
    """Always-valid interval from the normal-mixture SPRT (Johari et al. 2022): it holds at every look
    at once, so the result can be read weekly. `diff` is the current difference estimate and `var`
    its variance; `tau2` is the mixing variance of the effect, fixed before the test starts."""
    half = math.sqrt(2 * var * (var + tau2) / tau2 * (math.log(1 / alpha) + 0.5 * math.log((var + tau2) / var)))
    return diff - half, diff + half

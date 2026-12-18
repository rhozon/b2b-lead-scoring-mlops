"""Uplift (conditional average treatment effect) learners and their evaluation against truth."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

CATE_PARAMS: dict[str, Any] = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1)


@dataclass
class CateFit:
    m0: lgb.LGBMRegressor
    m1: lgb.LGBMRegressor
    columns: list[str]

    def cate(self, X: pd.DataFrame) -> pd.Series:
        Z = X[self.columns]
        return pd.Series(np.asarray(self.m1.predict(Z)) - np.asarray(self.m0.predict(Z)), index=X.index, name="cate")


def t_learner(X: pd.DataFrame, y: pd.Series, t: pd.Series, seed: int, n_jobs: int = 4) -> CateFit:
    """Two outcome models, one per arm; the CATE is their difference."""
    tt = np.asarray(t, dtype=bool)
    yy = np.asarray(y, dtype=float)
    m0 = lgb.LGBMRegressor(**CATE_PARAMS, random_state=seed, n_jobs=n_jobs).fit(X[~tt], yy[~tt])
    m1 = lgb.LGBMRegressor(**CATE_PARAMS, random_state=seed + 1, n_jobs=n_jobs).fit(X[tt], yy[tt])
    return CateFit(m0, m1, list(X.columns))


def qini(cate: pd.Series, true_uplift: pd.Series) -> float:
    """Normalized Qini against the true uplift: the area between the cumulative true-uplift curve,
    ranking by `cate`, and the random-order line, over the same area for the true ranking.
    1 is the oracle order, 0 is random, negative is worse than random."""
    tu = true_uplift.reindex(cate.index).to_numpy(dtype=float)
    n = len(tu)
    if n == 0:
        return float("nan")
    line = tu.sum() * np.arange(1, n + 1) / n

    def area(order: np.ndarray) -> float:
        return float((np.cumsum(tu[order]) - line).mean())

    best = area(np.argsort(-tu, kind="mergesort"))
    if best <= 0:
        return float("nan")
    return area(np.argsort(-cate.to_numpy(dtype=float), kind="mergesort")) / best

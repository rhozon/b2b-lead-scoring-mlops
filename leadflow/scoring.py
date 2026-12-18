"""Lead and account scoring: the legacy points rule (S0) and gradient boosting (S2)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from .anchors import load_firms
from .world import FEATURES

LGBM_PARAMS: dict[str, Any] = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1)


@lru_cache(maxsize=1)
def _sectors() -> tuple[str, ...]:
    return tuple(sorted(load_firms().naics2.astype(str).unique()))


def account_features(eligible: pd.DataFrame) -> pd.DataFrame:
    """Model inputs from the eligible frame: engagement counts, size and sector.

    Sector is a categorical with the fixed SUSB sector list, so an unseen code becomes missing
    instead of shifting the category codes.
    """
    X = eligible[FEATURES].astype(float).copy()
    X["log_employees"] = np.log(eligible.employees.astype(float).clip(lower=1))
    X["naics2"] = pd.Categorical(eligible.naics2.astype(str), categories=list(_sectors()))
    return X.set_axis(eligible.index)


def s0_score(eligible: pd.DataFrame) -> pd.Series:
    """Legacy rule: the highest lead points in the account."""
    return eligible.points.astype(float)


@dataclass
class LgbmFit:
    model: lgb.LGBMClassifier
    columns: list[str]

    def predict(self, X: pd.DataFrame) -> pd.Series:
        p = np.asarray(self.model.predict_proba(X[self.columns]))[:, 1]
        return pd.Series(p, index=X.index, name="p")


def fit_lgbm(X: pd.DataFrame, y: pd.Series, seed: int, n_jobs: int = 4) -> LgbmFit:
    """S2: LightGBM classifier on a binary label."""
    model = lgb.LGBMClassifier(**LGBM_PARAMS, random_state=seed, n_jobs=n_jobs)
    model.fit(X, np.asarray(y, dtype=int))
    return LgbmFit(model, list(X.columns))


def lift_at_k(score: pd.Series, outcome: pd.Series, k: int) -> float:
    """Mean outcome among the top k by score, over the mean outcome of all. Ties keep input order."""
    o = outcome.reindex(score.index).to_numpy(dtype=float)
    base = o.mean()
    if len(o) == 0 or base <= 0:
        return float("nan")
    top = np.argsort(-score.to_numpy(dtype=float), kind="mergesort")[: min(k, len(o))]
    return float(o[top].mean() / base)

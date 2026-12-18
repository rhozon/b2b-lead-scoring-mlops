"""Uplift (conditional average treatment effect) learners and their evaluation: T-, X- and DR-learners
and a causal forest, Qini against the true uplift and AUUC on randomized outcomes."""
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


def t_learner(X: pd.DataFrame, y: pd.Series, t: pd.Series, seed: int, propensity: pd.Series | None = None,
              n_jobs: int = 4) -> CateFit:
    """Two outcome models, one per arm; the CATE is their difference. `propensity` is not needed."""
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


def _reg(seed: int, n_jobs: int, **kw: Any) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**{**CATE_PARAMS, **kw}, random_state=seed, n_jobs=n_jobs)


def _propensity_model(X: pd.DataFrame, t: np.ndarray, propensity: pd.Series | None, seed: int, n_jobs: int):
    """A model of P(t = 1 | X): fitted on t, or on the known propensities when given (so it can be
    evaluated on new rows)."""
    if propensity is None:
        return lgb.LGBMClassifier(**CATE_PARAMS, random_state=seed, n_jobs=n_jobs).fit(X, t), True
    return _reg(seed, n_jobs).fit(X, np.asarray(propensity, dtype=float)), False


def _e(model, is_clf: bool, X: pd.DataFrame) -> np.ndarray:
    e = np.asarray(model.predict_proba(X))[:, 1] if is_clf else np.asarray(model.predict(X))
    return np.clip(e, 0.01, 0.99)


@dataclass
class XFit:
    tau0: lgb.LGBMRegressor
    tau1: lgb.LGBMRegressor
    g: Any
    g_is_clf: bool
    columns: list[str]

    def cate(self, X: pd.DataFrame) -> pd.Series:
        Z = X[self.columns]
        g = _e(self.g, self.g_is_clf, Z)
        c = g * np.asarray(self.tau0.predict(Z)) + (1 - g) * np.asarray(self.tau1.predict(Z))
        return pd.Series(c, index=X.index, name="cate")


def x_learner(X: pd.DataFrame, y: pd.Series, t: pd.Series, seed: int, propensity: pd.Series | None = None,
              n_jobs: int = 4) -> XFit:
    """X-learner (Kunzel et al. 2019): impute each unit's effect from the other arm's outcome model,
    fit the imputed effects per arm, and blend by the propensity."""
    tt = np.asarray(t, dtype=bool)
    yy = np.asarray(y, dtype=float)
    m0 = _reg(seed, n_jobs).fit(X[~tt], yy[~tt])
    m1 = _reg(seed + 1, n_jobs).fit(X[tt], yy[tt])
    d1 = yy[tt] - np.asarray(m0.predict(X[tt]))
    d0 = np.asarray(m1.predict(X[~tt])) - yy[~tt]
    tau1 = _reg(seed + 2, n_jobs).fit(X[tt], d1)
    tau0 = _reg(seed + 3, n_jobs).fit(X[~tt], d0)
    g, is_clf = _propensity_model(X, tt.astype(int), propensity, seed + 4, n_jobs)
    return XFit(tau0, tau1, g, is_clf, list(X.columns))


@dataclass
class DRFit:
    final: lgb.LGBMRegressor
    columns: list[str]

    def cate(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(np.asarray(self.final.predict(X[self.columns])), index=X.index, name="cate")


def dr_pseudo_outcome(X: pd.DataFrame, y, t, seed: int, propensity: pd.Series | None = None, n_jobs: int = 4,
                      folds: int = 2) -> np.ndarray:
    """Cross-fitted doubly robust pseudo-outcome: mu1 - mu0 + t (y - mu1) / e - (1 - t) (y - mu0) / (1 - e)."""
    from sklearn.model_selection import KFold

    tt = np.asarray(t, dtype=int)
    yy = np.asarray(y, dtype=float)
    ee = None if propensity is None else np.clip(np.asarray(propensity, dtype=float), 0.01, 0.99)
    phi = np.zeros(len(X))
    for a, b in KFold(folds, shuffle=True, random_state=seed).split(X):
        Xa, Xb, ta = X.iloc[a], X.iloc[b], tt[a]
        mu0 = np.asarray(_reg(seed, n_jobs).fit(Xa[ta == 0], yy[a][ta == 0]).predict(Xb), dtype=float)
        mu1 = np.asarray(_reg(seed + 1, n_jobs).fit(Xa[ta == 1], yy[a][ta == 1]).predict(Xb), dtype=float)
        if ee is None:
            clf = lgb.LGBMClassifier(**CATE_PARAMS, random_state=seed + 2, n_jobs=n_jobs).fit(Xa, ta)
            e = np.clip(np.asarray(clf.predict_proba(Xb))[:, 1], 0.01, 0.99)
        else:
            e = ee[b]
        tb, yb = tt[b], yy[b]
        phi[b] = mu1 - mu0 + tb * (yb - mu1) / e - (1 - tb) * (yb - mu0) / (1 - e)
    return phi


def dr_learner(X: pd.DataFrame, y: pd.Series, t: pd.Series, seed: int, propensity: pd.Series | None = None,
               n_jobs: int = 4) -> DRFit:
    """DR-learner (Kennedy 2023): regress the cross-fitted doubly robust pseudo-outcome on X."""
    phi = dr_pseudo_outcome(X, y, t, seed, propensity, n_jobs)
    final = _reg(seed + 3, n_jobs, min_child_samples=200).fit(X, phi)
    return DRFit(final, list(X.columns))


def _numeric(X: pd.DataFrame) -> pd.DataFrame:
    Z = X.copy()
    for c in Z.columns:
        if isinstance(Z[c].dtype, pd.CategoricalDtype):
            Z[c] = Z[c].cat.codes.astype(float).replace(-1, np.nan)
    return Z.astype(float).fillna(-1.0)


@dataclass
class ForestFit:
    est: Any
    columns: list[str]

    def cate(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(np.asarray(self.est.effect(_numeric(X[self.columns]).to_numpy())).ravel(), index=X.index,
                         name="cate")


def causal_forest(X: pd.DataFrame, y: pd.Series, t: pd.Series, seed: int, propensity: pd.Series | None = None,
                  n_jobs: int = 4, n_estimators: int = 400) -> ForestFit:
    """Causal forest (Athey, Tibshirani and Wager 2019) as econml's CausalForestDML, with boosted
    nuisance models; a known constant propensity uses a prior-rate treatment model."""
    from econml.dml import CausalForestDML
    from sklearn.dummy import DummyClassifier

    model_t = (DummyClassifier(strategy="prior") if propensity is not None and np.ptp(np.asarray(propensity)) < 1e-9
               else lgb.LGBMClassifier(**CATE_PARAMS, random_state=seed, n_jobs=n_jobs))
    est = CausalForestDML(model_y=_reg(seed, n_jobs), model_t=model_t, discrete_treatment=True,
                          n_estimators=n_estimators, min_samples_leaf=20, cv=2, random_state=seed, n_jobs=n_jobs)
    est.fit(np.asarray(y, dtype=float), np.asarray(t, dtype=int), X=_numeric(X).to_numpy())
    return ForestFit(est, list(X.columns))


def auuc(cate: pd.Series, y, t, propensity=None) -> float:
    """Area under the uplift curve on randomized outcomes, per unit: rank by `cate`, accumulate the
    inverse-propensity estimate of the incremental outcome, subtract the random-order line, and
    average over cut-offs, divided by the number of units."""
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(y, dtype=float)
    e = np.full(len(tt), tt.mean()) if propensity is None else np.clip(np.asarray(propensity, dtype=float), 0.01, 0.99)
    contrib = yy * tt / e - yy * (1 - tt) / (1 - e)
    n = len(contrib)
    order = np.argsort(-np.asarray(cate, dtype=float), kind="mergesort")
    line = contrib.sum() * np.arange(1, n + 1) / n
    return float((np.cumsum(contrib[order]) - line).mean() / n)

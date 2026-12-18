"""Drift and performance monitors."""
from __future__ import annotations

import numpy as np
import pandas as pd

_EPS = 1e-4


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Population stability index of `cur` against `ref`.

    Bin edges are the inner quantiles of `ref`; repeated edges (count features with many zeros) are
    merged, so a value equal to an edge falls in the bin to its left. Missing values are left out:
    missingness is a data-quality monitor of its own.
    """
    r = pd.Series(ref, dtype=float).dropna().to_numpy()
    c = pd.Series(cur, dtype=float).dropna().to_numpy()
    if len(r) == 0 or len(c) == 0:
        return float("nan")
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)[1:-1]))
    nb = len(edges) + 1
    pr = np.bincount(np.searchsorted(edges, r, side="left"), minlength=nb) / len(r)
    pc = np.bincount(np.searchsorted(edges, c, side="left"), minlength=nb) / len(c)
    pr, pc = np.maximum(pr, _EPS), np.maximum(pc, _EPS)
    return float(np.sum((pc - pr) * np.log(pc / pr)))


def segment_oe(y: pd.Series, p: pd.Series, segment: pd.Series) -> pd.Series:
    """Observed over expected by segment: sum of outcomes over sum of predicted probabilities.

    A drift that hits a few segments can leave the pooled ranking (AUC) almost unchanged while the
    calibration of the hit segments breaks; this is the matured-label view of that.
    """
    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float),
                       "s": np.asarray(segment)})
    g = df.groupby("s", sort=True)[["y", "p"]].sum()
    return g.y / g.p

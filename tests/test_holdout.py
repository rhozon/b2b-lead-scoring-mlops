import numpy as np
import pandas as pd

from leadflow.holdout import always_valid_ci, cuped, power_duration


def test_power_monotone_in_holdout():
    g = power_duration(effect=0.02, holdout=[0.05, 0.10, 0.20, 0.30, 0.50], base_rate=0.05, cycle_days=90, k=300)
    assert list(g.holdout) == [0.05, 0.10, 0.20, 0.30, 0.50]
    assert g.weeks_to_80pct.is_monotonic_decreasing and (g.weeks_to_80pct > 90 / 7).all()
    bigger = power_duration(effect=0.04, holdout=[0.10], base_rate=0.05, cycle_days=90, k=300)
    assert bigger.weeks_to_80pct.iloc[0] < g.weeks_to_80pct.iloc[1]


def test_cuped_reduces_variance():
    rng = np.random.default_rng(0)
    x = rng.normal(10, 2, 5000)
    y = pd.Series(3 + 0.8 * x + rng.normal(0, 1, 5000))
    adj = cuped(y, pd.Series(x))
    assert adj.var() < 0.5 * y.var()
    assert abs(adj.mean() - y.mean()) < 1e-9


def test_always_valid_coverage_toy():
    rng = np.random.default_rng(1)
    delta, covered = 0.3, 0
    for _ in range(500):
        a = rng.normal(delta, 1.0, 400)
        b = rng.normal(0.0, 1.0, 400)
        ok = True
        for n in range(20, 401, 20):
            diff = a[:n].mean() - b[:n].mean()
            var = a[:n].var(ddof=1) / n + b[:n].var(ddof=1) / n
            lo, hi = always_valid_ci(diff, var, alpha=0.05)
            if not lo <= delta <= hi:
                ok = False
                break
        covered += ok
    assert covered / 500 >= 0.93

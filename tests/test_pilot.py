import numpy as np
import pandas as pd

from leadflow.monitor import psi
from leadflow.scoring import lift_at_k
from leadflow.uplift import qini, t_learner


def test_t_learner_recovers_toy_cate():
    rng = np.random.default_rng(0)
    n = 20000
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
    t = rng.random(n) < 0.5
    y = 0.5 * X.x2 + 0.2 * X.x1 * t + rng.normal(0, 0.5, n)
    fit = t_learner(X, pd.Series(y), pd.Series(t), seed=1)
    cate = fit.cate(X)
    slope = np.polyfit(X.x1, cate, 1)[0]
    assert abs(slope - 0.2) < 0.05


def test_psi_zero_on_same_sample():
    x = pd.Series(np.random.default_rng(1).normal(size=5000))
    assert psi(x, x) < 1e-9


def test_psi_large_on_shift():
    rng = np.random.default_rng(2)
    assert psi(pd.Series(rng.normal(size=5000)), pd.Series(rng.normal(1.0, 1, 5000))) > 0.25


def test_psi_handles_counts_with_ties():
    rng = np.random.default_rng(3)
    a = pd.Series(rng.poisson(0.3, 4000))
    b = pd.Series(rng.poisson(0.3, 4000))
    assert np.isfinite(psi(a, b)) and psi(a, b) < 0.05


def test_lift_at_k_and_qini_extremes():
    o = pd.Series(np.r_[np.ones(10), np.zeros(90)])
    assert lift_at_k(o, o, 10) == 10.0
    u = pd.Series(np.linspace(-1, 1, 200))
    assert abs(qini(u, u) - 1.0) < 1e-12
    assert qini(-u, u) < 0


def test_decision_outcomes_windows():
    from datetime import date

    from leadflow.loop import decision_outcomes
    from leadflow.types import RawTables

    d0 = pd.Timestamp("2024-01-01")
    opps = pd.DataFrame({
        "account_id": [1, 2, 3],
        "created_date": [d0 + pd.Timedelta(days=10), d0 + pd.Timedelta(days=95), d0 + pd.Timedelta(days=20)],
        "close_date": [d0 + pd.Timedelta(days=170), d0 + pd.Timedelta(days=150), d0 + pd.Timedelta(days=200)],
        "is_closed": [True, True, True], "is_won": pd.array([True, True, True], dtype="boolean"),
        "amount": [5000.0, 7000.0, 9000.0],
    })
    raw = RawTables(accounts=pd.DataFrame(), leads=pd.DataFrame(), engagement=pd.DataFrame(),
                    opportunities=opps, decisions=pd.DataFrame())
    rows = pd.DataFrame({"account_id": [1, 2, 3, 4], "week": [d0] * 4})
    out = decision_outcomes(raw, rows, as_of=date(2024, 8, 1))
    assert out.opp90.tolist() == [1, 0, 1, 0]
    assert out.won180.tolist() == [1, 1, 0, 0]
    assert out.arr180.tolist() == [5000.0, 7000.0, 0.0, 0.0]
    assert out.matured90.all() and out.matured180.all()
    early = decision_outcomes(raw, rows, as_of=date(2024, 3, 1))
    assert not early.matured90.any()


def test_retrain_schedule_quarters():
    from datetime import date

    from leadflow.loop import retrain_schedule

    s = retrain_schedule(date(2024, 1, 1), date(2024, 12, 31), "Q")
    assert s == [date(2024, 1, 1), date(2024, 4, 1), date(2024, 7, 1), date(2024, 10, 1)]
    assert retrain_schedule(date(2024, 1, 1), date(2025, 12, 31), "never") == [date(2024, 1, 1)]


def test_observed_tables_available_mid_run():
    from datetime import date

    from leadflow.policies import NoCall
    from leadflow.world import World, load_world_config

    seen = []

    class Peek:
        name = "peek"

        def select(self, state, eligible, k, rng):
            raw = state.observed()
            seen.append((state.week, len(raw.opportunities), raw.opportunities.created_date.max()))
            return NoCall().select(state, eligible, k, rng)

    w = World(load_world_config(scale="tiny", drifts=False), seed=7)
    w.run(Peek(), date(2022, 7, 1), date(2022, 8, 31))
    assert seen and all(pd.Timestamp(wk) > mx for wk, n, mx in seen if n)
    assert seen[-1][1] > 0


def test_truth_policy_value_nocall_is_zero():
    from datetime import date

    from leadflow.policies import NoCall
    from leadflow.truth import truth_policy_value
    from leadflow.world import load_world_config

    tv = truth_policy_value(load_world_config(scale="tiny", drifts=False), 7, NoCall(),
                            date(2022, 7, 1), date(2022, 9, 30), n_rep=2)
    assert tv.value == 0.0 and tv.mcse == 0.0

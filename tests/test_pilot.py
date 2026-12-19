import numpy as np
import pandas as pd

from leadflow.monitor import psi, segment_oe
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


def test_segment_oe():
    y = pd.Series([1, 0, 0, 0, 1, 1, 0, 0])
    p = pd.Series([0.5, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25])
    seg = pd.Series(["a", "a", "a", "a", "b", "b", "b", "b"])
    oe = segment_oe(y, p, seg)
    assert oe["a"] == 0.5 and oe["b"] == 2.0


def test_gate_uses_revised_checks_and_keeps_originals():
    from scripts.pilot import CRITERIA_ORIGINAL, GATE, summarize

    reps = []
    for i in range(5):
        j = 0.01 * i
        reps.append({
            "s2_opp": 1.5 + j, "s0_opp": 1.3, "s2_won": 2.0, "s0_won": 1.5, "lift_diff_opp": 0.2 + j,
            "lift_diff_won": 0.5, "overlap": 0.25, "rel_opp": 4.0 + j, "rel_arr": 0.8, "rel_diff": 3.2 + j,
            "qini_q1": -0.1, "qini_q2": -0.1, "qini_q3": -0.1, "qini_q4": -0.1 + j, "qini_q4_minus_q1": j,
            "auc_pre": 0.63, "auc_post": 0.64, "auc_drop": -0.01 - j, "psi_max": 0.02,
            "d4_oe_frozen_pre": 0.70, "d4_oe_frozen_post": 0.50 - j,
            "d4_oe_other_pre": 0.60, "d4_oe_other_post": 0.62 + j,
        })
    checks = summarize(reps)
    assert "3_loop_qini_falls" not in GATE and "4_d4_segment_calibration" in GATE
    c4 = checks["4_d4_segment_calibration"]
    assert c4["pass"] and c4["did_log_oe"]["mean"] < 0
    assert c4["original_prediction"]["pass"] is False
    assert c4["original_prediction"]["criterion"] == CRITERIA_ORIGINAL["4_d4_silent"]
    c3 = checks["3_loop_qini_falls"]
    assert c3["pass"] is False and "task" not in c3["status"].lower() and c3["status"]
    assert all(checks[name]["pass"] for name in GATE)

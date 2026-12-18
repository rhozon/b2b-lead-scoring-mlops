from datetime import date

import numpy as np
import pandas as pd
import pytest

from leadflow.policies import NoCall, OracleTopK, RandomPolicy
from leadflow.truth import (
    drift_truth,
    expected_auc,
    policy_values,
    true_performance,
    true_probs,
    truth_policy_value,
)
from leadflow.world import World, load_world_config

PROD, Y1 = date(2024, 1, 1), date(2024, 12, 31)


def test_policy_value_noncall_zero():
    cfg = load_world_config(scale="tiny", drifts=True)
    t = truth_policy_value(cfg, 5, NoCall(), PROD, Y1, n_rep=2)
    assert t.value == 0 and t.mcse == 0


def test_truth_mcse_reported():
    cfg = load_world_config(scale="tiny", drifts=True)
    t = truth_policy_value(cfg, 5, RandomPolicy(), PROD, Y1, n_rep=3)
    assert np.isfinite(t.mcse) and t.mcse > 0


def test_oracle_uplift_beats_oracle_propensity():
    cfg = load_world_config(scale="pilot", drifts=True)
    res = policy_values(cfg, 21, {"p_called": OracleTopK("p_called"), "uplift_arr": OracleTopK("uplift_arr")},
                        n_rep=2, start=PROD, end=Y1)
    exp = res["expected_total"].set_index("policy")
    assert exp.loc["uplift_arr", "mean"] > exp.loc["p_called", "mean"]
    q = res["by_quarter"]
    assert set(q.quarter) == {"2024Q1", "2024Q2", "2024Q3", "2024Q4"}
    assert {"realized", "expected"} <= set(q.columns)


def test_expected_auc_extremes():
    p = pd.Series([0.9, 0.7, 0.2, 0.05])
    best = expected_auc(p, p)
    assert best > 0.5
    assert abs(expected_auc(pd.Series([1.0, 1.0, 1.0, 1.0]), p) - 0.5) < 1e-12
    assert expected_auc(-p, p) == pytest.approx(1 - best)


def test_true_probs_and_performance_of_truth_itself():
    cfg = load_world_config(scale="tiny", drifts=True)
    w = World(cfg, 4)
    run = w.run(w.legacy_policy(), PROD, Y1)
    day = date(2024, 3, 4)
    tp = true_probs(run, day)
    assert list(tp.columns[:4]) == ["lead_id", "account_id", "p_opp90", "p_won180"]
    assert tp.lead_id.str.startswith("00Q").all()
    acc = tp.drop_duplicates("account_id").set_index("account_id").p_opp90

    def oracle(eligible: pd.DataFrame) -> pd.Series:
        return acc.reindex(eligible.account_id.to_numpy())

    perf = true_performance(run, oracle, day)
    assert perf["calibration_slope"] == pytest.approx(1.0, abs=1e-3)
    assert perf["calibration_intercept"] == pytest.approx(0.0, abs=1e-2)
    assert 0.5 < perf["auc"] <= 1.0 and perf["lift_at_k"] > 1.0


def test_drift_truth_d1_benign_d4_harmful():
    cfg = load_world_config(scale="pilot", drifts=True)
    ev = {e.name: e for e in drift_truth(cfg, 13)}
    assert set(ev) == {"d1_consent", "d2_paid_social", "d3_title_optional", "d4_budget_freeze", "d5_price"}
    assert ev["d1_consent"].kind == "benign" and abs(ev["d1_consent"].harm_auc) < 0.01
    assert ev["d4_budget_freeze"].kind == "harmful" and ev["d4_budget_freeze"].harm_oe < -0.10
    assert all(np.isfinite(e.harm_auc) and np.isfinite(e.harm_oe) for e in ev.values())

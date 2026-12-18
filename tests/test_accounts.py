import numpy as np
import pandas as pd

from leadflow.accounts import account_score, segments, value_model


def test_account_score_takes_the_buying_group():
    leads = pd.DataFrame({"lead_id": ["a", "b", "c", "d"], "account_id": ["A", "A", "A", "B"],
                          "p_opp90": [0.10, 0.30, 0.05, 0.20]})
    contacts = pd.DataFrame({"lead_id": ["a", "b", "c", "d"], "account_id": ["A", "A", "A", "B"],
                             "role_family": ["executive", "it", "it", "manager"], "active_13w": [1, 1, 0, 0]})
    s = account_score(leads, contacts).set_index("account_id")
    assert list(s.columns) == ["p_opp90", "roles_engaged"]
    assert s.loc["A", "p_opp90"] == 0.30 and s.loc["A", "roles_engaged"] == 2
    assert s.loc["B", "roles_engaged"] == 0


def test_value_model_two_parts():
    rng = np.random.default_rng(0)
    n = 6000
    X = pd.DataFrame({"log_employees": rng.normal(4, 1.2, n), "naics2": rng.choice(["52", "62", "54"], n)})
    won = rng.random(n) < 1 / (1 + np.exp(-(-1.0 + 0.3 * (X.log_employees - 4))))
    arr = np.exp(9 + 0.5 * X.log_employees + rng.normal(0, 0.6, n))
    fit = value_model(X, won.astype(int), pd.Series(np.where(won, arr, np.nan)))
    assert abs(fit.size_elasticity - 0.5) < 0.05
    ev = fit.predict(X)
    true_ev = (1 / (1 + np.exp(-(-1.0 + 0.3 * (X.log_employees - 4))))) * np.exp(9 + 0.5 * X.log_employees + 0.18)
    assert abs(np.log(ev.mean() / true_ev.mean())) < 0.08
    assert np.corrcoef(ev, true_ev)[0, 1] > 0.95


def test_segments_bic_in_range_and_described():
    rng = np.random.default_rng(1)
    blocks = [rng.normal(m, 0.4, size=(300, 3)) for m in ([0, 0, 0], [3, 0, 1], [0, 3, 2], [3, 3, 0], [1.5, 6, 1])]
    d = pd.DataFrame(np.vstack(blocks), columns=["log_employees", "sessions_13w", "roles_engaged"])
    d.insert(0, "account_id", [f"A{i}" for i in range(len(d))])
    s = segments(d, k_range=(4, 6), seed=0)
    assert s.account_id.tolist() == d.account_id.tolist()
    assert 4 <= s.segment.nunique() <= 6
    desc = s.drop_duplicates("segment").description
    assert desc.str.len().gt(10).all() and not desc.str.contains("_").any()

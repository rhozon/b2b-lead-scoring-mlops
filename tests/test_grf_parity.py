import numpy as np
import pandas as pd


def _parity_data(n: int, seed: int):
    rng = np.random.default_rng(seed)
    tr = pd.DataFrame(rng.normal(size=(n, 2)), columns=["x1", "x2"])
    tr["t"] = (rng.random(n) < 0.8).astype(int)
    tr["e"] = 0.8
    tr["y"] = tr.x1 + tr.t * (1 + tr.x2) + rng.normal(size=n)
    tr["y_opp"] = (rng.random(n) < 0.2 + 0.1 * tr.t).astype(float)
    tr["__account_id"] = np.arange(n)
    ev = tr[["x1", "x2"]].head(50).copy()
    ev["cate_econml"], ev["cate_econml_opp"] = 0.0, 0.0
    return tr, ev


def test_parity_features_match_the_r_script():
    from scripts.grf_parity_diagnostic import parity_features

    tr, _ = _parity_data(10, 0)
    assert parity_features(tr) == ["x1", "x2"]


def test_econml_refit_replaces_both_cates_and_measures_self_agreement():
    from scripts.grf_parity_diagnostic import econml_refit

    tr, ev = _parity_data(2_000, 1)
    out, agree = econml_refit(tr, ev, n_estimators=40, seeds=(32, 7), n_jobs=1)
    assert list(out.columns) == list(ev.columns) and len(out) == len(ev)
    assert out.cate_econml.std() > 0 and out.cate_econml_opp.std() > 0
    assert set(agree) == {"arr180", "opp90"}
    assert all(-1 <= agree[k][m] <= 1 for k in agree for m in ("pearson", "spearman"))
    assert np.corrcoef(out.cate_econml, 1 + ev.x2)[0, 1] > 0.5


def test_repeatability_file_holds_both_packages(tmp_path):
    from scripts.grf_parity_diagnostic import repeatability

    tr, ev = _parity_data(1_500, 2)
    r_out = {"grf_version": "2.6.1", "trees": 2000, "seeds": [32, 7],
             "arr180": {"pearson": 0.99, "spearman": 0.98}, "opp90": {"pearson": 0.99, "spearman": 0.99},
             "share_zero_arr180": 0.97, "share_zero_opp90": 0.86, "controls": 10}
    res = repeatability(tr, ev, econml_trees=(40,), grf=r_out, n_jobs=1)
    assert res["grf"]["arr180"]["pearson"] == 0.99 and res["grf"]["trees"] == 2000
    assert set(res["econml"]) == {"40"} and set(res["econml"]["40"]) == {"arr180", "opp90"}
    assert res["share_zero_arr180"] == 0.97 and res["controls"] == 10

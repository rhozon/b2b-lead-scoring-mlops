import json

import numpy as np
import pandas as pd

from leadflow.export import interp_policy
from scripts.run_routing_grid import grid_k, one_rep, summarize


def test_grid_k_spans_half_to_twice():
    assert grid_k(20) == [10, 15, 20, 30, 40]
    assert grid_k(6) == [3, 4, 6, 9, 12]


def test_one_rep_rows_and_summary_feed_the_simulator():
    rows = one_rep("tiny", 8, 0, rules=("points", "uplift"), k_mult=(1.0, 2.0), explore=(0.0, 0.2))
    df = pd.DataFrame(rows)
    assert len(df) == 2 * 2 * 2
    assert np.isfinite(df[["estimated", "truth_inc_arr", "truth_inc_arr_all"]].to_numpy()).all()
    no_explore = df[df.explore == 0.0]
    assert np.allclose(no_explore.truth_inc_arr_all, no_explore.truth_inc_arr)
    again = pd.DataFrame(one_rep("tiny", 8, 0, rules=("points",), k_mult=(1.0,), explore=(0.0,)))
    first = df[(df.rule == "points") & (df.k == 6) & (df.explore == 0.0)]
    assert np.allclose(again.truth_inc_arr, first.truth_inc_arr) and np.allclose(again.estimated, first.estimated)
    s = json.loads(json.dumps(summarize(df)))
    assert s["k"] == [6, 12] and s["explore"] == [0.0, 0.2]
    assert np.asarray(s["policies"]["uplift"]["truth_inc_arr"]).shape == (2, 2)
    v = interp_policy(s, "points", 9, 0.0)
    lo, hi = s["policies"]["points"]["truth_inc_arr"][0][0], s["policies"]["points"]["truth_inc_arr"][1][0]
    assert abs(v["truth_inc_arr"] - (lo + hi) / 2) < 1e-9

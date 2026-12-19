from datetime import date, timedelta

import numpy as np
import pandas as pd

from leadflow.diagnostics import entries_around, m5_headroom, m5_margin, matched_drop
from leadflow.monitor import m5_sequential_risk
from leadflow.retrain import _first_entries, _first_entry_rows

D = date(2025, 3, 3)
W1, W2 = date(2025, 1, 6), date(2025, 1, 13)


class _Dep:
    def __init__(self, tables):
        self.tables = tables

    def accounts(self, wd, day):
        return self.tables[day]


class _World:
    def __init__(self, y):
        self.y = y

    def y_account(self, day, horizon):
        return self.y[day]


def _table(top: list[tuple[str, str]]) -> pd.DataFrame:
    """20 accounts ranked by score; the first two (the top 10%) are `top`."""
    ids = [a for a, _ in top] + [f"x{i}" for i in range(18)]
    sectors = [s for _, s in top] + ["23"] * 18
    return pd.DataFrame({"score": np.linspace(0.9, 0.1, 20), "naics2": sectors}, index=pd.Index(ids, name="account_id"))


def test_first_entry_rows_keep_account_and_week_and_feed_the_monitor_stream():
    dep = _Dep({W1: _table([("A", "52"), ("B", "54")]), W2: _table([("A", "52"), ("C", "52")])})
    wd = _World({W1: pd.Series({"A": 1.0, "B": 0.0}), W2: pd.Series({"A": 0.0})})   # C's label not final
    rows = _first_entry_rows(wd, dep, [W1, W2], 30)
    assert rows.account_id.tolist() == ["A", "B", "C"]                  # A kept at its first entry only
    assert rows.week.tolist() == [W1, W1, W2]
    assert rows.naics2.tolist() == ["52", "54", "52"]
    assert rows.y.iloc[:2].tolist() == [1.0, 0.0] and np.isnan(rows.y.iloc[2])
    stream = _first_entries(wd, dep, [W1, W2], 30)
    assert stream.loss.tolist() == [0.0, 1.0] and stream.naics2.tolist() == ["52", "54"]
    assert _first_entries(wd, dep, [], 30).empty and list(_first_entry_rows(wd, dep, [], 30).columns) == [
        "account_id", "week", "naics2", "y"]


def test_m5_margin_reads_the_monitor_decision():
    rng = np.random.default_rng(1)
    source = (rng.random(2000) < 0.30).astype(float)
    seg_s = np.where(rng.random(2000) < 0.2, "hit", "rest")
    seg_t = np.where(rng.random(3000) < 0.2, "hit", "rest")
    target = np.where(seg_t == "hit", rng.random(3000) < 0.70, rng.random(3000) < 0.30).astype(float)
    st = m5_sequential_risk(source, target, D, seg_s, seg_t)
    mg = m5_margin(st)
    assert set(mg) == {"all", "hit", "rest"}
    for g, v in mg.items():
        assert v["rings"] == (g in st.detail["alarm_segments"])
        assert abs(v["excess_needed"] - (v["radius_source"] + v["radius_target"])) < 1e-12
        assert abs(v["excess_seen"] - (v["target_risk"] - v["source_risk"])) < 1e-12
        assert v["n_target"] == st.detail[g]["n_target"]
    assert mg["hit"]["rings"] and not mg["rest"]["rings"]
    assert m5_margin(m5_sequential_risk(rng.random(5), rng.random(5), D)) == {}


def test_m5_headroom_says_when_a_group_cannot_ring():
    h = m5_headroom({"source_risk": 0.9, "excess_needed": 0.15})
    assert abs(h["headroom"] - 0.1) < 1e-12 and h["can_ring"] is False
    assert m5_headroom({"source_risk": 0.3, "excess_needed": 0.1})["can_ring"] is True


def test_m5_cannot_ring_near_the_ceiling():
    """The monitor as designed: with a source miss rate of 0.9 on 150 entries, even a target that
    misses every time cannot ring at 60 entries; the margin reports it."""
    source = np.r_[np.ones(135), np.zeros(15)]
    st = m5_sequential_risk(source, np.ones(60), D)
    mg = m5_margin(st)["all"]
    assert not st.alarm and mg["can_ring"] is False and mg["excess_needed"] > mg["headroom"]


def test_matched_drop_pairs_the_same_accounts_in_both_worlds():
    y_drift = np.array([0, 0, 1, 0, 1, 0, np.nan])
    y_twin = np.array([1, 1, 1, 0, 1, 0, 1])
    seg = np.array(["52", "52", "52", "52", "54", "54", "52"])
    out = matched_drop(y_drift, y_twin, seg, ["52"])
    assert out["hit"]["n"] == 4 and out["hit"]["rate_drift"] == 0.25 and out["hit"]["rate_twin"] == 0.75
    assert abs(out["hit"]["drop"] - 0.5) < 1e-12
    assert abs(out["hit"]["drop_se"] - np.sqrt(1 / 3) / 2) < 1e-12
    assert out["rest"]["n"] == 2 and out["rest"]["drop"] == 0.0
    assert out["all"]["n"] == 6 and abs(out["all"]["drop"] - 1 / 3) < 1e-12
    empty = matched_drop(np.array([np.nan]), np.array([1.0]), np.array(["52"]), ["52"])["hit"]
    assert empty["n"] == 0 and empty["drop"] is None and empty["drop_se"] is None


def test_entries_around_the_start_count_only_labelled_entries_of_the_hit_sectors():
    rows = pd.DataFrame({"account_id": list("ABCDE"), "week": [W1, W1, W2, W2, W2],
                         "naics2": ["52", "54", "52", "44-45", "52"], "y": [0.0, 1.0, 1.0, 0.0, np.nan]})
    out = entries_around(rows, W2, ["52", "44-45"])
    assert out == {"before": 1, "after": 2, "share_after": 2 / 3}
    assert entries_around(rows.iloc[:0], W2, ["52"]) == {"before": 0, "after": 0, "share_after": None}


def test_checkpoints_are_91_days_after_the_start_and_the_last_monday():
    from scripts.run_m5_diagnostic import checkpoints

    mondays = [date(2025, 1, 27) + timedelta(weeks=i) for i in range(48)]
    assert checkpoints(mondays, date(2025, 2, 1)) == [date(2025, 5, 5), mondays[-1]]


def test_summary_reads_each_checkpoint_over_worlds():
    from scripts.run_m5_diagnostic import summarize

    def row(rep, drop, seen):
        grp = {"n_target": 100, "source_risk": 0.9, "target_risk": 0.9 + seen, "excess_seen": seen,
               "excess_needed": 0.2, "rings": seen > 0.2}
        part = {"n": 50, "rate_drift": 0.1 - drop, "rate_twin": 0.1, "drop": drop, "drop_se": 0.01}
        return {"rep": rep, "checkpoint": "2025-12-29", "hit_sectors": ["52"], "m5_alarm": False,
                "m5_twin_alarm": False, "drop": {"hit": part, "rest": part, "all": part},
                "entries": {"before": 30, "after": 10, "share_after": 0.25},
                "m5": {"52": grp, "all": grp}, "m5_twin": {"all": grp}}

    s = summarize([row(0, 0.04, 0.01), row(1, 0.06, 0.03)])["2025-12-29"]
    assert s["worlds"] == 2 and s["m5_alarm"]["share"] == 0.0
    assert abs(s["drop_hit"]["drop"]["mean"] - 0.05) < 1e-12
    assert abs(s["diluted_shift"]["mean"] - 0.0125) < 1e-12
    assert s["m5_52"]["tracked"] == 2 and s["m5_52"]["seen_below_needed"]["share"] == 1.0
    assert s["m5_twin_52"]["tracked"] == 0 and s["m5_twin_all"]["tracked"] == 2

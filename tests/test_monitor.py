from datetime import date

import numpy as np
import pandas as pd

from leadflow.monitor import (
    bh,
    m1_input_drift,
    m2_score_drift,
    m3_data_quality,
    m4_estimated_performance,
    m5_sequential_risk,
    m6_matured,
)
from leadflow.retrain import POLICIES

D = date(2025, 3, 3)


def test_insufficient_data_state():
    rng = np.random.default_rng(0)
    tiny = pd.DataFrame({"x": rng.normal(size=5)})
    states = [
        m1_input_drift(tiny, tiny, D),
        m2_score_drift(rng.random(5), rng.random(5), D),
        m3_data_quality(tiny, tiny, D),
        m4_estimated_performance([rng.random(5), rng.random(5)], rng.random(5), D),
        m5_sequential_risk(rng.random(5), rng.random(5), D),
        m6_matured(np.full(20, 0.01), np.zeros(20), np.array(["a"] * 20), D),
    ]
    for s in states:
        assert s.status == "insufficient_data" and s.alarm is False and s.value is None


def test_m5_alarms_on_toy_harmful_shift_not_benign():
    rng = np.random.default_rng(1)
    source = (rng.random(2000) < 0.30).astype(float)
    benign = (rng.random(3000) < 0.30).astype(float)
    harmful = (rng.random(3000) < 0.45).astype(float)
    assert not m5_sequential_risk(source, benign, D).alarm
    assert m5_sequential_risk(source, harmful, D).alarm
    seg_s = np.where(rng.random(2000) < 0.2, "hit", "rest")
    seg_t = np.where(rng.random(3000) < 0.2, "hit", "rest")
    partial = np.where(seg_t == "hit", (rng.random(3000) < 0.70), (rng.random(3000) < 0.30)).astype(float)
    st = m5_sequential_risk(source, partial, D, seg_s, seg_t)
    assert st.alarm and "hit" in st.detail["alarm_segments"] and "rest" not in st.detail["alarm_segments"]


def test_bh_controls_false_alarms_on_null():
    rng = np.random.default_rng(2)
    alarms = 0
    for _ in range(1000):
        ref = pd.DataFrame({f"x{i}": rng.poisson(2.0, 400) for i in range(8)})
        cur = pd.DataFrame({f"x{i}": rng.poisson(2.0, 400) for i in range(8)})
        alarms += m1_input_drift(ref, cur, D, psi_min=0.0).alarm
    assert alarms / 1000 <= 0.06
    assert bh([0.001, 0.2, 0.03, 0.9], 0.05).tolist() == [True, False, False, False]


def test_m1_sees_a_shift_and_a_new_category():
    rng = np.random.default_rng(3)
    ref = pd.DataFrame({"visits": rng.poisson(5, 2000), "src": rng.choice(["web", "event"], 2000)})
    cur = pd.DataFrame({"visits": rng.poisson(3.5, 2000), "src": rng.choice(["web", "event", "paid_social"], 2000)})
    st = m1_input_drift(ref, cur, D)
    assert st.alarm and set(st.detail["drifted"]) == {"visits", "src"}


def test_m3_flags_missing_titles_and_volume():
    ref = pd.DataFrame({"title": ["VP"] * 90 + [None] * 10, "source": ["web"] * 100})
    cur = pd.DataFrame({"title": ["VP"] * 60 + [None] * 40, "source": ["web"] * 100})
    st = m3_data_quality(ref, cur, D, required=["title"], volume_reference=1000, volume_current=700)
    assert st.alarm and {"missing:title", "volume"} <= set(st.detail["failed"])
    assert not m3_data_quality(ref, ref, D, required=["title"], volume_reference=1000, volume_current=1000).alarm


def test_m4_blind_to_concept_shift_but_sees_confidence_drop():
    rng = np.random.default_rng(4)
    chunks = [rng.beta(1, 15, 1000) for _ in range(13)]
    same = rng.beta(1, 15, 1000)
    assert not m4_estimated_performance(chunks, same, D).alarm   # whatever happens to the outcomes
    assert m4_estimated_performance(chunks, same * 0.5, D).alarm


def test_m6_sector_calibration_change():
    rng = np.random.default_rng(5)
    n = 20000
    sectors = ["52", "23", "54", "62"]
    tilt = {"52": 1.0, "23": 1.6, "54": 0.7, "62": 1.0}      # a model miscalibrated by sector, steadily

    def draw(freeze):
        s = rng.choice(sectors, n)
        p = rng.beta(2, 30, n)
        q = p * np.vectorize(tilt.get)(s) * np.where((s == "52") & freeze, 0.25, 1.0)
        return p, (rng.random(n) < np.clip(q, 0, 1)).astype(float), s

    rp, ry, rs = draw(False)
    p0, y0, s0 = draw(False)
    p1, y1, s1 = draw(True)
    assert not m6_matured(p0, y0, s0, D, rp, ry, rs).alarm            # steady miscalibration is not drift
    assert m6_matured(p0, y0, s0, D).alarm                             # against 1 it would alarm
    st = m6_matured(p1, y1, s1, D, rp, ry, rs)
    assert st.alarm and st.detail["alarm_segments"] == ["52"]


def test_retrain_policies_decide():
    from leadflow.monitor import MonitorState

    def st(name, alarm):
        return MonitorState(name, D, 0.0, alarm, "alarm" if alarm else "ok")

    pol = {k: v() for k, v in POLICIES.items()}
    assert pol["R0"].decide([st("m1", True)], D) == "keep"
    assert pol["R1"].decide([], date(2025, 4, 7)) == "retrain" and pol["R1"].decide([], date(2025, 4, 14)) == "keep"
    assert pol["R2"].decide([st("m1", True)], D) == "retrain"
    assert pol["R2"].decide([st("m1", True)], date(2025, 3, 10)) == "keep"   # within the minimum gap
    assert pol["R3"].decide([st("m1", True), st("m5", False)], D) == "keep"
    assert pol["R3"].decide([st("m5", True)], D) == "retrain"
    assert pol["R4"].decide([st("challenger", True)], D) == "promote_challenger"


def test_deployment_counts_as_the_latest_retrain(monkeypatch):
    """No policy refits on the day the first model was deployed: the quarterly policy starts with the
    next quarter and an alarm policy waits its minimum gap from the deployment, as after any retrain."""
    from datetime import timedelta

    import leadflow.retrain as rt
    from leadflow.monitor import MonitorState

    class FakeWorld:
        prod = [rt.PROD[0] + timedelta(weeks=i) for i in range(104)]

    monkeypatch.setattr(rt, "deploy", lambda wd, day, seed: rt.Deployed(model=None, deployed=day, fit_seconds=0.0))
    monkeypatch.setattr(rt, "weekly_states", lambda wd, dep, day: [MonitorState("m1", day, 1.0, True, "alarm")])
    monkeypatch.setattr(rt, "_queue_value", lambda wd, dep, day: 0.0)
    runs = {}
    for name in ("R1", "R2"):
        trace: list[dict] = []
        runs[name] = (rt.policy_run(FakeWorld(), POLICIES[name](), seed=1, trace=trace), [e["week"] for e in trace])
    r1, weeks1 = runs["R1"]
    assert str(rt.PROD[0]) not in weeks1 and weeks1[0] == "2024-04-01"
    assert r1["n_retrain"] == 7                                       # Apr, Jul, Oct 2024; Jan to Oct 2025
    r2, weeks2 = runs["R2"]
    assert weeks2[0] == str(rt.PROD[0] + timedelta(days=28))         # the alarm rings from day one


def test_detection_delay_counts_only_alarms_the_null_twin_lacks():
    from leadflow.retrain import excess_delay

    start = date(2025, 6, 1)
    null = ["2025-05-26", "2025-06-02", "2025-06-09"]               # already ringing without the drift
    drift = ["2025-05-26", "2025-06-02", "2025-06-09", "2025-07-14"]
    assert excess_delay(drift, null, start) == 43                    # 2025-07-14, not 2025-06-02
    assert excess_delay(null, null, start) is None                   # the same alarms: nothing detected


def test_summary_shares_carry_their_monte_carlo_error():
    from scripts.run_monitoring_mc import share

    s = share([True, False, True, True])
    assert s["n"] == 4 and s["share"] == 0.75
    assert abs(s["mcse"] - np.sqrt(0.75 * 0.25 / 4)) < 1e-12
    assert share([])["share"] is None

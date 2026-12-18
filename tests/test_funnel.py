import numpy as np
import pandas as pd
import pytest

from leadflow.features import attach_raw
from leadflow.funnel import funnel_tables, km_table, lead_outcomes, pipeline_by_campaign
from leadflow.world import World, load_world_config


@pytest.fixture(scope="module")
def con():
    w = World(load_world_config(scale="tiny", drifts=True), 8)
    run = w.run(w.legacy_policy(), w.cfg.production_start, w.cfg.end)
    return attach_raw(run.raw_full(), materialize=True)


def test_km_censors_open_leads():
    df = pd.DataFrame({"duration_days": [10.0, 20.0, 30.0], "observed": [1, 0, 1]})
    km = km_table(df).set_index("days")
    s = km.survival
    # censored at 20: an event at 10 leaves 2 of 3; dropping the open lead would give 1/2,
    # counting it as an event would give 1/3 after day 20
    assert s.loc[s.index <= 10].iloc[-1] == pytest.approx(2 / 3)
    assert s.loc[s.index <= 25].iloc[-1] == pytest.approx(2 / 3)
    assert s.loc[s.index <= 30].iloc[-1] == pytest.approx(0.0)


def test_lead_outcomes_censor_at_data_cut(con):
    lo = lead_outcomes(con)
    cut = lo.attrs["data_cut"]
    open_ = lo[lo.observed == 0]
    assert len(open_) > 0 and (lo.observed == 1).any()
    expect = (cut - open_.created_at).dt.total_seconds() / 86400
    np.testing.assert_allclose(open_.duration_days.to_numpy(), expect.to_numpy())
    assert (lo.duration_days >= 0).all()
    assert lo.account_id.notna().all()


def test_funnel_tables(con):
    t = funnel_tables(con)
    assert {"by_source", "by_cohort_month", "by_naics2", "km"} <= set(t)
    s = t["by_source"]
    assert {"lead_source", "n_leads", "opp90_rate", "opp180_rate", "won180_rate", "called90_rate"} <= set(s.columns)
    # an opportunity opened after day 90 can still be won by day 180: compare on the same window
    assert s.opp90_rate.between(0, 1).all() and (s.won180_rate <= s.opp180_rate + 1e-12).all()
    km = t["km"]
    assert km.survival.is_monotonic_decreasing and km.survival.iloc[0] <= 1


def test_pipeline_by_campaign(con):
    p = pipeline_by_campaign(con)
    assert {"campaign_id", "campaign_type", "first_touch_pipeline", "last_touch_pipeline",
            "incremental_pipeline"} <= set(p.columns)
    assert p.first_touch_pipeline.sum() == pytest.approx(p.last_touch_pipeline.sum())
    assert p.incremental_pipeline.isna().all()

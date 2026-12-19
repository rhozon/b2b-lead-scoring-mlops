from datetime import date

import numpy as np
import pandas as pd
import pytest

from leadflow.features import attach_raw, training_frame
from leadflow.reasons import reasons
from leadflow.scoring import (
    S3_CUTS,
    fit_s0,
    fit_s1,
    fit_s2,
    fit_s3,
    labels,
    monthly_dates,
    person_period,
)
from leadflow.truth import calibration
from leadflow.world import World, load_world_config

CUT = date(2024, 1, 1)


@pytest.fixture(scope="module")
def pilot():
    w = World(load_world_config(scale="pilot", drifts=True), 21)
    run = w.run(w.legacy_policy(), w.cfg.production_start, w.cfg.end)
    con = attach_raw(run.raw_full(), materialize=True)
    dates = monthly_dates(date(2022, 4, 1), date(2023, 12, 31))
    X = training_frame(con, dates, "lead")
    return con, X, dates


def _rows(X: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    return X.merge(lab.drop(columns="account_id"), on=["as_of", "lead_id"], how="inner", validate="one_to_one")


def test_s3_unbiased_on_censored_toy():
    rng = np.random.default_rng(3)
    n = 40_000
    x = rng.normal(size=n)
    h = 1 / (1 + np.exp(-(-2.6 + 0.8 * x)))                       # hazard per 30-day period
    k = np.full(n, np.inf)
    for j in range(3):
        hit = np.isinf(k) & (rng.random(n) < h)
        k[hit] = j
    event_days = np.where(np.isinf(k), np.nan, k * 30 + rng.uniform(0, 30, n))
    exposure = np.where(rng.random(n) < 0.6, rng.uniform(0, 90, n), 90.0)   # 60% cut short
    seen = event_days < exposure
    lab = pd.DataFrame({"event_days": np.where(seen, event_days, np.nan), "exposure_days": exposure})
    lab["y"] = np.where(seen, 1.0, np.where(exposure >= 90, 0.0, np.nan))
    X = pd.DataFrame({"x": x})
    s3 = fit_s3(person_period(lab, X))
    truth = 1 - (1 - h) ** 3
    assert abs(s3.predict(X).mean() - truth.mean()) < 0.01
    assert np.abs(s3.predict(X).to_numpy() - truth).mean() < 0.01
    naive = seen.mean()   # open leads counted as negatives
    assert truth.mean() - naive > 0.05


def test_labels_naive_and_censored(pilot):
    con, X, dates = pilot
    nv, cs = labels(con, CUT, "naive", dates), labels(con, CUT, "censored", dates)
    assert len(nv) == len(cs) and (nv.y.isin([0, 1])).all()
    late = cs.exposure_days < 90
    assert cs.loc[late & (cs.event_days.isna()), "y"].isna().all()
    assert (nv.loc[cs.y.isna(), "y"] == 0).all()
    assert (cs.loc[~late, "y"] == nv.loc[~late, "y"]).all()
    assert (cs.event_days.dropna() < cs.exposure_days[cs.event_days.notna()]).all()


def test_naive_label_underestimates_recent_cohorts(pilot):
    con, X, dates = pilot
    d = _rows(X, labels(con, CUT, "naive", dates))
    d = d[d.open_opp == 0]
    s2 = fit_s2(d, d.y, seed=1)
    recent_dates = [x for x in dates if x >= date(2023, 10, 1)]
    recent = d[d.as_of >= pd.Timestamp(2023, 10, 1)]
    matured = labels(con, date(2026, 6, 1), "naive", recent_dates)
    truth = recent[["as_of", "lead_id"]].merge(matured, on=["as_of", "lead_id"]).y.mean()
    assert s2.predict(recent).mean() < truth


def test_calibration_slope_near_one_s2(pilot):
    con, X, dates = pilot
    train_dates = [x for x in dates if x < date(2023, 1, 1)]
    test_dates = [x for x in dates if x >= date(2023, 1, 1)]
    tr = _rows(X, labels(con, date(2023, 4, 3), "censored", train_dates)).dropna(subset=["y"])
    te = _rows(X, labels(con, date(2026, 6, 1), "naive", test_dates))
    tr, te = tr[tr.open_opp == 0], te[te.open_opp == 0]
    s2 = fit_s2(tr, tr.y, seed=1)
    icpt, slope = calibration(s2.predict(te).to_numpy(), te.y.to_numpy())
    assert 0.8 < slope < 1.2


def test_points_table_reproduces_s1(pilot):
    con, X, dates = pilot
    d = _rows(X, labels(con, date(2026, 6, 1), "naive", dates[:8]))
    s1 = fit_s1(d, d.y)
    p = s1.predict(d).to_numpy()
    score = s1.points_table.score(d).to_numpy()
    expect = s1.points_table.offset + s1.points_table.factor * np.log(p / (1 - p))
    np.testing.assert_allclose(score, expect, rtol=0, atol=1e-6)
    t = s1.points_table.table
    assert {"feature", "value", "points"} <= set(t.columns) and len(t) > 10


def test_s0_is_the_legacy_points(pilot):
    _, X, _ = pilot
    s0 = fit_s0(load_world_config(scale="pilot"))
    assert s0.name == "S0" and (s0.predict(X) == X.legacy_points).all()


def test_reasons_are_sentences(pilot):
    con, X, dates = pilot
    d = _rows(X, labels(con, date(2026, 6, 1), "naive", dates[:8]))
    s2 = fit_s2(d, d.y, seed=1)
    top = d.sort_values("legacy_points", ascending=False).head(40)
    rs = reasons(s2, top, top=3)
    assert len(rs) == len(top) and all(1 <= len(r) <= 3 for r in rs)
    cols = set(X.columns)
    for r in rs:
        for s in r:
            assert s[0].isupper() and s.endswith(".") and "_" not in s
            assert not any(c in s for c in cols if "_" in c)
    assert S3_CUTS == (0, 30, 60, 90)


def test_reasons_skip_a_fact_true_of_every_queued_account():
    class _Model:
        def contributions(self, X):
            return pd.DataFrame({"customer": [0.9, 0.9], "pricing_4w": [0.5, 0.5]}, index=X.index)

    X = pd.DataFrame({"customer": [0, 1], "pricing_4w": [3, 2]})
    rs = reasons(_Model(), X, top=3)
    assert rs[0] == ["Viewed the pricing page 3 times in the last 4 weeks."]
    assert rs[1][0] == "The account is already a customer."


def test_unmatched_leads_keep_a_label_and_a_missing_firm_size(pilot):
    """A lead with no matched account is labeled whether or not it converts later (selecting it on a
    later conversion would leak the outcome), and its firm size is missing, as it is at serving."""
    from leadflow.features import ensure_matches, features_asof

    con = pilot[0]
    ensure_matches(con)
    day, cut = date(2023, 6, 5), date(2024, 1, 1)
    unmatched = con.execute(
        "select l.lead_id, l.converted_at from stg_crm_lead l join lead_account_match m using (lead_id) "
        "where m.account_id is null and l.created_at < $d", {"d": pd.Timestamp(day).to_pydatetime()}).df()
    assert len(unmatched), "the pilot world has unmatched leads"
    never = set(unmatched[unmatched.converted_at.isna() | (unmatched.converted_at >= pd.Timestamp(cut))].lead_id)
    lab = labels(con, cut, "naive", [day])
    have = set(lab.lead_id) & set(unmatched.lead_id)
    assert never & have, "unmatched leads that do not convert before the cut must stay in the labels"
    assert lab[lab.lead_id.isin(never)].y.max() == 0.0
    f = features_asof(con, day, "lead")
    um = f[f.lead_id.isin(set(unmatched.lead_id)) & f.account_id.isna()]
    assert len(um) and um.log_employees.isna().all()
    assert f[f.account_id.notna()].log_employees.notna().all()

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from leadflow.crm import lead_key
from leadflow.web import sessions
from leadflow.world import World, load_world_config


@pytest.fixture(scope="module")
def pilot():
    cfg = load_world_config(scale="pilot", drifts=True)
    w = World(cfg, 11)
    run = w.run(w.legacy_policy(), cfg.production_start, cfg.end)
    return w, run, run.raw_full()


def _between(s: pd.Series, lo: str, hi: str) -> pd.Series:
    return (s >= pd.Timestamp(lo)) & (s < pd.Timestamp(hi))


def test_d1_consent_drop(pilot):
    w, run, raw = pilot
    s = sessions(w)

    def window(lo: str, hi: str) -> tuple[float, float]:
        sel = s[_between(s.start, lo, hi)]
        visitors = sel.contact.nunique()
        return len(sel) / visitors, sel.exported.sum() / visitors

    true_b, exp_b = window("2023-11-01", "2024-03-01")
    true_a, exp_a = window("2024-03-01", "2024-07-01")
    drop = 1 - (exp_a / true_a) / (exp_b / true_b)
    assert abs(drop - 0.30) < 0.03
    assert abs(true_a / true_b - 1) < 0.10
    ga4 = raw.extra["ga4_events"]
    names = np.asarray(ga4.column("event_name").to_pylist())
    export = pd.Timestamp(w.cfg.start) + pd.Timedelta(days=run.export_day)
    assert (names == "session_start").sum() == (s.exported & (s.start < export)).sum()


def test_d2_paid_social_source(pilot):
    w, run, raw = pilot
    lead = raw.extra["crm_lead"]
    key = lead_key(run).set_index("Id")
    ps = lead.LeadSource == "Paid Social"
    assert ps.sum() > 50
    assert (lead.CreatedDate[ps] >= pd.Timestamp("2024-07-01")).all()
    contact = key.loc[lead.Id, "contact"].to_numpy()
    intent = w.intent[w.known_week[contact], w.c_acc[contact]]
    late = (lead.CreatedDate >= pd.Timestamp("2024-07-01")).to_numpy()
    assert intent[ps.to_numpy()].mean() < intent[late & ~ps.to_numpy()].mean() - 0.2


def test_d3_title_missing(pilot):
    _, _, raw = pilot
    lead = raw.extra["crm_lead"]
    after = lead.CreatedDate >= pd.Timestamp("2024-10-01")
    assert lead.Title[~after].isna().mean() < 0.02
    assert abs(lead.Title[after].isna().mean() - 0.25) < 0.02


def test_d4_concept_only(pilot):
    """The freeze cuts conversion in NAICS 52 and 44-45 and leaves every input as it was. Compared with
    a twin world where only D4 is neutralized: a before/after comparison would mix the freeze with
    retail's January fiscal year end, which moves engagement in the same weeks."""
    w, _, _ = pilot
    cfg = w.cfg.model_copy(deep=True)
    cfg.drifts["d4_budget_freeze"] = {**cfg.drifts["d4_budget_freeze"], "hazard_mult": 1.0, "win_mult": 1.0}
    twin = World(cfg, w.seed)
    t0 = w.week_index(date(2025, 2, 1))
    fz = w.frozen_sector
    for t in range(t0 - 4, t0 + 8):
        h, h0 = w.hazard(t), twin.hazard(t)
        p, p0 = w.win_inbound(t), twin.win_inbound(t)
        assert np.allclose(h[~fz], h0[~fz]) and np.allclose(p[~fz], p0[~fz])
        if t < t0:
            assert np.allclose(h, h0)
        else:
            assert h[fz].mean() < 0.5 * h0[fz].mean() and p[fz].mean() < 0.5 * p0[fz].mean()
    fa = pd.concat([w.features_week(t) for t in range(t0, t0 + 8)])
    fb = pd.concat([twin.features_week(t) for t in range(t0, t0 + 8)])
    fza = np.tile(fz, 8)
    for col in fa.columns.drop("account_id"):
        sd = pd.concat([fa[col], fb[col]]).std()
        if sd == 0:
            continue
        assert abs(fa[col][fza].mean() - fb[col][fza].mean()) / sd < 0.05, col


def test_d5_deal_value():
    cfg = load_world_config(scale="full", drifts=True)
    w = World(cfg, 5)
    run = w.run(w.legacy_policy(), cfg.production_start, cfg.end)
    o = run.opps_all.merge(w.accounts[["account_id", "size_class"]], on="account_id")
    o = o[o.created_date >= pd.Timestamp("2024-06-01")]
    after = (o.created_date >= pd.Timestamp("2025-06-02")).astype(float)
    X = pd.get_dummies(o.size_class, dtype=float).assign(after=after.to_numpy())
    coef = np.linalg.lstsq(X.to_numpy(), np.log(o.amount.to_numpy()), rcond=None)[0]
    assert abs(np.exp(coef[-1]) - 1.15) < 0.03


def test_crm_opportunity_carries_run_amounts(pilot):
    _, run, raw = pilot
    opp = raw.extra["crm_opportunity"]
    assert len(opp) == len(run.opps_all)
    assert np.allclose(np.sort(opp.Amount.to_numpy()), np.sort(run.opps_all.amount.to_numpy()))


def test_quarter_end_seasonality(pilot):
    _, _, raw = pilot
    created = raw.extra["crm_opportunity"].CreatedDate
    created = created[(created >= pd.Timestamp("2022-04-01")) & (created < pd.Timestamp("2025-10-01"))]
    ratios = []
    for q in pd.period_range("2022Q2", "2025Q3", freq="Q"):
        lo, hi = q.start_time, q.end_time.normalize() + timedelta(days=1)
        n = ((created >= lo) & (created < hi)).sum()
        days = (hi - lo).days
        last = ((created >= hi - timedelta(days=14)) & (created < hi)).sum()
        ratios.append((last / 14) / (n / days))
    assert np.mean(ratios) > 1.2 and np.mean(np.array(ratios) > 1) >= 0.75


def test_imperfect_keys(pilot):
    _, run, raw = pilot
    lead = raw.extra["crm_lead"]
    personal = lead.Email.str.split("@").str[1].isin(["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "icloud.com"])
    assert abs(personal.mean() - 0.08) < 0.01
    key = lead_key(run)
    dup = key.duplicated("contact", keep="first")
    assert abs(dup.mean() - 0.03) < 0.006
    ga4 = raw.extra["ga4_events"]
    uid = ga4.column("user_id").to_pandas()
    assert 0.05 < uid.isna().mean() < 0.95
    assert "contact" not in lead.columns and "true_account_id" not in lead.columns


def test_map_and_task_links(pilot):
    _, run, raw = pilot
    act, ml = raw.extra["map_activities"], raw.extra["map_leads"]
    assert act.lead_id.isin(ml.id).all()
    tasks = raw.extra["crm_task"]
    worked = run.decisions_all.arm.isin(["called", "explore"]).sum()
    assert len(tasks) == worked
    assert set(tasks.CallDisposition) <= {"Connected", "No Answer"}


def test_account_names_and_domains_unique(pilot):
    _, _, raw = pilot
    acc = raw.extra["crm_account"]
    assert acc.Name.is_unique and acc.Website.is_unique

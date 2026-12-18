"""Funnel analytics on the staging layer: stage conversion by source, cohort month and sector, time
to opportunity with open leads censored, and pipeline by campaign under first and last touch."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from .features import ensure_matches

OUTCOMES_SQL = """
with
cut as (
    select max(t) as data_cut from (
        select max(created_at) as t from stg_crm_lead
        union all select max(created_at) from stg_crm_opportunity_history
        union all select max(created_at) from stg_crm_task
        union all select max(activity_ts) from stg_map_activities
    )
),
leads as (
    select l.lead_id, l.created_at, l.lead_source,
           coalesce(l.converted_account_id, m.account_id) as account_id
    from stg_crm_lead l left join lead_account_match m using (lead_id)
),
per_lead as (
    select l.lead_id, l.account_id, l.lead_source, a.naics2, l.created_at,
        strftime(l.created_at, '%Y-%m') as cohort_month,
        (select min(t.created_at) from stg_crm_task t
          where t.account_id = l.account_id and t.created_at >= l.created_at) as first_call_at,
        (select min(o.created_at) from stg_crm_opportunity o
          where o.account_id = l.account_id and o.created_at >= l.created_at) as first_opp_at,
        (select min(o.created_at) from stg_crm_opportunity o
          where o.account_id = l.account_id and o.created_at >= l.created_at and o.is_won) as won_opp_at
    from leads l join stg_crm_account a using (account_id)
)
select p.*, c.data_cut,
    epoch(coalesce(p.first_opp_at, c.data_cut) - p.created_at) / 86400.0 as duration_days,
    case when p.first_opp_at is not null then 1 else 0 end as observed
from per_lead p, cut c
order by p.lead_id
"""


def lead_outcomes(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per lead matched to an account: first call, first opportunity and first won
    opportunity on that account after the lead appeared. A lead with no opportunity by the data cut
    is censored there (observed = 0)."""
    ensure_matches(con)
    df = con.execute(OUTCOMES_SQL).df()
    cut = pd.Timestamp(df.data_cut.iloc[0]) if len(df) else pd.NaT
    df = df.drop(columns="data_cut")
    days = (cut - df.created_at).dt.total_seconds() / 86400
    df["mature90"], df["mature180"] = days >= 90, days >= 180
    gap = (df.first_opp_at - df.created_at).dt.total_seconds() / 86400
    df["opp90"], df["opp180"] = (gap <= 90).astype(int), (gap <= 180).astype(int)
    df["won180"] = (((df.won_opp_at - df.created_at).dt.total_seconds() / 86400) <= 180).astype(int)
    df["called90"] = (((df.first_call_at - df.created_at).dt.total_seconds() / 86400) <= 90).astype(int)
    n_all = con.execute("select count(*) from stg_crm_lead").fetchone()
    df.attrs["data_cut"] = cut
    df.attrs["n_unmatched"] = int(n_all[0]) - len(df) if n_all else 0
    return df


def km_table(df: pd.DataFrame) -> pd.DataFrame:
    """Kaplan-Meier share of leads still without an opportunity, by days since the lead appeared."""
    km = KaplanMeierFitter().fit(df.duration_days, event_observed=df.observed)
    ci = km.confidence_interval_survival_function_
    return pd.DataFrame({"days": km.survival_function_.index.to_numpy(),
                         "survival": km.survival_function_.iloc[:, 0].to_numpy(),
                         "ci_lower": ci.iloc[:, 0].to_numpy(), "ci_upper": ci.iloc[:, 1].to_numpy()})


def _rates(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by, sort=True, dropna=False)
    m90 = df[df.mature90].groupby(by, sort=True, dropna=False)
    m180 = df[df.mature180].groupby(by, sort=True, dropna=False)
    out = pd.DataFrame({"n_leads": g.size(), "n_mature90": m90.size(), "n_mature180": m180.size(),
                        "called90_rate": m90.called90.mean(), "opp90_rate": m90.opp90.mean(),
                        "opp180_rate": m180.opp180.mean(), "won180_rate": m180.won180.mean()})
    return out.fillna({"n_mature90": 0, "n_mature180": 0}).reset_index()


def funnel_tables(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Stage conversion (called and opportunity within 90 days, opportunity and won within 180 days, among leads old
    enough to have the full window) by lead source, cohort month and NAICS sector, and the
    Kaplan-Meier curve of time to opportunity on a weekly grid to two years."""
    lo = lead_outcomes(con)
    km = km_table(lo)
    grid = np.arange(0, 731, 7)
    pos = np.searchsorted(km.days.to_numpy(), grid, side="right") - 1
    weekly = km.iloc[pos].assign(days=grid).reset_index(drop=True)
    return {"by_source": _rates(lo, "lead_source"), "by_cohort_month": _rates(lo, "cohort_month"),
            "by_naics2": _rates(lo, "naics2"), "km": weekly,
            "summary": pd.DataFrame([{"n_leads_matched": len(lo), "n_unmatched": lo.attrs["n_unmatched"],
                                      "data_cut": str(lo.attrs["data_cut"]), "median_days_to_opp": _median(km)}])}


def _median(km: pd.DataFrame) -> float:
    below = km.days[km.survival <= 0.5]
    return float(below.iloc[0]) if len(below) else float("inf")


PIPELINE_SQL = """
with
lead_acc as (
    select l.lead_id, coalesce(l.converted_account_id, m.account_id) as account_id
    from stg_crm_lead l left join lead_account_match m using (lead_id)
),
touches as (
    select la.account_id, cm.campaign_id, coalesce(cm.first_responded_at, cm.created_at) as touch_ts
    from stg_crm_campaign_member cm join lead_acc la using (lead_id)
    union all
    select la.account_id, a.campaign_id, a.activity_ts
    from stg_map_activities a
    join stg_map_leads ml using (map_lead_id)
    join lead_acc la on la.lead_id = ml.lead_id
    where a.campaign_id is not null
      and a.activity_type in ('Click Email', 'Fill Out Form', 'Register for Webinar', 'Attend Webinar',
                              'Download Content')
),
credit as (
    select o.opportunity_id, o.amount, o.is_won,
        arg_min(t.campaign_id, t.touch_ts) as first_campaign,
        arg_max(t.campaign_id, t.touch_ts) as last_campaign
    from stg_crm_opportunity o
    left join touches t on t.account_id = o.account_id and t.touch_ts < o.created_at
                       and t.touch_ts >= o.created_at - interval 180 day
    group by o.opportunity_id, o.amount, o.is_won
),
firsts as (
    select coalesce(first_campaign, '(no touch)') as campaign_id, count(*) as first_touch_opps,
           sum(amount) as first_touch_pipeline, sum(case when is_won then amount else 0 end) as first_touch_won
    from credit group by 1
),
lasts as (
    select coalesce(last_campaign, '(no touch)') as campaign_id, count(*) as last_touch_opps,
           sum(amount) as last_touch_pipeline, sum(case when is_won then amount else 0 end) as last_touch_won
    from credit group by 1
)
select coalesce(f.campaign_id, l.campaign_id) as campaign_id,
    coalesce(c.campaign_name, '(no campaign touch in the 180 days before the opportunity)') as campaign_name,
    coalesce(c.campaign_type, 'none') as campaign_type,
    coalesce(f.first_touch_opps, 0) as first_touch_opps, coalesce(f.first_touch_pipeline, 0) as first_touch_pipeline,
    coalesce(f.first_touch_won, 0) as first_touch_won,
    coalesce(l.last_touch_opps, 0) as last_touch_opps, coalesce(l.last_touch_pipeline, 0) as last_touch_pipeline,
    coalesce(l.last_touch_won, 0) as last_touch_won
from firsts f
full outer join lasts l using (campaign_id)
left join stg_crm_campaign c on c.campaign_id = coalesce(f.campaign_id, l.campaign_id)
order by first_touch_pipeline desc, campaign_id
"""


def pipeline_by_campaign(con: duckdb.DuckDBPyConnection, incremental: pd.DataFrame | None = None) -> pd.DataFrame:
    """Opportunity pipeline and won ARR credited to campaigns by first and by last touch in the 180
    days before each opportunity. `incremental` (campaign_id, incremental_pipeline) adds the
    holdout-based number when the experiment provides it; touch credit is not a causal effect."""
    ensure_matches(con)
    df = con.execute(PIPELINE_SQL).df()
    for c in ["first_touch_opps", "last_touch_opps"]:
        df[c] = df[c].astype(int)
    for c in ["first_touch_pipeline", "first_touch_won", "last_touch_pipeline", "last_touch_won"]:
        df[c] = df[c].astype(float)
    if incremental is None:
        df["incremental_pipeline"] = np.nan
    else:
        df = df.merge(incremental[["campaign_id", "incremental_pipeline"]], on="campaign_id", how="left")
    return df

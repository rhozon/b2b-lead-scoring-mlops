"""As-of features from the staging layer: the one feature function for training, scoring, the API,
the DAGs and the production loop.

`attach_raw` builds the staging views by running the same SQL files dbt runs
(warehouse/models/staging/*.sql), with `{{ source('raw', x) }}` replaced by a scan of the raw export.
`features_asof` reads only those views and only rows recorded before `as_of`.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd

from .matching import match_leads
from .types import RawTables

STAGING = Path(__file__).resolve().parents[1] / "warehouse" / "models" / "staging"
SOURCE_RE = re.compile(r"\{\{\s*source\(\s*'raw'\s*,\s*'(\w+)'\s*\)\s*\}\}")

# The marketing automation scoring rule the sales team ran before any model: activity points of the
# last 4 weeks count fully, weeks 5 to 13 count half, plus points for the job title.
LEGACY_TITLE_POINTS = {"executive": 15, "manager": 10, "it": 5, "individual": 0, "unknown": 0}

ROLE_SQL = """
    case
        when title is null then 'unknown'
        when regexp_matches(lower(title), '(^|\\W)(chief|vp|vice president|director)(\\W|$)') then 'executive'
        when regexp_matches(lower(title), '(^|\\W)(it|systems|architect)(\\W|$)') then 'it'
        when regexp_matches(lower(title), '(^|\\W)(manager|head of)(\\W|$)') then 'manager'
        else 'individual'
    end"""

ACCOUNT_COUNTS = ["sessions_4w", "sessions_13w", "pricing_4w", "pricing_13w", "docs_13w", "demo_trial_13w",
                  "map_visits_13w", "email_clicks_13w", "email_opens_13w", "forms_13w", "webinars_13w",
                  "downloads_13w"]


def attach_raw(raw: RawTables | Path | str, materialize: bool = False,
               con: duckdb.DuckDBPyConnection | None = None) -> duckdb.DuckDBPyConnection:
    """A DuckDB connection with one staging relation per raw table (views, or tables when
    `materialize`), from parquet files in a folder or from in-memory exports."""
    con = con or duckdb.connect()
    if isinstance(raw, RawTables):
        for name, tbl in raw.extra.items():
            con.register(f"raw_{name}", tbl)

        def rel(name: str) -> str:
            return f"raw_{name}"
    else:
        folder = Path(raw)

        def rel(name: str) -> str:
            return f"read_parquet('{(folder / f'{name}.parquet').as_posix()}')"

    kind = "table" if materialize else "view"
    for f in sorted(STAGING.glob("stg_*.sql")):
        sql = SOURCE_RE.sub(lambda m: rel(m.group(1)), f.read_text(encoding="utf-8"))
        if "{{" in sql or "{%" in sql:
            raise ValueError(f"{f.name}: staging SQL may only use source('raw', ...)")
        con.execute(f"create or replace {kind} {f.stem} as {sql}")
    return con


def ensure_matches(con: duckdb.DuckDBPyConnection) -> None:
    """Lead-to-account matches as a table. A lead's match depends only on its own e-mail and company
    fields and on the account list, so it never uses information from later records."""
    have = con.execute("select count(*) from duckdb_tables() where table_name = 'lead_account_match'").fetchone()
    if have and have[0]:
        return
    leads = con.execute("select lead_id, email_domain, company from stg_crm_lead").df()
    accounts = con.execute("select account_id, account_name, domain from stg_crm_account").df()
    m = match_leads(leads, accounts)
    con.register("_matches", m)
    con.execute("create or replace temp table lead_account_match as select lead_id, account_id::varchar as account_id, "
                "method from _matches")
    con.unregister("_matches")


def _title_points_sql() -> str:
    return "case role_family " + " ".join(f"when '{k}' then {v}" for k, v in LEGACY_TITLE_POINTS.items()) + " end"


LEAD_SQL = f"""
with
leads as (
    select l.lead_id, l.created_at, l.title, l.lead_source,
           coalesce(case when l.converted_at < $as_of then l.converted_account_id end, m.account_id) as account_id,
           {ROLE_SQL} as role_family
    from stg_crm_lead l
    left join lead_account_match m using (lead_id)
    where l.created_at < $as_of
),
map_known as (
    select map_lead_id, map_lead_key, lead_id from stg_map_leads where created_at < $as_of
),
ga4 as materialized (
    select * from stg_ga4_events where event_ts < $as_of
),
web_ids as (
    select user_pseudo_id, max(map_lead_key) as map_lead_key
    from ga4 where map_lead_key is not null group by 1
),
web as (
    select i.map_lead_key,
        count(distinct e.ga_session_id) filter (where e.event_ts >= $as_of - interval 28 day) as sessions_4w,
        count(distinct e.ga_session_id) as sessions_13w,
        count(*) filter (where e.event_name = 'view_pricing' and e.event_ts >= $as_of - interval 28 day) as pricing_4w,
        count(*) filter (where e.event_name = 'view_pricing') as pricing_13w,
        count(*) filter (where e.event_name = 'view_docs') as docs_13w,
        count(*) filter (where e.event_name in ('demo_request', 'trial_signup')) as demo_trial_13w,
        max(e.event_ts) as last_web_ts
    from ga4 e join web_ids i using (user_pseudo_id)
    where e.event_ts >= $as_of - interval 91 day
    group by 1
),
mact as (
    select map_lead_id,
        count(*) filter (where activity_type = 'Visit Webpage') as map_visits_13w,
        count(*) filter (where activity_type = 'Click Email') as email_clicks_13w,
        count(*) filter (where activity_type = 'Open Email') as email_opens_13w,
        count(*) filter (where activity_type = 'Fill Out Form') as forms_13w,
        count(*) filter (where activity_type = 'Attend Webinar') as webinars_13w,
        count(*) filter (where activity_type = 'Download Content') as downloads_13w,
        coalesce(sum(score_delta) filter (where activity_ts >= $as_of - interval 28 day), 0)
            + 0.5 * coalesce(sum(score_delta) filter (where activity_ts < $as_of - interval 28 day), 0)
            as activity_points,
        max(activity_ts) filter (where activity_type not in ('Send Email', 'Change Score')) as last_map_ts
    from stg_map_activities
    where activity_ts < $as_of and activity_ts >= $as_of - interval 91 day
    group by 1
),
lead_feats as (
    select l.lead_id, l.account_id, l.lead_source, l.role_family, l.created_at,
        date_diff('day', l.created_at, $as_of) as lead_age_days,
        coalesce(w.sessions_4w, 0) as sessions_4w, coalesce(w.sessions_13w, 0) as sessions_13w,
        coalesce(w.pricing_4w, 0) as pricing_4w, coalesce(w.pricing_13w, 0) as pricing_13w,
        coalesce(w.docs_13w, 0) as docs_13w, coalesce(w.demo_trial_13w, 0) as demo_trial_13w,
        coalesce(a.map_visits_13w, 0) as map_visits_13w, coalesce(a.email_clicks_13w, 0) as email_clicks_13w,
        coalesce(a.email_opens_13w, 0) as email_opens_13w, coalesce(a.forms_13w, 0) as forms_13w,
        coalesce(a.webinars_13w, 0) as webinars_13w, coalesce(a.downloads_13w, 0) as downloads_13w,
        coalesce(a.activity_points, 0) + {_title_points_sql()} as legacy_points,
        greatest(w.last_web_ts, a.last_map_ts) as last_touch_ts,
        (coalesce(w.sessions_13w, 0) + coalesce(a.map_visits_13w, 0) + coalesce(a.email_clicks_13w, 0)
            + coalesce(a.forms_13w, 0) + coalesce(a.webinars_13w, 0) + coalesce(a.downloads_13w, 0)) > 0 as active_13w
    from leads l
    left join map_known k using (lead_id)
    left join web w on w.map_lead_key = k.map_lead_key
    left join mact a on a.map_lead_id = k.map_lead_id
),
calls as (
    select account_id,
        count(*) filter (where created_at >= $as_of - interval 91 day) as calls_13w,
        count(*) filter (where created_at >= $as_of - interval 182 day) as calls_26w,
        max(created_at) as last_call_ts
    from stg_crm_task where created_at < $as_of group by 1
),
opp_last as (
    select h.opportunity_id, o.account_id, h.is_closed, h.is_won, h.created_at,
           row_number() over (partition by h.opportunity_id order by h.created_at desc, h.history_id desc) as rn
    from stg_crm_opportunity_history h
    join stg_crm_opportunity o using (opportunity_id)
    where h.created_at < $as_of
),
opps as (
    select account_id,
        max(case when not is_closed then 1 else 0 end) as open_opp,
        max(case when is_won then 1 else 0 end) as customer,
        max(case when is_closed and not is_won then created_at end) as last_lost_ts
    from opp_last where rn = 1 group by 1
)
"""

_ACC_COLS = ", ".join(f"sum({c})::double as {c}" for c in ACCOUNT_COUNTS)
_LEAD_COLS = ", ".join(f"f.{c}::double as {c}" for c in ACCOUNT_COUNTS)

ACCOUNT_SQL = LEAD_SQL + f"""
select f.account_id, a.naics2, a.billing_state,
    a.employees::double as employees, ln(greatest(a.employees, 1))::double as log_employees,
    arg_max(f.lead_source, f.lead_age_days) as first_source,
    count(*)::double as n_leads,
    sum(case when f.active_13w then 1 else 0 end)::double as n_leads_active,
    count(distinct case when f.active_13w then f.role_family end)::double as roles_engaged,
    max(case when f.active_13w and f.role_family = 'executive' then 1 else 0 end)::double as senior_active,
    max(f.legacy_points)::double as legacy_points,
    {_ACC_COLS},
    date_diff('day', max(f.last_touch_ts), $as_of)::double as days_since_touch,
    coalesce(max(c.calls_13w), 0)::double as calls_13w, coalesce(max(c.calls_26w), 0)::double as calls_26w,
    date_diff('day', max(c.last_call_ts), $as_of)::double as days_since_call,
    coalesce(max(o.open_opp), 0)::double as open_opp, coalesce(max(o.customer), 0)::double as customer,
    date_diff('day', max(o.last_lost_ts), $as_of)::double as days_since_lost
from lead_feats f
join stg_crm_account a using (account_id)
left join calls c using (account_id)
left join opps o using (account_id)
group by f.account_id, a.naics2, a.billing_state, a.employees
order by f.account_id
"""

LEAD_LEVEL_SQL = LEAD_SQL + f"""
select f.lead_id, f.account_id, f.lead_source, f.role_family, a.naics2,
    case when a.employees is not null then ln(greatest(a.employees, 1)) end::double as log_employees,
    f.lead_age_days::double as lead_age_days, f.legacy_points::double as legacy_points,
    {_LEAD_COLS},
    case when f.active_13w then 1 else 0 end::double as active_13w,
    date_diff('day', f.last_touch_ts, $as_of)::double as days_since_touch,
    coalesce(c.calls_13w, 0)::double as account_calls_13w,
    coalesce(o.open_opp, 0)::double as open_opp, coalesce(o.customer, 0)::double as customer
from lead_feats f
left join stg_crm_account a using (account_id)
left join calls c using (account_id)
left join opps o using (account_id)
order by f.lead_id
"""


def features_asof(con: duckdb.DuckDBPyConnection, as_of: date,
                  level: Literal["lead", "account"] = "account") -> pd.DataFrame:
    """Features on the morning of `as_of` (a decision Monday): every count uses rows recorded before
    `as_of`, in the 4 or 13 weeks before it. `account` rows are the accounts with at least one known
    lead matched to them; `lead` rows are every lead created before `as_of`, matched or not."""
    ensure_matches(con)
    sql = ACCOUNT_SQL if level == "account" else LEAD_LEVEL_SQL
    df = con.execute(sql, {"as_of": pd.Timestamp(as_of).to_pydatetime()}).df()
    return df.reset_index(drop=True)


def training_frame(con: duckdb.DuckDBPyConnection, weeks: Iterable[date],
                   level: Literal["lead", "account"] = "account") -> pd.DataFrame:
    """Stacked features for model training, one block per decision week."""
    frames = []
    for w in weeks:
        f = features_asof(con, w, level)
        f.insert(0, "as_of", pd.Timestamp(w))
        frames.append(f)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def serving_frame(con: duckdb.DuckDBPyConnection, as_of: date, ids: Sequence[str],
                  level: Literal["lead", "account"] = "account") -> pd.DataFrame:
    """Features for the ids a caller asks to score, in the order asked; unknown ids are dropped."""
    key = "account_id" if level == "account" else "lead_id"
    f = features_asof(con, as_of, level).set_index(key)
    keep = [i for i in ids if i in f.index]
    return f.loc[keep].reset_index()

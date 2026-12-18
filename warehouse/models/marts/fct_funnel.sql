-- One row per lead matched to an account: first call, opportunity and won opportunity on that account
-- after the lead appeared. leadflow.funnel computes the same table from the staging views.
with per_lead as (
    select
        l.lead_id, l.account_id, l.lead_source, a.naics2, l.created_at,
        (select min(t.created_at) from {{ ref('stg_crm_task') }} t
          where t.account_id = l.account_id and t.created_at >= l.created_at) as first_call_at,
        (select min(o.created_at) from {{ ref('stg_crm_opportunity') }} o
          where o.account_id = l.account_id and o.created_at >= l.created_at) as first_opp_at,
        (select min(o.created_at) from {{ ref('stg_crm_opportunity') }} o
          where o.account_id = l.account_id and o.created_at >= l.created_at and o.is_won) as won_opp_at
    from {{ ref('fct_lead') }} l
    join {{ ref('stg_crm_account') }} a using (account_id)
)
select
    lead_id::varchar as lead_id,
    account_id::varchar as account_id,
    lead_source::varchar as lead_source,
    naics2::varchar as naics2,
    strftime(created_at, '%Y-%m')::varchar as cohort_month,
    created_at::timestamp as created_at,
    first_call_at::timestamp as first_call_at,
    first_opp_at::timestamp as first_opp_at,
    won_opp_at::timestamp as won_opp_at,
    coalesce(first_opp_at <= created_at + interval 90 day, false)::boolean as opp90,
    coalesce(won_opp_at <= created_at + interval 180 day, false)::boolean as won180
from per_lead

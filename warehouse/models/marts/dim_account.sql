with
leads as (
    select coalesce(l.converted_account_id, m.account_id) as account_id, l.created_at
    from {{ ref('stg_crm_lead') }} l
    left join {{ ref('int_lead_account') }} m using (lead_id)
),
lead_stats as (
    select account_id, count(*) as n_leads, min(created_at) as first_lead_at
    from leads where account_id is not null group by 1
),
won as (
    select o.account_id, bool_or(h.is_won) as ever_won
    from {{ ref('stg_crm_opportunity_history') }} h
    join {{ ref('stg_crm_opportunity') }} o using (opportunity_id)
    group by 1
)
select
    a.account_id::varchar as account_id,
    a.account_name::varchar as account_name,
    a.domain::varchar as domain,
    a.naics2::varchar as naics2,
    a.naics_desc::varchar as naics_desc,
    a.employees::bigint as employees,
    a.billing_state::varchar as billing_state,
    a.billing_country::varchar as billing_country,
    a.account_type::varchar as account_type,
    coalesce(s.n_leads, 0)::bigint as n_leads,
    s.first_lead_at::timestamp as first_lead_at,
    coalesce(w.ever_won, false)::boolean as ever_won
from {{ ref('stg_crm_account') }} a
left join lead_stats s using (account_id)
left join won w using (account_id)

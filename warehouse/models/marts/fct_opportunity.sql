with hist as (
    select
        opportunity_id,
        min(created_at) as first_stage_at,
        min(created_at) filter (where is_closed) as closed_at,
        count(*) as n_stage_changes
    from {{ ref('stg_crm_opportunity_history') }}
    group by 1
)
select
    o.opportunity_id::varchar as opportunity_id,
    o.account_id::varchar as account_id,
    o.lead_source::varchar as lead_source,
    o.stage_name::varchar as stage_name,
    o.amount::double as amount,
    o.is_closed::boolean as is_closed,
    o.is_won::boolean as is_won,
    o.created_at::timestamp as created_at,
    o.close_date::timestamp as close_date,
    h.first_stage_at::timestamp as first_stage_at,
    h.closed_at::timestamp as closed_at,
    coalesce(h.n_stage_changes, 0)::bigint as n_stage_changes,
    (epoch(h.closed_at - o.created_at) / 86400.0)::double as days_to_close
from {{ ref('stg_crm_opportunity') }} o
left join hist h using (opportunity_id)

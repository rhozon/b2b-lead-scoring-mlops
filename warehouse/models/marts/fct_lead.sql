select
    l.lead_id::varchar as lead_id,
    coalesce(l.converted_account_id, m.account_id)::varchar as account_id,
    (case when l.converted_account_id is not null then 'converted' else m.method end)::varchar as match_method,
    l.lead_source::varchar as lead_source,
    l.title::varchar as title,
    l.status::varchar as status,
    l.is_converted::boolean as is_converted,
    l.created_at::timestamp as created_at,
    l.converted_at::timestamp as converted_at,
    ml.map_lead_id::bigint as map_lead_id
from {{ ref('stg_crm_lead') }} l
left join {{ ref('int_lead_account') }} m using (lead_id)
left join {{ ref('stg_map_leads') }} ml using (lead_id)

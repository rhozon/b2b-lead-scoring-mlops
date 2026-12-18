select
    a.activity_id::bigint as activity_id,
    a.map_lead_id::bigint as map_lead_id,
    ml.lead_id::varchar as lead_id,
    fl.account_id::varchar as account_id,
    a.activity_type::varchar as activity_type,
    a.activity_ts::timestamp as activity_ts,
    a.campaign_id::varchar as campaign_id,
    a.primary_attribute_value::varchar as primary_attribute_value,
    a.score_delta::double as score_delta
from {{ ref('stg_map_activities') }} a
left join {{ ref('stg_map_leads') }} ml using (map_lead_id)
left join {{ ref('fct_lead') }} fl on fl.lead_id = ml.lead_id

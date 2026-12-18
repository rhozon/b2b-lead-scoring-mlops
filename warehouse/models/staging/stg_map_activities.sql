select
    activity_id,
    lead_id as map_lead_id,
    cast(activity_type as varchar) as activity_type,
    cast(activity_date as timestamp) as activity_ts,
    cast(campaign_id as varchar) as campaign_id,
    cast(primary_attribute_value as varchar) as primary_attribute_value,
    case when cast(activity_type as varchar) = 'Change Score'
         then try_cast(cast(primary_attribute_value as varchar) as double) end as score_delta
from {{ source('raw', 'map_activities') }}

select
    id as map_lead_id,
    cast(id as varchar) as map_lead_key,
    lower(email) as email,
    firstName as first_name,
    lastName as last_name,
    company,
    title,
    sfdcLeadId as lead_id,
    cast(createdAt as timestamp) as created_at
from {{ source('raw', 'map_leads') }}

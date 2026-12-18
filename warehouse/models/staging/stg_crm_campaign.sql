select
    Id as campaign_id,
    Name as campaign_name,
    Type as campaign_type,
    Status as status,
    cast(StartDate as timestamp) as start_date,
    cast(EndDate as timestamp) as end_date
from {{ source('raw', 'crm_campaign') }}

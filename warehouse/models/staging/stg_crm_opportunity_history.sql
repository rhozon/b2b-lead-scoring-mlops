select
    Id as history_id,
    OpportunityId as opportunity_id,
    StageName as stage_name,
    Amount as amount,
    Probability as probability,
    cast(CloseDate as timestamp) as close_date,
    StageName in ('Closed Won', 'Closed Lost') as is_closed,
    StageName = 'Closed Won' as is_won,
    cast(CreatedDate as timestamp) as created_at
from {{ source('raw', 'crm_opportunity_history') }}

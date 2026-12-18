select
    Id as opportunity_id,
    AccountId as account_id,
    Name as opportunity_name,
    Type as opportunity_type,
    LeadSource as lead_source,
    StageName as stage_name,
    Amount as amount,
    Probability as probability,
    cast(CloseDate as timestamp) as close_date,
    IsClosed as is_closed,
    IsWon as is_won,
    cast(CreatedDate as timestamp) as created_at
from {{ source('raw', 'crm_opportunity') }}

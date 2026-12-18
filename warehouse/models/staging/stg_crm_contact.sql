select
    Id as contact_id,
    AccountId as account_id,
    FirstName as first_name,
    LastName as last_name,
    lower(Email) as email,
    Title as title,
    LeadSource as lead_source,
    cast(CreatedDate as timestamp) as created_at
from {{ source('raw', 'crm_contact') }}

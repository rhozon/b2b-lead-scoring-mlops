select
    Id as lead_id,
    FirstName as first_name,
    LastName as last_name,
    lower(Email) as email,
    split_part(lower(Email), '@', 2) as email_domain,
    Company as company,
    Title as title,
    LeadSource as lead_source,
    Status as status,
    IsConverted as is_converted,
    ConvertedAccountId as converted_account_id,
    ConvertedContactId as converted_contact_id,
    ConvertedOpportunityId as converted_opportunity_id,
    cast(ConvertedDate as timestamp) as converted_at,
    cast(CreatedDate as timestamp) as created_at
from {{ source('raw', 'crm_lead') }}

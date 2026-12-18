select
    Id as account_id,
    Name as account_name,
    Website as website,
    regexp_replace(lower(Website), '^(https?://)?(www\.)?', '') as domain,
    Industry as industry,
    NaicsCode as naics_code,
    left(NaicsCode, 2) as naics2,
    NaicsDesc as naics_desc,
    NumberOfEmployees as employees,
    BillingState as billing_state,
    BillingCountry as billing_country,
    Type as account_type,
    cast(CreatedDate as timestamp) as created_at
from {{ source('raw', 'crm_account') }}

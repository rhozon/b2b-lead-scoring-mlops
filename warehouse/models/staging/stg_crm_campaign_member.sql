select
    Id as member_id,
    CampaignId as campaign_id,
    LeadId as lead_id,
    ContactId as contact_id,
    Status as status,
    HasResponded as has_responded,
    cast(FirstRespondedDate as timestamp) as first_responded_at,
    cast(CreatedDate as timestamp) as created_at
from {{ source('raw', 'crm_campaign_member') }}

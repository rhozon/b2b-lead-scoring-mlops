select
    Id as task_id,
    WhoId as lead_id,
    WhatId as account_id,
    Subject as subject,
    Type as task_type,
    TaskSubtype as task_subtype,
    Status as status,
    cast(ActivityDate as timestamp) as activity_date,
    CallDisposition as call_disposition,
    cast(CreatedDate as timestamp) as created_at
from {{ source('raw', 'crm_task') }}

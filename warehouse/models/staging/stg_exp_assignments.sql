select
    cast(week as timestamp) as week,
    AccountId as account_id,
    arm
from {{ source('raw', 'exp_assignments') }}

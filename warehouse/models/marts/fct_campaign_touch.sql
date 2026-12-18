with touches as (
    select
        cm.member_id as source_id, 'campaign_member' as touch_source, cm.status as touch_type,
        cm.lead_id, cm.campaign_id, coalesce(cm.first_responded_at, cm.created_at) as touch_ts
    from {{ ref('stg_crm_campaign_member') }} cm
    union all
    select
        a.activity_id::varchar, 'marketing_automation', a.activity_type,
        a.lead_id, a.campaign_id, a.activity_ts
    from {{ ref('fct_map_activity') }} a
    where a.campaign_id is not null
      and a.activity_type in ('Click Email', 'Fill Out Form', 'Register for Webinar', 'Attend Webinar',
                              'Download Content')
)
select
    md5(t.touch_source || '-' || t.source_id)::varchar as touch_key,
    t.touch_source::varchar as touch_source,
    t.touch_type::varchar as touch_type,
    t.lead_id::varchar as lead_id,
    fl.account_id::varchar as account_id,
    t.campaign_id::varchar as campaign_id,
    c.campaign_type::varchar as campaign_type,
    t.touch_ts::timestamp as touch_ts
from touches t
left join {{ ref('fct_lead') }} fl using (lead_id)
left join {{ ref('stg_crm_campaign') }} c using (campaign_id)

with
ids as (
    select user_pseudo_id, max(map_lead_key) as map_lead_key
    from {{ ref('stg_ga4_events') }}
    where map_lead_key is not null
    group by 1
),
sessions as (
    select
        user_pseudo_id, ga_session_id,
        min(event_ts) as session_start_ts,
        count(*) as n_events,
        count(*) filter (where event_name = 'page_view') as page_views,
        count(*) filter (where event_name = 'view_pricing') as pricing_views,
        count(*) filter (where event_name = 'view_docs') as docs_views,
        count(*) filter (where event_name in ('demo_request', 'trial_signup')) as demo_or_trial,
        coalesce(sum(engagement_time_msec), 0) as engagement_msec,
        min(traffic_medium) as traffic_medium,
        min(traffic_source) as traffic_source,
        min(device_category) as device_category
    from {{ ref('stg_ga4_events') }}
    group by 1, 2
)
select
    md5(s.user_pseudo_id || '-' || s.ga_session_id::varchar)::varchar as session_key,
    s.user_pseudo_id::varchar as user_pseudo_id,
    s.ga_session_id::bigint as ga_session_id,
    ml.lead_id::varchar as lead_id,
    fl.account_id::varchar as account_id,
    s.session_start_ts::timestamp as session_start_ts,
    s.n_events::bigint as n_events,
    s.page_views::bigint as page_views,
    s.pricing_views::bigint as pricing_views,
    s.docs_views::bigint as docs_views,
    s.demo_or_trial::bigint as demo_or_trial,
    s.engagement_msec::bigint as engagement_msec,
    s.traffic_medium::varchar as traffic_medium,
    s.traffic_source::varchar as traffic_source,
    s.device_category::varchar as device_category
from sessions s
left join ids using (user_pseudo_id)
left join {{ ref('stg_map_leads') }} ml on ml.map_lead_key = ids.map_lead_key
left join {{ ref('fct_lead') }} fl on fl.lead_id = ml.lead_id

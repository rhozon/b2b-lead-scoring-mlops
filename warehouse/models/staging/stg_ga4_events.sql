-- One row per GA4 event, event_params flattened with UNNEST and pivoted by key.
with events as materialized (
    select row_number() over () as event_row, *
    from {{ source('raw', 'ga4_events') }}
),
params as (
    select event_row, unnest(event_params) as p
    from events
),
pivoted as (
    select
        event_row,
        max(p.value.int_value) filter (where p.key = 'ga_session_id') as ga_session_id,
        max(p.value.string_value) filter (where p.key = 'page_location') as page_location,
        max(p.value.int_value) filter (where p.key = 'engagement_time_msec') as engagement_time_msec
    from params
    group by event_row
)
select
    make_timestamp(e.event_timestamp) as event_ts,
    strptime(e.event_date, '%Y%m%d')::date as event_date,
    e.event_name,
    e.user_pseudo_id,
    e.user_id as map_lead_key,
    p.ga_session_id,
    p.page_location,
    p.engagement_time_msec,
    e.traffic_source.name as traffic_campaign,
    e.traffic_source.medium as traffic_medium,
    e.traffic_source.source as traffic_source,
    e.device.category as device_category,
    e.geo.country as geo_country,
    e.geo.region as geo_region
from events e
left join pivoted p using (event_row)

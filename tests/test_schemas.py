import pyarrow as pa
import pytest

from leadflow.schemas import CRM_FIELDS, GA4_EVENT_NAMES, GA4_SCHEMA, MAP_ACTIVITY_TYPES, MAP_FIELDS, sf_id
from leadflow.world import World, load_world_config


@pytest.fixture(scope="module")
def raw():
    cfg = load_world_config(scale="tiny", drifts=True)
    w = World(cfg, 3)
    run = w.run(w.legacy_policy(), cfg.production_start, cfg.end)
    return run.raw_full()


def test_ga4_schema_types(raw):
    ga4 = raw.extra["ga4_events"]
    assert isinstance(ga4, pa.Table)
    assert ga4.schema.equals(GA4_SCHEMA)
    assert set(ga4.column("event_name").to_pylist()) <= set(GA4_EVENT_NAMES)
    d = ga4.column("event_date").to_pylist()[0]
    assert len(d) == 8 and d.isdigit()


def test_crm_field_names(raw):
    for name, fields in CRM_FIELDS.items():
        assert list(raw.extra[name].columns) == fields, name
    assert list(raw.extra["map_activities"].columns) == MAP_FIELDS["map_activities"]
    assert list(raw.extra["map_leads"].columns) == MAP_FIELDS["map_leads"]
    assert set(raw.extra["map_activities"].activity_type) <= set(MAP_ACTIVITY_TYPES)


def test_sf_id_format():
    ids = [sf_id("00Q", i) for i in (0, 1, 61, 62, 10**6)]
    assert all(len(x) == 18 and x.startswith("00Q") for x in ids)
    assert len(set(ids)) == len(ids)
    assert len({x.lower() for x in ids}) == len(ids)  # the 3-char suffix keeps ids case-safe

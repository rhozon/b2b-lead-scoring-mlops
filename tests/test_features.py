from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import leadflow.features as F
from leadflow.features import attach_raw, features_asof, serving_frame, training_frame
from leadflow.types import RawTables
from leadflow.world import World, load_world_config, write_raw

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiny_raw() -> RawTables:
    w = World(load_world_config(scale="tiny", drifts=True), 8)
    run = w.run(w.legacy_policy(), w.cfg.production_start, w.cfg.end)
    return run.raw_full()


# --------------------------------------------------------------------------- truncation at as_of
TIME_COLS = {
    "map_leads": ["createdAt"], "map_activities": ["activity_date"], "crm_lead": ["CreatedDate"],
    "crm_contact": ["CreatedDate"], "crm_opportunity": ["CreatedDate"], "crm_opportunity_history": ["CreatedDate"],
    "crm_campaign": ["StartDate"], "crm_campaign_member": ["CreatedDate"], "crm_task": ["CreatedDate"],
    "exp_assignments": ["week"],
}


def truncate(raw: RawTables, as_of: date, rng: np.random.Generator) -> RawTables:
    """What the systems held on `as_of`: rows recorded from `as_of` on are gone, and fields that are
    only known at export (current stage, status, conversion, account type) are scrambled."""
    t = pd.Timestamp(as_of)
    ex: dict = {}
    for name, df in raw.extra.items():
        if name == "ga4_events":
            ts = pa.scalar(int(t.value // 1000), pa.int64())
            ex[name] = df.filter(pc.less(df["event_timestamp"], ts))
            continue
        d = df.copy()
        for c in TIME_COLS.get(name, []):
            d = d[pd.to_datetime(d[c]) < t]
        d = d.reset_index(drop=True)
        n = len(d)
        if name == "crm_opportunity":
            d["StageName"] = rng.choice(["Closed Won", "Closed Lost", "Qualification"], n)
            d["IsWon"], d["IsClosed"] = rng.random(n) < 0.5, rng.random(n) < 0.5
            d["Amount"], d["Probability"] = rng.random(n) * 1e6, rng.integers(0, 100, n)
            d["CloseDate"] = t + pd.to_timedelta(rng.integers(0, 400, n), unit="D")
        if name == "crm_lead":
            late = pd.to_datetime(d.ConvertedDate) >= t
            for c in ["ConvertedAccountId", "ConvertedContactId", "ConvertedOpportunityId"]:
                d.loc[late, c] = None
            d.loc[late, "ConvertedDate"] = pd.NaT
            d.loc[late, "IsConverted"] = False
            d["Status"] = rng.choice(["Open - Not Contacted", "Closed - Converted"], n)
        if name == "crm_campaign_member":
            late = pd.to_datetime(d.FirstRespondedDate) >= t
            d.loc[late, "FirstRespondedDate"] = pd.NaT
            d.loc[late, "HasResponded"] = False
            d["Status"] = rng.choice(["Sent", "Responded"], n)
        if name == "crm_account":
            d["Type"] = rng.choice(["Customer", "Prospect"], n)
        if name == "crm_campaign":
            d["Status"] = rng.choice(["Completed", "Planned"], n)
        ex[name] = d
    return RawTables(raw.accounts, raw.leads, raw.engagement, raw.opportunities, raw.decisions, ex)


def test_no_future_leakage(tiny_raw):
    rng = np.random.default_rng(0)
    con = attach_raw(tiny_raw, materialize=True)
    start, end = date(2022, 4, 4), date(2026, 6, 1)
    days = sorted(start + timedelta(days=int(x)) for x in rng.integers(0, (end - start).days, 50))
    for d in days:
        cut = attach_raw(truncate(tiny_raw, d, rng), materialize=True)
        for level in ("account", "lead"):
            full, trunc = features_asof(con, d, level), features_asof(cut, d, level)
            assert len(full) > 0
            pd.testing.assert_frame_equal(full, trunc, obj=f"{level} features on {d}")


def test_features_shape_and_windows(tiny_raw):
    con = attach_raw(tiny_raw)
    a = features_asof(con, date(2024, 6, 3), "account")
    assert a.account_id.is_unique and a.account_id.str.startswith("001").all()
    assert {"legacy_points", "sessions_4w", "sessions_13w", "map_visits_13w", "pricing_4w", "email_clicks_13w",
            "forms_13w", "webinars_13w", "n_leads_active", "roles_engaged", "senior_active", "calls_13w",
            "open_opp", "customer", "log_employees", "naics2"} <= set(a.columns)
    assert (a.sessions_4w <= a.sessions_13w).all() and (a.pricing_4w <= a.pricing_13w).all()
    lead = features_asof(con, date(2024, 6, 3), "lead")
    assert lead.lead_id.is_unique and lead.lead_id.str.startswith("00Q").all()
    assert lead.account_id.isna().any() and lead.account_id.notna().mean() > 0.8


def test_train_serve_same_function(tiny_raw, monkeypatch):
    con = attach_raw(tiny_raw)
    calls = []
    real = F.features_asof

    def spy(c, as_of, level):
        calls.append((as_of, level))
        return real(c, as_of, level)

    monkeypatch.setattr(F, "features_asof", spy)
    week = date(2024, 9, 2)
    train = training_frame(con, [week], "account")
    ids = list(train.account_id.sample(25, random_state=1))
    serve = serving_frame(con, week, ids, "account")
    assert calls == [(week, "account"), (week, "account")]
    expect = train.drop(columns="as_of").set_index("account_id").loc[ids].reset_index()
    pd.testing.assert_frame_equal(serve.reset_index(drop=True), expect)


def test_staging_sql_has_no_other_jinja():
    for f in (ROOT / "warehouse" / "models" / "staging").glob("stg_*.sql"):
        s = F.SOURCE_RE.sub("x", f.read_text(encoding="utf-8"))
        assert "{{" not in s and "{%" not in s, f.name


def test_dbt_builds_on_one_thread():
    # The Python model imports numpy inside a dbt worker thread; numpy sets and then deletes
    # OPENBLAS_MAIN_FREE while it loads, and a second thread reading os.environ at that moment
    # fails with KeyError('OPENBLAS_MAIN_FREE').
    import yaml

    profile = yaml.safe_load((ROOT / "warehouse" / "profiles.yml").read_text(encoding="utf-8"))
    assert profile["leadflow"]["outputs"]["dev"]["threads"] == 1


@pytest.mark.slow
def test_attach_raw_matches_dbt_staging(tmp_path, monkeypatch):
    import shutil
    import subprocess
    import sys

    w = World(load_world_config(scale="pilot", drifts=True), 32)
    run = w.run(w.legacy_policy(), w.cfg.production_start, w.cfg.end)
    raw_dir = tmp_path / "raw"
    write_raw(run.raw_full(), raw_dir)
    db = tmp_path / "warehouse.duckdb"
    monkeypatch.setenv("LEADS_RAW", raw_dir.as_posix())
    monkeypatch.setenv("LEADS_DUCKDB", db.as_posix())
    monkeypatch.setenv("DBT_TARGET_PATH", (tmp_path / "target").as_posix())
    monkeypatch.setenv("DBT_LOG_PATH", (tmp_path / "logs").as_posix())
    args = ["--project-dir", str(ROOT / "warehouse"), "--profiles-dir", str(ROOT / "warehouse")]
    dbt = shutil.which("dbt", path=str(Path(sys.executable).parent)) or "dbt"
    for cmd in (["build", "--no-partial-parse"], ["source", "freshness"]):  # a process each: dbt holds the file
        done = subprocess.run([dbt, *cmd, *args], capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-3000:]

    con = attach_raw(raw_dir)
    con.execute(f"attach '{db.as_posix()}' as dbt (read_only)")
    for f in sorted((ROOT / "warehouse" / "models" / "staging").glob("stg_*.sql")):
        v = f.stem
        n = con.execute(f"select count(*) from {v}").fetchone()[0]
        assert n == con.execute(f"select count(*) from dbt.main_staging.{v}").fetchone()[0], v
        for a, b in ((v, f"dbt.main_staging.{v}"), (f"dbt.main_staging.{v}", v)):
            diff = con.execute(f"select count(*) from (select * from {a} except all select * from {b})").fetchone()[0]
            assert diff == 0, f"{v}: {diff} rows differ"
    marts = con.execute("select table_name from information_schema.tables where table_catalog = 'dbt' "
                        "and table_schema = 'main_marts'").fetchall()
    assert {m[0] for m in marts} >= {"dim_account", "fct_lead", "fct_web_session", "fct_map_activity",
                                     "fct_opportunity", "fct_funnel", "fct_campaign_touch"}
    # the funnel computed from staging in Python agrees with the dbt mart
    from leadflow.funnel import lead_outcomes

    lo = lead_outcomes(con)
    n, n_opp, n90 = con.execute("select count(*), count(first_opp_at), sum(opp90::int) "
                                "from dbt.main_marts.fct_funnel").fetchone()
    assert (n, n_opp, n90) == (len(lo), int(lo.observed.sum()), int(lo.opp90.sum()))

"""Pure task functions behind the CLI and the Airflow and Kubeflow wrappers: train a scorer, score a
day and write back, the weekly monitoring report, retrain with the promotion gate.

Every task reads the staging views of a raw export (`features.attach_raw`) and nothing hidden.
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .anchors import SIZE_BOUNDS
from .crm_sink import join_reasons, sales_queue, write_back
from .features import features_asof, training_frame
from .scorer import LEAD_NUMERIC_FIELDS, LeadScorer, frame_hash

CHAMPION_DEPLOY = date(2024, 1, 1)
# the champion's window: monthly snapshots from 2022-04 whose 90-day labels are final at deployment
TRAIN_DAYS = (CHAMPION_DEPLOY - date(2022, 4, 1)).days
HORIZON = 90
GATE_WEEKS = 13                # a challenger leaves out the last 13 weeks of final labels for the gate
REF_WEEKS = 52
REF_EVERY = 4                  # production references read every 4th week of the year (13 weeks)
QUALITY_DAYS = 56
HOLDOUT = 0.10                 # share of the top list drawn not to be called (design: production routing)
EXPLORE = 0.05                 # share of capacity called at random outside the top list
CLI_MONITORS = ("m1", "m2", "m3", "m4")
# The monitoring study's best policy on average was R3 (retrain on an M4 or M5 alarm, no calendar),
# within Monte Carlo noise of never retraining. M5 needs label windows the weekly command does not
# have, so the weekly report asks for a retrain on M4 alone.
RETRAIN_ON = ("m4",)
RETRAIN_SCHEDULE: str | None = None
TOP_SHARE = 0.10
ALPHA_LOOK = 0.0027            # each weekly test at 3-sigma limits (Shewhart): a monitor looks 52 times a year
M1_FEATURES = ["lead_source", "role_family", "legacy_points", "sessions_4w", "sessions_13w", "pricing_4w",
               "pricing_13w", "docs_13w", "demo_trial_13w", "map_visits_13w", "email_clicks_13w", "email_opens_13w",
               "forms_13w", "webinars_13w", "downloads_13w", "active_13w", "days_since_touch", "log_employees"]
SIZE_BANDS = {"20-99": "20-99", "100-499": "100-999", "500-999": "100-999", "1000-4999": "1000+",
              "5000-9999": "1000+", "10000+": "1000+"}


def mondays(lo: date, hi: date) -> list[date]:
    """Mondays in [lo, hi)."""
    d = lo + timedelta(days=(7 - lo.weekday()) % 7)
    out = []
    while d < hi:
        out.append(d)
        d += timedelta(weeks=1)
    return out


def monitored(frame: pd.DataFrame) -> pd.DataFrame:
    """Leads the monitors read: matched to an account, no open opportunity."""
    return frame[(frame.open_opp == 0) & frame.account_id.notna()]


def eligible(frame: pd.DataFrame) -> pd.DataFrame:
    """Leads that may be scored for the queue: active in the last 13 weeks, account not a customer,
    no open opportunity."""
    return frame[(frame.active_13w > 0) & (frame.customer == 0) & (frame.open_opp == 0)]


def account_segments(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """account_id, size band and census region of every account (from the CRM's billing fields)."""
    from .crm import STATES

    region = {s: r for r, states in STATES.items() for s in states}
    a = con.execute("select account_id::varchar as account_id, employees, billing_state from stg_crm_account").df()
    bounds = [(lo, hi, SIZE_BANDS[k]) for k, (lo, hi) in SIZE_BOUNDS.items()]

    def band(e: float) -> str:
        if pd.isna(e):
            return "unknown"
        for lo, hi, b in bounds:
            if lo <= e <= hi:
                return b
        return "1000+" if e > 0 else "unknown"

    a["size_band"] = a.employees.map(band)
    a["region"] = a.billing_state.map(region).fillna("unknown")
    return a[["account_id", "size_band", "region"]]


def account_table(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per matched account: its best lead's score and reasons, and its number of leads scored."""
    s = scored.dropna(subset=["account_id"])
    if len(s) == 0:
        return pd.DataFrame(columns=["account_id", "score", "reasons", "best_lead_id", "leads_scored"])
    s = s.sort_values(["account_id", "score", "lead_id"], ascending=[True, False, True], kind="mergesort")
    best = s.drop_duplicates("account_id")
    out = best[["account_id", "score", "reasons", "lead_id"]].rename(columns={"lead_id": "best_lead_id"})
    out["leads_scored"] = out.account_id.map(s.account_id.value_counts()).astype(int)
    return out.reset_index(drop=True)


# ============================================================================ training
def quality_window(con: duckdb.DuckDBPyConnection, day: date, days: int = QUALITY_DAYS) -> tuple[pd.DataFrame, float, date | None]:
    """Leads created in the `days` before `day` (title, source), GA4 sessions in those days and the
    newest GA4 event before `day`: the inputs of the data-quality monitor."""
    lo = pd.Timestamp(day) - pd.Timedelta(days=days)
    leads = con.execute("select nullif(title, '') as title, lead_source from stg_crm_lead "
                        "where created_at >= $lo and created_at < $hi",
                        {"lo": lo.to_pydatetime(), "hi": pd.Timestamp(day).to_pydatetime()}).df()
    row = con.execute("select count(distinct user_pseudo_id || '-' || cast(ga_session_id as varchar)), max(event_date) "
                      "from stg_ga4_events where event_date >= $lo and event_date < $hi",
                      {"lo": lo.date(), "hi": day}).fetchone()
    vol, last = (float(row[0]), row[1]) if row else (0.0, None)
    return leads, vol, last


def training_rows(con: duckdb.DuckDBPyConnection, cut: date) -> pd.DataFrame:
    """Monthly lead snapshots of the `TRAIN_DAYS` before `cut` whose 90-day window is over by `cut`,
    no open opportunity, with their label as known on `cut`."""
    from .scoring import labels, monthly_dates

    dates = monthly_dates(cut - timedelta(days=TRAIN_DAYS), cut - timedelta(days=HORIZON))
    X = training_frame(con, dates, "lead")
    lab = labels(con, cut, "censored", dates)
    tr = X.merge(lab.drop(columns="account_id"), on=["as_of", "lead_id"], how="inner", validate="one_to_one")
    tr = tr[(tr.open_opp == 0) & tr.y.notna()]
    return tr.reset_index(drop=True)


def references(con: duckdb.DuckDBPyConnection, scorer: LeadScorer, deploy: date) -> dict[str, Any]:
    """What the weekly monitors compare against, from every 4th week of the 52 before deployment (a
    full year, so seasonality is not read as drift, at a quarter of the memory of every week): the
    input profile and its weekly size, lead scores, account scores per week, and leads and sessions
    of eight-week windows."""
    from .monitor import m1_profile

    year = mondays(deploy - timedelta(weeks=REF_WEEKS), deploy)
    weeks = year[REF_EVERY - 1:: REF_EVERY]
    frames = [monitored(features_asof(con, d, "lead")) for d in weeks]
    stacked = pd.concat([f[M1_FEATURES] for f in frames], ignore_index=True)
    scores, chunks = [], []
    for f in frames:
        p = scorer.model.predict(f).to_numpy()
        scores.append(p)
        chunks.append(pd.Series(p, index=f.index).groupby(f.account_id.to_numpy()).max().to_numpy())
    q = [quality_window(con, d) for d in year[:: QUALITY_DAYS // 7]]
    return {"weeks": [str(year[0]), str(year[-1])], "weeks_read": len(weeks), "profile": m1_profile(stacked, M1_FEATURES),
            "n_eff": len(stacked) / max(1, len(weeks)), "scores": np.concatenate(scores), "chunks": chunks,
            "quality": pd.concat([x[0] for x in q], ignore_index=True), "volume": float(np.mean([x[1] for x in q]))}


def train_scorer(con: duckdb.DuckDBPyConnection, deploy: date, seed: int = 32, n_jobs: int = 4,
                 version: str = "dev", with_references: bool = True,
                 holdout_weeks: int = 0) -> tuple[LeadScorer, pd.DataFrame]:
    """S2 trained for deployment on `deploy`, with its data hash and, unless told not to, its
    monitoring references. Training rows are the snapshots whose labels are final `holdout_weeks`
    before `deploy` (0 for a champion; a challenger leaves weeks out for the promotion gate).
    Returns the scorer and the training rows."""
    from .scoring import fit_s2

    tr = training_rows(con, deploy - timedelta(weeks=holdout_weeks))
    model = fit_s2(tr, tr.y, seed=seed, n_jobs=n_jobs)
    cols = ["as_of", "lead_id", "account_id", "role_family", "lead_source", "naics2", *LEAD_NUMERIC_FIELDS, "y"]
    sc = LeadScorer(model, version, str(tr.as_of.max().date()), frame_hash(tr[[c for c in cols if c in tr]]),
                    deployed=str(deploy))
    if with_references:
        sc.reference = references(con, sc, deploy)
    return sc, tr


# ============================================================================ evaluation for the gate
def gate_metrics(scorer: LeadScorer, con: duckdb.DuckDBPyConnection, weeks: list[date], cut: date, k: int,
                 segments: pd.DataFrame) -> dict[str, Any]:
    """Account-level metrics on weeks whose 90-day labels are final by `cut`: mean lift at K of the
    weekly queue (eligible accounts by best lead score) against an opportunity within 90 days, the
    calibration slope of account scores, and each size band's and region's share of the queues."""
    from .scoring import calibration, labels, lift_at_k

    lab = labels(con, cut, "naive", weeks).groupby(["as_of", "account_id"]).y.max()
    by_week = {pd.Timestamp(t).date(): g.droplevel("as_of") for t, g in lab.groupby(level="as_of")}
    lifts, preds, ys, queued = [], [], [], []
    for d in weeks:
        f = eligible(features_asof(con, d, "lead"))
        f = f[f.account_id.notna()]
        if len(f) == 0:
            continue
        acc = pd.Series(scorer.model.predict(f).to_numpy(), index=f.index).groupby(f.account_id.to_numpy()).max()
        y = by_week.get(d, pd.Series(dtype=float)).reindex(acc.index).fillna(0.0)
        lifts.append(lift_at_k(acc, y, k))
        preds.append(acc.to_numpy())
        ys.append(y.to_numpy())
        queued += list(acc.sort_values(ascending=False, kind="mergesort").index[:k])
    _, slope = calibration(np.concatenate(preds), np.concatenate(ys))
    seg = segments.set_index("account_id").reindex(queued)
    share = {f"size:{b}": float(v) for b, v in seg.size_band.value_counts(normalize=True).items()}
    share.update({f"region:{r}": float(v) for r, v in seg.region.value_counts(normalize=True).items()})
    return {"lift_at_k": float(np.nanmean(lifts)), "calibration_slope": float(slope), "queue_share": share,
            "weeks": [str(weeks[0]), str(weeks[-1])], "accounts_scored": int(sum(len(p) for p in preds))}


# ============================================================================ daily and weekly
def daily(con: duckdb.DuckDBPyConnection, day: date, scorer: LeadScorer, out_dir: Path, k: int,
          crm_url: str | None = None, client: Any = None) -> dict[str, Any]:
    """Score the eligible leads on `day`, write the scores back to the CRM (when a URL or client is
    given), and write the lead scores (parquet) and the sales queue (CSV) to `out_dir`. The queue
    draws its holdout and exploration with a generator seeded by the date, so a rerun of the same day
    gives the same draw. The queue keeps no memory between runs: the simulator's 13-week cool-down
    after a call and 26-week lock of a holdout account are not applied here."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = eligible(features_asof(con, day, "lead"))
    scored = scorer.score_frame(frame)
    wb: dict[str, Any] = {"skipped": "no CRM url"}
    if crm_url or client is not None:
        wb = write_back(scored, crm_url or "", client=client)
    acc = account_table(scored).merge(account_segments(con), on="account_id", how="left")
    queue = sales_queue(acc, k, scored_on=day, holdout=HOLDOUT, explore=EXPLORE,
                        rng=np.random.default_rng(day.toordinal()))
    scores_path = out_dir / f"scores_{day}.parquet"
    scored.assign(reasons=scored.reasons.map(join_reasons), warnings=scored.warnings.map(join_reasons)).to_parquet(
        scores_path, index=False)
    queue_path = out_dir / f"queue_{day}.csv"
    queue.to_csv(queue_path, index=False)
    return {"date": str(day), "model_version": scorer.version, "leads_scored": int(len(scored)),
            "leads_with_warnings": int(scored.warnings.map(len).gt(0).sum()), "accounts": int(len(acc)),
            "queue_rows": int(len(queue)), "queue_arms": {str(a): int(n) for a, n in queue.arm.value_counts().items()},
            "write_back": wb, "scores": str(scores_path), "queue": str(queue_path),
            "seconds": round(time.time() - t0, 1)}


def retrain_due(report: dict[str, Any]) -> bool:
    """Whether a weekly monitor report asks for a retrain: an alarm of a monitor in `RETRAIN_ON`."""
    return any(a in RETRAIN_ON for a in report.get("alarms", []))


def weekly_monitor(con: duckdb.DuckDBPyConnection, day: date, scorer: LeadScorer) -> dict[str, Any]:
    """Monitors that need no labels, against the scorer's references: input drift (M1), score drift
    (M2), data quality (M3) and estimated precision of the top tenth (M4). The label-based monitors
    (M5, M6) run in the monitoring study, where the label windows of each week are known."""
    from .monitor import m1_input_drift, m2_score_drift, m3_data_quality, m4_estimated_performance

    ref = scorer.reference
    if not ref:
        raise ValueError("the scorer carries no monitoring references")
    f = monitored(features_asof(con, day, "lead"))
    p = scorer.model.predict(f).to_numpy()
    acc = pd.Series(p, index=f.index).groupby(f.account_id.to_numpy()).max().to_numpy()
    leads, vol, last = quality_window(con, day)
    states = [m1_input_drift(ref["profile"], f[M1_FEATURES], day, alpha=ALPHA_LOOK, reference_n_eff=ref["n_eff"]),
              m2_score_drift(ref["scores"], p, day, alpha=ALPHA_LOOK),
              m3_data_quality(ref["quality"], leads, day, required=["title", "lead_source"],
                              volume_reference=ref["volume"], volume_current=vol, last_event=last),
              m4_estimated_performance(ref["chunks"], acc, day, TOP_SHARE)]
    rep = {"date": str(day), "model_version": scorer.version, "reference_weeks": ref["weeks"],
           "monitors": [{"name": s.name, "status": s.status, "alarm": bool(s.alarm), "value": s.value,
                         "detail": json.loads(json.dumps(s.detail, default=str))} for s in states],
           "alarms": [s.name for s in states if s.alarm]}
    rep["retrain"] = retrain_due(rep)
    return rep


def retrain(con: duckdb.DuckDBPyConnection, day: date, champion: LeadScorer, k: int, seed: int = 32,
            n_jobs: int = 4, cfg: dict[str, Any] | None = None) -> tuple[LeadScorer, dict[str, Any]]:
    """Train a challenger for deployment on `day` on the labels final 13 weeks before it, and run the
    promotion gate against the champion on the weeks after the challenger's last training snapshot
    whose labels are final by `day`. Promotion itself is a change of deploy/champion.yaml."""
    from .registry import load_promotion_cfg, promotion_gate

    chal, tr = train_scorer(con, day, seed=seed, n_jobs=n_jobs, version="challenger", holdout_weeks=GATE_WEEKS)
    last = tr.as_of.max().date()
    weeks = mondays(last + timedelta(days=1), day - timedelta(days=HORIZON - 1))
    if not weeks:
        raise ValueError(f"no week with final labels between {last} and {day}")
    segs = account_segments(con)
    m_champ = gate_metrics(champion, con, weeks, day, k, segs)
    m_chal = gate_metrics(chal, con, weeks, day, k, segs)
    gate = promotion_gate(m_champ, m_chal, cfg or load_promotion_cfg())
    return chal, {"date": str(day), "champion": champion.version, "champion_metrics": m_champ,
                  "challenger_metrics": m_chal, "challenger_data_hash": chal.data_hash,
                  "gate": {"passed": gate.passed, "reasons": gate.reasons}}

"""Retrain: train a challenger for deployment on the run's day and run the promotion gate against
the champion (leadflow.cli.run_retrain). The report (promotion_<day>.json) is the evidence for the
pull request that changes deploy/champion.yaml; promotion itself is that pull request.

Triggered by the weekly monitoring DAG when its report asks for a retrain (conf {"day": ...}). No
calendar by default: in the monitoring study no calendar policy beat never retraining, and the best on
average retrained on alarms. LEADS_RETRAIN_SCHEDULE sets a cron schedule if one is wanted.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import ExternalPythonOperator


def train_and_gate(day: str, scale: str, seed: int, jobs: int) -> dict:
    import json

    from leadflow.cli import run_retrain

    res = run_retrain(day, scale=scale, seed=seed, jobs=jobs)
    return json.loads(json.dumps(res, default=str))


with DAG(
    dag_id="retrain",
    description="challenger training and promotion gate",
    start_date=datetime(2024, 1, 1),
    schedule=os.environ.get("LEADS_RETRAIN_SCHEDULE") or None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    dagrun_timeout=timedelta(hours=3),
    tags=["leads"],
) as dag:
    ExternalPythonOperator(
        task_id="train_and_gate",
        python=os.environ.get("LEADS_PYTHON", sys.executable),
        python_callable=train_and_gate,
        op_kwargs={"day": "{{ (dag_run.conf or {}).get('day', ds) }}",
                   "scale": os.environ.get("LEADS_SCALE", "full"),
                   "seed": int(os.environ.get("LEADS_SEED", "32")),
                   "jobs": int(os.environ.get("LEADS_JOBS", "4"))},
        expect_airflow=False,
    )

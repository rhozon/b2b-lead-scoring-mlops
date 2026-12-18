"""Daily scoring: score every eligible lead, write the scores back to the CRM and write the sales
queue (leadflow.cli.run_daily).

The task runs in the project's own Python (LEADS_PYTHON, default: Airflow's), so Airflow's
constraints file never pins the model's libraries. LEADS_SCALE and LEADS_SEED name the world export,
LEADS_CRM_URL the CRM endpoint (empty: no write-back).
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import ExternalPythonOperator


def score_and_write_back(day: str, scale: str, seed: int, crm_url: str) -> dict:
    import json

    from leadflow.cli import run_daily

    res = run_daily(day, scale=scale, seed=seed, crm_url=crm_url or None)
    return json.loads(json.dumps(res, default=str))


with DAG(
    dag_id="daily_scoring",
    description="score eligible leads, write back to the CRM, write the sales queue",
    start_date=datetime(2024, 1, 1),
    schedule="0 6 * * *",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=10)},
    tags=["leads"],
) as dag:
    ExternalPythonOperator(
        task_id="score_and_write_back",
        python=os.environ.get("LEADS_PYTHON", sys.executable),
        python_callable=score_and_write_back,
        op_kwargs={"day": "{{ ds }}", "scale": os.environ.get("LEADS_SCALE", "full"),
                   "seed": int(os.environ.get("LEADS_SEED", "32")),
                   "crm_url": os.environ.get("LEADS_CRM_URL", "")},
        expect_airflow=False,
    )

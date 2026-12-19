"""Weekly monitoring: the label-free monitors of the week against the model's references
(leadflow.cli.run_weekly_monitor). When the report asks for a retrain (an alarm of a monitor in
leadflow.tasks.RETRAIN_ON, which follows the monitoring study), the retrain DAG is triggered for the same
day; the report is written either way.

Environment as in daily_scoring: LEADS_PYTHON, LEADS_SCALE, LEADS_SEED.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import ExternalPythonOperator, ShortCircuitOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator


def monitor_week(day: str, scale: str, seed: int) -> dict:
    import json

    from leadflow.cli import run_weekly_monitor

    res = run_weekly_monitor(day, scale=scale, seed=seed)
    return json.loads(json.dumps(res, default=str))


def retrain_asked(ti) -> bool:
    return bool((ti.xcom_pull(task_ids="monitor") or {}).get("retrain"))


with DAG(
    dag_id="weekly_monitoring",
    description="label-free monitors; an M4 alarm triggers the retrain DAG",
    start_date=datetime(2024, 1, 1),
    schedule="0 7 * * 1",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=10)},
    tags=["leads"],
) as dag:
    monitor = ExternalPythonOperator(
        task_id="monitor",
        python=os.environ.get("LEADS_PYTHON", sys.executable),
        python_callable=monitor_week,
        op_kwargs={"day": "{{ ds }}", "scale": os.environ.get("LEADS_SCALE", "full"),
                   "seed": int(os.environ.get("LEADS_SEED", "32"))},
        expect_airflow=False,
    )
    alarm = ShortCircuitOperator(task_id="alarm", python_callable=retrain_asked)
    trigger = TriggerDagRunOperator(task_id="trigger_retrain", trigger_dag_id="retrain",
                                    conf={"day": "{{ ds }}"})
    monitor >> alarm >> trigger

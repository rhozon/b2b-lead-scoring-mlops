# 5. One set of task functions behind Airflow and Kubeflow

Status: accepted, 2026-12-17

## Context

Teams run Airflow, Kubeflow or plain cron. Logic written inside DAG files is hard to test and drifts
between orchestrators.

## Decision

The tasks live in `leadflow.cli` (`run_daily`, `run_weekly_monitor`, `run_retrain`). The Airflow DAGs
and the Kubeflow components are thin wrappers that call them; a test parses both wrappers and checks that
they call the same functions. The Airflow tasks use `ExternalPythonOperator` (a `PythonOperator` that runs
the callable in another interpreter) pointed at the project's locked environment, so Airflow's constraints
file never pins the model's libraries. CI runs `airflow dags test` on each DAG with Airflow 2.10 installed
from its constraints file, and compiles the Kubeflow pipeline; a separate workflow runs it on Kubeflow Pipelines in a kind cluster.

## Consequences

- The same command works by hand, in a CronJob, in Airflow and in Kubeflow.
- Running the pipeline in the image showed two gaps the scoring service never touches: the staging SQL and
  statsmodels were missing, so the CronJob would have failed too. Tests now check the image's files and libraries.
- Two environments on an Airflow worker (Airflow's and the project's) are the price of not mixing pins.

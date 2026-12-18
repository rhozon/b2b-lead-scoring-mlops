# Cloud mapping

What each piece here would be on a managed cloud. The code does not change: the CLI functions, the image
and the manifests are the same; only where they run and where files live.

| Here | AWS | Google Cloud | Azure |
|---|---|---|---|
| Raw exports as parquet under `LEADS_DATA` | S3 | Cloud Storage | Blob Storage / ADLS |
| dbt on DuckDB (`warehouse/`) | dbt on Redshift or Athena | dbt on BigQuery | dbt on Synapse or Fabric |
| MLflow registry rebuilt in CI, assets on GitHub Releases | SageMaker Model Registry, or MLflow on SageMaker | Vertex AI Model Registry | Azure ML registry (MLflow native) |
| Airflow DAGs (`orchestration/airflow/`) | Amazon MWAA | Cloud Composer | Airflow in Azure Data Factory |
| Kubeflow pipeline (`orchestration/kfp/`) | Kubeflow on EKS, or SageMaker Pipelines (rewrite) | Vertex AI Pipelines (runs KFP v2 specs) | Azure ML pipelines (rewrite) |
| kind cluster in CI | EKS | GKE | AKS |
| Image built in CI and loaded into kind | ECR | Artifact Registry | ACR |
| Horizontal autoscaler on CPU | same manifest | same manifest | same manifest |
| CronJob for daily scoring | EKS CronJob, or EventBridge plus ECS task | GKE CronJob, or Cloud Scheduler plus Cloud Run job | AKS CronJob, or Container Apps job |
| CRM write-back (sObject Collections) | same API call | same API call | same API call |
| GitHub Actions gate and deploy | CodePipeline, or GitHub Actions with OIDC to AWS | Cloud Build, or GitHub Actions with Workload Identity | Azure Pipelines, or GitHub Actions with OIDC |

Notes:

- Vertex AI Pipelines runs the compiled KFP spec as it is; the other two need the components rewritten in
  their own SDKs, while the component bodies (the CLI calls) stay.
- The model is baked into the image, so the registry is a record of versions, not a runtime dependency;
  any of the registries above can hold that record.

# Runbook

Operating the lead scorer. Commands assume the project environment (`uv sync`) and `LEADS_DATA`.

## Schedule

| What | When | Where | Output |
|---|---|---|---|
| Daily scoring and CRM write-back | 06:00 every day | `daily_scoring` DAG, or the `daily-scoring` CronJob | `scores_<day>.parquet`, `queue_<day>.csv` |
| Weekly monitors | Mondays 07:00 | `weekly_monitoring` DAG | `monitor_<day>.json` |
| Retrain and promotion gate | first day of each quarter, and when a monitor alarms | `retrain` DAG | `promotion_<day>.json` |

The same steps by hand:

```bash
python -m leadflow.cli daily --date 2024-03-04 --crm-url https://crm.example/
python -m leadflow.cli weekly-monitor --date 2024-03-04
python -m leadflow.cli retrain --date 2024-07-01
```

## When a monitor alarms

1. Read `monitor_<day>.json`: which monitor, which feature or segment, the statistic and its threshold.
2. **Data quality or volume (M4), input profile (M1):** check the upstream exports first (a missing web
   export, a changed form field, a new lead source). A pipeline fault is fixed upstream, not by retraining.
3. **Scores (M2, M3) without an input cause:** compare the week's queue with the previous weeks by
   segment. A real change in who engages is a reason to retrain; a single odd week is not.
4. **Labels (M5, M6), a quarter later:** a fall in precision at K or in the opportunity rate against the
   expected one, with stable inputs, is the signature of a change in conversion (a budget freeze). Only
   label-based monitors can see it; retraining on recent labels is the response.
5. The weekly DAG triggers `retrain` on any alarm. The retrain only proposes: nothing changes in
   production until a pull request changes the pin.

## Promoting a model

1. `python -m leadflow.cli retrain --date <day> --register --alias challenger` trains, gates and
   registers the challenger; the report lands in `promotion_<day>.json`.
2. `python -m leadflow.cli export-model --version <N> --out dist` writes `lead_scorer-v<N>.zip`;
   publish it: `gh release create model-v<N> dist/lead_scorer-v<N>.zip`.
3. Open a pull request that changes `deploy/champion.yaml` (version, data hash, asset URL). The `promote`
   workflow scores the current and the proposed model on a fresh pilot world, comments the gate's report
   and fails the check when the gate fails.
4. Merging the pull request runs `deploy`: registry rebuilt from the pin, image built with the model,
   rollout on the cluster, smoke test and load test (`deploy_report.json`).

## Rollback

Revert the pin's pull request (`git revert <merge commit>`). `deploy` rebuilds the image with the previous
release asset and rolls it out; the Deployment's rolling update keeps the old pods serving until the new
ones pass the readiness probe. The release assets are never deleted, so every past champion stays
deployable.

## Health checks

- `GET /health` returns 503 until a model is loaded; the readiness probe holds traffic until then.
- `GET /version` names the model version, data hash, last training snapshot and deployment date.
- `bash scripts/smoke.sh <url>` checks 20 scores, warnings on odd inputs and the version.

## Known limits

- Labels are final 90 days after the scoring week; the gate and the label monitors work on that delay.
- The service scores what it is sent; leads with no account match get an account score equal to their
  own score unless an account book (`LEADS_ACCOUNT_BOOK`) is mounted.

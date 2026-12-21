# Runbook

Operating the lead scorer. Commands assume the project environment (`uv sync`) and `LEADS_DATA`.

## Schedule

| What | When | Where | Output |
|---|---|---|---|
| Daily scoring and CRM write-back | 06:00 every day | `daily_scoring` DAG, or the `daily-scoring` CronJob | `scores_<day>.parquet`, `queue_<day>.csv` |
| Weekly monitors | Mondays 07:00 | `weekly_monitoring` DAG | `monitor_<day>.json` |
| Retrain and promotion gate | when the weekly report asks for it (an M4 alarm); no calendar by default (`LEADS_RETRAIN_SCHEDULE` sets one) | `retrain` DAG | `promotion_<day>.json` |

The same steps by hand:

```bash
python -m leadflow.cli daily --date 2024-03-04 --crm-url https://crm.example/
python -m leadflow.cli weekly-monitor --date 2024-03-04
python -m leadflow.cli retrain --date 2024-07-01
```

## When a monitor alarms

1. Read `monitor_<day>.json`: which monitor, which feature or segment, the statistic and its threshold.
   The weekly command runs M1 to M4; M5 and M6 need label windows and run in the monitoring study.
2. **Data quality or volume (M3), input profile (M1):** check the upstream exports first (a missing web
   export, a changed form field, a new lead source). A pipeline fault is fixed upstream, not by retraining.
3. **Score distribution (M2) or expected precision (M4) without an input cause:** compare the week's queue
   with the previous weeks by segment. A real change in who engages is a reason to retrain; a single odd
   week is not.
4. **Partial labels (M5) and matured labels (M6), a quarter later:** a rise in the miss rate of the top of
   the queue or a fall in observed over expected, with stable inputs, is the signature of a change in
   conversion (a budget freeze). In the monitoring study neither saw the February 2025 freeze in most
   worlds: at that sample size M5 had no room to ring, and M6 needs months of matured labels.
5. The weekly report asks for a retrain on an M4 alarm (`leadflow.tasks.RETRAIN_ON`, the label-free half
   of the study's best policy on average, which was within noise of never retraining), and the weekly
   DAG then triggers `retrain`. The retrain only proposes: nothing changes in production until a pull
   request changes the pin.
6. The daily queue marks each row's arm: `call`, `holdout` (do not call) or `explore`. The queue keeps no
   memory between runs, so the simulator's 13-week cool-down after a call and 26-week lock of a holdout
   account need a CRM field in a real deployment.

## Promoting a model

1. `python -m leadflow.cli retrain --date <day> --register --alias challenger` trains, gates and
   registers the challenger; the report lands in `promotion_<day>.json`.
2. `python -m leadflow.cli export-model --version <N> --out dist` writes `lead_scorer-v<N>.zip`;
   publish it: `gh release create model-v<N> dist/lead_scorer-v<N>.zip`.
3. Open a pull request that changes `deploy/champion.yaml` (version, data hash, asset URL, and the zip's
   SHA-256 from `sha256sum dist/lead_scorer-v<N>.zip`). The `promote` workflow scores the current and the
   proposed model on a fresh pilot world, comments the gate's report and fails the check when the gate
   fails. To gate a model without a pull request, run `promote` by hand: it scores the same way against
   the champion pinned on the dispatched branch and writes the report to the job summary.

   ```bash
   gh workflow run promote.yml -f model_version=<N> -f data_hash=<hash> -f asset_url=<url> -f asset_sha256=<sha256>
   ```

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

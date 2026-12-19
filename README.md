# Who Should Sales Call This Week?

**The company data in this repository are synthetic.** The firm-size distribution (U.S. Census Bureau, Statistics of U.S. Businesses 2022), the U.S. federal calendar and the GA4, Salesforce and Marketo schemas are real; the UCI Bank Marketing data are real. No number here describes a real company.

Lead and account scoring from model to incremental pipeline, in production and monitored. A B2B SaaS seller has a sales team that can call 300 accounts a week out of about 30,000. The repository builds the funnel that seller would have (web analytics, marketing automation, CRM), scores leads and accounts, routes calls under that capacity, keeps a randomized holdout, retrains on its own outcomes and monitors a model whose labels arrive months late. Because the world is simulated, the effect of a call on every account is known, so each choice is measured in incremental pipeline against the truth.

## Three questions

1. **Prediction.** Which leads and accounts will open an opportunity in the next 90 days, and with what value?
2. **Cause.** On which of them does a sales call change the outcome? The highest score is not, by itself, where a call pays most.
3. **Operation.** With the model in production and the label arriving months later, how do you know it broke, and when do you retrain?

## Results in one screen

- **The points rule leaves $23.10M of ARR on the table** over eight quarters against calling by true uplift, the best rule when every account's effect is known (20 simulated worlds).
- **Propensity and uplift call different accounts.** The true top lists overlap 10.3%; calling by true uplift beats calling by true propensity by $1.11M (SE $535K). Learned from data, neither beats the points rule.
- **The feedback loop.** An uplift rule that retrains on its own calls ranks below random, and exploration does not fix it: 10% exploration costs $45K over eight quarters and ends at a Qini of -0.102, against -0.091 with none.
- **Monitoring.** No monitor saw the February 2025 budget freeze (conversion falls, inputs unchanged) in more than 3% of 100 worlds. The prediction that the sequential risk monitor would catch it failed. The input drift monitor rang on a benign tracking change in 100% of worlds.
- **Retraining.** No policy beats never retraining beyond Monte Carlo noise: the best on average, R3, adds $4K (SE $26K).
- **Real drift.** On Bank Marketing, random splits give an AUC of 0.803; a split in time gives 0.557.
- **In production, in CI.** The scorer runs on Kubernetes (kind) with 2 replicas: p95 361 ms at concurrency 8, 0 errors in 954 requests.

## What is real and what is simulated

| | Source |
|---|---|
| Firm counts by sector and size | SUSB 2022, U.S. Census Bureau (public domain) |
| Calendar: federal holidays, quarter ends, fiscal year ends | real |
| Raw table schemas | GA4 BigQuery export, Salesforce standard objects, Marketo activity types (public documentation; schema real, records simulated) |
| Bank Marketing | UCI, Moro et al. 2014, CC BY 4.0: 41,188 telemarketing contacts of a Portuguese bank, 2008 to 2010 |
| The company, accounts, contacts, visits, campaigns, sales team and deals | simulated, every rate an assumption listed in [ASSUMPTIONS.md](ASSUMPTIONS.md) |

The generator and its estimands were frozen under the git tag `world-v1` before any estimator touched them. Hidden state (account fit, latent intent, response type, potential outcomes, true probabilities, consent flags, the true lead-to-account key) never reaches an estimator: estimators read the observed tables or the warehouse marts only, and a test fails if a hidden column leaks into the app data.

## The system

```
GA4 / MAP / CRM raw tables (Parquet)
        |  dbt-duckdb: staging, marts, tests
        v
as-of features (one SQL path for training and serving)
        |                                   \
   training, promotion gate              FastAPI /score  (Docker image, Kubernetes on kind in CI)
        |  MLflow registry                   |
   GitHub Release asset  <--  deploy/champion.yaml pin
        |
   weekly queue: score -> route under capacity -> holdout -> CRM write-back
        |
   label-free monitors weekly, label monitors as labels mature, retrain policy
```

Orchestration is a set of plain task functions behind `leadflow.cli`; the Airflow DAGs (`orchestration/airflow/`) and the Kubeflow pipeline (`orchestration/kfp/`) are thin wrappers over the same functions.

### What ran where

| Piece | Where it ran | Evidence |
|---|---|---|
| Lint (ruff), types (mypy), unit and integration tests | GitHub Actions, every push (`ci`) | `.github/workflows/ci.yml` |
| dbt build and source freshness on a pilot world; legacy against randomized uplift data on four pilot worlds | GitHub Actions (`ci`, slow steps) | same workflow |
| Airflow 2.10: `airflow dags test` on each DAG | GitHub Actions (`orchestration` job) | same workflow |
| Kubeflow pipeline | **compiled, not executed**: compiled to YAML in CI; no Kubeflow cluster ran it | same workflow |
| Docker image; Kubernetes on kind with 2 replicas and an autoscaler; smoke and load test | GitHub Actions ([`deploy` run](https://github.com/rhozon/b2b-lead-scoring-mlops/actions/runs/50428135511)) | smoke test: 20 leads scored, 6 with warnings; load test: 954 requests in 30 s at concurrency 8 through `kubectl port-forward`, 0 errors, p50 250 ms, p95 361 ms, p99 437 ms; image `sha256:2e04cb7cf266`; report in `results/ci_deploy.json` |
| Promotion gate | GitHub Actions (`promote`), on a pull request | test pull request [#1](https://github.com/rhozon/b2b-lead-scoring-mlops/pull/1): the gate compared challenger v2 with champion v1 on CI's pilot world, rejected v2 and failed its check |
| Training, MLflow registry, model release | laptop; the model zip is the GitHub Release asset `model-v1`, pinned in `deploy/champion.yaml` | [release model-v1](https://github.com/rhozon/b2b-lead-scoring-mlops/releases/tag/model-v1) |
| Simulation studies | laptop | times under Reproduce |

## Methods and results

### Funnel and matching

Leads reach the CRM with an e-mail and a company field, not an account key. Matching on e-mail domain and company name recovers the true lead-to-account key with precision 100.0% and recall 97.6%; 2.4% of leads stay unmatched (personal e-mail domains, unknown firms). Unmatched leads are kept and scored on lead-level features, never dropped.

### Lead scoring

Four scores, all fitted with what was known on 2024-01-01 and judged against the true no-call chance of an opportunity within 90 days (lift at K over the weekly queue, full world, 400,848 training rows):

| Score | What it is | AUC vs truth | Lift at K vs truth | Calibration slope (observed) |
|---|---|---|---|---|
| S0 | the marketing automation points rule in use | 0.567 | 4.49 | |
| S1 | points table fitted to data (splines) | 0.621 | 3.52 | 1.30 |
| S2, naive labels | LightGBM, open windows counted as negatives | 0.602 | 4.45 | 0.44 |
| S2 | LightGBM on censored labels (the deployed model) | 0.625 | 4.86 | 1.00 |
| S3 | discrete-time hazard | 0.627 | 5.56 | 1.11 |

- **Delayed labels.** On the label cut, naive labels put the positive rate at 6.1%, against 7.5% once every window has matured. Training on them gives a model that ranks about as well and is badly calibrated (slope 0.44); treating open windows as censored fixes the calibration (slope 1.00).
- **A label leak found and fixed.** The first version of the lead labels dropped every snapshot of a lead with no matched account unless the lead converted later, which selects those leads on the outcome. Unmatched leads then showed a label rate four times the matched ones and some scored 1.0. After the fix (a test reproduces it) the S2 calibration slope went from 0.27 to 1.00 and its lift at K from 3.23 to 4.86 (the run before the fix is kept in `results/scoring_before_label_fix.json`); the table shows the fixed run.
- **Account score.** Accounts are ranked by their best lead's score: AUC 0.620, lift at K 4.29.
- **Value.** A two-part value model (chance of a win times deal size, from firm size and sector) sets deal size (size elasticity 0.46) but cannot rank expected ARR (Spearman 0.001 against the truth): in this world the chance of winning, not firm size, sets the order. Expected value is the score's chance times the deal size, never the value model alone.

### Routing: propensity against uplift

The truth first: with every account's true effect known, calling the top 300 accounts a week by true uplift for eight quarters adds $33.41M of ARR won within 180 days, against $32.29M by true propensity (difference $1.11M, Monte Carlo SE $535K, 20 worlds). The legacy points rule adds $10.31M and random calling $3.52M: the points rule leaves $23.10M on the table against the best rule.

Then what can be learned from the data (pilot worlds, eight production quarters, 20 worlds, incremental ARR of the accounts called):

| Rule | True incremental ARR | Holdout estimate |
|---|---|---|
| points (legacy) | $1.92M (SE $46K) | $1.92M (SE $254K) |
| propensity (S2) | $1.86M (SE $47K) | $1.87M (SE $215K) |
| uplift (T-learner) | $1.83M (SE $48K) | $1.91M (SE $196K) |
| value-weighted uplift | $1.94M (SE $45K) | $2.05M (SE $172K) |
| random | $822K (SE $22K) | $561K (SE $174K) |

The learned rules do not beat the points rule here. The learned propensity and uplift lists overlap by 8.6% (the true lists, chance of a win if called against ARR uplift, by 10.3%), so the two rules do call different accounts; the uplift models are not good enough to turn that into more ARR. Calling raises the chance of an opportunity by a factor of 3.90 but expected ARR by only 0.84: optimizing for opportunities created would overstate what calls are worth. And 33.7% of the accounts left off a week's list are called in a later week, inside their 180-day outcome window, so "not called this week" is a weak control.

The app's Routing tab reads a separate grid at the `mc` scale (2,000 accounts, 10 to 40 calls a week, exploration from 0 to 20%, 20 worlds, three rules). It tells the same story: the points rule has the highest true incremental ARR in 18 of 20 cells, uplift in 2 and propensity in 0. At 20 calls a week with 5% exploration, points adds $632K, uplift $601K and propensity $540K. The holdout estimates are much noisier than the truth they estimate: their Monte Carlo SE is about 5.1 times the truth's.

**Uplift learners.** Qini against the true ARR uplift, trained on randomized top-list data and on the legacy (non-random) data:

| Learner | Randomized | Observational |
|---|---|---|
| T-learner | 0.137 | 0.079 |
| X-learner | 0.204 | 0.042 |
| DR-learner | 0.150 | 0.147 |
| causal forest | 0.265 | 0.256 |

**Causal forest parity (failed).** The check fitted R's grf and Python's econml (CausalForestDML) on the same randomized data and required a correlation above 0.9 between their effect estimates. It failed: 0.56 for ARR and 0.89 for opportunities. Each package refitted with another seed agrees with itself at 0.995 and 0.999 (grf, 2,000 trees) and at 0.870 and 0.895 (econml, the configured 400 trees). A labeled diagnostic refitted econml with 2,000 trees: its agreement with itself rose to 0.92 and 0.92, while its agreement with grf stayed at 0.31 and 0.88. So the miss is not econml's Monte Carlo noise: on these data (97.8% of ARR outcomes are zero, 474 controls) the two forests rank accounts differently, mostly for ARR, while agreeing on the average effect on opportunities. The criterion is unchanged and the check is reported as failed.

### The feedback loop

The uplift rule retrains every quarter on the outcomes of the accounts it chose. Exploration (a share of capacity called at random among all eligible accounts) is the textbook remedy:

| Exploration share | True incremental ARR, 8 quarters | Cost against no exploration | Qini in the 8th quarter |
|---|---|---|---|
| 0% | $1.86M | $0 | -0.091 |
| 5% | $1.84M | $20K | -0.083 |
| 10% | $1.83M | $45K | -0.102 |
| 20% | $1.82M | $102K | -0.093 |

Exploration cost money and did not fix the learning: the Qini stays below random at every share. A diagnostic declared before it ran tested one explanation: the rule learns from called accounts against every other eligible account, and many of those controls are called in later weeks, inside their outcome window. Using only the holdout as controls (drawn at random from the list and locked out of calls for 26 weeks) raised the 8th-quarter Qini by 0.070 (SE 0.022) at 10% exploration, which supports the hypothesis, but the rule stays below random (-0.032). The holdout comes only from inside the list, so effects on explored accounts outside it are extrapolated.

### Monitoring a model whose labels arrive late

The deployed score (S2) runs from January 2024 to December 2025 under six monitors, in 100 simulated worlds at the `mc` scale (2,000 accounts; the run took 8.1 hours on 4 workers). Each world carries one drift and has a twin without it; a monitor detects the drift when it rings in the drift world and not in the twin. The monitor settings were fixed on worlds without drift, before any drift result was read.

| Monitor | Labels | What it watches |
|---|---|---|
| M1 | none | input drift: PSI and a chi-square test per feature, Benjamini-Hochberg across features |
| M2 | none | drift of the score: PSI and a Kolmogorov-Smirnov test |
| M3 | none | data quality: schema, missing share, new categories, volume, freshness |
| M4 | none | expected precision of the top of the queue from the model's own probabilities (Kivimäki et al. 2025) |
| M5 | 30-day partial label (opportunity created) | confidence sequence on the miss rate of the top of the queue, valid over all looks (Podkopaev and Ramdas 2022) |
| M6 | matured, 90 and 180 days | AUC, and observed over expected by sector |

Share of worlds in which each monitor detected each drift (median delay in days), and false alarms a year in worlds without drift:

| Drift | Kind | M1 | M2 | M3 | M4 | M5 | M6 |
|---|---|---|---|---|---|---|---|
| D1 consent, March 2024 | benign | 100% (80 d) | 80% (332 d) | 100% (38 d) | 85% (80 d) | 0% | 14% (346 d) |
| D2 paid social, July 2024 | harmful | 100% (28 d) | 6% (88 d) | 100% (7 d) | 33% (210 d) | 0% | 20% (196 d) |
| D3 title optional, October 2024 | benign | 10% (440 d) | 37% (265 d) | 100% (27 d) | 34% (230 d) | 0% | 1% (216 d) |
| D4 budget freeze, February 2025 | harmful | 0% | 1% (142 d) | 0% | 2% (104 d) | 0% | 3% (163 d) |
| D5 price, June 2025 | harmful | 0% | 0% | 0% | 0% | 0% | 0% |
| False alarms a year | | 1.89 | 1.25 | 0.42 | 2.06 | 0.00 | 0.24 |

**The prediction, as written before the run:** "M1 rings on the tracking change (D1, benign) and not on the budget freeze (D4, harmful); M5 catches the freeze a few weeks late." The first half held: M1 rang on D1 in 100% of worlds and on D4 in 0%. **The second half failed.** M5 never rang, on the freeze or on any other drift. No monitor saw the freeze in more than 3% of worlds, and no monitor saw the price rise in any world (the D5 row): neither drift changes the inputs, and the labels that would show them are few and late.

**Why M5 stayed silent: a diagnostic run after the result, declared before running** (`scripts/run_m5_diagnostic.py`, the first 10 worlds, the freeze world against its twin with the freeze switched off, the monitors unchanged). Three things kept it silent. First, the label: among accounts entering the top of the queue in the two frozen sectors after the start, the 30-day opportunity label was the same with and without the freeze in all 41 pairs, in 9 worlds (largest difference in any world 0.0 points; rate 16% in both). In this world an opportunity opens on its own, at a rate the freeze cuts, or when a sales call connects, which the freeze leaves alone. Accounts at the top of the queue get called, so their 30-day label hardly depends on the rate the freeze cuts; the freeze lives mostly in the win rate, which an "opportunity created" label cannot see. Second, M5 never tracked either frozen sector on its own: a sector needs 50 entries on each side, and neither had them in any world (0 of 10). Third, dilution: by the end, the two sectors had 4.1 entries after the start against 21.4 before, per world (16% of their stream). In the pooled stream the miss rate stood 2.3 points above the source, against 2.2 points in the twin without the freeze and 14.8 points needed to ring. A stream that forgets old data would not have helped, since the label it reads does not move. The prediction asked M5 to see a drift its label cannot show; it stays failed, and M5 stays as designed. The freeze shows when one knows where to look: the pilot gate's revised check 4 found it in calibration by sector (-0.425, SE 0.066, on larger pilot worlds). That is the measure M6 watches, yet M6 saw it in 3% of worlds with 2,000 accounts.

The label-free monitors ring on changes that do not hurt the model: M3 caught both benign drifts (100% and 100% of worlds), and M1 the tracking change (100%). On the harmful drift that does reach the inputs, the paid social source (D2), M3 rang after a median 7 days and M1 after 28.

**Retraining policies**, valued by the true ARR uplift of the accounts that each policy's model in force would queue each week, 2024 to 2025 (here the queue does not change the world; that question belongs to the loop above):

| Policy | When it retrains | Retrains | True incremental ARR | Against never retraining |
|---|---|---|---|---|
| R0 | never | 0.0 | $957K (SE $42K) | |
| R1 | every quarter | 8.0 | $919K (SE $36K) | -$38K (SE $35K) |
| R2 | on an M1 or M3 alarm | 19.9 | $935K (SE $37K) | -$21K (SE $36K) |
| R3 | on an M4 or M5 alarm | 1.6 | $961K (SE $43K) | $4K (SE $26K) |
| R4 | a quarterly challenger in shadow, promoted when it beats the champion on matured labels | 0.0 | $957K (SE $42K) | $0 (SE $0) |

No policy beats never retraining beyond Monte Carlo noise. R4's challenger was never promoted, so R4 is R0. Retraining every quarter (R1) or on every input alarm (R2) comes out below never retraining, within about one SE.

### Real drift: Bank Marketing

41,188 telemarketing contacts of a Portuguese bank, May 2008 to November 2010 (Moro, Cortez and Rita 2014). Call duration is dropped: it is known only after the call. The bank never contacted at random, so the effect of a call is not identified and no uplift is estimated here; the data serve the monitoring question.

- **Random splits hide drift.** A LightGBM model trained on the first 70% of contacts in time and tested on the rest has an AUC of 0.557; on random splits of the same data, 0.803 (sd 0.006 over 20 splits). The positive rate went from 5.6% in the training months to 24.5% in the test months, through the 2008 to 2009 crisis.
- **The monitors on real drift.** Deploying at every month with at least 5,000 earlier contacts gives 24 deployments; calibration broke in 11 of them (observed over expected, with its exact interval, wholly outside 0.75 to 1.33).

| Monitor | Rang before the break | Same month | After | Never |
|---|---|---|---|---|
| M1 input drift | 4 | 6 | 1 | 0 |
| M2 score drift | 3 | 3 | 3 | 2 |
| M3 data quality | 3 | 7 | 1 | 0 |
| M4 expected precision | 0 | 0 | 0 | 11 |
| M5 partial labels | 0 | 0 | 0 | 11 |
| M6 matured labels | 1 | 0 | 9 | 1 |

Here the inputs moved with the outcome (interest rates and employment are features), so the input and quality monitors rang at or before the break in most deployments. The label-based monitors were late or silent: M6 mostly rang after the break (median -2.5 months of warning; negative means after), and M4 and M5 never rang.

## The pilot gate, as written, and what missed

Before the full runs, five predictions were written down with pass criteria and run on pilot worlds (seed 32). Two missed.

| Check | Prediction | Result |
|---|---|---|
| 1 | S2 beats the points rule on lift at K | passed (difference 0.187, SE 0.013) |
| 2 | true top K by propensity and by uplift overlap under 50% | passed (23.9%) |
| 3 | the uplift rule's Qini falls from Q1 to Q4 of 2024 as the loop feeds on itself | **missed**: Q4 minus Q1 was 0.030 (SE 0.023); the Qini did not fall, it started below random (-0.060 in Q1) |
| 4 | the February 2025 budget freeze lowers the pooled AUC by at least 0.05 while input drift stays low | **missed**: the pooled AUC rose 0.011 (SE 0.005), from 0.632 to 0.643 |
| 5 | calling raises the chance of an opportunity more than expected ARR | passed (4.01 against 0.76) |

Why each check changed (decided after seeing the misses; the revised checks are not the design's own):

- **Check 3.** The first rule learns from confounded 2022 to 2023 data and the ARR label takes 180 days to mature, so there was no good start to fall from. The prediction is reported, not gated, and was replaced by an exploration check: Qini with 10% exploration minus Qini with none, 8th quarter, above zero by more than 2 SE. That check also failed (-0.011, SE 0.011), which led to the diagnostic above.
- **Check 4.** The frozen sectors are about a tenth of the accounts, so a pooled metric barely moves. The metric became calibration by segment: the change in log observed over expected in the frozen sectors minus the other sectors. Because it was chosen after the first run, it ran on worlds of a new seed (33): -0.425 (SE 0.066), input drift 0.012, passed.

Nothing in the world was tuned after the misses.

## The planted truth

Revealed here, after the results:

- **Drifts, on known dates.** D1 2024-03-01, 30% of web sessions stop being exported (consent; benign). D2 2024-07-01, a paid social program brings a new low-intent lead source (harmful). D3 2024-10-01, job title becomes optional and 25% of new leads have none (benign). D4 2025-02-01, budget freeze in NAICS 52 and 44-45: conversion drops, inputs unchanged (harmful). D5 2025-06-01, deal value rises 15% (harmful for value estimates).
- **Response types.** Every eligible account-week is a sure thing, a persuadable, a lost cause or a sleeping dog (a call lowers its chance); the shares are pinned in `configs/world.yaml`.
- **Why propensity and uplift differ.** Sure things have high intent, so they get the highest scores, and a call changes little for them; persuadables have medium intent and a good fit, and a call raises their chance a lot.

## Limits

- The world is one plausible B2B SaaS seller; every rate is an assumption. The claims are about which method recovers the truth in this world, not about any company's conversion rates.
- Learned uplift rules lose to the points rule here; a world with a stronger, more learnable effect could reverse that.
- The monitoring study runs at the `mc` scale (2,000 accounts), where the per-sector test has little power.
- Bank Marketing has no random contact, so no uplift is estimated on it.
- The monitoring Monte Carlo ran 100 worlds instead of the 200 planned, to fit a laptop; every share and difference carries its Monte Carlo SE in `results/monitoring.json`.
- M5 is reported as designed and run (a stream cumulative since deployment), not changed after its prediction failed. Its diagnostic ran after the result, on 10 of the 100 worlds, and its mechanism holds for this world and this label, not for every freeze.
- The control-set diagnostic draws controls only from the list's holdout, so effects on explored accounts outside the list are extrapolated.
- A promotion gate that compares two models on one world is fragile: the same challenger passed the gate on the laptop's full world and failed it on CI's pilot world. A gate needs a margin, or several worlds or weeks.
- Kubeflow was compiled, not executed; Kubernetes ran on kind inside CI, not on a cloud cluster.

## Reproduce

Python 3.12 with `uv sync`; generated data go to `LEADS_DATA` (default `~/data/b2b-leads`).

| Step | Command | Time on a laptop |
|---|---|---|
| World | `python -m scripts.world --scale full --seed 32` | 1 min |
| Truth | `python -m scripts.truth --scale full --reps 20` | 51 min |
| Warehouse | `dbt build --project-dir warehouse --profiles-dir warehouse` | under 1 min |
| Scoring | `python -m scripts.run_scoring` | 6 min |
| Uplift | `python -m scripts.run_uplift` | 26 min |
| Loop | `python -m scripts.run_loop` | 13 min |
| Control-set diagnostic | `python -m scripts.run_loop --controls holdout --explore 0.05 0.10 0.20 --out results/loop_controls_holdout.json` | 7 min |
| Monitoring | `python -m scripts.run_monitoring_mc --reps 100` | 486 min |
| M5 diagnostic | `python -m scripts.run_m5_diagnostic --reps 10` | 2 min |
| Bank Marketing | `python -m scripts.run_bank` | 6 min |
| Routing grid | `python -m scripts.run_routing_grid` | 86 min |
| App data | `python -m scripts.export_app` | a few min |
| Page numbers | `python -m scripts.numbers` | seconds |

dbt runs on one thread: a Python model imports numpy inside a dbt worker thread, and numpy's loader briefly sets and removes an environment variable that another thread may be reading.

Every number in this README is filled from `results/` by `scripts/numbers.py`; none is typed by hand.

## Cloud mapping

The laptop and CI stand in for a cloud stack: see [docs/cloud_mapping.md](docs/cloud_mapping.md). The model card is in [docs/model_card.md](docs/model_card.md), the data sheet in [docs/datasheet.md](docs/datasheet.md), the runbook in [docs/runbook.md](docs/runbook.md) and the literature check in [docs/literature.md](docs/literature.md).

## Tests

152 tests (`pytest -m "not slow"` and `pytest -m slow`), plus JavaScript checks of the app.

## License

MIT, Rodrigo Hermont Ozon. Bank Marketing data: CC BY 4.0 (Moro, Cortez and Rita 2014). SUSB: public domain.

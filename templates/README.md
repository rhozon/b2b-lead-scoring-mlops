# Who Should Sales Call This Week?

**The company data in this repository are synthetic.** The firm-size distribution (U.S. Census Bureau, Statistics of U.S. Businesses 2022), the U.S. federal calendar and the GA4, Salesforce and Marketo schemas are real; the UCI Bank Marketing data are real. No number here describes a real company.

Lead and account scoring from model to incremental pipeline, in production and monitored. A B2B SaaS seller has a sales team that can call {{k_full}} accounts a week out of about 30,000. The repository builds the funnel that seller would have (web analytics, marketing automation, CRM), scores leads and accounts, routes calls under that capacity, keeps a randomized holdout, retrains on its own outcomes and monitors a model whose labels arrive months late. Because the world is simulated, the effect of a call on every account is known, so each choice is measured in incremental pipeline against the truth.

## Three questions

1. **Prediction.** Which leads and accounts will open an opportunity in the next 90 days, and with what value?
2. **Cause.** On which of them does a sales call change the outcome? The highest score is not, by itself, where a call pays most.
3. **Operation.** With the model in production and the label arriving months later, how do you know it broke, and when do you retrain?

## Results in one screen

- **The legacy rule (the points queue plus the reps' own picks) leaves {{truth_legacy_loss}} of ARR on the table** over eight quarters against calling by true uplift, the best rule when every account's effect is known ({{truth_reps}} simulated worlds).
- **Propensity and uplift call different accounts.** The true top lists overlap {{overlap_true}}; calling by true uplift beats calling by true propensity by {{truth_uplift_minus_propensity}} (SE {{truth_uplift_minus_propensity_mcse}}). Learned from data, neither beats the points rule.
- **The feedback loop.** An uplift rule that retrains on its own calls ranks below random, partly because it learns against controls that are called later, and exploration does not fix it: 10% exploration costs {{loop_explore_cost_10}} over eight quarters and ends at a Qini of {{loop_qini_last_10}}, against {{loop_qini_last_0}} with none.
- **Monitoring.** No monitor saw the February 2025 budget freeze (conversion falls, inputs unchanged) in more than {{det_d4_max}} of {{mon_reps}} worlds. The prediction that the sequential risk monitor would catch it failed: at the size of these worlds it had no room to ring. The input drift monitor rang on a benign tracking change in {{det_d1_m1}} of worlds.
- **Retraining.** No policy beats never retraining beyond Monte Carlo noise: the best on average, {{pol_best}}, adds {{pol_best_minus_r0}} (SE {{pol_best_minus_r0_mcse}}).
- **Real drift.** On Bank Marketing, random splits give an AUC of {{bank_auc_shuffled}}; a split in time gives {{bank_auc_temporal}}.
- **In production, in CI.** The scorer runs on Kubernetes (kind) with {{ci_replicas}} replicas: p95 {{ci_p95}} ms at concurrency {{ci_concurrency}}, {{ci_errors}} errors in {{ci_requests}} requests.

## What is real and what is simulated

| | Source |
|---|---|
| Firm counts by sector and size | SUSB 2022, U.S. Census Bureau (public domain) |
| Calendar: federal holidays, quarter ends, fiscal year ends | real |
| Raw table schemas | GA4 BigQuery export, Salesforce standard objects, Marketo activity types (public documentation; schema real, records simulated) |
| Bank Marketing | UCI, Moro et al. 2014, CC BY 4.0: 41,188 telemarketing contacts of a Portuguese bank, 2008 to 2010 |
| The company, accounts, contacts, visits, campaigns, sales team and deals | simulated, every rate an assumption listed in [ASSUMPTIONS.md](ASSUMPTIONS.md) |

The generator and its estimands were frozen under the git tag `world-v1` after the pilot gate, which ran first on the same engine, and before the full studies. Hidden state (account fit, latent intent, response type, potential outcomes, true probabilities, consent flags) never reaches an estimator: estimators read the observed tables or the warehouse marts only. The lead scorer, the monitors and the API also go through lead-to-account matching; the account-level studies (pilot gate, uplift, loop, routing grid) take the simulator's account key and job roles instead, a shortcut that matters only for the leads matching misses. The app shows the truth only under keys labeled as truth, and a test fails if a hidden column leaks into its data.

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
   daily queue: score -> top list under capacity, holdout and exploration drawn -> CRM write-back
        |
   weekly label-free monitors (M1 to M4) -> retrain on an M4 alarm
   label monitors (M5, M6): in the monitoring study
```

Orchestration is a set of plain task functions behind `leadflow.cli`; the Airflow DAGs (`orchestration/airflow/`) and the Kubeflow pipeline (`orchestration/kfp/`) are thin wrappers over the same functions.

### What ran where

| Piece | Where it ran | Evidence |
|---|---|---|
| Lint (ruff), types (mypy), unit and integration tests | GitHub Actions, every push (`ci`) | `.github/workflows/ci.yml` |
| dbt build and source freshness on a pilot world; legacy against randomized uplift data on four pilot worlds | GitHub Actions (`ci`, slow steps) | same workflow |
| Airflow 2.10: `airflow dags test` on each DAG | GitHub Actions (`orchestration` job) | same workflow |
| Kubeflow pipeline, on Kubeflow Pipelines 2.18.3 | GitHub Actions (`kubeflow`), on a kind cluster, with a tiny world baked into the image | [`kubeflow` run](https://github.com/rhozon/b2b-lead-scoring-mlops/actions/runs/52139117828): two runs succeeded. In a week with no alarm the monitors and the daily scoring ran and the retrain was skipped; with the retrain asked by hand (`force_retrain`) it ran too, and the gate rejected its challenger (calibration slope 1.46, outside 0.8 to 1.2). No monitor asked for a retrain in either week; no CRM write-back. Report in `results/ci_kfp.json` |
| Docker image; Kubernetes on kind with {{ci_replicas}} replicas and an autoscaler; smoke and load test | GitHub Actions ([`deploy` run]({{ci_run}})) | smoke test: {{ci_smoke_scored}} leads scored, {{ci_smoke_warnings}} with warnings; load test: {{ci_requests}} requests in {{ci_duration}} at concurrency {{ci_concurrency}} through `kubectl port-forward`, {{ci_errors}} errors, p50 {{ci_p50}} ms, p95 {{ci_p95}} ms, p99 {{ci_p99}} ms; image `sha256:{{ci_image}}`; report in `results/ci_deploy.json` |
| Promotion gate | GitHub Actions (`promote`), run by hand | [`promote` run](https://github.com/rhozon/b2b-lead-scoring-mlops/actions/runs/50854859025): a manual run of the gate compared challenger v2 with champion v1 on CI's pilot world, rejected v2 and failed its check; report in `results/ci_promotion.json`. On a pull request that changes `deploy/champion.yaml` the same gate comments its report |
| Training, MLflow registry, model release | laptop; the model zip is the GitHub Release asset `model-v1`, pinned in `deploy/champion.yaml` | [release model-v1](https://github.com/rhozon/b2b-lead-scoring-mlops/releases/tag/model-v1) |
| Simulation studies | laptop | times under Reproduce |

## Methods and results

### Funnel and matching

Leads reach the CRM with an e-mail and a company field, not an account key. Matching on e-mail domain and company name recovers the true lead-to-account key with precision {{match_precision}} and recall {{match_recall}}; {{match_unmatched_share}} of leads stay unmatched (personal e-mail domains, unknown firms). Unmatched leads are kept and scored on lead-level features; the account queue and the monitors, which work by account, leave them out.

### Lead scoring

Four scores, all fitted with what was known on 2024-01-01 and judged against the true no-call chance of an opportunity within 90 days (lift at K over the weekly queue, full world, {{train_rows_scoring}} training rows):

| Score | What it is | AUC vs truth | Lift at K vs truth | Calibration slope (observed) |
|---|---|---|---|---|
| S0 | the marketing automation points rule in use | {{s0_auc_truth}} | {{s0_lift_truth}} | |
| S1 | points table fitted to data (splines) | {{s1_auc_truth}} | {{s1_lift_truth}} | {{s1_slope_obs}} |
| S2, naive labels | LightGBM, open windows counted as negatives | {{s2_naive_auc_truth}} | {{s2_naive_lift_truth}} | {{s2_naive_slope_obs}} |
| S2 | LightGBM on censored labels (the deployed model) | {{s2_auc_truth}} | {{s2_lift_truth}} | {{s2_slope_obs}} |
| S3 | discrete-time hazard | {{s3_auc_truth}} | {{s3_lift_truth}} | {{s3_slope_obs}} |

- **Delayed labels.** On the label cut, naive labels put the positive rate at {{naive_rate_at_cut}}, against {{observed_rate_matured}} once every window has matured. Training on them gives a model that ranks about as well and is badly calibrated (slope {{s2_naive_slope_obs}}); treating open windows as censored fixes the calibration (slope {{s2_slope_obs}}).
- **A label leak found and fixed.** The first version of the lead labels dropped every snapshot of a lead with no matched account unless the lead converted later, which selects those leads on the outcome. Unmatched leads then showed a much higher label rate than matched ones, and some scored near certainty. After the fix (a test reproduces it) the S2 calibration slope went from {{s2_slope_obs_before_fix}} to {{s2_slope_obs}} and its lift at K from {{s2_lift_truth_before_fix}} to {{s2_lift_truth}} (the run before the fix is kept in `results/scoring_before_label_fix.json`); the table shows the fixed run.
- **Account score.** Accounts are ranked by their best lead's score: AUC {{account_auc_truth}}, lift at K {{account_lift_truth}}.
- **Value.** A two-part value model (chance of a win times deal size, from firm size and sector) sets deal size (size elasticity {{value_size_elasticity}}) but cannot rank expected ARR (Spearman {{value_spearman}} against the truth): in this world the chance of winning, not firm size, sets the order. Expected value is the score's chance times the deal size, never the value model alone.
- **Segments for marketing.** A Gaussian mixture on firm size, engagement and the marketing points, with the number of segments chosen by BIC between 4 and 6, splits the {{seg_accounts}} accounts known on 2024-01-01 into {{seg_count}} profiles. They serve campaigns, not the sales queue, and no estimator reads them:

| Segment | What sets it apart from the average account | Share of accounts |
|---|---|---|
{{seg_rows}}

### Routing: propensity against uplift

The truth first: with every account's true effect known, calling the top {{k_full}} accounts a week by true uplift for eight quarters adds {{truth_oracle_uplift_arr}} of ARR won within 180 days against making no calls, against {{truth_oracle_propensity_arr}} by true propensity (difference {{truth_uplift_minus_propensity}}, Monte Carlo SE {{truth_uplift_minus_propensity_mcse}}, {{truth_reps}} worlds). The legacy rule (the points queue, from which reps pick with their own judgement, a noisy view of intent the data never record) adds {{truth_legacy_arr}} and random calling {{truth_random_arr}}: the legacy rule leaves {{truth_legacy_loss}} on the table against the best rule.

Then what can be learned from the data (pilot worlds, eight production quarters, {{uplift_reps}} worlds). Two true measures: the sum of the true uplift of the accounts each rule called (each call's own effect, as if no other call happened), and the ARR the rule added against making no calls, the measure of the truth above, which also counts calls that overlap in time:

| Rule | Sum of the true uplift of the accounts called | Realized ARR against no calls | Holdout estimate |
|---|---|---|---|
| points (score only, no rep's pick) | {{rule_points_truth}} (SE {{rule_points_truth_mcse}}) | {{rule_points_realized}} (SE {{rule_points_realized_mcse}}) | {{rule_points_holdout}} (SE {{rule_points_holdout_mcse}}) |
| propensity (S2) | {{rule_propensity_truth}} (SE {{rule_propensity_truth_mcse}}) | {{rule_propensity_realized}} (SE {{rule_propensity_realized_mcse}}) | {{rule_propensity_holdout}} (SE {{rule_propensity_holdout_mcse}}) |
| uplift (T-learner) | {{rule_uplift_truth}} (SE {{rule_uplift_truth_mcse}}) | {{rule_uplift_realized}} (SE {{rule_uplift_realized_mcse}}) | {{rule_uplift_holdout}} (SE {{rule_uplift_holdout_mcse}}) |
| value-weighted uplift | {{rule_value_uplift_truth}} (SE {{rule_value_uplift_truth_mcse}}) | {{rule_value_uplift_realized}} (SE {{rule_value_uplift_realized_mcse}}) | {{rule_value_uplift_holdout}} (SE {{rule_value_uplift_holdout_mcse}}) |
| random | {{rule_random_truth}} (SE {{rule_random_truth_mcse}}) | {{rule_random_realized}} (SE {{rule_random_realized_mcse}}) | {{rule_random_holdout}} (SE {{rule_random_holdout_mcse}}) |

The learned rules do not beat the points rule here. On realized ARR, paired by world, uplift minus points is {{real_uplift_minus_points}} (SE {{real_uplift_minus_points_mcse}}) and value-weighted uplift minus points {{real_value_uplift_minus_points}} (SE {{real_value_uplift_minus_points_mcse}}); on the sum of call effects, value-weighted uplift sits within one SE of points. The learned propensity and uplift lists overlap by {{overlap_learned}} (the true lists, chance of a win if called against ARR uplift, by {{overlap_true}}), so the two rules do call different accounts; the uplift models are not good enough to turn that into more ARR. Calling raises the chance of an opportunity by {{inflation_opp}} but expected ARR by only {{inflation_arr}} (relative increases): optimizing for opportunities created would overstate what calls are worth. And under the random rule that produced the training data, {{spill_outside_called}} of the accounts left off a week's list are called in a later week, inside their 180-day outcome window, so "not called this week" is a weak control.

The app's Routing tab reads a separate grid at the `mc` scale ({{rg_accounts}} accounts, {{rg_k_min}} to {{rg_k_max}} calls a week, exploration from 0 to {{rg_explore_max}}, {{rg_reps}} worlds, three rules). It tells the same story: the points rule has the highest true incremental ARR in {{rg_points_best}} of {{rg_cells}} cells, uplift in {{rg_uplift_best}} and propensity in {{rg_propensity_best}}. At {{rg_base_k}} calls a week with 5% exploration, points adds {{rg_points_truth}}, uplift {{rg_uplift_truth}} and propensity {{rg_propensity_truth}}. The holdout estimates are much noisier than the truth they estimate: their Monte Carlo SE is about {{rg_se_ratio}} times the truth's.

**Uplift learners.** Qini against the true ARR uplift, trained on randomized top-list data and on the legacy (non-random) data:

| Learner | Randomized | Observational |
|---|---|---|
| T-learner | {{qini_randomized_T}} | {{qini_observational_T}} |
| X-learner | {{qini_randomized_X}} | {{qini_observational_X}} |
| DR-learner | {{qini_randomized_DR}} | {{qini_observational_DR}} |
| causal forest (first {{forest_reps}} worlds only, fit time) | {{qini_randomized_causal_forest}} | {{qini_observational_causal_forest}} |

**Causal forest parity (failed).** The check fitted R's grf and Python's econml (CausalForestDML) on the same randomized data and required a correlation above 0.9 between their effect estimates. It failed: {{parity_arr180}} for ARR and {{parity_opp90}} for opportunities. Each package refitted with another seed agrees with itself at {{grf_self_arr180}} and {{grf_self_opp90}} (grf, 2,000 trees) and at {{econml400_self_arr180}} and {{econml400_self_opp90}} (econml, the configured 400 trees). A labeled diagnostic refitted econml with 2,000 trees: its agreement with itself rose to {{econml_self_arr180}} and {{econml_self_opp90}}, while its agreement with grf stayed at {{parity2000_arr180}} and {{parity2000_opp90}}. So the miss is not econml's Monte Carlo noise: on these data ({{share_zero_arr180}} of ARR outcomes are zero, {{parity_controls}} controls) the two forests rank accounts differently, mostly for ARR, while agreeing on the average effect on opportunities. The criterion is unchanged and the check is reported as failed.

### The feedback loop

The uplift rule retrains every quarter on the outcomes of the accounts it chose. Exploration (a share of capacity called at random among all eligible accounts) is the textbook remedy:

| Exploration share | Sum of the true uplift of the accounts called, 8 quarters | Cost against no exploration | Qini in the 8th quarter |
|---|---|---|---|
| 0% | {{loop_inc_arr_0}} | {{loop_explore_cost_0}} | {{loop_qini_last_0}} |
| 5% | {{loop_inc_arr_5}} | {{loop_explore_cost_5}} | {{loop_qini_last_5}} |
| 10% | {{loop_inc_arr_10}} | {{loop_explore_cost_10}} | {{loop_qini_last_10}} |
| 20% | {{loop_inc_arr_20}} | {{loop_explore_cost_20}} | {{loop_qini_last_20}} |

Exploration cost money and did not fix the learning: the Qini stays below random at every share. A diagnostic declared before it ran tested one explanation: the rule learns from called accounts against every other eligible account, and many of those controls are called in later weeks, inside their outcome window. Using only the holdout as controls (drawn at random from the list and locked out of calls for 26 weeks) raised the 8th-quarter Qini by {{diag_minus_all_10}} (SE {{diag_minus_all_10_mcse}}) at 10% exploration, which {{diag_reading}}, but the rule stays below random ({{diag_qini_10}}). The holdout comes only from inside the list, so effects on explored accounts outside it are extrapolated.

### The holdout: what it costs and what it can tell

Under the uplift rule with 5% exploration, the 10% holdout gave up {{loop_holdout_cost_q_5}} of true ARR uplift a quarter, the effect its accounts would have had if called. What that buys depends on the question.

- **Do calls work?** Yes, and the holdout shows it. In the first world of the uplift study, called accounts on the random rule's list opened an opportunity within 90 days {{seq_diff_end}} more often than held-out ones (always-valid interval {{seq_lo_end}} to {{seq_hi_end}}, against a base rate of {{holdout_base_rate}}). The result was read every week, counting the accounts enrolled up to that week, each once its 90-day outcome was known. The always-valid interval (Johari et al. 2022), which may be read at every look without inflating the error, stays above zero from look {{seq_stay_av}} of {{seq_looks}} on; the fixed interval, valid for a single look, from look {{seq_stay_fixed}}. At the last look the always-valid interval is {{seq_width_ratio}} times as wide as the fixed one: that width is the price of looking every week.
- **Which rule is better?** Not within a quarter. The points rule beat the learned uplift rule by {{voi_gap_q}} a quarter in realized ARR (SE {{voi_gap_q_mcse}}), the same order as the holdout's cost, while one quarter's holdout estimate of a rule in one world has a standard error of about {{voi_hold_se_q}}, {{voi_se_over_gap}} times that gap. At this size the holdout does not pay for itself by choosing between rules this close; what it buys quickly is knowing whether calls add anything at all.
- **CUPED** (Deng et al. 2013), with each account's engagement in the 13 weeks before the decision as covariate, cut the variance of the outcome among held-out accounts by only {{cuped_cut}} (SE {{cuped_cut_mcse}}). Engagement before the call says little about whether an opportunity opens in the next 90 days, so CUPED does not shorten the holdout here.

### Monitoring a model whose labels arrive late

The deployed score (S2) runs from January 2024 to December 2025 under six monitors, in {{mon_reps}} simulated worlds at the `mc` scale ({{mon_accounts}} accounts; the run took {{mon_hours}} hours on {{mon_jobs}} workers). Each world carries one drift and has a twin without it; a monitor detects the drift when it rings in the drift world and not in the twin. The monitor settings were fixed on worlds without drift, before any drift result was read.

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
| D1 consent, March 2024 | benign | {{cell_d1_m1}} | {{cell_d1_m2}} | {{cell_d1_m3}} | {{cell_d1_m4}} | {{cell_d1_m5}} | {{cell_d1_m6}} |
| D2 paid social, July 2024 (†) | harmful | {{cell_d2_m1}} | {{cell_d2_m2}} | {{cell_d2_m3}} | {{cell_d2_m4}} | {{cell_d2_m5}} | {{cell_d2_m6}} |
| D3 title optional, October 2024 | benign | {{cell_d3_m1}} | {{cell_d3_m2}} | {{cell_d3_m3}} | {{cell_d3_m4}} | {{cell_d3_m5}} | {{cell_d3_m6}} |
| D4 budget freeze, February 2025 | harmful | {{cell_d4_m1}} | {{cell_d4_m2}} | {{cell_d4_m3}} | {{cell_d4_m4}} | {{cell_d4_m5}} | {{cell_d4_m6}} |
| D5 price, June 2025 | harmful | {{cell_d5_m1}} | {{cell_d5_m2}} | {{cell_d5_m3}} | {{cell_d5_m4}} | {{cell_d5_m5}} | {{cell_d5_m6}} |
| False alarms a year | | {{fa_m1}} | {{fa_m2}} | {{fa_m3}} | {{fa_m4}} | {{fa_m5}} | {{fa_m6}} |

† D2's twin is not an exact copy of its drift world before the start: switching the paid social source off also changes which leads are drawn as duplicates over the whole history, so the D2 world trains its own model on slightly different data. M1 and M3 read the new source directly; the marked M2, M4 and M6 cells may count alarms unrelated to it. The other drift worlds equal their twins before the start, checked frame by frame.

The weekly command (`leadflow.cli weekly-monitor`) runs M1 to M4; M5 and M6 run in the study's code, where each week's label windows are known.

**The prediction, as written before the run:** "M1 rings on the tracking change (D1, benign) and not on the budget freeze (D4, harmful); M5 catches the freeze a few weeks late." The first half held: M1 rang on D1 in {{det_d1_m1}} of worlds and on D4 in {{det_d4_m1}}. **The second half failed.** M5 never rang, on the freeze or on any other drift. No monitor saw the freeze in more than {{det_d4_max}} of worlds, and no monitor saw the price rise in any world (the D5 row): neither drift changes the inputs, and the labels that would show them are few and late.

**Why M5 stayed silent: a diagnostic run after the result, declared before running** (`scripts/run_m5_diagnostic.py`, the first {{m5d_reps}} worlds, the freeze world against its twin with the freeze switched off, the monitors unchanged). At the size of these worlds M5 had no room to ring. A miss rate cannot pass 1, so a stream can rise at most 1 minus its source miss rate above the source. The source miss rate of the top of the queue was {{m5d_src_lo}} to {{m5d_src_hi}}, which leaves {{m5d_head_lo}} to {{m5d_head_hi}}, while ringing needed an excess of {{m5d_needed}} on average in the pooled stream (the sum of the two confidence-sequence radii). In every stream M5 tracked at the end of 2025 the excess needed was larger than the room left ({{m5d_short}} of {{m5d_groups}}, pooled and by sector); in {{m5d_src_alone}} of the {{m5d_reps}} pooled streams the source radius alone, fixed at deployment on nine weeks of entries, was larger. The other drift worlds share that source and have streams of the same size, which fits M5 never ringing on any drift and raising no false alarm. The frozen sectors were never tracked on their own (fewer than {{m5d_min_n}} entries on each side in every world; by the end, {{m5d_after}} entries after the start against {{m5d_before}} before, per world). Whether the freeze moved the 30-day label of the top of the queue, the diagnostic cannot say: the {{m5d_pairs}} pairs of frozen-sector entries after the start held {{m5d_pos}} positive labels, the same in both worlds, too few to tell. The prediction stays failed and M5 stays as designed; a power check on worlds without drift, run before the study, would have shown that it could not ring at this size. The freeze shows when one knows where to look: the pilot gate's revised check 4 found it in calibration by sector ({{check4r_did}}, SE {{check4r_did_mcse}}, on larger pilot worlds). That is the measure M6 watches, yet M6 saw it in {{det_d4_m6}} of worlds with {{mon_accounts}} accounts.

The label-free monitors ring on changes that do not hurt the model: M3 caught both benign drifts ({{det_d1_m3}} and {{det_d3_m3}} of worlds), and M1 the tracking change ({{det_d1_m1}}). On the harmful drift that does reach the inputs, the paid social source (D2), M3 rang after a median {{delay_d2_m3}} days and M1 after {{delay_d2_m1}}.

**Retraining policies**, valued by the true ARR uplift of the accounts that each policy's model in force would queue each week, 2024 to 2025 (here the queue does not change the world; that question belongs to the loop above):

| Policy | When it retrains | Retrains | Sum of the true uplift of the accounts queued | Against never retraining |
|---|---|---|---|---|
| R0 | never | {{pol_R0_retrains}} | {{pol_R0_inc_arr}} (SE {{pol_R0_inc_arr_mcse}}) | |
| R1 | every quarter | {{pol_R1_retrains}} | {{pol_R1_inc_arr}} (SE {{pol_R1_inc_arr_mcse}}) | {{pol_R1_minus_r0}} (SE {{pol_R1_minus_r0_mcse}}) |
| R2 | on an M1 or M3 alarm | {{pol_R2_retrains}} | {{pol_R2_inc_arr}} (SE {{pol_R2_inc_arr_mcse}}) | {{pol_R2_minus_r0}} (SE {{pol_R2_minus_r0_mcse}}) |
| R3 | on an M4 or M5 alarm | {{pol_R3_retrains}} | {{pol_R3_inc_arr}} (SE {{pol_R3_inc_arr_mcse}}) | {{pol_R3_minus_r0}} (SE {{pol_R3_minus_r0_mcse}}) |
| R4 | a quarterly challenger in shadow, promoted when it beats the champion on matured labels | {{pol_R4_retrains}} | {{pol_R4_inc_arr}} (SE {{pol_R4_inc_arr_mcse}}) | {{pol_R4_minus_r0}} (SE {{pol_R4_minus_r0_mcse}}) |

No policy beats never retraining beyond Monte Carlo noise. R4's challenger was never promoted, so R4 is R0. Retraining every quarter (R1) or on every input alarm (R2) comes out below never retraining, within about one SE. The retrain DAG follows the best policy on average, R3: no calendar, and a retrain when the weekly report shows an M4 alarm (M5 needs label windows the weekly command does not have).

### Real drift: Bank Marketing

{{bank_rows}} telemarketing contacts of a Portuguese bank, May 2008 to November 2010 (Moro, Cortez and Rita 2014). Call duration is dropped: it is known only after the call. The bank never contacted at random, so the effect of a call is not identified and no uplift is estimated here; the data serve the monitoring question.

- **Random splits hide drift.** A LightGBM model trained on the first {{bank_train_share}} of contacts in time and tested on the rest has an AUC of {{bank_auc_temporal}}; on random splits of the same data, {{bank_auc_shuffled}} (sd {{bank_auc_shuffled_sd}} over {{bank_shuffle_reps}} splits). The positive rate went from {{bank_train_rate}} in the training months to {{bank_test_rate}} in the test months, through the 2008 to 2009 crisis.
- **The monitors on real drift.** Deploying at every month with at least 5,000 earlier contacts gives {{bank_origins}} deployments; calibration broke in {{bank_broke}} of them (observed over expected, with its exact interval, wholly outside 0.75 to 1.33).

| Monitor | Rang before the break | Same month | After | Never |
|---|---|---|---|---|
| M1 input drift | {{bank_m1_before}} | {{bank_m1_same}} | {{bank_m1_after}} | {{bank_m1_never_rang}} |
| M2 score drift | {{bank_m2_before}} | {{bank_m2_same}} | {{bank_m2_after}} | {{bank_m2_never_rang}} |
| M3 data quality | {{bank_m3_before}} | {{bank_m3_same}} | {{bank_m3_after}} | {{bank_m3_never_rang}} |
| M4 expected precision | {{bank_m4_before}} | {{bank_m4_same}} | {{bank_m4_after}} | {{bank_m4_never_rang}} |
| M5 partial labels | {{bank_m5_before}} | {{bank_m5_same}} | {{bank_m5_after}} | {{bank_m5_never_rang}} |
| M6 matured labels | {{bank_m6_before}} | {{bank_m6_same}} | {{bank_m6_after}} | {{bank_m6_never_rang}} |

Here the inputs moved with the outcome (interest rates and employment are features), so the input and quality monitors rang at or before the break in most deployments. The label-based monitors were late or silent: M6 mostly rang after the break (median {{bank_m6_warning}} months of warning; negative means after), and M4 and M5 never rang.

## The pilot gate, as written, and what missed

Before the full runs, five predictions were written down with pass criteria and run on pilot worlds (seed {{gate_first_seed}}, {{gate_first_reps}} worlds). Two missed.

| Check | Prediction | Result |
|---|---|---|
| 1 | S2 beats the points rule on lift at K | passed (difference {{check1_diff}}, SE {{check1_diff_mcse}}) |
| 2 | true top K by propensity and by uplift overlap under 50% | passed ({{check2_overlap}}) |
| 3 | the uplift rule's Qini falls from Q1 to Q4 of 2024 as the loop feeds on itself | **missed**: Q4 minus Q1 was {{check3_q4_minus_q1}} (SE {{check3_q4_minus_q1_mcse}}); the Qini did not fall, it started below random ({{check3_qini_q1}} in Q1) |
| 4 | the February 2025 budget freeze lowers the pooled AUC by at least 0.05 while input drift stays low | **missed**: the pooled AUC rose {{check4_auc_rise}} (SE {{check4_auc_rise_mcse}}), from {{check4_auc_pre}} to {{check4_auc_post}} |
| 5 | calling raises the chance of an opportunity more than expected ARR | passed ({{check5_rel_opp}} against {{check5_rel_arr}}, relative increases) |

Why each check changed (decided after seeing the misses; the revised checks are not the design's own):

- **Check 3.** The first rule learns from confounded 2022 to 2023 data and the ARR label takes 180 days to mature, so there was no good start to fall from. The prediction is reported, not gated, and was replaced by an exploration check: Qini with 10% exploration minus Qini with none, 8th quarter, above zero by more than 2 SE. That check also failed ({{check3r_diff}}, SE {{check3r_diff_mcse}}), which led to the diagnostic above.
- **Check 4.** The frozen sectors are a small share of the accounts, so a pooled metric barely moves. The metric became calibration by segment: the change in log observed over expected in the frozen sectors minus the other sectors. Because it was chosen after the first run, it ran on worlds of a new seed ({{gate_seed}}, {{gate_reps}} worlds): {{check4r_did}} (SE {{check4r_did_mcse}}), input drift {{check4r_psi}}, passed.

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
- The monitoring Monte Carlo ran {{mon_reps}} worlds instead of the 200 planned, to fit a laptop; every share and difference carries its Monte Carlo SE in `results/monitoring.json`.
- M5 is reported as designed and run (a stream cumulative since deployment), not changed after its prediction failed. A diagnostic run after the result, on {{m5d_reps}} of the {{mon_reps}} worlds, showed that at this size it had no room to ring; how it would do on larger streams is not tested here.
- The daily queue draws the holdout and exploration as the simulator does but keeps no memory between runs: the simulator's 13-week cool-down after a call and 26-week lock of a holdout account need a CRM field in a real deployment.
- The control-set diagnostic draws controls only from the list's holdout, so effects on explored accounts outside the list are extrapolated.
- A promotion gate that compares two models on one world is fragile: the same challenger passed the gate on the laptop's full world and failed it on CI's pilot world. A gate needs a margin, or several worlds or weeks.
- Kubernetes and Kubeflow ran on kind inside CI, not on a cloud cluster. The Kubeflow runs used a tiny world, and their retrain was asked by hand, not by an alarm.

## Reproduce

Python 3.12 with `uv sync`; generated data go to `LEADS_DATA` (default `~/data/b2b-leads`).

| Step | Command | Time on a laptop |
|---|---|---|
| World | `python -m scripts.world --scale full --seed 32` | {{minutes_world}} min |
| Truth | `python -m scripts.truth --scale full --reps 20` | {{minutes_truth}} min |
| Warehouse | `dbt build --project-dir warehouse --profiles-dir warehouse` | under 1 min |
| Scoring | `python -m scripts.run_scoring` | {{minutes_scoring}} min |
| Uplift | `python -m scripts.run_uplift` | {{minutes_uplift}} min |
| Loop | `python -m scripts.run_loop` | {{minutes_loop}} min |
| Control-set diagnostic | `python -m scripts.run_loop --controls holdout --explore 0.05 0.10 0.20 --out results/loop_controls_holdout.json` | {{minutes_diagnostic}} min |
| Monitoring | `python -m scripts.run_monitoring_mc --reps 100` | {{minutes_monitoring}} min |
| M5 diagnostic | `python -m scripts.run_m5_diagnostic --reps 10` | {{minutes_m5d}} min |
| Bank Marketing | `python -m scripts.run_bank` | {{minutes_bank}} min |
| Routing grid | `python -m scripts.run_routing_grid` | {{minutes_routing}} min |
| App data | `python -m scripts.export_app` | a few min |
| Page numbers | `python -m scripts.numbers` | seconds |

dbt runs on one thread: a Python model imports numpy inside a dbt worker thread, and numpy's loader briefly sets and removes an environment variable that another thread may be reading.

Every result in this README is filled from `results/` by `scripts/numbers.py`; the numbers typed in the text are design settings (dates, shares, sizes and thresholds).

## Cloud mapping

The laptop and CI stand in for a cloud stack: see [docs/cloud_mapping.md](docs/cloud_mapping.md). The model card is in [docs/model_card.md](docs/model_card.md), the data sheet in [docs/datasheet.md](docs/datasheet.md), the runbook in [docs/runbook.md](docs/runbook.md) and the literature check in [docs/literature.md](docs/literature.md).

## Tests

{{test_count}} tests (`pytest -m "not slow"` and `pytest -m slow`), plus JavaScript checks of the app.

## License

MIT, Rodrigo Hermont Ozon. Bank Marketing data: CC BY 4.0 (Moro, Cortez and Rita 2014). SUSB: public domain.

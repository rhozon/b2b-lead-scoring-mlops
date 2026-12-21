# Model card: lead scorer (S2)

**The company data the model is trained and evaluated on are synthetic** (see `docs/datasheet.md`).

## What it is

- **Task:** the chance that a lead's account opens an opportunity within 90 days of the scoring week.
- **Model:** LightGBM on lead-level features with isotonic calibration (`leadflow.scoring.fit_s2`).
  The number of trees comes from early stopping on a fifth of the accounts held out; the isotonic map is
  fitted on out-of-fold predictions with folds by account; the final booster is refitted on all rows.
- **Account score:** the highest lead score among the account's leads. The weekly sales queue is the K
  eligible accounts with the highest account scores (K = 300 at full scale).
- **Inputs:** the as-of features of `leadflow.features` (web and marketing activity counts over 4 and 13
  weeks, days since the last touch, lead source, role read from the job title, industry, firm size, lead
  age, the legacy points and the account's recent calls). Training and serving read the same feature code.
- **Packaging:** a `LeadScorer` (model, version, last training snapshot, data hash, monitoring references)
  inside an MLflow pyfunc model. Each released version is a GitHub Release asset; `deploy/champion.yaml`
  pins the one in production.

## Intended use

- Ranking accounts for a capacity-limited weekly call list, with reasons a seller can read.
- Not for pricing, credit, hiring or any decision about a person. Not a measure of what a call causes:
  ranking by the chance of an opportunity is not ranking by what a call adds (the uplift results show
  where the two lists differ).

## Training data

- Monthly lead snapshots of the 640 days before the cut whose 90-day window has ended, labels as known on
  the cut, leads with an open opportunity removed (`leadflow.tasks.training_rows`).
- The champion is trained for deployment on 2024-01-01 on the full world (seed 32). A challenger leaves
  its last 13 weeks out so the promotion gate can score both models on weeks neither was trained on.

## Evaluation

Numbers are in `results/scoring.json` (written by `python -m scripts.run_scoring`): AUC, lift at K and
calibration of S0 (the marketing automation points rule in use), S1 (a points table fitted to data), S2
and S3 (hazard model) on 2024 weeks, the naive against
the censoring-aware label, account-level lift against the true opportunity probabilities, and segment
results. The truth by intervention (`results/truth/`) gives the value of each routing rule.

## Fairness and segments

The promotion gate (`configs/promotion.yaml`) refuses a challenger whose share of the weekly queues in
any firm-size band or region falls below 5% or below the champion's own share, whichever is lower.
Firm size and region are account attributes, not personal ones; no personal attribute is used.

## Monitoring

Weekly label-free monitors against the references stored with the model: input profile (M1), score
distribution (M2), data quality and volume (M3) and account-score chunks with expected precision (M4).
Label-based monitors: the miss rate of the top of the queue on the 30-day partial label, with a
confidence sequence (M5), and AUC and observed over expected by sector on matured labels (M6). The weekly
command (`leadflow.cli weekly-monitor`) runs M1 to M4; M5 and M6 run in the monitoring study, where each
week's label windows are known. The study of which monitor sees which drift, and when, is in
`results/monitoring.json`.

## Limitations

- Synthetic world: rates, drifts and effects are the generator's, chosen to be plausible, not measured.
- Labels arrive 90 days late, so the label-based monitors see a change a quarter after it happens.
- The model's own calls change what it learns from (feedback loop); exploration and the holdout are what
  keep a clean comparison, and their value is measured in `results/loop.json`.
- Unseen categories, missing values and numbers outside their range (a negative age, a flag above 1) are
  scored as missing and reported in `warnings`; they are not imputed from other fields.

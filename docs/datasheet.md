# Datasheet

## Synthetic B2B funnel (the world)

**All company, contact, web, marketing and sales records are synthetic.** They come from
`leadflow.world`, a simulator with a known truth, so every estimate can be checked against what really
happened.

- **Real inputs:** the firm-size distribution by industry from the U.S. Census Bureau, Statistics of U.S.
  Businesses (`public/susb_firms.csv`, built by `scripts/build_susb.py`), the U.S. federal holiday calendar
  (`configs/calendar.yaml`), and the export schemas of GA4 (BigQuery event export), a marketing automation
  platform (Marketo activity types) and a CRM (Salesforce Lead, Contact, Account, Opportunity, Task).
- **Scales:** full (about 30,000 accounts, K = 300), pilot (6,000), mc (2,000), tiny (600). Scale changes
  counts, never rates (`configs/world.yaml`).
- **Period:** 2022-01-01 to 2025-12-31. 2022 and 2023 follow the legacy points rule; 2024 and 2025 are the
  production period, with five dated drifts (consent loss, a paid social program, optional job title, a
  budget freeze in finance and retail, a rise in deal value).
- **Hidden state** (account fit, intent, response type, potential outcomes, true probabilities, consent
  flags) never reaches an estimator: `Run.observed()` drops it, and only evaluation code reads it.
- **Account key:** the lead scorer, the monitors and the API see leads as the CRM does, with an e-mail and
  a company field, and match them to accounts (`results/matching.json`). The account-level studies (pilot
  gate, uplift, loop, routing grid) take the simulator's lead-to-account key and job roles instead of the
  matched ones, a shortcut that matters only for the few leads matching misses.
- **Freeze:** the generator and its estimands are frozen under the git tag `world-v1`, after the pilot
  gate (which ran on the same engine) and before the full studies.
- **Generated files** (worlds, warehouse, Monte Carlo outputs) live outside the repository under
  `LEADS_DATA`; only small derived files are committed (`results/`, `public/`).

## UCI Bank Marketing (real)

- Moro, S., Rita, P. and Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5K306. License CC BY 4.0.
- `bank-additional-full.csv`: 41,188 phone contacts of a Portuguese bank, May 2008 to November 2010;
  outcome: term deposit subscription. Paper: Moro, Cortez and Rita (2014), Decision Support Systems 62,
  https://doi.org/10.1016/j.dss.2014.03.001.
- Used to check that the scoring and monitoring code behave on real data. Contacts were not randomized,
  so no uplift is estimated on it.

# 1. A synthetic world with real anchors and a known truth

Status: accepted, 2026-12-17

## Context

Scoring and routing questions (does calling the top of the list beat calling who a call helps most? what
does a model that learns only from its own calls miss? which monitor sees a budget freeze first?) need the
counterfactual: what each account would have done with and without a call. No real CRM export has it, and
no public B2B funnel data come with randomized calls.

## Decision

Simulate the funnel. Firm sizes by industry, the calendar and the export schemas are real; behavior,
effects and drifts come from a generator whose hidden state (fit, intent, response type, potential
outcomes) is kept away from every estimator. The generator and its estimands are frozen under `world-v1`
before any estimator runs. Real data enter through UCI Bank Marketing, where contacts were not
randomized, so only scoring and monitoring are checked on it.

## Consequences

- Every estimate is checked against the truth, and Monte Carlo errors are reported beside the numbers.
- Findings hold for the generator, not for any real company; the page and README say so at the top.
- A generator change after the freeze means `world-v2`, recomputed truth and every estimator rerun.

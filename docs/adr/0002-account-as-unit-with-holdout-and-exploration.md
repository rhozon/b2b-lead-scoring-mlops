# 2. The account is the unit of decision, with a holdout and exploration

Status: accepted, 2026-12-17

## Context

Sellers call companies, several leads share an account, and a call to one contact reaches the others.
Lead-level randomization would leak treatment across leads of the same account. A model that only sees the
outcomes of the accounts it chose cannot tell its picks from what a call adds.

## Decision

Rank and randomize accounts. Each week the queue takes K eligible accounts; 10% of the selected accounts
are drawn to a holdout that is not called for 26 weeks, and exploration spends a share of capacity on
accounts drawn at random from outside the top of the list. The treatment is the assigned call (intention
to treat), whatever the connection rate.

## Consequences

- The holdout gives the incremental pipeline of the program, and the drawn accounts have known
  propensities for uplift learning.
- Holdout and exploration cost calls; the loop study measures that cost against what the clean data buy.
- Account-level outcomes (opportunity in 90 days, ARR in 180 days) are what the model and the gate use.

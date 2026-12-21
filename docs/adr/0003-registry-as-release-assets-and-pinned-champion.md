# 3. Model versions as release assets, the champion pinned in the repository

Status: accepted, 2026-12-17

## Context

An MLflow tracking server needs a host and a database that outlive any CI run. This project has neither,
and the models must still be versioned, traceable to their data and promoted by review.

## Decision

Each released model is the MLflow model folder zipped as a GitHub Release asset (`model-v<N>`).
`deploy/champion.yaml` pins the champion: version, data hash, asset URL and the asset's SHA-256, which CI
checks before it loads the model. CI rebuilds a throwaway MLflow registry from the pin, sets the `champion`
alias and bakes that model into the image. Promotion is a pull request that changes the pin; the `promote`
workflow scores the current and the proposed model on a fresh world and posts the gate's report on the
pull request.

## Consequences

- Promotion has a reviewer, a diff and a history; rollback is a revert.
- The registry in CI is disposable; its records are rebuilt from the pin every run.
- Experiment history on the laptop registry is not shared; the release notes and the promotion reports
  carry what a reviewer needs.

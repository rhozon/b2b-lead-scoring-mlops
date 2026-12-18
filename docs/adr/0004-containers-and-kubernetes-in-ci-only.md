# 4. Containers and Kubernetes run in CI only, with the model in the image

Status: accepted, 2026-12-17

## Context

The laptop runs Windows without Docker or WSL and is busy with long simulations. The deployment still has
to be exercised, not only written.

## Decision

Build the image, create a kind cluster, apply the manifests, smoke test and load test only in GitHub
Actions (`deploy` workflow). The image is multi-stage, runs as a non-root user with a read-only root
file system, and holds the champion model, so an image tag names exactly one model version. The Python
libraries in the image are pinned to `uv.lock` (`deploy/requirements-image.txt`, checked by a test).

## Consequences

- Every deployment claim on the page points to a CI run and its `deploy_report.json`.
- The load test runs through `kubectl port-forward` on a shared CI runner: its latency is an upper bound for
  the service, not a capacity figure.
- A new model means a new image; that is the point (no model download at start-up, no drift between pods).

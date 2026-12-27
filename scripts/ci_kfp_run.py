"""Run the compiled Kubeflow pipeline on a cluster and report what each step did (the kubeflow workflow).

    python -m scripts.ci_kfp_run --package kfp_pipeline.yaml --host http://localhost:8888 --out kfp_report.json

Two runs on the tiny world: a week whose monitors ask for no retrain, where the retrain step must be
skipped, and a week with the retrain asked by hand (force_retrain), where it must run. Caching is off,
so every step runs. The report holds each step's state, its seconds and the result it printed. The
script exits with an error when a run fails or a step did not do what is expected of it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

STEPS = ("weekly-monitor", "retrain", "daily")
RESULT_KEY = {"weekly-monitor": "alarms", "retrain": "gate", "daily": "queue"}   # a key only that step's result has
RUNS: list[dict[str, Any]] = [{"name": "week-without-alarm", "day": "2024-03-04", "force_retrain": False},
                              {"name": "retrain-by-hand", "day": "2024-07-01", "force_retrain": True}]


def step_rows(tasks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """State and seconds of the pipeline's steps, from a run's task details (drivers and groups left out)."""
    rows: dict[str, dict[str, Any]] = {}
    for t in tasks:
        name = t.get("display_name")
        if name not in STEPS:
            continue
        start, end = t.get("start_time"), t.get("end_time")
        rows[name] = {"state": str(t.get("state")).upper(),
                      "seconds": round((end - start).total_seconds(), 1) if start and end else None}
    return rows


def printed_results(log: str) -> list[dict[str, Any]]:
    """The JSON after each `RESULT ` the components print."""
    return [json.loads(ln.split("RESULT ", 1)[1]) for ln in log.splitlines() if "RESULT {" in ln]


def problems(spec: dict[str, Any], state: str, results: dict[str, dict[str, Any]]) -> list[str]:
    """What a run did that it should not have; empty when the run is as expected."""
    out = [] if state.upper() == "SUCCEEDED" else [f"run state {state}"]
    expected = {"weekly-monitor", "daily"} | ({"retrain"} if spec["force_retrain"] else set())
    if set(results) != expected:
        out.append(f"steps with a result: {sorted(results)}, expected {sorted(expected)}")
    return out


def pod_results(run_id: str, namespace: str) -> dict[str, dict[str, Any]]:
    """Each step's printed result, read from the logs of the run's pods."""
    pods = subprocess.run(["kubectl", "-n", namespace, "get", "pods", "-l", f"pipeline/runid={run_id}", "-o", "name"],
                          capture_output=True, text=True, check=True).stdout.split()
    found: dict[str, dict[str, Any]] = {}
    for pod in pods:
        log = subprocess.run(["kubectl", "-n", namespace, "logs", pod, "-c", "main"],
                             capture_output=True, text=True).stdout
        for r in printed_results(log):
            found.update({step: r for step, key in RESULT_KEY.items() if key in r})
    return found


def main(argv: list[str] | None = None) -> int:
    import kfp

    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--host", default="http://localhost:8888")
    ap.add_argument("--namespace", default="kubeflow")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds to wait for each run")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    client = kfp.Client(host=args.host)
    server, repo, run = (os.environ.get(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
    report: dict[str, Any] = {"run": f"{server}/{repo}/actions/runs/{run}" if run else None,
                              "commit": os.environ.get("GITHUB_SHA"), "kfp": kfp.__version__,
                              "world": "tiny-seed8", "runs": []}
    bad: list[str] = []
    for spec in RUNS:
        r = client.create_run_from_pipeline_package(
            args.package, run_name=spec["name"], experiment_name="ci", enable_caching=False,
            arguments={"day": spec["day"], "scale": "tiny", "seed": 8, "force_retrain": spec["force_retrain"]})
        done = client.wait_for_run_completion(r.run_id, timeout=args.timeout, sleep_duration=10)
        state = str(done.state)
        tasks = [t.to_dict() for t in (getattr(done.run_details, "task_details", None) or [])]
        results = pod_results(r.run_id, args.namespace)
        errs = problems(spec, state, results)
        bad += [f"{spec['name']}: {e}" for e in errs]
        report["runs"].append({**spec, "run_id": r.run_id, "state": state, "steps": step_rows(tasks),
                               "results": results, "problems": errs})
        args.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    if bad:
        print("\n".join(bad))
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit(main())

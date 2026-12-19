"""The weekly cycle as a Kubeflow pipeline: monitor the week, retrain when the report asks for it, score
the day. The components are lightweight wrappers over the same leadflow.cli functions the Airflow
DAGs call, run in the project image (LEADS_IMAGE).

    python orchestration/kfp/pipeline.py --compile out.yaml

The world export and the run folder are read from LEADS_RAW and LEADS_OUT inside the image; mounting
them (a volume or object storage) is left to the cluster. No `from __future__ import annotations`
here: KFP reads the parameter types from real annotations, not from strings.
"""
import argparse
import os

from kfp import compiler, dsl

IMAGE = os.environ.get("LEADS_IMAGE", "lead-scorer:ci")


@dsl.component(base_image=IMAGE)
def weekly_monitor(day: str, scale: str, seed: int) -> int:
    from leadflow.cli import run_weekly_monitor

    res = run_weekly_monitor(day, scale=scale, seed=seed)
    print(res)
    return int(bool(res["retrain"]))


@dsl.component(base_image=IMAGE)
def retrain(day: str, scale: str, seed: int) -> str:
    import json

    from leadflow.cli import run_retrain

    return json.dumps(run_retrain(day, scale=scale, seed=seed, jobs=4), default=str)


@dsl.component(base_image=IMAGE)
def daily(day: str, scale: str, seed: int, crm_url: str) -> str:
    import json

    from leadflow.cli import run_daily

    return json.dumps(run_daily(day, scale=scale, seed=seed, crm_url=crm_url or None), default=str)


@dsl.pipeline(name="lead-scoring-weekly", description="monitor, retrain when asked, score")
def weekly_cycle(day: str, scale: str = "full", seed: int = 32, crm_url: str = ""):
    asked = weekly_monitor(day=day, scale=scale, seed=seed)
    with dsl.If(asked.output > 0, name="retrain-asked"):
        retrain(day=day, scale=scale, seed=seed)
    daily(day=day, scale=scale, seed=seed, crm_url=crm_url).after(asked)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", dest="out", required=True, help="pipeline spec to write (YAML)")
    args = ap.parse_args()
    compiler.Compiler().compile(weekly_cycle, package_path=args.out)
    print(args.out)


if __name__ == "__main__":
    main()

"""The weekly cycle as a Kubeflow pipeline: monitor the week, retrain when the report asks for it, score
the day. The components are lightweight wrappers over the same leadflow.cli functions the Airflow
DAGs call. They run in LEADS_IMAGE, the image of orchestration/kfp/Dockerfile: the project image with
the kfp package in it, since the image's user cannot install packages when a component starts.

    python orchestration/kfp/pipeline.py --compile out.yaml

`force_retrain` asks for the retrain by hand, whatever the monitors say. The world export and the run
folder are read from LEADS_RAW and LEADS_OUT inside the image; mounting them (a volume or object storage)
is left to the cluster. Without a volume, the files a step writes end with its pod, and what the step
returns stays in the run. No `from __future__ import annotations`
here: KFP reads the parameter types from real annotations, not from strings.
"""
import argparse
import os

from kfp import compiler, dsl

IMAGE = os.environ.get("LEADS_IMAGE", "lead-scorer-kfp:ci")


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def weekly_monitor(day: str, scale: str, seed: int, force_retrain: bool) -> int:
    import json

    from leadflow.cli import run_weekly_monitor

    res = run_weekly_monitor(day, scale=scale, seed=seed)
    print("RESULT " + json.dumps({**res, "forced": force_retrain}, default=str))
    return int(bool(res["retrain"]) or force_retrain)


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def retrain(day: str, scale: str, seed: int) -> str:
    import json

    from leadflow.cli import run_retrain

    res = json.dumps(run_retrain(day, scale=scale, seed=seed, jobs=4), default=str)
    print("RESULT " + res)
    return res


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def daily(day: str, scale: str, seed: int, crm_url: str) -> str:
    import json

    from leadflow.cli import run_daily

    res = json.dumps(run_daily(day, scale=scale, seed=seed, crm_url=crm_url or None), default=str)
    print("RESULT " + res)
    return res


@dsl.pipeline(name="lead-scoring-weekly", description="monitor, retrain when asked, score")
def weekly_cycle(day: str, scale: str = "full", seed: int = 32, crm_url: str = "", force_retrain: bool = False):
    asked = weekly_monitor(day=day, scale=scale, seed=seed, force_retrain=force_retrain)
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

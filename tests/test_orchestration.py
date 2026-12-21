"""The Airflow DAGs and the Kubeflow pipeline are thin wrappers over the same CLI functions; checked
by reading their source, so neither Airflow nor KFP has to be installed."""
import ast
import tomllib
from pathlib import Path

import leadflow.cli as cli

ROOT = Path(__file__).resolve().parents[1]
DAGS = sorted((ROOT / "orchestration" / "airflow" / "dags").glob("*.py"))
KFP = ROOT / "orchestration" / "kfp" / "pipeline.py"


def cli_callables(path: Path) -> set[str]:
    """Names taken from leadflow.cli: `from leadflow.cli import x` and `cli.x` after
    `from leadflow import cli` (anywhere in the file, function bodies included)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "leadflow.cli":
            names |= {a.name for a in node.names}
        if isinstance(node, ast.ImportFrom) and node.module == "leadflow":
            aliases |= {a.asname or a.name for a in node.names if a.name == "cli"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
            names.add(node.attr)
    return names


def test_airflow_and_kfp_call_same_functions():
    assert len(DAGS) == 3 and KFP.exists()
    airflow = set().union(*(cli_callables(p) for p in DAGS))
    kfp = cli_callables(KFP)
    assert airflow and airflow == kfp
    assert all(callable(getattr(cli, n, None)) for n in airflow)


def test_image_pins_match_the_lock():
    # the image runs Python 3.12: where the lock holds several versions, take the one resolved for it
    packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    lock = {p["name"]: p["version"] for p in packages
            if not p.get("resolution-markers") or "python_full_version >= '3.12'" in p["resolution-markers"]}
    pins = [ln.split("#")[0].strip() for ln in (ROOT / "deploy" / "requirements-image.txt").read_text().splitlines()]
    pins = [p for p in pins if p]
    assert pins
    for p in pins:
        name, version = p.split("==")
        assert lock.get(name) == version, p


def test_release_tag_reads_the_asset_url():
    from scripts.ci_registry_from_pin import release_tag

    url = "https://github.com/rhozon/b2b-lead-scoring-mlops/releases/download/model-v1/lead_scorer-v1.zip"
    assert release_tag(url) == ("model-v1", "lead_scorer-v1.zip")


def test_registry_from_tiny_model_writes_the_champion(tmp_path, monkeypatch):
    from leadflow.scorer import load_scorer
    from scripts.ci_registry_from_pin import main

    monkeypatch.setenv("LEADS_DATA", str(tmp_path / "data"))
    out = tmp_path / "model"
    s = main(["--tiny", "--out", str(out), "--summary", str(tmp_path / "s.json")])
    assert s["registry_version"] == 1 and s["source"].startswith("tiny")
    assert load_scorer(out).data_hash == s["data_hash"]


def test_promotion_gate_report(tiny_export, tiny_scorer):
    from datetime import date

    from leadflow.tasks import GATE_WEEKS, train_scorer
    from scripts.ci_promotion import evaluate, markdown

    con = tiny_export[1]
    chal, _ = train_scorer(con, date(2024, 7, 1), seed=8, n_jobs=1, version="chal", with_references=False,
                           holdout_weeks=GATE_WEEKS)
    ev = evaluate(tiny_scorer, chal, con, k=6)
    rep = {**ev, "passed": ev["gate"]["passed"], "reasons": ev["gate"]["reasons"], "hashes_match": True,
           "current": {"version": "test", "trained_through": tiny_scorer.trained_through},
           "proposed": {"version": "chal", "trained_through": chal.trained_through}}
    md = markdown(rep)
    assert ev["day"] == "2024-07-01" and "| lift at K |" in md and ("passes" in md or "fails" in md)
    assert ev["challenger_metrics"]["weeks"][0] > chal.trained_through


HEY_SAMPLE = """
Summary:
  Total:	30.0123 secs
  Slowest:	0.2101 secs
  Fastest:	0.0051 secs
  Average:	0.0204 secs
  Requests/sec:	391.5021

Latency distribution:
  10%% in 0.0102 secs
  50%% in 0.0181 secs
  95%% in 0.0402 secs
  99%% in 0.0703 secs

Status code distribution:
  [200]	11745 responses
  [503]	5 responses
"""


def test_deploy_report_reads_hey_percentiles():
    from scripts.ci_deploy_report import parse_hey

    r = parse_hey(HEY_SAMPLE)
    assert r["p95_ms"] == 40.2 and r["p50_ms"] == 18.1 and r["mean_ms"] == 20.4
    assert r["requests"] == 11750 and r["errors"] == 5 and r["requests_per_sec"] == 391.5021


def test_retrain_triggers_follow_the_monitoring_study():
    import json

    from leadflow.retrain import POLICIES
    from leadflow.tasks import CLI_MONITORS, RETRAIN_ON, RETRAIN_SCHEDULE, retrain_due

    study = json.loads((ROOT / "results" / "monitoring.json").read_text(encoding="utf-8"))
    best = POLICIES[study["summary"]["best_policy_by_mean_inc_arr"]]()
    assert not best.quarterly and RETRAIN_SCHEDULE is None
    assert set(RETRAIN_ON) == set(best.triggers) & set(CLI_MONITORS)
    assert retrain_due({"alarms": ["m1", "m3"]}) is False and retrain_due({"alarms": ["m4"]}) is True
    weekly = (ROOT / "orchestration" / "airflow" / "dags" / "weekly_monitoring.py").read_text(encoding="utf-8")
    retrain = (ROOT / "orchestration" / "airflow" / "dags" / "retrain.py").read_text(encoding="utf-8")
    assert '.get("retrain")' in weekly and '"0 8 1 1,4,7,10 *"' not in retrain


def test_promotion_gate_runs_by_hand_without_a_pull_request():
    """The gate also runs from workflow_dispatch: the proposed pin comes from the run's inputs (passed
    through env, never interpolated into the script), the base is the dispatched ref's pin, and the
    verdict goes to the job summary; only a pull request gets a comment."""
    import yaml

    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "promote.yml").read_text(encoding="utf-8"))
    on = wf.get("on", wf.get(True))
    assert "pull_request" in on
    inputs = on["workflow_dispatch"]["inputs"]
    assert {"model_version", "data_hash", "asset_url"} <= set(inputs)
    assert all(inputs[k].get("required") for k in ("model_version", "data_hash", "asset_url"))
    steps = {s.get("name"): s for s in wf["jobs"]["gate"]["steps"]}
    pin = steps["Proposed pin from the run's inputs"]
    assert pin["if"] == "github.event_name == 'workflow_dispatch'"
    assert "${{" not in pin["run"] and set(pin["env"]) == {"MODEL_VERSION", "DATA_HASH", "ASSET_URL"}
    assert "proposed_pin.yaml" in steps["Promotion gate"]["run"]
    assert "github.event_name == 'pull_request'" in steps["Comment on the pull request"]["if"]
    assert "GITHUB_STEP_SUMMARY" in steps["Verdict in the job summary"]["run"]


def test_workflows_pin_actions_by_commit_and_state_their_permissions():
    import re

    import yaml

    files = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    assert len(files) == 3
    for path in files:
        text = path.read_text(encoding="utf-8")
        uses = re.findall(r"uses:\s*(.+)", text)
        assert uses, path.name
        for u in uses:
            assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", u.strip()), (path.name, u)
        assert yaml.safe_load(text)["permissions"]["contents"] == "read", path.name

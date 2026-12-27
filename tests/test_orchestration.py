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
    fields = {"model_version", "data_hash", "asset_url", "asset_sha256"}
    assert fields <= set(inputs) and all(inputs[k].get("required") for k in fields)
    steps = {s.get("name"): s for s in wf["jobs"]["gate"]["steps"]}
    pin = steps["Proposed pin from the run's inputs"]
    assert pin["if"] == "github.event_name == 'workflow_dispatch'"
    assert "${{" not in pin["run"] and set(pin["env"]) == {k.upper() for k in fields}
    # quoted, or YAML would read an all-digit hash as a number
    assert all(f'{k}: "%s"' in pin["run"] for k in ("data_hash", "asset_sha256"))
    assert "proposed_pin.yaml" in steps["Promotion gate"]["run"]
    assert "github.event_name == 'pull_request'" in steps["Comment on the pull request"]["if"]
    assert "GITHUB_STEP_SUMMARY" in steps["Verdict in the job summary"]["run"]


def test_workflows_pin_actions_by_commit_and_state_their_permissions():
    import re

    import yaml

    files = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    assert len(files) == 4
    for path in files:
        text = path.read_text(encoding="utf-8")
        uses = re.findall(r"uses:\s*(.+)", text)
        assert uses, path.name
        for u in uses:
            assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", u.strip()), (path.name, u)
        assert yaml.safe_load(text)["permissions"]["contents"] == "read", path.name


def _pinned_release(tmp_path, monkeypatch, tiny_scorer, sha=None) -> Path:
    """A release asset holding the tiny scorer, which `gh release download` serves, and its pin."""
    import shutil
    import subprocess

    from leadflow.registry import Pin, file_sha256, write_pin
    from leadflow.scorer import save_scorer

    save_scorer(tiny_scorer, tmp_path / "m")
    asset = Path(shutil.make_archive(str(tmp_path / "lead_scorer-v1"), "zip", root_dir=tmp_path / "m"))
    run = subprocess.run

    def gh(cmd, *a, **k):
        if cmd[0] != "gh":
            return run(cmd, *a, **k)
        return shutil.copy(asset, cmd[cmd.index("--dir") + 1])

    monkeypatch.setattr(subprocess, "run", gh)
    pin = Pin(1, tiny_scorer.data_hash, "https://example.org/releases/download/model-v1/lead_scorer-v1.zip",
              sha or file_sha256(asset))
    return write_pin(pin, tmp_path / "pin.yaml")


def test_registry_loads_the_pinned_asset_when_its_sha256_matches(tmp_path, monkeypatch, tiny_scorer):
    from leadflow.registry import load_pin
    from scripts.ci_registry_from_pin import main

    monkeypatch.setenv("LEADS_DATA", str(tmp_path / "data"))
    pin = _pinned_release(tmp_path, monkeypatch, tiny_scorer)
    s = main(["--pin", str(pin), "--out", str(tmp_path / "out")])
    assert s["data_hash"] == tiny_scorer.data_hash and s["asset_sha256"] == load_pin(pin).asset_sha256


def test_no_pinned_asset_is_unpickled_before_its_sha256_is_checked(tmp_path, monkeypatch, tiny_scorer):
    import joblib
    import pytest

    import scripts.ci_promotion as gate
    import scripts.ci_registry_from_pin as deploy

    pin = _pinned_release(tmp_path, monkeypatch, tiny_scorer, sha="0" * 64)

    def unpickled(*a, **k):
        raise AssertionError("the asset was unpickled")

    monkeypatch.setattr(joblib, "load", unpickled)
    with pytest.raises(SystemExit, match="sha256"):
        deploy.main(["--pin", str(pin), "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match="sha256"):
        gate.main(["--base", str(pin), "--pin", str(pin), "--out", str(tmp_path / "promotion")])


def test_kfp_report_reads_steps_and_flags_a_missing_or_extra_retrain():
    from datetime import datetime

    from scripts.ci_kfp_run import RUNS, printed_results, problems, step_rows

    t0, t1 = datetime(2026, 12, 27, 12, 0, 0), datetime(2026, 12, 27, 12, 0, 42)
    rows = step_rows([{"display_name": "daily", "state": "SUCCEEDED", "start_time": t0, "end_time": t1},
                      {"display_name": "daily-driver", "state": "SUCCEEDED", "start_time": t0, "end_time": t1},
                      {"display_name": "retrain", "state": "SKIPPED"}])
    assert rows == {"daily": {"state": "SUCCEEDED", "seconds": 42.0}, "retrain": {"state": "SKIPPED", "seconds": None}}
    assert printed_results('time="x"\n[KFP Executor] RESULT {"alarms": []}\nother') == [{"alarms": []}]
    quiet, forced = RUNS
    both: dict = {"weekly-monitor": {}, "daily": {}}
    assert problems(quiet, "SUCCEEDED", both) == [] and problems(forced, "SUCCEEDED", {**both, "retrain": {}}) == []
    assert problems(quiet, "SUCCEEDED", {**both, "retrain": {}}) and problems(forced, "SUCCEEDED", both)
    assert problems(quiet, "FAILED", both) == ["run state FAILED"]


def test_the_files_the_image_copies_are_enough_for_the_batch_tasks(tmp_path, tiny_export, tiny_scorer):
    """The daily task run from a folder with only what the Dockerfile copies, as the CronJob and the
    Kubeflow components run it: a file the package reads and the image lacks fails here."""
    import os
    import re
    import shutil
    import subprocess
    import sys

    from leadflow.scorer import save_scorer
    from leadflow.world import write_raw

    allowed = [ln[1:].rstrip("/") for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
               if ln.startswith("!")]
    app = tmp_path / "app"
    for src in re.findall(r"^COPY (?!--from)(\S+) ", (ROOT / "Dockerfile").read_text(encoding="utf-8"), re.M):
        src = src.rstrip("/")
        assert src in allowed, f"{src} is copied by the Dockerfile and left out by .dockerignore"
        if src in ("model", "deploy/requirements-image.txt"):
            continue
        dst = app / src
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (ROOT / src).is_dir():
            shutil.copytree(ROOT / src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(ROOT / src, dst)
    save_scorer(tiny_scorer, tmp_path / "model")
    write_raw(tiny_export[0], tmp_path / "raw")
    env = {**os.environ, "PYTHONPATH": str(app), "LEADS_MODEL_DIR": str(tmp_path / "model"),
           "LEADS_RAW": str(tmp_path / "raw"), "LEADS_OUT": str(tmp_path / "runs")}
    r = subprocess.run([sys.executable, "-m", "leadflow.cli", "daily", "--date", "2024-03-04", "--scale", "tiny",
                        "--seed", "8"], cwd=app, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert (tmp_path / "runs" / "queue_2024-03-04.csv").exists()


def test_the_image_installs_every_library_the_package_imports():
    """Imports inside functions count: the promotion gate, for one, imports statsmodels only when it runs.
    MLflow and EconML stay out on purpose: the image carries its model and never opens a registry, and
    only the uplift study uses EconML."""
    import sys

    distribution = {"sklearn": "scikit-learn", "yaml": "pyyaml"}
    pins = {ln.split("==")[0].strip() for ln in (ROOT / "deploy" / "requirements-image.txt").read_text().splitlines()
            if "==" in ln}
    used: dict[str, set[str]] = {}
    for path in sorted((ROOT / "leadflow").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
            for top in {n.split(".")[0] for n in names} - set(sys.stdlib_module_names) - {"leadflow"}:
                used.setdefault(distribution.get(top, top), set()).add(path.name)
    missing = {lib: sorted(files) for lib, files in used.items() if lib not in pins | {"mlflow", "econml"}}
    assert not missing, missing

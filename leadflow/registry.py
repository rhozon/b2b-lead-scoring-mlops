"""Model registry, champion pin and promotion gate.

Tracking and registry live in MLflow on a local SQLite file (`LEADS_DATA/mlflow.db`, artifacts in
`LEADS_DATA/mlartifacts`); no hosted service. A registered version is exported as a zipped MLflow
model folder, published as a GitHub Release asset, and the champion is pinned in
`deploy/champion.yaml` (model version, data hash, asset URL). Promoting is a pull request that
changes the pin; CI rebuilds a throwaway registry from the asset and applies the alias.
"""
from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from .anchors import data_dir
from .scorer import SCORER_FILE, LeadScorer

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "lead_scorer"
EXPERIMENT = "lead_scorer"
PIN_PATH = ROOT / "deploy" / "champion.yaml"
PROMOTION_CFG = ROOT / "configs" / "promotion.yaml"


# ============================================================================ MLflow
def tracking_uri() -> str:
    return f"sqlite:///{(data_dir() / 'mlflow.db').as_posix()}"


def _mlflow():
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_registry_uri(tracking_uri())
    return mlflow


def _experiment_id(mlflow) -> str:
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    if exp is not None:
        return exp.experiment_id
    art = data_dir() / "mlartifacts"
    art.mkdir(parents=True, exist_ok=True)
    return mlflow.create_experiment(EXPERIMENT, artifact_location=art.as_uri())


def _scorer_model_class():
    import mlflow.pyfunc

    class ScorerModel(mlflow.pyfunc.PythonModel):
        """pyfunc wrapper: predict returns the score of each lead row."""

        def load_context(self, context):
            from .scorer import load_scorer

            self.scorer = load_scorer(context.artifacts["scorer"])

        def predict(self, context, model_input, params=None):
            return self.scorer.score_frame(pd.DataFrame(model_input))[["score"]]

    return ScorerModel


def pip_requirements() -> list[str]:
    from importlib.metadata import version

    return [f"{p}=={version(p)}" for p in ("lightgbm", "scikit-learn", "pandas", "numpy", "joblib")]


def log_training(run_name: str, model: LeadScorer, metrics: dict[str, Any], data_hash: str, signature: Any) -> str:
    """Log one training run (parameters, finite metrics, data hash, the pyfunc model) and return its
    run id."""
    import joblib

    mlflow = _mlflow()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / SCORER_FILE
        joblib.dump(model, path)
        with mlflow.start_run(run_name=run_name, experiment_id=_experiment_id(mlflow)) as run:
            params = {k: v for k, v in model.model.model.get_params().items() if isinstance(v, int | float | str)}
            mlflow.log_params({**params, "trained_through": model.trained_through})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                                if isinstance(v, int | float) and math.isfinite(float(v))})
            mlflow.set_tags({"data_hash": data_hash, "trained_through": model.trained_through})
            mlflow.pyfunc.log_model(name="model", python_model=_scorer_model_class()(), artifacts={"scorer": str(path)},
                                    signature=signature, pip_requirements=pip_requirements())
            return run.info.run_id


def register(run_id: str, name: str = MODEL_NAME) -> int:
    mlflow = _mlflow()
    mv = mlflow.register_model(f"runs:/{run_id}/model", name)
    return int(mv.version)


def next_version(name: str = MODEL_NAME) -> int:
    from mlflow import MlflowClient

    _mlflow()
    found = MlflowClient().search_model_versions(f"name='{name}'")
    return max((int(v.version) for v in found), default=0) + 1


def register_scorer(scorer: LeadScorer, metrics: dict[str, Any], run_name: str, signature: Any = None,
                    name: str = MODEL_NAME) -> tuple[int, str]:
    """Log and register a scorer, stamping it with the version the registry will give it, so the
    service reports the registered version. Returns (version, run id)."""
    scorer.version = str(next_version(name))
    run_id = log_training(run_name, scorer, metrics, scorer.data_hash, signature)
    v = register(run_id, name)
    if str(v) != scorer.version:
        raise RuntimeError(f"registry gave version {v}, the scorer was stamped {scorer.version}")
    return v, run_id


def set_alias(name: str, version: int, alias: Literal["champion", "challenger"]) -> None:
    from mlflow import MlflowClient

    _mlflow()
    MlflowClient().set_registered_model_alias(name, alias, str(version))


def alias_version(name: str, alias: str) -> int:
    from mlflow import MlflowClient

    _mlflow()
    return int(MlflowClient().get_model_version_by_alias(name, alias).version)


def _drop_local_paths(mlmodel: Path) -> None:
    """Remove the fields of an MLmodel file that record where the model was logged on this machine
    (the store's artifact location and each artifact's source file); loading uses only the relative
    artifact paths."""
    meta = yaml.safe_load(mlmodel.read_text(encoding="utf-8"))
    meta.pop("artifact_path", None)
    for flavor in meta.get("flavors", {}).values():
        for art in (flavor.get("artifacts") or {}).values():
            if isinstance(art, dict):
                art.pop("uri", None)
    mlmodel.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")


def export_model(version: int, out: Path, name: str = MODEL_NAME) -> Path:
    """Zip the MLflow model folder of a registered version (the GitHub Release asset)."""
    mlflow = _mlflow()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version}", dst_path=tmp)
        _drop_local_paths(Path(local) / "MLmodel")
        base = out / f"{name}-v{version}"
        return Path(shutil.make_archive(str(base), "zip", root_dir=local))


def import_model(asset: Path, alias: Literal["champion", "challenger"] = "champion",
                 name: str = MODEL_NAME) -> int:
    """Rebuild a registry entry from a release asset: log the scorer it holds as a new run, register
    it and set the alias (what CI does before building the image)."""
    from .scorer import load_scorer

    scorer = load_scorer(asset)
    run_id = log_training(f"import {Path(asset).name}", scorer, {}, scorer.data_hash, None)
    v = register(run_id, name)
    set_alias(name, v, alias)
    return v


# ============================================================================ champion pin
@dataclass
class Pin:
    model_version: int
    data_hash: str
    asset_url: str


def load_pin(path: Path = PIN_PATH) -> Pin:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Pin(int(d["model_version"]), str(d["data_hash"]), str(d["asset_url"]))


def write_pin(pin: Pin, path: Path = PIN_PATH, note: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = f"# {note}\n" if note else ""
    path.write_text(head + yaml.safe_dump(asdict(pin), sort_keys=False), encoding="utf-8")
    return path


# ============================================================================ promotion gate
@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)


def load_promotion_cfg(path: Path = PROMOTION_CFG) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def promotion_gate(champion_metrics: dict[str, Any], challenger_metrics: dict[str, Any],
                   cfg: dict[str, Any]) -> GateResult:
    """The challenger replaces the champion only if, on matured labels:
    - its lift at K is not below the champion's (minus `lift_at_k_margin`);
    - its calibration slope lies in `calibration_slope`;
    - every size band and region keeps at least `min_segment_share` of the queue, or the champion's
      share of it when the champion gave that segment less.
    Metrics: {"lift_at_k": float, "calibration_slope": float, "queue_share": {"size:...": share,
    "region:...": share}}."""
    why: list[str] = []
    ch, cl = float(champion_metrics["lift_at_k"]), float(challenger_metrics["lift_at_k"])
    margin = float(cfg.get("lift_at_k_margin", 0.0))
    if not math.isfinite(cl) or cl < ch - margin:
        why.append(f"lift at K {cl:.3f} is below the champion's {ch:.3f}")
    lo, hi = cfg["calibration_slope"]
    slope = float(challenger_metrics["calibration_slope"])
    if not (math.isfinite(slope) and lo <= slope <= hi):
        why.append(f"calibration slope {slope:.3f} is outside [{lo}, {hi}]")
    floor_share = float(cfg["min_segment_share"])
    champ_q, chal_q = champion_metrics.get("queue_share", {}), challenger_metrics.get("queue_share", {})
    for seg in sorted(set(champ_q) | set(chal_q)):
        floor = min(floor_share, float(champ_q.get(seg, 0.0)))
        got = float(chal_q.get(seg, 0.0))
        if got < floor - 1e-12:
            why.append(f"{seg} gets {got:.1%} of the queue, below its floor of {floor:.1%}")
    return GateResult(not why, why)

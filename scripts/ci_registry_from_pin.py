"""Rebuild a throwaway MLflow registry from the champion pin and write the champion model for the
image (what the deploy workflow runs before `docker build`).

    python -m scripts.ci_registry_from_pin --pin deploy/champion.yaml --out model
    python -m scripts.ci_registry_from_pin --tiny --out model

With --pin, the pinned GitHub Release asset is downloaded (gh CLI; GH_TOKEN in CI), its SHA-256 checked
against the pin before anything is unpickled, and its data hash after. With --tiny (no pin yet), a model trained on a tiny world stands in, and the
summary says so. Either way the model is logged and registered in the registry under LEADS_DATA
(a temporary folder in CI), the champion alias is set, and the champion's MLflow model folder is
downloaded to --out. A JSON summary goes to stdout and to --summary.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from leadflow.registry import Pin

REPO = "rhozon/b2b-lead-scoring-mlops"


def release_tag(asset_url: str) -> tuple[str, str]:
    """(tag, file name) of a release download URL .../releases/download/<tag>/<file>."""
    parts = asset_url.rstrip("/").split("/")
    i = parts.index("download")
    return parts[i + 1], parts[i + 2]


def fetch_asset(pin: Pin, dest: Path, repo: str = REPO) -> Path:
    """Download the pinned asset; stop unless its SHA-256 is the pin's (a scorer is a pickle, and
    loading one runs whatever it holds)."""
    from leadflow.registry import file_sha256

    tag, name = release_tag(pin.asset_url)
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gh", "release", "download", tag, "--repo", repo, "--pattern", name,
                    "--dir", str(dest), "--clobber"], check=True)
    found = file_sha256(dest / name)
    if found != pin.asset_sha256:
        raise SystemExit(f"{name}: sha256 {found} differs from the pin's {pin.asset_sha256}; not loaded")
    return dest / name


def tiny_model(dest: Path, seed: int = 8, deploy: date = date(2024, 1, 1)) -> Path:
    """A scorer trained on a tiny world, saved as a model folder (stand-in until a pin exists)."""
    from leadflow.features import attach_raw
    from leadflow.scorer import save_scorer
    from leadflow.tasks import train_scorer
    from leadflow.world import World, load_world_config

    w = World(load_world_config(scale="tiny", drifts=True), seed)
    raw = w.run(w.legacy_policy(), w.cfg.production_start, w.cfg.end).raw_full()
    scorer, _ = train_scorer(attach_raw(raw, materialize=True), deploy, seed=seed, n_jobs=2,
                             version=f"tiny-seed{seed}")
    save_scorer(scorer, dest)
    return dest


def main(argv: list[str] | None = None) -> dict:
    from leadflow.registry import MODEL_NAME, _mlflow, import_model, load_pin
    from leadflow.scorer import load_scorer

    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pin", type=Path)
    src.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("model"))
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="pin_"))
    if args.pin:
        pin = load_pin(args.pin)
        asset = fetch_asset(pin, tmp)
        found = load_scorer(asset)
        if found.data_hash != pin.data_hash:
            raise SystemExit(f"{asset.name}: data hash {found.data_hash} differs from the pin's {pin.data_hash}")
        summary = {"source": "pin", "asset": pin.asset_url, "asset_sha256": pin.asset_sha256,
                   "pinned_version": pin.model_version}
    else:
        asset = tiny_model(tmp / "tiny")
        summary = {"source": "tiny world (no champion pin yet)", "asset": None, "asset_sha256": None,
                   "pinned_version": None}
    v = import_model(asset, alias="champion")
    args.out.mkdir(parents=True, exist_ok=True)
    _mlflow().artifacts.download_artifacts(artifact_uri=f"models:/{MODEL_NAME}@champion", dst_path=str(args.out))
    served = load_scorer(args.out)
    summary.update({"registry_version": v, "model_version": served.version, "data_hash": served.data_hash,
                    "trained_through": served.trained_through, "deployed": served.deployed})
    text = json.dumps(summary, indent=2)
    if args.summary:
        args.summary.write_text(text, encoding="utf-8")
    print(text)
    return summary


if __name__ == "__main__":
    main()

"""Promotion gate for a proposed champion: a pull request that changes deploy/champion.yaml, or a
manual run of the promote workflow that gives the proposed pin as inputs.

    python -m scripts.ci_promotion --base base_pin.yaml --pin deploy/champion.yaml --out promotion

Downloads the current champion (the base branch's pin) and the proposed one, checks each asset
against its pin (the SHA-256 before loading it, the data hash after), and scores both on a fresh pilot world from the same generator (seed
2032, used nowhere else, so neither model has seen its accounts). The gate (configs/promotion.yaml)
runs on the weeks after the proposed model's last training snapshot whose 90-day labels are final by
its deployment date, as `leadflow.cli retrain` does on the training world. Writes <out>.md (the pull
request comment, or the job summary of a manual run) and <out>.json, and exits 1 when the gate fails or
a hash does not match.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from scripts.ci_registry_from_pin import fetch_asset

GATE_SEED = 2032
GATE_SCALE = "pilot"


def gate_world(seed: int = GATE_SEED, scale: str = GATE_SCALE):
    from leadflow.features import attach_raw
    from leadflow.world import World, load_world_config

    w = World(load_world_config(scale=scale, drifts=True), seed)
    raw = w.run(w.legacy_policy(), w.cfg.production_start, w.cfg.end).raw_full()
    return attach_raw(raw, materialize=True), w.cfg.k


def evaluate(champion, challenger, con, k: int) -> dict[str, Any]:
    from leadflow.registry import load_promotion_cfg, promotion_gate
    from leadflow.tasks import HORIZON, account_segments, gate_metrics, mondays

    day = date.fromisoformat(challenger.deployed)
    last = date.fromisoformat(challenger.trained_through)
    weeks = mondays(last + timedelta(days=1), day - timedelta(days=HORIZON - 1))
    if not weeks:
        raise SystemExit(f"no week with final labels between {last} and {day}")
    segs = account_segments(con)
    m_champ = gate_metrics(champion, con, weeks, day, k, segs)
    m_chal = gate_metrics(challenger, con, weeks, day, k, segs)
    gate = promotion_gate(m_champ, m_chal, load_promotion_cfg())
    return {"day": str(day), "champion_metrics": m_champ, "challenger_metrics": m_chal,
            "gate": {"passed": gate.passed, "reasons": gate.reasons}}


def markdown(rep: dict[str, Any]) -> str:
    c, n = rep["champion_metrics"], rep["challenger_metrics"]
    verdict = "passes" if rep["passed"] else "fails"
    lines = [f"### Promotion gate: version {rep['proposed']['version']} {verdict}", "",
             f"Current champion: version {rep['current']['version']} (trained through {rep['current']['trained_through']}). "
             f"Proposed: version {rep['proposed']['version']} (trained through {rep['proposed']['trained_through']}, "
             f"for deployment on {rep['day']}).", "",
             f"Both scored on a fresh {GATE_SCALE} world (seed {GATE_SEED}), weeks {n['weeks'][0]} to {n['weeks'][1]}.", "",
             "| | current | proposed |", "|---|---|---|",
             f"| lift at K | {c['lift_at_k']:.3f} | {n['lift_at_k']:.3f} |",
             f"| calibration slope | {c['calibration_slope']:.3f} | {n['calibration_slope']:.3f} |",
             f"| smallest queue share | {min(c['queue_share'].values()):.3f} | {min(n['queue_share'].values()):.3f} |",
             "", f"Data hashes match the pins: {'yes' if rep['hashes_match'] else 'NO'}."]
    if rep["reasons"]:
        lines += ["", "Reasons:", *[f"- {r}" for r in rep["reasons"]]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from leadflow.registry import load_pin
    from leadflow.scorer import load_scorer

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="the current champion's pin (the base branch's deploy/champion.yaml)")
    ap.add_argument("--pin", type=Path, required=True, help="the proposed pin (the pull request's deploy/champion.yaml or a manual run's inputs)")
    ap.add_argument("--out", type=Path, default=Path("promotion"))
    args = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="gate_"))
    models, hashes_ok = {}, True
    for role, path in (("current", args.base), ("proposed", args.pin)):
        pin = load_pin(path)
        m = load_scorer(fetch_asset(pin, tmp / role))
        hashes_ok &= m.data_hash == pin.data_hash
        models[role] = m
    con, k = gate_world()
    ev = evaluate(models["current"], models["proposed"], con, k)
    reasons = list(ev["gate"]["reasons"]) + ([] if hashes_ok else ["an asset's data hash differs from its pin"])
    rep = {**ev, "passed": ev["gate"]["passed"] and hashes_ok, "reasons": reasons, "hashes_match": hashes_ok,
           "gate_world": {"scale": GATE_SCALE, "seed": GATE_SEED, "k": k},
           **{role: {"version": m.version, "trained_through": m.trained_through, "data_hash": m.data_hash}
              for role, m in models.items()}}
    args.out.with_suffix(".json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    args.out.with_suffix(".md").write_text(markdown(rep), encoding="utf-8")
    print(markdown(rep))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

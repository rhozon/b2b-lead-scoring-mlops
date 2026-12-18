"""Assemble deploy_report.json from the deploy workflow's outputs: the model summary, the smoke test
line and the load tester's text summary (`hey`), whose latency percentiles are read here.

    python -m scripts.ci_deploy_report --model model_source.json --smoke smoke.json --hey hey.txt \
        --image lead-scorer:ci --image-id sha256:... --out deploy_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any


def parse_hey(text: str) -> dict[str, Any]:
    """Requests, throughput, latency percentiles (ms) and status codes from hey's summary."""
    def num(pattern: str) -> float | None:
        m = re.search(pattern, text)
        return float(m.group(1)) if m else None

    pct = {f"p{int(p)}_ms": round(float(s) * 1000, 2)
           for p, s in re.findall(r"^\s*(\d+)%+ in ([\d.]+) secs", text, flags=re.M)}
    codes = {c: int(n) for c, n in re.findall(r"\[(\d{3})\]\s+(\d+) responses", text)}
    return {"requests_per_sec": num(r"Requests/sec:\s+([\d.]+)"), "mean_ms": None if (v := num(r"Average:\s+([\d.]+) secs")) is None
            else round(v * 1000, 2), **pct, "status_codes": codes, "requests": sum(codes.values()),
            "errors": sum(n for c, n in codes.items() if not c.startswith("2"))}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--smoke", type=Path, required=True)
    ap.add_argument("--hey", type=Path, required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--image-id", default=None, help="docker image ID (sha256 of the image config)")
    ap.add_argument("--duration", default="30s")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--extra", type=Path, default=None, help="JSON merged in (cluster state)")
    ap.add_argument("--out", type=Path, default=Path("deploy_report.json"))
    args = ap.parse_args(argv)
    server, repo, run = (os.environ.get(k, "") for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
    rep = {"model": json.loads(args.model.read_text()), "image": args.image, "image_id": args.image_id,
           "smoke": json.loads(args.smoke.read_text().strip().splitlines()[-1]),
           "load": {"tool": "hey", "duration": args.duration, "concurrency": args.concurrency,
                    "route": "POST /score through kubectl port-forward", **parse_hey(args.hey.read_text())},
           "commit": os.environ.get("GITHUB_SHA"), "run": f"{server}/{repo}/actions/runs/{run}" if run else None}
    if args.extra and args.extra.exists():
        rep.update(json.loads(args.extra.read_text()))
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep["load"], indent=2))
    return rep


if __name__ == "__main__":
    main()

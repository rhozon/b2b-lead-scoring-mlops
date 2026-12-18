"""Generate a world and write its source-system exports (GA4, marketing automation, CRM) as parquet.

    python -m scripts.world --scale full --seed 32

The export is the status quo history: the legacy points rule all through 2022-2025, then a tail of
26 weeks without calls so outcomes mature. Files go to LEADS_DATA/raw/<world_id>/; rows per table,
size on disk and timings go to results/world_<scale>.json.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

from leadflow.anchors import data_dir
from leadflow.world import World, load_world_config, write_raw

ROOT = Path(__file__).resolve().parents[1]


def peak_memory_mb() -> float | None:
    """Peak working set of this process (Windows), in MB."""
    if sys.platform != "win32":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2**20, 1) if ok else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="pilot")
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_world_config(scale=args.scale, drifts=True)
    w = World(cfg, args.seed)
    t_world = time.time() - t0
    run = w.run(w.legacy_policy(), cfg.production_start, cfg.end)
    t_run = time.time() - t0 - t_world
    raw = run.raw_full()
    t_raw = time.time() - t0 - t_world - t_run
    out = Path(args.out) if args.out else data_dir() / "raw" / w.world_id
    stats = write_raw(raw, out)
    res = {
        "world_id": w.world_id, "scale": args.scale, "seed": args.seed, "n_accounts": cfg.n_accounts,
        "config_hash": cfg.config_hash, "policy": "legacy points rule, 2022-2025", "export_date": str(run.export_date.date()),
        "tables": stats, "total_rows": sum(v["rows"] for v in stats.values()),
        "total_mb": round(sum(v["bytes"] for v in stats.values()) / 1e6, 1),
        "seconds": {"world": round(t_world, 1), "run": round(t_run, 1), "tables": round(t_raw, 1),
                    "total": round(time.time() - t0, 1)},
        "peak_memory_mb": peak_memory_mb(),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"world_{args.scale}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("world_id", "total_rows", "total_mb", "seconds", "peak_memory_mb")}))


if __name__ == "__main__":
    main()

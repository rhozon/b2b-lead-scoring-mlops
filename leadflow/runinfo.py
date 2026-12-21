"""Run metadata written next to results (the commit that produced them, peak memory), and the folder where
a study keeps its replicates."""
from __future__ import annotations

import ctypes
import hashlib
import subprocess
import sys
from pathlib import Path

from .anchors import data_dir


def commit_id(root: Path) -> str:
    """Short HEAD commit, marked when the package or scripts differ from it."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "leadflow", "scripts",
                                "warehouse"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+uncommitted" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code_key(root: Path, script: Path) -> str:
    """Short hash of what a replicate is computed from: the package (the scoring service aside), the
    configs, the staging SQL and the study's own script. Line ends do not count."""
    files = [p for p in (root / "leadflow").rglob("*.py") if "serve" not in p.relative_to(root).parts]
    files += [*(root / "configs").glob("*.yaml"), *(root / "warehouse" / "models" / "staging").glob("*.sql"), script]
    h = hashlib.sha256()
    for rel, p in sorted((p.relative_to(root).as_posix(), p) for p in files):
        h.update(rel.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:12]


def rep_folder(study: str, scale: str, seed: int, script: Path, root: Path) -> Path:
    """LEADS_DATA/<study>/<scale>-seed<seed>/<code key>/, created. A stopped run resumes from the
    replicates it finds there; after a change of code the key is new and every replicate runs again."""
    folder = data_dir() / study / f"{scale}-seed{seed}" / code_key(root, script)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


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

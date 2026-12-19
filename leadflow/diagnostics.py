"""Why a monitor stayed silent: its own decision split into the shift it saw and the shift it needed,
and the true size of a drift on the label, measured against the drift-off twin of the same world."""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from .monitor import MonitorState


def m5_headroom(group: dict[str, Any]) -> dict[str, Any]:
    """How far a group's miss rate could still rise above its source rate (1 minus the source rate,
    since a miss rate cannot pass 1), and whether that leaves room to ring at the group's sample size:
    the excess needed must be below the headroom. `group`: an entry of `m5_margin`."""
    head = 1.0 - float(group["source_risk"])
    return {"headroom": head, "can_ring": bool(float(group["excess_needed"]) < head)}


def m5_margin(state: MonitorState) -> dict[str, dict[str, Any]]:
    """M5's decision for each tracked group, read from its state: the excess of the target miss rate
    over the source miss rate it saw, and the excess it needed (the sum of the two confidence-sequence
    radii). It rings exactly when the first exceeds the second. With `m5_headroom`'s headroom and
    whether the group could ring at all. Empty when M5 had too little data."""
    if state.status == "insufficient_data":
        return {}
    out: dict[str, dict[str, Any]] = {}
    for g, v in state.detail.items():
        if not isinstance(v, dict):
            continue
        r_s = v["source_upper"] - v["source_risk"]
        r_t = v["target_risk"] - v["target_lower"]
        out[g] = {"n_target": v["n_target"], "source_risk": v["source_risk"], "target_risk": v["target_risk"],
                  "radius_source": r_s, "radius_target": r_t, "excess_seen": v["target_risk"] - v["source_risk"],
                  "excess_needed": r_s + r_t, "rings": bool(v["target_lower"] > v["source_upper"])}
        out[g].update(m5_headroom(out[g]))
    return out


def _paired(yd: np.ndarray, yt: np.ndarray) -> dict[str, Any]:
    n = len(yd)
    if n == 0:
        return {"n": 0, "rate_drift": None, "rate_twin": None, "drop": None, "drop_se": None}
    d = yt - yd
    return {"n": int(n), "rate_drift": float(yd.mean()), "rate_twin": float(yt.mean()), "drop": float(d.mean()),
            "drop_se": float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else None}


def matched_drop(y_drift, y_twin, segment, hit: list[str]) -> dict[str, dict[str, Any]]:
    """The drift's effect on a binary label, paired: the same accounts and weeks, labelled in the
    drift world and in its drift-off twin. `drop` is the twin's rate minus the drift world's, for the
    hit segments, the rest and all; pairs missing a label on either side are left out."""
    yd, yt = np.asarray(y_drift, dtype=float), np.asarray(y_twin, dtype=float)
    sg = np.asarray(segment).astype(str)
    ok = np.isfinite(yd) & np.isfinite(yt)
    in_hit = np.isin(sg, [str(h) for h in hit])
    return {"hit": _paired(yd[ok & in_hit], yt[ok & in_hit]), "rest": _paired(yd[ok & ~in_hit], yt[ok & ~in_hit]),
            "all": _paired(yd[ok], yt[ok])}


def entries_around(rows: pd.DataFrame, start: date, hit: list[str]) -> dict[str, Any]:
    """Labelled first entries of the hit segments before and after `start`: how much of a stream that
    accumulates since deployment can carry a drift that begins at `start`."""
    r = rows[rows.naics2.astype(str).isin([str(h) for h in hit]) & np.isfinite(rows.y.to_numpy(dtype=float))]
    after = int((pd.to_datetime(r.week) >= pd.Timestamp(start)).sum())
    before = int(len(r) - after)
    return {"before": before, "after": after, "share_after": after / len(r) if len(r) else None}

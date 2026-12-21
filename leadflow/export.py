"""Export for the browser app (app/data.json): the funnel tables, a sample of one week's sales queue,
the routing grid, the monitoring timeline, the holdout planner and the CI facts.

Anything the simulator knows and a real company would not (true uplift, true probabilities) is
exported only under keys that start with `truth_`; `hidden_keys` finds any that slipped through by name,
`truth_leaks` by value.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from datetime import date
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .world import HIDDEN_COLUMNS

HOLDOUT_Z = float(norm.ppf(1 - 0.05 / 2) + norm.ppf(0.80))   # two-sided 5%, power 80%, as power_duration


def _clean(o: Any) -> Any:
    if isinstance(o, pd.DataFrame):
        return [_clean(r) for r in o.to_dict(orient="records")]
    if isinstance(o, pd.Series):
        return _clean(o.to_list())
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, pd.Timestamp):
        return o.date().isoformat() if o == o.normalize() else o.isoformat()
    if isinstance(o, date):
        return o.isoformat()
    if o is pd.NaT or (o is not None and not isinstance(o, str) and pd.api.types.is_scalar(o) and pd.isna(o)):
        return None
    return o


def strict_json(obj: Any) -> str:
    """JSON a browser can parse: NaN and infinity become null, dates become ISO strings, and anything
    else non-finite is refused."""
    return json.dumps(_clean(obj), allow_nan=False, separators=(",", ":"))


def hidden_keys(obj: Any, path: str = "", under_truth: bool = False) -> list[str]:
    """Paths of keys that look like hidden state (a hidden column name, a key with 'true' in it, or
    a bare 'truth') and are not inside a `truth_*` key."""
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = str(k)
            labeled = under_truth or key.startswith("truth_")
            here = f"{path}.{key}" if path else key
            if not labeled and (key in HIDDEN_COLUMNS or "true" in key.lower() or key.lower() == "truth"):
                found.append(here)
            found += hidden_keys(v, here, labeled)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found += hidden_keys(v, f"{path}.{i}", under_truth)
    return found


def _leaves(obj: Any, path: str = "", under_truth: bool = False) -> Iterator[tuple[str, bool, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}.{k}" if path else str(k), under_truth or str(k).startswith("truth_"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}.{i}", under_truth)
    else:
        yield path, under_truth, obj


def _telling(v: Any) -> bool:
    """A number that cannot sit in two places by chance: not whole, not rounded, not a small ratio."""
    return (isinstance(v, float) and math.isfinite(v) and round(v, 4) != v
            and abs(float(Fraction(v).limit_denominator(1000)) - v) > 1e-12)


def truth_leaks(obj: Any, known: Iterable[Any] = ()) -> list[str]:
    """Paths outside `truth_*` keys that hold the exact value of a true quantity, whatever the key is
    called: one of the `known` values, or one that `obj` itself also holds under a `truth_*` key."""
    leaves = list(_leaves(obj))
    true = {v for v in known if _telling(v)} | {v for _, under, v in leaves if under and _telling(v)}
    return [path for path, under, v in leaves if not under and isinstance(v, float) and v in true]


def interp_policy(routing: dict[str, Any], policy: str, k: float, explore: float) -> dict[str, float]:
    """Estimated and true incremental ARR of a rule at capacity `k` (linear between grid points, flat
    outside them) for the grid's exploration share nearest to `explore`. The page's interpPolicy."""
    ks = np.asarray(routing["k"], dtype=float)
    j = int(np.argmin(np.abs(np.asarray(routing["explore"], dtype=float) - explore)))
    p = routing["policies"][policy]
    return {name: float(np.interp(k, ks, np.asarray(p[name], dtype=float)[:, j])) for name in ("estimated", "truth_inc_arr")}


def queue_sample(con, scorer, week: date, run=None, n: int = 200, k: int | None = None, seed: int = 0,
                 est_uplift=None) -> dict[str, Any]:
    """One week's eligible accounts ranked by account score (the best lead's score), the top `n`
    with their reasons, the estimated uplift when a model is given (`est_uplift`: account feature
    frame -> Series by account id), and, when the world's run is given, the true uplift on ARR and
    on the chance of an opportunity (as `truth_*`). With the run, the accounts are those the
    simulator itself could call that week (its eligibility adds the call cool-down and the holdout
    lock), so every row has its truth. Also how much the top-K lists by score and by uplift overlap,
    over all eligible accounts."""
    from .features import features_asof
    from .tasks import eligible
    from .truth import true_uplift
    from .world import _sf_account

    f = eligible(features_asof(con, week, "lead"))
    f = f[f.account_id.notna()].reset_index(drop=True)
    sc = scorer.score_frame(f)
    best = sc.loc[sc.groupby("account_id").score.idxmax()].set_index("account_id")
    acc = pd.DataFrame({"score": best.score, "reasons": best.reasons})
    truth: dict[str, pd.Series] = {}
    if run is not None:
        for outcome in ("arr180", "opp90"):
            tu = true_uplift(run, week, outcome)
            tu.index = [_sf_account(int(a)) for a in tu.index]
            truth[f"truth_uplift_{outcome.replace('180', '').replace('90', '')}"] = tu
        acc = acc[acc.index.isin(truth["truth_uplift_arr"].dropna().index)]
    acc = acc.sort_values("score", ascending=False, kind="mergesort")
    acc["rank"] = np.arange(1, len(acc) + 1)
    k = k or max(1, len(acc) // 10)
    out: dict[str, Any] = {"week": week, "k": k, "n_eligible": int(len(acc))}
    if est_uplift is not None:
        acc["uplift_est"] = pd.Series(est_uplift(f), dtype=float).reindex(acc.index)
        by_up = acc.uplift_est.sort_values(ascending=False, kind="mergesort").index[:k]
        acc["in_uplift_top_k"] = acc.index.isin(by_up)
    acc["in_score_top_k"] = acc["rank"] <= k
    if run is not None:
        for name, tu in truth.items():
            acc[name] = tu.reindex(acc.index).to_numpy()
        by_true = acc.truth_uplift_arr.sort_values(ascending=False, kind="mergesort").index[:k]
        acc["truth_in_best_k"] = acc.index.isin(by_true)
        out["truth_overlap_score_top_k_with_best_k"] = float(acc.loc[acc.in_score_top_k, "truth_in_best_k"].mean())
    if est_uplift is not None:
        out["overlap_score_top_k_with_uplift_top_k"] = float(acc.loc[acc.in_score_top_k, "in_uplift_top_k"].mean())
    rows = acc.head(n).reset_index().rename(columns={"index": "account_id"})
    rows["reasons"] = rows.reasons.map(list)
    out["rows"] = rows
    return out


# ---------------------------------------------------------------------------- the app's data.json
HOLDOUT_GRID = {"effect": [0.005, 0.05, 0.005], "holdout": [0.05, 0.5, 0.05], "base_rate": [0.01, 0.2, 0.01],
                "k": [50, 600, 50]}
CYCLES = {"opp90": 90, "arr180": 180}


def _read(path) -> Any:
    from pathlib import Path

    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def funnel_block(funnel: dict[str, Any], top_campaigns: int = 20) -> dict[str, Any]:
    camp = sorted((c for c in funnel["pipeline_by_campaign"] if c["campaign_type"] != "none"),
                  key=lambda c: -(c["first_touch_pipeline"] or 0))[:top_campaigns]
    return {"summary": funnel["summary"], "by_source": funnel["by_source"], "by_cohort_month": funnel["by_cohort_month"],
            "km": funnel["km"], "campaigns": camp, "notes": funnel.get("notes", {})}


def holdout_block(k: int, base_rate: float) -> dict[str, Any]:
    return {"z": HOLDOUT_Z, "alpha": 0.05, "power": 0.80, "grid": HOLDOUT_GRID, "cycles": CYCLES,
            "defaults": {"effect": 0.02, "holdout": 0.10, "base_rate": round(base_rate, 2), "k": k, "cycle": "opp90"}}


def routing_block(grid: dict[str, Any] | None) -> dict[str, Any] | None:
    if grid is None:
        return None
    keep = ("k", "explore", "policies")
    return {**{k: grid[k] for k in keep}, "meta": {k: grid["meta"][k] for k in ("scale", "base_k", "reps", "holdout")}}


TRUE_ARR = ("inc_arr", "minus_R0")   # what the monitoring study reads from the world, not from data


def study_true_values(study: dict[str, Any] | None) -> list[Any]:
    """Every true ARR statistic of the monitoring study's policies."""
    return [v for p in study["summary"]["policies"].values() for q in TRUE_ARR for v in (p[q] or {}).values()] if study else []


def monitoring_block(timeline: dict[str, Any] | None, study: dict[str, Any] | None) -> dict[str, Any] | None:
    if timeline is None:
        return None
    out: dict[str, Any] = {"timeline": timeline}
    if study is not None:
        s = study["summary"]
        out["study"] = {**{k: s[k] for k in ("detection", "false_alarms_per_year_null")},
                        "policies": {name: {(f"truth_{q}" if q in TRUE_ARR else q): v for q, v in p.items()}
                                     for name, p in s["policies"].items()},
                        "truth_best_policy": s["best_policy_by_mean_inc_arr"]}
        out["study_meta"] = {k: study["meta"].get(k) for k in ("scale", "reps", "alpha_per_weekly_look")}
    return out


def ci_block(deploy_report: dict[str, Any] | None, ci_run: str | None, promote_pr: str | None = None) -> dict[str, Any]:
    """What ran in CI, for the architecture tab. The Kubeflow pipeline is compiled in CI, never run."""
    base = {"ci_run": ci_run, "promote_pr": promote_pr, "kfp_executed": False}
    if deploy_report is None:
        return base
    load = deploy_report.get("load", {})
    return {**base, "deploy_run": deploy_report.get("run"), "image_id": deploy_report.get("image_id"),
            "model_version": deploy_report.get("model", {}).get("model_version"),
            "model_source": deploy_report.get("model", {}).get("source"),
            "p50_ms": load.get("p50_ms"), "p95_ms": load.get("p95_ms"), "requests": load.get("requests"),
            "errors": load.get("errors"), "load_route": load.get("route"), "smoke": deploy_report.get("smoke")}


def build(root, queue: dict[str, Any] | None, timeline: dict[str, Any] | None,
          deploy_report: dict[str, Any] | None = None, ci_run: str | None = None,
          promote_pr: str | None = None) -> dict[str, Any]:
    """data.json from the committed results under `root` and the blocks computed by
    scripts/export_app.py. Blocks whose study has not run are null, and the page says so."""
    from pathlib import Path

    res = Path(root) / "results"
    funnel = _read(res / "funnel.json")
    world = _read(res / "world_full.json") or {}
    rates = [r["opp90_rate"] for r in funnel["by_source"] if r.get("opp90_rate") is not None] if funnel else []
    study = _read(res / "monitoring.json")
    data = {"meta": {"world": world.get("world_id"), "n_accounts": world.get("n_accounts"),
                     "commit": (_read(res / "scoring.json") or {}).get("meta", {}).get("commit")},
            "funnel": funnel_block(funnel) if funnel else None,
            "queue": queue,
            "routing": routing_block(_read(res / "routing_grid.json")),
            "monitoring": monitoring_block(timeline, study),
            "holdout": holdout_block(300, float(np.median(rates)) if rates else 0.1),
            "ci": ci_block(deploy_report, ci_run, promote_pr)}
    clean = _clean(data)
    leaks = hidden_keys(clean) + truth_leaks(clean, known=study_true_values(study))
    if leaks:
        raise ValueError(f"hidden state outside truth_* keys: {leaks[:5]}")
    return data


def export(out, data: dict[str, Any]) -> int:
    """Write data.json; returns its size in bytes."""
    from pathlib import Path

    text = strict_json(data)
    Path(out).write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))

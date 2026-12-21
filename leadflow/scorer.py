"""The deployable lead scorer: the S2 model with its version, data hash and monitoring references,
and the one scoring function the CLI, the API and the DAGs call.

A scoring input is a lead feature row as `features.features_asof(..., level="lead")` returns it.
Missing fields, non-finite numbers, numbers outside `RANGES` and categories the model never saw are
scored as missing (the booster has a branch for missing values) and reported in a `warnings` list,
never as an error: one odd lead does not cost the rest of its batch.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .reasons import reasons
from .scoring import LEAD_CATS, LEAD_COUNTS

LEAD_NUMERIC_FIELDS = [*LEAD_COUNTS, "legacy_points", "lead_age_days", "days_since_touch", "account_calls_13w",
                       "log_employees", "active_13w", "customer", "open_opp"]
LEAD_FIELDS = ["lead_id", "account_id", *LEAD_CATS, *LEAD_NUMERIC_FIELDS]
SCORER_FILE = "scorer.joblib"
# What each number can be: counts, points and ages start at zero, flags stop at one, days_since_touch
# looks back 13 weeks, and 16 on the log scale is about 9 million employees.
RANGES: dict[str, tuple[float, float]] = {
    **dict.fromkeys([*LEAD_COUNTS, "legacy_points", "lead_age_days", "account_calls_13w"], (0.0, np.inf)),
    **dict.fromkeys(["active_13w", "customer", "open_opp"], (0.0, 1.0)),
    "days_since_touch": (0.0, 91.0), "log_employees": (0.0, 16.0)}
# days_since_touch is missing by design for a lead with no engagement in the 13-week window
MISSING_BY_DESIGN = {"days_since_touch"}


def complete_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Every lead field present: absent columns become missing, numbers become floats with non-finite
    and out-of-range values set missing, categories become strings or missing."""
    out = pd.DataFrame(index=range(len(X)))
    Xr = X.reset_index(drop=True)
    for c in LEAD_FIELDS:
        v = Xr[c] if c in Xr else pd.Series([None] * len(Xr))
        if c in LEAD_NUMERIC_FIELDS:
            num = pd.to_numeric(v, errors="coerce").astype(float)
            out[c] = num.where(np.isfinite(num) & num.between(*RANGES[c]))
        else:
            out[c] = v.where(v.notna(), None).map(lambda s: None if s is None else str(s)).astype(object)
    return out


def input_warnings(X: pd.DataFrame, raw: pd.DataFrame, cats: dict[str, list[str]], numeric: list[str]) -> list[list[str]]:
    """Per row, what the scorer had to treat as missing. `X` is the completed frame, `raw` the input
    as sent (to tell an absent number from one that cannot be used)."""
    raw = raw.reset_index(drop=True)
    n = len(X)
    out: list[list[str]] = [[] for _ in range(n)]
    acc = X.account_id.isna().to_numpy()
    for i in np.flatnonzero(acc):
        out[i].append("No account match: scored on lead-level features; the account score is the lead score.")
    role = X.role_family
    no_title = (role.isna() | (role == "unknown")).to_numpy()
    for i in np.flatnonzero(no_title):
        out[i].append("Job title missing: scored with the role unknown.")
    for c, levels in cats.items():
        v = X[c]
        known = set(levels)
        for i in range(n):
            s = v.iloc[i]
            if c == "role_family" and no_title[i]:
                continue
            if s is None:
                if c != "naics2" or not acc[i]:
                    out[i].append(f"{c} missing: scored as missing.")
            elif s not in known:
                out[i].append(f"Unseen {c} '{s}': scored as missing.")
    for c in numeric:
        sent_num = pd.to_numeric(raw[c], errors="coerce").astype(float) if c in raw else pd.Series(np.nan, index=X.index)
        outside = (np.isfinite(sent_num) & X[c].isna()).to_numpy()
        for i in np.flatnonzero(outside):
            out[i].append(f"{c} {sent_num.iloc[i]:g} is out of range: scored as missing.")
        if c in MISSING_BY_DESIGN:
            continue
        miss = X[c].isna().to_numpy() & ~outside
        if c == "log_employees":
            miss = miss & ~acc
        for i in np.flatnonzero(miss):
            sent = raw[c].iloc[i] if c in raw else None
            bad = sent is not None and not pd.isna(sent)
            out[i].append(f"{c} {'is not a finite number' if bad else 'missing'}: scored as missing.")
    return out


def frame_hash(df: pd.DataFrame) -> str:
    """Short content hash of a training frame (row values and column names, order kept)."""
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


@dataclass
class LeadScorer:
    """S2 with what serving and monitoring need: the version string shown by the API, the training
    cut, the hash of the training rows, and the monitors' references fixed at deployment."""

    model: Any
    version: str
    trained_through: str
    data_hash: str
    deployed: str = ""
    reference: dict[str, Any] = field(default_factory=dict)

    def score_frame(self, X: pd.DataFrame, top_reasons: int = 3) -> pd.DataFrame:
        """lead_id, account_id, score (chance of an opportunity on the lead's account within 90
        days), reasons and warnings, in input order."""
        F = complete_frame(X)
        if len(F) == 0:
            return pd.DataFrame({"lead_id": [], "account_id": [], "score": [], "reasons": [], "warnings": []})
        p = np.clip(self.model.predict(F).to_numpy(dtype=float), 0.0, 1.0)
        return pd.DataFrame({"lead_id": F.lead_id.to_numpy(), "account_id": F.account_id.to_numpy(),
                             "score": p, "reasons": reasons(self.model, F, top_reasons),
                             "warnings": input_warnings(F, X, self.model.cats, self.model.numeric)})

    def info(self) -> dict[str, str]:
        return {"model_version": self.version, "data_hash": self.data_hash, "trained_through": self.trained_through,
                "deployed": self.deployed}


def save_scorer(scorer: LeadScorer, folder: Path) -> Path:
    """Write the scorer where an MLflow model folder keeps it (artifacts/scorer.joblib)."""
    import joblib

    path = Path(folder) / "artifacts" / SCORER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scorer, path)
    return path


def load_scorer(path: Path | str) -> LeadScorer:
    """Load a scorer from an MLflow model folder, a zip of one (the release asset) or the joblib file."""
    import joblib

    p = Path(path)
    if p.suffix == ".zip":
        import tempfile
        import zipfile

        tmp = Path(tempfile.mkdtemp(prefix="lead_scorer_"))
        with zipfile.ZipFile(p) as z:
            z.extractall(tmp)
        p = tmp
    if p.is_dir():
        found = sorted(p.rglob(SCORER_FILE))
        if not found:
            raise FileNotFoundError(f"{path}: no {SCORER_FILE} inside")
        p = found[0]
    obj = joblib.load(p)
    if not isinstance(obj, LeadScorer):
        raise TypeError(f"{path}: not a LeadScorer")
    return obj

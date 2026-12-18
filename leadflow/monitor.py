"""Drift and performance monitors for a model whose labels arrive late.

Each monitor takes a reference and a current window and returns a `MonitorState`. A window with too
little data returns status "insufficient_data", no alarm and no value, never NaN.

- M1 input drift: PSI and Jensen-Shannon per feature, a chi-square test per feature on the binned
  counts, Benjamini-Hochberg across features; alarm when a feature is significant and its PSI is
  at least `psi_min`.
- M2 score drift: PSI and a Kolmogorov-Smirnov test of the scores.
- M3 data quality: schema, missing share, new categories, volume and freshness.
- M4 estimated performance without labels: the average confidence of the top of the list
  (expected precision; Kivimaki et al. 2025) against the same estimate on the reference weeks.
- M5 sequential risk on partial labels: a time-uniform confidence sequence on the miss rate of
  the top of the list against the source risk (Podkopaev and Ramdas 2022), by segment if given.
- M6 matured labels: AUC at 90 days, and observed over expected by sector relative to the pooled
  observed over expected (a drift that hits a few sectors breaks their calibration while the pooled
  ranking barely moves).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency, ks_2samp

_EPS = 1e-4


@dataclass
class MonitorState:
    name: str
    day: date
    value: float | None
    alarm: bool
    status: Literal["ok", "alarm", "insufficient_data"]
    detail: dict[str, Any] = field(default_factory=dict)


def _state(name: str, day: date, value: float | None, alarm: bool, detail: dict | None = None) -> MonitorState:
    return MonitorState(name, day, None if value is None else float(value), bool(alarm), "alarm" if alarm else "ok",
                        detail or {})


def _insufficient(name: str, day: date, detail: dict | None = None) -> MonitorState:
    return MonitorState(name, day, None, False, "insufficient_data", detail or {})


def _bins(ref: np.ndarray, cur: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    nb = len(edges) + 1
    cr = np.bincount(np.searchsorted(edges, ref, side="left"), minlength=nb)
    cc = np.bincount(np.searchsorted(edges, cur, side="left"), minlength=nb)
    return cr, cc


def _psi_counts(cr: np.ndarray, cc: np.ndarray) -> float:
    pr, pc = np.maximum(cr / cr.sum(), _EPS), np.maximum(cc / cc.sum(), _EPS)
    return float(np.sum((pc - pr) * np.log(pc / pr)))


def _js_counts(cr: np.ndarray, cc: np.ndarray) -> float:
    pr, pc = cr / cr.sum(), cc / cc.sum()
    m = (pr + pc) / 2

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * kl(pr, m) + 0.5 * kl(pc, m)


def _chi2_p(cr: np.ndarray, cc: np.ndarray, n_eff: float | None = None) -> float:
    """Chi-square homogeneity test of the two binned samples. `n_eff` rescales the reference counts
    to an effective sample size, for a reference that stacks repeated snapshots of the same units."""
    r = cr.astype(float) * (n_eff / cr.sum() if n_eff else 1.0)
    keep = (r + cc) > 0
    if keep.sum() < 2:
        return 1.0
    return float(chi2_contingency(np.vstack([r[keep], cc[keep]]), correction=False)[1])


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Population stability index of `cur` against `ref`.

    Bin edges are the inner quantiles of `ref`; repeated edges (count features with many zeros) are
    merged, so a value equal to an edge falls in the bin to its left. Missing values are left out:
    missingness is a data-quality monitor of its own.
    """
    r = pd.Series(ref, dtype=float).dropna().to_numpy()
    c = pd.Series(cur, dtype=float).dropna().to_numpy()
    if len(r) == 0 or len(c) == 0:
        return float("nan")
    return _psi_counts(*_bins(r, c, bins))


def js_divergence(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Jensen-Shannon divergence (base 2, between 0 and 1) on the same bins as `psi`."""
    r = pd.Series(ref, dtype=float).dropna().to_numpy()
    c = pd.Series(cur, dtype=float).dropna().to_numpy()
    if len(r) == 0 or len(c) == 0:
        return float("nan")
    return _js_counts(*_bins(r, c, bins))


def segment_oe(y: pd.Series, p: pd.Series, segment: pd.Series) -> pd.Series:
    """Observed over expected by segment: sum of outcomes over sum of predicted probabilities.

    A drift that hits a few segments can leave the pooled ranking (AUC) almost unchanged while the
    calibration of the hit segments breaks; this is the matured-label view of that.
    """
    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float),
                       "s": np.asarray(segment)})
    g = df.groupby("s", sort=True)[["y", "p"]].sum()
    return g.y / g.p


def bh(pvals, alpha: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg: which of the hypotheses are rejected at false discovery rate `alpha`."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    passed = p[order] <= alpha * np.arange(1, n + 1) / n
    out = np.zeros(n, dtype=bool)
    if passed.any():
        out[order[: np.flatnonzero(passed).max() + 1]] = True
    return out


def _is_cat(s: pd.Series) -> bool:
    return s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s.dtype)


@dataclass
class M1Profile:
    """Reference bins of each feature, computed once: numeric edges and counts, or category counts."""

    n: int
    numeric: dict[str, tuple[np.ndarray, np.ndarray]]
    categorical: dict[str, pd.Series]


def m1_profile(reference: pd.DataFrame, features: list[str] | None = None, bins: int = 10) -> M1Profile:
    cols = features or list(reference.columns)
    num, cat = {}, {}
    for c in cols:
        r = reference[c]
        if _is_cat(r):
            cat[c] = r.dropna().astype(str).value_counts()
        else:
            rv = r.astype(float).dropna().to_numpy()
            if len(rv) == 0:
                continue
            edges = np.unique(np.quantile(rv, np.linspace(0, 1, bins + 1)[1:-1]))
            num[c] = (edges, np.bincount(np.searchsorted(edges, rv, side="left"), minlength=len(edges) + 1))
    return M1Profile(len(reference), num, cat)


def m1_input_drift(reference: pd.DataFrame | M1Profile, current: pd.DataFrame, day: date,
                   features: list[str] | None = None, alpha: float = 0.05, psi_min: float = 0.10, min_n: int = 200,
                   bins: int = 10, reference_n_eff: float | None = None) -> MonitorState:
    """Input drift per feature: numeric features on the reference's quantile bins, categorical ones
    (object, string or category columns) on the union of their categories. `reference_n_eff` is the
    effective size of a reference made of stacked weekly snapshots (one week's worth of units)."""
    prof = reference if isinstance(reference, M1Profile) else m1_profile(reference, features, bins)
    if prof.n < min_n or len(current) < min_n:
        return _insufficient("m1", day, {"n_reference": prof.n, "n_current": len(current)})
    cols = features or [c for c in [*prof.numeric, *prof.categorical] if c in current.columns]
    rows = []
    for c in cols:
        s = current[c]
        if c in prof.categorical:
            rc = prof.categorical[c]
            sc = s.dropna().astype(str).value_counts()
            cats = sorted(set(rc.index) | set(sc.index))
            cr, cc = rc.reindex(cats, fill_value=0).to_numpy(), sc.reindex(cats, fill_value=0).to_numpy()
        elif c in prof.numeric:
            edges, cr = prof.numeric[c]
            sv = s.astype(float).dropna().to_numpy()
            if len(sv) == 0:
                continue
            cc = np.bincount(np.searchsorted(edges, sv, side="left"), minlength=len(edges) + 1)
        else:
            continue
        if cr.sum() == 0 or cc.sum() == 0:
            continue
        rows.append((c, _psi_counts(cr, cc), _js_counts(cr, cc), _chi2_p(cr, cc, reference_n_eff)))
    if not rows:
        return _insufficient("m1", day)
    rej = bh([x[3] for x in rows], alpha)
    detail: dict[str, Any] = {c: {"psi": p_, "js": j, "p": pv, "reject": bool(rj)}
                              for (c, p_, j, pv), rj in zip(rows, rej, strict=True)}
    drifted = [c for (c, p_, _, _), rj in zip(rows, rej, strict=True) if rj and p_ >= psi_min]
    detail["drifted"] = drifted
    return _state("m1", day, max(x[1] for x in rows), bool(drifted), detail)


def m2_score_drift(reference_scores, current_scores, day: date, alpha: float = 0.05, psi_min: float = 0.10,
                   min_n: int = 200) -> MonitorState:
    r = np.asarray(reference_scores, dtype=float)
    c = np.asarray(current_scores, dtype=float)
    r, c = r[np.isfinite(r)], c[np.isfinite(c)]
    if len(r) < min_n or len(c) < min_n:
        return _insufficient("m2", day, {"n_reference": len(r), "n_current": len(c)})
    v = _psi_counts(*_bins(r, c, 10))
    p = float(ks_2samp(r, c).pvalue)
    return _state("m2", day, v, p < alpha and v >= psi_min, {"ks_p": p})


def m3_data_quality(reference: pd.DataFrame, current: pd.DataFrame, day: date, required: list[str] | None = None,
                    volume_reference: float | None = None, volume_current: float | None = None,
                    last_event: date | None = None, max_missing_rise: float = 0.10, new_category_share: float = 0.05,
                    volume_band: tuple[float, float] = (0.75, 1.33), max_staleness_days: int = 7,
                    min_n: int = 30) -> MonitorState:
    """Data quality of the newest records against the reference: required columns present; missing
    share risen by more than `max_missing_rise`; a category unseen in the reference above
    `new_category_share`; volume outside `volume_band` of the reference; newest record older than
    `max_staleness_days`. The value is the number of failed checks."""
    if len(current) < min_n or len(reference) < min_n:
        return _insufficient("m3", day, {"n_reference": len(reference), "n_current": len(current)})
    failed: dict[str, Any] = {}
    missing_cols = [c for c in (required or []) if c not in current.columns]
    if missing_cols:
        failed["schema"] = missing_cols
    for c in reference.columns:
        if c not in current.columns:
            continue
        rise = float(current[c].isna().mean() - reference[c].isna().mean())
        if rise > max_missing_rise:
            failed[f"missing:{c}"] = rise
        if _is_cat(reference[c]):
            seen = set(reference[c].dropna().astype(str))
            new = current[c].dropna().astype(str)
            share = float((~new.isin(seen)).mean()) if len(new) else 0.0
            if share > new_category_share:
                failed[f"new_category:{c}"] = share
    if volume_reference and volume_current is not None:
        ratio = volume_current / volume_reference
        if not volume_band[0] <= ratio <= volume_band[1]:
            failed["volume"] = ratio
    if last_event is not None and (pd.Timestamp(day) - pd.Timestamp(last_event)).days > max_staleness_days:
        failed["freshness"] = (pd.Timestamp(day) - pd.Timestamp(last_event)).days
    return _state("m3", day, len(failed), bool(failed), {"failed": failed})


def top_index(pred, share: float) -> np.ndarray:
    """Positions of the top `share` of `pred` (at least one), ties in input order."""
    p = np.asarray(pred, dtype=float)
    n = max(1, int(round(share * len(p))))
    return np.argsort(-p, kind="mergesort")[:n]


def expected_precision(pred, share: float = 0.10) -> float:
    """Expected precision of the top `share` from calibrated probabilities: their average."""
    p = np.asarray(pred, dtype=float)
    return float(p[top_index(p, share)].mean())


def m4_estimated_performance(reference_chunks, current_pred, day: date, top_share: float = 0.10,
                             n_sd: float = 3.0, min_n: int = 200) -> MonitorState:
    """Expected precision of the top `top_share` from the model's own calibrated probabilities
    (average confidence; Kivimaki et al. 2025), against the same estimate on the reference chunks
    (one per reference week): alarm when it falls below their mean minus `n_sd` standard deviations.
    It cannot see a change in the outcome given the inputs: the model's confidence does not move."""
    chunks = [np.asarray(c, dtype=float) for c in reference_chunks if len(c) >= min_n]
    cp = np.asarray(current_pred, dtype=float)
    if len(chunks) < 2 or len(cp) < min_n:
        return _insufficient("m4", day, {"n_chunks": len(chunks), "n_current": len(cp)})
    ref = np.array([expected_precision(c, top_share) for c in chunks])
    est = expected_precision(cp, top_share)
    lo = float(ref.mean() - n_sd * ref.std(ddof=1))
    return _state("m4", day, est, est < lo, {"reference_mean": float(ref.mean()), "lower": lo})


def _cs_radius(n: int, alpha: float, rho: float = 10.0) -> float:
    """Time-uniform radius for the mean of n losses in [0, 1] (normal-mixture boundary for
    1/2-sub-Gaussian increments; Howard et al. 2021): valid at every n simultaneously."""
    v = n / 4.0
    return math.sqrt(2 * (v + rho) * math.log(math.sqrt((v + rho) / rho) / alpha)) / n


def m5_sequential_risk(source_loss, target_loss, day: date, segment_source=None, segment_target=None,
                       alpha: float = 0.05, tol: float = 0.0, min_n: int = 50) -> MonitorState:
    """Harmful-shift alarm (Podkopaev and Ramdas 2022): the lower confidence-sequence bound of the
    target risk (all target losses since monitoring started) exceeds the upper bound of the source
    risk plus `tol`. Losses are in [0, 1]. With segments, each segment with at least `min_n`
    losses on both sides is tracked, alpha split across segments and the pooled stream."""
    s = np.asarray(source_loss, dtype=float)
    t = np.asarray(target_loss, dtype=float)
    groups: list[tuple[str, np.ndarray, np.ndarray]] = [("all", s, t)]
    if segment_source is not None and segment_target is not None:
        ss, st = np.asarray(segment_source).astype(str), np.asarray(segment_target).astype(str)
        groups += [(g, s[ss == g], t[st == g]) for g in sorted(set(ss) & set(st))]
    groups = [g for g in groups if len(g[1]) >= min_n and len(g[2]) >= min_n]
    if not groups:
        return _insufficient("m5", day, {"n_source": len(s), "n_target": len(t)})
    a = alpha / len(groups)
    detail: dict[str, Any] = {}
    hit = []
    for g, sg, tg in groups:
        src_hi = sg.mean() + _cs_radius(len(sg), a / 2)
        tgt_lo = tg.mean() - _cs_radius(len(tg), a / 2)
        detail[g] = {"source_risk": float(sg.mean()), "target_risk": float(tg.mean()),
                     "source_upper": float(src_hi), "target_lower": float(tgt_lo), "n_target": int(len(tg))}
        if tgt_lo > src_hi + tol:
            hit.append(str(g))
    detail["alarm_segments"] = hit
    return _state("m5", day, float(t.mean()), bool(hit), detail)


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def _auc_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Standard error of an AUC (Hanley and McNeil 1982)."""
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    v = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return float(np.sqrt(max(v, 0.0)))


def auc_drop_test(ref_y, ref_p, y, p, auc_drop: float = 0.05, alpha: float = 0.05) -> dict[str, Any]:
    """Has the AUC fallen? Alarm when it fell by at least `auc_drop` and by more than the two-sided
    `alpha` critical value times the standard error of the difference (two independent windows)."""
    from scipy.stats import norm

    ry, rp, yy, pp = (np.asarray(x, dtype=float) for x in (ref_y, ref_p, y, p))
    a0, a1 = _auc(ry, rp), _auc(yy, pp)
    if a0 is None or a1 is None:
        return {"alarm": False, "reference_auc": a0, "auc": a1, "z": None}
    se = np.hypot(_auc_se(a0, int(ry.sum()), int(len(ry) - ry.sum())), _auc_se(a1, int(yy.sum()), int(len(yy) - yy.sum())))
    z = (a0 - a1) / se if se > 0 else 0.0
    return {"alarm": bool(a0 - a1 >= auc_drop and z > norm.ppf(1 - alpha / 2)), "reference_auc": a0, "auc": a1,
            "z": float(z)}


def _rate_ratio_p(o1: float, e1: float, o0: float, e0: float) -> float:
    """Two-sided exact test that two Poisson counts with exposures e1, e0 share one rate: given
    o1 + o0, o1 is binomial with success chance e1 / (e1 + e0)."""
    from scipy.stats import binomtest

    n = int(round(o1 + o0))
    if n == 0:
        return 1.0
    return float(binomtest(int(round(o1)), n, e1 / (e1 + e0)).pvalue)


def m6_matured(pred, y, segment, day: date, ref_pred=None, ref_y=None, ref_segment=None,
               alpha: float = 0.05, tol: float = 0.25, auc_drop: float = 0.05,
               min_expected: float = 10.0) -> MonitorState:
    """Matured labels: AUC against the reference window's AUC (`auc_drop_test`), and the
    calibration of each segment: observed over expected relative to the pooled observed over
    expected. With a reference window, each segment's ratio is compared with its own ratio there
    (exact test for two Poisson rates); without one, with 1 (exact Poisson interval). Alpha is split
    across the segments with at least `min_expected` expected events in each window. Alarm when a
    segment's change is significant and its size is beyond `tol` (ratio of ratios outside
    [1 - tol, 1 / (1 - tol)]). The value is the lowest segment ratio of ratios."""
    p, yy, sg = np.asarray(pred, dtype=float), np.asarray(y, dtype=float), np.asarray(segment).astype(str)
    ok = np.isfinite(p) & np.isfinite(yy)
    p, yy, sg = p[ok], yy[ok], sg[ok]
    if p.sum() < min_expected or yy.sum() < 1:
        return _insufficient("m6", day, {"expected": float(p.sum()), "observed": float(yy.sum())})
    cur = pd.DataFrame({"y": yy, "p": p * yy.sum() / p.sum(), "s": sg}).groupby("s")[["y", "p"]].sum()
    if ref_pred is not None:
        rp, ry = np.asarray(ref_pred, dtype=float), np.asarray(ref_y, dtype=float)
        rs = np.asarray(ref_segment).astype(str)
        rk = np.isfinite(rp) & np.isfinite(ry)
        rp, ry, rs = rp[rk], ry[rk], rs[rk]
        ref = pd.DataFrame({"y": ry, "p": rp * ry.sum() / max(rp.sum(), 1e-12), "s": rs}).groupby("s")[["y", "p"]].sum()
        both = cur.join(ref, lsuffix="_c", rsuffix="_r", how="inner")
        both = both[(both.p_c >= min_expected) & (both.p_r >= min_expected) & (both.y_r > 0)]
    else:
        both = cur[cur.p >= min_expected].rename(columns={"y": "y_c", "p": "p_c"}).assign(y_r=np.nan, p_r=np.nan)
    detail: dict[str, Any] = {"auc": _auc(yy, p), "reference_auc": None}
    alarms: list[str] = []
    ratios: dict[str, dict[str, float]] = {}
    a = alpha / max(len(both), 1)
    for s_, r in both.iterrows():
        oc, ec = float(r.y_c), float(r.p_c)
        if ref_pred is not None:
            rr = (oc / ec) / (float(r.y_r) / float(r.p_r))
            pv = _rate_ratio_p(oc, ec, float(r.y_r), float(r.p_r))
        else:
            rr = oc / ec
            lo = float(chi2.ppf(a / 2, 2 * oc) / (2 * ec)) if oc > 0 else 0.0
            hi = float(chi2.ppf(1 - a / 2, 2 * oc + 2) / (2 * ec))
            pv = 0.0 if (hi < 1 or lo > 1) else 1.0
        ratios[str(s_)] = {"ratio": rr, "p": pv, "observed": oc, "expected": ec}
        if pv < a and not (1 - tol) <= rr <= 1 / (1 - tol):
            alarms.append(str(s_))
    detail["segments"], detail["alarm_segments"] = ratios, list(alarms)
    if ref_pred is not None:
        t = auc_drop_test(ry, rp, yy, p, auc_drop, alpha)
        detail["reference_auc"], detail["auc_z"] = t["reference_auc"], t["z"]
        if t["alarm"]:
            alarms.append("auc")
            detail["alarm_segments"].append("auc")
    value = min((v["ratio"] for v in ratios.values()), default=None)
    return _state("m6", day, value, bool(alarms), detail)

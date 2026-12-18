"""UCI Bank Marketing (Moro, Cortez and Rita 2014): real data for temporal validation and real drift.

`bank-additional-full.csv` has 41,188 phone contacts of a Portuguese bank, ordered by date from May
2008 to November 2010, with the month of each contact but not its year. The year is rebuilt from
the row order: each time the month goes back, a year has passed. `duration` (length of the call) is
known only after the call and is dropped, as the documentation asks. The bank chose whom to call, so
the effect of a call is not identified here and no uplift is estimated on these data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                      "dec"], start=1)}
FIRST_YEAR = 2008
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "day_of_week", "poutcome"]
CLIENT = ["age", "job", "marital", "education", "default", "housing", "loan"]
CAMPAIGN = ["contact", "day_of_week", "campaign", "pdays", "previous", "poutcome"]
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
FEATURES = CLIENT + CAMPAIGN + MACRO
URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
DOI = "10.24432/C5K306"
PAPER_DOI = "10.1016/j.dss.2014.03.001"


def bank_file(folder: Path) -> Path | None:
    p = Path(folder) / "bank-additional-full.csv"
    return p if p.exists() else None


def month_index(months: pd.Series, first_year: int = FIRST_YEAR) -> pd.Series:
    """Calendar month ("YYYY-MM") of rows ordered by date that carry only the month name."""
    m = months.str.lower().map(MONTHS).astype(int)
    year = first_year + (m < m.shift(fill_value=m.iloc[0])).cumsum()
    return year.astype(str) + "-" + m.map("{:02d}".format)


def load_bank(path: Path) -> pd.DataFrame:
    """The contacts in file order, with `duration` dropped, `y` as 0/1, `period` the calendar month
    and `row` the position in the file."""
    df = pd.read_csv(path, sep=";")
    df = df.drop(columns=["duration"])
    df["y"] = (df.y == "yes").astype(int)
    df["period"] = pd.PeriodIndex(month_index(df.month), freq="M")
    df["row"] = np.arange(len(df))
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def _model(seed: int, n_jobs: int = 4):
    """LightGBM on the features (categories native) with isotonic calibration cross-fitted in 3 folds."""
    import lightgbm as lgb
    from sklearn.calibration import CalibratedClassifierCV

    base = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=n_jobs,
                              verbose=-1)
    return CalibratedClassifierCV(base, method="isotonic", cv=3)


def _auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p))


def temporal_vs_shuffled(df: pd.DataFrame, train_share: float = 0.70, reps: int = 20, seed: int = 0,
                         n_jobs: int = 4) -> dict:
    """AUC when the first `train_share` of the rows (in time order) trains and the rest tests,
    against the same sizes split at random (`reps` splits)."""
    n = int(round(train_share * len(df)))
    X, y = df[FEATURES], df.y.to_numpy()
    m = _model(seed, n_jobs).fit(X.iloc[:n], y[:n])
    temporal = _auc(y[n:], m.predict_proba(X.iloc[n:])[:, 1])
    rng = np.random.default_rng(seed)
    shuffled = []
    for r in range(reps):
        idx = rng.permutation(len(df))
        tr, te = idx[:n], idx[n:]
        mr = _model(seed + r + 1, n_jobs).fit(X.iloc[tr], y[tr])
        shuffled.append(_auc(y[te], mr.predict_proba(X.iloc[te])[:, 1]))
    s = np.array(shuffled)
    return {"train_share": train_share, "train_rows": n, "test_rows": len(df) - n,
            "train_months": [str(df.period.iloc[0]), str(df.period.iloc[n - 1])],
            "test_months": [str(df.period.iloc[n]), str(df.period.iloc[-1])],
            "test_rate_temporal": float(y[n:].mean()), "train_rate_temporal": float(y[:n].mean()),
            "auc_temporal": temporal, "auc_shuffled": {"mean": float(s.mean()), "sd": float(s.std(ddof=1)),
                                                       "mcse": float(s.std(ddof=1) / np.sqrt(reps)), "reps": reps},
            "gap": float(s.mean() - temporal)}


def calibration_broken(y, p, alpha: float, tol: float = 0.25, min_expected: float = 10.0) -> dict:
    """Pooled observed over expected of a month, with an exact Poisson interval at `alpha`: broken
    when the interval lies wholly outside [1 - tol, 1 / (1 - tol)]."""
    from scipy.stats import chi2

    o, e = float(np.sum(y)), float(np.sum(p))
    if e < min_expected:
        return {"oe": None, "broken": False, "status": "insufficient_data"}
    lo = float(chi2.ppf(alpha / 2, 2 * o) / (2 * e)) if o > 0 else 0.0
    hi = float(chi2.ppf(1 - alpha / 2, 2 * o + 2) / (2 * e))
    return {"oe": o / e, "lo": lo, "hi": hi, "broken": bool(hi < 1 - tol or lo > 1 / (1 - tol)), "status": "ok"}


def _quality_frame(d: pd.DataFrame) -> pd.DataFrame:
    """Client and campaign columns with the file's "unknown" as missing, for the data-quality check."""
    q = d[CLIENT + CAMPAIGN].copy()
    for c in q.columns:
        if isinstance(q[c].dtype, pd.CategoricalDtype):
            q[c] = q[c].astype(object).where(q[c].astype(object) != "unknown")
    return q


def monitor_from(df: pd.DataFrame, origin: pd.Period, alpha: float, top_share: float = 0.10, seed: int = 0,
                 n_jobs: int = 4) -> dict:
    """Deploy on `origin` a model trained on every earlier month and run the six monitors on each
    later month with data. Labels of a month are read one month later (M5, M6, calibration)."""
    from sklearn.model_selection import cross_val_predict

    from .monitor import (
        m1_input_drift,
        m1_profile,
        m2_score_drift,
        m3_data_quality,
        m4_estimated_performance,
        m5_sequential_risk,
        m6_matured,
        top_index,
    )

    train, later = df[df.period < origin], df[df.period >= origin]
    X, y = train[FEATURES], train.y.to_numpy()
    model = _model(seed, n_jobs).fit(X, y)
    oof = cross_val_predict(_model(seed, n_jobs), X, y, cv=3, method="predict_proba")[:, 1]
    ref_scores = model.predict_proba(X)[:, 1]
    prof = m1_profile(train[FEATURES], FEATURES)
    chunks = [ref_scores[(train.period == p).to_numpy()] for p in train.period.unique()]
    top = top_index(oof, top_share)
    src_loss, src_seg = 1.0 - y[top], train.contact.astype(str).to_numpy()[top]
    ref_q, ref_vol = _quality_frame(train), float(train.groupby("period").size().mean())
    months: list[dict[str, Any]] = []
    tl: list[np.ndarray] = []
    tg: list[np.ndarray] = []
    for per, g in later.groupby("period", sort=True):
        p = model.predict_proba(g[FEATURES])[:, 1]
        day = per.start_time.date()
        cal = calibration_broken(g.y.to_numpy(), p, alpha)
        top_g = top_index(p, top_share)
        tl.append(1.0 - g.y.to_numpy()[top_g])
        tg.append(g.contact.astype(str).to_numpy()[top_g])
        st = [m1_input_drift(prof, g[FEATURES], day, alpha=alpha),
              m2_score_drift(ref_scores, p, day, alpha=alpha),
              m3_data_quality(ref_q, _quality_frame(g), day, required=CLIENT + CAMPAIGN, volume_reference=ref_vol,
                              volume_current=float(len(g))),
              m4_estimated_performance(chunks, p, day, top_share),
              m5_sequential_risk(src_loss, np.concatenate(tl), day, src_seg, np.concatenate(tg)),
              m6_matured(p, g.y.to_numpy(), g.contact.astype(str).to_numpy(), day, oof, y,
                         train.contact.astype(str).to_numpy(), alpha=alpha)]
        months.append({"month": str(per), "n": int(len(g)), "rate": float(g.y.mean()), "mean_pred": float(p.mean()),
                       "auc": _auc(g.y, p) if g.y.nunique() == 2 else None, "calibration": cal,
                       **{s.name: {"status": s.status, "value": s.value,
                                   "why": s.detail.get("drifted") or s.detail.get("failed") or s.detail.get("alarm_segments")}
                          for s in st}})
    order = [m["month"] for m in months]
    brk: str | None = next((m["month"] for m in months if m["calibration"]["broken"]), None)
    first: dict[str, str | None] = {k: next((m["month"] for m in months if m[k]["status"] == "alarm"), None)
             for k in ("m1", "m2", "m3", "m4", "m5", "m6")}

    label_lag = {"m5": 1, "m6": 1}   # an alarm on month t's labels is seen a month after month t

    def warning(k: str, a: str | None) -> int | None:
        """Months from the month a monitor's alarm is seen to the month calibration broke."""
        if a is None or brk is None:
            return None
        return (pd.Period(brk, "M") - pd.Period(a, "M")).n - label_lag.get(k, 0)

    return {"origin": str(origin), "train_rows": int(len(train)), "train_rate": float(y.mean()),
            "months_monitored": order, "calibration_broke": brk, "first_alarm": first,
            "months_of_warning": {k: warning(k, v) for k, v in first.items()}, "months": months}


def bank_temporal(df: pd.DataFrame, alpha: float, min_train_rows: int = 5000, seed: int = 0, n_jobs: int = 4) -> dict:
    """Use 1: temporal against shuffled AUC. Use 2: the monitors month by month from every possible
    deployment month (each month with data whose earlier months hold at least `min_train_rows`
    contacts and that has a later month), so no single deployment date is chosen after the fact."""
    periods = sorted(df.period.unique())
    counts = df.groupby("period").size()
    origins = [p for p in periods[1:-1] if counts[counts.index < p].sum() >= min_train_rows]
    runs = [monitor_from(df, o, alpha, seed=seed, n_jobs=n_jobs) for o in origins]
    return {"temporal_vs_shuffled": temporal_vs_shuffled(df, seed=seed, n_jobs=n_jobs), "origins": runs}

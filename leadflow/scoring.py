"""Lead and account scoring: the legacy points rule (S0), a points-table logistic model (S1),
gradient boosting with isotonic calibration (S2) and a discrete-time hazard model (S3)."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Any, Literal, Protocol

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from .anchors import load_firms
from .world import FEATURES

LGBM_PARAMS: dict[str, Any] = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1)


@lru_cache(maxsize=1)
def _sectors() -> tuple[str, ...]:
    return tuple(sorted(load_firms().naics2.astype(str).unique()))


def account_features(eligible: pd.DataFrame) -> pd.DataFrame:
    """Model inputs from the eligible frame: engagement counts, size and sector.

    Sector is a categorical with the fixed SUSB sector list, so an unseen code becomes missing
    instead of shifting the category codes.
    """
    X = eligible[FEATURES].astype(float).copy()
    X["log_employees"] = np.log(eligible.employees.astype(float).clip(lower=1))
    X["naics2"] = pd.Categorical(eligible.naics2.astype(str), categories=list(_sectors()))
    return X.set_axis(eligible.index)


def s0_score(eligible: pd.DataFrame) -> pd.Series:
    """Legacy rule: the highest lead points in the account."""
    return eligible.points.astype(float)


@dataclass
class LgbmFit:
    model: lgb.LGBMClassifier
    columns: list[str]

    def predict(self, X: pd.DataFrame) -> pd.Series:
        p = np.asarray(self.model.predict_proba(X[self.columns]))[:, 1]
        return pd.Series(p, index=X.index, name="p")


def fit_lgbm(X: pd.DataFrame, y: pd.Series, seed: int, n_jobs: int = 4) -> LgbmFit:
    """S2: LightGBM classifier on a binary label."""
    model = lgb.LGBMClassifier(**LGBM_PARAMS, random_state=seed, n_jobs=n_jobs)
    model.fit(X, np.asarray(y, dtype=int))
    return LgbmFit(model, list(X.columns))


def lift_at_k(score: pd.Series, outcome: pd.Series, k: int) -> float:
    """Mean outcome among the top k by score, over the mean outcome of all. Ties keep input order."""
    o = outcome.reindex(score.index).to_numpy(dtype=float)
    base = o.mean()
    if len(o) == 0 or base <= 0:
        return float("nan")
    top = np.argsort(-score.to_numpy(dtype=float), kind="mergesort")[: min(k, len(o))]
    return float(o[top].mean() / base)


# ============================================================================ lead scoring S0 to S3
LEAD_COUNTS = ["sessions_4w", "sessions_13w", "pricing_4w", "pricing_13w", "docs_13w", "demo_trial_13w",
               "map_visits_13w", "email_clicks_13w", "email_opens_13w", "forms_13w", "webinars_13w", "downloads_13w"]
LEAD_NUMERIC = [*LEAD_COUNTS, "legacy_points", "lead_age_days", "days_since_touch", "account_calls_13w",
                "log_employees", "active_13w", "customer"]
LEAD_CATS = ["role_family", "lead_source", "naics2"]
NO_TOUCH_DAYS = 3650.0   # days since touch for a lead with no engagement in the window
S3_CUTS = (0, 30, 60, 90)
HORIZON_DAYS = 90


class Scorer(Protocol):
    name: str

    def predict(self, X: pd.DataFrame) -> pd.Series: ...


def monthly_dates(start: date, end: date) -> list[date]:
    """The first Monday of each month from `start` to `end`: the dates lead snapshots are scored on."""
    out = []
    for m in pd.period_range(start, end, freq="M"):
        d = m.start_time
        d = d + pd.Timedelta(days=(7 - d.weekday()) % 7)
        if pd.Timestamp(start) <= d <= pd.Timestamp(end):
            out.append(d.date())
    return out


LABELS_SQL = """
with
dates as (select unnest($dates) as as_of),
leads as (
    select l.lead_id, l.created_at,
           coalesce(case when l.converted_at < $cut then l.converted_account_id end, m.account_id) as account_id
    from stg_crm_lead l left join lead_account_match m using (lead_id)
    where l.created_at < $cut
),
pairs as (
    select d.as_of, l.lead_id, l.account_id
    from dates d join leads l on l.created_at < d.as_of
    where d.as_of < $cut
),
opps as (select account_id, created_at from stg_crm_opportunity where created_at < $cut),
first_opp as (
    select p.as_of, p.lead_id, p.account_id, min(o.created_at) as first_opp_at
    from pairs p
    left join opps o on o.account_id = p.account_id and o.created_at >= p.as_of
                    and o.created_at < p.as_of + to_days($horizon)
    group by p.as_of, p.lead_id, p.account_id
)
select as_of, lead_id, account_id,
    epoch(first_opp_at - as_of) / 86400.0 as event_days,
    least($horizon::double, epoch($cut - as_of) / 86400.0) as exposure_days
from first_opp
order by as_of, lead_id
"""


def labels(con: duckdb.DuckDBPyConnection, as_of: date, kind: Literal["naive", "censored"],
           score_dates: Sequence[date], horizon_days: int = HORIZON_DAYS) -> pd.DataFrame:
    """L1 labels for lead snapshots, as known on `as_of`: an opportunity on the lead's account within
    `horizon_days` of the snapshot date. A lead with no matched account keeps its snapshots: it is
    labeled through the account it converts into, and 0 if it does not convert (keeping only the
    unmatched leads that convert later would select them on the outcome). A snapshot whose window is not over by `as_of` and has no
    opportunity yet is open: `naive` counts it as 0, `censored` leaves y missing and keeps the days
    observed (`exposure_days`) so a survival model can use it as at risk."""
    from .features import ensure_matches

    ensure_matches(con)
    df = con.execute(LABELS_SQL, {"dates": [pd.Timestamp(d).to_pydatetime() for d in score_dates],
                                  "cut": pd.Timestamp(as_of).to_pydatetime(), "horizon": horizon_days}).df()
    df["as_of"] = pd.to_datetime(df.as_of)
    seen = df.event_days.notna()
    if kind == "naive":
        df["y"] = seen.astype(float)
    else:
        df["y"] = np.where(seen, 1.0, np.where(df.exposure_days >= horizon_days, 0.0, np.nan))
    return df


def calibration(pred, y) -> tuple[float, float]:
    """Calibration intercept and slope: logistic regression of the outcome (a 0/1 label or a true
    probability) on the logit of the prediction."""
    import statsmodels.api as sm

    x = np.clip(np.asarray(pred, dtype=float), 1e-6, 1 - 1e-6)
    t = np.clip(np.asarray(y, dtype=float), 0, 1)
    fit = sm.GLM(t, sm.add_constant(np.log(x / (1 - x))), family=sm.families.Binomial()).fit()
    return float(fit.params[0]), float(fit.params[1])


def lead_categories(X: pd.DataFrame) -> dict[str, list[str]]:
    cats = {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in ("role_family", "lead_source")}
    cats["naics2"] = list(_sectors())
    return cats


def lead_design(X: pd.DataFrame, cats: dict[str, list[str]]) -> pd.DataFrame:
    """Numeric design for linear and hazard models: log counts, log ages, one-hot categories."""
    out = {}
    for c in LEAD_NUMERIC:
        v = X[c].astype(float)
        if c == "days_since_touch":
            v = v.fillna(NO_TOUCH_DAYS)
        out[c] = v if c in ("log_employees", "active_13w", "customer") else np.log1p(v.clip(lower=0))
    D = pd.DataFrame(out, index=X.index)
    D["log_employees"] = D.log_employees.fillna(0.0)
    for c, levels in cats.items():
        s = X[c].astype(str)
        for lv in levels:
            D[f"{c}={lv}"] = (s == lv).astype(float)
    return D


@dataclass
class S0:
    """The marketing automation points rule: the lead's points (activity of the last 4 weeks fully,
    weeks 5 to 13 half, plus title points)."""

    name: str = "S0"

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return X.legacy_points.astype(float).rename("score")


def fit_s0(cfg) -> S0:
    from .features import LEGACY_TITLE_POINTS

    rule = cfg.legacy
    want = {"executive": rule["title_points"]["decision_maker"], "manager": rule["title_points"]["champion"],
            "it": rule["title_points"]["it"], "individual": rule["title_points"]["user"]}
    if any(LEGACY_TITLE_POINTS[k] != v for k, v in want.items()) or rule["recent_weeks"] != 4:
        raise ValueError("the feature code computes a different points rule from the configured one")
    return S0()


# ---------------------------------------------------------------------------- S1: points table
S1_SPLINES = ["sessions_13w", "pricing_4w", "email_clicks_13w", "forms_13w", "webinars_13w", "demo_trial_13w",
              "lead_age_days", "log_employees"]
S1_CATS = ["role_family", "lead_source"]
S1_KNOTS = 5


def _hat(t: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Degree-1 B-spline basis (hat functions) with constant extrapolation beyond the end knots."""
    eye = np.eye(len(knots))
    return np.column_stack([np.interp(t, knots, eye[i]) for i in range(len(knots))])


def _s1_t(X: pd.DataFrame, f: str) -> np.ndarray:
    v = X[f].astype(float).fillna(0.0).to_numpy()
    return v if f == "log_employees" else np.log1p(np.clip(v, 0, None))


@dataclass
class PointsTable:
    """Additive points: base + one row per (feature, value) knot, linear between knots on the
    model's scale, flat beyond the end knots; categories add fixed points. Score = offset + factor *
    log-odds, with 20 points doubling the odds."""

    table: pd.DataFrame
    knots: dict[str, np.ndarray]
    base: float
    offset: float = 600.0
    factor: float = 20 / np.log(2)

    def score(self, X: pd.DataFrame) -> pd.Series:
        s = np.full(len(X), self.base)
        for f, k in self.knots.items():
            pts = self.table[self.table.feature == f].points.to_numpy()
            if f == "pricing_4w (executive)":
                ex = (X.role_family.astype(str) == "executive").to_numpy()
                s += np.interp(_s1_t(X, "pricing_4w"), k, pts) * ex
            else:
                s += np.interp(_s1_t(X, f), k, pts)
        for c in S1_CATS:
            rows = self.table[self.table.feature == c].set_index("value").points
            s += X[c].astype(str).map(rows).fillna(0.0).to_numpy()
        return pd.Series(s, index=X.index, name="points")


@dataclass
class S1:
    coef: np.ndarray
    intercept: float
    knots: dict[str, np.ndarray]
    cats: dict[str, list[str]]
    points_table: PointsTable
    name: str = "S1"

    def design(self, X: pd.DataFrame) -> np.ndarray:
        blocks = []
        for f, k in self.knots.items():
            if f == "pricing_4w (executive)":
                ex = (X.role_family.astype(str) == "executive").to_numpy()[:, None]
                blocks.append(_hat(_s1_t(X, "pricing_4w"), k) * ex)
            else:
                blocks.append(_hat(_s1_t(X, f), k))
        for c in S1_CATS:
            s = X[c].astype(str).to_numpy()
            blocks.append(np.column_stack([(s == lv).astype(float) for lv in self.cats[c]]))
        return np.hstack(blocks)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        z = self.design(X) @ self.coef + self.intercept
        return pd.Series(1 / (1 + np.exp(-z)), index=X.index, name="p")


def fit_s1(X: pd.DataFrame, y: pd.Series, C: float = 1.0) -> S1:
    """S1: logistic regression on piecewise-linear splines of log counts, the title and the source,
    and a pricing-by-executive interaction. Exports an exact points table."""
    from sklearn.linear_model import LogisticRegression

    knots = {}
    for f in S1_SPLINES:
        t = _s1_t(X, f)
        knots[f] = np.linspace(t.min(), max(t.max(), t.min() + 1e-6), S1_KNOTS)
    knots["pricing_4w (executive)"] = knots["pricing_4w"]
    cats = {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in S1_CATS}
    tmp = S1(np.zeros(0), 0.0, knots, cats, PointsTable(pd.DataFrame(), {}, 0.0))
    D = tmp.design(X)
    lr = LogisticRegression(C=C, max_iter=5000).fit(D, np.asarray(y, dtype=int))
    coef, icpt = lr.coef_[0], float(lr.intercept_[0])
    rows, i = [], 0
    pt = PointsTable(pd.DataFrame(), {}, 0.0)
    for f, k in knots.items():
        for j, kv in enumerate(k):
            shown = float(np.exp(kv)) if f == "log_employees" else float(np.expm1(kv))
            rows.append({"feature": f, "value": round(shown, 3), "points": pt.factor * coef[i + j]})
        i += len(k)
    for c in S1_CATS:
        for j, lv in enumerate(cats[c]):
            rows.append({"feature": c, "value": lv, "points": pt.factor * coef[i + j]})
        i += len(cats[c])
    table = pd.DataFrame(rows)
    pts = PointsTable(table, knots, base=pt.offset + pt.factor * icpt)
    return S1(coef, icpt, knots, cats, pts)


# ---------------------------------------------------------------------------- S2: boosting + isotonic
@dataclass
class S2:
    model: lgb.LGBMClassifier
    iso: Any
    numeric: list[str]
    cats: dict[str, list[str]]
    name: str = "S2"

    def frame(self, X: pd.DataFrame) -> pd.DataFrame:
        F = X[self.numeric].astype(float).copy()
        for c, levels in self.cats.items():
            F[c] = pd.Categorical(X[c].astype(str), categories=levels)
        return F

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict_proba(self.frame(X)))[:, 1]

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.iso.predict(self.raw(X)), index=X.index, name="p")

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-feature contributions to the log-odds of the boosted model (tree SHAP)."""
        F = self.frame(X)
        c = self.model.booster_.predict(F, pred_contrib=True)
        return pd.DataFrame(np.asarray(c)[:, :-1], index=X.index, columns=F.columns)


LEAD_LGBM: dict[str, Any] = dict(num_leaves=15, min_child_samples=200, learning_rate=0.03, reg_lambda=5.0,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def fit_s2(X: pd.DataFrame, y: pd.Series, seed: int, n_jobs: int = 4, folds: int = 5) -> S2:
    """S2: LightGBM on lead features with isotonic calibration.

    The number of trees comes from early stopping on a fifth of the accounts held out; the isotonic
    map is fitted on out-of-fold predictions (folds by account), so it sees every training row
    without seeing its own fit; the final booster is refitted on all rows with that many trees.
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import GroupKFold

    yy = np.asarray(y, dtype=int)
    acc = X.account_id.astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    ids = np.unique(acc)
    val = np.isin(acc, rng.choice(ids, size=max(1, len(ids) // 5), replace=False))
    s2 = S2(lgb.LGBMClassifier(), None, [c for c in LEAD_NUMERIC if c in X], lead_categories(X))
    F = s2.frame(X)
    probe = lgb.LGBMClassifier(n_estimators=2000, random_state=seed, n_jobs=n_jobs, **LEAD_LGBM)
    probe.fit(F[~val], yy[~val], eval_set=[(F[val], yy[val])], callbacks=[lgb.early_stopping(100, verbose=False)])
    n_trees = max(20, int(probe.best_iteration_ or 20))
    oof = np.zeros(len(X))
    for a, b in GroupKFold(folds).split(F, yy, groups=acc):
        m = lgb.LGBMClassifier(n_estimators=n_trees, random_state=seed, n_jobs=n_jobs, **LEAD_LGBM).fit(F.iloc[a], yy[a])
        oof[b] = np.asarray(m.predict_proba(F.iloc[b]))[:, 1]
    s2.model = lgb.LGBMClassifier(n_estimators=n_trees, random_state=seed, n_jobs=n_jobs, **LEAD_LGBM).fit(F, yy)
    s2.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(oof, yy)
    return s2


# ---------------------------------------------------------------------------- S3: discrete-time hazard
def person_period(lab: pd.DataFrame, X: pd.DataFrame, cuts: tuple[int, ...] = S3_CUTS) -> pd.DataFrame:
    """One row per snapshot and 30-day period it was at risk in and observed to the end of. A period
    cut short by the data cut is left out whether or not the event fell in it, so censoring does not
    favour events. `lab` carries event_days (missing when no opportunity seen) and exposure_days; `X`
    is the numeric design, aligned with `lab` by position."""
    ev = lab.event_days.to_numpy(dtype=float)
    ex = lab.exposure_days.to_numpy(dtype=float)
    Xv = X.reset_index(drop=True)
    out = []
    for k in range(len(cuts) - 1):
        lo, hi = cuts[k], cuts[k + 1]
        before = ~np.isnan(ev) & (ev < lo)
        event = ~np.isnan(ev) & (ev >= lo) & (ev < hi)
        keep = ~before & (ex >= hi)
        part = Xv[keep].copy()
        part["period"] = k
        part["event"] = event[keep].astype(int)
        out.append(part)
    return pd.concat(out, ignore_index=True)


@dataclass
class S3:
    coef: np.ndarray
    alpha: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    columns: list[str]
    design: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    name: str = "S3"

    def predict(self, X: pd.DataFrame) -> pd.Series:
        D = self.design(X) if self.design is not None else X
        Z = (D[self.columns].to_numpy(dtype=float) - self.mean) / self.scale
        eta = Z @ self.coef
        surv = np.ones(len(D))
        for a in self.alpha:
            surv *= 1 - 1 / (1 + np.exp(-(eta + a)))
        return pd.Series(1 - surv, index=X.index, name="p")


def fit_s3(pp: pd.DataFrame, design: Callable[[pd.DataFrame], pd.DataFrame] | None = None, C: float = 10.0) -> S3:
    """S3: discrete-time hazard (logistic on period dummies plus standardized covariates) fitted on
    person-period rows, so open leads count as at risk for the periods observed; predicts the chance
    of an opportunity within the horizon as one minus the product of the period survivals."""
    from sklearn.linear_model import LogisticRegression

    cols = [c for c in pp.columns if c not in ("period", "event")]
    Z = pp[cols].to_numpy(dtype=float)
    mu, sd = Z.mean(axis=0), Z.std(axis=0)
    sd[sd == 0] = 1.0
    periods = np.sort(pp.period.unique())
    P = (pp.period.to_numpy()[:, None] == periods[None, :]).astype(float)
    lr = LogisticRegression(C=C, max_iter=5000, fit_intercept=False).fit(np.hstack([(Z - mu) / sd, P]), pp.event)
    w = lr.coef_[0]
    return S3(w[: len(cols)], w[len(cols):], mu, sd, cols, design)

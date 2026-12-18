"""Account score, expected value and marketing segments."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def account_score(lead_scores: pd.DataFrame, contacts: pd.DataFrame) -> pd.DataFrame:
    """Account chance of an opportunity within 90 days from its leads' scores, and how many distinct
    roles engaged in the last 13 weeks.

    Every lead of an account is scored on the same account event, so the scores are not independent
    chances to combine: the account takes its best-informed lead (the highest score). `lead_scores`:
    lead_id, account_id, p_opp90. `contacts`: lead_id, account_id, role_family, active_13w.
    """
    p = lead_scores.dropna(subset=["account_id"]).groupby("account_id").p_opp90.max()
    act = contacts[contacts.active_13w.astype(float) > 0]
    roles = act.groupby("account_id").role_family.nunique()
    out = pd.DataFrame({"p_opp90": p})
    out["roles_engaged"] = roles.reindex(out.index).fillna(0).astype(int)
    return out.rename_axis("account_id").reset_index()


@dataclass
class ValueFit:
    """Two-part value model: P(won) from a logistic model, E[ARR | won] from a lognormal regression;
    expected ARR is their product."""

    won_coef: np.ndarray
    log_coef: np.ndarray
    sigma2: float
    levels: list[str]

    def design(self, X: pd.DataFrame) -> np.ndarray:
        s = X.naics2.astype(str).to_numpy()
        cols = [np.ones(len(X)), X.log_employees.astype(float).to_numpy()]
        cols += [(s == lv).astype(float) for lv in self.levels[1:]]
        return np.column_stack(cols)

    @property
    def size_elasticity(self) -> float:
        return float(self.log_coef[1])

    def p_won(self, X: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.design(X) @ self.won_coef)))

    def arr_if_won(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.design(X) @ self.log_coef + self.sigma2 / 2)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.p_won(X) * self.arr_if_won(X), index=X.index, name="expected_arr")


def value_model(X: pd.DataFrame, won, arr) -> ValueFit:
    """Fit the two parts on accounts: `won` 0/1 (won within 180 days), `arr` the won deal's ARR
    (missing when not won). Inputs: log_employees and NAICS sector."""
    import statsmodels.api as sm

    levels = sorted(X.naics2.astype(str).unique().tolist())
    fit = ValueFit(np.zeros(0), np.zeros(0), 0.0, levels)
    D = fit.design(X)
    w = np.asarray(won, dtype=float)
    fit.won_coef = np.asarray(sm.GLM(w, D, family=sm.families.Binomial()).fit().params)
    a = np.asarray(arr, dtype=float)
    m = (w > 0) & np.isfinite(a) & (a > 0)
    ols = sm.OLS(np.log(a[m]), D[m]).fit()
    fit.log_coef = np.asarray(ols.params)
    fit.sigma2 = float(ols.scale)
    return fit


LABELS = {"log_employees": "company size", "employees": "company size", "sessions_13w": "web visits",
          "sessions_4w": "recent web visits", "pricing_13w": "pricing page views", "map_visits_13w": "tracked page visits",
          "email_clicks_13w": "e-mail clicks", "forms_13w": "form fills", "webinars_13w": "webinar attendance",
          "roles_engaged": "roles engaged", "n_leads": "known contacts", "legacy_points": "marketing points",
          "calls_13w": "recent calls", "customer": "existing customers"}


def _describe(z: pd.Series, share: float) -> str:
    parts = []
    for f in z.abs().sort_values(ascending=False).index[:3]:
        if abs(z[f]) < 0.4:
            continue
        label = LABELS.get(f, f.replace("_", " "))
        parts.append(("high " if z[f] > 0 else "low ") + label)
    body = ", ".join(parts) if parts else "close to the average on every measure"
    return f"{body[0].upper()}{body[1:]} ({share:.0%} of accounts)"


def segments(dim_account: pd.DataFrame, k_range: tuple[int, int] = (4, 6), seed: int = 0) -> pd.DataFrame:
    """Marketing segments: a Gaussian mixture on the standardized numeric columns, with the number of
    segments chosen by BIC within `k_range`, each described by the measures that set it apart."""
    from sklearn.mixture import GaussianMixture

    num = dim_account.drop(columns=["account_id"]).select_dtypes("number")
    Z = (num - num.mean()) / num.std(ddof=0).replace(0, 1)
    best, best_bic = None, np.inf
    for k in range(k_range[0], k_range[1] + 1):
        gm = GaussianMixture(k, covariance_type="full", random_state=seed, n_init=3).fit(Z)
        bic = gm.bic(Z)
        if bic < best_bic:
            best, best_bic = gm, bic
    assert best is not None
    lab = best.predict(Z)
    order = pd.Series(lab).value_counts().index           # segment 1 is the largest
    rename = {old: i + 1 for i, old in enumerate(order)}
    seg = pd.Series(lab).map(rename).to_numpy()
    desc = {s: _describe(Z[seg == s].mean(), float((seg == s).mean())) for s in np.unique(seg)}
    return pd.DataFrame({"account_id": dim_account.account_id.to_numpy(), "segment": seg,
                         "description": [desc[s] for s in seg]})

"""Score reasons in words: the features that push a lead's score up most (tree SHAP contributions),
written the way a sales queue would show them."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


def _times(v: float) -> str:
    n = int(round(v))
    return "once" if n == 1 else f"{n} times"


def _count(v: float, one: str, many: str) -> str:
    n = int(round(v))
    return f"{n} {one if n == 1 else many}"


def _ago(v: float) -> str:
    n = int(round(v))
    return "today" if n == 0 else f"{_count(n, 'day', 'days')} ago"


ROLE_WORDS = {"executive": "an executive", "manager": "a manager", "it": "an IT role",
              "individual": "an individual contributor", "unknown": "missing"}

TEMPLATES: dict[str, Callable[[Any], str]] = {
    "sessions_4w": lambda v: f"Visited the website in {_count(float(v), 'session', 'sessions')} in the last 4 weeks.",
    "sessions_13w": lambda v: f"Visited the website in {_count(float(v), 'session', 'sessions')} in the last 13 weeks.",
    "pricing_4w": lambda v: f"Viewed the pricing page {_times(float(v))} in the last 4 weeks.",
    "pricing_13w": lambda v: f"Viewed the pricing page {_times(float(v))} in the last 13 weeks.",
    "docs_13w": lambda v: f"Read the product documentation {_times(float(v))} in the last 13 weeks.",
    "demo_trial_13w": lambda v: f"Asked for a demo or a trial {_times(float(v))} in the last 13 weeks.",
    "map_visits_13w": lambda v: f"Opened tracked web pages {_times(float(v))} in the last 13 weeks.",
    "email_clicks_13w": lambda v: f"Clicked a marketing e-mail {_times(float(v))} in the last 13 weeks.",
    "email_opens_13w": lambda v: f"Opened a marketing e-mail {_times(float(v))} in the last 13 weeks.",
    "forms_13w": lambda v: f"Filled out a form {_times(float(v))} in the last 13 weeks.",
    "webinars_13w": lambda v: f"Attended {_count(float(v), 'webinar', 'webinars')} in the last 13 weeks.",
    "downloads_13w": lambda v: f"Downloaded content {_times(float(v))} in the last 13 weeks.",
    "legacy_points": lambda v: f"Scores {float(v):.0f} points on the old marketing rule.",
    "lead_age_days": lambda v: f"Became a lead {_ago(float(v))}.",
    "days_since_touch": lambda v: ("Has not engaged in the last 13 weeks." if pd.isna(v)
                                   else f"Last engaged {_ago(float(v))}."),
    "account_calls_13w": lambda v: f"The account was called {_times(float(v))} in the last 13 weeks.",
    "log_employees": lambda v: ("The company has about 1 employee." if round(math.exp(float(v))) == 1
                                else f"The company has about {math.exp(float(v)):,.0f} employees."),
    "active_13w": lambda v: ("Engaged with marketing in the last 13 weeks." if float(v) > 0
                             else "Has been quiet for 13 weeks."),
    "customer": lambda v: "The account is already a customer.",
    "role_family": lambda v: f"Job title reads as {ROLE_WORDS.get(str(v), str(v))}.",
    "lead_source": lambda v: f"Came in through {v}.",
    "naics2": lambda v: f"The company is in NAICS sector {v}.",
}


# Facts true of every account the queue can hold say nothing about why one ranks high: the queue
# takes non-customers only.
QUIET = {"customer": lambda v: float(v) <= 0}


def _sayable(X: pd.DataFrame, f: str, i: int) -> bool:
    if f not in TEMPLATES:
        return False
    v = X[f].iloc[i]
    if f != "days_since_touch" and pd.isna(v):
        return False
    return not (f in QUIET and QUIET[f](v))


def reasons(model, X: pd.DataFrame, top: int = 3) -> list[list[str]]:
    """For each row, up to `top` sentences for the features that raise its score most. The model must
    expose `contributions(X)` (per-feature log-odds contributions); features without a template, and
    features whose value is missing (scored on the booster's missing branch), are skipped rather than
    shown by their column name or as a number they do not have."""
    contrib = model.contributions(X)
    out = []
    for i in range(len(X)):
        row = contrib.iloc[i]
        order = np.argsort(-row.to_numpy())
        said: list[str] = []
        for j in order:
            if len(said) == top or row.iloc[j] <= 0:
                break
            f = contrib.columns[j]
            if _sayable(X, f, i):
                said.append(TEMPLATES[f](X[f].iloc[i]))
        if not said:
            j = int(np.argmax(row.to_numpy()))
            f = contrib.columns[j]
            said.append(TEMPLATES[f](X[f].iloc[i]) if _sayable(X, f, i) else "No single signal stands out.")
        out.append(said)
    return out

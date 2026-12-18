"""Lead-to-account matching: e-mail domain first, then the company name typed on the form, then none.

A lead whose name fits two accounts about equally well is left unmatched: a wrong account is worse
than no account, because it sends a rep to the wrong company and pollutes that account's features.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

LEGAL = {"inc", "incorporated", "corp", "corporation", "llc", "ltd", "limited", "the"}
MIN_SCORE = 90.0   # rapidfuzz ratio on normalized names
MIN_MARGIN = 5.0   # the best account must beat the second best by this much


def normalize_name(s: str | None) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    words = re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split()
    return " ".join(w for w in words if w not in LEGAL)


def _domain(email: pd.Series) -> pd.Series:
    return email.fillna("").str.lower().str.split("@").str[-1]


def match_leads(leads: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    """`leads`: lead_id, email (or email_domain), company. `accounts`: account_id, account_name, domain.

    Returns one row per lead, in input order: lead_id, account_id (missing when unmatched), method
    ("domain", "fuzzy_name" or "none").
    """
    dom = leads["email_domain"].fillna("").str.lower() if "email_domain" in leads else _domain(leads["email"])
    by_domain = pd.Series(accounts.account_id.to_numpy(), index=accounts.domain.str.lower().to_numpy())
    by_domain = by_domain[~by_domain.index.duplicated(keep=False)]
    acc = dom.map(by_domain)
    method = np.where(acc.notna(), "domain", "none").astype(object)

    todo = np.flatnonzero(acc.isna().to_numpy())
    names = leads["company"].iloc[todo].map(normalize_name)
    todo, names = todo[names.to_numpy() != ""], names[names.to_numpy() != ""]
    if len(todo):
        choices = accounts.account_name.map(normalize_name).tolist()
        sc = process.cdist(names.tolist(), choices, scorer=fuzz.ratio, workers=4, dtype=np.float32)
        best = sc.argmax(axis=1)
        top = sc[np.arange(len(todo)), best]
        sc[np.arange(len(todo)), best] = -1
        second = sc.max(axis=1) if sc.shape[1] > 1 else np.zeros(len(todo))
        ok = (top >= MIN_SCORE) & (top - second >= MIN_MARGIN)
        acc = acc.copy()
        acc.iloc[todo[ok]] = accounts.account_id.to_numpy()[best[ok]]
        method[todo[ok]] = "fuzzy_name"
    return pd.DataFrame({"lead_id": leads.lead_id.to_numpy(), "account_id": acc.to_numpy(dtype=object),
                         "method": method})


def matching_report(matched: pd.DataFrame, hidden_key: pd.DataFrame) -> dict:
    """Precision, recall and unmatched share of a match against the hidden key (lead_id,
    true_account_id). Evaluation only: no estimator sees the key."""
    m = matched.merge(hidden_key, on="lead_id", how="left", validate="one_to_one")

    def rep(d: pd.DataFrame) -> dict:
        has = d.account_id.notna()
        right = has & (d.account_id == d.true_account_id)
        return {"n": int(len(d)), "matched": int(has.sum()),
                "precision": float(right.sum() / has.sum()) if has.any() else float("nan"),
                "recall": float(right.sum() / len(d)) if len(d) else float("nan"),
                "unmatched_share": float((~has).mean()) if len(d) else float("nan")}

    out = rep(m)
    out["by_method"] = {k: rep(g) for k, g in m.groupby("method", sort=True)}
    return out

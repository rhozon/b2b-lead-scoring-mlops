"""Scores back to the CRM and the weekly sales queue.

The write-back uses the shape of the Salesforce sObject Collections update (PATCH
/services/data/vXX.X/composite/sobjects, at most 200 records per call, `allOrNone` false) with three
custom Lead fields: Lead_Score__c (the score in percent), Priority__c (A, B or C by rank in the
batch) and Score_Reasons__c (the reasons, at most 255 characters). Only a mock CRM receives it.
"""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

COMPOSITE_PATH = "/services/data/v60.0/composite/sobjects"
BATCH_LIMIT = 200
REASONS_MAX = 255
PRIORITY_CUTS = (0.10, 0.30)   # top 10% of the batch is A, the next 20% B, the rest C
CRM_FIELDS = ("Lead_Score__c", "Priority__c", "Score_Reasons__c")


def priority(score: pd.Series) -> pd.Series:
    """A, B or C by the score's rank within the batch (ties share the better rank)."""
    if len(score) == 0:
        return pd.Series([], dtype=object)
    top = score.rank(ascending=False, method="min").to_numpy() / len(score)
    return pd.Series(np.where(top <= PRIORITY_CUTS[0], "A", np.where(top <= PRIORITY_CUTS[1], "B", "C")),
                     index=score.index)


def join_reasons(r: Any) -> str:
    text = " | ".join(r) if isinstance(r, list | tuple | np.ndarray) else str(r or "")
    return text if len(text) <= REASONS_MAX else text[: REASONS_MAX - 3].rstrip() + "..."


def crm_records(scores: pd.DataFrame) -> list[dict[str, Any]]:
    """One update record per scored lead (lead_id, score, reasons)."""
    pri = priority(scores.score.astype(float))
    return [{"attributes": {"type": "Lead"}, "id": str(lid), "Lead_Score__c": round(100.0 * float(s), 2),
             "Priority__c": str(p), "Score_Reasons__c": join_reasons(r)}
            for lid, s, p, r in zip(scores.lead_id, scores.score, pri, scores.reasons, strict=True)]


def write_back(scores: pd.DataFrame, crm_url: str, client: Any = None, batch: int = BATCH_LIMIT) -> dict[str, Any]:
    """PATCH the scores to the CRM in batches; returns counts of records sent, accepted and failed."""
    import httpx

    if batch > BATCH_LIMIT:
        raise ValueError(f"the composite update takes at most {BATCH_LIMIT} records per call")
    own = client is None
    http = client or httpx.Client(timeout=30.0)
    recs = crm_records(scores)
    sent = ok = 0
    failed: list[str] = []
    try:
        for i in range(0, len(recs), batch):
            part = recs[i: i + batch]
            r = http.patch(crm_url.rstrip("/") + COMPOSITE_PATH, json={"allOrNone": False, "records": part})
            sent += len(part)
            if r.status_code != 200:
                failed += [x["id"] for x in part]
                continue
            for res in r.json():
                if res.get("success"):
                    ok += 1
                else:
                    failed.append(str(res.get("id")))
    finally:
        if own:
            http.close()
    return {"sent": sent, "accepted": ok, "failed": len(failed), "failed_ids": failed[:20],
            "calls": (len(recs) + batch - 1) // batch}


def sales_queue(account_scores: pd.DataFrame, k: int, scored_on: date | None = None) -> pd.DataFrame:
    """The week's call list: the k accounts with the highest score (fewer if fewer are eligible), each
    once, with the reasons of its best lead and the scoring date. `account_scores`: account_id,
    score, reasons, plus any segment columns to carry."""
    acc = account_scores.dropna(subset=["account_id"]).drop_duplicates("account_id")
    q = acc.sort_values(["score", "account_id"], ascending=[False, True], kind="mergesort").head(max(k, 0)).copy()
    q.insert(0, "rank", np.arange(1, len(q) + 1))
    q["reasons"] = q.reasons.map(join_reasons)
    q["scored_on"] = str(scored_on) if scored_on else ""
    return q.reset_index(drop=True)

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from leadflow.crm_sink import BATCH_LIMIT, CRM_FIELDS, REASONS_MAX, write_back
from leadflow.serve.mock_crm import create_mock_crm


def test_write_back_payload_shape():
    rng = np.random.default_rng(3)
    n = 450
    scores = pd.DataFrame({"lead_id": [f"00Q{i:015d}" for i in range(n)], "score": rng.random(n) * 0.3,
                           "reasons": [["Viewed the pricing page 4 times in the last 4 weeks.", "x" * 300]] * n})
    crm = create_mock_crm()
    with TestClient(crm) as client:
        res = write_back(scores, "", client=client)
    assert res == {"sent": n, "accepted": n, "failed": 0, "failed_ids": [], "calls": 3}
    assert crm.state.calls == [BATCH_LIMIT, BATCH_LIMIT, n - 2 * BATCH_LIMIT]
    got = crm.state.leads
    assert len(got) == n and all(set(v) == set(CRM_FIELDS) for v in got.values())
    rec = got[scores.lead_id[0]]
    assert 0 <= rec["Lead_Score__c"] <= 100 and len(rec["Score_Reasons__c"]) <= REASONS_MAX
    pri = pd.Series([v["Priority__c"] for v in got.values()]).value_counts(normalize=True)
    assert set(pri.index) == {"A", "B", "C"} and abs(pri["A"] - 0.10) < 0.01 and abs(pri["B"] - 0.20) < 0.01


def test_mock_crm_rejects_unknown_fields_and_big_batches():
    crm = create_mock_crm()
    with TestClient(crm) as client:
        r = client.patch("/services/data/v60.0/composite/sobjects",
                         json={"records": [{"attributes": {"type": "Lead"}, "id": "1", "Status": "Open"}]})
        assert r.status_code == 200 and r.json()[0]["success"] is False
        big = {"records": [{"attributes": {"type": "Lead"}, "id": str(i)} for i in range(BATCH_LIMIT + 1)]}
        assert client.patch("/services/data/v60.0/composite/sobjects", json=big).status_code == 400

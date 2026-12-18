import json

import numpy as np
import pandas as pd
import pytest
from conftest import DAY
from fastapi.testclient import TestClient

from leadflow.serve.app import account_book, create_app


@pytest.fixture(scope="module")
def frame(tiny_export):
    from leadflow.features import features_asof
    from leadflow.tasks import eligible

    return eligible(features_asof(tiny_export[1], DAY, "lead")).reset_index(drop=True)


def payloads(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


def test_api_unseen_category_warns_not_500(tiny_scorer, frame):
    lead = payloads(frame.head(1))[0] | {"lead_source": "paid_social", "naics2": "00"}
    assert "paid_social" not in tiny_scorer.model.cats["lead_source"]
    client = TestClient(create_app(tiny_scorer))
    r = client.post("/score", json=lead)
    assert r.status_code == 200
    body = r.json()
    assert np.isfinite(body["score"]) and 0 <= body["score"] <= 1 and body["model_version"] == "test"
    assert any("paid_social" in w for w in body["warnings"]) and any("naics2" in w for w in body["warnings"])
    rb = client.post("/score/batch", json={"leads": [lead, lead | {"lead_id": "other"}]})
    assert rb.status_code == 200 and len(rb.json()["results"]) == 2


def test_api_missing_title_warns(tiny_scorer, frame):
    lead = payloads(frame.head(1))[0]
    lead.pop("role_family")
    client = TestClient(create_app(tiny_scorer))
    r = client.post("/score", json=lead)
    assert r.status_code == 200 and any("Job title missing" in w for w in r.json()["warnings"])
    # a lead with nothing but its id still gets a finite score, every gap reported
    bare = client.post("/score", json={"lead_id": "bare"})
    assert bare.status_code == 200 and np.isfinite(bare.json()["score"]) and len(bare.json()["warnings"]) > 10


def test_api_matches_cli_score(tiny_scorer, tiny_export, frame, tmp_path):
    from leadflow.tasks import daily

    out = daily(tiny_export[1], DAY, tiny_scorer, tmp_path, k=5)
    cli = pd.read_parquet(out["scores"]).set_index("lead_id")
    client = TestClient(create_app(tiny_scorer, book=account_book(out["scores"])))
    rows = frame.sample(min(40, len(frame)), random_state=1)
    res = client.post("/score/batch", json={"leads": payloads(rows)}).json()["results"]
    for r in res:
        assert abs(r["score"] - cli.score[r["lead_id"]]) < 1e-12
        acc = cli.account_id[r["lead_id"]]
        if acc is not None:
            assert abs(r["account_score"] - cli[cli.account_id == acc].score.max()) < 1e-12
    one = client.post("/score", json=payloads(rows.head(1))[0]).json()
    assert abs(one["score"] - cli.score[one["lead_id"]]) < 1e-12


def test_api_health_and_version(tiny_scorer):
    client = TestClient(create_app(tiny_scorer))
    assert client.get("/health").json()["status"] == "ok"
    v = client.get("/version").json()
    assert v["model_version"] == "test" and v["data_hash"] == tiny_scorer.data_hash
    assert TestClient(create_app()).get("/health").status_code == 503


def test_reasons_skip_missing_values():
    from leadflow.reasons import reasons

    class Fake:
        def contributions(self, X):
            return pd.DataFrame({"pricing_4w": [2.0, 2.0], "forms_13w": [1.0, -1.0]}, index=X.index)

    X = pd.DataFrame({"pricing_4w": [np.nan, np.nan], "forms_13w": [3.0, 3.0]})
    assert reasons(Fake(), X) == [["Filled out a form 3 times in the last 13 weeks."], ["No single signal stands out."]]


def test_day_counts_read_as_words():
    from leadflow.reasons import TEMPLATES

    assert TEMPLATES["days_since_touch"](1.0) == "Last engaged 1 day ago."
    assert TEMPLATES["days_since_touch"](0.0) == "Last engaged today."
    assert TEMPLATES["days_since_touch"](5.0) == "Last engaged 5 days ago."
    assert TEMPLATES["lead_age_days"](1.0) == "Became a lead 1 day ago."
    assert TEMPLATES["lead_age_days"](0.2) == "Became a lead today."
    assert TEMPLATES["log_employees"](0.0) == "The company has about 1 employee."

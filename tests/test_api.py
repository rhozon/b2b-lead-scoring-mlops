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


def test_api_out_of_range_numbers_warn_and_score_as_missing(tiny_scorer, frame):
    good = payloads(frame.head(1))[0]
    odd = {"lead_age_days": -1, "log_employees": 1000, "sessions_4w": -2, "customer": 3, "days_since_touch": 400}
    client = TestClient(create_app(tiny_scorer))
    r = client.post("/score", json=good | odd)
    assert r.status_code == 200
    body = r.json()
    for name, value in odd.items():
        assert f"{name} {value} is out of range: scored as missing." in body["warnings"]
    blank = client.post("/score", json=good | dict.fromkeys(odd)).json()
    assert body["score"] == blank["score"] and body["reasons"] == blank["reasons"]
    # one odd lead leaves the rest of its batch alone
    pair = client.post("/score/batch", json={"leads": [good, good | odd]}).json()["results"]
    assert pair[0] == client.post("/score", json=good).json() and pair[1]["score"] == body["score"]


def test_ranges_cover_every_number_and_hold_on_real_rows(tiny_scorer, frame):
    from leadflow.scorer import LEAD_NUMERIC_FIELDS, RANGES

    assert set(RANGES) == set(LEAD_NUMERIC_FIELDS)
    warned = tiny_scorer.score_frame(frame).warnings
    assert not [w for ws in warned for w in ws if "out of range" in w]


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

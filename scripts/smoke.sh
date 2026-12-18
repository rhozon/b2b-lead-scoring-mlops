#!/usr/bin/env bash
# Smoke test of a running scoring service: /health, /version, then 20 leads scored one by one and
# as one batch. Every score must be a finite probability, carry the served model version and match
# between the two routes; leads with an unseen source or no job title, and only those, must come back with warnings.
#
#   bash scripts/smoke.sh http://localhost:8080
set -euo pipefail
BASE="${1:-http://localhost:8080}"

curl -fsS "$BASE/health"; echo
curl -fsS "$BASE/version"; echo

python3 - "$BASE" <<'PY'
import json
import math
import random
import sys
import urllib.request

base = sys.argv[1]


def get(path):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read())


def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


version = get("/version")["model_version"]
rng = random.Random(20)
sources = ["Organic Search", "Paid Search", "Content Syndication", "Webinar", "Trade Show", "Partner Referral",
           "Podcast"]
roles = ["executive", "manager", "it", "individual", None]
counts = ["sessions_4w", "sessions_13w", "pricing_4w", "pricing_13w", "docs_13w", "demo_trial_13w", "map_visits_13w",
          "email_clicks_13w", "email_opens_13w", "forms_13w", "webinars_13w", "downloads_13w"]
leads = []
for i in range(20):
    lead = {"lead_id": f"smoke-{i:02d}", "account_id": f"001SMOKE{i % 7:04d}", "lead_source": sources[i % len(sources)],
            "role_family": roles[i % len(roles)], "naics2": rng.choice(["52", "54", "44-45", "31-33", "62"]),
            "log_employees": round(rng.uniform(3, 9), 3), "lead_age_days": rng.randint(1, 400),
            "legacy_points": rng.choice([0, 5, 10, 15, 25]), "days_since_touch": rng.choice([None, rng.randint(0, 80)]),
            "account_calls_13w": 0, "active_13w": 1, "customer": 0, "open_opp": 0}
    lead.update({c: rng.randint(0, 6) for c in counts})
    leads.append(lead)
single = [post("/score", lead) for lead in leads]
batch = post("/score/batch", {"leads": leads})["results"]
assert len(single) == len(batch) == 20
for s, b, lead in zip(single, batch, leads):
    assert s["lead_id"] == b["lead_id"] == lead["lead_id"]
    assert math.isfinite(s["score"]) and 0.0 <= s["score"] <= 1.0, s
    assert abs(s["score"] - b["score"]) < 1e-9, (s, b)
    assert s["model_version"] == version, s
    odd = lead["lead_source"] == "Podcast" or lead["role_family"] is None
    assert bool(s["warnings"]) == odd, s
print(json.dumps({"scored": len(single), "model_version": version,
                  "score_min": min(s["score"] for s in single), "score_max": max(s["score"] for s in single),
                  "with_warnings": sum(bool(s["warnings"]) for s in single)}))
PY

"""A mock CRM that accepts the Salesforce sObject Collections update for Leads and keeps the fields
it receives in memory. Only for tests and the CI smoke run."""
from __future__ import annotations

from typing import Any

from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse

from ..crm_sink import BATCH_LIMIT, COMPOSITE_PATH, CRM_FIELDS


def create_mock_crm() -> FastAPI:
    app = FastAPI(title="mock CRM")
    app.state.leads = {}
    app.state.calls = []

    @app.patch(COMPOSITE_PATH)
    def update(body: dict[str, Any] = Body(...)):
        records = body.get("records")
        if not isinstance(records, list):
            return JSONResponse(status_code=400, content=[{"errorCode": "JSON_PARSER_ERROR", "message": "records missing"}])
        if len(records) > BATCH_LIMIT:
            return JSONResponse(status_code=400, content=[{"errorCode": "EXCEEDED_ID_LIMIT",
                                                           "message": f"more than {BATCH_LIMIT} records"}])
        app.state.calls.append(len(records))
        out = []
        for r in records:
            rid = r.get("id")
            typ = (r.get("attributes") or {}).get("type")
            extra = sorted(set(r) - {"attributes", "id", *CRM_FIELDS})
            if not rid or typ != "Lead":
                out.append({"id": rid, "success": False,
                            "errors": [{"statusCode": "MALFORMED_ID", "message": "id and attributes.type Lead required"}]})
            elif extra:
                out.append({"id": rid, "success": False,
                            "errors": [{"statusCode": "INVALID_FIELD", "message": f"unknown fields {extra}"}]})
            else:
                app.state.leads[rid] = {f: r[f] for f in CRM_FIELDS if f in r}
                out.append({"id": rid, "success": True, "errors": []})
        return out

    return app


app = create_mock_crm()

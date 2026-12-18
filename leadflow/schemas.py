"""Raw table schemas reproduced from public documentation: the GA4 export to BigQuery, Marketo
activity and lead exports, and Salesforce standard objects. The schemas are real; every record is
synthetic."""
from __future__ import annotations

import pyarrow as pa

GA4_EVENT_NAMES = ["session_start", "page_view", "view_pricing", "view_docs", "demo_request", "trial_signup",
                   "form_submit"]

GA4_PARAM_VALUE = pa.struct([
    ("string_value", pa.string()), ("int_value", pa.int64()), ("float_value", pa.float64()),
    ("double_value", pa.float64()),
])
GA4_PARAM = pa.struct([("key", pa.string()), ("value", GA4_PARAM_VALUE)])
GA4_SCHEMA = pa.schema([
    ("event_date", pa.string()),
    ("event_timestamp", pa.int64()),
    ("event_name", pa.string()),
    ("event_params", pa.list_(GA4_PARAM)),
    ("user_pseudo_id", pa.string()),
    ("user_id", pa.string()),
    ("traffic_source", pa.struct([("name", pa.string()), ("medium", pa.string()), ("source", pa.string())])),
    ("device", pa.struct([("category", pa.string())])),
    ("geo", pa.struct([("country", pa.string()), ("region", pa.string())])),
])

MAP_ACTIVITY_TYPES = ["Send Email", "Open Email", "Click Email", "Fill Out Form", "Visit Webpage",
                      "Register for Webinar", "Attend Webinar", "Download Content", "Change Score"]
MAP_FIELDS = {
    "map_leads": ["id", "email", "firstName", "lastName", "company", "title", "sfdcLeadId", "createdAt"],
    "map_activities": ["activity_id", "lead_id", "activity_type", "activity_date", "campaign_id",
                       "primary_attribute_value"],
}

CRM_FIELDS = {
    "crm_account": ["Id", "Name", "Website", "Industry", "NaicsCode", "NaicsDesc", "NumberOfEmployees",
                    "BillingState", "BillingCountry", "Type", "CreatedDate"],
    "crm_lead": ["Id", "FirstName", "LastName", "Email", "Company", "Title", "LeadSource", "Status",
                 "IsConverted", "ConvertedAccountId", "ConvertedContactId", "ConvertedOpportunityId",
                 "ConvertedDate", "CreatedDate"],
    "crm_contact": ["Id", "AccountId", "FirstName", "LastName", "Email", "Title", "LeadSource", "CreatedDate"],
    "crm_opportunity": ["Id", "AccountId", "Name", "Type", "LeadSource", "StageName", "Amount", "Probability",
                        "CloseDate", "IsClosed", "IsWon", "CreatedDate"],
    "crm_opportunity_history": ["Id", "OpportunityId", "StageName", "Amount", "Probability", "CloseDate",
                                "CreatedDate"],
    "crm_campaign": ["Id", "Name", "Type", "Status", "StartDate", "EndDate"],
    "crm_campaign_member": ["Id", "CampaignId", "LeadId", "ContactId", "Status", "HasResponded",
                            "FirstRespondedDate", "CreatedDate"],
    "crm_task": ["Id", "WhoId", "WhatId", "Subject", "Type", "TaskSubtype", "Status", "ActivityDate",
                 "CallDisposition", "CreatedDate"],
}

# Salesforce key prefixes of the standard objects above.
SF_PREFIX = {"crm_account": "001", "crm_contact": "003", "crm_opportunity": "006", "crm_opportunity_history": "008",
             "crm_lead": "00Q", "crm_task": "00T", "crm_campaign": "701", "crm_campaign_member": "00v"}

_B62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_SUFFIX = "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"


def sf_id(prefix: str, n: int) -> str:
    """18-character Salesforce-style id: 3-char key prefix, 12-char base-62 counter, and the 3-char
    case-safe suffix computed as Salesforce does (one character per 5-char chunk, from the positions
    of its upper-case letters)."""
    digits = []
    for _ in range(12):
        n, r = divmod(n, 62)
        digits.append(_B62[r])
    body = prefix + "".join(reversed(digits))
    suffix = ""
    for i in range(3):
        chunk = body[5 * i: 5 * i + 5]
        suffix += _SUFFIX[sum(1 << j for j, c in enumerate(chunk) if "A" <= c <= "Z")]
    return body + suffix


def sf_ids(prefix: str, start: int, count: int) -> list[str]:
    return [sf_id(prefix, i) for i in range(start, start + count)]

import pandas as pd

from leadflow.matching import match_leads, matching_report

ACCOUNTS = pd.DataFrame({
    "account_id": ["001A", "001B", "001C"],
    "account_name": ["Oakmont Stores Group", "Firstford Health Group", "Firstford Retail Co"],
    "domain": ["oakmontstoresgroup.com", "firstfordhealthgroup.com", "firstfordretailco.com"],
})


def test_domain_then_fuzzy_name_then_none():
    leads = pd.DataFrame({
        "lead_id": ["L1", "L2", "L3", "L4", "L5"],
        "email": ["ann@oakmontstoresgroup.com", "bo@gmail.com", "cy@yahoo.com", "di@icloud.com", "ed@hotmail.com"],
        "company": ["Oakmont", "Okamont Stores Group", "Firstford Retail Co, Inc.", "Firstford", None],
    })
    m = match_leads(leads, ACCOUNTS).set_index("lead_id")
    assert m.loc["L1", "account_id"] == "001A" and m.loc["L1", "method"] == "domain"
    assert m.loc["L2", "account_id"] == "001A" and m.loc["L2", "method"] == "fuzzy_name"
    assert m.loc["L3", "account_id"] == "001C" and m.loc["L3", "method"] == "fuzzy_name"
    # a bare first word fits two accounts: left unmatched rather than guessed
    assert pd.isna(m.loc["L4", "account_id"]) and m.loc["L4", "method"] == "none"


def test_unmatched_lead_kept():
    leads = pd.DataFrame({"lead_id": ["L1", "L2"], "email": ["x@unknown-firm.com", "y@gmail.com"],
                          "company": ["Nowhere Labs", None]})
    m = match_leads(leads, ACCOUNTS)
    assert list(m.lead_id) == ["L1", "L2"]
    assert m.account_id.isna().all() and (m.method == "none").all()
    assert list(m.columns) == ["lead_id", "account_id", "method"]


def test_matching_report():
    matched = pd.DataFrame({"lead_id": ["L1", "L2", "L3", "L4"], "account_id": ["A", "B", None, "C"],
                            "method": ["domain", "fuzzy_name", "none", "fuzzy_name"]})
    key = pd.DataFrame({"lead_id": ["L1", "L2", "L3", "L4"], "true_account_id": ["A", "B", "C", "D"]})
    r = matching_report(matched, key)
    assert r["precision"] == 2 / 3 and r["recall"] == 2 / 4 and r["unmatched_share"] == 1 / 4
    assert r["by_method"]["fuzzy_name"]["precision"] == 1 / 2

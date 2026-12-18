def model(dbt, session):
    """Lead-to-account matches: e-mail domain, then company name, then none (leadflow.matching)."""
    from leadflow.matching import match_leads

    dbt.config(materialized="table")
    leads = dbt.ref("stg_crm_lead").df()[["lead_id", "email_domain", "company"]]
    accounts = dbt.ref("stg_crm_account").df()[["account_id", "account_name", "domain"]]
    return match_leads(leads, accounts)

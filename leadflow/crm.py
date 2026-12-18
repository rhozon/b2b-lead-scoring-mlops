"""People, identities and the Salesforce-schema CRM tables.

Every known contact of the world becomes one lead. Leads carry the imperfect keys of real CRMs:
personal e-mail domains, company names typed in many ways, and duplicate records from list imports.
The true contact and account behind each lead stay in the hidden key (`lead_key`), used only by
tests and by the matching report.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .rng import stream
from .schemas import CRM_FIELDS, SF_PREFIX, sf_ids

if TYPE_CHECKING:
    from .world import Run, World

PERSONAL_DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "icloud.com"]
PERSONAL_SHARE = 0.08
DUPLICATE_SHARE = 0.03
LEAD_SOURCE = {"organic": "Organic Search", "paid_search": "Paid Search", "content": "Content Syndication",
               "webinar": "Webinar", "event": "Trade Show", "referral": "Partner Referral",
               "paid_social": "Paid Social"}

_PREFIX = ["North", "South", "East", "West", "Blue", "Red", "Green", "Silver", "Golden", "Iron", "Stone", "River",
           "Lake", "Pine", "Oak", "Cedar", "Maple", "Summit", "Peak", "Ridge", "Harbor", "Bay", "Prairie", "Canyon",
           "Mesa", "Bright", "Clear", "True", "Prime", "First", "Liberty", "Eagle", "Falcon", "Hawk", "Fox", "Bear",
           "Wolf", "Star", "Sun", "Moon"]
_SUFFIX = ["field", "wood", "point", "line", "gate", "bridge", "works", "path", "core", "view", "stone", "crest",
           "brook", "land", "haven", "mark", "port", "way", "ton", "dale", "side", "shire", "vale", "wick", "mont",
           "ford", "grove", "well", "ridge", "stead"]
_SECTOR_WORDS = {
    "11": ["Farms", "Agriculture"], "21": ["Mining", "Resources"], "22": ["Energy", "Utilities"],
    "23": ["Construction", "Builders"], "31-33": ["Manufacturing", "Industries"], "42": ["Distribution", "Supply"],
    "44-45": ["Retail", "Stores"], "48-49": ["Logistics", "Transport"], "51": ["Media", "Software"],
    "52": ["Financial", "Capital"], "53": ["Properties", "Realty"], "54": ["Consulting", "Advisors"],
    "55": ["Holdings", "Enterprises"], "56": ["Services", "Staffing"], "61": ["Learning", "Academy"],
    "62": ["Health", "Care"], "71": ["Entertainment", "Recreation"], "72": ["Hospitality", "Foods"],
    "81": ["Services", "Solutions"],
}
_STYLES = ["", " Group", " Partners", " Co"]
NAICS_DESC = {
    "11": "Agriculture, Forestry, Fishing and Hunting", "21": "Mining, Quarrying, and Oil and Gas Extraction",
    "22": "Utilities", "23": "Construction", "31-33": "Manufacturing", "42": "Wholesale Trade",
    "44-45": "Retail Trade", "48-49": "Transportation and Warehousing", "51": "Information",
    "52": "Finance and Insurance", "53": "Real Estate and Rental and Leasing",
    "54": "Professional, Scientific, and Technical Services", "55": "Management of Companies and Enterprises",
    "56": "Administrative and Support and Waste Management", "61": "Educational Services",
    "62": "Health Care and Social Assistance", "71": "Arts, Entertainment, and Recreation",
    "72": "Accommodation and Food Services", "81": "Other Services (except Public Administration)",
}
INDUSTRY = {"11": "Agriculture", "21": "Energy", "22": "Utilities", "23": "Construction", "31-33": "Manufacturing",
            "42": "Retail", "44-45": "Retail", "48-49": "Transportation", "51": "Media", "52": "Finance",
            "53": "Other", "54": "Consulting", "55": "Other", "56": "Other", "61": "Education", "62": "Healthcare",
            "71": "Entertainment", "72": "Hospitality", "81": "Other"}
STATES = {"Northeast": ["New York", "Massachusetts", "Pennsylvania", "New Jersey", "Connecticut"],
          "Midwest": ["Illinois", "Ohio", "Michigan", "Minnesota", "Wisconsin"],
          "South": ["Texas", "Florida", "Georgia", "North Carolina", "Virginia"],
          "West": ["California", "Washington", "Colorado", "Arizona", "Oregon"]}
_FIRST = ["James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael", "Linda", "David", "Elizabeth",
          "William", "Barbara", "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah", "Charles", "Karen",
          "Daniel", "Lisa", "Matthew", "Nancy", "Anthony", "Betty", "Mark", "Sandra", "Steven", "Ashley", "Paul",
          "Kimberly", "Andrew", "Emily", "Joshua", "Donna", "Kevin", "Michelle", "Brian", "Carol", "Maria", "Jose",
          "Wei", "Priya", "Ahmed", "Ana", "Luis", "Mei", "Raj", "Fatima"]
_LAST = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez",
         "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
         "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson", "Walker",
         "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores", "Green", "Adams",
         "Nelson", "Baker", "Hall", "Rivera", "Campbell", "Mitchell", "Carter", "Roberts", "Patel", "Chen", "Kim",
         "Singh", "Cohen", "Murphy", "Kelly", "Price", "Reed", "Brooks"]


# ---------------------------------------------------------------------------- names
def account_states(world: World) -> np.ndarray:
    """Billing state of each account, drawn within its census region."""
    rng = stream(world.seed, "states")
    regions = world.accounts.region.to_numpy()
    pick = rng.integers(5, size=len(regions))
    return np.array([STATES[r][i] for r, i in zip(regions, pick, strict=True)])


def account_names(naics2: np.ndarray, rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """Unique company names and web domains, sector-flavoured ("Northfield Health Group")."""
    names, domains = [""] * len(naics2), [""] * len(naics2)
    n_roots = len(_PREFIX) * len(_SUFFIX)
    for sector in np.unique(naics2):
        pos = np.flatnonzero(naics2 == sector)
        words = _SECTOR_WORDS.get(str(sector), ["Solutions", "Systems"])
        cap = n_roots * len(words) * len(_STYLES)
        codes = rng.permutation(cap)[: len(pos)] if len(pos) <= cap else np.arange(len(pos))
        for i, c in zip(pos, codes, strict=True):
            root_i, rest = c % n_roots, c // n_roots
            word, style = words[rest % len(words)], _STYLES[(rest // len(words)) % len(_STYLES)]
            root = _PREFIX[root_i % len(_PREFIX)] + _SUFFIX[root_i // len(_PREFIX)]
            extra = "" if c < cap else f" {c // cap}"
            names[i] = f"{root} {word}{style}{extra}"
            domains[i] = (root + word + style + extra).lower().replace(" ", "") + ".com"
    # sectors can share a word ("Services"): number a repeated name so names and domains stay unique
    used_n: set[str] = set()
    used_d: set[str] = set()
    for i in range(len(names)):
        base_n, base_d, k = names[i], domains[i].removesuffix(".com"), 1
        while names[i] in used_n or domains[i] in used_d:
            k += 1
            names[i], domains[i] = f"{base_n} {k}", f"{base_d}{k}.com"
        used_n.add(names[i])
        used_d.add(domains[i])
    return names, domains


def _company_variant(name: str, kind: int) -> str:
    if kind == 1:
        return name + [", Inc.", " LLC", " Corp."][len(name) % 3]
    if kind == 2:
        return name.lower()
    if kind == 3:
        return name.split(" ")[0]
    if kind == 4:  # a typo: two adjacent letters swapped inside the first word
        w = name.split(" ")
        if len(w[0]) > 3:
            j = 1 + len(name) % (len(w[0]) - 2)
            w[0] = w[0][:j] + w[0][j + 1] + w[0][j] + w[0][j + 2:]
        return " ".join(w)
    return name


# ---------------------------------------------------------------------------- people and leads
def _day_ts(world: World, day: np.ndarray, rng: np.random.Generator) -> pd.Series:
    """Calendar day offsets from the world start, plus a business-hours time of day."""
    secs = rng.integers(8 * 3600, 18 * 3600, size=len(day))
    return pd.Series(pd.to_datetime(world.cfg.start) + pd.to_timedelta(day, unit="D") + pd.to_timedelta(secs, unit="s"))


def people(world: World) -> pd.DataFrame:
    """One row per lead record (known contacts plus duplicates), with identity fields and hidden keys.

    Hidden columns: contact, true_account_id, is_duplicate, role. Everything else is observable.
    """
    cfg, rng = world.cfg, stream(world.seed, "people")
    c = np.flatnonzero(world.known_week >= 0)
    n = len(c)
    acc = world.c_acc[c]
    names = world.accounts.name.to_numpy()[acc]
    domains = world.accounts.domain.to_numpy()[acc]
    first = np.array(_FIRST)[rng.integers(len(_FIRST), size=n)]
    last = np.array(_LAST)[rng.integers(len(_LAST), size=n)]
    pattern = stream(world.seed, "email_pattern").integers(4, size=cfg.n_accounts)[acc]
    f_l, l_l = np.char.lower(first.astype(str)), np.char.lower(last.astype(str))
    local = np.select(
        [pattern == 0, pattern == 1, pattern == 2],
        [np.char.add(np.char.add(f_l, "."), l_l), np.char.add(np.char.array(f_l).astype("U1"), l_l),
         np.char.add(f_l, np.char.array(l_l).astype("U1"))],
        np.char.add(np.char.add(f_l, "_"), l_l),
    )
    personal = rng.random(n) < PERSONAL_SHARE
    digits = rng.integers(10, 99, size=n).astype(str)
    p_local = np.char.add(np.char.add(np.char.add(f_l, "."), l_l), digits)
    p_dom = np.array(PERSONAL_DOMAINS)[rng.integers(len(PERSONAL_DOMAINS), size=n)]
    email = np.where(personal, np.char.add(np.char.add(p_local, "@"), p_dom),
                     np.char.add(np.char.add(local, "@"), domains.astype(str)))
    kind = rng.choice(5, size=n, p=[0.65, 0.15, 0.08, 0.06, 0.06])
    company = np.array([_company_variant(nm, k) for nm, k in zip(names, kind, strict=True)], dtype=object)
    company[personal & (rng.random(n) < 0.15)] = None
    src = world.lead_source[c].astype(str)
    p = pd.DataFrame({
        "contact": c, "true_account_id": acc, "role": world.c_role[c], "is_duplicate": False,
        "FirstName": first, "LastName": last, "Email": email, "Company": company,
        "Title": world.c_title[c].astype(object), "LeadSource": pd.Series(src).map(LEAD_SOURCE).to_numpy(),
        "created_day": world.lead_day[c],
    })
    # duplicates: the same person imported again from a purchased list, never converted
    n_dup = int(round(n * DUPLICATE_SHARE / (1 - DUPLICATE_SHARE)))
    g = stream(world.seed, "duplicates")
    pick = g.choice(n, size=n_dup, replace=False)
    d = p.iloc[pick].copy()
    d["is_duplicate"] = True
    d["created_day"] = d.created_day.to_numpy() + g.integers(30, 540, size=n_dup)
    up = g.random(n_dup) < 0.6
    d.loc[up, "Email"] = d.Email[up].str.capitalize()
    d["Company"] = [None if v is None else _company_variant(str(v), int(k))
                    for v, k in zip(d.Company, g.choice(5, size=n_dup), strict=True)]
    d["LeadSource"] = "Purchased List"
    p = pd.concat([p, d], ignore_index=True)
    # D3: job title optional on the form from its start date; before, a rare data-entry gap
    d3 = cfg.drifts["d3_title_optional"]
    t_rng = stream(world.seed, "title")
    day3 = (pd.Timestamp(d3["start"]) - pd.Timestamp(cfg.start)).days
    after = (p.created_day.to_numpy() >= day3) & cfg.drifts_on
    miss = ~after & (t_rng.random(len(p)) < 0.005)
    ia = np.flatnonzero(after)
    k = int(round(len(ia) * d3["missing_share"]))
    miss[t_rng.permutation(ia)[:k]] = True
    p.loc[miss, "Title"] = None
    p["CreatedDate"] = _day_ts(world, p.created_day.to_numpy(), stream(world.seed, "lead_time"))
    p = p.sort_values(["CreatedDate", "contact"], kind="mergesort").reset_index(drop=True)
    p["Id"] = sf_ids(SF_PREFIX["crm_lead"], 0, len(p))
    orig = ~p.is_duplicate.to_numpy()
    p["map_id"] = pd.array([pd.NA] * len(p), dtype="Int64")
    p.loc[orig, "map_id"] = 100000 + np.arange(orig.sum())
    return p


def lead_key(run: Run) -> pd.DataFrame:
    """Hidden truth: lead Id to contact and true account, for leads in the export."""
    p = run.people()
    return p[["Id", "contact", "true_account_id", "is_duplicate"]].reset_index(drop=True)


# ---------------------------------------------------------------------------- CRM tables
_STAGES = [("Qualification", 10), ("Needs Analysis", 20), ("Proposal/Price Quote", 50), ("Negotiation/Review", 75)]


def _campaigns(world: World) -> pd.DataFrame:
    cfg = world.cfg
    rows = []
    for m in pd.period_range(cfg.start, cfg.end, freq="M"):
        rows.append(("Newsletter " + str(m), "Email", m.start_time, m.end_time.normalize(), "newsletter", str(m)))
        rows.append(("Webinar " + str(m), "Webinar", m.start_time, m.end_time.normalize(), "webinar", str(m)))
    for q in pd.period_range(cfg.start, cfg.end, freq="Q"):
        rows.append((f"Ebook {q}", "Content", q.start_time, q.end_time.normalize(), "content", str(q)))
    d2 = pd.Timestamp(cfg.drifts["d2_paid_social"]["start"])
    for y in range(cfg.start.year, cfg.end.year + 1):
        lo, hi = pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31)
        for nm, typ, key in (("Paid Search", "Advertisement", "paid_search"), ("Trade Shows", "Trade Show", "event"),
                             ("Partner Referrals", "Partners", "referral")):
            rows.append((f"{nm} {y}", typ, lo, hi, key, str(y)))
        if hi >= d2:
            rows.append((f"Paid Social {y}", "Advertisement", max(lo, d2), hi, "paid_social", str(y)))
    c = pd.DataFrame(rows, columns=["Name", "Type", "StartDate", "EndDate", "key", "period"])
    c["Id"] = sf_ids(SF_PREFIX["crm_campaign"], 0, len(c))
    return c


def campaign_lookup(world: World) -> dict[tuple[str, str], str]:
    c = _campaigns(world)
    return {(k, p): i for k, p, i in zip(c.key, c.period, c.Id, strict=True)}


def crm_tables(run: Run) -> dict[str, pd.DataFrame]:
    w = run.world
    export = pd.Timestamp(w.cfg.start) + pd.Timedelta(days=run.export_day)
    rng = stream(w.seed, "crm", run.policy_tag)
    p = run.people()
    acc = w.accounts
    acc_id = np.array(sf_ids(SF_PREFIX["crm_account"], 0, len(acc)))

    # opportunities, as of the export date
    o = run.opps_all.copy()
    o["Id"] = sf_ids(SF_PREFIX["crm_opportunity"], 0, len(o))
    o["AccountId"] = acc_id[o.account_id.to_numpy()]
    closed = o.close_date < export
    mid = (w.cycle_lo + w.cycle_hi)[o.account_id.to_numpy()] / 2
    expected_close = o.created_date + pd.to_timedelta(np.round(mid), unit="D")
    frac = ((export - o.created_date).dt.days / (o.close_date - o.created_date).dt.days.clip(lower=1)).clip(0, 0.999)
    stage_i = np.minimum((frac * 4).astype(int).to_numpy(), 3)
    stage = np.array([s for s, _ in _STAGES])[stage_i]
    prob = np.array([q for _, q in _STAGES])[stage_i]
    won = o.is_won.to_numpy()
    first_src = p[~p.is_duplicate].sort_values("CreatedDate").groupby("true_account_id").LeadSource.first()
    lead_src = o.account_id.map(first_src).fillna("Organic Search")
    opp = pd.DataFrame({
        "Id": o.Id, "AccountId": o.AccountId,
        "Name": acc.name.to_numpy()[o.account_id.to_numpy()] + " - New Business",
        "Type": "New Business",
        "LeadSource": np.where(o.source.to_numpy() == "sales", "Outbound Call", lead_src.to_numpy()),
        "StageName": np.where(closed, np.where(won, "Closed Won", "Closed Lost"), stage),
        "Amount": o.amount.to_numpy(),
        "Probability": np.where(closed, np.where(won, 100, 0), prob),
        "CloseDate": np.where(closed, o.close_date, expected_close).astype("datetime64[ns]"),
        "IsClosed": closed.to_numpy(), "IsWon": closed.to_numpy() & won,
        "CreatedDate": o.created_date + pd.to_timedelta(rng.integers(8 * 3600, 18 * 3600, len(o)), unit="s"),
    })

    # stage history: one row at creation, one per stage passed, one at close
    hist = []
    cycle = (o.close_date - o.created_date).dt.days.to_numpy()
    for j, (s, q) in enumerate(_STAGES):
        at = o.created_date + pd.to_timedelta(np.floor(cycle * j / 4), unit="D")
        keep = at < export
        hist.append(pd.DataFrame({"OpportunityId": o.Id[keep], "StageName": s, "Amount": o.amount[keep],
                                  "Probability": q, "CloseDate": expected_close[keep], "CreatedDate": at[keep]}))
    hist.append(pd.DataFrame({"OpportunityId": o.Id[closed], "StageName": np.where(won, "Closed Won", "Closed Lost")[closed],
                              "Amount": o.amount[closed], "Probability": np.where(won, 100, 0)[closed],
                              "CloseDate": o.close_date[closed], "CreatedDate": o.close_date[closed]}))
    oh = pd.concat(hist, ignore_index=True).sort_values(["CreatedDate", "OpportunityId"], kind="mergesort")
    oh.insert(0, "Id", sf_ids(SF_PREFIX["crm_opportunity_history"], 0, len(oh)))

    # lead conversion: an account's open leads convert when its next opportunity is created
    orig = p[~p.is_duplicate].sort_values("created_day")
    ops = o[["account_id", "created_day", "Id", "AccountId"]].sort_values("created_day")
    conv = pd.merge_asof(orig[["Id", "true_account_id", "created_day"]].rename(columns={"Id": "LeadId"}),
                         ops.rename(columns={"account_id": "true_account_id", "Id": "OppId", "created_day": "opp_day"}),
                         left_on="created_day", right_on="opp_day", by="true_account_id", direction="forward")
    conv = conv.dropna(subset=["OppId"]).sort_values(["opp_day", "LeadId"], kind="mergesort")
    conv["ContactId"] = sf_ids(SF_PREFIX["crm_contact"], 0, len(conv))
    conv["ConvertedDate"] = pd.to_datetime(w.cfg.start) + pd.to_timedelta(conv.opp_day, unit="D")
    cv = conv.set_index("LeadId")
    pl = p.set_index("Id")
    is_conv = pl.index.isin(cv.index)

    # call tasks: one per worked decision, on the account's most senior lead known that week
    dec = run.decisions_all[run.decisions_all.arm.isin(["called", "explore"])].copy()
    dec["day"] = (dec.week - pd.Timestamp(w.cfg.start)).dt.days + rng.integers(0, 5, len(dec))
    dec = dec.reset_index(drop=True).reset_index().rename(columns={"index": "dec_i"})
    cand = dec.merge(orig[["Id", "true_account_id", "created_day", "role"]],
                     left_on="account_id", right_on="true_account_id", how="left")
    cand = cand[cand.created_day < (cand.week - pd.Timestamp(w.cfg.start)).dt.days]
    cand = cand.sort_values(["dec_i", "role", "created_day"], kind="mergesort").drop_duplicates("dec_i")
    dec = dec.merge(cand[["dec_i", "Id"]].rename(columns={"Id": "LeadId"}), on="dec_i", how="left")
    act = pd.to_datetime(w.cfg.start) + pd.to_timedelta(dec.day, unit="D")
    conv_date = dec.LeadId.map(cv.ConvertedDate)
    who = np.where(conv_date.notna() & (conv_date < act), dec.LeadId.map(cv.ContactId), dec.LeadId)
    task = pd.DataFrame({
        "Id": sf_ids(SF_PREFIX["crm_task"], 0, len(dec)), "WhoId": who, "WhatId": acc_id[dec.account_id.to_numpy()],
        "Subject": "Call", "Type": "Call", "TaskSubtype": "Call", "Status": "Completed", "ActivityDate": act,
        "CallDisposition": np.where(dec.connected.to_numpy(), "Connected", "No Answer"),
        "CreatedDate": act + pd.to_timedelta(rng.integers(8 * 3600, 18 * 3600, len(dec)), unit="s"),
    }).sort_values(["ActivityDate", "Id"], kind="mergesort").reset_index(drop=True)

    called_leads = set(dec.LeadId.dropna())
    status = np.where(is_conv, "Closed - Converted",
                      np.where(pl.index.isin(list(called_leads)), "Working - Contacted", "Open - Not Contacted"))
    lead = pd.DataFrame({
        "Id": pl.index, "FirstName": pl.FirstName.to_numpy(), "LastName": pl.LastName.to_numpy(),
        "Email": pl.Email.to_numpy(), "Company": pl.Company.to_numpy(), "Title": pl.Title.to_numpy(),
        "LeadSource": pl.LeadSource.to_numpy(), "Status": status, "IsConverted": is_conv,
        "ConvertedAccountId": pl.index.map(cv.AccountId), "ConvertedContactId": pl.index.map(cv.ContactId),
        "ConvertedOpportunityId": pl.index.map(cv.OppId), "ConvertedDate": pl.index.map(cv.ConvertedDate),
        "CreatedDate": pl.CreatedDate.to_numpy(),
    })
    cl = pl.loc[cv.index]
    contact = pd.DataFrame({
        "Id": cv.ContactId.to_numpy(), "AccountId": cv.AccountId.to_numpy(), "FirstName": cl.FirstName.to_numpy(),
        "LastName": cl.LastName.to_numpy(), "Email": cl.Email.to_numpy(), "Title": cl.Title.to_numpy(),
        "LeadSource": cl.LeadSource.to_numpy(), "CreatedDate": cv.ConvertedDate.to_numpy(),
    })

    # campaigns and members: the lead's source campaign and the webinars it attended
    camp = _campaigns(w)
    camp["Status"] = np.where(camp.StartDate >= export, "Planned",
                              np.where(camp.EndDate < export, "Completed", "In Progress"))
    look = {(k, q): i for k, q, i in zip(camp.key, camp.period, camp.Id, strict=True)}
    src_key = {v: k for k, v in LEAD_SOURCE.items()}
    o_rows = orig.assign(key=orig.LeadSource.map(src_key), ts=pd.to_datetime(orig.CreatedDate))
    period = np.where(o_rows.key == "webinar", o_rows.ts.dt.to_period("M").astype(str),
                      np.where(o_rows.key == "content", o_rows.ts.dt.to_period("Q").astype(str),
                               o_rows.ts.dt.year.astype(str)))
    cid = [look.get((k, q)) for k, q in zip(o_rows.key, period, strict=True)]
    mem = pd.DataFrame({"CampaignId": cid, "LeadId": o_rows.Id.to_numpy(), "Status": "Responded",
                        "CreatedDate": o_rows.ts.to_numpy()}).dropna(subset=["CampaignId"])
    lead_of_contact = pd.Series(orig.Id.to_numpy(), index=orig.contact.to_numpy())
    er = w.engagement_rows
    web = er[er[:, 6] > 0]
    wk = np.array(w.mondays, dtype="datetime64[D]")[web[:, 1]]
    wk_ts = pd.to_datetime(wk) + pd.Timedelta(days=2, hours=14)
    months = pd.DatetimeIndex(wk_ts).to_period("M").astype(str)
    att = pd.DataFrame({
        "CampaignId": [look.get(("webinar", m)) for m in months],
        "LeadId": lead_of_contact.reindex(web[:, 0]).to_numpy(), "Status": "Attended", "CreatedDate": wk_ts,
    }).dropna(subset=["CampaignId", "LeadId"])
    mem = pd.concat([mem, att], ignore_index=True).sort_values("CreatedDate", kind="mergesort")
    mem = mem.drop_duplicates(["CampaignId", "LeadId"], keep="first")
    mem = mem[mem.CreatedDate < export].reset_index(drop=True)
    cdate = mem.LeadId.map(cv.ConvertedDate)
    mem["ContactId"] = mem.LeadId.map(cv.ContactId).where(cdate.notna() & (cdate <= mem.CreatedDate))
    mem["HasResponded"] = True
    mem["FirstRespondedDate"] = mem.CreatedDate.dt.normalize()
    mem.insert(0, "Id", sf_ids(SF_PREFIX["crm_campaign_member"], 0, len(mem)))

    customer = set(o.account_id[closed & won])
    state = account_states(w)
    account = pd.DataFrame({
        "Id": acc_id, "Name": acc.name.to_numpy(), "Website": "www." + acc.domain.astype(str),
        "Industry": acc.naics2.map(INDUSTRY).to_numpy(), "NaicsCode": acc.naics2.to_numpy(),
        "NaicsDesc": acc.naics2.map(NAICS_DESC).to_numpy(), "NumberOfEmployees": acc.employees.to_numpy(),
        "BillingState": state, "BillingCountry": "United States",
        "Type": np.where(acc.account_id.isin(customer), "Customer", "Prospect"),
        "CreatedDate": pd.Timestamp(w.cfg.start),
    })
    out = {
        "crm_account": account, "crm_lead": lead, "crm_contact": contact, "crm_opportunity": opp,
        "crm_opportunity_history": oh, "crm_campaign": camp, "crm_campaign_member": mem, "crm_task": task,
    }
    return {k: v[CRM_FIELDS[k]].reset_index(drop=True) for k, v in out.items()}

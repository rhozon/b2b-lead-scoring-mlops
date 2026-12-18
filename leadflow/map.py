"""Marketing automation: the lead database and its activity log (Marketo export schema).

Known leads get a monthly newsletter; their tracked visits, e-mail clicks, forms and webinars come
from the world's weekly engagement counts, and the legacy points rule writes a score change for
every week with points.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .crm import campaign_lookup
from .rng import stream
from .schemas import MAP_ACTIVITY_TYPES, MAP_FIELDS

if TYPE_CHECKING:
    from .world import World

FORMS = np.array(["Contact Us", "Demo Request", "Free Trial", "Ebook Download"])
PAGES = np.array(["/", "/product", "/pricing", "/solutions", "/customers", "/blog"])
UNSUBSCRIBE_PER_SEND = 0.004


def map_tables(world: World, export_day: int, people: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rng = stream(world.seed, "map")
    start = pd.Timestamp(world.cfg.start)
    export = start + pd.Timedelta(days=export_day)
    orig = people[~people.is_duplicate & (people.CreatedDate < export)]
    leads = pd.DataFrame({
        "id": orig.map_id.astype("int64").to_numpy(), "email": orig.Email.to_numpy(),
        "firstName": orig.FirstName.to_numpy(), "lastName": orig.LastName.to_numpy(),
        "company": orig.Company.to_numpy(), "title": orig.Title.to_numpy(), "sfdcLeadId": orig.Id.to_numpy(),
        "createdAt": orig.CreatedDate.to_numpy(),
    })
    look = campaign_lookup(world)
    map_id = pd.Series(leads.id.to_numpy(), index=orig.contact.to_numpy())
    created = pd.Series(orig.CreatedDate.to_numpy(), index=orig.contact.to_numpy())

    er = world.engagement_rows
    er = er[np.isin(er[:, 0], map_id.index.to_numpy())]
    monday = pd.to_datetime(np.array(world.mondays, dtype="datetime64[D]")[er[:, 1]])
    lp = world.cfg.legacy["points"]
    parts: list[pd.DataFrame] = []

    def add(row_idx: np.ndarray, kind: str, value: np.ndarray, campaign: np.ndarray | None = None) -> None:
        when = monday[row_idx] + pd.to_timedelta(rng.integers(0, 7 * 86400, len(row_idx)), unit="s")
        c = er[row_idx, 0]
        cr = created.reindex(c).to_numpy()
        when = np.where(when < cr, cr + pd.to_timedelta(rng.integers(60, 7200, len(row_idx)), unit="s"), when)
        parts.append(pd.DataFrame({"lead_id": map_id.reindex(c).to_numpy(), "activity_type": kind,
                                   "activity_date": when, "campaign_id": campaign,
                                   "primary_attribute_value": value}))

    def rep(col: int, extra: np.ndarray | None = None) -> np.ndarray:
        cnt = er[:, col] + (0 if extra is None else extra)
        return np.repeat(np.arange(len(er)), cnt)

    month = monday.to_period("M").astype(str).to_numpy()
    quarter = monday.to_period("Q").astype(str).to_numpy()
    news = np.array([look.get(("newsletter", m)) for m in month], dtype=object)
    webi = np.array([look.get(("webinar", m)) for m in month], dtype=object)
    cont = np.array([look.get(("content", q)) for q in quarter], dtype=object)

    r = rep(2)
    add(r, "Visit Webpage", PAGES[rng.integers(len(PAGES), size=len(r))])
    r = rep(4)
    add(r, "Click Email", np.char.add("Newsletter ", month[r]), news[r])
    r = rep(4, rng.poisson(0.15, len(er)))
    add(r, "Open Email", np.char.add("Newsletter ", month[r]), news[r])
    r = rep(5)
    form = FORMS[rng.integers(len(FORMS), size=len(r))]
    add(r, "Fill Out Form", form, cont[r])
    dl = r[form == "Ebook Download"]
    add(dl, "Download Content", np.char.add("Ebook ", quarter[dl]), cont[dl])
    r = rep(6, rng.poisson(0.4, len(er)) * (er[:, 6] > 0))
    add(r, "Register for Webinar", np.char.add("Webinar ", month[r]), webi[r])
    r = rep(6)
    add(r, "Attend Webinar", np.char.add("Webinar ", month[r]), webi[r])
    pts = (np.minimum(er[:, 2] * lp["visit"], lp["visit_cap"]) + er[:, 3] * lp["pricing"]
           + er[:, 4] * lp["email_click"] + er[:, 5] * lp["form"] + er[:, 6] * lp["webinar"])
    r = np.flatnonzero(pts > 0)
    add(r, "Change Score", np.char.add("+", pts[r].astype(str)))

    # monthly newsletter, second Tuesday, to every lead created before it and not unsubscribed
    lc = pd.to_datetime(leads.createdAt).to_numpy()
    unsub_after = rng.geometric(UNSUBSCRIBE_PER_SEND, size=len(leads))
    sent = np.zeros(len(leads), dtype=int)
    for m in pd.period_range(world.cfg.start, export - pd.Timedelta(days=1), freq="M"):
        first = m.start_time
        tue = first + pd.Timedelta(days=(1 - first.weekday()) % 7 + 7, hours=10)
        if tue >= export:
            continue
        on = (lc < np.datetime64(tue)) & (sent < unsub_after)
        idx = np.flatnonzero(on)
        sent[idx] += 1
        parts.append(pd.DataFrame({"lead_id": leads.id.to_numpy()[idx], "activity_type": "Send Email",
                                   "activity_date": tue, "campaign_id": look.get(("newsletter", str(m))),
                                   "primary_attribute_value": f"Newsletter {m}"}))
    act = pd.concat(parts, ignore_index=True)
    act = act[act.activity_date < export]
    act = act.sort_values(["activity_date", "lead_id"], kind="mergesort").reset_index(drop=True)
    act.insert(0, "activity_id", np.arange(1, len(act) + 1, dtype=np.int64))
    act["activity_type"] = pd.Categorical(act.activity_type, categories=MAP_ACTIVITY_TYPES)
    act["primary_attribute_value"] = act.primary_attribute_value.astype("category")
    act["campaign_id"] = act.campaign_id.astype("category")
    return {"map_leads": leads[MAP_FIELDS["map_leads"]], "map_activities": act[MAP_FIELDS["map_activities"]]}

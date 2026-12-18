"""Web analytics: true site sessions and their GA4 BigQuery export.

A session is a visit week of a contact (known lead or anonymous visitor). Pricing views and form
fills of that week fall inside its sessions. From the consent date (D1), a share of sessions is
never exported; the true sessions stay in `sessions()`, which is hidden.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa

from .crm import account_states
from .rng import stream
from .schemas import GA4_PARAM, GA4_PARAM_VALUE, GA4_SCHEMA

if TYPE_CHECKING:
    from .world import World

SITE = "https://www.saasvendor.example"
EVENT_CODES = ["session_start", "page_view", "view_pricing", "view_docs", "demo_request", "trial_signup",
               "form_submit"]
PAGES = ["/", "/product", "/solutions", "/customers", "/blog", "/about"]
PAGE_OF = {2: "/pricing", 3: "/docs", 4: "/demo", 5: "/trial"}
FORM_PAGES = ["/contact", "/resources/ebook"]
TRAFFIC = {  # first-touch acquisition by lead source: (name, medium, source)
    "organic": ("(organic)", "organic", "search_engine"), "paid_search": ("brand_search", "cpc", "search_engine"),
    "content": ("ebook_syndication", "referral", "content_network"), "webinar": ("webinar_series", "email", "newsletter"),
    "event": ("(direct)", "(none)", "(direct)"), "referral": ("(referral)", "referral", "partner_directory"),
    "paid_social": ("paid_social_program", "paid_social", "social_network"), "direct": ("(direct)", "(none)", "(direct)"),
}
_DOCS_P = np.array([0.05, 0.05, 0.12, 0.35])  # by role: decision maker, champion, user, IT


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _session_frame(world: World) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    er, an = world.engagement_rows, world.anon_web_rows
    rows = np.vstack([er[:, [0, 1, 2, 3, 5]], np.column_stack([an, np.zeros(len(an), dtype=an.dtype)])])
    n_s = np.maximum(rows[:, 2], ((rows[:, 3] > 0) | (rows[:, 4] > 0)).astype(rows.dtype))
    keep = n_s > 0
    rows, n_s = rows[keep], n_s[keep]
    first = np.concatenate([[0], np.cumsum(n_s)[:-1]])
    return pd.DataFrame(rows, columns=["contact", "t", "visits", "pricing", "forms"]), n_s, first


def sessions(world: World) -> pd.DataFrame:
    """Hidden truth: every site session, with its start time and whether GA4 exported it."""
    cached = getattr(world, "_sessions", None)
    if cached is not None:
        return cached
    rows, n_s, _ = _session_frame(world)
    rng = stream(world.seed, "web", "sessions")
    S = int(n_s.sum())
    contact = np.repeat(rows.contact.to_numpy(), n_s)
    t = np.repeat(rows.t.to_numpy(), n_s)
    day = rng.choice(7, size=S, p=[0.2, 0.2, 0.2, 0.2, 0.14, 0.03, 0.03])
    secs = rng.integers(7 * 3600, 21 * 3600, size=S)
    monday = np.array(world.mondays, dtype="datetime64[D]")[t]
    start = monday.astype("datetime64[s]") + (day * 86400 + secs).astype("timedelta64[s]")
    d1 = world.cfg.drifts["d1_consent"]
    after = world.cfg.drifts_on & (start >= np.datetime64(pd.Timestamp(d1["start"]).date()))
    exported = ~(after & (rng.random(S) < d1["unseen_share"]))
    s = pd.DataFrame({"contact": contact, "t": t, "start": pd.to_datetime(start), "exported": exported})
    setattr(world, "_sessions", s)  # noqa: B010
    return s


def ga4_events(world: World, export_day: int, people: pd.DataFrame) -> pa.Table:
    """GA4 export rows (one per event) of the exported sessions that started before the export day."""
    rows, n_s, first = _session_frame(world)
    s = sessions(world)
    rng = stream(world.seed, "web", "events")
    S = len(s)
    c_role = world.c_role
    # events: session_start, page views, docs views, then the week's pricing views and forms
    pv = 1 + rng.poisson(1.5, size=S)
    docs = rng.random(S) < _DOCS_P[c_role[s.contact.to_numpy()]]
    ev_sess: list[np.ndarray] = [np.arange(S), np.repeat(np.arange(S), pv), np.flatnonzero(docs)]
    ev_code: list[np.ndarray] = [np.zeros(S, int), np.ones(int(pv.sum()), int), np.full(int(docs.sum()), 3)]
    for col, code in (("pricing", 2), ("forms", -1)):
        cnt = rows[col].to_numpy()
        r = np.repeat(np.arange(len(rows)), cnt)
        sess = first[r] + np.floor(rng.random(len(r)) * n_s[r]).astype(int)
        ev_sess.append(sess)
        if code == 2:
            ev_code.append(np.full(len(r), 2))
        else:
            c = rows.contact.to_numpy()[r]
            intent = world.intent[rows.t.to_numpy()[r], world.c_acc[c]]
            u = rng.random(len(r))
            p_demo = 0.15 + 0.35 * _sigmoid(intent - 1.0)
            ev_code.append(np.where(u < p_demo, 4, np.where(u < p_demo + 0.15, 5, 6)))
    es, ec = np.concatenate(ev_sess), np.concatenate(ev_code)
    order = np.lexsort((ec, es))
    es, ec = es[order], ec[order]
    start = s.start.to_numpy().astype("datetime64[s]")
    export_ts = np.datetime64(pd.Timestamp(world.cfg.start).date()) + np.timedelta64(int(export_day), "D")
    keep = s.exported.to_numpy()[es] & (start[es] < export_ts)
    es, ec = es[keep], ec[keep]
    E = len(es)
    rank = np.arange(E) - np.searchsorted(es, es, side="left")
    ts = start[es].astype("datetime64[us]") + (rank * 30_000_000 + rng.integers(0, 20_000_000, E)).astype("timedelta64[us]")
    ts_us = ts.astype(np.int64)

    # identities and first-touch traffic source per contact
    orig = people[~people.is_duplicate]
    lead_of = pd.Series(orig.map_id.astype("int64").to_numpy(), index=orig.contact.to_numpy())
    created = pd.Series(orig.CreatedDate.to_numpy().astype("datetime64[us]"), index=orig.contact.to_numpy())
    contact = s.contact.to_numpy()[es]
    has_lead = np.isin(contact, lead_of.index.to_numpy())
    cr = created.reindex(contact).to_numpy()
    ident = has_lead & (ts >= cr)
    uid = np.full(E, None, dtype=object)
    uid[ident] = lead_of.reindex(contact[ident]).to_numpy().astype(str)
    user_id = pa.array(uid, type=pa.string())

    C = len(world.c_acc)
    g = stream(world.seed, "web", "users")
    first_seen = pd.Series(s.start.to_numpy()).groupby(s.contact.to_numpy()).min()
    fs = np.full(C, np.datetime64("2022-01-01T00:00:00"), dtype="datetime64[s]")
    fs[first_seen.index.to_numpy()] = first_seen.to_numpy().astype("datetime64[s]")
    pseudo = np.char.add(np.char.add(g.integers(10**8, 10**9, size=C).astype(str), "."),
                         fs.astype(np.int64).astype(str))
    src = np.where(world.known_week >= 0, world.lead_source.astype(str), "")
    d2 = np.datetime64(pd.Timestamp(world.cfg.drifts["d2_paid_social"]["start"]).date())
    src = np.where((src == "paid_social") & (fs < d2), "organic", src)
    anon_src = np.array(["organic", "paid_search", "referral", "direct"])[g.choice(4, size=C, p=[0.5, 0.3, 0.1, 0.1])]
    src = np.where(src == "", anon_src, src)
    tname, tmed, tsrc = (np.array([TRAFFIC[x][i] for x in src]) for i in range(3))
    device = np.array(["desktop", "mobile", "tablet"])[g.choice(3, size=C, p=[0.74, 0.23, 0.03])]
    region = account_states(world)[world.c_acc]

    # event params: ga_session_id, page_location, engagement_time_msec
    sess_id = start[es].astype(np.int64)
    page = np.empty(E, dtype=object)
    page[:] = SITE
    for code, path in PAGE_OF.items():
        page[ec == code] = SITE + path
    nav = (ec == 0) | (ec == 1)
    page[nav] = np.char.add(SITE, np.array(PAGES)[rng.integers(len(PAGES), size=int(nav.sum()))])
    form = ec == 6
    page[form] = np.char.add(SITE, np.array(FORM_PAGES)[rng.integers(2, size=int(form.sum()))])
    eng_ms = rng.integers(2_000, 120_000, size=E)
    keys = pa.array(np.tile(np.array(["ga_session_id", "page_location", "engagement_time_msec"], dtype=object), E),
                    type=pa.string())
    sv = np.empty(3 * E, dtype=object)
    sv[1::3] = page
    iv = np.zeros(3 * E, dtype=np.int64)
    iv[0::3], iv[2::3] = sess_id, eng_ms
    imask = np.zeros(3 * E, dtype=bool)
    imask[1::3] = True
    value = pa.StructArray.from_arrays(
        [pa.array(sv, type=pa.string()), pa.array(iv, mask=imask, type=pa.int64()),
         pa.nulls(3 * E, type=pa.float64()), pa.nulls(3 * E, type=pa.float64())],
        fields=list(GA4_PARAM_VALUE))
    params = pa.ListArray.from_arrays(pa.array(np.arange(0, 3 * E + 1, 3, dtype=np.int32)),
                                      pa.StructArray.from_arrays([keys, value], fields=list(GA4_PARAM)))
    days = ts.astype("datetime64[D]")
    uniq, inv = np.unique(days, return_inverse=True)
    event_date = np.array([str(d).replace("-", "") for d in uniq], dtype=object)[inv]
    tfields = list(GA4_SCHEMA.field("traffic_source").type)
    table = pa.table({
        "event_date": pa.array(event_date, type=pa.string()),
        "event_timestamp": pa.array(ts_us, type=pa.int64()),
        "event_name": pa.array(np.array(EVENT_CODES, dtype=object)[ec], type=pa.string()),
        "event_params": params,
        "user_pseudo_id": pa.array(pseudo[contact].astype(object), type=pa.string()),
        "user_id": user_id,
        "traffic_source": pa.StructArray.from_arrays(
            [pa.array(tname[contact].astype(object)), pa.array(tmed[contact].astype(object)),
             pa.array(tsrc[contact].astype(object))], fields=tfields),
        "device": pa.StructArray.from_arrays([pa.array(device[contact].astype(object))],
                                             fields=list(GA4_SCHEMA.field("device").type)),
        "geo": pa.StructArray.from_arrays(
            [pa.array(np.full(E, "United States", dtype=object)), pa.array(region[contact].astype(object))],
            fields=list(GA4_SCHEMA.field("geo").type)),
    })
    return table.cast(GA4_SCHEMA)

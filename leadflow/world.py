"""The synthetic B2B world: accounts, buying groups, latent intent, engagement, routing and outcomes.

Time runs in weeks (Monday decisions). Everything that does not depend on the routing policy
(accounts, intent, engagement, the uniforms that decide outcomes) is drawn once per world, so two
policies on the same world differ only through who gets called.

The decision unit is the account. A call opens opportunities for many accounts, but it raises won
ARR only for persuadables; for sleeping dogs it lowers the inbound hazard for 26 weeks.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict

from .anchors import ROOT, SIZE_BOUNDS, SIZE_CLASSES, load_calendar, load_firms
from .rng import stream
from .types import ProductionState, RawTables, RoutingPolicy, Selection

Recorder = Callable[[int, date, pd.DataFrame, Selection, str], None]

EVENTS = ["visits", "pricing", "email_clicks", "forms", "webinars"]
LOST, SURE, PERSUADABLE, SLEEPING = 0, 1, 2, 3
TYPE_NAMES = {LOST: "lost", SURE: "sure", PERSUADABLE: "persuadable", SLEEPING: "sleeping"}
ROLE_NAMES = ["decision_maker", "champion", "user", "it"]
TITLES = {
    "decision_maker": ["VP of Operations", "Chief Operating Officer", "VP Finance", "Director of Operations"],
    "champion": ["Operations Manager", "Finance Manager", "Head of Revenue Operations"],
    "user": ["Analyst", "Specialist", "Coordinator", "Accountant"],
    "it": ["IT Manager", "Systems Administrator", "Solutions Architect"],
}
TITLE_ROLE = {t: r for r, ts in TITLES.items() for t in ts}
HORIZON = 26  # weeks: 180-day outcome window
HIDDEN_COLUMNS = {
    "fit", "intent", "mu", "sleeping_trait", "sector_fit", "eta", "role", "rtype", "response_type",
    "p_opp90_0", "p_opp90_1", "p_won180_0", "p_won180_1", "arr180_0", "arr180_1", "rep_signal",
    "true_account_id", "consent",
}
FEATURES = ["points", "visits_4w", "visits_13w", "pricing_4w", "pricing_13w", "email_clicks_13w",
            "forms_13w", "webinars_13w", "n_leads_active", "roles_engaged", "senior_active"]


class WorldConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scale: str
    n_accounts: int
    k: int
    drifts_on: bool
    start: date
    end: date
    production_start: date
    capacity: dict[str, float]
    market: dict[str, Any]
    intent: dict[str, float]
    engagement: dict[str, Any]
    legacy: Any
    outcome: dict[str, Any]
    response: Any
    drifts: dict[str, dict[str, Any]]
    config_hash: str


class _Section(BaseModel):
    model_config = ConfigDict(extra="allow")

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


def load_world_config(path: Path | None = None, scale: str = "pilot", drifts: bool = True) -> WorldConfig:
    path = path or ROOT / "configs" / "world.yaml"
    text = Path(path).read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    n = int(raw["scales"][scale])
    k = max(1, round(raw["capacity"]["per_30000_accounts"] * n / 30000))
    return WorldConfig(
        scale=scale, n_accounts=n, k=k, drifts_on=drifts,
        start=raw["dates"]["start"], end=raw["dates"]["end"],
        production_start=raw["dates"]["production_start"],
        capacity=raw["capacity"], market=raw["market"], intent=raw["intent"],
        engagement=raw["engagement"], legacy=_Section(**raw["legacy"]), outcome=raw["outcome"],
        response=_Section(**raw["response"]), drifts=raw["drifts"],
        config_hash=hashlib.sha256(text.encode()).hexdigest()[:12],
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _rolling(cum: np.ndarray, t: int, width: int) -> np.ndarray:
    """Sum over weeks [t - width, t - 1] from a cumulative array with a leading zero row."""
    lo = max(0, t - width)
    return cum[t] - cum[lo]


@dataclass
class HiddenTables:
    """Truth only: never passed to an estimator."""

    accounts: pd.DataFrame
    intent: np.ndarray
    rtype: np.ndarray
    eligible_weeks: list[tuple[int, np.ndarray]] = field(default_factory=list)

    def type_shares_among_eligible(self) -> dict[str, float]:
        counts = np.zeros(4)
        for t, idx in self.eligible_weeks:
            counts += np.bincount(self.rtype[t, idx], minlength=4)
        total = counts.sum() or 1.0
        return {TYPE_NAMES[i]: counts[i] / total for i in range(4)}


class World:
    def __init__(self, cfg: WorldConfig, seed: int):
        self.cfg, self.seed = cfg, seed
        self.cal = load_calendar()
        first = cfg.start + timedelta(days=(7 - cfg.start.weekday()) % 7)
        n_weeks = ((cfg.end - first).days // 7) + 1
        self.n_decision_weeks = n_weeks
        self.W = n_weeks + HORIZON + 1
        self.mondays = [first + timedelta(weeks=t) for t in range(self.W)]
        self.day_of = np.array([(m - cfg.start).days for m in self.mondays])
        self._build_accounts()
        self._build_calendar_effects()
        self._build_intent()
        self._build_types()
        self._build_contacts_and_engagement()
        self._acc_np = {c: self.accounts[c].to_numpy() for c in ("naics2", "size_class", "employees", "region")}

    # ------------------------------------------------------------------ static world
    def _build_accounts(self) -> None:
        cfg, rng = self.cfg, stream(self.seed, "accounts")
        firms = load_firms()
        row = rng.choice(len(firms), size=cfg.n_accounts, p=(firms.firms / firms.firms.sum()).to_numpy())
        a = firms.iloc[row][["naics2", "size_class"]].reset_index(drop=True)
        a["size_class"] = a["size_class"].astype(str)
        lo = a.size_class.map(lambda s: SIZE_BOUNDS[s][0]).to_numpy()
        hi = a.size_class.map(lambda s: SIZE_BOUNDS[s][1]).to_numpy()
        a["employees"] = np.round(np.exp(np.log(lo) + rng.random(cfg.n_accounts) * (np.log(hi) - np.log(lo)))).astype(int)
        regions = cfg.market["regions"]
        a["region"] = rng.choice(list(regions), size=cfg.n_accounts, p=list(regions.values()))
        a.insert(0, "account_id", np.arange(cfg.n_accounts))
        from .crm import account_names

        a["name"], a["domain"] = account_names(a.naics2.to_numpy(), stream(self.seed, "names"))
        sectors = sorted(firms.naics2.unique())
        sector_fit = dict(zip(sectors, rng.normal(0, cfg.market["sector_fit_sd"], len(sectors)), strict=True))
        w = cfg.market["fit_weights"]
        h = pd.DataFrame({"account_id": a.account_id})
        h["sector_fit"] = a.naics2.map(sector_fit).to_numpy()
        size_fit = a.size_class.map(cfg.market["size_fit"]).to_numpy()
        h["fit"] = w["sector"] * h.sector_fit + w["size"] * size_fit + w["noise"] * rng.normal(size=cfg.n_accounts)
        h["mu"] = rng.normal(cfg.intent["account_mean_mu"], cfg.intent["account_mean_sd"], cfg.n_accounts)
        small = a.size_class.isin(cfg.response["sleeping_sizes"]).to_numpy()
        h["sleeping_trait"] = small & (rng.random(cfg.n_accounts) < cfg.response["sleeping_trait_p"])
        self.accounts, self.hidden_accounts = a, h
        self.fit = h.fit.to_numpy()
        self.sleep_trait = h.sleeping_trait.to_numpy()
        self.size_idx = a.size_class.map({s: i for i, s in enumerate(SIZE_CLASSES)}).to_numpy()
        d4 = cfg.drifts["d4_budget_freeze"]
        self.frozen_sector = a.naics2.isin(d4["sectors"]).to_numpy()
        o = cfg.outcome
        self.value_mean = a.size_class.map(o["value_median"]).to_numpy() * np.exp(o["value_sigma"] ** 2 / 2)
        self.cycle_lo = a.size_class.map(lambda s: o["cycle_days"][s][0]).to_numpy().astype(float)
        self.cycle_hi = a.size_class.map(lambda s: o["cycle_days"][s][1]).to_numpy().astype(float)

    def _build_calendar_effects(self) -> None:
        hol = set(self.cal.holidays)
        self.eng_mult = np.ones(self.W)
        self.haz_mult = np.ones(self.W)
        for t, m in enumerate(self.mondays):
            days = {m + timedelta(days=i) for i in range(7)}
            if any(date(m.year, 12, 25) <= d <= date(m.year, 12, 31) for d in days):
                self.eng_mult[t], self.haz_mult[t] = 0.4, 0.4
            elif days & hol:
                self.eng_mult[t], self.haz_mult[t] = 0.6, 0.7
        on = self.cfg.drifts_on
        dr = self.cfg.drifts
        self.d4_on = np.array([on and m >= dr["d4_budget_freeze"]["start"] for m in self.mondays])
        self.d5_on = np.array([on and m >= dr["d5_price"]["start"] for m in self.mondays])
        self.d2_on = np.array([on and m >= dr["d2_paid_social"]["start"] for m in self.mondays])

    def _build_intent(self) -> None:
        cfg, rng = self.cfg, stream(self.seed, "intent")
        n, ip = cfg.n_accounts, cfg.intent
        phi, sd = ip["ar_phi"], ip["stationary_sd"]
        x = np.empty((self.W, n), dtype=np.float32)
        x[0] = rng.normal(0, sd, n)
        innov = sd * np.sqrt(1 - phi**2)
        for t in range(1, self.W):
            x[t] = phi * x[t - 1] + innov * rng.normal(size=n)
        months = self.accounts.naics2.map(self.cal.fiscal_month).to_numpy()
        bump = np.zeros((self.W, n), dtype=np.float32)
        for m in np.unique(months):
            col = np.empty(self.W)
            for t, d in enumerate(self.mondays):
                fye = _month_end(d.year, m)
                if fye < d:
                    fye = _month_end(d.year + 1, m)
                weeks_to = (fye - d).days / 7
                col[t] = ip["fiscal_bump"] * np.exp(-0.5 * ((weeks_to - 6) / ip["fiscal_bump_width_weeks"]) ** 2)
            bump[:, months == m] = col[:, None]
        q_end = np.array([_days_to_quarter_end(d) <= 13 for d in self.mondays]) * ip["quarter_end_bump"]
        self.intent = x + bump + q_end[:, None].astype(np.float32) + self.hidden_accounts.mu.to_numpy()[None, :].astype(np.float32)

    def _build_types(self) -> None:
        """Hidden response type by account and week. A sure thing would open an opportunity within
        26 weeks with no call at all; persuadables are in market without that; sleeping dogs are
        small self-directed buyers early in research; lost causes have no fit or no intent."""
        r = self.cfg.response
        c1, c2 = r["intent_cuts"]
        log_s = np.zeros((self.W + 1, self.cfg.n_accounts))
        for t in range(self.W):
            log_s[t + 1] = log_s[t] + np.log1p(-self.hazard(t))
        ahead = np.minimum(np.arange(self.W) + HORIZON, self.W)
        p_opp26 = 1 - np.exp(log_s[ahead] - log_s[: self.W])
        no_fit = self.fit[None, :] < r["fit_floor"]
        sure = ~no_fit & (p_opp26 >= r["sure_p_opp"])
        lost = ~sure & (no_fit | (self.intent <= c1))
        sleeping = ~lost & ~sure & (self.intent <= c2) & self.sleep_trait[None, :]
        rt = np.full(self.intent.shape, PERSUADABLE, dtype=np.int8)
        rt[lost], rt[sure], rt[sleeping] = LOST, SURE, SLEEPING
        self.rtype = rt

    def _build_contacts_and_engagement(self) -> None:
        cfg, rng = self.cfg, stream(self.seed, "contacts")
        e = cfg.engagement
        n_c = 1 + rng.binomial(7, self.accounts.size_class.map(cfg.market["contacts_p"]).to_numpy())
        acc = np.repeat(self.accounts.account_id.to_numpy(), n_c)
        C = len(acc)
        roles = cfg.market["roles"]
        role = rng.choice(len(ROLE_NAMES), size=C, p=[roles[r] for r in ROLE_NAMES])
        eta = rng.normal(0, e["eta_sd"], C)
        title = np.array([TITLES[ROLE_NAMES[r]][rng.integers(len(TITLES[ROLE_NAMES[r]]))] for r in role])
        shift = np.array([e["role_shift"][ROLE_NAMES[r]] for r in role]) + eta
        self.c_acc, self.c_role, self.c_title = acc, role, title
        self.acc_start = np.concatenate([[0], np.cumsum(n_c)[:-1]])  # contacts are contiguous by account
        src_names = list(e["sources"])
        src_p = np.array(list(e["sources"].values()))
        known_week = np.full(C, -1)
        source = np.empty(C, dtype=object)
        lead_day = np.zeros(C, dtype=int)
        acc_counts = np.zeros((self.W, cfg.n_accounts, len(EVENTS)), dtype=np.int16)
        points = np.zeros((self.W, C), dtype=np.float32)
        active = np.zeros((self.W, C), dtype=bool)
        rows: list[np.ndarray] = []
        anon_rows: list[np.ndarray] = []
        lp = cfg.legacy["points"]
        social_a, social_b = cfg.drifts["d2_paid_social"]["form_rate"]
        for t in range(self.W):
            g = stream(self.seed, "engagement", t)
            it = self.intent[t, acc].astype(float)
            counts = np.empty((C, len(EVENTS)), dtype=np.int64)
            for j, ev in enumerate(EVENTS):
                a_, b_ = e[ev]
                counts[:, j] = g.poisson(np.exp(a_ + b_ * it + shift) * self.eng_mult[t])
            social = np.zeros(C, dtype=np.int64)
            if self.d2_on[t]:
                social = g.poisson(np.exp(social_a + social_b * it) * self.eng_mult[t])
            counts[:, 3] += social
            new = (known_week < 0) & ((counts[:, 3] > 0) | (counts[:, 4] > 0))
            if new.any():
                idx = np.flatnonzero(new)
                known_week[idx] = t
                s = rng.choice(len(src_names), size=len(idx), p=src_p)
                src = np.array(src_names, dtype=object)[s]
                src[counts[idx, 4] > 0] = "webinar"
                src[(social[idx] > 0) & (counts[idx, 3] - social[idx] == 0)] = "paid_social"
                source[idx] = src
                lead_day[idx] = self.day_of[t] + g.integers(0, 7, size=len(idx))
            known = (known_week >= 0) & (known_week <= t)
            any_ev = counts.sum(1) > 0
            obs = known & any_ev
            active[t] = obs
            web = ~known & ((counts[:, 0] > 0) | (counts[:, 1] > 0))
            if web.any():  # site visits of contacts not yet known: seen only by web analytics
                idx = np.flatnonzero(web)
                anon_rows.append(np.column_stack([idx, np.full(len(idx), t), counts[idx, :2]]))
            if obs.any():
                idx = np.flatnonzero(obs)
                np.add.at(acc_counts[t], acc[idx], counts[idx].astype(np.int16))
                rows.append(np.column_stack([idx, np.full(len(idx), t), counts[idx]]))
                pts = (np.minimum(counts[idx, 0] * lp["visit"], lp["visit_cap"]) + counts[idx, 1] * lp["pricing"]
                       + counts[idx, 2] * lp["email_click"] + counts[idx, 3] * lp["form"] + counts[idx, 4] * lp["webinar"])
                points[t, idx] = pts
        self.known_week, self.lead_source, self.lead_day = known_week, source, lead_day
        self.acc_counts = acc_counts
        eng = np.concatenate(rows) if rows else np.zeros((0, 2 + len(EVENTS)), dtype=np.int64)
        self.engagement_rows = eng
        self.anon_web_rows = np.concatenate(anon_rows) if anon_rows else np.zeros((0, 4), dtype=np.int64)
        # rolling features, decided on Monday t from weeks t-13 .. t-1
        z = np.zeros((1, *acc_counts.shape[1:]), dtype=np.int32)
        self.acc_cum = np.concatenate([z, np.cumsum(acc_counts, axis=0, dtype=np.int32)])
        za = np.zeros((1, C), dtype=np.int32)
        self.act_cum = np.concatenate([za, np.cumsum(active, axis=0, dtype=np.int32)])
        rw = cfg.legacy["recent_weeks"]
        pc = np.concatenate([np.zeros((1, C), dtype=np.float32), np.cumsum(points, axis=0, dtype=np.float32)])
        title_pts = np.array([cfg.legacy["title_points"][ROLE_NAMES[r]] for r in role], dtype=np.float32)
        acc_points = np.zeros((self.W, cfg.n_accounts), dtype=np.float32)
        for t in range(self.W):
            recent = _rolling(pc, t, rw)
            older = _rolling(pc, t, 13) - recent
            known = (known_week >= 0) & (known_week < t)
            lead_pts = np.where(known, recent + 0.5 * older + title_pts, 0.0)
            acc_points[t] = np.maximum.reduceat(lead_pts, self.acc_start)
        self.acc_points = acc_points

    # ------------------------------------------------------------------ per-week helpers
    def _feature_arrays(self, t: int) -> dict[str, np.ndarray]:
        """Observable account features on Monday t, from known-lead activity in weeks t-13 .. t-1."""
        c4, c13 = _rolling(self.acc_cum, t, 4), _rolling(self.acc_cum, t, 13)
        act = _rolling(self.act_cum, t, 13) > 0
        A = self.acc_start
        roles = np.zeros(self.cfg.n_accounts, dtype=np.int32)
        for r in range(len(ROLE_NAMES)):
            roles += np.add.reduceat((act & (self.c_role == r)).astype(np.int32), A) > 0
        senior = np.add.reduceat((act & (self.c_role == 0)).astype(np.int32), A) > 0
        return {
            "points": self.acc_points[t],
            "visits_4w": c4[:, 0], "visits_13w": c13[:, 0], "pricing_4w": c4[:, 1], "pricing_13w": c13[:, 1],
            "email_clicks_13w": c13[:, 2], "forms_13w": c13[:, 3], "webinars_13w": c13[:, 4],
            "n_leads_active": np.add.reduceat(act.astype(np.int32), A),
            "roles_engaged": roles, "senior_active": senior.astype(int),
        }

    def features_week(self, t: int) -> pd.DataFrame:
        """Observable account features on Monday t, from known-lead activity in weeks t-13 .. t-1."""
        return pd.DataFrame({"account_id": np.arange(self.cfg.n_accounts), **self._feature_arrays(t)})

    def eligible_frame(self, t: int, idx: np.ndarray) -> pd.DataFrame:
        """What a routing rule sees on Monday t: firmographics and features of the eligible accounts."""
        cols: dict[str, np.ndarray] = {"account_id": np.asarray(idx)}
        for c in ("naics2", "size_class", "employees", "region"):
            cols[c] = self._acc_np[c][idx]
        cols.update({k: v[idx] for k, v in self._feature_arrays(t).items()})
        return pd.DataFrame(cols)

    def lead_active(self, t: int) -> np.ndarray:
        act = _rolling(self.act_cum, t, 13) > 0
        return np.add.reduceat(act.astype(np.int32), self.acc_start) > 0

    def hazard(self, t: int, annoyed: np.ndarray | None = None) -> np.ndarray:
        o = self.cfg.outcome["hazard"]
        h = _sigmoid(o["a"] + o["intent"] * self.intent[t] + o["fit"] * self.fit + o["sleeping"] * self.sleep_trait)
        h = h * self.haz_mult[t]
        if self.d4_on[t]:
            h = np.where(self.frozen_sector, h * self.cfg.drifts["d4_budget_freeze"]["hazard_mult"], h)
        if annoyed is not None:
            h = np.where(annoyed, h * self.cfg.outcome["sleeping_suppression"], h)
        return h

    def win_inbound(self, t: int) -> np.ndarray:
        o = self.cfg.outcome["win_inbound"]
        p = _sigmoid(o["a"] + o["intent"] * self.intent[t] + o["fit"] * self.fit)
        return self._d4_win(t, p)

    def win_call(self, t: int) -> np.ndarray:
        o = self.cfg.outcome["win_call"]
        rt = self.rtype[t]
        p = np.select(
            [rt == SURE, rt == PERSUADABLE, rt == LOST, rt == SLEEPING],
            [self.win_inbound(t), self._d4_win(t, _sigmoid(o["persuadable_a"] + o["persuadable_fit"] * self.fit)),
             self._d4_win(t, np.full(len(rt), o["lost"])), self._d4_win(t, np.full(len(rt), o["sleeping"]))],
        )
        return p

    def _d4_win(self, t: int, p: np.ndarray) -> np.ndarray:
        if self.d4_on[t]:
            return np.where(self.frozen_sector, p * self.cfg.drifts["d4_budget_freeze"]["win_mult"], p)
        return p

    def call_open(self, t: int) -> np.ndarray:
        q = self.cfg.outcome["call_open"]
        lut = np.array([q["lost"], q["sure"], q["persuadable"], q["sleeping"]])
        return lut[self.rtype[t]]

    def value_mean_at(self, t: int) -> np.ndarray:
        mult = self.cfg.drifts["d5_price"]["value_mult"] if self.d5_on[t] else 1.0
        return self.value_mean * mult

    # ------------------------------------------------------------------ potential outcomes (truth)
    def potential_outcomes(self, t: int, idx: np.ndarray, annoyed_until: np.ndarray | None = None) -> pd.DataFrame:
        """Expected outcomes of accounts `idx` (prospects on Monday t) with one call now against no call,
        and no other call in the following 180 days. Intention to treat: the call connects at the
        configured rate. Exact under the simulator's own rules."""
        H = HORIZON
        n = len(idx)
        au = np.zeros(self.cfg.n_accounts, dtype=int) if annoyed_until is None else annoyed_until
        h = np.empty((H, n))
        pw_in = np.empty((H, n))
        vm = np.empty((H, n))
        for j in range(H):
            h[j] = self.hazard(t + j, annoyed=(au > t + j))[idx]
            pw_in[j] = self.win_inbound(t + j)[idx]
            vm[j] = self.value_mean_at(t + j)[idx]
        lo, hi = self.cycle_lo[idx], self.cycle_hi[idx]
        jj = np.arange(H)[:, None]
        pclose = np.zeros((H, n))
        for off in range(7):
            pclose += np.clip((181 - 7 * jj - off - lo[None, :]) / (hi - lo)[None, :], 0, 1)
        pclose /= 7
        surv0 = np.vstack([np.ones(n), np.cumprod(1 - h, axis=0)[:-1]])
        f0 = h * surv0
        sleeping = self.rtype[t, idx] == SLEEPING
        supp = self.cfg.outcome["sleeping_suppression"]
        h1 = h.copy()
        h1[1:, sleeping] = h1[1:, sleeping] * supp
        q = self.call_open(t)[idx]
        pw_call = self.win_call(t)[idx]
        f1 = np.zeros((H, n))
        f1_call0 = (1 - h[0]) * q  # call-sourced opportunity in week 0
        f1[0] = h[0]
        s = (1 - h[0]) * (1 - q)
        for j in range(1, H):
            f1[j] = h1[j] * s
            s = s * (1 - h1[j])
        c = self.cfg.capacity["connect_rate"]

        def summarize(f: np.ndarray, call0: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            opp90 = f[:13].sum(0) + (call0 if call0 is not None else 0)
            won = (f * pw_in * pclose).sum(0)
            arr = (f * pw_in * pclose * vm).sum(0)
            if call0 is not None:
                won = won + call0 * pw_call * pclose[0]
                arr = arr + call0 * pw_call * pclose[0] * vm[0]
            return opp90, won, arr

        o0, w0, a0 = summarize(f0, None)
        oc, wc, ac = summarize(f1, f1_call0)
        out = pd.DataFrame({
            "account_id": idx, "week": self.mondays[t], "rtype": self.rtype[t, idx],
            "p_opp90_0": o0, "p_opp90_1": c * oc + (1 - c) * o0,
            "p_won180_0": w0, "p_won180_1": c * wc + (1 - c) * w0,
            "arr180_0": a0, "arr180_1": c * ac + (1 - c) * a0,
        })
        return out

    @property
    def world_id(self) -> str:
        return f"{self.cfg.scale}-seed{self.seed}" + ("" if self.cfg.drifts_on else "-nodrift")

    def people(self) -> pd.DataFrame:
        """Lead records of every known contact (and duplicates), with hidden keys. Policy-free."""
        cached = getattr(self, "_people", None)
        if cached is None:
            from .crm import people

            cached = people(self)
            self._people = cached
        return cached

    # ------------------------------------------------------------------ simulation
    def week_index(self, d: date) -> int:
        return int(np.searchsorted(np.array(self.mondays, dtype="datetime64[D]"), np.datetime64(d)))

    def legacy_policy(self) -> RoutingPolicy:
        from .policies import LegacyPoints

        return LegacyPoints(cutoff=self.cfg.legacy["cutoff"], cherry_pick=self.cfg.legacy["cherry_pick"])

    def run(self, policy: RoutingPolicy, start: date, end: date, tail_weeks: int = HORIZON,
            recorder: Recorder | None = None) -> Run:
        """Simulate from the world's first week to `end` plus a tail without calls.

        Weeks before `start` follow the legacy points rule; weeks from `start` to `end` follow
        `policy`; the tail lets outcomes of the last decisions mature. `recorder`, if given, receives
        every routed week: index, Monday, the eligible frame the rule saw, its selection and the
        phase ("legacy" or "production").
        """
        from .policies import NoCall

        cfg, n = self.cfg, self.cfg.n_accounts
        cap = cfg.capacity
        legacy, nocall = self.legacy_policy(), NoCall()
        t_start, t_end = self.week_index(start), min(self.week_index(end + timedelta(days=1)), self.n_decision_weeks)
        t_last = min(t_end + tail_weeks, self.W - 1)
        status = np.zeros(n, dtype=np.int8)      # 0 prospect, 1 open opportunity, 2 customer, 3 lost cool-down
        close_day = np.full(n, 10**9)
        cur_won = np.zeros(n, dtype=bool)
        lost_until = np.full(n, -1)
        worked_until = np.zeros(n, dtype=int)
        hold_until = np.zeros(n, dtype=int)
        annoyed_until = np.zeros(n, dtype=int)
        run = Run(self, policy, start, end, t_end)
        opps: list[tuple] = run._opps_rows
        decisions: list[tuple] = run._dec_rows
        elig_weeks: list[tuple[int, np.ndarray]] = []
        annoy_log: list[tuple[int, int, int]] = []
        for t in range(t_last):
            d = self.day_of[t]
            closing = (status == 1) & (close_day < d)
            status[closing & cur_won] = 2
            lost_now = closing & ~cur_won
            status[lost_now] = 3
            lost_until[lost_now] = close_day[lost_now] + cfg.outcome["lost_cooldown_days"]
            status[(status == 3) & (lost_until < d)] = 0
            pol = legacy if t < t_start else (policy if t < t_end else nocall)
            treated = np.zeros(n, dtype=bool)
            u = stream(self.seed, "outcome", t).random((6, n))
            if t < t_end:
                elig = (status == 0) & self.lead_active(t) & (worked_until <= t) & (hold_until <= t)
                idx = np.flatnonzero(elig)
                elig_weeks.append((t, idx))
                if len(idx) and not isinstance(pol, NoCall):
                    feats = self.eligible_frame(t, idx)
                    state = ProductionState(week=self.mondays[t], observed=run._observed_until(t),
                                            oracle=self._oracle(t, idx, annoyed_until))
                    sel = pol.select(state, feats, cfg.k, stream(self.seed, "policy", t))
                    if recorder is not None:
                        recorder(t, self.mondays[t], feats, sel, "legacy" if t < t_start else "production")
                    for arm, ids in (("called", sel.called), ("holdout", sel.holdout), ("explore", sel.explore)):
                        ids_a = np.asarray(ids, dtype=int)
                        if arm == "holdout":
                            hold_until[ids_a] = t + int(cap["holdout_lock_weeks"])
                        else:
                            treated[ids_a] = True
                            worked_until[ids_a] = t + int(cap["worked_cooldown_weeks"])
                        conn = (u[0, ids_a] < cap["connect_rate"]) & (arm != "holdout")
                        decisions.extend(zip([t] * len(ids_a), ids_a, [arm] * len(ids_a), conn, strict=True))
            connected = treated & (u[0] < cap["connect_rate"])
            prospect = status == 0
            h = self.hazard(t, annoyed=annoyed_until > t)
            spont = prospect & (u[1] < h)
            call_opp = prospect & connected & ~spont & (u[2] < self.call_open(t))
            sleep_hit = prospect & connected & (self.rtype[t] == SLEEPING)
            annoyed_until[sleep_hit] = t + HORIZON + 1
            for a in np.flatnonzero(sleep_hit):
                annoy_log.append((t, int(a), t + HORIZON + 1))
            new = spont | call_opp
            if new.any():
                nid = np.flatnonzero(new)
                pw = np.where(call_opp[nid], self.win_call(t)[nid], self.win_inbound(t)[nid])
                won = u[3, nid] < pw
                created = d + np.floor(u[4, nid] * 7).astype(int)
                L = np.floor(self.cycle_lo[nid] + u[5, nid] * (self.cycle_hi[nid] - self.cycle_lo[nid])).astype(int)
                z = stream(self.seed, "value", t).normal(size=n)[nid]
                med = self.value_mean_at(t)[nid] * np.exp(-cfg.outcome["value_sigma"] ** 2 / 2)
                amount = np.round(med * np.exp(cfg.outcome["value_sigma"] * z), -2)
                status[nid], close_day[nid], cur_won[nid] = 1, created + L, won
                for k_, a in enumerate(nid):
                    opps.append((int(a), t, int(created[k_]), int(created[k_] + L[k_]), bool(won[k_]),
                                 float(amount[k_]), "sales" if call_opp[a] else "inbound"))
        run.export_day = int(self.day_of[t_last])
        run._finish(opps, decisions, elig_weeks, annoy_log)
        return run

    def _oracle(self, t: int, idx: np.ndarray, annoyed_until: np.ndarray):
        cache: dict[str, pd.Series] = {}

        def oracle(name: str) -> pd.Series:
            if name not in cache:
                if name == "rep_signal":
                    noise = stream(self.seed, "rep", t).normal(size=self.cfg.n_accounts)
                    v = self.intent[t] + self.cfg.legacy["rep_signal_noise"] * noise
                    cache[name] = pd.Series(v[idx], index=idx)
                else:
                    po = self.potential_outcomes(t, idx, annoyed_until).set_index("account_id")
                    cache["p_called"] = po.p_won180_1
                    cache["uplift_arr"] = po.arr180_1 - po.arr180_0
                    cache["uplift_opp"] = po.p_opp90_1 - po.p_opp90_0
                    cache["uplift_won"] = po.p_won180_1 - po.p_won180_0
            return cache[name]

        return oracle


def _month_end(year: int, month: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    return nxt - timedelta(days=1)


def _days_to_quarter_end(d: date) -> int:
    qm = ((d.month - 1) // 3 + 1) * 3
    return (_month_end(d.year, qm) - d).days


class Run:
    """One simulated history under a routing policy."""

    def __init__(self, world: World, policy: RoutingPolicy, start: date, end: date, t_end: int):
        self.world, self.policy, self.start, self.end, self.t_end = world, policy, start, end, t_end
        self.weeks = world.mondays[:t_end]
        self.policy_tag = type(policy).__name__
        self.export_day = int(world.day_of[-1])
        self._opps_rows: list[tuple] = []
        self._dec_rows: list[tuple] = []
        self._done = False

    def _frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        w = self.world
        o = pd.DataFrame(self._opps_rows,
                         columns=["account_id", "week_idx", "created_day", "close_day", "is_won", "amount", "source"])
        o.insert(0, "opp_id", np.arange(len(o)))
        o["created_date"] = pd.to_datetime(w.cfg.start) + pd.to_timedelta(o.created_day, unit="D")
        o["close_date"] = pd.to_datetime(w.cfg.start) + pd.to_timedelta(o.close_day, unit="D")
        dcs = pd.DataFrame(self._dec_rows, columns=["week_idx", "account_id", "arm", "connected"])
        dcs["week"] = pd.to_datetime([w.mondays[t] for t in dcs.week_idx]) if len(dcs) else pd.Series(dtype="datetime64[ns]")
        return o, dcs

    def _finish(self, opps, decisions, elig_weeks, annoy_log) -> None:
        w = self.world
        self.opps_all, self.decisions_all = self._frames()
        self._done = True
        self.elig_weeks = elig_weeks
        self._elig = {t: idx for t, idx in elig_weeks}
        self.annoy_log = annoy_log
        self.hidden = HiddenTables(accounts=w.hidden_accounts, intent=w.intent, rtype=w.rtype, eligible_weeks=elig_weeks)

    # ---- observed views
    def _observed_until(self, t: int):
        return lambda: self._observed(t)

    def _observed(self, t: int) -> RawTables:
        """Observed tables as known on Monday t (events strictly before that day)."""
        w = self.world
        d = w.day_of[t] if t < w.W else w.day_of[-1]
        monday = pd.Timestamp(w.mondays[t]) if t < w.W else pd.Timestamp(w.mondays[-1])
        known = (w.known_week >= 0) & (w.lead_day < d)
        lid = np.flatnonzero(known)
        leads = pd.DataFrame({
            "lead_id": lid, "account_id": w.c_acc[lid],
            "created_date": pd.to_datetime(w.cfg.start) + pd.to_timedelta(w.lead_day[lid], unit="D"),
            "source": w.lead_source[lid].astype(str), "title": w.c_title[lid],
            "email_domain": w.accounts.domain.to_numpy()[w.c_acc[lid]],
        })
        er = w.engagement_rows
        er = er[er[:, 1] < t]
        eng = pd.DataFrame(er[:, 2:], columns=EVENTS)
        eng.insert(0, "week", pd.to_datetime(np.array(w.mondays, dtype="datetime64[D]")[er[:, 1]]))
        eng.insert(0, "account_id", w.c_acc[er[:, 0]])
        eng.insert(0, "lead_id", er[:, 0])
        opps_all, decisions_all = (self.opps_all, self.decisions_all) if self._done else self._frames()
        o = opps_all[opps_all.created_day < d].copy()
        closed = o.close_day < d
        o.loc[~closed, "close_date"] = pd.NaT
        o["is_won"] = o.is_won.where(closed, other=pd.NA).astype("boolean")
        o["is_closed"] = closed
        o = o[["opp_id", "account_id", "created_date", "close_date", "is_closed", "is_won", "amount", "source"]].reset_index(drop=True)
        dc = decisions_all[decisions_all.week < monday][["week", "account_id", "arm", "connected"]].reset_index(drop=True)
        acc = w.accounts[["account_id", "name", "domain", "naics2", "size_class", "employees", "region"]].copy()
        return RawTables(accounts=acc, leads=leads, engagement=eng, opportunities=o, decisions=dc)

    def observed(self) -> RawTables:
        return self._observed(self.t_end)

    @property
    def export_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.world.cfg.start) + pd.Timedelta(days=self.export_day)

    def people(self) -> pd.DataFrame:
        """Lead records created before the export date, with hidden keys (see crm.people)."""
        p = self.world.people()
        return p[p.CreatedDate < self.export_date].reset_index(drop=True)

    def raw_full(self) -> RawTables:
        """Observed tables plus the raw source-system exports: GA4 events, marketing automation and
        CRM objects, as of the export date (the last simulated day)."""
        from .crm import crm_tables
        from .map import map_tables
        from .web import ga4_events

        base = self.observed()
        p = self.people()
        extra: dict[str, Any] = {"ga4_events": ga4_events(self.world, self.export_day, p)}
        extra.update(map_tables(self.world, self.export_day, p))
        extra.update(crm_tables(self))
        dc = self.decisions_all
        extra["exp_assignments"] = pd.DataFrame({
            "week": dc.week, "AccountId": [_sf_account(a) for a in dc.account_id], "arm": dc.arm,
        })
        return RawTables(accounts=base.accounts, leads=base.leads, engagement=base.engagement,
                         opportunities=base.opportunities, decisions=base.decisions, extra=extra)

    def state_at(self, week: date) -> ProductionState:
        t = self.world.week_index(week)
        return ProductionState(week=week, observed=self._observed_until(t))

    def eligible_at(self, week: date) -> np.ndarray:
        return self._elig[self.world.week_index(week)]

    def annoyed_until_at(self, t: int) -> np.ndarray:
        au = np.zeros(self.world.cfg.n_accounts, dtype=int)
        for tw, a, until in self.annoy_log:
            if tw < t:
                au[a] = max(au[a], until)
        return au

    def potential_outcomes(self, week: date, idx: np.ndarray | None = None) -> pd.DataFrame:
        t = self.world.week_index(week)
        idx = self._elig[t] if idx is None else idx
        return self.world.potential_outcomes(t, idx, self.annoyed_until_at(t))


def _sf_account(account_id: int) -> str:
    from .schemas import SF_PREFIX, sf_id

    return sf_id(SF_PREFIX["crm_account"], int(account_id))


def write_raw(raw: RawTables, out_dir: Path) -> dict[str, dict[str, int]]:
    """Write the source-system exports as parquet, one file per table. Returns rows and bytes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict[str, int]] = {}
    for name, tbl in raw.extra.items():
        t = tbl if isinstance(tbl, pa.Table) else pa.Table.from_pandas(tbl, preserve_index=False)
        f = out_dir / f"{name}.parquet"
        pq.write_table(t, f, compression="zstd")
        stats[name] = {"rows": t.num_rows, "bytes": f.stat().st_size}
    return stats


def eligible_accounts(state: ProductionState, week: date) -> pd.DataFrame:
    """Eligible accounts computed from observed tables only.

    Eligible: a lead active (any engagement) in the 13 weeks before `week`; not a customer; no open
    opportunity; not in the 180-day cool-down after a lost opportunity; not called in the last 13
    weeks; not drawn to holdout in the last 26 weeks.
    """
    obs = state.observed()
    assert obs is not None
    w = pd.Timestamp(week)
    e = obs.engagement
    active = set(e[(e.week < w) & (e.week >= w - pd.Timedelta(weeks=13))].account_id)
    o = obs.opportunities
    open_ = set(o[~o.is_closed].account_id)
    won = set(o[o.is_closed & (o.is_won == True)].account_id)  # noqa: E712
    cool = set(o[o.is_closed & (o.is_won == False) & (o.close_date + pd.Timedelta(days=180) >= w)].account_id)  # noqa: E712
    dc = obs.decisions
    worked = set(dc[dc.arm.isin(["called", "explore"]) & (dc.week > w - pd.Timedelta(weeks=13))].account_id)
    held = set(dc[(dc.arm == "holdout") & (dc.week > w - pd.Timedelta(weeks=26))].account_id)
    ids = sorted(active - open_ - won - cool - worked - held)
    acc = obs.accounts.set_index("account_id")
    return acc.loc[ids].reset_index()

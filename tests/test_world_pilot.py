from datetime import date

import numpy as np
import pandas as pd
import pytest

from leadflow.policies import LegacyPoints, NoCall, RandomPolicy, ScorePolicy
from leadflow.rng import stream
from leadflow.types import ProductionState, RawTables
from leadflow.world import HIDDEN_COLUMNS, World, eligible_accounts, load_world_config

START, END = date(2022, 1, 1), date(2022, 12, 31)


@pytest.fixture(scope="module")
def cfg():
    return load_world_config(scale="tiny", drifts=False)


@pytest.fixture(scope="module")
def world(cfg):
    return World(cfg, seed=7)


def _frames(t: RawTables) -> dict[str, pd.DataFrame]:
    return {"accounts": t.accounts, "leads": t.leads, "engagement": t.engagement,
            "opportunities": t.opportunities, "decisions": t.decisions}


def test_stream_is_keyed():
    a = stream(1, 5, "outcome").random(4)
    b = stream(1, 5, "outcome").random(4)
    c = stream(1, 6, "outcome").random(4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_same_seed_same_world(cfg):
    r1 = World(cfg, seed=3).run(RandomPolicy(), START, END)
    r2 = World(cfg, seed=3).run(RandomPolicy(), START, END)
    for name, f in _frames(r1.observed()).items():
        pd.testing.assert_frame_equal(f, _frames(r2.observed())[name], obj=name)


def test_crn_untreated_paths_equal(world):
    a = world.run(NoCall(), START, END)
    b = world.run(RandomPolicy(), START, END)
    called = set(b.observed().decisions.query("arm in ['called', 'explore']").account_id)
    assert len(called) > 0
    oa = a.observed().opportunities
    ob = b.observed().opportunities
    keep = lambda o: o[~o.account_id.isin(called)].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(keep(oa).drop(columns="opp_id"), keep(ob).drop(columns="opp_id"))


def test_response_type_shares_in_config_range(world, cfg):
    run = world.run(NoCall(), START, END)
    shares = run.hidden.type_shares_among_eligible()
    for name, (lo, hi) in cfg.response.share_range.items():
        assert lo <= shares[name] <= hi, (name, shares[name])


def test_call_creates_dying_opps(world):
    run = world.run(NoCall(), START, END)
    po = pd.concat([run.potential_outcomes(w) for w in run.weeks[10:40:5]])
    d_opp = (po.p_opp90_1 - po.p_opp90_0).mean()
    d_won = (po.p_won180_1 - po.p_won180_0).mean()
    assert d_opp > d_won > 0


def test_observed_has_no_hidden_columns(world):
    obs = world.run(RandomPolicy(), START, END).observed()
    for name, f in _frames(obs).items():
        assert not (set(f.columns) & HIDDEN_COLUMNS), name


def _state(week):
    return ProductionState(week=week, observed=lambda: None)


def test_short_week_queue():
    eligible = pd.DataFrame({"account_id": np.arange(50), "x": np.linspace(0, 1, 50)})
    pol = ScorePolicy(scorer=lambda X: X["x"], featurize=lambda s, e: e[["x"]], holdout=0.10, explore=0.05)
    sel = pol.select(_state(date(2024, 1, 1)), eligible, k=300, rng=np.random.default_rng(0))
    ids = sel.called + sel.holdout + sel.explore
    assert len(ids) == 50 and len(set(ids)) == 50
    assert len(sel.holdout) == round(0.10 * (len(sel.called) + len(sel.holdout)))


def test_score_policy_full_week_shape():
    eligible = pd.DataFrame({"account_id": np.arange(1000), "x": np.arange(1000.0)})
    pol = ScorePolicy(scorer=lambda X: X["x"], featurize=lambda s, e: e[["x"]], holdout=0.10, explore=0.05)
    sel = pol.select(_state(date(2024, 1, 1)), eligible, k=300, rng=np.random.default_rng(1))
    assert len(sel.explore) == 15 and len(sel.called) + len(sel.holdout) == 285
    assert min(sel.called + sel.holdout) >= 1000 - 285  # top by score
    assert len(set(sel.called + sel.holdout + sel.explore)) == 300


def test_open_opp_not_eligible(world):
    run = world.run(LegacyPoints(cutoff=world.cfg.legacy.cutoff, cherry_pick=world.cfg.legacy.cherry_pick), START, END)
    opps = run.observed().opportunities
    assert len(opps) > 0
    for w in run.weeks[8:52:4]:
        state = run.state_at(w)
        elig = set(eligible_accounts(state, w).account_id)
        ts = pd.Timestamp(w)
        open_now = opps[(opps.created_date < ts) & ((opps.close_date >= ts) | opps.close_date.isna())]
        won_before = opps[(opps.close_date < ts) & (opps.is_won == True)]  # noqa: E712
        assert not (elig & set(open_now.account_id)), w
        assert not (elig & set(won_before.account_id)), w
        assert elig == set(run.eligible_at(w)), w

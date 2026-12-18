from datetime import date

import numpy as np
import pandas as pd
import pytest

from leadflow.loop import (
    holdout_value,
    log_rows,
    policy_value_estimate,
    propensity_rule,
    run_loop,
    run_production,
    static_rule,
    value_uplift_rule,
)
from leadflow.policies import ScorePolicy
from leadflow.scoring import account_features
from leadflow.truth import true_uplift
from leadflow.world import World, load_world_config


def test_score_policy_propensity_sums_to_calls():
    rng = np.random.default_rng(0)
    el = pd.DataFrame({"account_id": np.arange(500), "x": rng.random(500)})
    pol = ScorePolicy(scorer=lambda X: X.x, featurize=lambda st, e: e, holdout=0.10, explore=0.20)
    sel = pol.select(None, el, 50, rng)
    e = pol.last_propensity
    assert e is not None and set(e.index) == set(el.account_id)
    assert e.sum() == pytest.approx(len(sel.called) + len(sel.explore))
    assert (e > 0).all() and (e < 1).all()
    top = el.nlargest(40, "x").account_id
    assert e[top].nunique() == 1 and e[top].iloc[0] == pytest.approx(36 / 40)


@pytest.fixture(scope="module")
def random_log():
    """Production calls from a random top list with a locked 10% holdout and no exploration."""
    w = World(load_world_config(scale="pilot", drifts=True), 23)
    g = np.random.default_rng(5)
    rule = static_rule(lambda el: pd.Series(g.random(len(el)), index=el.index), lambda st, el: el, explore=0.0,
                       name="random", top_is_random=True)
    return run_production(w, rule, retrain_every="never", end=date(2024, 12, 31))


def _truth_of(log, scorer, k, weeks, outcome):
    tot = 0.0
    for wk in weeks:
        el = log.features[wk]
        s = pd.Series(np.asarray(scorer(el), dtype=float), index=el.account_id.to_numpy())
        top = s.sort_values(ascending=False, kind="mergesort").index[:k]
        tot += float(true_uplift(log.run, wk, outcome).reindex(top).sum())
    return tot


def test_log_rows_carry_propensity(random_log):
    rows = log_rows(random_log, date(2025, 7, 1), random_log.weeks("production")[:4])
    assert rows.e.between(0, 1).all() and rows.pi.between(0, 1).all()
    assert rows.groupby("week").t.sum().to_numpy() == pytest.approx(rows.groupby("week").e.sum().to_numpy())
    assert rows.groupby("week").in_top.sum().to_numpy() == pytest.approx(rows.groupby("week").pi.sum().to_numpy())


@pytest.mark.parametrize("outcome", ["opp90", "arr180"])
def test_policy_value_estimate_on_random_log(random_log, outcome):
    weeks = random_log.weeks("production")[:26]

    def scorer(el):
        return el.visits_13w + 3 * el.pricing_13w

    est = policy_value_estimate(random_log, scorer, 60, as_of=date(2025, 7, 1), weeks=weeks, outcome=outcome)
    truth = _truth_of(random_log, scorer, 60, weeks, outcome)
    assert est.se > 0 and est.ci[0] < est.value < est.ci[1]
    assert abs(est.value - truth) < 3 * est.se


@pytest.mark.parametrize("outcome", ["opp90", "arr180"])
def test_holdout_value_of_random_rule(random_log, outcome):
    weeks = random_log.weeks("production")[:26]
    est = holdout_value(random_log, as_of=date(2025, 7, 1), weeks=weeks, outcome=outcome)
    truth = sum(float(true_uplift(random_log.run, wk, outcome).reindex(random_log.selections[wk].called).sum())
                for wk in weeks)
    assert abs(est.value - truth) < 3 * est.se


@pytest.mark.parametrize("kind", ["uplift", "value_uplift", "propensity"])
def test_run_loop_weekly_record(kind):
    w = World(load_world_config(scale="tiny", drifts=True), 4)
    res = run_loop(w, kind, explore=0.2, quarters=2, seed=1, n_jobs=1)
    wk = res.weekly
    assert len(wk) == len(res.log.weeks("production")) and wk.quarter.nunique() == 2
    assert {"qini", "inc_arr", "explore_cost", "holdout_cost", "n_called", "n_explore"} <= set(wk.columns)
    assert (wk.n_explore > 0).all() and np.isfinite(wk.explore_cost).all()
    assert len(res.log.retrain_dates) >= 2


def test_rule_factories_build_score_policies(random_log):
    st = type("S", (), {"week": date(2024, 4, 1), "observed": random_log.observed})()
    for make in (propensity_rule(account_features, explore=0.05, n_jobs=1),
                 value_uplift_rule(account_features, explore=0.05, n_jobs=1, min_arm=50),
                 static_rule(lambda X: X.points, lambda st, el: el, explore=0.05, name="points")):
        pol = make(random_log, st)
        assert isinstance(pol, ScorePolicy)


@pytest.fixture(scope="module")
def exploring_log():
    """Production calls from a random top list with a 30% holdout (K = 6 at tiny scale, so 10% would
    round to none) and 20% exploration."""
    w = World(load_world_config(scale="tiny", drifts=True), 9)
    g = np.random.default_rng(2)
    rule = static_rule(lambda el: pd.Series(g.random(len(el)), index=el.index), lambda st, el: el, explore=0.2,
                       holdout=0.3, name="random", top_is_random=True)
    return run_production(w, rule, retrain_every="never", end=date(2025, 6, 30))


def test_uplift_rule_controls_choose_rows(exploring_log):
    from leadflow.loop import _cate_rows, choose_controls, uplift_rule

    rows = log_rows(exploring_log, date(2025, 7, 1), exploring_log.weeks("production"))
    assert rows.explored.sum() > 0 and rows.holdout.sum() > 0
    assert ((rows.explored == 1) <= (rows.t == 1)).all() and not ((rows.explored == 1) & (rows.holdout == 1)).any()
    every = choose_controls(rows, "all")
    assert ((every.t == 0) & (every.holdout == 0)).any()
    hold = choose_controls(rows, "holdout")
    assert (hold.t == 1).sum() == (rows.t == 1).sum() and (hold[hold.t == 0].holdout == 1).all()
    evh = choose_controls(rows, "explored_vs_holdout")
    assert (evh.t == evh.explored).all() and (evh[evh.t == 0].holdout == 1).all()
    assert len(evh) == int(rows.explored.sum() + rows.holdout.sum())
    picked, note = _cate_rows(exploring_log, date(2025, 7, 1), "matured180", 5, {}, "holdout")
    assert picked is not None and "controls: holdout" in note and (picked[picked.t == 0].holdout == 1).all()
    st = type("S", (), {"week": date(2025, 7, 1), "observed": exploring_log.observed})()
    pol = uplift_rule(account_features, explore=0.1, n_jobs=1, min_arm=5, controls="explored_vs_holdout")(exploring_log, st)
    assert isinstance(pol, ScorePolicy) and "controls: explored_vs_holdout" in exploring_log.models[date(2025, 7, 1)]

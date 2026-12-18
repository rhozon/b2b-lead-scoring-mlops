from datetime import date

import pytest

DEPLOY = date(2024, 1, 1)
DAY = date(2024, 3, 4)


@pytest.fixture(scope="session")
def tiny_run():
    """A tiny world (seed 8) run with the legacy points rule through 2025."""
    from leadflow.world import World, load_world_config

    w = World(load_world_config(scale="tiny", drifts=True), 8)
    return w.run(w.legacy_policy(), w.cfg.production_start, w.cfg.end)


@pytest.fixture(scope="session")
def tiny_export(tiny_run):
    """A tiny world's raw export (in memory) and its staging connection."""
    from leadflow.features import attach_raw

    raw = tiny_run.raw_full()
    return raw, attach_raw(raw, materialize=True)


@pytest.fixture(scope="session")
def tiny_scorer(tiny_export):
    """S2 trained for deployment on 2024-01-01 on the tiny world, with its monitoring references."""
    from leadflow.tasks import train_scorer

    scorer, _ = train_scorer(tiny_export[1], DEPLOY, seed=8, n_jobs=1, version="test")
    return scorer

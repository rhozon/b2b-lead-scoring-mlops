import copy
from pathlib import Path

import numpy as np
from conftest import DAY

from leadflow.registry import Pin, load_pin, promotion_gate, write_pin

CFG = {"lift_at_k_margin": 0.0, "calibration_slope": [0.8, 1.2], "min_segment_share": 0.05}
CHAMP = {"lift_at_k": 3.0, "calibration_slope": 1.0,
         "queue_share": {"size:20-99": 0.47, "size:100-999": 0.33, "size:1000+": 0.17, "size:unknown": 0.03,
                         "region:Northeast": 0.15, "region:Midwest": 0.2, "region:South": 0.4, "region:West": 0.25}}


def test_gate_blocks_worse_calibration():
    good = {**CHAMP, "lift_at_k": 3.2}
    assert promotion_gate(CHAMP, good, CFG).passed
    bad = {**good, "calibration_slope": 0.6}
    res = promotion_gate(CHAMP, bad, CFG)
    assert not res.passed and len(res.reasons) == 1 and "calibration slope" in res.reasons[0]
    lower = {**CHAMP, "lift_at_k": 2.9}
    assert any("lift at K" in r for r in promotion_gate(CHAMP, lower, CFG).reasons)


def test_gate_blocks_starved_segment():
    q = dict(CHAMP["queue_share"])
    q["region:West"], q["region:South"] = 0.01, 0.64
    res = promotion_gate(CHAMP, {**CHAMP, "lift_at_k": 3.5, "queue_share": q}, CFG)
    assert not res.passed and res.reasons == [r for r in res.reasons if "region:West" in r]
    # a segment the champion already gave less than 5% only has to keep the champion's share
    kept = dict(CHAMP["queue_share"])
    assert promotion_gate(CHAMP, {**CHAMP, "queue_share": kept}, CFG).passed
    kept["size:unknown"] = 0.0
    assert not promotion_gate(CHAMP, {**CHAMP, "queue_share": kept}, CFG).passed


def test_pin_roundtrip(tmp_path):
    pin = Pin(3, "0123abcd4567ef89", "https://github.com/rhozon/b2b-lead-scoring-mlops/releases/download/model-v3/lead_scorer-v3.zip",
              "ab" * 32)
    path = write_pin(pin, tmp_path / "champion.yaml", note="champion")
    assert load_pin(path) == pin


def test_champion_pin_names_the_released_zip():
    pin = load_pin()
    assert len(pin.asset_sha256) == 64 and pin.asset_url.endswith(f"/model-v{pin.model_version}/lead_scorer-v{pin.model_version}.zip")


def test_registry_log_register_alias_export(tmp_path, monkeypatch, tiny_scorer, tiny_export):
    from leadflow.features import features_asof
    from leadflow.registry import alias_version, export_model, register_scorer, set_alias
    from leadflow.scorer import load_scorer

    monkeypatch.setenv("LEADS_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    sc = copy.deepcopy(tiny_scorer)
    v, run_id = register_scorer(sc, {"auc": 0.7, "bad": float("nan")}, "tiny champion")
    assert v == 1 and sc.version == "1" and run_id
    set_alias("lead_scorer", v, "champion")
    assert alias_version("lead_scorer", "champion") == 1
    z = export_model(v, tmp_path / "dist")
    assert z.name == "lead_scorer-v1.zip"
    import zipfile

    with zipfile.ZipFile(z) as zf:
        meta = zf.read("MLmodel").decode("utf-8")
        held = {n: zf.read(n) for n in zf.namelist()}
    assert str(tmp_path) not in meta and "file:///" not in meta and ":\\" not in meta, meta
    assert not [n for n, b in held.items() if b"Users" in b or str(Path.home()).encode() in b]
    assert not [n for n in held if n.endswith(".pkl")]
    import mlflow.pyfunc

    with zipfile.ZipFile(z) as zf:
        zf.extractall(tmp_path / "unzipped")
    assert mlflow.pyfunc.load_model(str(tmp_path / "unzipped")) is not None
    back = load_scorer(z)
    X = features_asof(tiny_export[1], DAY, "lead").head(50)
    assert back.version == "1" and back.data_hash == tiny_scorer.data_hash
    assert np.allclose(back.score_frame(X).score, tiny_scorer.score_frame(X).score)


def test_retrain_gate_reads_weeks_after_challenger_training(tiny_export, tiny_scorer):
    from datetime import date, timedelta

    from leadflow.tasks import retrain

    day = date(2024, 7, 1)
    chal, rep = retrain(tiny_export[1], day, tiny_scorer, k=6, seed=8, n_jobs=1,
                        cfg={"lift_at_k_margin": 0.0, "calibration_slope": [0.8, 1.2], "min_segment_share": 0.05})
    first, last = (date.fromisoformat(d) for d in rep["challenger_metrics"]["weeks"])
    assert date.fromisoformat(chal.trained_through) < first and last <= day - timedelta(days=90)
    assert rep["champion_metrics"]["weeks"] == rep["challenger_metrics"]["weeks"]
    assert isinstance(rep["gate"]["passed"], bool) and (rep["gate"]["passed"] or rep["gate"]["reasons"])

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leadflow.export import HOLDOUT_Z, hidden_keys, interp_policy, strict_json, truth_leaks
from leadflow.holdout import power_duration

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "app" / "core.js"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")


def _node(script: str) -> str:
    out = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_strict_json_nan_to_null():
    s = strict_json({"a": float("nan"), "b": [1.0, float("inf"), np.float32(2.5)], "c": np.int64(3),
                     "d": pd.DataFrame({"x": [1.0, np.nan]}), "e": pd.Timestamp("2024-03-04")})
    back = json.loads(s)
    assert back == {"a": None, "b": [1.0, None, 2.5], "c": 3, "d": [{"x": 1.0}, {"x": None}], "e": "2024-03-04"}
    assert "NaN" not in s and "Infinity" not in s


def test_no_hidden_columns_in_export_except_labeled_truth(tiny_run, tiny_export, tiny_scorer):
    from leadflow.export import queue_sample

    q = queue_sample(tiny_export[1], tiny_scorer, week=pd.Timestamp("2024-03-04").date(), run=tiny_run, n=50,
                     est_uplift=lambda f: f.groupby("account_id").sessions_13w.max().astype(float))
    data = json.loads(strict_json({"queue": q}))
    rows = data["queue"]["rows"]
    assert rows and {"truth_uplift_opp", "truth_uplift_arr", "uplift_est", "reasons"} <= set(rows[0])
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    assert sum(r["in_score_top_k"] for r in rows) == data["queue"]["k"]
    assert hidden_keys(data) == []
    bad = {"queue": {"rows": [{"uplift_true": 0.1}]}, "x": {"p_opp90_1": 0.2}, "truth_ok": {"arr180_1": 1}}
    assert sorted(hidden_keys(bad)) == ["queue.rows.0.uplift_true", "x.p_opp90_1"]


def test_queue_rows_carry_truth_when_the_run_is_given(tiny_run, tiny_export, tiny_scorer):
    from leadflow.export import queue_sample

    q = queue_sample(tiny_export[1], tiny_scorer, week=pd.Timestamp("2024-03-04").date(), run=tiny_run, n=50)
    rows = q["rows"]
    assert len(rows) and rows.truth_uplift_arr.notna().all() and rows.truth_uplift_opp.notna().all()
    assert rows["rank"].tolist() == list(range(1, len(rows) + 1))


def test_truth_leaks_finds_a_true_value_under_a_plain_key():
    data = {"study": {"truth_arr": {"mean": 960764.8452409824}, "auc": 0.71234567, "n": 100, "gain": 0.5},
            "copy": [{"value": 960764.8452409824}], "round": 960765.0}
    assert truth_leaks(data) == ["copy.0.value"]
    assert truth_leaks(data, known=[0.71234567, 100.0, 0.5]) == ["study.auc", "copy.0.value"]


def test_monitoring_study_exports_true_arr_only_as_truth():
    from leadflow.export import monitoring_block

    study = json.loads((ROOT / "results" / "monitoring.json").read_text(encoding="utf-8"))
    block = monitoring_block({"weeks": []}, study)
    true_values = [v for p in study["summary"]["policies"].values() for q in ("inc_arr", "minus_R0")
                   for v in p[q].values()]
    assert truth_leaks(block, known=true_values) == []
    got = block["study"]["policies"]["R3"]
    want = study["summary"]["policies"]["R3"]
    assert got["truth_inc_arr"] == want["inc_arr"] and got["truth_minus_R0"] == want["minus_R0"]
    assert got["n_retrain"] == want["n_retrain"]
    assert block["study"]["truth_best_policy"] == study["summary"]["best_policy_by_mean_inc_arr"]


def test_build_refuses_a_true_value_outside_truth_keys():
    from leadflow.export import build

    study = json.loads((ROOT / "results" / "monitoring.json").read_text(encoding="utf-8"))
    leaked = study["summary"]["policies"]["R1"]["inc_arr"]["mean"]
    with pytest.raises(ValueError, match="queue.rows.0.value"):
        build(ROOT, {"rows": [{"value": leaked}]}, {"weeks": []})


def test_published_app_data_holds_no_true_value_outside_truth_keys():
    data = json.loads((ROOT / "app" / "data.json").read_text(encoding="utf-8"))
    study = json.loads((ROOT / "results" / "monitoring.json").read_text(encoding="utf-8"))
    true_values = [v for p in study["summary"]["policies"].values() for q in ("inc_arr", "minus_R0")
                   for v in p[q].values()]
    assert hidden_keys(data) == [] and truth_leaks(data, known=true_values) == []


@needs_node
def test_core_js_loads_as_browser_script():
    script = (f"const vm=require('vm');const fs=require('fs');const ctx={{window:{{}}}};ctx.globalThis=ctx;"
              f"vm.createContext(ctx);vm.runInContext(fs.readFileSync({json.dumps(str(CORE))},'utf8'),ctx);"
              "const L=ctx.window.LSM;console.log(['interpPolicy','holdoutWeeks','clampToGrid']"
              ".every(k=>typeof L[k]==='function'))")
    assert _node(script).strip() == "true"


@needs_node
def test_js_holdout_matches_python():
    rng = np.random.default_rng(12)
    pts = [{"effect": float(rng.uniform(0.002, 0.05)), "h": float(rng.uniform(0.05, 0.5)),
            "base": float(rng.uniform(0.01, 0.2)), "cycle": int(rng.integers(30, 200)), "k": int(rng.integers(20, 600))}
           for _ in range(100)]
    py = [power_duration(p["effect"], p["h"], p["base"], p["cycle"], p["k"]).iloc[0].to_dict() for p in pts]
    script = (f"const L=require({json.dumps(str(CORE))});const pts={json.dumps(pts)};"
              f"console.log(JSON.stringify(pts.map(p=>L.holdoutWeeks(p.effect,p.h,p.base,p.cycle,p.k,{HOLDOUT_Z!r}))))")
    js = json.loads(_node(script))
    for a, b in zip(py, js, strict=True):
        for key in ("weeks_enrolling", "weeks_to_80pct", "n_control", "n_called"):
            assert abs(a[key] - b[key]) < 1e-9, (key, a, b)
    assert len({r["weeks_to_80pct"] for r in py}) > 20


ROUTING = {"k": [10, 15, 20, 30, 40], "explore": [0.0, 0.05, 0.1, 0.2],
           "policies": {"uplift": {"estimated": [[1.0, 1.1, 1.2, 1.3], [2.0, 2.2, 2.1, 2.0], [3.0, 2.9, 2.8, 2.7],
                                                 [3.5, 3.4, 3.6, 3.3], [3.9, 4.0, 4.1, 3.8]],
                                   "truth_inc_arr": [[1.1, 1.0, 1.3, 1.2], [2.1, 2.0, 2.3, 2.2], [2.9, 3.1, 2.7, 2.6],
                                                     [3.6, 3.2, 3.5, 3.4], [4.2, 3.9, 4.0, 3.7]]}}}


@needs_node
def test_js_interp_policy_matches_python():
    rng = np.random.default_rng(3)
    pts = [{"k": float(rng.uniform(5, 45)), "e": float(rng.choice(ROUTING["explore"]))} for _ in range(100)]
    py = [interp_policy(ROUTING, "uplift", p["k"], p["e"]) for p in pts]
    script = (f"const L=require({json.dumps(str(CORE))});const g={json.dumps(ROUTING)};const pts={json.dumps(pts)};"
              "console.log(JSON.stringify(pts.map(p=>L.interpPolicy(g,'uplift',p.k,p.e))))")
    js = json.loads(_node(script))
    for a, b in zip(py, js, strict=True):
        for key in ("estimated", "truth_inc_arr"):
            assert abs(a[key] - b[key]) < 1e-9, (key, a, b)


@needs_node
def test_clamp_to_grid_edges():
    grid = {"k": [10, 40, 5], "explore": [0.0, 0.2, 0.05]}
    cases = [("k", 3), ("k", 41), ("k", 12.4), ("k", 12.6), ("k", float("nan")), ("explore", -1), ("explore", 0.07),
             ("explore", 0.5), ("explore", None)]
    script = (f"const L=require({json.dumps(str(CORE))});const g={json.dumps(grid)};"
              f"const c={json.dumps([[a, (None if (x is None or x != x) else x)] for a, x in cases])};"
              "c[4][1]=NaN;console.log(JSON.stringify(c.map(([a,x])=>L.clampToGrid(g,a,x))))")
    assert json.loads(_node(script)) == [10, 40, 10, 15, 10, 0.0, 0.05, 0.2, 0.0]


@pytest.fixture(scope="module")
def tiny_timeline():
    from leadflow.retrain import timeline

    return json.loads(strict_json(timeline("tiny", 8)))


def test_monitoring_timeline_has_every_week_monitor_and_policy(tiny_timeline):
    from leadflow.retrain import MONITORS, POLICIES

    t = tiny_timeline
    assert len(t["weeks"]) >= 100 and {d["name"] for d in t["drifts"]} >= {"d1_consent", "d4_budget_freeze"}
    first = t["weeks"][0]
    assert set(MONITORS) <= set(first) and {"truth_auc", "truth_precision_top", "est_precision_top"} <= set(first)
    assert set(t["policies"]) == set(POLICIES) and t["policies"]["R0"]["events"] == []
    assert all(e["decision"] in ("retrain", "promote_challenger") for p in t["policies"].values() for e in p["events"])
    assert len(t["policies"]["R1"]["events"]) >= 6
    assert hidden_keys(t) == []


DEPLOY_REPORT = {"model": {"model_version": "tiny-seed8", "source": "tiny world"}, "image": "lead-scorer:ci",
                 "image_id": "sha256:" + "ab" * 32, "run": "https://example.org/run/2",
                 "smoke": {"scored": 20, "with_warnings": 6},
                 "load": {"route": "POST /score", "p50_ms": 160.0, "p95_ms": 240.0, "requests": 1000, "errors": 0}}


def _render(data_path: Path, lang: str = "en") -> dict:
    out = subprocess.run([NODE, str(ROOT / "tests" / "js_checks.js"), str(CORE), str(ROOT / "app" / "sim.js"),
                          str(data_path)] + (["pt"] if lang == "pt" else []), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@needs_node
def test_app_renders_every_tab_without_bad_text(tiny_run, tiny_export, tiny_scorer, tiny_timeline, tmp_path):
    from leadflow.export import build, export, queue_sample
    from scripts.run_routing_grid import one_rep, summarize

    q = queue_sample(tiny_export[1], tiny_scorer, week=pd.Timestamp("2024-03-04").date(), run=tiny_run, n=50,
                     est_uplift=lambda f: f.groupby("account_id").sessions_13w.max().astype(float))
    data = build(ROOT, q, tiny_timeline, DEPLOY_REPORT, "https://example.org/run/1")
    grid = summarize(pd.DataFrame(one_rep("tiny", 8, 0, rules=("points", "uplift"), k_mult=(1.0, 2.0), explore=(0.0, 0.1))))
    data["routing"] = {**grid, "meta": {"scale": "tiny", "base_k": 6, "reps": 1, "holdout": 0.1}}
    full, empty = tmp_path / "data.json", tmp_path / "empty.json"
    export(full, data)
    export(empty, build(ROOT, None, None))
    for path, lang in ((full, "en"), (full, "pt"), (empty, "en"), (empty, "pt")):
        r = _render(path, lang)
        assert r["tabs"] == 6 and r["panes_drawn"] == 6, (path.name, lang, r)
        assert r["errors"] == [] and r["bad"] == [], (path.name, lang, r)
    broken = json.loads(full.read_text(encoding="utf-8"))
    del broken["routing"]["policies"]["uplift"]["truth_inc_arr_mcse"]
    full.write_text(json.dumps(broken), encoding="utf-8")
    assert _render(full)["errors"], "the check must see a tab that throws"

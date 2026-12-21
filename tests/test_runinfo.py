"""Replicates kept on disk are resumed only by the code that wrote them."""
import importlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from leadflow.runinfo import code_key, rep_folder

ROOT = Path(__file__).resolve().parents[1]


def _repo(root: Path) -> Path:
    for rel, text in {"leadflow/world.py": "RATE = 1\n", "leadflow/serve/app.py": "PORT = 1\n",
                      "configs/world.yaml": "k: 1\n", "warehouse/models/staging/stg_a.sql": "select 1\n",
                      "scripts/run_a.py": "REPS = 1\n", "scripts/run_b.py": "REPS = 1\n", "README.md": "text\n"}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    return root


@pytest.mark.parametrize("rel", ["leadflow/world.py", "configs/world.yaml", "warehouse/models/staging/stg_a.sql",
                                 "scripts/run_a.py"])
def test_code_key_changes_with_what_the_replicate_reads(tmp_path, rel):
    root = _repo(tmp_path)
    script = root / "scripts" / "run_a.py"
    before = code_key(root, script)
    (root / rel).write_bytes(b"changed: 2\n")
    assert code_key(root, script) != before


@pytest.mark.parametrize("rel", ["leadflow/serve/app.py", "scripts/run_b.py", "README.md"])
def test_code_key_ignores_what_the_replicate_does_not_read(tmp_path, rel):
    root = _repo(tmp_path)
    script = root / "scripts" / "run_a.py"
    before = code_key(root, script)
    (root / rel).write_bytes(b"changed: 2\n")
    assert code_key(root, script) == before


def test_code_key_is_the_same_with_windows_line_ends(tmp_path):
    root = _repo(tmp_path)
    script = root / "scripts" / "run_a.py"
    before = code_key(root, script)
    (root / "leadflow" / "world.py").write_bytes(b"RATE = 1\r\n")
    assert code_key(root, script) == before


class Stop(Exception):
    pass


@pytest.mark.parametrize("name,study", [("run_monitoring_mc", "monitoring"), ("run_m5_diagnostic", "m5_diagnostic"),
                                        ("run_routing_grid", "routing")])
def test_studies_keep_replicates_under_their_code_key(tmp_path, monkeypatch, name, study):
    mod = importlib.import_module(f"scripts.{name}")
    monkeypatch.setenv("LEADS_DATA", str(tmp_path))
    seen: list[Path] = []

    def record(scale, seed, rep, folder):
        seen.append(Path(folder))
        raise Stop

    monkeypatch.setattr(mod, "_one", record)
    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr("sys.argv", [name, "--scale", "tiny", "--seed", "7", "--reps", "1", "--jobs", "1",
                                     "--out", str(tmp_path / "out.json")])
    with pytest.raises(Stop):
        mod.main()
    key = code_key(ROOT, Path(mod.__file__))
    assert seen == [tmp_path / study / "tiny-seed7" / key] and seen[0].is_dir()


def test_rep_folder_leaves_older_replicates_unread(tmp_path, monkeypatch):
    root = _repo(tmp_path / "repo")
    script = root / "scripts" / "run_a.py"
    monkeypatch.setenv("LEADS_DATA", str(tmp_path / "data"))
    first = rep_folder("study", "tiny", 7, script, root)
    (first / "rep-0.json").write_text("[]", encoding="utf-8")
    (root / "leadflow" / "world.py").write_bytes(b"RATE = 2\n")
    second = rep_folder("study", "tiny", 7, script, root)
    assert second != first and not (second / "rep-0.json").exists() and (first / "rep-0.json").exists()

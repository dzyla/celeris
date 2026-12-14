# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/affected_tests.py picks every test file that names a changed module or one of its changed names."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("affected_tests_under_test", ROOT / "scripts" / "affected_tests.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tree(tmp_path):
    (tmp_path / "celeris").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "celeris" / "__init__.py").write_text("")
    (tmp_path / "celeris" / "alpha.py").write_text("def shrink_box(x):\n    return x\n\nLIMIT = 3\n")
    (tmp_path / "celeris" / "beta.py").write_text("from . import alpha\n\ndef grow(x):\n    return alpha.shrink_box(x)\n")
    t = tmp_path / "tests"
    t.joinpath("test_imports.py").write_text("from celeris import alpha\n")
    t.joinpath("test_string.py").write_text("import subprocess\nsubprocess.run(['python', '-c', 'import celeris.alpha'])\n")
    t.joinpath("test_caller.py").write_text("from celeris import beta\nassert beta.grow(1) == 1  # shrink_box\n")
    t.joinpath("test_other.py").write_text("from celeris import beta\n")
    t.joinpath("ci_cpu.txt").write_text("tests/test_imports.py\n")
    return tmp_path


def test_picks_module_and_name_users(tmp_path, monkeypatch, capsys):
    mod = _script()
    monkeypatch.setattr(mod, "ROOT", str(_tree(tmp_path)))
    r = mod.pick(files=["celeris/alpha.py"])
    assert r["changed"]["alpha"] >= {"shrink_box", "LIMIT"}
    assert set(r["why"]) == {"tests/test_imports.py", "tests/test_string.py"}
    assert r["why"]["tests/test_imports.py"] == ["names alpha"]
    assert r["lists"]["tests/test_imports.py"] == ["cpu"]
    # depth 2: tests of an importer (beta) too; the one naming a changed name of alpha says so
    r2 = mod.pick(files=["celeris/alpha.py"], depth=2)
    assert set(r2["why"]) == set(r["why"]) | {"tests/test_caller.py", "tests/test_other.py"}
    assert r2["why"]["tests/test_caller.py"] == ["via beta and names shrink_box"]
    assert mod.main(["--files", "celeris/alpha.py", "--pytest"]) == 0
    assert capsys.readouterr().out.split() == ["tests/test_imports.py", "tests/test_string.py"]


def test_non_python_change_picks_nothing(tmp_path, monkeypatch):
    mod = _script()
    monkeypatch.setattr(mod, "ROOT", str(_tree(tmp_path)))
    assert mod.pick(files=["celeris/web/dash.js"])["why"] == {}

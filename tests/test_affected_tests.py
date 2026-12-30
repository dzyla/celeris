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



def test_a_part_of_a_package_picks_the_tests_of_the_package(tmp_path, monkeypatch):
    """A package whose __init__ forwards its parts' names (celeris/livesession/): a change to one part picks the tests
    naming the package, and the parts' relative imports (from . import x, from ..y import) are read as such."""
    _tree(tmp_path)
    pkg = tmp_path / "celeris" / "live"
    pkg.mkdir()
    pkg.joinpath("__init__.py").write_text("from . import ticks\n")
    pkg.joinpath("ticks.py").write_text("from ..alpha import LIMIT\nfrom . import other as _other\n\ndef tick():\n"
                                        "    return LIMIT\n")
    pkg.joinpath("other.py").write_text("X = 1\n")
    (tmp_path / "tests" / "test_live.py").write_text("from celeris import live as L\nL.tick()\n")
    mod = _script()
    monkeypatch.setattr(mod, "ROOT", str(tmp_path))
    r = mod.pick(files=["celeris/live/ticks.py"])
    assert "tests/test_live.py" in r["why"]
    mods = set(mod.modules())
    assert mod.referenced(pkg.joinpath("ticks.py").read_text(), mods, own="live.ticks",
                          pkgs=frozenset({"live"})) == {"alpha", "live.other"}
    assert mod.referenced("from . import ticks\n", mods, own="live", pkgs=frozenset({"live"})) == {"live.ticks"}


def test_a_part_of_a_forwarding_module_picks_the_tests_of_the_module(tmp_path, monkeypatch):
    """A module that forwards its parts' names (celeris/webapp.py: PARTS = (webapp_start, ...)): a change to one part
    picks the tests naming the module."""
    _tree(tmp_path)
    c = tmp_path / "celeris"
    c.joinpath("dash.py").write_text("from . import (dash_start,\n               dash_reads)\n\n"
                                     "PARTS = (dash_start,\n         dash_reads)\n")
    c.joinpath("dash_start.py").write_text("def free_port():\n    return 1\n")
    c.joinpath("dash_reads.py").write_text("def add_reads(ctx):\n    pass\n")
    (tmp_path / "tests" / "test_dash.py").write_text("from celeris import dash\ndash.create()\n")
    mod = _script()
    monkeypatch.setattr(mod, "ROOT", str(tmp_path))
    assert set(mod.pick(files=["celeris/dash_reads.py"])["why"]) == {"tests/test_dash.py"}
    assert mod.pick(files=["celeris/alpha.py"])["why"].keys() == {"tests/test_imports.py", "tests/test_string.py"}


def test_a_sibling_part_re_exported_by_its_module_picks_the_tests_of_the_module(tmp_path, monkeypatch):
    """A module split into siblings whose names it imports at top level (celeris/statepath.py: from .statepath_grid
    import (...)): a change to one part picks the tests naming the module; a sibling it does not import is no part."""
    _tree(tmp_path)
    c = tmp_path / "celeris"
    c.joinpath("path.py").write_text("from .path_grid import (\n    make_grid, Grid)\n\ndef run():\n    return 1\n")
    c.joinpath("path_grid.py").write_text("class Grid:\n    pass\n\ndef make_grid():\n    return Grid()\n")
    c.joinpath("path_api.py").write_text("def router():\n    from . import path\n    return path\n")
    (tmp_path / "tests" / "test_path.py").write_text("from celeris import path as sp\nsp.run()\n")
    mod = _script()
    monkeypatch.setattr(mod, "ROOT", str(tmp_path))
    assert set(mod.pick(files=["celeris/path_grid.py"])["why"]) == {"tests/test_path.py"}
    assert "tests/test_path.py" not in mod.pick(files=["celeris/path_api.py"])["why"]

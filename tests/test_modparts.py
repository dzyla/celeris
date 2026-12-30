# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A module kept in several files is one module (celeris/modparts.py: statepath, empiar, catalogdb, tomo_align): the
code of its part files runs in its namespace, so every name has one binding - set by attribute, through vars(), by a
`global` statement or deleted, in one thread or several, it is the one all the code reads; classes keep the module's
name (pickles); a reload runs everything again; a part is no module of its own (CPU, seconds)."""
import ast
import glob
import importlib
import inspect
import os
import pickle
import subprocess
import sys
import threading
import types

import numpy as np
import pytest

MODULES = ("statepath", "empiar", "catalogdb", "tomo_align")
NOT_PARTS = {"statepath_api", "empiar_api"}             # (modules of their own beside the split ones)


def _parts(name):
    """(the module, its part names by modparts.include, the part files on disk)."""
    mod = importlib.import_module("celeris." + name)
    call = next(n.value for n in ast.parse(open(mod.__file__, encoding="utf-8").read()).body
                if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == "modparts.include")
    files = sorted(glob.glob(os.path.join(os.path.dirname(mod.__file__), name + "_*.py")))
    return mod, [e.value for e in call.args[1].elts], [f for f in files if os.path.basename(f)[:-3] not in NOT_PARTS]


@pytest.mark.parametrize("name", MODULES)
def test_the_code_of_every_part_runs_in_the_modules_namespace(name):
    mod, parts, files = _parts(name)
    assert parts and sorted(parts) == [os.path.basename(f)[:-3] for f in files]      # every part file is included
    assert type(mod) is types.ModuleType and mod.__doc__ and mod.__name__ == "celeris." + name
    seen = dict.fromkeys(files, 0)
    for k, v in vars(mod).items():
        f = inspect.unwrap(v) if isinstance(v, types.FunctionType) else None
        if f is not None and f.__code__.co_filename in seen:
            seen[f.__code__.co_filename] += 1
            assert f.__globals__ is vars(mod) and f.__module__ == mod.__name__, k      # the one namespace, the old name
        if isinstance(v, type) and v.__module__.startswith("celeris." + name):
            assert v.__module__ == mod.__name__, k
            assert pickle.loads(pickle.dumps(v)) is v and f"celeris.{name}\n{k}\n".encode() in pickle.dumps(v, 0)
    assert all(seen.values()), seen
    for p, f in zip(sorted(parts), files):
        assert sys.modules["celeris." + p] is mod and getattr(importlib.import_module("celeris"), p) is mod
        body = ast.parse(open(f, encoding="utf-8").read()).body
        head = [ast.unparse(n) for n in body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))][:3]
        assert head == ["from __future__ import annotations", "from . import modparts",
                        f"modparts.part(__name__, '{name}')"], (p, head)
        for n in body:                                       # a part names what stayed in the module for readers only
            if not (isinstance(n, ast.If) and ast.unparse(n.test) == "TYPE_CHECKING"):
                assert not any(isinstance(x, ast.ImportFrom) and x.level == 1 and (
                    x.module == name or (not x.module and any(al.name == name for al in x.names)))
                    for x in ast.walk(n)), f"{p} imports {name}.py"


def test_a_name_set_on_the_module_is_the_one_the_moved_code_reads(monkeypatch):
    """scripts/tomo_align_eval.py sets a constant of tomo_align for one mode (setattr(ta, k, v)); a test may patch
    through vars(module); empiar's listing cache is emptied by assignment: the code in the part files reads each."""
    from celeris import empiar as emp
    from celeris import tomo_align as ta
    obs = np.array([[m, t, 0.0, 0.0, 1.0] for t in range(6) for m in range(4)])     # 4 observations on each of 6 tilts
    assert ta._thin_tilts.__code__.co_filename.endswith("tomo_align_solve.py")
    saved = ta.MIN_TILT_OBS
    assert saved == 3 and ta._thin_tilts(obs, 6) == 0
    try:
        setattr(ta, "MIN_TILT_OBS", type(saved)(5.0))
        assert ta._thin_tilts(obs, 6) == 6
    finally:
        setattr(ta, "MIN_TILT_OBS", saved)
    assert ta._thin_tilts(obs, 6) == 0
    monkeypatch.setitem(vars(ta), "MIN_TILT_OBS", 5)         # (the dictionary: no attribute hook to pass)
    assert ta._thin_tilts(obs, 6) == 6
    monkeypatch.undo()
    vars(ta).update(MIN_TILT_OBS=5)
    try:
        assert ta._thin_tilts(obs, 6) == 6
    finally:
        ta.MIN_TILT_OBS = saved
    assert ta._thin_tilts(obs, 6) == 0 and ta.MIN_TILT_OBS == 3
    names = set(vars(emp))
    real = emp._lists
    monkeypatch.setattr(emp, "_lists", {})
    assert emp.list_dir.__globals__["_lists"] is emp._lists is not real and emp.list_dir.__code__.co_filename.endswith(
        "empiar_listing.py")
    monkeypatch.setattr(emp, "open", open, raising=False)    # (a new module name hides the builtin for all the code)
    assert emp._fetch_segment.__globals__["open"] is open
    monkeypatch.delattr(emp, "RETRIES")
    assert "RETRIES" not in emp._fetch_segment.__globals__
    monkeypatch.undo()
    assert emp._lists is real and set(vars(emp)) == names and emp.RETRIES == emp._fetch_segment.__globals__["RETRIES"]


def test_classes_pickle_under_the_modules_name_and_settings_keep_their_field_help():
    """A pickle written now names celeris.tomo_align / celeris.statepath, as before the split (an installation from
    before it reads it), and one written before it loads; a settings class is in the module's own file, where
    jobspec reads its field comments."""
    from celeris import jobspec
    from celeris import statepath as sp
    from celeris import tomo_align as ta
    for mod, cls in ((ta, ta.TomoAlignSettings), (sp, sp.StatePathwaySettings)):
        s = cls()
        blob = pickle.dumps(s, 0)
        assert f"{mod.__name__}\n{cls.__name__}\n".encode() in blob and b"_settings" not in blob and b"_coords" not in blob
        assert pickle.loads(blob) == s
        assert pickle.loads(f"c{mod.__name__}\n{cls.__name__}\n.".encode()) is cls           # (the global, as it was)
        assert inspect.getsourcefile(cls) == mod.__file__ and f"class {cls.__name__}" in inspect.getsource(cls)
        assert len(jobspec._read_own_help(cls)) > 20
    for cls in (ta.AlignResult, ta.Solution, sp.Grid, sp.Groups):
        assert cls.__module__ in ("celeris.tomo_align", "celeris.statepath")
        assert pickle.loads(pickle.dumps(cls)) is cls


def test_a_part_is_not_imported_on_its_own_and_the_module_runs_with_m():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.dirname(__file__)),
                                                       os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", "import celeris.empiar_listing"], capture_output=True, text=True, env=env)
    assert r.returncode and "is a part of the module empiar" in r.stderr, r.stderr[-400:]
    r = subprocess.run([sys.executable, "-c",
                        "import celeris.empiar as e, celeris.empiar_listing as p, sys; sys.exit(0 if p is e else 3)"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-400:]                # (after the module, the part's name is the module)
    r = subprocess.run([sys.executable, "-m", "celeris.empiar", "--help"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "usage" in r.stdout, r.stderr[-400:]


# ---- a small module of three files (each case: what went wrong while the parts were modules of their own)
MOD = '''"""doc of mod"""
from celeris import modparts

N = 0
modparts.include(__name__, ("mod_a", "mod_b"))
from .mod_a import LIMIT, Box, bump, limit


def total():
    return N + LIMIT
'''
MOD_A = '''"""part a"""
from celeris import modparts
modparts.part(__name__, "mod")

LIMIT = 4
CALLS = 0


class Box:
    def __init__(self, v):
        self.v = v


def bump():
    global CALLS
    CALLS += 1
    return CALLS


def limit():
    return LIMIT
'''
MOD_B = '''from celeris import modparts
modparts.part(__name__, "mod")

from .mod_a import LIMIT, limit


def twice():
    return 2 * limit()
'''
_N = [0]


@pytest.fixture
def pkg(tmp_path, monkeypatch):
    """make(mod=, a=, b=) writes a package of the three files under a new name and returns that name."""
    made = []

    def make(mod=MOD, a=MOD_A, b=MOD_B):
        _N[0] += 1
        name = f"mp_pkg_{os.getpid()}_{_N[0]}"
        d = tmp_path / name
        d.mkdir()
        for f, text in (("__init__.py", ""), ("mod.py", mod), ("mod_a.py", a), ("mod_b.py", b)):
            (d / f).write_text(text, encoding="utf-8")
        made.append(name)
        return name
    monkeypatch.syspath_prepend(str(tmp_path))
    yield make
    for k in [k for k in sys.modules if k.split(".")[0] in made]:
        del sys.modules[k]


def test_a_global_statement_in_a_part_changes_the_modules_name(pkg, monkeypatch):
    mod = importlib.import_module(pkg() + ".mod")
    assert mod.bump() == 1 and mod.CALLS == 1                # (was: the module went on showing 0)
    monkeypatch.setattr(mod, "CALLS", 10)
    assert mod.bump() == 11
    monkeypatch.undo()
    assert mod.CALLS == 1 and mod.bump() == 2                # (was: the undo put 0 back into the part)
    assert mod.total() == 4 and mod.twice() == 8 and mod.__doc__ == "doc of mod"
    assert mod.Box.__module__ == mod.__name__ and mod.bump.__module__ == mod.__name__


def test_deleting_and_undoing_leave_the_names_as_they_were(pkg, monkeypatch):
    mod = importlib.import_module(pkg() + ".mod")
    names = dict(vars(mod))
    monkeypatch.delattr(mod, "LIMIT")
    with pytest.raises(NameError):
        mod.limit()
    monkeypatch.setattr(mod, "EXTRA", 1, raising=False)
    monkeypatch.undo()
    assert dict(vars(mod)) == names and mod.limit() == 4
    del mod.__doc__                                          # (was: deleted the docstring of every part)
    assert mod.limit() == 4 and "__doc__" not in vars(mod)


def test_names_set_from_several_threads_end_as_one_value(pkg):
    mod = importlib.import_module(pkg() + ".mod")
    go = threading.Barrier(8)

    def work(i):
        go.wait()
        for k in range(200):
            mod.LIMIT = i * 1000 + k
    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert mod.limit() == mod.LIMIT == vars(mod)["LIMIT"] == mod.total() and mod.twice() == 2 * mod.LIMIT


def test_a_reload_runs_the_module_and_its_parts_again(pkg):
    name = pkg()
    mod = importlib.import_module(name + ".mod")
    box, limit = mod.Box, mod.limit
    mod.bump()
    mod.LIMIT = 9
    assert importlib.reload(mod) is mod
    assert mod.CALLS == 0 and mod.LIMIT == 4 and mod.limit() == 4       # (was: the parts kept state and overrides)
    assert mod.Box is not box and mod.limit is not limit and mod.limit.__globals__ is vars(mod)
    assert pickle.loads(pickle.dumps(mod.Box(3))).v == 3     # (was: a stale class in the module, PicklingError)
    assert importlib.reload(sys.modules[name + ".mod_a"]) is mod and sys.modules[name + ".mod_a"] is mod
    assert mod.twice() == 8


def test_a_part_first_two_bindings_of_a_name_and_a_failing_part_are_import_errors(pkg):
    name = pkg()
    with pytest.raises(ImportError, match="is a part of the module mod"):
        importlib.import_module(name + ".mod_a")
    assert name + ".mod_a" not in sys.modules
    assert importlib.import_module(name + ".mod").twice() == 8
    name = pkg(b=MOD_B.replace("from .mod_a import LIMIT, limit", "from .mod_a import limit\nLIMIT = 5"))
    with pytest.raises(ImportError, match="`LIMIT` is bound by mod_b and, to another thing, by mod_a"):
        importlib.import_module(name + ".mod")
    assert not [k for k in sys.modules if k.startswith(name + ".mod")]             # (no name left for a part)
    name = pkg(a=MOD_A.replace("LIMIT = 4", "LIMIT = 4\nN = 1"))
    with pytest.raises(ImportError, match="`N` is bound by mod_a and, to another thing, by the module"):
        importlib.import_module(name + ".mod")
    name = pkg(b=MOD_B + "\n\nBROKEN = 1 / 0\n")
    with pytest.raises(ZeroDivisionError):
        importlib.import_module(name + ".mod")
    assert not [k for k in sys.modules if k.startswith(name + ".mod")]


def _rewrite(name, **files):
    """Write new text into files of the made-up package (mod=, mod_a=, mod_b=) and forget their bytecode."""
    import shutil
    d = importlib.import_module(name).__path__[0]
    for f, text in files.items():
        with open(os.path.join(d, f + ".py"), "w", encoding="utf-8") as fh:
            fh.write(text)
    shutil.rmtree(os.path.join(d, "__pycache__"), ignore_errors=True)
    importlib.invalidate_caches()


def test_a_failing_part_leaves_the_package_as_it_was(pkg):
    name = pkg(b=MOD_B + "\n\nBROKEN = 1 / 0\n")
    package = importlib.import_module(name)
    package.mod_a = "kept"                                   # (an attribute the package had before)
    with pytest.raises(ZeroDivisionError):
        importlib.import_module(name + ".mod")
    assert package.mod_a == "kept" and not hasattr(package, "mod_b")      # (was: deleted / left the failed module)
    assert not [k for k in sys.modules if k.startswith(name + ".mod")]


def test_a_reload_runs_the_parts_as_at_a_first_import(pkg):
    from celeris import modparts
    name = pkg()
    mod = importlib.import_module(name + ".mod")
    package = importlib.import_module(name)
    # `twice` moves from mod_b to mod_a and mod_b is no longer included (was: refused as bound by two parts, and
    # mod_b's names stayed)
    _rewrite(name, mod=MOD.replace('("mod_a", "mod_b")', '("mod_a",)'),
             mod_a=MOD_A + "\n\ndef twice():\n    return 2 * limit()\n", mod_b="raise RuntimeError('not included')\n")
    assert importlib.reload(mod) is mod and mod.twice() == 8 and mod.twice.__code__.co_filename.endswith("mod_a.py")
    assert name + ".mod_b" not in sys.modules and not hasattr(package, "mod_b")
    # a part binding a name the module bound before its include: refused on a reload as on a first import (was:
    # accepted on a reload), and the reload can be repeated once the file is right (was: refused ever after)
    _rewrite(name, mod_a=MOD_A.replace("LIMIT = 4", "LIMIT = 4\nN = 1"))
    with pytest.raises(ImportError, match="`N` is bound by mod_a and, to another thing, by the module"):
        importlib.reload(mod)
    assert sys.modules[name + ".mod_a"] is mod and package.mod_a is mod
    _rewrite(name, mod_a=MOD_A)
    importlib.reload(modparts)                               # (its record of the parts' names is kept)
    assert importlib.reload(mod) is mod and mod.N == 0 and mod.limit() == 4 and not hasattr(mod, "twice")


def test_a_spawned_child_may_run_the_module_as_its_main():
    from celeris import modparts
    modparts.part("__main__", "empiar")
    modparts.part("__mp_main__", "empiar")                   # (multiprocessing spawn of `python -m celeris.empiar`)
    with pytest.raises(ImportError, match="is a part of the module empiar"):
        modparts.part("celeris.empiar_lock", "empiar_other")

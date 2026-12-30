# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Live session's parts (celeris/livesession/): each part's __all__ is exactly what it defines, no name is defined
in two parts, a name of another part is reached through that part, and the package forwards every name (CPU, instant)."""
import ast
import builtins
from pathlib import Path

import pytest

from celeris import livesession as L


def _defined(tree):
    out = set()
    for s in tree.body:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(s.name)
        elif isinstance(s, (ast.Assign, ast.AnnAssign)):
            for tg in (s.targets if isinstance(s, ast.Assign) else [s.target]):
                out |= {n.id for n in ast.walk(tg) if isinstance(n, ast.Name)}
    return out - {"__all__"}


def test_each_part_owns_what_it_defines():
    seen = {}
    for m in L.PARTS:
        tree = ast.parse(Path(m.__file__).read_text(encoding="utf-8"))
        own = _defined(tree)
        assert set(m.__all__) == own, (m.__name__, sorted(set(m.__all__) ^ own))
        for n in own:
            assert n not in seen, f"{n} is defined in {seen[n]} and {m.__name__}"
            seen[n] = m.__name__
        for n in own:
            assert getattr(L, n) is getattr(m, n)


def test_no_part_reads_another_parts_name_bare():
    """A name a part neither defines, imports nor binds is a NameError when the line runs: every module-level name a
    part uses must be its own, imported or a builtin (another part's is `_<part>.name`)."""
    for m in L.PARTS:
        tree = ast.parse(Path(m.__file__).read_text(encoding="utf-8"))
        known = _defined(tree) | set(dir(builtins)) | {"__all__", "__name__", "__file__"}
        for s in tree.body:
            if isinstance(s, (ast.Import, ast.ImportFrom)):
                known |= {(a.asname or a.name).split(".")[0] for a in s.names}
        local = set()
        for n in ast.walk(tree):                   # every name bound anywhere (args, locals, imports in functions)
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                local.add(n.id)
            elif isinstance(n, ast.arg):
                local.add(n.arg)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                local |= {(a.asname or a.name).split(".")[0] for a in n.names}
            elif isinstance(n, ast.ExceptHandler) and n.name:
                local.add(n.name)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                local.add(n.name)
        bad = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                     - known - local)
        assert not bad, (m.__name__, bad)


def test_the_package_refuses_a_name_set_on_it():
    with pytest.raises(AttributeError, match="livesession.jobs"):
        L._free_gb = lambda *a: 0
    from celeris.livesession import tick
    assert tick is L.ticker.tick and "tick" in dir(L)

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's parts (celeris/webapp_<part>.py): each part's __all__ is exactly what it defines, no name is defined
in two parts, a name of another part is reached through that part, webapp forwards every name and refuses one set on
it, and what a part of create takes from ctx an earlier part (or create) has left there (CPU, instant)."""
import ast
import builtins
from pathlib import Path

import pytest

from celeris import webapp as W


def _tree(m):
    return ast.parse(Path(m.__file__).read_text(encoding="utf-8"))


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
    seen = {n: "celeris.webapp" for n in _defined(_tree(W))}
    assert {"create", "main"} <= set(seen)
    for m in W.PARTS:
        own = _defined(_tree(m))
        assert set(m.__all__) == own, (m.__name__, sorted(set(m.__all__) ^ own))
        for n in own:
            assert n not in seen, f"{n} is defined in {seen[n]} and {m.__name__}"
            seen[n] = m.__name__
        for n in own:
            assert getattr(W, n) is getattr(m, n)


def test_no_part_reads_another_parts_name_bare():
    """A name a part neither defines, imports nor binds is a NameError when the line runs: every module-level name a
    part uses must be its own, imported or a builtin (another part's is `webapp_<part>.name`)."""
    for m in (W, *W.PARTS):
        tree = _tree(m)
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
                     - known - local - {"Request"})          # (Request: a postponed annotation, set by hand after)
        assert not bad, (m.__name__, bad)


def _ctx(node, kind):
    return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.ctx, kind)
            and isinstance(n.value, ast.Name) and n.value.id == "ctx"}


def test_what_a_part_takes_from_ctx_was_left_there():
    """create calls the parts in order with one ctx. A part's own lines (its top: `x = ctx.x`) read only what create or
    an earlier part set; a read inside one of its functions (a later part's name, when the line runs) names something
    some part sets."""
    create = next(s for s in _tree(W).body if getattr(s, "name", "") == "create")
    have, calls = set(), []
    for n in ast.walk(create):
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "types.SimpleNamespace":
            have = {k.arg for k in n.keywords}
        elif isinstance(n, ast.Call) and [ast.unparse(a) for a in n.args] == ["ctx"]:
            calls.append((n.lineno, *ast.unparse(n.func).split(".")))
    assert have and len(calls) >= 10
    parts = {m.__name__.rsplit(".", 1)[1]: m for m in W.PARTS}
    late = []
    for _, mod, fn in sorted(calls):
        f = next(s for s in _tree(parts[mod]).body if getattr(s, "name", "") == fn)
        for s in f.body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                late.append((fn, _ctx(s, ast.Load)))
                continue
            inner = set()                              # (a lambda or a nested def in the statement runs later)
            for n in ast.walk(s):
                if isinstance(n, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
                    inner |= _ctx(n, ast.Load)
            late.append((fn, inner))
            missing = _ctx(s, ast.Load) - inner - have
            assert not missing, f"{mod}.{fn} takes {sorted(missing)} from ctx before any part has set it"
            have |= _ctx(s, ast.Store)
    for fn, names in late:
        assert names <= have, f"{fn} reads {sorted(names - have)} off ctx, which no part sets"


def test_webapp_refuses_a_name_set_on_it(monkeypatch):
    with pytest.raises(AttributeError, match="webapp_start"):
        W.free_port = lambda *a: 0
    with pytest.raises(AttributeError, match="holds no name"):
        monkeypatch.setattr(W, "open", open, raising=False)      # (a builtin patched here would reach no part)
    from celeris.webapp import login_name, peek
    from celeris import webapp_browse, webapp_security
    assert peek is webapp_browse.peek and login_name is webapp_security.login_name and "peek" in dir(W)
    monkeypatch.setattr(W, "create", W.create)                   # (its own names are set here: main reads them here)

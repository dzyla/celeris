# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A function's local `import X` makes X local to the whole function, so every use of X in it must come after an
import of X that has run on that path: a use reached without one raises UnboundLocalError
(tomo_extract._extract_pass_body's `import shutil` inside one branch broke an all-kept rerun). Checked for every X the module also imports at its top: each use must follow an import of X earlier in
its own block or in an enclosing one (an import inside an if / try / loop covers only the rest of that block - import
and use in the same block is fine). Nested functions, lambdas and classes are their own scopes. CPU only, a second.

    pytest -q tests/test_local_imports.py
"""
import ast
import glob
import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris")
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _imported(stmt, names):
    if isinstance(stmt, ast.Import):
        return {a.asname or a.name.split(".")[0] for a in stmt.names} & names
    return set()


def _uses(node, names):
    """Names of `names` loaded in node, not inside a nested scope."""
    out, stack = [], [node]
    while stack:
        n = stack.pop()
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in names:
            out.append(n)
        for c in ast.iter_child_nodes(n):
            if not isinstance(c, SCOPES):
                stack.append(c)
    return out


def _check(block, names, have, bad, where):
    """Walk a statement list in order: `have` = names imported earlier on every path to here."""
    have = set(have)
    for st in block:
        if isinstance(st, SCOPES):
            continue
        inner = [getattr(st, f) for f in ("body", "orelse", "finalbody") if isinstance(getattr(st, f, None), list)]
        inner += [h.body for h in getattr(st, "handlers", [])]
        inner += [c.body for c in getattr(st, "cases", [])]
        head = [c for f, c in ast.iter_fields(st) if f not in ("body", "orelse", "finalbody", "handlers", "cases")]
        for part in head:                               # the statement's own expressions (test, iter, items, value)
            for p in (part if isinstance(part, list) else [part]):
                if isinstance(p, ast.AST):
                    for u in _uses(p, names):
                        if u.id not in have:
                            bad.append(f"{where}:{u.lineno} {u.id} used before its local import")
        for b in inner:
            _check(b, names, have, bad, where)
        have |= _imported(st, names)


def test_every_use_follows_its_local_import():
    bad = []
    for f in sorted(glob.glob(os.path.join(ROOT, "*.py"))):
        with open(f, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        top = {a.asname or a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            local = set()
            stack = list(fn.body)
            while stack:
                n = stack.pop()
                if isinstance(n, SCOPES):
                    continue
                local |= _imported(n, top)
                stack.extend(ast.iter_child_nodes(n))
            if local:
                _check(fn.body, local, set(), bad, f"{os.path.basename(f)} {fn.name}")
    assert not bad, bad

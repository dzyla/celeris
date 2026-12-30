# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The test files a change can break: run them before a merge, not only the tests of the module that changed.

    python scripts/affected_tests.py                      # HEAD's change against origin/main
    python scripts/affected_tests.py --rev A..B           # a range (A..B), or one commit (--rev C)
    python scripts/affected_tests.py --files celeris/x.py # files instead of a diff
    python scripts/affected_tests.py --rev C --pytest     # one line: the files, for pytest -q $(...)

A test file is picked when its text (strings included: tests run scripts in subprocesses) names
  1. a changed celeris module (celeris.x, from celeris import x, mp = x ...) - or the package or the forwarding
     module it is a part of (livesession/, webapp.py's PARTS, statepath.py's `from .statepath_<part> import`) -, or
  2. a changed function / class / module-level name of it (as a word: monkeypatch.setattr(L, "_room", ...)), or
  3. with --depth 2, also a module that imports a changed one (inside functions too: most imports are there),
     when the test also names one of the changed module's public names or the importer is small in reach.
The import graph is read from the source text (from . import x / from .x import / from celeris import x / import
celeris.x), so imports inside functions count. Each pick says why. CI list membership (tests/ci_*.txt) is shown so
the GPU-only files are visible. A change to many core modules picks most test files: run the full suite then.
Changes to JavaScript or HTML pick no Python tests; run the browser lists (tests/ci_browser.txt, tests/ci_browser_local.txt)
for page changes."""
from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG = "celeris"

def git(*a) -> str:
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, check=True).stdout


def modules() -> dict:
    """{module name: path} of the package (top level; subpackages by their dotted name)."""
    out = {}
    for d, _, fs in os.walk(os.path.join(ROOT, PKG)):
        for f in fs:
            if f.endswith(".py"):
                rel = os.path.relpath(os.path.join(d, f), ROOT)[:-3].replace(os.sep, ".")
                name = rel[len(PKG) + 1:]
                out[name[:-9] if name.endswith(".__init__") else name] = os.path.join(d, f)
    return out


_FROM_DOT = re.compile(r"^\s*from\s+(\.+)(\w[\w.]*)?\s+import\s+(\([^)]*\)|[^\n#]+)", re.M)
_FROM_PKG = re.compile(r"\bfrom\s+celeris(?:\.(\w[\w.]*))?\s+import\s+(\([^)]*\)|[^\n#'\"]+)")
_IMPORT_PKG = re.compile(r"\bimport\s+celeris\.(\w[\w.]*)")
_DOTTED = re.compile(r"\bceleris\.(\w+)")
_PARTS = re.compile(r"^PARTS\s*=\s*\(([^)]*)\)", re.M)


def _names(blob: str) -> list:
    return [n.split(" as ")[0].strip() for n in blob.strip("()").replace("\n", " ").split(",") if n.strip()]


def _known(name: str, mods) -> str:
    """name, or its longest leading part that is a module (celeris.livesession.x.y -> livesession.x)."""
    parts = name.split(".")
    for i in range(len(parts), 0, -1):
        if ".".join(parts[:i]) in mods:
            return ".".join(parts[:i])
    return parts[0]


def referenced(text: str, mods: set, own: str | None = None, pkgs: frozenset = frozenset()) -> set:
    """The package modules a source text names (imports anywhere, dotted uses, strings included). Relative imports
    resolve against own's package (own itself when it is a package's __init__, in pkgs)."""
    got = set()
    here = [] if own is None else own.split(".") if own in pkgs else own.split(".")[:-1]
    for dots, sub, names in _FROM_DOT.findall(text) if own is not None else []:
        base = here[:len(here) - (len(dots) - 1)] if len(dots) - 1 <= len(here) else []
        if sub:
            got.add(_known(".".join([*base, sub]), mods))
        else:
            got.update(m for n in _names(names) if (m := ".".join([*base, n])) in mods)
    for sub, names in _FROM_PKG.findall(text):
        if sub:
            got.add(sub if sub in mods else sub.split(".")[0])
        else:
            got.update(n for n in _names(names) if n in mods)
    got.update(m if m in mods else m.split(".")[0] for m in _IMPORT_PKG.findall(text))
    got.update(m for m in _DOTTED.findall(text) if m in mods)
    got.discard(own)
    return {m for m in got if m in mods}


def changed_lines(rev: str | None, files: list | None) -> dict:
    """{path: set of new-side line numbers changed} (None = the whole file) for the diff or the files given."""
    if files:
        return {f: None for f in files}
    if rev and ".." not in rev:
        rng = [f"{rev}^", rev]
    elif rev:
        rng = rev.split("..", 1)
    else:
        rng = ["origin/main", "HEAD"]
    out, cur = {}, None
    for line in git("diff", "-U0", *rng, "--", f"{PKG}/").splitlines():
        if line.startswith("+++ "):
            cur = line[6:] if line[4:6] == "b/" else None
            if cur:
                out.setdefault(cur, set())
        elif line.startswith("@@") and cur:
            m = re.search(r"\+(\d+)(?:,(\d+))?", line)
            a, n = int(m.group(1)), int(m.group(2) or 1)
            out[cur].update(range(a, a + max(n, 1)))
    return out


def changed_names(path: str, lines) -> set:
    """The top-level functions / classes / assigned names (and methods' names) whose source the changed lines touch."""
    try:
        tree = ast.parse(open(os.path.join(ROOT, path), encoding="utf-8").read())
    except (OSError, SyntaxError):
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            span = set(range(node.lineno, (node.end_lineno or node.lineno) + 1))
            if lines is None or span & lines:
                names.add(node.name)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            span = set(range(node.lineno, (node.end_lineno or node.lineno) + 1))
            if lines is None or span & lines:
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    if isinstance(t, ast.Name):
                        names.add(t.id)
    return {n for n in names if len(n) > 2 and n not in ("run", "main", "get", "set", "__init__", "__enter__",
                                                         "__exit__", "close", "read", "write")}


def ci_lists() -> dict:
    out = defaultdict(list)
    for f in ("ci_cpu", "ci_cpu_orchestration", "ci_browser", "ci_browser_local", "ci_excluded"):
        try:
            for line in open(os.path.join(ROOT, "tests", f + ".txt"), encoding="utf-8"):
                p = line.split("#")[0].strip().split("::")[0]
                if p and not p.startswith("--deselect") and f.replace("ci_", "") not in out[p]:
                    out[p].append(f.replace("ci_", ""))
        except OSError:
            pass
    return out


def pick(rev=None, files=None, depth: int = 1) -> dict:
    mods = modules()
    mset = set(mods)
    src = {m: open(p, encoding="utf-8", errors="replace").read() for m, p in mods.items()}
    pkgs = frozenset(m for m, p in mods.items() if os.path.basename(p) == "__init__.py")
    importers = defaultdict(set)                       # module -> modules that import it
    for m, text in src.items():
        for r in referenced(text, mset, own=m, pkgs=pkgs):
            importers[r].add(m)
    diff = changed_lines(rev, files)
    changed = {}
    for path, lines in diff.items():
        if not path.endswith(".py") or not path.startswith(PKG + "/"):
            continue
        name = path[len(PKG) + 1:-3].replace("/", ".")
        name = name[:-9] if name.endswith(".__init__") else name
        if name in mset:
            changed[name] = changed_names(path, lines)
    tests = {}
    for f in sorted(os.listdir(os.path.join(ROOT, "tests"))):
        if f.startswith("test_") and f.endswith(".py"):
            tests["tests/" + f] = open(os.path.join(ROOT, "tests", f), encoding="utf-8", errors="replace").read()
    why = defaultdict(list)
    forwards = {}                                      # a module that forwards its parts' names (webapp: PARTS = (...);
    for m, text in src.items():                        # statepath: from .statepath_grid import (...) at top level)
        if m in pkgs:
            continue
        if got := _PARTS.search(text):
            forwards[m] = {n for n in _names(got.group(1)) if n in mset}
        if sib := {n for n in re.findall(r"^from \.(" + re.escape(m) + r"_\w+) import ", text, re.M) if n in mset}:
            forwards[m] = forwards.get(m, set()) | sib
    for t, text in tests.items():
        refs = referenced(text, mset)
        refs |= {m for m in mset if any(m.startswith(p + ".") for p in refs & pkgs)}   # (a package names its parts:
        refs |= {p for m in refs & set(forwards) for p in forwards[m]}                 # livesession forwards them; so
        for m, names in changed.items():                                                  # does webapp, to modules)
            if m in refs:
                why[t].append(f"names {m}")
            hit = sorted(n for n in names if re.search(r"\b" + re.escape(n) + r"\b", text))
            if hit and m in refs | {x for x in refs if x in importers[m]}:
                why[t].append(f"uses {m}.{', '.join(hit[:4])}")
            if depth >= 2:
                via = sorted(refs & importers[m])
                if via and hit:
                    why[t].append(f"via {via[0]} and names {hit[0]}")
                elif via and len(importers[m]) <= 12:
                    why[t].append(f"via {', '.join(via[:3])} (imports {m})")
    return dict(changed=changed, why={t: sorted(set(w)) for t, w in why.items() if w}, lists=ci_lists())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rev", help="A..B, or one commit")
    ap.add_argument("--files", nargs="*", help="changed files instead of a diff")
    ap.add_argument("--depth", type=int, default=1, help="2: also tests reaching a changed module through an importer")
    ap.add_argument("--pytest", action="store_true", help="print only the test files, space-separated")
    a = ap.parse_args(argv)
    r = pick(rev=a.rev, files=a.files, depth=a.depth)
    if a.pytest:
        print(" ".join(sorted(r["why"])))
        return 0
    print("changed:", ", ".join(f"{m} ({len(n)} names)" for m, n in sorted(r["changed"].items())) or "-")
    for t, w in sorted(r["why"].items()):
        print(f"  {t:52s} [{','.join(r['lists'].get(t, ['none']))}] {'; '.join(w)}")
    print(f"{len(r['why'])} test files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

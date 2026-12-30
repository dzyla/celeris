# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Calls that would run what a request names - a process, a shell, unpickling, a YAML / numpy / torch load that builds
objects, eval / exec - each reviewed: tests/dashboard_risky_calls.txt lists every one with why the value it gets is
safe. A new call (or one moved to another function) fails here until it is reviewed and listed; an entry whose call is
gone fails too, so the list stays the code's.

Two scopes: in the modules that define the dashboard's routes (found from the app's routes, so a new route module is
covered) every process start too; in the whole package the shell, deserialisation and eval / exec forms.
Calls are found in the syntax tree (comments and docstrings do not count) and named by file, enclosing function and
call, so moving code within a function keeps its entry.

    pytest -q tests/test_dashboard_risky_calls.py
"""
import ast
import collections
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LIST = os.path.join(HERE, "dashboard_risky_calls.txt")

PROCESS = {"subprocess.run", "subprocess.Popen", "subprocess.call", "subprocess.check_call", "subprocess.check_output",
           "subprocess.getoutput", "subprocess.getstatusoutput", "Popen", "os.execv", "os.execve", "os.execvp",
           "os.execvpe", "os.execl", "os.execlp", "os.execle", "os.spawnv", "os.spawnl", "os.posix_spawn",
           "os.posix_spawnp", "asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell", "os.startfile"}
ALWAYS = {"os.system", "os.popen", "pickle.load", "pickle.loads", "cPickle.load", "cPickle.loads", "pickle.Unpickler",
          "yaml.load", "yaml.unsafe_load", "yaml.full_load", "yaml.load_all", "yaml.unsafe_load_all", "torch.load",
          "marshal.loads", "marshal.load", "shelve.open", "eval", "exec", "pickle_load", "safeload.pickle_load",
          "dill.load", "dill.loads", "joblib.load", "jsonpickle.decode", "asyncio.create_subprocess_shell"}


def _dotted(f) -> str:
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        inner = _dotted(f.value)
        return f"{inner}.{f.attr}" if inner else f.attr
    return ""


def _shell_list(node) -> bool:
    """A literal argv that hands a string to a shell: ["sh" | "bash" | ..., "-c" | "-lc", ...]."""
    if not isinstance(node, (ast.List, ast.Tuple)) or len(node.elts) < 2:
        return False
    a, b = node.elts[0], node.elts[1]
    return (isinstance(a, ast.Constant) and isinstance(a.value, str) and os.path.basename(a.value) in
            ("sh", "bash", "zsh", "dash", "ksh", "cmd", "cmd.exe", "powershell") and isinstance(b, ast.Constant)
            and b.value in ("-c", "-lc", "/c", "-Command"))


def calls(path: str, with_processes: bool) -> list:
    """(scope, kind) of every risky call in a file: scope = dotted enclosing function / class names."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    out = []

    class V(ast.NodeVisitor):
        def __init__(self):
            self.scope = []

        def _scoped(self, node):
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()
        visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped

        def visit_Call(self, node):
            name = _dotted(node.func)
            short = name.split(".")[-1]
            kinds = []
            bare = isinstance(node.func, ast.Name)
            for cand in (name, ".".join(name.split(".")[-2:])) + ((short,) if short in ("Popen", "pickle_load") else ()):
                if "." not in cand and not bare and cand in ("eval", "exec"):
                    continue                         # (a method of that name: torch's Module.eval())
                if cand in ALWAYS or (with_processes and cand in PROCESS):
                    kinds.append(cand)
                    break
            starts = name.startswith(("subprocess.", "asyncio.create_subprocess")) or short in (
                "Popen", "check_output", "check_call", "getoutput", "getstatusoutput")
            if short == "load":
                if any(k.arg == "allow_pickle" and not (isinstance(k.value, ast.Constant) and k.value.value is False)
                       for k in node.keywords):
                    kinds.append("np.load(allow_pickle)")
            if starts and any(k.arg == "shell" and not (isinstance(k.value, ast.Constant) and k.value.value is False)
                              for k in node.keywords):
                kinds.append("shell=True")
            if any(k.arg == "weights_only" and not (isinstance(k.value, ast.Constant) and k.value.value is True)
                   for k in node.keywords) and short == "load":
                kinds.append("weights_only not True")
            if node.args and _shell_list(node.args[0]):
                kinds.append("sh -c")
            for k in kinds:
                out.append((".".join(self.scope) or "<module>", k))
            self.generic_visit(node)
    V().visit(tree)
    return out


def route_modules() -> set:
    """The files of the modules whose functions answer the dashboard's routes."""
    import tempfile
    from celeris import access, webapp
    from celeris.project import Project
    t = tempfile.mkdtemp(prefix="celeris_risky_")
    app = webapp.create(os.path.join(t, "wd"), Project(os.path.join(t, "prj")).root)
    webapp.stop_background()
    mods = set()
    for _, r in access.flat_routes(app.routes):
        m = getattr(getattr(r, "endpoint", None), "__module__", "") or ""
        if m.startswith("celeris."):
            mods.add(m)
    assert len(mods) > 30
    return {os.path.join(REPO, *m.split(".")) + ".py" for m in mods}


def found() -> collections.Counter:
    routes = route_modules()
    c = collections.Counter()
    pkg = os.path.join(REPO, "celeris")
    for d, dirs, fs in os.walk(pkg):
        dirs[:] = [x for x in dirs if x not in ("__pycache__", "web")]
        for n in sorted(fs):
            if not n.endswith(".py"):
                continue
            p = os.path.join(d, n)
            rel = os.path.relpath(p, REPO).replace(os.sep, "/")
            for scope, kind in calls(p, with_processes=p in routes):
                c[(rel, scope, kind)] += 1
    return c


def listed() -> dict:
    """{(file, scope, kind): (count, why)} from the reviewed list: blocks of `file:`, `scope:`, `call:` (kind and
    optional ` x N`), `why:` lines, separated by blank lines; # starts a comment line."""
    out, cur = {}, {}

    def close():
        if cur:
            assert {"file", "scope", "call", "why"} <= set(cur), f"incomplete entry in {LIST}: {cur}"
            kind, _, n = cur["call"].partition(" x ")
            key = (cur["file"], cur["scope"], kind.strip())
            assert key not in out, f"listed twice: {key}"
            assert cur["why"].strip(), f"no reason given for {key}"
            out[key] = (int(n) if n.strip() else 1, cur["why"])
            cur.clear()
    with open(LIST, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("#"):
                continue
            if not s:
                close()
                continue
            k, _, v = s.partition(":")
            if k in ("file", "scope", "call", "why"):
                cur[k] = v.strip()
            elif "why" in cur:                       # (a reason continued on the next line)
                cur["why"] += " " + s
            else:
                raise AssertionError(f"{LIST}: unexpected line {s!r}")
    close()
    return out


def test_every_risky_call_is_reviewed():
    have, ok = found(), listed()
    new = [f"{f} :: {s} :: {k} x {n}" for (f, s, k), n in sorted(have.items())
           if (f, s, k) not in ok or ok[(f, s, k)][0] != n]
    gone = [f"{f} :: {s} :: {k}" for (f, s, k) in sorted(ok) if (f, s, k) not in have]
    assert not new, ("calls not reviewed (or their count changed): check what reaches them from a request, then "
                     f"add them to {os.path.relpath(LIST, REPO)} with the reason:\n" + "\n".join(new))
    assert not gone, f"entries of {os.path.relpath(LIST, REPO)} whose call is gone:\n" + "\n".join(gone)


@pytest.mark.parametrize("src,kinds", [
    ("import subprocess\ndef f(x):\n    subprocess.run(x, shell=True)\n", {"shell=True"}),
    ("import os\ndef f(x):\n    os.system(x)\n", {"os.system"}),
    ("import pickle\ndef f(b):\n    return pickle.loads(b)\n", {"pickle.loads"}),
    ("import numpy as np\ndef f(p):\n    return np.load(p, allow_pickle=True)\n", {"np.load(allow_pickle)"}),
    ("import torch\ndef f(p):\n    return torch.load(p, weights_only=False)\n", {"torch.load", "weights_only not True"}),
    ("import yaml\ndef f(t):\n    return yaml.load(t)\n", {"yaml.load"}),
    ("import subprocess\ndef f(c):\n    subprocess.Popen(['bash', '-c', c])\n", {"sh -c"}),
    ("def f(c):\n    '''subprocess.run(x, shell=True) in a docstring'''\n    # os.system(c)\n    return c\n", set()),
])
def test_the_scanner_sees_each_form(tmp_path, src, kinds):
    p = tmp_path / "m.py"
    p.write_text(src)
    assert {k for _, k in calls(str(p), with_processes=False)} == kinds

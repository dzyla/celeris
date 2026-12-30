# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A ratchet on job-type names written as literals (guard rail b of the rule book's design).

Counted per file, a registered job type's name where it makes a rule:
  Python (celeris/**/*.py)   a string in a comparison or membership test (`j.type == "X"`, `t in ("X", "Y")`), a
                             `case "X":` pattern, a key of a dict literal anywhere (a dispatch table), and any string
                             of a module-level assignment (`X_JOBS = (...)`, `{...: "X"}`); read by `ast`
  scripts (celeris/web/*.js) a string compared (`=== 'X'`, `case 'X':`), a string inside an array literal or index
                             (`['X', 'Y'].includes(t)`, `m['X']`), a key of an object literal (`{X: ...}`); read by
                             a lexer (js_tokens: comments, strings, templates with their ${code}, regular expressions),
                             so a name in a comment or inside a sentence is not counted and one after a string that
                             holds comment marks is
A file that does not parse (Python) or whose brackets do not match after lexing (a script) fails the test: it is never
counted as zero. The counts in tests/data/rulebook_literals.json may only go DOWN: a rule about a job type belongs in
the rule book (celeris/jobrules.py, later the JobSpec), which the scheduler, Live and the pages read.
web/jobgraph.js stays at 0.

A file split or renamed: `python tests/test_rulebook_literals.py --write` rewrites the baseline; it refuses when the
total would rise (--force: a reviewed rise, e.g. the merge of a branch written before the ratchet). A count that went
down: the same command lowers the baseline (the test passes without it)."""
import ast
import functools
import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(ROOT, "tests", "data", "rulebook_literals.json")
# files that are not counted, and why
EXEMPT = {
    "celeris/jobrules.py": "the rule book",
    "celeris/citations.py": "a keyed text registry: the references per job type (tests/test_citations.py)",
    "celeris/jobguide.py": "a keyed text registry: when to run each job type (tests/test_jobguide.py)",
    "celeris/mdpage.py": "a keyed text registry: the guide anchor per job type (tests/test_guides.py)",
    "celeris/wiki.py": "a keyed text registry: the wiki page per job type (tests/test_wiki.py)",
    "celeris/jobpresets.py": "a keyed registry: the built-in presets per job type (tests/test_presets.py)",
    "celeris/jobworkflows.py": "a keyed registry: the built-in workflows' steps",
}
ZERO = ("celeris/web/jobgraph.js",)             # rule-driven already: never names a job type


def job_types() -> set:
    from celeris.jobinputs_core import _reg
    return set(_reg())


def count_python(src: str, types: set) -> int:
    """Type-name string constants in comparisons / membership tests, `case` patterns, dict-literal keys and
    module-level assignments. A SyntaxError is raised, not counted as nothing."""
    tree = ast.parse(src)
    hit = set()

    def take(node):
        for c in ast.walk(node):
            if isinstance(c, ast.Constant) and isinstance(c.value, str) and c.value in types:
                hit.add((c.lineno, c.col_offset))

    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and n.value is not None:
            take(n.value)
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare):
            take(n)
        elif isinstance(n, ast.Dict):
            for k in n.keys:
                if k is not None:
                    take(k)
        elif isinstance(n, ast.Match):
            for case in n.cases:
                take(case.pattern)
    return len(hit)


_OPS = ("===", "!==", "...", "==", "!=", "=>", "<=", ">=", "&&", "||", "??", "?.", "++", "--", "+=", "-=", "*=", "/=")
_IDENT = re.compile(r"[A-Za-z_$][\w$]*")
_NUM = re.compile(r"\d[\w.]*")
_BEFORE_REGEX = ("return", "typeof", "case", "in", "of", "delete", "void", "throw", "new", "else", "do", "yield",
                 "await", "instanceof")
CMP = ("===", "!==", "==", "!=")


class JsError(ValueError):
    pass


def _regex_end(src: str, i: int) -> int | None:
    """The index after a regular-expression literal starting at src[i] == "/" (None: not one on this line)."""
    j, n, cls = i + 1, len(src), False
    while j < n:
        c = src[j]
        if c == "\n":
            return None
        if c == "\\":
            j += 2
            continue
        if c == "[":
            cls = True
        elif c == "]":
            cls = False
        elif c == "/" and not cls:
            j += 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            return j
        j += 1
    return None


def _scan(src: str, i: int, inner: bool, out: list) -> int:
    """Tokens of src from i into out: (kind, value) with kind str / tmpl / ident / num / regex / punct. inner: code
    of a template's ${...} - returns at its closing brace."""
    n, depth = len(src), 0
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
        elif src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            if j < 0:
                raise JsError("a block comment is not closed")
            i = j + 2
        elif c in "'\"":
            j, buf = i + 1, []
            while j < n and src[j] != c:
                if src[j] == "\\":
                    buf.append(src[j + 1:j + 2])
                    j += 2
                    continue
                if src[j] == "\n":
                    raise JsError(f"a string is not closed (offset {i})")
                buf.append(src[j])
                j += 1
            if j >= n:
                raise JsError(f"a string is not closed (offset {i})")
            out.append(("str", "".join(buf)))
            i = j + 1
        elif c == "`":
            j, buf, parts = i + 1, [], []
            while True:
                if j >= n:
                    raise JsError(f"a template is not closed (offset {i})")
                if src[j] == "\\":
                    buf.append(src[j + 1:j + 2])
                    j += 2
                elif src[j] == "`":
                    break
                elif src.startswith("${", j):
                    sub = []
                    j = _scan(src, j + 2, True, sub)
                    parts.append(sub)
                else:
                    buf.append(src[j])
                    j += 1
            if parts:                               # its code, in brackets of its own: never a compared literal
                out.append(("tmpl", ""))
                for sub in parts:
                    out.append(("punct", "("))
                    out.extend(sub)
                    out.append(("punct", ")"))
            else:
                out.append(("str", "".join(buf)))
            i = j + 1
        elif c == "/":
            p = out[-1] if out else None
            can = p is None or (p[0] == "punct" and p[1] not in (")", "]", "}")) or \
                (p[0] == "ident" and p[1] in _BEFORE_REGEX)
            j = _regex_end(src, i) if can else None
            if j is not None:
                out.append(("regex", src[i:j]))
                i = j
            else:
                op = "/=" if src.startswith("/=", i) else "/"
                out.append(("punct", op))
                i += len(op)
        elif m := _IDENT.match(src, i):
            out.append(("ident", m.group()))
            i = m.end()
        elif m := _NUM.match(src, i):
            out.append(("num", m.group()))
            i = m.end()
        else:
            if c == "{":
                depth += 1
            elif c == "}":
                if depth == 0 and inner:
                    return i + 1
                depth -= 1
            op = next((o for o in _OPS if src.startswith(o, i)), c)
            out.append(("punct", op))
            i += len(op)
    if inner:
        raise JsError("a template's ${ is not closed")
    return i


def js_tokens(src: str) -> list:
    out = []
    _scan(src, 0, False, out)
    return out


def count_js(src: str, types: set) -> int:
    toks = js_tokens(src)
    stack, n = [], 0
    pairs = {")": "(", "]": "[", "}": "{"}
    for k, (kind, val) in enumerate(toks):
        if kind == "punct" and val in "([{" and len(val) == 1:
            stack.append(val)
            continue
        if kind == "punct" and val in pairs:
            if not stack or stack.pop() != pairs[val]:
                raise JsError(f"brackets do not match (token {k})")
            continue
        if kind not in ("str", "ident") or val not in types:
            continue
        prev = toks[k - 1] if k else ("", "")
        nxt = toks[k + 1] if k + 1 < len(toks) else ("", "")
        top = stack[-1] if stack else ""
        key = nxt == ("punct", ":") and top == "{" and prev in (("punct", "{"), ("punct", ","))
        if kind == "ident":
            n += key
            continue
        compared = (prev[0] == "punct" and prev[1] in CMP) or (nxt[0] == "punct" and nxt[1] in CMP) \
            or prev == ("ident", "case")
        n += bool(compared or top == "[" or key)
    if stack:
        raise JsError("brackets do not match (not closed)")
    return n


def files() -> list:
    out = []
    for base, _dirs, names in os.walk(os.path.join(ROOT, "celeris")):
        for n in names:
            rel = os.path.relpath(os.path.join(base, n), ROOT).replace(os.sep, "/")
            if n.endswith(".py") or (n.endswith(".js") and os.path.dirname(rel) == "celeris/web"
                                     and not n.endswith(".min.js")):
                out.append(rel)
    return sorted(out)


@functools.lru_cache(maxsize=1)
def _scan_all() -> tuple:
    types = job_types()
    out = {}
    for rel in files():
        if rel in EXEMPT:
            continue
        with open(os.path.join(ROOT, rel), encoding="utf-8", errors="replace") as f:
            src = f.read()
        try:
            n = count_python(src, types) if rel.endswith(".py") else count_js(src, types)
        except (SyntaxError, JsError) as e:         # never counted as zero
            raise AssertionError(f"{rel} is not read ({type(e).__name__}: {e}): its job-type names cannot be "
                                 "counted") from e
        if n:
            out[rel] = n
    return tuple(out.items())


def scan() -> dict:
    return dict(_scan_all())


def baseline() -> dict:
    with open(BASELINE, encoding="utf-8") as f:
        return json.load(f)["files"]


def test_python_counting_rules():
    types = {"Pick", "Refine3D"}
    py = ('X_JOBS = ("Pick", "Refine3D")\nD = {"Pick": 1}\n'
          'def f(j):\n    """Pick"""\n    if j.type == "Pick" or j.type in ("Refine3D", "Other"):\n        return "Pick"\n'
          '    return name("Refine3D")\n')
    assert count_python(py, types) == 5             # 3 at module level, 2 compared; a returned / passed one is no rule
    local = 'def f(t):\n    run = {"Pick": a, "Refine3D": b, "x": c}\n    return run[t]()\n'
    assert count_python(local, types) == 2          # a dispatch table inside a function
    match = ('def f(t):\n    match t:\n        case "Pick":\n            return 1\n'
             '        case "Refine3D" | "Other":\n            return 2\n')
    assert count_python(match, types) == 2
    with pytest.raises(SyntaxError):
        count_python("def f(:\n    pass\n", types)


def test_script_counting_rules():
    types = {"Pick", "Refine3D"}
    js = ("const A = ['Pick', \"Refine3D\"];  // 'Pick' in a comment\n/* 'Pick' */\n"
          "const M = {Pick: 1, Refine3D: 'x'}; const u = 'http://x/Pick'; if (t === `Pick`) {}\n")
    assert count_js(js, types) == 5
    # a name after a string ending a line with a comment, inside a sentence, between strings holding comment marks
    assert count_js("const n='x';// 'Pick'", types) == 0
    assert count_js("const msg=\"use 'Pick' for picking\";", types) == 0
    assert count_js("const a=' /*'; if(t==='Pick'){} const b='*/ ';", types) == 1
    assert count_js("switch (t) { case 'Pick': break; default: icon('Refine3D'); }", types) == 1
    assert count_js("const s = ok ? 'Pick' : other; f({kind: 'Pick'}); g('Pick');", types) == 0     # values, arguments
    assert count_js("const h = `<b>${t === 'Pick' ? `x ${'Refine3D' !== u}` : ''}</b>`;", types) == 2
    assert count_js("const r = /['\"]\\/[/]/.test(s) || t == 'Pick'; const q = a / b / c;", types) == 1
    assert count_js("if (NEXT['Pick'] && ['Refine3D'].includes(t)) {}", types) == 2
    for bad in ("const a = 'x", "if (t === 'Pick') {", "f(`${a`)", "/* open"):
        with pytest.raises(JsError):
            count_js(bad, types)


def test_a_file_that_is_not_read_fails(monkeypatch, tmp_path):
    import test_rulebook_literals as me
    (tmp_path / "celeris" / "web").mkdir(parents=True)
    (tmp_path / "celeris" / "bad.py").write_text("def f(:\n")
    monkeypatch.setattr(me, "ROOT", str(tmp_path))
    monkeypatch.setattr(me, "EXEMPT", {})
    me._scan_all.cache_clear()
    try:
        with pytest.raises(AssertionError, match="celeris/bad.py is not read"):
            me.scan()
    finally:
        me._scan_all.cache_clear()


def test_literal_job_types_only_go_down():
    now, base = scan(), baseline()
    up = {f: (base.get(f, 0), n) for f, n in now.items() if n > base.get(f, 0)}
    assert not up, ("job-type names written as literals rose (file: (baseline, now)) - put the rule in the rule book "
                    "(celeris/jobrules.py) and read it from there; a file that was split or renamed: python "
                    f"tests/test_rulebook_literals.py --write\n{json.dumps(up, indent=1)}")


def test_the_node_graph_page_names_no_job_type():
    now = scan()
    for f in ZERO:
        assert os.path.exists(os.path.join(ROOT, f)), f
        assert now.get(f, 0) == 0, f


def test_exempt_files_exist():
    for f in EXEMPT:
        assert os.path.exists(os.path.join(ROOT, f)), f"{f}: listed in EXEMPT but gone"


def write() -> int:
    now = scan()
    try:
        was = sum(baseline().values())
    except (OSError, ValueError, KeyError):
        was = None
    total = sum(now.values())
    if was is not None and total > was and "--force" not in sys.argv:
        print(f"refused: the total would rise from {was} to {total} (--force: a reviewed rise, e.g. the merge of a "
              "branch written before the ratchet)")
        return 1
    with open(BASELINE, "w", encoding="utf-8") as f:
        json.dump(dict(note="tests/test_rulebook_literals.py: job-type names as literals per file; only down",
                       total=total, files=dict(sorted(now.items()))), f, indent=1)
        f.write("\n")
    print(f"{BASELINE}: {len(now)} files, total {total}" + (f" (was {was})" if was is not None else ""))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    sys.exit(write() if "--write" in sys.argv else (print(json.dumps(scan(), indent=1)) or 0))

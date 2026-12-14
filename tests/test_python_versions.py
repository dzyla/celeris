# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""pyproject.toml requires Python 3.12, but environments made before it did (3.10, 3.11) still run the dashboard until
they are made again, and their dashboard's update (selfupdate.py) loads the new code under that Python: an update the
old Python cannot import fails and is rolled back instead of telling the user to run install again. So the package
keeps importing on 3.10 and 3.11. Python 3.12 (PEP 701) accepts f-strings that reuse their own quote inside a replacement field,
f'{d['k']}', and 3.10 / 3.11 refuse them with a SyntaxError at import: a collaborator's dashboard on Python 3.11
failed on every job-type request because polish.py held one. This test needs no second interpreter:
it reads the 3.12 tokenizer's f-string tokens and fails on a string literal inside an f-string's replacement field
that uses the same quote character, and it parses every file with the 3.10 grammar for the other new syntax."""
import ast
import io
import pathlib
import sys
import tokenize

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = sorted(p for d in ("celeris", "scripts", "tests") for p in (ROOT / d).rglob("*.py"))


def _quote(tok: str) -> str:
    s = tok.lstrip("rRbBuUfF")
    return s[:3] if s[:3] in ('"""', "'''") else s[:1]


def same_quote_nesting(src: str) -> list[int]:
    """Lines where a string inside an f-string's replacement field uses the f-string's own quote."""
    out, stack = [], []
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type == tokenize.FSTRING_START:
            q = _quote(t.string)
            if stack and stack[-1] == q:
                out.append(t.start[0])
            stack.append(q)
        elif t.type == tokenize.FSTRING_END:
            stack.pop()
        elif t.type == tokenize.STRING and stack and _quote(t.string) == stack[-1]:
            out.append(t.start[0])
    return out


@pytest.mark.skipif(sys.version_info < (3, 12), reason="the f-string tokens are 3.12's; older Pythons fail at import")
def test_no_fstring_needs_python_312():
    bad = [f"{p.relative_to(ROOT)}:{n}" for p in FILES for n in same_quote_nesting(p.read_text(encoding="utf-8"))]
    assert not bad, "f-strings that only Python >= 3.12 can parse (use the other quote inside): " + ", ".join(bad)


def test_detector_finds_the_case():
    assert same_quote_nesting("x = f'{d['k']}'\n") == [1] if sys.version_info >= (3, 12) else True
    assert same_quote_nesting("x = f'{d[\"k\"]}'\n") == [] if sys.version_info >= (3, 12) else True


def test_every_file_parses_with_the_310_grammar():
    bad = []
    for p in FILES:
        try:
            ast.parse(p.read_text(encoding="utf-8"), str(p), feature_version=(3, 10))
        except SyntaxError as e:
            bad.append(f"{p.relative_to(ROOT)}:{e.lineno}: {e.msg}")
    assert not bad, "syntax newer than Python 3.10: " + "; ".join(bad)

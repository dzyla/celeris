# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every Python file of the package, scripts/ and tests/ compiles with SyntaxWarning as an error.

Python 3.12 turned an invalid escape sequence in a normal string ("\\#", "\\d" outside a raw string) into a
SyntaxWarning printed when the module is first compiled - the dashboard printed one for lanes.py's `_quoted`
docstring - and a later Python makes it a SyntaxError. Compiling the source text here (no import, no bytecode
written) is cheap and needs no GPU.
"""
import pathlib
import warnings

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FOLDERS = ("celeris", "scripts", "tests")


def _sources():
    for folder in FOLDERS:
        base = ROOT / folder
        if base.is_dir():
            yield from sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)


def test_sources_found():
    assert any(p.name == "lanes.py" for p in _sources())


@pytest.mark.parametrize("folder", FOLDERS)
def test_no_syntax_warnings(folder):
    bad = []
    for path in _sources():
        if path.relative_to(ROOT).parts[0] != folder:
            continue
        text = path.read_bytes()
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            warnings.simplefilter("error", DeprecationWarning)    # Python 3.11 and older: invalid escapes
            try:
                compile(text, str(path), "exec", dont_inherit=True)
            except (SyntaxError, SyntaxWarning, DeprecationWarning) as e:
                bad.append(f"{path.relative_to(ROOT)}:{getattr(e, 'lineno', '?')}: {e}")
    assert not bad, "\n".join(bad)

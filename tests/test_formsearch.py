# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job form's setting search (web/formsearch.js): words and matching, run in node."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "celeris" / "web" / "formsearch.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _node(expr):
    src = f"const M = require({json.dumps(str(JS))}); console.log(JSON.stringify({expr}));"
    return json.loads(subprocess.run(["node", "-e", src], capture_output=True, text=True, check=True, encoding="utf-8").stdout)


def test_words_and_phrases():
    assert _node('M.words(\'  Max_res  "local resolution" nu \')') == ["max", "res", "local resolution", "nu"]
    assert _node("M.words('')") == []


def test_matches_every_word_in_label_help_name():
    text = "Marginalize Score over the best poses marginalize Alignment"
    assert _node(f"M.matches({json.dumps(text)}, M.words('poses align'))") is True
    assert _node(f"M.matches({json.dumps(text)}, M.words('poses mask'))") is False
    # a setting's snake_case name matches the words it is made of
    assert _node("M.matches('ref_denmod', M.words('ref denmod'))") is True
    assert _node("M.matches('ref_denmod', M.words('ref_denmod'))") is True
    # words match at the start of a word: masks / masked, not unmasked; not inside otherwise
    assert _node("M.matches('Masked FSC', M.words('mask'))") is True
    assert _node("M.matches('the unmasked map', M.words('mask'))") is False
    assert _node("M.matches('otherwise', M.words('rise'))") is False


def test_mark_escapes_and_marks():
    assert _node("M.mark('Mask <auto>', ['mask'])") == '<mark class="fsrhit">Mask</mark> &lt;auto&gt;'

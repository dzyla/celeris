# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every script the dashboard serves (celeris/web/*.js, *.mjs) parses: `node --check` on each (ES modules - import /
export at the top level - as modules). A syntax error in one file silently disables a whole page (an
apostrophe in a single-quoted tooltip of modelreport.js left the model report pages without CelerisModelReport)."""
import glob
import os
import re
import shutil
import subprocess

import pytest

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")
FILES = sorted(glob.glob(os.path.join(WEB, "*.js")) + glob.glob(os.path.join(WEB, "*.mjs")))
MODULE = re.compile(r"^\s*(import\s[^(]|export\s)", re.M)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("path", FILES, ids=[os.path.basename(f) for f in FILES])
def test_script_parses(path):
    src = open(path, encoding="utf-8").read()
    if path.endswith(".mjs") or MODULE.search(src):
        r = subprocess.run(["node", "--check", "--input-type=module"], input=src, capture_output=True, text=True, timeout=60, encoding="utf-8")
    else:
        r = subprocess.run(["node", "--check", path], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-2000:]


def test_scripts_found():
    assert len(FILES) > 50 and any(f.endswith("modelreport.js") for f in FILES)

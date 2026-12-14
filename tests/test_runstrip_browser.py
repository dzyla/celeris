# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The run strip of running jobs with 3, 8 and 12 stages in a real browser: scripts/dashboard_layout.py --fixture runstrip
(a project of its own, served by a dashboard on the CPU; headless Chromium; skipped without playwright or a browser).
Only the run strip's problems and a page wider than the window count here (RUNSTRIP, CHECK): the fixture's jobs run
nothing, so other cards may be empty."""
import json
import os
import signal
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_run_strips_fit_the_page(tmp_path):
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            pw.chromium.launch().close()
    except Exception as e:                              # noqa: BLE001
        pytest.skip(f"needs playwright and its chromium: {e}")
    out = str(tmp_path / "layout.json")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (os.path.dirname(HERE), os.environ.get("PYTHONPATH", "")) if x))
    # a session of its own: on a timeout the check, its fixture dashboard and the fixture's holder process all stop
    proc = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(HERE), "scripts", "dashboard_layout.py"), "--fixture",
                             "runstrip", "--sizes", "1280x720", "1920x1080", "2560x1440", "--scales", "1", "--fold-h", "0",
                             "--wait", "2", "--idle", "4", "--json", out], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        log, _ = proc.communicate(timeout=600)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        log, _ = proc.communicate()
    assert os.path.exists(out), log[-6000:]
    pages = json.load(open(out, encoding="utf-8"))
    assert len(pages) == 9                              # 3 jobs x 3 window sizes
    # every page showed its job's strip with all its stages (a missing strip has nothing to measure)
    assert sorted(p["strip_stages"] for p in pages) == [3] * 3 + [8] * 3 + [12] * 3, [(p["job"], p["size"], p["strip_stages"]) for p in pages]
    assert not [p for p in pages if any("did not open" in q for q in p["problems"])]
    bad = [(p["job"], p["size"], q) for p in pages for q in p["problems"]
           if q.startswith(("run strip", "page scrolls sideways", "job area scrolls sideways", "sticks out"))]
    assert not bad, bad

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The New job form's Guide link in a real browser (headless Chromium; skipped without playwright): a helical job opens
the helical guide's section - a Refine3D with a rise, a HeteroRefine with one rise per class (a list: read as no rise
before, so its form linked the single-particle guide) - and a job without a rise the single-particle one.

    CELERIS_DEVICE=cpu pytest -q tests/test_guide_links_browser.py
"""
import os
import socket
import subprocess
import sys

import pytest


def test_a_rise_per_class_opens_the_helical_guide(tmp_path):
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    import celeris as cel
    root = str(tmp_path / "prj")
    cel.open(root, create=True)
    sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                          "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in p.stdout:
            if "Celeris dashboard on" in line:
                break
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1400, "height": 900})
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/project", wait_until="domcontentloaded")
            pg.wait_for_function("() => typeof types === 'object' && types.HeteroRefine && types.Refine3D",
                                 timeout=30000)
            href = """(a) => { const d = document.createElement('div'); d.innerHTML = guideLinks(a[0], a[1]);
                                const l = d.querySelector('a.guidelink'); return l ? l.getAttribute('href') : ''; }"""
            per_class = pg.evaluate(href, ["HeteroRefine", {"helical_rise_a": [5.253, 5.264]}])
            one = pg.evaluate(href, ["HeteroRefine", {"helical_rise_a": [5.253]}])
            none = pg.evaluate(href, ["HeteroRefine", {"helical_rise_a": []}])
            zeros = pg.evaluate(href, ["HeteroRefine", {"helical_rise_a": [0, 0]}])
            r3 = pg.evaluate(href, ["Refine3D", {"helical_rise_a": 4.75}])
            r3_spa = pg.evaluate(href, ["Refine3D", {"helical_rise_a": 0}])
            assert "guide-helical#helical-3d-classification" in per_class, per_class
            assert "guide-helical#helical-3d-classification" in one, one
            assert "guide-helical" not in none and "guide-spa" in none, none
            assert "guide-helical" not in zeros, zeros
            assert "guide-helical#helical-refinement" in r3, r3
            assert "guide-helical" not in r3_spa and "guide-spa" in r3_spa, r3_spa
            assert not errors, errors
            b.close()
    finally:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()

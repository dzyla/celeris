# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The class gallery's measured facts in a real browser (headless Chromium; skipped without playwright): a Class2D with
class_evidence.json gets sort buttons for signal, neighbouring picks and straight edge and a facts switch that writes
the numbers on the pictures; an older Class2D (no file) shows none of them. Waits poll for what the page shows.

    CELERIS_DEVICE=cpu pytest -q tests/test_class_facts_browser.py
"""
import os
import socket
import subprocess
import sys

import numpy as np
import pytest

B, APIX, K, N = 48, 4.0, 4, 50


def _class2d(s, label, facts):
    from celeris import classevidence as ce
    from celeris.jobs import Class2DSettings
    from celeris.jobspec import params_of
    rng = np.random.default_rng(3)
    y, x = np.mgrid[:B, :B] - B // 2
    imgs = np.stack([np.exp(-(x ** 2 + y ** 2) / (60.0 + 20 * k)) + 0.02 * rng.standard_normal((B, B))
                     for k in range(K)]).astype(np.float32)
    cls = np.repeat(np.arange(K), N).astype(np.int32)
    j = s.new_job("Class2D", params_of(Class2DSettings()), [], label)
    s.table(j, "particles").write(dict(uid=np.arange(len(cls), dtype=np.int64), cls=cls), np.repeat(np.arange(K), N).astype(np.int64))
    s.write_mrc(j.out("classes.mrcs"), imgs, APIX)
    table = [dict(cls=k + 1, particles=N, conf=0.9, res_a=10.0 + k) for k in range(K)]
    s.set_status(j, "finished", dict(particles=len(cls), classes=K, mask_a=150.0, table=table))
    if facts:                       # signal falls with the class number, the neighbour share rises
        ce.keep(j, dict(version=1, classes=[dict(cls=k + 1, signal_nats=400.0 - 100 * k, near_pick_share=0.1 * k,
                                                  edge_r2=0.3) for k in range(K)]))
    return j.name


def test_facts_columns_sort_and_switch(tmp_path):
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    import celeris as cel
    root = str(tmp_path / "prj")
    s = cel.open(root, create=True).store
    old, new = _class2d(s, "older", False), _class2d(s, "newer", True)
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
            pg.wait_for_selector("#list .job", timeout=30000)
            order = "() => [...document.querySelectorAll('#gal .cls')].map(e => +e.dataset.c)"

            pg.click(f'.rail [data-n="{old}"]')
            pg.wait_for_selector("#gal .cls", timeout=30000)
            assert pg.query_selector('.selbar [data-s="signal"]') is None and pg.query_selector("#gfacts") is None

            pg.click(f'.rail [data-n="{new}"]')
            pg.wait_for_selector('.selbar [data-s="signal"]', timeout=30000)
            assert pg.query_selector('.selbar [data-s="neighbours"]') and pg.query_selector('.selbar [data-s="edge"]')
            assert pg.get_attribute('.selbar [data-s="signal"]', "title")
            assert pg.query_selector("#gal .cfacts") is None          # off until switched on
            pg.click('.selbar [data-s="neighbours"]')
            pg.wait_for_function("() => document.querySelector('#gal .cls').dataset.c === '1'", timeout=10000)
            pg.click('.selbar [data-s="num"]')
            pg.click('.selbar [data-s="signal"]')
            pg.wait_for_function("() => [...document.querySelectorAll('#gal .cls')].map(e => e.dataset.c).join() === '1,2,3,4'")
            pg.check("#gfacts")
            pg.wait_for_selector("#gal .cfacts", timeout=10000)
            text = pg.inner_text("#gal .cls[data-c='1'] .cfacts")
            assert "signal 400" in text and "neighbouring picks 0%" in text and "straight edge 0.30" in text
            assert "predicted" not in text and "good" not in text.lower()
            pg.screenshot(path=os.environ.get("CELERIS_FACTS_SHOT", str(tmp_path / "class-facts.png")))
            assert not errors, errors
            b.close()
    finally:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()

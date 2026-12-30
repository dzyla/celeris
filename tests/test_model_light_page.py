# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A model job's light first screen (web/modelreport.js lightScreen; a model job that opens straight into its map and the
editor freezes the page): the key numbers, To check and the files from report.json, Open in Exemplar
and Show model in map - no map payload, no 3D view, no editing process until one is clicked; an address with /exemplar
alone (a reload, Back, a link) shows it too, with Open in Exemplar marked; an action of the user in this page load
(the buttons, Exemplar from the New job list, the `exemplar` command's ?open=exemplar) opens the view at once. The
browser part is scripts/model_light_check.py (python playwright + chromium, SwiftShader), as tests/test_model_page.py.

    pytest -q tests/test_model_light_page.py
"""
import os
import subprocess
import sys
import time
import urllib.request

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WEB = os.path.join(REPO, "celeris", "web")
SILENT = lambda *a, **k: None   # noqa: E731


def _read(name):
    return open(os.path.join(WEB, name), encoding="utf-8").read()


def test_light_screen_parts():
    """The light screen's parts and the rule that picks it."""
    js = _read("modelreport.js")
    for part in ("function lightScreen()", 'id="mrlight"', 'id="mrlex"', 'id="mrlview"', 'id="mrlresume"', "mrl-hi", "o.warm",
                 "if (light) return lightScreen();", "o.route.wants(j.name, view)", "full: true", "st._light"):
        assert part in js, part
    # the light screen reads report.json alone (no model trace, no map) and starts nothing heavy
    i, k = js.index("function lightScreen()"), js.index("const Q = s => st.querySelector(s);")
    body = js[i:k]
    for heavy in ("openViewer", "modelzone/open", "modelzone/op", "modelzone/map", "CelerisModelEdit", "EX.mount"):
        assert heavy not in body, heavy
    assert "if (light) rep = await getJ(fr);" in js


def test_route_keeps_only_the_users_views():
    """dash.js: a view the user opened (CelerisRoute.want / set / open) is kept while the page stays; Back / Forward / an
    edited address / another page forget it; warm-ups only for a view asked for or on the buttons."""
    js = _read("dash.js")
    for part in ("want: (name, view, on = true)", "wants: (name, view)", "open: (name, sub)",
                 "warm: {map: () => prefetchMapView(j)}", "searchParams.get('open')"):
        assert part in js, part
    assert "if (scroll) prefetchMapView(j);" not in js
    hc = js[js.index("window.addEventListener('hashchange'"):]
    assert "pageIntent = {job: '', views: new Set()}" in hc[:600]          # Back / Forward: not an action on the page
    assert "CelerisRoute.open(name, 'exemplar-full')" in _read("exemplaropen.js")
    assert "location.hash = `#${target" not in _read("exemplaropen.js")
    from celeris import exemplar
    assert "?open=exemplar#" in open(exemplar.__file__, encoding="utf-8").read()


def test_light_screen_in_a_browser(tmp_path):
    """A RefineModel page: no map / editor request and no WebGL context until a click (but the dashboard's idle
    warm-up's, on canvases that never enter the page); #NNN/exemplar shows the light screen with Open in Exemplar
    marked; the click opens Exemplar (scripts/model_light_check.py)."""
    sys.path.insert(0, HERE)
    from test_model_page import _free_port, _playwright
    py = _playwright()
    if py is None:
        pytest.skip("needs python playwright (CELERIS_PLAYWRIGHT_PYTHON)")
    chromium = os.environ.get("CELERIS_CHROMIUM", "")
    if chromium and not os.path.exists(chromium):
        pytest.skip(f"no chromium at {chromium}")
    from test_modelrefine import _refined_job
    p, j, _ = _refined_job(tmp_path, 0.5)
    port = _free_port()
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="off", CELERIS_ACCEPT_LICENSE="1",
               CELERIS_WEB_NO_PASSWORD="1", CELERIS_CONFIG_DIR=str(tmp_path / "config"),
               PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "web.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", p.root, "--workdir",
                            str(tmp_path / "web")], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try:
                urllib.request.urlopen(url + "/api/project", timeout=2).read()
                break
            except OSError:
                if srv.poll() is not None:
                    break
                time.sleep(0.5)
        else:
            pytest.fail("the dashboard did not start: " + open(tmp_path / "web.log", encoding="utf-8").read()[-2000:])
        cmd = [py, os.path.join(REPO, "scripts", "model_light_check.py"), "--url", url, "--job", p.job(j.id).name[:3],
               "--quiet-s", "1.5", "--watch-s", "4", "--window-s", "40", "--idle-s", "3"]
        if chromium:
            cmd += ["--chromium", chromium]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:] + open(tmp_path / "web.log", encoding="utf-8").read()[-2000:]
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()

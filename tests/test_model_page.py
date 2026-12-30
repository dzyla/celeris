# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model report workspace (web/modelreport.js: Fit model into map, Refine model in map, Map vs model validation):
the 3D view, Numbers, To check and the per-residue strip in one window, with the RefineModel input -> refined table.
The browser part is scripts/model_page_check.py (python playwright + chromium) against a dashboard on a small
synthetic project (a RefineModel of a perturbed fragment and a ModelValidate of it), run when both are found:
CELERIS_PLAYWRIGHT_PYTHON (a python with playwright, default: this one) and CELERIS_CHROMIUM (a chromium binary,
default: playwright's own). Without them only the static checks run.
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
SCRIPT = os.path.join(REPO, "scripts", "model_page_check.py")
SILENT = lambda *a, **k: None   # noqa: E731


def test_page_has_its_parts():
    """What the browser check and the keys rely on, and the input-model report's route."""
    js = open(os.path.join(WEB, "modelreport.js"), encoding="utf-8").read()
    for part in ('id="mrv3"', 'id="mrnum"', 'id="mobad"', 'id="mrres"', 'data-pane="check"', 'data-pane="display"', 'data-tab="${k}"',
                 "['check', 'To check'", 'id="mr-more"', "st._sel", "st._traceOf", "/api/project/modelinput",
                 "compare_input.json", "--ws-h"):
        assert part in js, part
    for key in ("']': () => step(1)", "'[': () => step(-1)", "n: () => walk(1)", "p: () => walk(-1)", "Escape"):
        assert key in js, key
    assert "modelreport_api" in open(os.path.join(REPO, "celeris", "webapp_routes.py"), encoding="utf-8").read()
    from celeris.modelreport_api import router
    assert any("/api/project/modelinput" in getattr(r, "path", "") for r in router(lambda: None).routes)


def _playwright():
    py = os.environ.get("CELERIS_PLAYWRIGHT_PYTHON") or sys.executable
    if not (py and os.path.exists(py)):
        return None
    ok = subprocess.run([py, "-c", "import playwright.sync_api"], capture_output=True).returncode == 0
    return py if ok else None


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_model_pages_in_a_browser(tmp_path):
    py = _playwright()
    if py is None:
        pytest.skip("needs python playwright (CELERIS_PLAYWRIGHT_PYTHON)")
    chromium = os.environ.get("CELERIS_CHROMIUM", "")
    if chromium and not os.path.exists(chromium):
        pytest.skip(f"no chromium at {chromium}")
    sys.path.insert(0, HERE)
    from test_modelrefine import _refined_job
    from celeris import jobs
    p, j, _ = _refined_job(tmp_path, 0.5)
    v = jobs.new_job(p, "ModelValidate", {"map": j.params["map"], "model_job": j.id}, dict())
    jobs.registry()["ModelValidate"].run(p, v, log=SILENT)
    p.set_status(v, "finished", p.summary_of(v))
    port = _free_port()
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="off",
               PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "dashboard.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", p.root,
                            "--workdir", str(tmp_path / "web")], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                urllib.request.urlopen(url + "/api/project", timeout=2).read()
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("the dashboard did not start: " + open(tmp_path / "dashboard.log", encoding="utf-8").read()[-2000:])
        cmd = [py, SCRIPT, "--url", url, "--jobs", p.job(j.id).name[:3], p.job(v.id).name[:3],
               "--sizes", "1920x1080", "390x844", "--shots", str(tmp_path / "screenshots")]
        if chromium:
            cmd += ["--chromium", chromium]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()

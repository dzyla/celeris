# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard keeps the page the user is on while jobs come and go: a job page, a New job form with typed values,
the Review picks workspace and the mask editor keep their DOM, values and zoom through the job list's polls when a job
is added behind them; a New job form left unqueued is a draft (listed in the Queue, reopened with its values, gone
once queued); the mask editor's Back leaves without saving. The browser part is scripts/dashboard_keep.py (python
playwright + chromium) against a dashboard on a small synthetic project, run here when both are found:
CELERIS_PLAYWRIGHT_PYTHON (a python with playwright, default: this one) and CELERIS_CHROMIUM (a chromium binary,
default: playwright's own). Without them only the static checks run.

    python tests/test_dashboard_keep.py ROOT     builds the synthetic project in ROOT (for running the script by hand)
"""
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WEB = os.path.join(REPO, "celeris", "web")
SCRIPT = os.path.join(REPO, "scripts", "dashboard_keep.py")


def build(root):
    """Import + MotionCtf (noise micrographs) + Pick (finished) + ReviewPicks (waiting) from test_reviewpicks, and an
    Import a map job of a blob with half maps (the mask editor's map). Returns {review, pick, map}: job names."""
    sys.path.insert(0, HERE)
    from test_reviewpicks import _project
    from celeris.jobs import new_job
    from celeris.maputil import write_mrc
    from celeris.scheduler import queue_job, run_job
    prj, mc, pk = _project_at(root, _project)
    rv = queue_job(prj, "ReviewPicks", {"picks": pk.id}, {})
    n = 48
    z, y, x = np.mgrid[:n, :n, :n].astype(np.float32) - n / 2
    blob = np.exp(-((x - 4) ** 2 + y ** 2 + (z / 1.6) ** 2) / 40) + 0.7 * np.exp(-((x + 9) ** 2 + (y - 5) ** 2 + z ** 2) / 25)
    rng = np.random.default_rng(1)
    src = os.path.join(root, "..", "dashkeep_maps")
    os.makedirs(src, exist_ok=True)
    paths = {}
    for k, noise in (("map", 0.0), ("half1", 0.05), ("half2", 0.05)):
        paths[k] = write_mrc(os.path.join(src, k + ".mrc"), (blob + noise * rng.standard_normal(blob.shape)).astype(np.float32), 4.0)
    mp = new_job(prj, "ImportMap", {}, dict(path=paths["map"], half1=paths["half1"], half2=paths["half2"]), "blob")
    run_job(prj, mp, log=lambda *a: None)
    return dict(review=rv.name, pick=pk.name, map=prj.job(mp.id).name)


def _project_at(root, make):
    class P:                                         # test_reviewpicks._project wants tmp_path / "prj"
        def __truediv__(self, name):
            return root
    return make(P(), n_mics=4)


def _playwright():
    py = os.environ.get("CELERIS_PLAYWRIGHT_PYTHON") or sys.executable
    if not (py and os.path.exists(py)):
        return None
    ok = subprocess.run([py, "-c", "import playwright.sync_api"], capture_output=True).returncode == 0
    return py if ok else None


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_pages_have_their_hooks():
    """What the browser check relies on: the poll redraws a page only for its own job, drafts are wired into the form
    and the queue, the mask editor has Back with its confirm and aborts its requests."""
    dash = open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()
    assert "function ownState(" in dash and "now !== before" in dash
    assert "JSON.stringify(jobs.map(j => j.status)) !== before" not in dash        # the old any-job-changed redraw
    assert "CelerisDrafts.attach(" in dash and "CelerisDrafts.done()" in dash and "CelerisDrafts.rows(" in dash
    html = open(os.path.join(WEB, "project.html"), encoding="utf-8").read()
    assert '<script src="/web/drafts.js"' in html
    me = open(os.path.join(WEB, "maskedit.js"), encoding="utf-8").read()
    assert 'id="me-x"' in me and "ac.abort()" in me and "Leave without saving" in me
    live = open(os.path.join(WEB, "live.js"), encoding="utf-8").read()
    assert "function liveHtml(" in live


def test_drafts_script_served(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.get("/web/drafts.js")
    assert r.status_code == 200 and "CelerisDrafts" in r.text


def test_pages_kept_in_a_browser(tmp_path):
    py = _playwright()
    if py is None:
        pytest.skip("needs python playwright (CELERIS_PLAYWRIGHT_PYTHON)")
    chromium = os.environ.get("CELERIS_CHROMIUM", "")
    if chromium and not os.path.exists(chromium):
        pytest.skip(f"no chromium at {chromium}")
    root = str(tmp_path / "prj")
    names = build(root)
    port = _free_port()
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="off",
               PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "dashboard.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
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
        cmd = [py, SCRIPT, "--url", url, "--review", names["review"], "--pick", names["pick"], "--map", names["map"]]
        if chromium:
            cmd += ["--chromium", chromium]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = sys.argv[1]
    if os.path.exists(out):
        shutil.rmtree(out)
    print(build(out))

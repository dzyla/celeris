# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Regression tests of the web / API / MCP review (dashboard handlers, api.py, mcp_server.py, the pages' scripts).

    pytest -q tests/test_review_web.py
"""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

import fidelity_project as fp

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris", "web")
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def _node(script: str) -> str:
    r = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60, cwd=WEB, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.fixture
def mcp_project(tmp_path, monkeypatch):
    """The synthetic project open in the MCP server, its jobs made and not run."""
    pytest.importorskip("mcp")
    from celeris import mcp_server as ms
    d = fp.build(tmp_path / "p")
    monkeypatch.setattr(ms, "_project", d["prj"])
    monkeypatch.setattr(ms, "_background", lambda prj, jobs, movie_ids=None: jobs[-1].name)
    return ms, d


def test_mcp_extract_takes_the_pick_jobs_contrast(mcp_project):
    """extract_particles had dark=True as its own default: the particles of a Pick made with dark False (negative
    stain: protein lighter than the background) were inverted, and nothing downstream checks a project's stacks."""
    ms, d = mcp_project
    prj = d["prj"]
    pk = prj.job(json.loads(ms.pick_particles(str(d["mc"].id), 100.0, dark=False))["jobs"][0])
    assert pk.params["dark"] is False
    ex = prj.job(json.loads(ms.extract_particles(str(pk.id), 130.0))["job"])
    assert ex.params["dark"] is False                       # as the Pick job found them
    ex = prj.job(json.loads(ms.extract_particles(str(pk.id), 130.0, dark=True))["job"])
    assert ex.params["dark"] is True                        # a given value is kept


def test_session_select_refuses_class_numbers_outside_the_result():
    """Session.select (MCP select_good, /api/select) took 0-based or negative numbers as indices from the end:
    [0, 2] of 6 classes marked classes 2 and 6 good, with no error."""
    from types import SimpleNamespace

    from celeris.session import Session
    s = Session.__new__(Session)
    r = SimpleNamespace(images=np.zeros((6, 4, 4), np.float32), good=None)
    s.results = {"a": r}
    s._gallery = s._save = lambda r: None
    s.summary = lambda name: {}
    for bad in ([0, 2], [-1], [7]):
        with pytest.raises(ValueError, match="classes 1 to 6"):
            s.select("a", bad)
        assert r.good is None                               # nothing changed
    s.select("a", [1, 6])
    assert r.good.tolist() == [True, False, False, False, False, True]


def test_a_rebuilt_catalog_keeps_the_order_of_a_jobs_inputs(tmp_path):
    """catalogdb.rebuild (and repair's rows made from job folders) sorted every job's inputs: a job made on [3, 1]
    came back as [1, 3], so inputs[0] - the map a Sharpen row's symmetry is read from, the first job of its lineage -
    named another job."""
    from celeris import catalogdb
    from celeris.project import Project
    root = str(tmp_path / "p")
    prj = Project(root)
    a = prj.new_job("ImportMap", {}, [], "a")
    b = prj.new_job("ImportMap", {}, [], "b")
    c = prj.new_job("MaskCreate", {}, [b], "m")
    d = prj.new_job("Sharpen", {}, [c, a], "d")
    for j in (a, b, c, d):
        prj.set_status(j, "finished", {})
    before = (Project(root).job(d.id).inputs, Project(root).lineage(d.id))
    assert before[0] == [c.id, a.id]
    catalogdb.rebuild(root, log=lambda *x: None, wait_s=5, force=True)
    assert (Project(root).job(d.id).inputs, Project(root).lineage(d.id)) == before


@pytest.mark.parametrize("page", ["review.js", "picker.js", "filamentpick.js"])
def test_a_failed_save_keeps_the_page_on_its_micrograph(page):
    """Stepping to another micrograph saves the shown one first. When that save failed (a 503 while the dashboard
    restarts, a taken-over lease, a dropped link) open() went on: the edit existed nowhere any more, and the next
    save - of the new micrograph, unchanged - made the status read "saved". Checked in a browser on the real page
    (the review's confirm_review_lost_edit.py); here the guard itself, which needs no browser."""
    import re
    with open(os.path.join(WEB, page), encoding="utf-8") as fh:
        src = fh.read()
    m = re.search(r"const open = async \([^)]*\) => \{|const open = async \w+ => \{", src)
    body = src[m.end():m.end() + 400]
    # (picker.js: save() answers whether everything is saved - its saves go through one queue)
    assert re.search(r"await save\(\);\s*if \(dirty\) return;|if \(!\(await save\(\)\)\) return;", body), \
        f"{page}: open() goes on after a failed save"


@node
def test_limits_that_could_not_be_read_are_not_saved_over():
    """miclimits.js took any failed read of the saved limits (a 5xx, a dropped link) for "an older server", showed
    Curate's defaults as loaded, and the next change posted all of them with only the new hand choices - the server
    replaces every column and the whole hand map, so the saved limits and hand verdicts were gone."""
    out = json.loads(_node(r"""
      const posts = []; let fail = true;
      global.api = async (url, body) => { if (body === undefined) { if (fail) throw new Error('Service Unavailable'); return {limits: {ctf_fit_a: [null, 4.5]}, hand: {m2: false}}; }
                                          posts.push(body); return {updated: 1, job: 'j'}; };
      global.esc = s => String(s); global.window = {};
      const core = require('./miclimits.js');
      const rows = [{stem: 'm1', ctf_fit_a: 5}, {stem: 'm2', ctf_fit_a: 6}];
      const mk = () => core.attach({job: 'j', rows: () => rows, bar: null, sel: null, redraw() {}, open() {}, canReview: () => true});
      (async () => {
        const a = mk(); await a.load(); a.st.hand.m1 = true; a.changed(); await a.flush();
        const failed = posts.length;
        fail = false;
        const b = mk(); await b.load(); b.st.hand.m1 = true; b.changed(); await b.flush();
        console.log(JSON.stringify({failed, ok: posts.length, hand: posts[0] && posts[0].hand}));
      })();
    """))
    assert out["failed"] == 0                               # nothing sent over limits that were never read
    assert out["ok"] == 1 and out["hand"] == {"m2": False, "m1": True}      # a read state is saved as before


def test_template_match_apply_keeps_a_limit_the_user_did_not_touch():
    """tm.js's P(ice) slider starts at 0 ("off"), never at the job's own limit, and Apply sent min_ice = the slider
    whenever "Show regions" was ticked: looking at the region map and applying a new z threshold sent min_ice 0,
    which pickthreshold.set_threshold takes as "no limit" (absent = keep) - a limit of 0.30 set before was removed.
    As the Pick panel (dash.js): the limit is sent only once its slider was moved."""
    import re
    with open(os.path.join(WEB, "tm.js"), encoding="utf-8") as fh:
        src = fh.read()
    sent = re.findall(r"min_ice:\s*([^,}]+)[,}]", src)
    assert sent and all("rg.moved" in s for s in sent), sent
    assert re.search(r"#rgmin'\)\.oninput = e => \{ rg\.moved = true;", src)


@node
def test_a_job_card_escapes_the_symmetry_it_shows():
    """dash.js jobCard (the input cards of every job page and form) put the summary's `sym` into innerHTML as it
    was. A front end only stores a checked point group there, but a summary.json is a file of the project: opening
    a project folder made elsewhere ran its markup in the dashboard's page (seen in Chromium: an <img onerror> in
    `sym` ran on every job page of the test project)."""
    out = _node(r"""
      const fs = require('fs'), src = fs.readFileSync('dash.js', 'utf8');
      const a = src.indexOf('function jobCard('), b = src.indexOf('\n}\n', a);
      const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
      const jobs = [], icon = () => '', tname = t => t, jobTypeName = t => t, snapUrl = () => '';
      const jobCard = eval('(' + src.slice(a, b + 2) + ')');
      console.log(jobCard({id: 3, name: '003_x', type: 'Refine3D', sym: '<img src=x onerror=alert(1)>', box: 64, apix: 1, holds: []}));
    """)
    assert "<img src=x" not in out and "&lt;img src=x onerror=alert(1)&gt;" in out


def test_last_edit_beacons_name_their_project():
    """A page's last edit, sent as it goes away (sendBeacon), carries no X-Celeris-Project header: without ?project=
    the dashboard takes the most recently opened project. picker.js sent its beacon bare: with two tabs on two
    projects a ManualPick tab's last picks went to the other project (a job of the same name there got them)."""
    import re
    for page in ("picker.js", "review.js", "filamentpick.js"):
        with open(os.path.join(WEB, page), encoding="utf-8") as fh:
            calls = re.findall(r"sendBeacon\(([^,]+),", fh.read())
        assert calls and all(c.startswith("wp(") for c in calls), (page, calls)


def test_mcp_new_job_takes_the_movie_job_types(mcp_project, monkeypatch):
    """new_job accepted Pick / Extract / MotionCtf ... (the movie registry), made the job, then looked its type up in
    the particle jobs' registry only: KeyError('Pick'), and the job stayed "running" under the server's live pid."""
    ms, d = mcp_project
    prj = d["prj"]
    ran = []
    monkeypatch.setattr(ms, "_background_job", lambda job, fn, prj: ran.append(job.name))
    out = json.loads(ms.new_job("Pick", {"micrographs": str(d["mc"].id)}, {"diameter_a": 100.0}))
    assert prj.job(out["job"]).type == "Pick" and ran == [out["job"]]         # made, and handed to the runner


def test_the_live_pages_threshold_change_respects_another_users_lease(tmp_path):
    """POST /api/project/session/pickthreshold has the edit lease "threshold" in access.ROUTES, but its body names
    no job (the handler finds the Live pick stage's job), so the middleware never looked: while one user held the
    threshold lease of the Pick job, another changed that job's threshold from the Live page."""
    from fastapi.testclient import TestClient

    from celeris import livesession as ls
    from celeris import users, webapp
    from celeris.project import Project
    pw = dict(Ana="ana-secret-1", Ben="ben-secret-1")
    root = str(tmp_path / "p")
    prj = Project(root)
    for n, w in pw.items():
        users.add_user(prj, n, w)
    imp = prj.new_job("Import", {}, [], "i")
    prj.set_status(imp, "finished", {})
    mc = prj.new_job("MotionCtf", {}, [imp], "m")
    prj.set_status(mc, "finished", {})
    pk = prj.new_job("Pick", dict(micrographs=mc.id, threshold=0.2, diameter_a=100.0), [mc], "p")
    prj.set_status(pk, "finished", {})
    d = ls.load(prj)
    d["stages"]["pick"]["job"] = pk.id
    ls.save(prj, d)
    app = webapp.create(str(tmp_path / "wd"), root)
    try:
        def client(name):
            c = TestClient(app, raise_server_exceptions=False)
            c.headers["X-Celeris-Project"] = root
            assert c.post("/login", data=dict(user=name, password=pw[name], next="/project"),
                          follow_redirects=False).status_code == 303
            return c
        ana, ben = client("Ana"), client("Ben")
        assert ana.post("/api/project/lease", json=dict(kind="threshold", job=pk.id, op="take")).status_code == 200
        assert ben.post("/api/project/pickthreshold", json=dict(job=pk.id, threshold=0.9)).status_code == 423
        r = ben.post("/api/project/session/pickthreshold", json=dict(threshold=0.9))
        assert r.status_code == 423, r.text
        assert Project(root).job(pk.id).params.get("threshold") == 0.2
    finally:
        webapp.stop_background()


def test_a_request_without_its_job_is_not_a_server_error(tmp_path):
    """Project.job(None) raised a TypeError (re.match on None), so every handler given a body without `job` (about
    60 routes: reviewpicks/edit, manualpick/picks, modelzone/op, pickthreshold ...) answered 500 instead of the 404
    "no job" the dashboard gives for an unknown job."""
    from fastapi.testclient import TestClient

    from celeris import webapp
    d = fp.build(tmp_path / "p")
    for ref in (None, ["1"], True, 1.5):
        with pytest.raises(KeyError, match="no job"):
            d["prj"].job(ref)
    app = webapp.create(str(tmp_path / "wd"), d["prj"].root)
    try:
        c = TestClient(app, raise_server_exceptions=False)
        c.headers["X-Celeris-Project"] = d["prj"].root
        for path in ("/api/project/reviewpicks/edit", "/api/project/pickthreshold", "/api/project/stop"):
            assert c.post(path, json={}).status_code in (400, 404), path
    finally:
        webapp.stop_background()


def test_mcp_job_status_reads_background_runs_from_their_own_project(tmp_path, monkeypatch):
    """job_status looked the job numbers of every background run up in the open project: after project_open of a
    second project a run of the first was reported with the second's job of that number (its status and error), and
    with a project that has no such number every later job_status raised KeyError."""
    pytest.importorskip("mcp")
    import time

    from celeris import mcp_server as ms
    from celeris.project import Project
    a, b = fp.build(tmp_path / "a"), fp.build(tmp_path / "b")
    b["prj"].set_status(b["mask"], "failed", dict(error="B's own failure"))
    monkeypatch.setattr(ms, "_bg", {})
    monkeypatch.setattr(ms, "_project", a["prj"])
    ms._background_job(a["mask"], lambda: "done", a["prj"])
    ms._bg[ms._bg_key(a["prj"], a["mask"].name)]["thread"].join(10)
    assert json.loads(ms.job_status())[a["mask"].name]["jobs"][a["mask"].name]["status"] == "finished"
    monkeypatch.setattr(ms, "_project", b["prj"])
    out = json.loads(ms.job_status())                       # (no run of this project: the project's summary)
    assert not any(isinstance(v, dict) and "movies_done" in v for v in (out.values() if isinstance(out, dict) else out))
    monkeypatch.setattr(ms, "_project", Project(str(tmp_path / "c")))
    ms.job_status()                                         # (raised KeyError 'no job 9')

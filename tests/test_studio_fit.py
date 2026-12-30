# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fitting a model into a map from the Studio (celeris/studio_fit.py, web/studiofit.js; docs/studio.md "Fitting a
model into a map"):

    - the page's transforms: a turn about a point and a shift composed with a model object's transform, back to axis
      and angle; the commands move #N / turn #N / move #N reset / fitmap parse as documented and refuse the rest;
    - the local fit equals the Fit model job's (search local) from the same start: the same engine, the same reading
      of the map and the model - to 1e-3 A on every atom; the object's new transform places the model at the truth;
    - a Fit model job's placements as the object's transforms: placement 1 is the job's own transform.json matrix;
    - the routes: a fit in its worker process (started, polled to the end, its transform), cancelled; a global fit
      queues a Fit model job with the Studio's settings.

    CELERIS_DEVICE=cpu pytest -q tests/test_studio_fit.py
"""
import json
import os
import shutil
import subprocess
import time

import numpy as np
import pytest

from celeris import modelval as mv
from celeris import studio_fit as sf
from test_modelfit import APIX, N, _map, _rot, _small, globule

WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")


def node(js: str) -> dict:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, cwd=os.path.abspath(WEB), timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_transforms_and_commands_in_node():
    r = node("""
      const F = require('./studiofit.js'), C = require('./studiocmd.js');
      F.register(C);
      const out = {};
      // a turn of 90 degrees about z through (10, 0, 0), then a shift (0, 0, 5), after the identity
      const Q = F.rotAxis([0, 0, 1], 90), T = F.compose(null, Q, [10, 0, 0], [0, 0, 5]);
      const at = (T, p) => [0, 1, 2].map(i => T[4 * i] * p[0] + T[4 * i + 1] * p[1] + T[4 * i + 2] * p[2] + T[4 * i + 3]);
      out.p = at(T, [11, 0, 0]);                         // (1 A along x from the centre -> 1 A along y, then up 5)
      out.aa = F.axisAngle(Q);
      out.again = at(F.compose(T, F.rotAxis([0, 0, 1], -90), [10, 0, 5], [0, 0, -5]), [11, 0, 0]);
      let sp = {objects: [{type: 'model'}, {type: 'map'}], reps: [], graphics: {}};
      const ctx = {spec: () => JSON.parse(JSON.stringify(sp)), objects: () => sp.objects.map(o => ({type: o.type})),
        change: async fn => { const n = JSON.parse(JSON.stringify(sp)); const m = fn(n); sp = n; return m; }, objectCentre: () => [1, 2, 3]};
      const run = async l => { try { return await C.run(l, ctx); } catch (e) { return 'ERROR ' + e.message; } };
      (async () => {
        out.m1 = await run('move #1 by 1,2,3'); out.t1 = sp.objects[0].transform;
        out.m2 = await run('turn #1 z 90'); out.t2 = sp.objects[0].transform;
        out.m3 = await run('turn #1 axis 0,0,1 angle -90 center 1,2,3'); out.t3 = sp.objects[0].transform;
        out.m4 = await run('move #1 reset'); out.t4 = sp.objects[0].transform || null;
        out.bad = [await run('move #2 by 1,2,3'), await run('turn #1 axis 0,0,1'), await run('move #1 by 1,2'), await run('turn #1 q 4'),
                   await run('move #1')];
        out.view = await run('move x 3');                 // (the view's move: not this module's - no view here)
        const H = C.lib;
        out.f1 = F.fitmapArgs(['#1', 'in', '#2', 'resolution', '4'], ctx, H);
        out.f2 = F.fitmapArgs(['#1', 'in', '#2', 'global', 'sym', 'd2'], ctx, H);
        out.f3 = F.fitmapArgs(['#1', 'in', '#2', 'global', 'job', '12', 'pick', '3'], ctx, H);
        out.fbad = [];
        for (const a of [['#2', 'in', '#1'], ['#1', 'in', '#1'], ['#1', 'in', '#2', 'local', 'global'], ['#1', 'in', '#2', 'sym', 'X9'], ['#1', 'in', '#2', 'job', '3']])
          try { F.fitmapArgs(a, ctx, H); out.fbad.push('ok'); } catch (e) { out.fbad.push('refused'); }
        out.help = [C.help('fitmap'), C.help('turn'), C.help('mousemode')];
        console.log(JSON.stringify(out));
      })();""")
    assert np.allclose(r["p"], [10, 1, 5], atol=1e-5) and np.allclose(r["aa"][0], [0, 0, 1]) and abs(r["aa"][1] - 90) < 1e-6
    assert np.allclose(r["again"], [11, 0, 0], atol=1e-5)
    assert r["t1"] == [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3]
    # (about the drawn atoms' centre (1, 2, 3) - where the move put the file's origin: it stays)
    t2 = np.array(r["t2"]).reshape(3, 4)
    assert np.allclose(t2[:, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6) and np.allclose(t2[:, 3], [1, 2, 3], atol=1e-5)
    assert np.allclose(t2[:, :3] @ [1, 0, 0] + t2[:, 3], [1, 3, 3], atol=1e-5)
    assert np.allclose(np.array(r["t3"]).reshape(3, 4)[:, :3], np.eye(3), atol=1e-6) and r["t4"] is None
    assert all(x.startswith("ERROR") for x in r["bad"]), r["bad"]
    assert r["view"].startswith("ERROR") and "not available" in r["view"]
    assert r["f1"]["k"] == 0 and r["f1"]["m"] == 1 and r["f1"]["res"] == 4 and not r["f1"]["global"]
    assert r["f2"]["global"] and r["f2"]["symmetric"] and r["f2"]["sym"] == "D2"
    assert r["f3"]["job"] == 12 and r["f3"]["pick"] == 3 and r["f3"]["global"]
    assert r["fbad"] == ["refused"] * 5
    assert "fitmap #M in #V" in r["help"][0] and "turn #N axis" in r["help"][1] and "mousemode move" in r["help"][2]


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """A globule placed in a 4 A map (the truth); its file in the project; a start 5 deg / 2.5 A off as a transform."""
    from celeris.maputil import write_mrc
    from celeris.project import Project
    d = tmp_path_factory.mktemp("fit")
    prj = Project(str(d / "p"))
    for sub in ("models", "uploads"):
        os.makedirs(os.path.join(prj.root, sub), exist_ok=True)
    m = globule()
    Rt = _rot(3)
    c = m.xyz.mean(0)
    truth = mv.moved(m, Rt, (N // 2) * APIX + np.array([4.1, -3.3, 2.7]) - Rt @ c)
    mv.write_pdb(os.path.join(prj.root, "models", "g.pdb"), truth)
    write_mrc(os.path.join(prj.root, "uploads", "g.mrc"), _map(truth, N, APIX), APIX, origin_a=[0.0, 0.0, 0.0])
    R = _small(5.0)
    ct = truth.xyz.mean(0)
    t = ct - R @ ct + np.array([1.5, -1.8, 1.0])
    T = np.hstack([R, t[:, None]]).ravel().tolist()
    return dict(prj=prj, truth=truth, T=T)


def test_local_fit_equals_the_job(case):
    from celeris import jobs
    from celeris.studio_align import moved
    prj, truth, T = case["prj"], case["truth"], case["T"]
    r = sf.local_fit(os.path.join(prj.root, "models", "g.pdb"), T, os.path.join(prj.root, "uploads", "g.mrc"), 4.0, None,
                     log=lambda *a: None)
    # the object's new transform puts the file's atoms (the truth) back where they belong
    M = np.array(r["transform"]).reshape(3, 4)
    x = truth.xyz @ M[:, :3].T + M[:, 3]
    assert np.sqrt(((x - truth.xyz) ** 2).sum(1).mean()) < 0.3, r
    assert 4.5 < r["rotation_deg"] < 5.5 and r["shift_a"] > 1.0 and r["cc"] > 0.5
    # the Fit model job (search local) on the same start: the same move of every atom
    start = moved(mv.read_model(os.path.join(prj.root, "models", "g.pdb")), T)
    mv.write_pdb(os.path.join(prj.root, "uploads", "start.pdb"), start)
    j = jobs.new_job(prj, "FitModel", {}, dict(model="uploads/start.pdb", map_path="uploads/g.mrc", search="local", copies="1",
                                               resolution_a=4.0, validate=False, q_scores=False))
    jobs.registry()["FitModel"].run(prj, j, log=lambda *a: None)
    with open(j.find("transform.json"), encoding="utf-8") as fh:
        Mj = np.array(json.load(fh)["matrix"])
    xs = start.xyz @ np.array(r["R"]).T + np.array(r["d"])
    xj = start.xyz @ Mj[:, :3].T + Mj[:, 3]
    assert np.abs(xs - xj).max() < 1e-3, np.abs(xs - xj).max()
    # placement 1 of the job's solutions as the object's transform (the object's file: start.pdb) = the job's matrix
    cands = sf.candidates(prj, j.id, "uploads/start.pdb", dict(apix=APIX, origin=[0, 0, 0]))
    assert cands["status"] == "finished" and cands["solutions"]
    Tc = np.array(cands["solutions"][0]["transform"]).reshape(3, 4)
    assert np.abs((start.xyz @ Tc[:, :3].T + Tc[:, 3]) - xj).max() < 2e-3
    with pytest.raises(ValueError, match="another model"):                # (the job fitted start.pdb, not g.pdb)
        sf.candidates(prj, j.id, "models/g.pdb")
    tr = np.array(cands["solutions"][0]["trace"]).reshape(-1, 3)
    ca = np.asarray(start.name).astype(str) == "CA"
    assert np.allclose(tr, (start.xyz[ca] @ Tc[:, :3].T + Tc[:, 3]) / APIX, atol=0.01)


def test_routes_worker_and_queue(case, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from celeris import webapp
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")          # (the worker takes a GPU when there is one; else the CPU)
    prj = case["prj"]
    app = webapp.create(str(prj.root) + "_web", project_dir=prj.root)
    c = TestClient(app)
    r = c.post("/api/project/studio/fit", json=dict(model="models/g.pdb", map="uploads/g.mrc", transform=case["T"], resolution=4,
                                                    level=0.1))
    assert r.status_code == 200, r.text
    rid, t0, st = r.json()["id"], time.time(), None
    while time.time() - t0 < 900:
        st = c.get("/api/project/studio/fit/status", params=dict(id=rid)).json()
        if st["state"] not in ("starting", "running"):
            break
        time.sleep(0.5)
    assert st["state"] == "done", st
    M = np.array(st["result"]["transform"]).reshape(3, 4)
    x = case["truth"].xyz @ M[:, :3].T + M[:, 3]
    assert np.sqrt(((x - case["truth"].xyz) ** 2).sum(1).mean()) < 0.3 and 0 <= st["result"]["inside"] <= 1
    assert any("@stage" in x or "[fit]" in x for x in st["log"])
    # cancelled at once: the worker ended, nothing applied
    r = c.post("/api/project/studio/fit", json=dict(model="models/g.pdb", map="uploads/g.mrc", transform=case["T"], device="cpu"))
    st = c.post("/api/project/studio/fit/cancel", json=dict(id=r.json()["id"])).json()
    assert st["state"] == "cancelled" and st["result"] is None
    # refusals: no such files, a bad transform
    for b in (dict(model="models/none.pdb", map="uploads/g.mrc"), dict(model="models/g.pdb", map="models/g.pdb"),
              dict(model="models/g.pdb", map="uploads/g.mrc", transform=[2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0])):
        assert c.post("/api/project/studio/fit", json=b).status_code == 400
    assert c.get("/api/project/studio/fit/status", params=dict(id="nope")).status_code == 404
    # global: a Fit model job queued with the Studio's settings (not run here)
    r = c.post("/api/project/studio/fit/global", json=dict(model="models/g.pdb", map="uploads/g.mrc", resolution=4))
    assert r.status_code == 200, r.text
    j = prj.job(r.json()["id"])
    assert j.type == "FitModel" and j.status == "queued"
    p = j.params
    assert p["model"] == "models/g.pdb" and p["map_path"] == "uploads/g.mrc" and p["search"] == "global" and p["validate"] is False
    q = c.post("/api/project/studio/fit/candidates", json=dict(job=j.id, model="models/g.pdb")).json()
    assert q["status"] == "queued" and q["solutions"] == []
    assert c.post("/api/project/studio/fit/global", json=dict(model="models/g.pdb", map="uploads/g.mrc", symmetric=True)).status_code == 400


def test_move_and_fit_in_a_browser(case, monkeypatch):
    """In the page: mousemode move #2, a drag turns the model (live, then one turn #2 ... command and its transform),
    Shift-drag shifts it (move #2 by ...), Esc ends the mode; Fit brings it back (fitmap #2 in #1: the worker, its
    numbers in the panel, the model at the truth); undo puts it where the moves left it."""
    pytest.importorskip("playwright.sync_api")
    import socket
    import threading
    import uvicorn
    from playwright.sync_api import sync_playwright
    from urllib.parse import quote
    from celeris import viewspec, webapp
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")          # (this test's own worker may take the GPU without the ledger)
    prj = case["prj"]
    app = webapp.create(str(prj.root) + "_web2", project_dir=prj.root)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    threading.Thread(target=srv.run, kwargs=dict(sockets=[sock]), daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    idle = ("() => window.celerisStudio && window.celerisStudio.drawn > 0 && !window.celerisStudio.busy"
            " && window.celerisStudio.scene.viewer && window.celerisStudio.scene.viewer.head")
    cmd = "async (l) => { try { return await window.celerisStudio.command(l); } catch (e) { return 'ERROR ' + e.message; } }"
    tr = "() => window.celerisStudio.spec().objects[1].transform || null"
    log = "() => [...document.querySelectorAll('#cmdlog > *')].map(e => e.textContent)"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
            pg = b.new_page(viewport={"width": 1100, "height": 720})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/studio?project={quote(prj.root)}")
            pg.wait_for_function("() => window.celerisStudio")
            pg.evaluate("async (s) => { await window.celerisStudio.apply(s); }",
                        {"version": viewspec.SPEC_VERSION, "render_mode": "studio", "objects": [
                            {"map": {"path": "uploads/g.mrc"}, "size": 96, "surface": "mesh"}, {"model": {"path": "models/g.pdb"}}]})
            pg.wait_for_function(idle, timeout=120000)
            assert pg.evaluate(cmd, "mousemode move #2").startswith("mouse: moves #2")
            box = pg.locator("#vp canvas").first.bounding_box()
            cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

            def drag(dx, dy, shift=False):
                if shift:
                    pg.keyboard.down("Shift")
                pg.mouse.move(cx, cy)
                pg.mouse.down()
                for k in range(1, 6):
                    pg.mouse.move(cx + dx * k / 5, cy + dy * k / 5)
                pg.mouse.up()
                if shift:
                    pg.keyboard.up("Shift")
                pg.wait_for_function(idle, timeout=120000)
            cam0 = pg.evaluate("() => JSON.stringify(window.celerisStudio.scene.viewer.camera().rot)")
            drag(24, 0)
            t1 = pg.evaluate(tr)
            assert t1 and abs(t1[0] - 1) > 1e-3, t1                       # (turned: the rotation part moved)
            assert pg.evaluate("() => JSON.stringify(window.celerisStudio.scene.viewer.camera().rot)") == cam0   # (the view did not)
            assert any(x.startswith("› turn #2 axis") for x in pg.evaluate(log))
            drag(0, -20, shift=True)
            t2 = pg.evaluate(tr)
            rot = [0, 1, 2, 4, 5, 6, 8, 9, 10]
            assert [t2[i] for i in rot] == [t1[i] for i in rot] and [t2[i] for i in (3, 7, 11)] != [t1[i] for i in (3, 7, 11)], (t1, t2)
            assert any(x.startswith("› move #2 by") for x in pg.evaluate(log))
            pg.keyboard.press("Escape")
            pg.wait_for_function("() => !window.CelerisStudioFit.mode")
            msg = pg.evaluate(cmd, "fitmap #2 in #1 resolution 4")
            assert "fitted in #1" in msg, msg
            pg.wait_for_function(idle, timeout=120000)
            M = np.array(pg.evaluate(tr)).reshape(3, 4)
            x = case["truth"].xyz @ M[:, :3].T + M[:, 3]
            assert np.sqrt(((x - case["truth"].xyz) ** 2).sum(1).mean()) < 0.5, msg
            # the drawn atoms are where the scene's transform puts them (the server's trace), after the fit and its undo
            drawn = ("() => { const S = window.celerisStudio.scene, a = S.trace.xyz, b = S.resolved.trace.xyz; let m = 0;"
                     " for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; }")
            assert pg.evaluate(drawn) < 0.01
            pg.click('#objs li[data-i="1"]')
            pg.wait_for_selector("#fitgrp .fitkv")
            assert "Correlation" in pg.inner_text("#fitgrp")
            pg.evaluate(cmd, "undo")
            pg.wait_for_function(idle)
            assert pg.evaluate(tr) == t2 and pg.evaluate(drawn) < 0.01
            # a typed move moves the drawn atoms too
            pg.evaluate(cmd, "turn #2 z 30")
            pg.wait_for_function(idle)
            assert pg.evaluate(drawn) < 0.01
            assert not errs, errs
            b.close()
    finally:
        srv.should_exit = True


# ---------------------------------------------------------------------------------------------- the worker's life
STAND_IN = """
import sys, time
from celeris import studio_fit as sf
def slow(model, transform, map_full, resolution=0.0, level=None, log=print):
    log("@stage fitting (stand-in)")
    t = time.time()
    while time.time() - t < {wait}:
        time.sleep(0.05)
    return dict(transform=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], cc=0.5)
sf.local_fit = slow
sys.exit(sf._main(sys.argv[1:]))
"""


def _stand_in(tmp_path, wait: float) -> list:
    """A worker command whose fit is a stand-in that takes `wait` seconds (the real worker's code around it)."""
    import sys
    p = tmp_path / f"stand_in_{int(wait * 10)}.py"
    p.write_text(STAND_IN.format(wait=float(wait)))
    return [sys.executable, str(p)]


def _start(tmp_path, wait, grace=30.0):
    cache = str(tmp_path / "cache")
    r = sf.Run.start(os.path.join(cache, "fits"), dict(model="m.pdb", map="v.mrc", device="cpu", grace_s=grace),
                     _stand_in(tmp_path, wait))
    sf._runs[r.id] = r
    return r, cache


def _until(fn, timeout=120.0, every=0.2):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = fn()
        if v:
            return v
        time.sleep(every)
    return None


@pytest.mark.skipif(os.name == "nt", reason="the worker's signals and pid checks are tested on POSIX")
def test_a_fit_no_page_asks_about_ends_itself(tmp_path, monkeypatch):
    """A dropped poll: a fit whose page stops asking ends itself after the grace time (not after its 60 s fit), with
    the reason as its result; one that is asked about keeps going to its result."""
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    r, cache = _start(tmp_path, wait=60, grace=3)
    assert _until(lambda: sf.run_status(r.id, cache)["state"] == "running", timeout=120)
    t0 = time.time()                                              # (the page goes away: no more polls)
    assert r.p.wait(timeout=60) is not None
    assert time.time() - t0 < 30
    st = _until(lambda: (lambda s: s if s["state"] in sf.FINAL else None)(r.status(touch=False)), timeout=10)
    assert st["state"] == "failed" and "no page asked" in st["result"]["error"] and st["result"]["stopped"]
    assert sf.run_status(r.id, cache)["state"] == "failed"         # (asked again - after a restart too: the same end)
    sf._sweep(os.path.join(cache, "fits"), older_s=0)
    assert not os.listdir(os.path.join(cache, "fits"))            # (an ended run's files: swept)
    r2, cache2 = _start(tmp_path, wait=6, grace=3)
    st = _until(lambda: (lambda s: s if s["state"] in sf.FINAL else None)(sf.run_status(r2.id, cache2)), timeout=120, every=0.5)
    assert st["state"] == "done" and st["result"]["cc"] == 0.5, st


@pytest.mark.skipif(os.name == "nt", reason="the worker's signals and pid checks are tested on POSIX")
def test_a_fit_survives_a_dashboard_restart(tmp_path, monkeypatch):
    """The dashboard forgets its runs (a restart): a running fit is taken over from its files (state, stage, then its
    result); one that ended meanwhile gives its result; a cancel reaches a taken-over worker; an unknown id is a
    KeyError (404)."""
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    r, cache = _start(tmp_path, wait=8)
    assert _until(lambda: sf.run_status(r.id, cache)["state"] == "running", timeout=120)
    sf._runs.clear()                                              # (the dashboard started again)
    st = sf.run_status(r.id, cache)
    assert st["state"] == "running" and "stand-in" in st["stage"] and sf._runs[r.id] is not r
    st = _until(lambda: (lambda s: s if s["state"] in sf.FINAL else None)(sf.run_status(r.id, cache)), timeout=120, every=0.5)
    assert st["state"] == "done" and st["result"]["cc"] == 0.5
    r, cache = _start(tmp_path, wait=1)                           # (it ended while no dashboard was there)
    r.p.wait(timeout=120)
    sf._runs.clear()
    st = _until(lambda: (lambda s: s if s["state"] in sf.FINAL else None)(sf.run_status(r.id, cache)), timeout=30)
    assert st["state"] == "done" and st["result"]["cc"] == 0.5
    r, cache = _start(tmp_path, wait=60)
    assert _until(lambda: sf.run_status(r.id, cache)["state"] == "running", timeout=120)
    sf._runs.clear()
    st = sf.cancel(r.id, cache)
    assert st["state"] == "cancelled" and st["result"] is None
    assert r.p.wait(timeout=30) is not None
    r, cache = _start(tmp_path, wait=60)                          # (a record whose heartbeat is long stale: ended)
    assert _until(lambda: sf.run_status(r.id, cache)["state"] == "running", timeout=120)
    sf._runs.clear()
    old = time.time() - 3600
    os.utime(sf._paths(os.path.join(cache, "fits"), r.id)["seen"], (old, old))
    a = sf.Run.adopt(os.path.join(cache, "fits"), r.id)
    assert a.gone and not a._running()
    assert r.p.wait(timeout=30) is not None                       # (and the worker did end itself: its heartbeat)
    with pytest.raises(KeyError):
        sf.run_status("0123456789ab", cache)
    with pytest.raises(KeyError):
        sf.run_status("../../x", cache)


def test_the_page_asks_again_while_the_dashboard_restarts():
    """studiofit.js: a status request that fails (the dashboard restarting) is asked again, and the fit's result still
    moves the model; a fit the server does not know ends the command at once."""
    r = node("""
      const F = require('./studiofit.js'), C = require('./studiocmd.js');
      F.register(C);
      let sp = {objects: [{type: 'model', source: {path: 'm.pdb'}}, {type: 'map', source: {path: 'v.mrc'}}], reps: [], graphics: {}};
      let fails = 0, mode = 'restart', polls = 0;
      const T = [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3];
      const page = {spec: () => sp, resolved: () => ({objects: [{path: 'm.pdb'}, {path: 'v.mrc'}]}), levelOf: () => null,
        change: async fn => { const n = JSON.parse(JSON.stringify(sp)); const m = fn(n); sp = n; return m; },
        api: async (path, body) => {
          if (path.endsWith('/studio/fit')) return {id: 'abcdef012345', state: 'starting'};
          polls++;
          if (mode === 'gone') throw new Error("'no fit abcdef012345: it ended and its result was already read'");
          if (fails < 2) { fails++; throw new TypeError('Failed to fetch'); }
          return {state: 'done', stage: '', seconds: 1, result: {transform: T, cc: 0.9, mean_value: 1, inside: null, shift_a: 1, rotation_deg: 0, seconds: 1, device: 'cpu'}};
        }};
      F.mount(page);
      const ctx = {spec: () => JSON.parse(JSON.stringify(sp)), objects: () => sp.objects.map(o => ({type: o.type})), change: page.change};
      const run = async l => { try { return await C.run(l, ctx); } catch (e) { return 'ERROR ' + e.message; } };
      (async () => {
        const out = {};
        out.done = await run('fitmap #1 in #2');
        out.t = sp.objects[0].transform; out.polls = polls;
        mode = 'gone'; polls = 0;
        out.gone = await run('fitmap #1 in #2'); out.polls2 = polls;
        console.log(JSON.stringify(out));
      })();""")
    assert "correlation 0.9" in r["done"] and r["t"] == [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3] and r["polls"] == 3, r
    assert r["gone"].startswith("ERROR") and "no fit" in r["gone"] and r["polls2"] == 1, r

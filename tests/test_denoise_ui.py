# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The micrograph viewers' Denoised switch (denoise_api.py, web/denoiseui.js) and the rail's progress of running movie
jobs (webapp _rail_progress, dash.js keyText): the state says whether these micrographs have a Denoise job and what it
does; starting makes one job per MotionCtf and never a second; the micrographs a page shows are denoised first (the
want file, read by the running job between micrographs); the switch's words for every state (node); a running job's
progress.json loop reaches the job list.

    CELERIS_DEVICE=cpu pytest -q tests/test_denoise_ui.py
"""
import json
import os
import shutil
import subprocess
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from celeris import denoise as dn
from celeris import denoise_api
from celeris.project import Project
from test_denoise import SMALL, _project

JS = os.path.join(os.path.dirname(dn.__file__), "web", "denoiseui.js")
NODE = shutil.which("node")


def _client(p):
    app = FastAPI()
    app.include_router(denoise_api.router(lambda: p))
    return TestClient(app)


def test_state_start_once_and_want(tmp_path):
    p, mc = _project(tmp_path)
    c = _client(p)
    stems = [p.movie(int(m))["stem"] for m in p.movies()["id"]]
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()
    assert st["mc"] == mc.name and st["job"] is None and st["has"] is False and st["shown"] is None
    assert c.post("/api/project/denoise/want", json={"job": mc.name, "stems": stems[:2]}).json()["ok"] is False
    r = c.post("/api/project/denoise/start", json={"job": mc.name}).json()
    assert r["made"] and r["status"] == "queued"
    j = p.job(r["job"])
    assert j.type == "Denoise" and int(j.params["micrographs"]) == mc.id and not j.params.get("follow")
    again = c.post("/api/project/denoise/start", json={"job": mc.name}).json()     # one per MotionCtf
    assert again == dict(job=j.name, made=False, status="queued")
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()
    assert st["job"]["name"] == j.name and st["job"]["phase"] == "queued" and st["job"]["train_s"] == dn.QUICK_SETTINGS["time_s"] and st["job"]["quick"]
    # the micrographs on screen: written for the job, read between micrographs
    w = c.post("/api/project/denoise/want", json={"job": mc.name, "stems": [stems[2], stems[3]]}).json()
    assert w["ok"] and w["stems"] == [stems[2], stems[3]]
    with open(os.path.join(j.data_path, dn.WANT_FILE), encoding="utf-8") as f:
        assert json.load(f)["stems"] == [stems[2], stems[3]]
    ids = [int(m) for m in p.movies()["id"]]
    assert dn.Wanted(p, j).first(ids) == 2 and dn.Wanted(p, j).first([ids[0], ids[3]]) == 1
    assert dn.Wanted(p, j).first([ids[0], ids[1]]) == 0
    # running: its stage and loop (progress.json) say training / how far the denoising is
    p.set_status(p.job(j.id), "running", {})
    with open(os.path.join(j.path, "progress.json"), "w", encoding="utf-8") as f:
        json.dump(dict(stage="train", stages=[["data", "training data"], ["train", "training"]],
                       loop=dict(label="training steps", it=40, n=100, left=33.0)), f)
    jj = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()["job"]
    assert jj["phase"] == "training" and jj["left_s"] == 33
    with open(os.path.join(j.path, "progress.json"), "w", encoding="utf-8") as f:
        json.dump(dict(stage="apply", loop=dict(label="micrographs denoised", it=1, n=4, left=3.0)), f)
    jj = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()["job"]
    assert jj["phase"] == "denoising" and jj["done"] == 1 and jj["todo"] == 4
    # the quick pass failed: the full model made with it is still to come (that one reported); failed too: said so,
    # and started again only when asked (the same job, resumed)
    p.set_status(p.job(j.id), "failed", {"error": "out of memory"})
    full = denoise_api.full_of(p, mc)
    jj = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()["job"]
    assert jj["name"] == full.name and jj["status"] == "queued"
    p.set_status(p.job(full.id), "failed", {"error": "out of memory"})
    jj = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()["job"]
    assert jj["status"] == "failed" and "out of memory" in jj["error"]
    assert c.post("/api/project/denoise/start", json={"job": mc.name}).json() == dict(job=full.name, made=False,
                                                                                         status="failed")
    r = c.post("/api/project/denoise/start", json={"job": mc.name, "again": True}).json()
    assert r["job"] == full.name and r.get("resumed") and p.job(full.id).status == "queued"
    assert len(denoise_api.jobs_of(p, mc)) == 2


def test_a_running_motionctf_gets_a_quick_pass_beside_it(tmp_path):
    """Beside a running motion correction the switch's two jobs follow it (scheduler.beside starts each once its
    training micrographs exist); the state reports the quick pass while it stands in, and the full model's place."""
    p, mc = _project(tmp_path, finished=False)
    p.set_status(p.job(mc.id), "running", {})
    c = _client(p)
    r = c.post("/api/project/denoise/start", json={"job": mc.name}).json()
    j = p.job(r["job"])
    assert r["made"] and dn.is_quick(j) and j.params.get("follow")
    st = c.get(f"/api/project/denoise/state?job={mc.name}").json()
    assert st["job"]["name"] == j.name and st["full"]["status"] == "queued"
    assert st["full"]["need"] == dn.DEFAULT_TRAIN_2D and st["full"]["waiting_for"] == 4


def test_the_micrographs_on_screen_are_denoised_first(tmp_path):
    p, mc = _project(tmp_path)
    from celeris import jobs
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), SMALL)
    stems = [p.movie(int(m))["stem"] for m in p.movies()["id"]]
    p.set_status(p.job(j.id), "queued", {})
    assert dn.want(p, j, [stems[3], stems[2]])
    out = dn.run_denoise(p, p.job(j.id), log=lambda *a: None)
    assert out["denoised"] == 4
    t = {s: os.path.getmtime(p.job(j.id).per_movie("Denoised", p.movie_by_stem(s), ".mrc")) for s in stems}
    assert t[stems[3]] < t[stems[2]] < min(t[stems[0]], t[stems[1]])
    # the state of the finished job: this micrograph has its picture
    st = _client(p).get(f"/api/project/denoise/state?job={mc.name}&stem={stems[3]}").json()
    assert st["has"] and st["shown"] == p.job(j.id).name and st["job"]["status"] == "finished"
    assert isinstance(st["job"].get("gain_db"), float)


def test_a_stale_request_is_forgotten(tmp_path, monkeypatch):
    p, mc = _project(tmp_path)
    from celeris import jobs
    j = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), SMALL)
    p.set_status(p.job(j.id), "running", {})
    stems = [p.movie(int(m))["stem"] for m in p.movies()["id"]]
    ids = [int(m) for m in p.movies()["id"]]
    dn.want(p, j, [stems[3]])
    assert dn.Wanted(p, j).first(ids) == 3
    monkeypatch.setattr(dn, "WANT_TTL_S", 0.0)
    time.sleep(0.01)
    assert dn.Wanted(p, j).first(ids) == 0


def test_rail_progress_in_the_job_list(tmp_path):
    from celeris import webapp
    p, mc = _project(tmp_path, finished=False)
    p.set_status(p.job(mc.id), "running", {})
    p.update_params(p.job(mc.id), run_pid=os.getpid(), run_host=__import__("socket").gethostname())
    with open(os.path.join(p.job(mc.id).path, "progress.json"), "w", encoding="utf-8") as f:
        json.dump(dict(stage=None, stages=[], loop=dict(label="micrographs", it=123, n=544, left=240.0,
                                                        elapsed=60.0)), f)
    c = TestClient(webapp.create(str(tmp_path / "wd"), p.root, view_only=True))
    rows = c.get("/api/project", headers={"X-Celeris-Project": p.root}).json()["jobs"]
    row = next(r for r in rows if r["name"] == mc.name)
    assert row["prog"] == dict(i=123, n=544, label="micrographs", left=240)
    # a job in another job's process: its summary's progress (pipeline._refresh)
    os.remove(os.path.join(p.job(mc.id).path, "progress.json"))
    p.write_summary(p.job(mc.id), dict(progress=dict(movies_done=7, movies_to_do=24)))
    time.sleep(2.1)                                  # (PROG_RECHECK_S)
    rows = c.get("/api/project", headers={"X-Celeris-Project": p.root}).json()["jobs"]
    assert next(r for r in rows if r["name"] == mc.name)["prog"] == dict(i=7, n=24, label="micrographs")
    assert all("prog" not in r for r in rows if r["status"] != "running")


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_switch_words_for_every_state():
    cases = {
        "old": None,
        "none": dict(job=None, has=False),
        "queued": dict(has=False, job=dict(name="012_denoise_mics", status="queued", phase="queued", train_s=60)),
        "gpu": dict(has=False, job=dict(name="012_denoise_mics", status="queued", phase="queued", gpu_wait={"t": 1})),
        "wait": dict(has=False, job=dict(name="012_denoise_mics", status="running", phase="waiting", train_items=20,
                                         waiting_for=12)),
        "load": dict(has=False, job=dict(name="012_denoise_mics", status="running", phase="loading", train_s=60)),
        "train": dict(has=False, job=dict(name="012_denoise_mics", status="running", phase="training", left_s=70)),
        "den": dict(has=False, job=dict(name="012_denoise_mics", status="running", phase="denoising", done=12,
                                        todo=40)),
        "denhas": dict(has=True, job=dict(name="012_denoise_mics", status="running", phase="denoising", done=12,
                                          todo=40)),
        "fin": dict(has=True, job=dict(name="012_denoise_mics", status="finished", gain_db=2.34)),
        "nogain": dict(has=True, job=dict(name="012_denoise_mics", status="finished", gain_db=-0.31)),
        "notthis": dict(has=False, job=dict(name="012_denoise_mics", status="finished", gain_db=1.0)),
        "failed": dict(has=False, job=dict(name="012_denoise_mics", status="failed", error="CUDA out of memory")),
        "stopped": dict(has=False, job=dict(name="012_denoise_mics", status="cancelled", done=3)),
    }
    src = ("const C = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "const o = {}; for (const k in D) o[k] = C.describe(D[k]); process.stdout.write(JSON.stringify(o));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(cases), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["old"]["show"] is False and d["old"]["text"] == ""            # a server without Denoise jobs: no switch
    assert d["none"]["show"] and "starts a Denoise job" in d["none"]["text"] and not d["none"]["active"]
    assert "Denoise job 012 queued" in d["queued"]["text"] and d["queued"]["active"]
    assert "free GPU" in d["gpu"]["text"]
    assert "waits for 20 micrographs" in d["wait"]["text"] and "12 so far" in d["wait"]["text"]
    assert d["load"]["text"].startswith("Training a denoiser") and "~2 min" in d["load"]["text"]
    assert "~70 s left" in d["train"]["text"] and "(Denoise job 012)" in d["train"]["text"]
    assert d["den"]["text"] == "Denoising: 12 of 40 micrographs (Denoise job 012) - this one next"
    assert d["denhas"]["text"] == "Denoising: 12 of 40 micrographs (Denoise job 012)"
    assert d["fin"]["text"] == "Denoise job 012 · held-out +2.3 dB" and not d["fin"]["active"]
    assert "no gain (-0.3 dB)" in d["nogain"]["text"] and d["nogain"]["kind"] == "warn"
    assert "did not denoise this micrograph" in d["notthis"]["text"]
    assert d["failed"]["text"] == "Denoise job 012 failed: CUDA out of memory" and d["failed"]["action"] == "again"
    assert "was stopped after 3 micrographs" in d["stopped"]["text"] and d["stopped"]["kind"] == "bad"


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_switch_words_for_the_quick_pass_and_the_full_model():
    """The quick pass and the full model made with it: the line says which network a picture comes from and where
    the full model is - waiting for micrographs, queued, training with time left, denoising, stopped (Run again); the
    page keeps polling while either job works (the gap between them included)."""
    q = dict(name="012_denoise_quick", status="running", phase="denoising", done=5, todo=9, quick=True)
    qf = dict(name="012_denoise_quick", status="finished", quick=True)
    full = lambda **k: dict(dict(name="013_denoise_mics"), **k)
    cases = {
        "wait": dict(has=True, shown_quick=True, job=q, full=full(status="queued", waiting_for=12, need=50)),
        "gap": dict(has=True, shown_quick=True, job=qf, full=full(status="queued", waiting_for=50, need=50)),
        "queued": dict(has=True, shown_quick=True, job=full(status="queued", phase="queued"),
                       full=full(status="queued", phase="queued")),
        "train": dict(has=True, shown_quick=True, job=full(status="running", phase="training", left_s=200),
                      full=full(status="running", phase="training", left_s=200)),
        "stopped": dict(has=True, shown_quick=True, job=qf, full=full(status="failed", phase="failed")),
        "after": dict(has=True, shown_quick=False, job=full(status="finished", gain_db=9.1)),
    }
    src = ("const C = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "const o = {}; for (const k in D) o[k] = C.describe(D[k]); process.stdout.write(JSON.stringify(o));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(cases), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["wait"]["text"] == ("Quick view (general network) · full model (job 013) starts when "
                                 "50 micrographs exist (12 so far)") and d["wait"]["active"]
    assert "full model (job 013) queued" in d["gap"]["text"] and d["gap"]["active"]
    assert "full model (job 013) queued" in d["queued"]["text"] and d["queued"]["text"].startswith("Quick view")
    assert "full model (job 013) training ~3 min left" in d["train"]["text"]
    assert "full model (job 013) failed" in d["stopped"]["text"] and d["stopped"]["action"] == "again"
    assert d["stopped"]["job"] == "013_denoise_mics"
    assert d["after"]["text"] == "Denoise job 013 · held-out +9.1 dB"


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_open_viewer_takes_the_full_models_picture_after_the_quick_one():
    """denoiseui control: the picture of the micrograph shown is news when it exists and again when the job making it
    changes (state `src`: the quick pass's, then the full model's) - an open page swaps the quick picture for the full
    one; the same state twice is not news."""
    quick = dict(job=dict(name="013_denoise_mics", status="running", phase="training"), has=True, shown_quick=True,
                 src="012_denoise_quick", full=dict(name="013_denoise_mics", status="running", phase="training"))
    full = dict(job=dict(name="013_denoise_mics", status="running", phase="denoising", done=3, todo=9), has=True,
                shown_quick=False, src="013_denoise_mics")
    src = ("const C = require(process.argv[1]); const S = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "let i = 0; const calls = [];"
           "const c = C.control({job: '002_motionctf', el: null, api: async () => S[Math.min(i++, S.length - 1)],"
           " onHas: (stem, src) => calls.push(stem + '|' + src)});"
           "(async () => { await c.update('m1', ''); await c.poll(); await c.poll(); await c.poll(); c.destroy();"
           " process.stdout.write(JSON.stringify(calls)); })();")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps([quick, quick, full, full]), capture_output=True,
                       text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["m1|012_denoise_quick", "m1|013_denoise_mics"]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_a_late_quick_picture_does_not_replace_the_full_one():
    """dash.js loadDen: an image answer is taken only while it is still the picture asked for (this micrograph, this
    job): the quick pass's picture arriving after the full model's is dropped."""
    dash = os.path.join(os.path.dirname(dn.__file__), "web", "dash.js")
    src = ("const s = require('fs').readFileSync(process.argv[1], 'utf8');"
           "const i = s.indexOf('  const loadDen = stem => {'), k = s.indexOf('\\n  };', i) + 5;"
           "let micStem = 'm1', denStem = '', denImg = null, denSrc = '', cur = 'q', LD = null; const imgs = [];"
           "const name = '002_motionctf';"
           "class Image { constructor() { imgs.push(this); } }"
           "const dnShown = () => true, dnSrc = () => cur, withProject = u => u, drawMic = () => {};"
           "eval(s.slice(i, k) + '; LD = loadDen;');"
           "LD('m1'); cur = 'f'; denStem = ''; LD('m1');"
           "imgs[1].onload(); imgs[0].onload();"
           "process.stdout.write(JSON.stringify({n: imgs.length, full: denImg === imgs[1], src: denSrc,"
           " urls: imgs.map(x => x.src)}));")
    r = subprocess.run([NODE, "-e", src, dash], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["n"] == 2 and d["full"] and d["src"] == "f" and d["urls"][1].endswith("&src=f")


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_a_micrograph_with_a_quick_picture_is_asked_of_the_full_model():
    """denoiseui control: the micrograph on screen shows the quick pass's picture while the full model works - the page
    still sends /denoise/want (the full model denoises it first); once the full model's picture shows, it does not."""
    full = dict(name="013_denoise_mics", status="running", phase="denoising", done=1, todo=9)
    quick = dict(job=dict(name="012_denoise_quick", status="finished", quick=True), has=True, shown_quick=True,
                 src="012_denoise_quick", full=full)
    done = dict(job=full, has=True, shown_quick=False, src="013_denoise_mics")
    src = ("const C = require(process.argv[1]); const S = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "const out = {};"
           "(async () => { for (const k in S) { const calls = [];"
           " const c = C.control({job: '002_motionctf', el: null, api: async (p) => { calls.push(p.split('?')[0]);"
           " return S[k]; }}); await c.update('m1', 'm2'); c.destroy(); out[k] = calls; }"
           " process.stdout.write(JSON.stringify(out)); })();")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(dict(quick=quick, done=done)), capture_output=True,
                       text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["quick"] == ["/api/project/denoise/state", "/api/project/denoise/want"]
    assert d["done"] == ["/api/project/denoise/state"]


@pytest.mark.skipif(NODE is None, reason="needs node")
@pytest.mark.parametrize("page", ["picker.js", "review.js"])
def test_a_stale_raw_callback_does_not_replace_the_denoised_picture(page):
    """picker.js / review.js swapPic: the raw picture asked for while Denoised was off arrives after it was ticked again
    (the denoised picture already shown): the answer no longer matches the switch and is dropped."""
    path = os.path.join(os.path.dirname(dn.__file__), "web", page)
    src = ("const s = require('fs').readFileSync(globalThis.process.argv[1], 'utf8');"
           "const i = s.indexOf('  const swapPic = stem => {'), k = s.indexOf('\\n  };', i) + 5;"
           "let dn = false, dnHas = true, img = {_dn: true, _stem: 'm1', _src: 'f'}, SW = null; const ims = [];"
           "const S = {mics: [{stem: 'm1'}]}, idx = 0, dnSrc = () => 'f', process = () => {}, draw = () => {};"
           "const show = (im, u) => { im.u = u; ims.push(im); };"
           "const CelerisMicImg = {show}, MI = {show};"
           "const picUrl = (st, d) => st + (d ? '|den' : '|raw'), picU = st => st + '|raw', dnU_ = st => st + '|den';"
           "class Image { constructor() { this.dataset = {}; } }"
           "eval(s.slice(i, k) + '; SW = swapPic;');"
           "SW('m1'); dn = true; SW('m1'); ims[0].onload();"
           "globalThis.process.stdout.write(JSON.stringify({asked: ims.map(x => x.u), dn: img._dn}));")
    r = subprocess.run([NODE, "-e", src, path], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["asked"] == ["m1|raw"] and d["dn"] is True


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_priority_request_is_sent_again_when_a_job_changes_and_before_it_expires():
    """denoiseui control: the request for the micrograph on screen goes again when the full job's state changes (queued
    -> running) and every WANT_AGAIN_MS (Wanted forgets one after 600 s), not on every poll."""
    def st(fs):
        return dict(job=dict(name="012_denoise_quick", status="finished", quick=True), has=True, shown_quick=True,
                    src="012_denoise_quick", full=dict(name="013_denoise_mics", status=fs, phase=fs))
    states = [st("queued"), st("queued"), st("running"), st("running"), st("running")]
    src = ("const C = require(process.argv[1]); const S = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "let i = 0, t = 0; const calls = [];"
           "const c = C.control({job: '002_motionctf', el: null, now: () => t, api: async (p) => {"
           " if (p.startsWith('/api/project/denoise/want')) { calls.push(t); return {ok: true}; }"
           " return S[Math.min(i++, S.length - 1)]; }});"
           "(async () => { await c.update('m1', ''); t = 10e3; await c.poll(); t = 20e3; await c.poll();"
           " t = 30e3; await c.poll(); t = 300e3; await c.poll(); c.destroy();"
           " process.stdout.write(JSON.stringify(calls)); })();")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(states), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [0, 20e3, 300e3]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_switched_on_with_no_job_visible_yet_the_page_keeps_polling_with_a_back_off():
    """denoiseui control: after the switch is turned on, a state with no job yet (another dashboard's job not in the
    catalog yet) is polled again with a growing delay (POLL_MS doubled, at most a minute, a bounded number of times);
    never before the switch is turned on."""
    src = ("const C = require(process.argv[1]); const delays = [];"
           "global.setTimeout = (f, ms) => { delays.push(ms); return delays.length; }; global.clearTimeout = () => {};"
           "const c = C.control({job: '002_motionctf', el: null, api: async (p) => p.startsWith('/api/project/denoise/start')"
           " ? {job: null, made: false, status: 'queued'} : {mc: '002_motionctf', job: null, has: false}});"
           "(async () => { await c.update('m1', ''); const before = delays.length;"
           " await c.start(); for (let i = 0; i < 12; i++) await c.poll();"
           " process.stdout.write(JSON.stringify({before, delays})); })();")
    r = subprocess.run([NODE, "-e", src, JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["before"] == 0
    ds = d["delays"]
    assert ds[:4] == [4000, 8000, 16000, 32000] and max(ds) == 60000 and len(ds) == 8


def test_the_first_picture_callbacks_check_the_pictures_job():
    """picker.js / review.js: the first picture of a micrograph, landing after the state moved to the full model's
    picture, is swapped (its job compared, not only raw vs denoised)."""
    for page in ("picker.js", "review.js"):
        with open(os.path.join(os.path.dirname(dn.__file__), "web", page), encoding="utf-8") as f:
            js = f.read()
        i = js.index("img._src = srcAsked;")
        line = js[i:js.index("swapPic(row.stem)", i)]
        assert "img._dn && img._src !== dnSrc()" in line, page


def test_a_denoise_jobs_own_page_shows_its_own_pictures_only(tmp_path):
    """micraw.png denoised=1: on the micrograph pages a micrograph the full model has not reached shows the quick
    pass's picture; on the full Denoise job's own page it does not (that page shows that job's results)."""
    from celeris.webapp import create
    p, mc = _project(tmp_path)
    c = _client(p)
    c.post("/api/project/denoise/start", json={"job": mc.name})
    q, full = denoise_api.jobs_of(p, mc)
    stem = p.movie(int(p.movies()["id"][0]))["stem"]
    os.makedirs(os.path.join(q.data_path, "Preview"), exist_ok=True)
    with open(os.path.join(q.data_path, "Preview", stem + ".png"), "wb") as f:
        f.write(b"\x89PNG quick")
    for j, s in ((q, dict(denoised=1)), (full, dict(denoised=0))):
        p.set_status(p.job(j.id), "finished" if j.id == q.id else "running", s)
    w = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    r = w.get("/api/project/micraw.png", params={"job": mc.name, "stem": stem, "denoised": 1})
    assert r.status_code == 200 and r.content == b"\x89PNG quick" and r.headers["x-celeris-denoised"] == q.name
    r = w.get("/api/project/micraw.png", params={"job": full.name, "stem": stem, "denoised": 1})
    assert r.status_code == 404
    r = w.get("/api/project/micraw.png", params={"job": full.name, "stem": stem, "denoised": 1, "src": q.name})
    assert r.status_code == 404


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_copy_settings_copies_the_effective_settings():
    """workflows.js Copy settings: the settings as the job's version reads them (j.settings over j.params, as
    formParams); a rail row without them is read first (/api/project/job)."""
    wf = os.path.join(os.path.dirname(dn.__file__), "web", "workflows.js")
    src = ("const s = require('fs').readFileSync(process.argv[1], 'utf8');"
           "const i = s.indexOf('  async function copySettings(j) {'), k = s.indexOf('\\n  }\\n', i) + 4;"
           "const CLIP = 'celeris-copied-settings'; const store = {}; global.localStorage = {setItem: (a, b) => { store[a] = b; }, getItem: a => store[a]};"
           "const types = {Denoise: {settings: [{name: 'time_s'}, {name: 'step_timing'}, {name: 'no_halves'}]}};"
           "const typeName = t => t, toast = () => {}, alert = m => { throw new Error(m); };"
           "const row = {name: '012_denoise', type: 'Denoise', params: {time_s: 0, micrographs: 3}};"
           "const api = async u => ({...row, settings: {time_s: 150, step_timing: 'first', no_halves: 'fail'}});"
           "let CS = null; eval(s.slice(i, k) + '; CS = copySettings;');"
           "(async () => { await CS(row); process.stdout.write(store['celeris-copied-settings']); })();")
    r = subprocess.run([NODE, "-e", src, wf], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["settings"] == dict(time_s=150, step_timing="first", no_halves="fail")


def test_an_initial_model_copied_from_a_selection_takes_its_effective_settings():
    """dash.js: the copy of an InitialModel made from a Select goes through formParams (j.settings over j.params), by
    copyParams (formParams without poses the job found for itself)."""
    with open(os.path.join(os.path.dirname(dn.__file__), "web", "dash.js"), encoding="utf-8") as f:
        js = f.read()
    assert "{...copyParams(j), class2d: j.params.select}" in js and "{...j.params, class2d: j.params.select}" not in js
    assert "const p = formParams(j);" in js[js.index("function copyParams(j)"):][:200]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_extra_full_model_notice_stays_when_the_full_picture_shows():
    """The line says "2 full models for these micrographs" whether the picture shown is the quick pass's or the full
    model's."""
    full = dict(name="014_denoise_mics", status="finished", gain_db=9.0)
    cases = dict(
        quick=dict(job=dict(name="012_denoise_quick", status="finished", quick=True), has=True, shown_quick=True,
                   src="012_denoise_quick", full=dict(full, status="running", phase="training"), full_models=2),
        full=dict(job=full, has=True, shown_quick=False, src="014_denoise_mics", full_models=2))
    src = ("const C = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "const o = {}; for (const k in D) o[k] = C.describe(D[k]).text; process.stdout.write(JSON.stringify(o));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(cases), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert all("2 full models for these micrographs" in d[k] for k in ("quick", "full"))

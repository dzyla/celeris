# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The micrograph viewers' CPU denoising fallback (cpudenoise.py, denoise_api /api/project/denoise/cpu, web/denoiseui.js):
the queue keeps at most the current and the next micrograph per viewer and drops what the user moved past; the
picture is served by micraw.png denoised=1 after every Denoise job's picture; it is not used where a Denoise job's
picture exists or while a Denoise job denoises these micrographs (unless asked); the worker process runs on the CPU
with every GPU hidden; a cluster node's copy refuses it; the switch's words and requests (node).

    CELERIS_DEVICE=cpu pytest -q tests/test_cpu_denoise.py
"""
import json
import os
import shutil
import subprocess
import threading
import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from celeris import cpudenoise as cd
from celeris import denoise as dn
from celeris import denoise_api
from test_denoise import _project

JS = os.path.join(os.path.dirname(dn.__file__), "web", "denoiseui.js")
NODE = shutil.which("node")
PNG = b"\x89PNG\r\n\x1a\n cpu picture"
MIC_APIX, MIC_SIZE = 1.5, 256          # binned to 3 A (the general network's pixel): 128 x 128


def _mics_project(tmp_path, n=4):
    """A project with n micrographs at 1.5 A (fine enough for the general network)."""
    from types import SimpleNamespace
    p, mc = _project(tmp_path, n_movies=n, n_mics=0)
    rng = np.random.default_rng(1)
    for m in [int(i) for i in p.movies()["id"]]:
        mv = p.movie(m)
        path = p.job(mc.id).per_movie("Micrographs", mv, ".mrc")
        p.write_mrc(path, rng.normal(0, 1, (MIC_SIZE, MIC_SIZE)).astype(np.float32), MIC_APIX)
        p.add_micrograph(p.job(mc.id), m, path, MIC_APIX, (MIC_SIZE, MIC_SIZE),
                         SimpleNamespace(defocus_u=15000.0, defocus_v=15000.0, angle=0.0, fit_res_a=5.0))
    return p, p.job(mc.id), [p.movie(int(m))["stem"] for m in p.movies()["id"]]


class _Fake:
    """A worker's run(): records the tasks, writes the picture, can be held until released."""

    def __init__(self, hold=False):
        self.tasks, self.go = [], threading.Event()
        if not hold:
            self.go.set()

    def __call__(self, task):
        self.tasks.append(task["stem"])
        self.go.wait(10)
        os.makedirs(os.path.dirname(task["out"]), exist_ok=True)
        with open(task["out"], "wb") as f:
            f.write(PNG)
        return dict(ok=True, seconds=5.5)


def _wait(cond, s=10.0):
    t = time.time()
    while not cond():
        assert time.time() - t < s, "timed out"
        time.sleep(0.02)


def _client(p):
    app = FastAPI()
    app.include_router(denoise_api.router(lambda: p))
    return TestClient(app)


def test_the_queue_keeps_the_current_and_next_and_drops_what_the_user_moved_past(tmp_path, monkeypatch):
    p, mc, stems = _mics_project(tmp_path, n=6)
    fake = _Fake(hold=True)
    w = cd.Worker(run=fake)
    t = {s: cd.task_for(p, mc, s) for s in stems}
    w.request("A", [t[stems[0]], t[stems[1]], t[stems[2]]])           # at most 2 kept
    _wait(lambda: fake.tasks == [stems[0]])                           # the first is being denoised
    assert w.status(t[stems[0]]["key"])["state"] == "running"
    assert w.pending() == [t[stems[1]]["key"]]
    w.request("A", [t[stems[3]], t[stems[4]]])                        # moved on: the old pending one dropped
    assert w.pending() == [t[stems[3]]["key"], t[stems[4]]["key"]]
    assert w.status(t[stems[1]]["key"])["state"] == ""
    w.request("A", [t[stems[0]], t[stems[3]]])                        # the running one is not queued again
    assert w.pending() == [t[stems[3]]["key"]]
    q = w.status(t[stems[3]]["key"])
    assert q["state"] == "queued" and q["ahead"] == 1
    w.request("B", [t[stems[5]]])                                     # another viewer: the newest first
    assert w.pending() == [t[stems[5]]["key"], t[stems[3]]["key"]]
    monkeypatch.setattr(cd, "STALE_S", -1.0)                          # viewers that went silent: dropped
    w._prune(time.time())
    assert w.pending() == []
    monkeypatch.setattr(cd, "STALE_S", 120.0)
    w.request("A", [t[stems[3]]])
    fake.go.set()
    _wait(lambda: w.status(t[stems[3]]["key"])["state"] == "" and os.path.exists(t[stems[3]]["out"]))
    assert fake.tasks == [stems[0], stems[3]] and w.est_s() == 5.5
    w.request("A", [t[stems[3]]])                                     # made (fresh): nothing to do
    assert w.pending() == []


def test_the_endpoint_queues_and_micraw_serves_the_cpu_picture(tmp_path, monkeypatch):
    from celeris.webapp import create
    p, mc, stems = _mics_project(tmp_path)
    fake = _Fake(hold=True)
    monkeypatch.setattr(cd, "_WORKER", cd.Worker(run=fake))
    c = _client(p)
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()
    assert st["has"] is False and st["cpu"]["advised"] and not st["cpu"]["has"] and st.get("src") is None
    r = c.post("/api/project/denoise/cpu", json={"job": mc.name, "stems": stems[:3], "viewer": "v1"}).json()
    assert r["queued"] == stems[:2]                                    # the current and the next only
    _wait(lambda: fake.tasks == [stems[0]])
    cpu = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()["cpu"]
    assert cpu["state"] == "running" and cpu["est_s"] == cd.EST_S
    assert c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[1]}").json()["cpu"]["state"] == "queued"
    fake.go.set()
    _wait(lambda: len(fake.tasks) == 2 and cd.worker().status(cd.cache_path(mc, stems[1]))["state"] == "")
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()
    assert st["has"] is False and st["cpu"]["has"] and st["src"] == "cpu" and not st["cpu"]["advised"]
    assert os.path.dirname(cd.cache_path(mc, stems[0])) == os.path.join(mc.data_path, "CpuDenoised")
    w = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    for src in ("cpu", ""):
        r = w.get("/api/project/micraw.png", params={"job": mc.name, "stem": stems[0], "denoised": 1, "src": src})
        assert r.status_code == 200 and r.content == PNG and r.headers["x-celeris-denoised"] == "cpu"
    r = w.get("/api/project/micraw.png", params={"job": mc.name, "stem": stems[2], "denoised": 1})
    assert r.status_code == 404                                       # (not asked: never denoised)
    # a micrograph made again after the picture: the picture is stale, not served
    mic = p.abs(p.micrograph(mc, stem=stems[0])["path"])
    later = os.path.getmtime(cd.cache_path(mc, stems[0])) + 5
    os.utime(mic, (later, later))
    r = w.get("/api/project/micraw.png", params={"job": mc.name, "stem": stems[0], "denoised": 1})
    assert r.status_code == 404
    from celeris import storage                                        # a dashboard cache (purge / caches card)
    assert cd.CACHE in storage.CACHE_DIRS


def test_not_used_where_a_denoise_jobs_picture_exists_or_one_is_denoising(tmp_path, monkeypatch):
    from celeris.webapp import create
    p, mc, stems = _mics_project(tmp_path)
    fake = _Fake()
    monkeypatch.setattr(cd, "_WORKER", cd.Worker(run=fake))
    c = _client(p)
    c.post("/api/project/denoise/start", json={"job": mc.name})
    q, full = denoise_api.jobs_of(p, mc)
    os.makedirs(os.path.join(q.data_path, "Preview"), exist_ok=True)
    with open(os.path.join(q.data_path, "Preview", stems[0] + ".png"), "wb") as f:
        f.write(b"\x89PNG quick")
    p.set_status(p.job(q.id), "running", dict(pictures=True))
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()
    assert st["has"] and not st["cpu"]["advised"] and st["src"] == q.name
    r = c.post("/api/project/denoise/cpu", json={"job": mc.name, "stems": stems[:2], "viewer": "v"}).json()
    assert r["queued"] == [stems[1]] and "Denoise job" in r["skipped"][stems[0]]     # (training: not imminent)
    _wait(lambda: fake.tasks == [stems[1]])
    # a CPU picture there too: the job's picture is served first
    os.makedirs(os.path.dirname(cd.cache_path(mc, stems[0])), exist_ok=True)
    with open(cd.cache_path(mc, stems[0]), "wb") as f:
        f.write(PNG)
    w = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    r = w.get("/api/project/micraw.png", params={"job": mc.name, "stem": stems[0], "denoised": 1, "src": "cpu"})
    assert r.content == b"\x89PNG quick" and r.headers["x-celeris-denoised"] == q.name
    # the quick pass denoising (its apply stage): the on-screen micrograph is its next one - the CPU waits
    with open(os.path.join(q.path, "progress.json"), "w", encoding="utf-8") as f:
        json.dump(dict(stage="apply", loop=dict(it=1, n=4)), f)
    assert denoise_api.gpu_imminent(p, mc)
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[2]}").json()
    assert not st["has"] and not st["cpu"]["advised"]
    r = c.post("/api/project/denoise/cpu", json={"job": mc.name, "stems": [stems[2]], "viewer": "v"}).json()
    assert r["queued"] == [] and stems[2] in r["skipped"]
    r = c.post("/api/project/denoise/cpu", json={"job": mc.name, "stems": [stems[2]], "viewer": "v",
                                                 "force": True}).json()    # (the user chose the CPU)
    assert r["queued"] == [stems[2]]


def test_refused_on_a_cluster_copy_and_for_a_coarse_pixel(tmp_path, monkeypatch):
    p, mc = _project(tmp_path)                                         # 4 A micrographs: coarser than the network's 3 A
    monkeypatch.setattr(cd, "_WORKER", cd.Worker(run=_Fake()))
    c = _client(p)
    stem = p.movie(int(p.movies()["id"][0]))["stem"]
    cpu = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stem}").json()["cpu"]
    assert "coarser" in cpu["refused"] and cpu["advised"]
    r = c.post("/api/project/denoise/cpu", json={"job": mc.name, "stems": [stem], "viewer": "v"}).json()
    assert r["queued"] == [] and "coarser" in r["skipped"][stem]
    monkeypatch.setattr(p, "remote", True, raising=False)
    assert c.post("/api/project/denoise/cpu", json={"job": mc.name, "stems": [stem]}).status_code == 409


def test_the_worker_runs_on_the_cpu_with_every_gpu_hidden(tmp_path, monkeypatch):
    """The real general network: in this process with every CUDA call raising, and in the worker process (its
    environment hides the GPUs and turns the GPU locks off; it raises its own out-of-memory score, oomguard)."""
    import torch
    from celeris import oomguard
    p, mc, stems = _mics_project(tmp_path, n=2)
    env = cd.worker_env()
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["CELERIS_DEVICE"] == "cpu" and env["CELERIS_GPU_LOCKS"] == "off"
    assert int(env["CELERIS_CPU_DENOISE_THREADS"]) == cd.threads() <= 8

    def no_gpu(*a, **k):
        raise AssertionError("a GPU was touched")
    for name in ("is_available", "device_count", "current_device", "synchronize", "mem_get_info"):
        monkeypatch.setattr(torch.cuda, name, no_gpu)
    t = cd.task_for(p, mc, stems[0])
    res = cd.denoise_task(t)
    assert res["ok"] and res["shape"] == [128, 128] and abs(res["apix"] - 3.0) < 1e-6
    from PIL import Image
    with Image.open(t["out"]) as im:                                  # on the raw preview's pixels (256 px: f 1)
        assert im.size == (MIC_SIZE, MIC_SIZE)
    monkeypatch.undo()
    w = cd.Worker()                                                    # the worker process
    try:
        t2 = cd.task_for(p, mc, stems[1])
        w.request("v", [t2])
        _wait(lambda: os.path.exists(t2["out"]) and w.status(t2["key"])["state"] == "", s=120)
        assert w.done[t2["key"]] > 0 and not w.failed
        pid = w._run.__self__.p.pid
        if os.path.exists(f"/proc/{pid}/oom_score_adj"):                 # (Linux: the worker first in line, not us)
            with open(f"/proc/{pid}/oom_score_adj", encoding="utf-8") as f:
                assert int(f.read()) == oomguard.JOB_OOM_SCORE_ADJ
    finally:
        w._stop()


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_switch_words_for_the_cpu_fallback():
    job = dict(name="012_denoise_quick", status="queued", phase="queued", quick=True, gpu_wait={"t": 1})
    cases = {
        "running": dict(has=False, job=job, cpu=dict(state="running", est_s=6, advised=True)),
        "queued": dict(has=False, job=job, cpu=dict(state="queued", est_s=6, ahead=1, advised=True)),
        "done": dict(has=False, job=job, src="cpu", cpu=dict(has=True, state="", est_s=6)),
        "failed": dict(has=False, job=job, cpu=dict(state="failed", error="ValueError: bad", advised=True)),
        "refused": dict(has=False, job=job, cpu=dict(state="", refused="pixel too coarse", advised=True)),
        "gpu": dict(has=False, job=dict(name="012_denoise_mics", status="running", phase="denoising", done=1, todo=4),
                    cpu=dict(state="", advised=False)),
        "jobpic": dict(has=True, job=dict(name="012_denoise_mics", status="finished"), cpu=dict(has=True)),
    }
    src = ("const C = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "const o = {}; for (const k in D) { const d = C.describe(D[k]); d.html = C.html(d); o[k] = d; }"
           "process.stdout.write(JSON.stringify(o));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(cases), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert "denoising this micrograph on the CPU (~6 s)" in d["running"]["text"] and d["running"]["cpu"]
    assert "free GPU" in d["running"]["text"] and d["running"]["active"]
    assert "queued for the CPU (~6 s each, 1 before it)" in d["queued"]["text"]
    assert d["done"]["has"] and "general network on the CPU" in d["done"]["text"] and not d["done"]["cpu"]
    assert "CPU denoising failed: ValueError: bad" in d["failed"]["text"]
    assert "no CPU denoising: pixel too coarse" in d["refused"]["text"]
    assert d["gpu"]["cpuAction"] and "dnz-cpu" in d["gpu"]["html"] and "CPU" not in d["gpu"]["text"]
    assert "CPU" not in d["jobpic"]["text"] and not d["jobpic"].get("cpuAction")


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_switch_asks_the_cpu_only_when_on_and_advised():
    """denoiseui control: no CPU request while the switch is off or a Denoise job is denoising; on, the current and
    the next micrograph once (again only when they change), polled every CPU_POLL_MS until the picture exists; the
    "on the CPU" link forces it."""
    src = r"""
const C = require(process.argv[1]); const delays = [], calls = [];
global.setTimeout = (f, ms) => { delays.push(ms); return delays.length; }; global.clearTimeout = () => {};
let on = false, cpu = {state: '', advised: true, est_s: 6};
const job = {name: '012_denoise_quick', status: 'queued', phase: 'queued', quick: true};
const c = C.control({job: '002_motionctf', el: null, viewer: 'v1', on: () => on, api: async (p, b) => {
  if (p.startsWith('/api/project/denoise/cpu')) { calls.push(b); return {queued: b.stems}; }
  if (p.startsWith('/api/project/denoise/want')) return {ok: true};
  return {mc: '002_motionctf', job, has: false, cpu}; }});
(async () => {
  await c.update('m1', 'm2'); const off = calls.length;
  on = true; await c.poll(); const d1 = delays[delays.length - 1];
  await c.poll(); const once = calls.length;
  cpu = {state: 'running', advised: false, est_s: 6}; await c.poll(); const d2 = delays[delays.length - 1];
  cpu = {state: '', has: true, est_s: 6}; await c.update('m2', 'm3');
  cpu = {state: '', advised: false, est_s: 6}; await c.update('m4', 'm5'); const gpu = calls.length;
  await c.cpu();
  process.stdout.write(JSON.stringify({off, once, d1, d2, gpu, calls}));
})();
"""
    r = subprocess.run([NODE, "-e", src, JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["off"] == 0 and d["once"] == 1 and d["d1"] == 1500 and d["d2"] == 1500
    assert d["calls"][0] == dict(job="002_motionctf", stems=["m1", "m2"], viewer="v1", force=False)
    assert d["gpu"] == 2 and d["calls"][1]["stems"] == ["m2", "m3"]   # (m4: a job denoising - not asked)
    assert d["calls"][2] == dict(job="002_motionctf", stems=["m4", "m5"], viewer="v1", force=True)


def test_the_dashboard_judges_by_the_shipped_networks_pixel_without_loading_it():
    """network_apix is a constant (no torch.load in a poll handler): the shipped file says the same."""
    import torch
    d = torch.load(dn.GENERAL_FILE, map_location="cpu", weights_only=True)
    assert float(d["info"]["apix"]) == cd.network_apix() == dn.DEFAULT_APIX_2D


def test_a_missing_file_or_pixel_size_is_refused_with_a_reason(tmp_path, monkeypatch):
    p, mc, stems = _mics_project(tmp_path, n=3)
    monkeypatch.setattr(cd, "_WORKER", cd.Worker(run=_Fake()))
    c = _client(p)
    c.post("/api/project/denoise/start", json={"job": mc.name})       # (a Denoise job: the switch's state)
    os.remove(p.abs(p.micrograph(mc, stem=stems[0])["path"]))         # freed / cleared / purged
    with p._db() as db:
        db.execute("UPDATE micrographs SET apix=0 WHERE job_id=? AND movie_id=?", (mc.id, p.movie_by_stem(stems[1])["id"]))
        db.execute("UPDATE micrographs SET apix=NULL WHERE job_id=? AND movie_id=?", (mc.id, p.movie_by_stem(stems[2])["id"]))
    for st, why in ((stems[0], "file is gone"), (stems[1], "no pixel size"), (stems[2], "no pixel size")):
        with pytest.raises(cd.Refused, match=why):
            cd.task_for(p, mc, st)
        cpu = c.get(f"/api/project/denoise/state?job={mc.name}&stem={st}").json()["cpu"]
        assert why in cpu["refused"]
    r = c.post("/api/project/denoise/cpu", json={"job": mc.name, "stems": stems[:2], "viewer": "v"})
    assert r.status_code == 200 and r.json()["queued"] == []
    assert "file is gone" in r.json()["skipped"][stems[0]] and "no pixel size" in r.json()["skipped"][stems[1]]


def test_an_older_jobs_picture_is_one_rule_for_state_request_and_picture(tmp_path, monkeypatch):
    """A Denoise job whose picture exists (not the one the switch follows): the state names it, the CPU skips the
    micrograph, micraw.png serves it before a CPU picture."""
    from celeris import jobs
    from celeris.webapp import create
    p, mc, stems = _mics_project(tmp_path)
    monkeypatch.setattr(cd, "_WORKER", cd.Worker(run=_Fake()))
    old = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), {})
    os.makedirs(os.path.join(old.data_path, "Preview"), exist_ok=True)
    with open(os.path.join(old.data_path, "Preview", stems[0] + ".png"), "wb") as f:
        f.write(b"\x89PNG old")
    p.set_status(p.job(old.id), "cancelled", {})                      # (no denoised count: latest_for skips it)
    new = jobs.new_job(p, "Denoise", dict(micrographs=mc.id), {})
    p.set_status(p.job(new.id), "queued", {})
    os.makedirs(os.path.dirname(cd.cache_path(mc, stems[0])), exist_ok=True)
    with open(cd.cache_path(mc, stems[0]), "wb") as f:
        f.write(PNG)
    c = _client(p)
    st = c.get(f"/api/project/denoise/state?job={mc.name}&stem={stems[0]}").json()
    assert st["has"] and st["src"] == old.name and not st["cpu"]["advised"]
    r = c.post("/api/project/denoise/cpu", json={"job": mc.name, "stems": [stems[0]], "viewer": "v"}).json()
    assert r["queued"] == [] and "Denoise job" in r["skipped"][stems[0]]
    w = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    for src in ("", "cpu", old.name):
        r = w.get("/api/project/micraw.png", params={"job": mc.name, "stem": stems[0], "denoised": 1, "src": src})
        assert r.content == b"\x89PNG old" and r.headers["x-celeris-denoised"] == old.name


def test_answers_are_matched_to_their_task_and_a_stuck_process_never_blocks(tmp_path, monkeypatch):
    """_Child: a stray line and an older task's answer are not taken for this task's; stop() gives up waiting on a
    process that will not end (a reaper thread waits for it)."""
    import subprocess
    import sys
    script = tmp_path / "fake_worker.py"
    script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    t = json.loads(line)\n"
        "    print('a library says hello', flush=True)\n"
        "    print(json.dumps(dict(ok=True, seconds=1.0, id='someone-else')), flush=True)\n"
        "    print(json.dumps(dict(ok=True, seconds=2.0, id=t['id'], stem=t['stem'])), flush=True)\n", encoding="utf-8")
    ch = cd._Child()

    def start():
        ch.p = subprocess.Popen([sys.executable, str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, bufsize=1)
        ch.lines = q = __import__("queue").Queue()

        def read(out=ch.p.stdout):
            for ln in out:
                q.put(ln)
            q.put(None)
        threading.Thread(target=read, daemon=True).start()
    monkeypatch.setattr(ch, "_start", start)
    try:
        for stem in ("a", "b"):
            r = ch.run(dict(stem=stem))
            assert r["ok"] and r["seconds"] == 2.0 and r["stem"] == stem
    finally:
        ch.stop()

    class Stuck:                                                       # (a read stuck on a hung network disk)
        stdin = __import__("io").StringIO()
        killed = False

        def wait(self, timeout=None):
            if timeout is None:
                time.sleep(3600)
            raise subprocess.TimeoutExpired("x", timeout)

        def kill(self):
            self.killed = True
    monkeypatch.setattr(cd, "STOP_WAIT_S", 0.05)
    s = Stuck()
    ch.p = s
    t0 = time.time()
    ch.stop()
    assert time.time() - t0 < 2 and s.killed and ch.p is None
    # while it lives no new process is started (one per timed-out task would pile up on a hung disk): said why
    s.pid, s.poll = 4242, lambda: None
    monkeypatch.setattr(ch, "_start", lambda: (_ for _ in ()).throw(AssertionError("a new process was started")))
    r = ch.run(dict(stem="c"))
    assert not r["ok"] and "stuck" in r["error"] and "4242" in r["error"]
    s.poll = lambda: -9                                                 # (ended at last: work goes on)
    monkeypatch.setattr(ch, "_start", start)
    try:
        assert ch.run(dict(stem="d"))["ok"] and ch.stuck == []
    finally:
        ch.stop()


PAGE_RULE = "on: () => dn && !!(dz && dz.state() && dz.state().job)"


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_no_cpu_denoising_while_the_box_shows_unticked():
    """picker.js / review.js tick their box only when a Denoise job exists (the preference ticked on another
    project's page starts nothing here); the CPU is asked under the same rule, and a state without a job shows no
    CPU picture even if one exists."""
    for page in ("picker.js", "review.js"):
        with open(os.path.join(os.path.dirname(dn.__file__), "web", page), encoding="utf-8") as f:
            js = f.read()
        assert PAGE_RULE in js and "checked = dn && !!(st && st.job)" in js, page
    src = r"""
const C = require(process.argv[1]); const calls = [];
global.setTimeout = () => 1; global.clearTimeout = () => {};
let job = null, cpu = {state: '', advised: true, est_s: 6};
const dn = true; let dz;
dz = C.control({job: '002_motionctf', el: null, viewer: 'v1', on: () => dn && !!(dz && dz.state() && dz.state().job),
  api: async (p, b) => { if (p.includes('/denoise/cpu')) { calls.push(b); return {queued: b.stems}; }
                         if (p.includes('/denoise/want')) return {ok: true};
                         return {mc: '002_motionctf', job, has: false, cpu}; }});
(async () => {
  await dz.update('m1', 'm2'); await dz.poll(); const none = calls.length;
  cpu = {state: '', has: true, est_s: 6}; await dz.poll(); const noJobHas = dz.info().has;
  // a job-less state with the "on" rule ignored (on: always): still no request, no picture claimed
  const d2 = C.control({job: '002_motionctf', el: null, on: () => true, api: async (p, b) => {
    if (p.includes('/denoise/cpu')) { calls.push(b); return {queued: b.stems}; }
    return {mc: '002_motionctf', job: null, has: false, cpu: {state: '', advised: true}}; }});
  await d2.update('m1', 'm2');
  job = {name: '005_denoise_quick', status: 'queued', phase: 'queued', quick: true}; cpu = {state: '', advised: true, est_s: 6};
  await dz.poll(); await dz.poll();
  process.stdout.write(JSON.stringify({none, noJobHas, calls: calls.length}));
})();
"""
    r = subprocess.run([NODE, "-e", src, JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d == dict(none=0, noJobHas=False, calls=1)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_a_queued_picture_is_polled_for_and_a_lost_request_sent_again():
    """denoiseui control: the POST is awaited and its queued stems keep the page polling every CPU_POLL_MS until the
    picture exists, also when no Denoise job is active (one finished before these micrographs); a request the server
    no longer shows (restart, evicted) is sent again after CPU_LOST_MS."""
    src = r"""
const C = require(process.argv[1]); const delays = [], calls = []; let t = 0;
global.setTimeout = (f, ms) => { delays.push(ms); return delays.length; }; global.clearTimeout = () => {};
let cpu = {state: '', advised: true, est_s: 6};
const job = {name: '005_denoise_mics', status: 'finished', gain_db: 1};
const c = C.control({job: '002_motionctf', el: null, viewer: 'v1', now: () => t, on: () => true,
  api: async (p, b) => { if (p.includes('/denoise/cpu')) { calls.push([t, b.stems]); await new Promise(r => setImmediate(r)); return {queued: b.stems, est_s: 6}; }
                         return {mc: '002_motionctf', job, has: false, cpu}; }});
(async () => {
  await c.update('m1', 'm2'); const d0 = delays.slice(-1)[0];
  t = 1500; await c.poll(); const d1 = delays.slice(-1)[0];       // (the server lost it: state '' - not yet 3 s)
  t = 4000; await c.poll(); const lost = calls.length;            // (now sent again)
  cpu = {state: 'running', advised: false, est_s: 6}; t = 5500; await c.poll();
  cpu = {state: '', has: true, est_s: 6}; t = 9000; const n = delays.length; await c.poll();
  process.stdout.write(JSON.stringify({d0, d1, lost, after: delays.length - n, calls}));
})();
"""
    r = subprocess.run([NODE, "-e", src, JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["d0"] == 1500 and d["d1"] == 1500 and d["lost"] == 2 and d["after"] == 0
    assert d["calls"][0] == [0, ["m1", "m2"]] and d["calls"][1][0] == 4000


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_a_failing_request_is_said_and_backed_off():
    """A POST that keeps failing: the line says so, and it is sent again after 5 s, 10 s, 20 s ... - not every poll;
    with the switch off the message goes."""
    src = r"""
const C = require(process.argv[1]); const delays = [], calls = []; let t = 0;
global.setTimeout = (f, ms) => { delays.push(ms); return delays.length; }; global.clearTimeout = () => {};
const job = {name: '005_denoise_quick', status: 'queued', phase: 'queued', quick: true};
let on = true;
const c = C.control({job: '002_motionctf', el: null, viewer: 'v1', now: () => t, on: () => on,
  api: async (p, b) => { if (p.includes('/denoise/cpu')) { calls.push(t); throw new Error('409 another project is open'); }
                         if (p.includes('/denoise/want')) return {ok: true};
                         return {mc: '002_motionctf', job, has: false, cpu: {state: '', advised: true, est_s: 6}}; }});
(async () => {
  await c.update('m1', 'm2');
  for (let i = 1; i <= 40; i++) { t = i * 1000; await c.poll(); }
  const text = c.info().text; on = false; await c.update('m3', 'm4');
  process.stdout.write(JSON.stringify({calls, text, off: c.info().text}));
})();
"""
    r = subprocess.run([NODE, "-e", src, JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["calls"] == [0, 5000, 15000, 35000]
    assert "CPU denoising could not be asked for: 409 another project is open" in d["text"]
    assert "could not be asked for" not in d["off"]                   # (unticked: nothing asked, nothing said)

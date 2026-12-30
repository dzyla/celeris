# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Background threads never outlive their job or the interpreter inside torch or a file write (celeris/bgthreads.py).

A daemon thread still in a torch call when Python finalises is ended by pthread_exit at its next GIL take, through the
call's noexcept GIL-release destructor: the process aborts ("terminate called without an active exception", exit 134)
after its work is done - on the CPU too. Each test below runs the case in a subprocess (CELERIS_DEVICE=cpu) with the
background work made long on purpose and checks a clean exit (and, where the thread writes, no file left behind or
written after its job ended). Each failed before its fix."""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# a background step that is torch work for `secs` seconds (long enough to be inside it when the main thread ends)
BUSY = textwrap.dedent("""
    import signal as _sig
    # (Ctrl+C as in a terminal: a pytest started in the background from a non-interactive shell - nohup, an ssh
    # command ending in & - has SIGINT ignored, and its children inherit that; the cases that interrupt themselves
    # then ran to the end with no KeyboardInterrupt)
    _sig.signal(_sig.SIGINT, _sig.default_int_handler)
    import time as _t, torch as _torch
    def busy(secs):
        x = _torch.randn(768, 768)
        t = _t.time()
        while _t.time() - t < secs:
            _torch.fft.fft2(x)
    def sigint():
        import os as _os, signal as _s
        if _os.name == "nt":                 # (os.kill there ends the process at once, whatever the signal)
            _s.raise_signal(_s.SIGINT)
        else:
            _os.kill(_os.getpid(), _s.SIGINT)
""")


def run_script(tmp_path, body: str, timeout: float = 600):
    script = tmp_path / "case.py"
    script.write_text(BUSY + textwrap.dedent(body), encoding="utf-8")
    env = dict(os.environ, CELERIS_DEVICE="cpu",
               PYTHONPATH=os.pathsep.join([ROOT, HERE, os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=timeout, env=env,
                       cwd=str(tmp_path))
    return r


def clean_exit(r, marker="DONE"):
    assert marker in r.stdout, (r.returncode, r.stdout[-2000:], r.stderr[-3000:])
    assert r.returncode == 0, (r.returncode, r.stderr[-3000:])
    for bad in ("terminate called", "Fatal Python error", "Segmentation fault", "core dumped"):
        assert bad not in r.stderr, r.stderr[-3000:]


def test_bgthreads_atexit_stops_and_joins_a_torch_thread(tmp_path):
    """The mechanism: a watched daemon thread in torch calls is stopped and joined at exit (clean exit); the same thread
    unwatched aborts the process - the defect every fix below removes."""
    body = """
    import threading
    from celeris import bgthreads
    stop = threading.Event()
    def work():
        while not stop.is_set():
            busy(0.05)
    th = {watched}
    _t.sleep(0.5)
    print("DONE", flush=True)
    """
    r = run_script(tmp_path, body.format(watched='bgthreads.start(work, name="w", stop=stop.set)'))
    clean_exit(r)
    if not sys.platform.startswith("linux"):         # (the control is glibc's pthread_exit with this Python and torch)
        return
    r = run_script(tmp_path, body.format(watched='threading.Thread(target=work, daemon=True); th.start()'))
    assert r.returncode != 0 and "terminate called" in r.stderr, (r.returncode, r.stderr[-2000:])


def _particle_star(d, n=240, box=32, apix=4.0, seed=0):
    """A RELION particles.star over one .mrcs of noisy blobs (no CTF): enough for a few CPU Class2D iterations."""
    import mrcfile
    import pandas as pd
    from celeris.star import write_star
    rng = np.random.default_rng(seed)
    r = np.arange(box) - box // 2
    blob = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * 4.0 ** 2)).astype(np.float32)
    img = blob[None] + 0.5 * rng.standard_normal((n, box, box)).astype(np.float32)
    os.makedirs(d, exist_ok=True)
    with mrcfile.new(os.path.join(d, "parts.mrcs")) as f:
        f.set_data(img)
        f.voxel_size = apix
    rows = [dict(rlnImageName=f"{i + 1:06d}@parts.mrcs", rlnMicrographName=f"mic{i // 60}.mrc",
                 rlnCoordinateX=100.0 + 10 * (i % 60), rlnCoordinateY=100.0, rlnOpticsGroup=1) for i in range(n)]
    optics = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1], rlnImagePixelSize=[apix],
                               rlnImageSize=[box], rlnImageDimensionality=[2], rlnMicrographPixelSize=[1.0]))
    path = os.path.join(d, "particles.star")
    write_star(path, dict(optics=optics, particles=pd.DataFrame(rows)))
    return path


def test_class2d_live_snapshot_ends_with_its_job(tmp_path):
    """Class2D's live.json snapshot thread (jobs.run_class2d, torch work) is joined when the job ends: before, a
    snapshot under way when the job returned went on into the interpreter's exit (abort, exit 134) and wrote live.json
    back after the job had removed it (a finished job with a 'running' live view)."""
    star = _particle_star(str(tmp_path / "data"))
    body = f"""
    import os, threading
    from celeris import gallery, session
    from celeris.importparticles import ImportParticlesSettings, import_job, run_import
    from celeris.jobs import new_job, run_class2d
    from celeris.project import Project
    quiet = lambda *a, **k: None
    prj = Project({str(tmp_path / "prj")!r})
    ij = import_job(prj, ImportParticlesSettings(path={star!r}, particle_a=60, invert="no", ctf="none"))
    run_import(prj, ij, log=quiet)
    ex = prj.job(prj.job(ij.id).params["particles"])
    entered = threading.Event()
    def slow_snapshot(c, job, t0):
        entered.set()
        busy(4.0)
        return dict(fake=True)
    gallery.live_classes = slow_snapshot
    orig = session.Session.classify
    def classify(self, *a, **k):
        r = orig(self, *a, **k)
        assert entered.wait(30), "no snapshot taken"
        return r
    session.Session.classify = classify
    j = new_job(prj, "Class2D", {{"particles": ex.id}}, dict(n_classes=2, diameter_a=80, max_res_a=12.0, seeds=1,
                                                            scratch="off", gpus="0"))
    run_class2d(prj, j, log=quiet)
    live = os.path.join(prj.job(j.id).path, "live.json")
    print("DONE", prj.job(j.id).status, flush=True)
    open({str(tmp_path / "live_path")!r}, "w").write(live)
    """
    r = run_script(tmp_path, body)
    clean_exit(r)
    assert "DONE finished" in r.stdout
    live = (tmp_path / "live_path").read_text(encoding="utf-8")
    assert not os.path.exists(live), "live.json written after the job ended"


def test_templatematch_error_stops_its_search_workers(tmp_path):
    """A TemplateMatch job that fails while its search workers are still searching (here: writing the first micrograph's
    picks fails) stops and joins them before the error leaves the job: before, the worker went on searching the next
    micrograph into the interpreter's exit (abort, exit 134, instead of the job's own error)."""
    body = f"""
    import mrcfile, numpy as np
    from celeris import pipeline as pl, preprocess as pp, tm2d
    from celeris.project import Project
    from test_tm2d import atoms_map
    apix = 1.5
    mp = {str(tmp_path / "template.mrc")!r}
    with mrcfile.new(mp) as f:
        f.set_data(atoms_map().astype(np.float32))
        f.voxel_size = apix
    rng = np.random.default_rng(4)
    paths = []
    for k in range(3):
        p = {str(tmp_path / "raw")!r} + f"/mov_{{k:03d}}.tif"
        import os
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(rng.bytes(4096 + k))
        paths.append(p)
    prj = Project({str(tmp_path / "prj")!r})
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, dose_total=40, kv=300.0, cs_mm=2.7, amp_contrast=0.07,
                                                   figures="none"))
    for mid in prj.movies()["id"]:
        mid = int(mid)
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, rng.standard_normal((240, 240)).astype(np.float32), apix, "float32")
        prj.add_micrograph(mc, mid, path, apix, (240, 240), pp.CTFFit(12000.0, 12000.0, 0.0, 6.0, 1.0, {{}}))
    pl.finish(prj, mc)
    import threading
    calls, second = [], threading.Event()
    def slow_search(self, img, apix, du, dv, ang, log=None, progress=None, membranes=None, phase_deg=0.0):
        calls.append(1)
        if len(calls) == 2:
            second.set()
        busy(4.0)
        return {{"threshold": 0.0}}            # (the job reads the search's own threshold)
    tm2d.Search.run = slow_search
    def failing_write(*a, **k):                   # (once the worker is in the next micrograph's search)
        assert second.wait(30)
        raise RuntimeError("picks not written: disk full")
    tm2d.write_micrograph = failing_write
    s = tm2d.TemplateMatchSettings(template_file=mp, res_a=5.0, angle_step=8.0, psi_step=8.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, sieve_res_a=6.0, sieve_step=10.0, sieve_z=3.0,
                                   diameter_a=60.0, template_box_a=80.0, figures="none", decoy_share=0.0,
                                   threshold_by="z")
    tj = tm2d.templatematch_job(prj, mc, None, s)
    try:
        tm2d.run_templatematch(prj, tj, log=lambda *a, **k: None)
    except RuntimeError as e:
        print("DONE", e, flush=True)
    """
    r = run_script(tmp_path, body)
    clean_exit(r)
    assert "disk full" in r.stdout


def test_live_maps_writer_ends_with_its_job(tmp_path):
    """live.live_maps: the writer thread ends with the job and writes nothing after it. Before, a write slower than the
    end marker's 5 s put (a big map on a slow disk) with a snapshot waiting behind it made the put time out: the writer
    wrote that snapshot after the job had removed live/ (live maps of a finished job) and then waited for ever."""
    import threading
    import time
    import torch
    from types import SimpleNamespace
    from celeris import abinitio, live
    started = threading.Event()

    class SlowProject:
        def write_mrc(self, path, m, apix):
            started.set()
            time.sleep(16.0)                         # longer than the old end marker's put (5 s) + join (10 s)
            with open(path, "wb") as fh:
                fh.write(np.asarray(m, np.float32).tobytes())

    job = SimpleNamespace(path=str(tmp_path / "job"), name="j001", out=lambda n: str(tmp_path / "job" / n))
    os.makedirs(job.path)
    before = {t.ident for t in threading.enumerate()}
    with live.live_maps(SlowProject(), job, every_s=0.0, size=8):
        m = [torch.zeros(8, 8, 8)]
        abinitio.LIVE("refine", 1, 5, m, [10.0], 2.0)
        assert started.wait(10)
        abinitio.LIVE("refine", 2, 5, m, [9.0], 2.0)  # (waits behind the slow write)
    ours = [t for t in threading.enumerate() if t.ident not in before and t.name == "live3d"]
    assert not ours, "the live map writer is still running after its job"
    time.sleep(0.5)
    assert not os.path.exists(live.live_dir(job)), os.listdir(live.live_dir(job))


def test_map_devices_interrupted_waits_for_its_workers(tmp_path):
    """multigpu.map_devices interrupted on the calling thread (a signal's exception - the cluster node runner turns
    SIGTERM into one - or Ctrl+C) stops its workers after their unit and waits for them: before, they went on in torch
    into the interpreter's exit (abort, exit 134). Two CPU workers stand in for two GPUs (CELERIS_FAKE_DEVICES)."""
    body = """
    import os, signal, threading
    os.environ["CELERIS_FAKE_DEVICES"] = "2"
    from celeris import gpu, multigpu
    devs = gpu.job_devices("all")
    assert len(devs) == 2
    inside = threading.Barrier(3, timeout=30)
    def work(dev, x):
        if x < 2:
            inside.wait()
        busy(3.0)
        return x
    def interrupt():
        inside.wait()
        _t.sleep(0.3)
        sigint()
    threading.Thread(target=interrupt, daemon=True).start()
    try:
        multigpu.map_devices(devs, list(range(10)), work)
    except KeyboardInterrupt:
        print("DONE interrupted", flush=True)
    """
    r = run_script(tmp_path, body)
    clean_exit(r)


def test_stop_all_waits_for_the_os_threads_of_threads_already_ended(monkeypatch):
    """Thread.join / is_alive say a thread has ended once Python releases its state lock; the OS thread still runs its
    native teardown (torch's thread-local destructors take the GIL), and an interpreter finalising then aborts. stop_all
    waits for the OS threads of every watched thread - also one already ended in Python, or dropped from the watch list
    after it ended (the movie chain aborted in about 1 of 10 runs when only live ones were waited for)."""
    import threading
    from celeris import bgthreads
    a = bgthreads.start(lambda: None, name="ended-a")
    a.join()
    b = bgthreads.start(lambda: None, name="ended-b")   # (watching b drops the ended a: its id kept apart)
    b.join()
    seen = {}

    def fake_wait_gone(threads, timeout=bgthreads.GONE_S, ids=()):
        seen["threads"] = list(threads)
        seen["ids"] = list(ids)
    monkeypatch.setattr(bgthreads, "wait_gone", fake_wait_gone)
    bgthreads.stop_all(timeout=5)
    assert b in seen["threads"] and a.native_id in seen["ids"]
    real = threading.Thread(target=lambda: None)
    real.start()
    real.join()
    import time
    t0 = time.monotonic()
    monkeypatch.undo()
    bgthreads.wait_gone([real])                         # (Linux: returns once /proc/self/task/<id> is gone)
    assert time.monotonic() - t0 < bgthreads.GONE_S + 0.5
    if os.path.isdir("/proc/self/task"):
        assert not os.path.exists(f"/proc/self/task/{real.native_id}")


def test_movie_chain_interrupted_waits_for_its_gpu_workers(tmp_path):
    """pipeline._run on several devices (one worker thread each) interrupted on the calling thread - the cluster node
    runner's SIGTERM exception, Ctrl+C - stops its workers after their movie and waits for them (and for the movie
    reader): before, they went on in torch into the interpreter's exit (abort, exit 134)."""
    pytest.importorskip("tifffile")
    body = f"""
    import os, signal, threading
    os.environ["CELERIS_FAKE_DEVICES"] = "2"
    from celeris import pipeline as pl
    from test_multigpu import _chain, _movies
    paths = _movies({str(tmp_path)!r}, 6)
    prj, jobs = _chain({str(tmp_path / "prj")!r}, paths, "all", ctf="none")
    inside = threading.Barrier(3, timeout=60)
    def slow_motion(project, mc, i, frames=None, log=print, figures=None, io=None):
        try:
            inside.wait()
        except threading.BrokenBarrierError:
            pass
        busy(3.0)
        raise ValueError("not this movie")            # (skipped: the run goes on to the next)
    pl.process_movie_motion = slow_motion
    def interrupt():
        inside.wait()
        _t.sleep(0.3)
        sigint()
    threading.Thread(target=interrupt, daemon=True).start()
    try:
        pl.run(prj, jobs, log=lambda *a, **k: None)
    except KeyboardInterrupt:
        print("DONE interrupted", flush=True)
    """
    r = run_script(tmp_path, body)
    clean_exit(r)
    assert "leaked shared_memory" not in r.stderr, r.stderr[-2000:]     # (decoded movies all freed)


def test_node_sampler_stop_waits_for_its_write(tmp_path, monkeypatch):
    """monitor.NodeSampler.stop ends the sampler and waits for a write under way: the node runner removes its work
    folder and exits right after, and before, a write cut there left resources.json.part<pid> beside the record (and a
    sampler thread running into the exit)."""
    import threading
    import time
    from celeris import monitor
    path = str(tmp_path / "resources.json")
    s = monitor.NodeSampler(path, interval=0.05, keep=3)
    writing = threading.Event()
    real = s.write

    def slow_write():
        writing.set()
        time.sleep(1.5)
        real()
    monkeypatch.setattr(s, "write", slow_write)
    s.start()
    assert writing.wait(10)
    s.stop()
    th = [t for t in threading.enumerate() if t.name == "node-monitor"]
    assert not th, "the node sampler is still running after stop()"
    assert os.path.exists(path) and not [f for f in os.listdir(tmp_path) if ".part" in f]


def test_model_editing_worker_ends_its_fix_all_run(tmp_path):
    """The model-editing worker (modelzone.serve) ends when its page goes, whatever runs: a fix-all run going on is
    cancelled and waited for (modelzone._end_threads, serve's finally). Left running, it went on in torch into the
    interpreter's exit: the process aborted (exit 134; the same script without _end_threads)."""
    body = f"""
    import torch
    from celeris import fixall, modelzone as mz
    from test_fixall import _engine
    from test_modelrefine import frag, perturbed, synth
    from celeris import modelval as mv
    import numpy as np
    torch.set_num_threads(2)
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    eng = _engine(perturbed(m, 0.6), v, o)
    fixall.start(eng, dict(device="cpu"))
    _t.sleep(1.5)
    assert fixall.running(eng)
    mz._end_threads(eng)
    assert not fixall.running(eng)
    print("DONE", flush=True)
    """
    clean_exit(run_script(tmp_path, body))


def test_mcp_server_end_with_a_job_running(tmp_path):
    """The MCP server ending (its client gone) while a job runs on its background thread: the job cannot be stopped
    between steps, so its jobs are marked failed and the process ends without the interpreter's finalisation
    (mcp_server._end_background) - before, the job's thread was cut in torch at the exit (abort, exit 134) and the
    catalog kept the job "running"."""
    pytest.importorskip("mcp")
    body = f"""
    import threading
    from celeris import mcp_server as ms
    from celeris.project import Project
    prj = Project({str(tmp_path / "prj")!r})
    j = prj.new_job("Class2D", dict(n_classes=2), [], "c")
    prj.set_status(j, "running")
    q = prj.new_job("Class2D", dict(n_classes=2), [], "q")       # (queued behind it in the same chain)
    prj.set_status(q, "queued")
    stop = threading.Event()
    def work():
        while not stop.is_set():
            busy(0.05)
    th = threading.Thread(target=work, daemon=True)
    th.start()
    ms._bg[j.name] = dict(jobs=[j.id, q.id], thread=th, project=prj)
    print("DONE", flush=True)
    ms._end_background(0)
    print("not reached", flush=True)
    """
    r = run_script(tmp_path, body)
    clean_exit(r)
    assert "not reached" not in r.stdout and "marked failed" in r.stderr
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    j, q = prj.job(1), prj.job(2)
    assert j.status == "failed" and "MCP server ended while the job ran" in prj.summary_of(j)["error"]
    assert q.status == "failed" and "before the job started" in prj.summary_of(q)["error"]


def test_dashboard_preview_workers_end_before_the_process(tmp_path):
    """micpreview's workers (the dashboard's micrograph pictures, made with torch when a preview is missing) are
    stopped after their file and waited for at the interpreter's exit: before, a dashboard ended by Ctrl+C while a
    worker made a picture aborted (exit 134)."""
    body = """
    import contextvars
    import threading
    from celeris import micpreview as mp
    entered = threading.Event()
    def slow(*a):
        entered.set()
        busy(3.0)
    mp._ahead = slow
    with mp._cv:
        mp._queue.append((("root", 1, "mic", ".png"), None, None, "mic", ".png", contextvars.copy_context()))
        mp._start()
        mp._cv.notify_all()
    assert entered.wait(30)
    print("DONE", flush=True)
    """
    clean_exit(run_script(tmp_path, body))


def test_dashboard_2d_job_thread_stops_at_exit(tmp_path):
    """The dashboard's 2D page runs a classification on a thread of its process (webapp.App.submit): at the
    interpreter's exit it is asked to stop after its iteration (the classifier's stop_requested) and waited for -
    before, a dashboard ended by Ctrl+C mid-classification aborted (exit 134)."""
    body = f"""
    import threading
    from types import SimpleNamespace
    from celeris import webapp
    st = webapp.App({str(tmp_path / "work")!r})
    clf = SimpleNamespace(stop_requested=False)
    st.session = SimpleNamespace(clf=clf)
    entered = threading.Event()
    def classify():                       # iterations of torch work until asked to stop
        entered.set()
        while not clf.stop_requested:
            busy(0.5)
    st.submit("2d", "run", classify)
    assert entered.wait(30)
    print("DONE", flush=True)
    """
    clean_exit(run_script(tmp_path, body))


def test_cluster_inbox_stop_waits_for_a_merge(tmp_path, monkeypatch):
    """cluster._Inbox.stop ends the node's inbox thread and waits for a merge under way: run_node publishes the last
    catalog copy and removes its work folder right after, and before, a merge could still be writing the copy then."""
    import threading
    import time
    from celeris import cluster
    monkeypatch.setattr(cluster, "INBOX_READ_S", 0.05)
    box = cluster._Inbox(None, str(tmp_path), [1], log=lambda *a: None)
    monkeypatch.setattr(box, "ack", lambda: None)
    merging, merged = threading.Event(), []

    def slow_merge():
        merging.set()
        time.sleep(1.0)
        merged.append(1)
        return False
    monkeypatch.setattr(box, "merge", slow_merge)
    box.start()
    assert merging.wait(10)
    box.stop()
    assert merged and not box.thread.is_alive()


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
@pytest.mark.parametrize("target", ["process", "worker"])
def test_node_runner_signalled_mid_map_devices_writes_exit_json_at_once(tmp_path, target):
    """A cluster node runner sent SIGTERM while map_devices' workers are in a long unit (a Polish movie, a tomography
    series) writes its last catalog copy and exit.json within seconds - before the scheduler's SIGKILL (10-30 s) - and
    the workers are waited for afterwards, at exit (no abort). The interrupt path only halts them: a join there (up to
    120 s per worker) came before the copy and exit.json. target "worker": the signal delivered to a worker thread, as
    the kernel may do with a process-directed signal - the calling thread's wait for results must still let the handler
    run within a second (a wait with no timeout held it until the worker's unit ended)."""
    body = f"""
    import json, os, shutil, signal, sqlite3, threading
    os.environ["CELERIS_FAKE_DEVICES"] = "2"
    from celeris import cluster, gpu, multigpu, scheduler
    from celeris.project import Project
    root = {str(tmp_path / "prj")!r}
    prj = Project(root)
    j = prj.new_job("MaskCreate", {{}}, [], "m")
    cdir = os.path.join(prj.job(j.id).path, "cluster")
    os.makedirs(cdir, exist_ok=True)
    src, dst = sqlite3.connect(os.path.join(root, "project.db")), sqlite3.connect(os.path.join(cdir, "catalog.db"))
    src.backup(dst)
    src.close(); dst.close()
    inside = threading.Barrier(3, timeout=60)
    workers = []
    def fake_run_job(prj, job, log=print, auto_select=False, chain=None):
        devs = gpu.job_devices("all")
        def work(d, x):
            if x < 2:
                workers.append(threading.get_ident())
                inside.wait()
            busy(8.0)
        multigpu.map_devices(devs, list(range(10)), work)
    scheduler.run_job = fake_run_job
    t_sig = [None]
    def killer():
        inside.wait()
        _t.sleep(0.3)
        t_sig[0] = _t.time()
        if {target!r} == "worker":
            signal.pthread_kill(workers[0], signal.SIGTERM)
        else:
            os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=killer, daemon=True).start()
    rc = cluster.run_node(root, j.id, [j.id])
    t_end = _t.time()
    ex = json.load(open(os.path.join(cdir, "exit.json"), encoding="utf-8"))
    assert os.path.exists(os.path.join(cdir, "progress.db"))
    print("DONE", rc, round(t_end - t_sig[0], 2), ex["ok"], ex["error"], flush=True)
    """
    r = run_script(tmp_path, body)
    clean_exit(r)
    line = next(x for x in r.stdout.splitlines() if x.startswith("DONE"))
    _, rc, gap, ok, err = line.split(" ", 4)
    assert rc == "1" and ok == "False" and "SIGTERM" in err, line
    assert float(gap) < 4.0, f"exit.json {gap} s after the signal (workers in an 8 s unit)"


def test_engine_exit_hook_imports_nothing_without_a_loader(tmp_path):
    """engine._stop_loaders_at_exit imported bgthreads at exit even with no loader running: after `celeris uninstall`
    had removed the package's files, every uninstall ended with an ImportError traceback."""
    code = ("import sys, shutil, celeris, celeris.engine\n"
            "sys.modules.pop('celeris.bgthreads', None)\n"
            "import celeris as c; c.__dict__.pop('bgthreads', None)\n"
            "sys.meta_path.insert(0, type('Gone', (), {'find_spec': staticmethod(lambda n, *a: (_ for _ in ()).throw("
            "ImportError(n)) if n == 'celeris.bgthreads' else None)})())\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr[-2000:]

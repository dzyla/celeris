# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A 3D job never finishes silently at a smaller box because other programs held the GPU's memory
(engine.box_for_memory): an InitialModel on a shared 24 GB card found 0.0 GB to plan with in its last stage, made its
maps at 32 px instead of 96 and finished at 22.7 A as a normal job. Now a box that only other processes' memory keeps
down is waited for (CELERIS_GPU_MEMORY_WAIT_S), then refused with what holds the memory; a box the GPU cannot hold
even alone is still taken and said in the summary (box_reduced, 0.0 GB included). Fakes of the memory readings, so it
runs on the CPU: the job tests run a small simulated InitialModel (~30 s).

    CELERIS_DEVICE=cpu pytest -q tests/test_gpu_memory_box.py
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import engine, gpu, jobs

GB = 1e9
CPU = torch.device("cpu")


def _need(b):                   # working_box's rule for one model (n_acc 2, n_ft 2), in bytes of free memory
    return ((2 * 160 + 2 * 64 + 320) * b ** 3 + 1.5e9) / 0.85


def _seq(*vals):
    """A reading returning vals in turn, the last one from then on; .calls counts the readings."""
    it = list(vals)

    def read(*_):
        read.calls += 1
        return it.pop(0) if len(it) > 1 else it[0]
    read.calls = 0
    return read


class _Clock:
    """engine's wait clock: _sleep advances it (nothing sleeps); .caps counts cap_memory calls."""

    def __init__(self, monkeypatch):
        self.t, self.caps = 0.0, 0
        monkeypatch.setattr(engine, "_clock", lambda: self.t)
        monkeypatch.setattr(engine, "_sleep", self.sleep)
        monkeypatch.setattr(engine, "cap_memory", self.cap)
        monkeypatch.setattr(engine, "gpu_others", lambda dev: (21.3 * GB, ["pid 4242 python (someone) 21.3 GB"]))

    def sleep(self, s):
        self.t += s

    def cap(self, dev, floor=0.0):
        self.caps += 1


KW = dict(smallest=32, dev=CPU, what="the 3D working box", box_a=340.0)


def test_box_fits_or_the_gpu_alone_is_too_small_no_wait(monkeypatch):
    c = _Clock(monkeypatch)
    monkeypatch.setenv("CELERIS_GPU_MEMORY_WAIT_S", "600")
    alone = _seq(99 * GB)
    assert engine.box_for_memory(96, _need, _seq(20 * GB), alone, log=lambda *a: None, **KW) == (96, 20 * GB)
    assert alone.calls == 0                                   # (box fits: nothing else read)
    # the card itself cannot hold box 96 (no other process to wait for): the smaller box, at once
    b, free = engine.box_for_memory(96, _need, _seq(2.3 * GB), lambda f: f, log=lambda *a: None, **KW)
    assert 32 < b < 96 and _need(b) <= 2.3 * GB < _need(b + 2) and c.t == 0 and c.caps == 0


def test_memory_held_by_others_is_waited_for(monkeypatch):
    c = _Clock(monkeypatch)
    monkeypatch.setenv("CELERIS_GPU_MEMORY_WAIT_S", "600")
    logs = []
    read = _seq(0.0, 0.0, 19 * GB)                              # freed at the third reading
    b, free = engine.box_for_memory(96, _need, read, lambda f: max(f, 20 * GB), log=logs.append, **KW)
    assert (b, free) == (96, 19 * GB) and read.calls == 3 and c.t == 2 * engine.GPU_MEMORY_POLL_S
    assert c.caps == 1                                        # the allocator's limit set again after the wait
    # the target is kept: a reading of the others that fails meanwhile (0 seen) is no reason to take the smaller box
    c.t = 0.0
    monkeypatch.setenv("CELERIS_GPU_MEMORY_WAIT_S", "30")
    with pytest.raises(engine.GpuMemoryShort):
        engine.box_for_memory(96, _need, _seq(0.0), _seq(20 * GB, 0.0), log=lambda *a: None, **KW)
    assert "waiting up to 10 min" in logs[0] and "rather than working at 32 px" in logs[0] and "pid 4242" in logs[0]


def test_memory_held_by_others_past_the_wait_is_refused(monkeypatch):
    c = _Clock(monkeypatch)
    for wait in ("0", "60"):
        monkeypatch.setenv("CELERIS_GPU_MEMORY_WAIT_S", wait)
        c.t = 0.0
        with pytest.raises(engine.GpuMemoryShort) as e:
            engine.box_for_memory(96, _need, _seq(0.0), lambda f: 20 * GB, hint=", or set max_box", log=lambda *a: None,
                                  **KW)
        assert c.t == float(wait)                             # waited the whole time, no longer
        m = str(e.value)
        assert m.startswith("Not enough free GPU memory: the 3D working box 96 px (Nyquist 7.1 A) needs")
        assert "stopped rather than work at 32 px (Nyquist 21.2 A)" in m and "pid 4242" in m and m.endswith("max_box.")
        assert ("after waiting 1 min" in m) == (wait == "60")
        assert "out of memory" not in m.lower()               # (never read as an out-of-memory step by refine_particles)
    assert c.caps == 0


def test_allocator_limit_after_a_wait_not_below_the_planned_box(monkeypatch):
    """cap_memory's floor: a second reading that another process's moment of use lowered does not cap the allocator
    below what the box was planned with; CELERIS_VRAM_GB still binds."""
    got = []
    monkeypatch.setattr(gpu, "is_gpu", lambda dev: True)
    monkeypatch.setattr(gpu, "total_memory", lambda dev: int(24 * GB))
    monkeypatch.setattr(gpu, "mem_get_info", lambda dev: (int(1 * GB), int(24 * GB)))
    monkeypatch.setattr(gpu, "memory_reserved", lambda dev=None: int(2 * GB))
    monkeypatch.setattr(gpu, "set_memory_fraction", lambda f, dev: got.append(f))
    monkeypatch.delenv("CELERIS_VRAM_GB", raising=False)
    monkeypatch.delenv("CELERIS_GPU_SHARE", raising=False)
    engine.cap_memory(CPU)                                  # others hold 21 GB: the 0.2 floor of the fraction
    engine.cap_memory(CPU, floor=10 * GB)
    monkeypatch.setenv("CELERIS_VRAM_GB", "8")
    engine.cap_memory(CPU, floor=10 * GB)
    assert got == [0.2, pytest.approx(10 / 24), pytest.approx(8 / 24)]


def test_wait_setting(monkeypatch):
    for v, want in (("", 900.0), ("0", 0.0), ("30", 30.0), ("-5", 0.0), ("inf", 900.0), ("1e999", 900.0),
                    ("nan", 900.0), ("x", 900.0)):
        monkeypatch.setenv("CELERIS_GPU_MEMORY_WAIT_S", v)
        assert engine.gpu_memory_wait_s() == want, v


def test_only_memory_attributed_to_other_processes_counts(monkeypatch):
    """24 GB card, 1 GB free, this process holds 2 GB: what nvidia-smi attributes to other compute processes (>= 1 GB,
    not desktop programs, not this process's tree) is counted free; memory no process accounts for is not."""
    from celeris import gpulock
    monkeypatch.setattr(gpu, "is_gpu", lambda dev: True)
    monkeypatch.setattr(gpu, "kind", lambda: "cuda")
    monkeypatch.setattr(gpu, "uuid", lambda i: "1a2b")              # (torch's form; nvidia-smi's has "GPU-")
    monkeypatch.setattr(gpu, "_index", lambda dev: torch.device("cuda", 0))
    monkeypatch.setattr(gpu, "mem_get_info", lambda dev: (int(1 * GB), int(24 * GB)))
    monkeypatch.setattr(gpu, "memory_reserved", lambda dev=None: int(2 * GB))
    monkeypatch.delenv("CELERIS_VRAM_GB", raising=False)
    monkeypatch.delenv("CELERIS_GPU_SHARE", raising=False)
    import os
    names = {101: "python", 102: "Xorg", 103: "python"}
    monkeypatch.setattr(gpulock, "_process_info", lambda pid: dict(pid=pid, name=names.get(pid, "python"), user="u"))
    procs = [dict(pid=101, mem_gb=12.0), dict(pid=102, mem_gb=3.0), dict(pid=103, mem_gb=0.5),
             dict(pid=os.getpid(), mem_gb=2.0)]
    monkeypatch.setattr(gpulock, "gpu_table", lambda max_age=0: [dict(uuid="GPU-1a2b", procs=procs)])
    held, txt = engine.gpu_others(CPU)
    assert held == 12.0 * 2 ** 30 and len(txt) == 1 and txt[0] == "pid 101 python (u) 12.9 GB"
    assert engine.gpu_free(CPU) == 0
    assert engine.gpu_free_alone(CPU, 0.0) == int(1 * GB + held) - int(2.4 * GB)
    monkeypatch.setenv("CELERIS_GPU_SHARE", "2")     # a shared slot: its own budget caps it
    assert engine.gpu_free_alone(CPU, 0.0) == (int(24 * GB) - int(2.4 * GB)) // 2 - int(2 * GB)
    # nothing attributed: no process listed (WSL), this process not among them (another PID namespace, CUDA MPS),
    # AMD's sysfs rows, a MIG slice
    for rows in ([dict(uuid="GPU-1a2b", procs=[])], [dict(uuid="GPU-1a2b", procs=procs[:3])],
                 [dict(uuid="GPU-1a2b", procs=procs, vendor="amd")]):
        monkeypatch.setattr(gpulock, "gpu_table", lambda max_age=0, rows=rows: rows)
        assert engine.gpu_others(CPU) == (0.0, []) and engine.gpu_free_alone(CPU, 0.0) == 0.0
    monkeypatch.setattr(gpulock, "gpu_table", lambda max_age=0: [dict(uuid="MIG-1a2b", procs=procs)])
    monkeypatch.setattr(gpu, "uuid", lambda i: "MIG-1a2b")
    assert engine.gpu_others(CPU) == (0.0, [])
    monkeypatch.setattr(gpu, "kind", lambda: (_ for _ in ()).throw(RuntimeError("no backend")))
    assert engine.gpu_others(CPU) == (0.0, [])                     # (a failing probe: nothing, never an error)


def test_working_box_waits_refuses_reports_and_bounds(monkeypatch):
    _Clock(monkeypatch)
    clf = SimpleNamespace(bmax=96, box_a=340.0, dev=CPU, box_capped=None)
    monkeypatch.setenv("CELERIS_GPU_MEMORY_WAIT_S", "0")
    monkeypatch.setattr(ab, "_box_free", lambda dev: 0.0)
    monkeypatch.setattr(ab, "_box_alone", lambda dev, f: 20 * GB)
    with pytest.raises(engine.GpuMemoryShort):
        ab.working_box(clf, 2, 2, log=lambda *a: None)
    # a box the caller asks no more than (elastic maps to map_res_a): sized and recorded against it
    monkeypatch.setattr(ab, "_box_free", lambda dev: _need(48) + 1)
    assert ab.working_box(clf, 2, 2, log=lambda *a: None, upto=48) == 48 and clf.working_box_cut is None
    monkeypatch.setattr(ab, "_box_free", lambda dev: 0.0)
    monkeypatch.setattr(ab, "_box_alone", lambda dev, f: f)      # the GPU alone too small: box 32, reported
    assert ab.working_box(clf, 2, 2, log=lambda *a: None) == 32
    from celeris.refinecore import reduced_box_note, reduced_box_summary
    s = reduced_box_summary({}, reduced_box_note(clf))
    assert s["box_reduced"]["working_box"] == 32 and s["box_reduced"]["gpu_gb"] == 0.0
    assert "do not fit the 0 GB of GPU memory" in s["warnings"][0]


# ------------------------------------------------------------------ the job, end to end (small simulated data set)
BOX, APIX, N, DIAM = 48, 4.0, 400, 120.0


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.engine import Optics, ctf_2d, freqs
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("membox")
    g = torch.Generator().manual_seed(3)
    c = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    truth = torch.zeros(BOX, BOX, BOX)
    r_ = np.random.default_rng(1)
    for _ in range(8):
        p, s = r_.uniform(-8, 8, 3), r_.uniform(1.5, 3.0)
        truth += torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    V = ab.Volume(BOX, "cpu")
    V.set_real(truth)
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = 15000.0
    ctf_p[:, 4], ctf_p[:, 5] = 150.0, 1
    fy, fx = freqs(BOX, "cpu")
    cf = ctf_2d(ctf_p, Optics(300.0, 2.7, 0.1), fy, fx, BOX * APIX)
    im = torch.fft.irfft2(V.project(A) * cf, s=(BOX, BOX), norm="forward")
    im = (im / float(im.std()) + 1.0 * torch.randn(im.shape, generator=g)).numpy()
    prj = Project(str(tmp / "prj"))
    f = tmp / "raw" / "mov_000.tif"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(np.random.default_rng(0).bytes(4096))
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none"))
    mid = int(prj.movies()["id"].iloc[0])
    prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (8192, 8192),
                       pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=DIAM),
                     [mc], "sim")
    k = np.arange(N)
    xy = np.stack([200.0 + 300.0 * (k % 20), 200.0 + 300.0 * (k // 20)], 1)
    prj.add_particles(ex, mid, xy, im, APIX, columns=dict(score=np.ones(N)))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    return dict(prj=prj, ex=ex)


def _job(sim, label):
    s = jobs.InitialModelSettings(diameter_a=DIAM, max_res_a=8.0, sgd_rounds=4, sgd_starts=1, seed=0)
    return jobs.initial_model_job(sim["prj"], sim["ex"], s, label=label)


def test_initial_model_refused_when_others_hold_the_memory(sim, monkeypatch):
    """The reported case: 0.0 GB available in the last stage while the card alone holds the box - before, maps at 32 px
    and a finished job; now the job stops with the reason, never finished."""
    _Clock(monkeypatch)
    monkeypatch.setenv("CELERIS_GPU_MEMORY_WAIT_S", "0")
    monkeypatch.setattr(ab, "_box_free", lambda dev: 0.0)
    monkeypatch.setattr(ab, "_box_alone", lambda dev, f: 20 * GB)
    j = _job(sim, "refused")
    with pytest.raises(engine.GpuMemoryShort, match="the 3D working box 48 px .* stopped rather than work at 32 px"):
        jobs.run_initial_model(sim["prj"], j, log=lambda *a: None)
    assert sim["prj"].job(j.id).status != "finished"


def test_initial_model_waits_and_works_at_the_full_box(sim, monkeypatch):
    c = _Clock(monkeypatch)
    monkeypatch.setenv("CELERIS_GPU_MEMORY_WAIT_S", "600")
    read = _seq(0.0, 20 * GB)
    monkeypatch.setattr(ab, "_box_free", read)
    monkeypatch.setattr(ab, "_box_alone", lambda dev, f: 20 * GB)
    logs = []
    j = _job(sim, "waited")
    summ = jobs.run_initial_model(sim["prj"], j, log=logs.append)
    assert sim["prj"].job(j.id).status == "finished" and read.calls == 2
    assert c.caps == 2                      # (the loader's, and the limit set again after the wait)
    assert "box_reduced" not in summ and any("waiting up to 10 min" in str(x) for x in logs)
    assert summ["box"] == 48 and any(str(x).startswith("[3d] ab initio from the SGD map") and "working box 48 (" in str(x)
                                     for x in logs)


def test_initial_model_on_a_gpu_too_small_says_so(sim, monkeypatch):
    """Nothing to wait for (the card alone cannot hold the box): the smaller box, and the summary says it (with 0.0 GB
    to plan with the warning named no cause before)."""
    monkeypatch.setattr(ab, "_box_free", lambda dev: 0.0)
    monkeypatch.setattr(ab, "_box_alone", lambda dev, f: f)
    j = _job(sim, "small")
    summ = jobs.run_initial_model(sim["prj"], j, log=lambda *a: None)
    assert summ["box_reduced"]["working_box"] == 32 and summ["box_reduced"]["box"] == 48 and summ["box"] == 32
    w = [x for x in summ["warnings"] if x.startswith("Maps made at 32 px")]
    assert w and "GPU memory" in w[0]

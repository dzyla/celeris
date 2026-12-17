# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Polish's faster forms give the plain forms' numbers: the track fit on the band's box with separable phase ramps
(_TrackBand, _fit_tracks_box) against _fit_tracks on the band's frequencies; the cut's separable sub-pixel ramp against
one complex exponential per frequency; the real frames _stored_frames keeps against motion correction's spectra."""
from typing import Any
import math
import threading

import numpy as np
import pytest
import torch

from celeris import gpu, hostcpu
from celeris import polish as po
from celeris import preprocess as pp
from celeris.engine import freqs


def _case(dev, bi=96, n=12, B=5, box_a=90.0, max_res=3.5, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    fy, fx = freqs(bi, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= box_a / max_res)
    herm = torch.where(fx[None, :].expand_as(kr) > 0, 2.0, 1.0)
    shell = torch.round(kr).long().clamp(max=bi // 2)
    wl_full = (torch.rand(n, bi // 2 + 1, generator=g) + 0.5).to(dev)[:, shell] * herm[None]
    ref = (torch.randn(B, bi, bi // 2 + 1, generator=g, dtype=torch.complex64).to(dev) * torch.exp(-kr / 15))
    basis = po._basis(n, dev)
    ctrue = (torch.randn(B, 3, 2, generator=g) * torch.tensor([0.8, 1.5, 2.0])[None, :, None]).to(dev)
    d = torch.einsum("nk,bkx->bnx", basis, ctrue)
    kyf, kxf = fy[:, None].expand_as(kr) / box_a, fx[None, :].expand_as(kr) / box_a
    X = ref[:, None] * torch.exp(-2j * math.pi * (d[..., 0, None, None] * kxf + d[..., 1, None, None] * kyf))
    X = X + 0.3 * torch.randn(X.shape, generator=g, dtype=torch.complex64).to(dev)
    prior = torch.tensor([1.0, 2.0, 4.0], device=dev) ** -2
    lo_r = box_a / max(10.0, 2 * max_res)
    return dict(fy=fy, fx=fx, kr=kr, band=band, wl_full=wl_full, ref=ref, basis=basis, X=X, prior=prior, lo_r=lo_r,
                kyf=kyf, kxf=kxf, box_a=box_a, ctrue=ctrue)


def test_box_fit_gives_the_band_fit():
    c = _case(torch.device("cpu"))
    band = c["band"]
    G = (c["X"][..., band] * c["ref"][:, None][..., band].conj()) * c["wl_full"][:, band][None]
    lo = c["kr"][band] <= c["lo_r"]
    c0 = po._fit_tracks(G, c["basis"], c["prior"], c["kyf"][band], c["kxf"][band], lo)
    tb = po._TrackBand(c["wl_full"], band, c["lo_r"], c["fy"], c["fx"], c["box_a"])
    assert int((tb.wl != 0).sum()) == int(band.sum()) * len(c["basis"])         # the box holds the band, nothing else
    assert int(tb.lo_mask.sum()) == int(lo.sum())
    c1 = po._fit_tracks_box(tb.terms(c["X"], c["ref"]), tb, c["basis"], c["prior"])
    assert float((c0 - c1).abs().max()) < 1e-4, (c0 - c1).abs().max()
    assert float((c1 - c["ctrue"]).abs().max()) < 0.3                           # (and the fit finds the tracks)


def test_box_gradient_is_the_band_gradient():
    c = _case(torch.device("cpu"), seed=3)
    band = c["band"]
    G = (c["X"][..., band] * c["ref"][:, None][..., band].conj()) * c["wl_full"][:, band][None]
    cf = torch.randn(c["X"].shape[0], 3, 2, generator=torch.Generator().manual_seed(1))
    d = torch.einsum("nk,bkx->bnx", c["basis"], cf)
    kx, ky = c["kxf"][band], c["kyf"][band]
    ph = 2 * math.pi * (d[..., 0, None] * kx + d[..., 1, None] * ky)
    h = torch.sin(ph) * G.real + G.imag * torch.cos(ph)
    g0 = torch.einsum("nk,bnx->bkx", c["basis"], 2 * math.pi * torch.stack([(h * kx).sum(-1), (h * ky).sum(-1)], -1))
    tb = po._TrackBand(c["wl_full"], band, c["lo_r"], c["fy"], c["fx"], c["box_a"])
    Gb = tb.terms(c["X"], c["ref"])
    B, n, R, C = Gb.shape
    M = torch.cat([Gb.real, Gb.imag], -1).reshape(B * n, R, 2 * C)
    g1 = po._ramp_grad(M, cf, c["basis"], tb.ky, tb.kx)
    assert float((g0 - g1).abs().max() / g0.abs().max()) < 1e-5


def test_cut_ramp_is_the_complex_exponential():
    torch.manual_seed(0)
    R = torch.randn(4, 200, 220)
    pos = torch.rand(3, 4, 2) * 100 + 50
    bi = 48
    X = po._cut(R, pos, bi, -1.0)
    i0 = torch.round(pos).long()
    r = torch.arange(bi) - bi // 2
    out = torch.empty((3, 4, bi, bi))
    for i in range(4):
        ys, xs = (i0[:, i, 1, None] + r[None]).clamp(0, 199), (i0[:, i, 0, None] + r[None]).clamp(0, 219)
        out[:, i] = R[i][ys[:, :, None], xs[:, None, :]]
    ky, kx = pp._grid(bi, bi, 1.0, R.device)
    d = pos - i0.float()
    ref = -torch.fft.rfft2(out, norm="forward") * torch.exp(2j * math.pi * (ky * d[..., 1, None, None]
                                                                            + kx * d[..., 0, None, None]))
    assert float((X - ref).abs().max() / ref.abs().max()) < 1e-5


def test_stored_frames_keep_the_corrected_frames():
    """At the movie's size the real frames are motion correction's frames (no FFT round trip); Fourier-binned, each
    frame is its cropped spectrum's inverse, as Polish's cuts read them before."""
    rng = np.random.default_rng(1)
    fr = rng.poisson(20.0, (5, 160, 192)).astype(np.uint8)
    for bin_ in (1.0, 2.0):
        ref = pp.motion_correct(fr, None, 1.0, 5.0, bin=bin_, patches=0, keep_frames=True, device="cpu")
        st = dict(shifts=ref.shifts.tolist(), local=None)
        got = po._stored_frames(fr, None, 1.0, bin_, st, torch.device("cpu"))
        want = pp._frames(ref.frames_ft)
        assert got.shape == tuple(want.shape)
        assert torch.allclose(got.frames(), want, rtol=1e-5, atol=1e-4)


def test_whole_movie_correction_is_the_frame_by_frame_one():
    """Frames on the device (_stored_frames' src): gain and defect pixels for the whole movie at once give what the
    frame-by-frame _correct_frame gives (hot pixels and a gain with defects in the movie)."""
    rng = np.random.default_rng(2)
    fr = rng.poisson(3.0, (6, 128, 160)).astype(np.uint8)
    fr[:, 10, 20] = 250                                      # a hot pixel
    gain = rng.uniform(0.9, 1.1, (128, 160)).astype(np.float32)
    gain[50, 60] = 0.0                                       # a gain defect
    st = dict(shifts=np.zeros((6, 2)).tolist(), local=None)
    a = po._stored_frames(fr, gain, 1.0, 1.0, st, torch.device("cpu"))          # numpy: frame by frame
    b = po._stored_frames(fr, gain, 1.0, 1.0, st, torch.device("cpu"), src=torch.as_tensor(fr))
    hot, _ = pp.frame_defects(fr, gain, torch.device("cpu"))
    assert bool(hot[10, 20]) and bool(hot[50, 60])
    assert torch.equal(a.frames()[:, ~hot], b.frames()[:, ~hot])
    assert torch.allclose(a.frames(), b.frames(), rtol=1e-6, atol=1e-6)


def test_upload_hands_the_movies_over_in_order_and_closes():
    """_Upload (one GPU: the next movie put on the device while the worker is on this one): movies in the pass's order,
    a decoding error raised for its own movie, and close() with movies still waiting (on the CPU: frames stay on
    the host)."""
    readers = set()

    class Reader:
        def get(self, m):
            readers.add(threading.current_thread())
            if m == 3:
                raise ValueError("cut short")
            return None, np.full((2, 4, 4), m, np.uint8)
    up = po._Upload(Reader(), [1, 2, 3, 4, 5], torch.device("cpu"))
    for m in (1, 2):
        blk, fr, t = up.get(m)
        assert t is None and int(fr[0, 0, 0]) == m
    try:
        up.get(3)
        raise AssertionError("the decoding error of movie 3 was not raised")
    except ValueError:
        pass
    assert int(up.get(4)[1][0, 0, 0]) == 4
    up.close()
    assert len(readers) == 1 and not next(iter(readers)).is_alive()


def test_writer_keeps_the_order_and_raises_its_error():
    got = []
    w = po._Writer(lambda m, r: got.append((m, r)))
    for m in range(5):
        w.put(m, m * 10)
    w.close()
    assert got == [(m, m * 10) for m in range(5)]

    def bad(m, r):
        raise OSError("disk full")
    w = po._Writer(bad)
    w.put(0, 0)
    try:
        w.close()
        raise AssertionError("the writer's error was not raised")
    except OSError:
        pass


def test_decoders(monkeypatch, tmp_path):
    """Movie-reading processes: 6 for one GPU, 2 per GPU for several (at most 8), bounded by CPUs (affinity and a
    cgroup quota) and host memory - one decoded movie per process plus the two held by the worker and the uploader."""
    import os
    from celeris import engine
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(64)), raising=False)
    monkeypatch.setattr(hostcpu, "CGROUP_CPU", ())
    monkeypatch.setattr(engine, "_host_available", lambda: 400e9)
    monkeypatch.setattr(po, "_movie_bytes", lambda path, eer=None: 2e9)
    monkeypatch.delenv("CELERIS_POLISH_READERS", raising=False)
    assert po._decoders(["cuda:0"], ["m.tif"]) == po.DECODERS
    with monkeypatch.context() as ctx:
        ctx.setenv("CELERIS_POLISH_READERS", "3")
        assert po._decoders(["cuda:0"], ["m.tif"]) == 3
        ctx.setenv("CELERIS_POLISH_READERS", "1")
        assert po._decoders(["cuda:0"], ["m.tif"]) == 2
        ctx.setenv("CELERIS_POLISH_READERS", "20")
        assert po._decoders(["cuda:0"], ["m.tif"]) == po.DECODERS
    assert po._decoders(["cuda:0", "cuda:1"], ["m.tif"]) == 4
    assert po._decoders([f"cuda:{i}" for i in range(6)], ["m.tif"]) == 8
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(6)), raising=False)
    assert po._decoders(["cuda:0"], ["m.tif"]) == 3
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(64)), raising=False)
    q = tmp_path / "cpu.max"                                    # a cgroup v2 quota of 4 CPUs on a 64-CPU node
    q.write_text("400000 100000\n", encoding="utf-8")
    monkeypatch.setattr(hostcpu, "CGROUP_CPU", ((str(q), 2),))
    assert hostcpu.available() == 4 and po._decoders(["cuda:0"], ["m.tif"]) == 2
    q.write_text("max 100000\n", encoding="utf-8")
    assert hostcpu.available() == 64
    monkeypatch.setattr(hostcpu, "CGROUP_CPU", ())
    monkeypatch.setattr(engine, "_host_available", lambda: 40e9)            # 4 GB movies in 40 GB: 10 / 4 - 2 = 0 -> 2
    monkeypatch.setattr(po, "_movie_bytes", lambda path, eer=None: 4e9)
    assert po._decoders(["cuda:0"], ["m.tif"]) == 2
    monkeypatch.setattr(engine, "_host_available", lambda: 96e9)            # 24 / 4 = 6, less the 2 held: 4
    assert po._decoders(["cuda:0"], ["m.tif"]) == 4
    sizes = {"a.tif": 1e9, "b.tif": 6e9}                                    # the largest movie sampled counts
    monkeypatch.setattr(po, "_movie_bytes", lambda path, eer=None: sizes[path])
    assert po._decoders(["cuda:0"], ["a.tif", "b.tif"]) == 2


def test_cgroup_quota_of_the_process_and_its_parents(tmp_path, monkeypatch):
    """The CPU quota from this process's own cgroup (/proc/self/cgroup) and its parents, the tightest; v1 too."""
    import os
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(64)), raising=False)
    proc = tmp_path / "cgroup"
    proc.write_text("0::/batch/job7/task\n", encoding="utf-8")
    for rel, txt in (("batch", "800000 100000"), ("batch/job7", "300000 100000"), ("batch/job7/task", "max 100000")):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)
        (tmp_path / rel / "cpu.max").write_text(txt + "\n", encoding="utf-8")
    files = hostcpu._cgroup_cpu_files(str(proc), str(tmp_path))
    monkeypatch.setattr(hostcpu, "CGROUP_CPU", files)
    assert hostcpu.available() == 3                                                    # job7's quota, not the task's "max"
    proc.write_text("4:cpu,cpuacct:/lsf/job9\n", encoding="utf-8")                              # cgroup v1
    d = tmp_path / "cpu,cpuacct" / "lsf" / "job9"
    d.mkdir(parents=True)
    (d / "cpu.cfs_quota_us").write_text("250000\n", encoding="utf-8")
    (d / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
    monkeypatch.setattr(hostcpu, "CGROUP_CPU", hostcpu._cgroup_cpu_files(str(proc), str(tmp_path)))
    assert hostcpu.available() == 3                                                    # 2.5 CPUs -> 3


def test_device_faults_are_told_from_missing_kernels():
    assert po._cuda_fault(RuntimeError("CUDA error: an illegal memory access was encountered"))
    assert po._cuda_fault(RuntimeError("Triton Error [CUDA]: unspecified launch failure"))
    assert not po._cuda_fault(RuntimeError("Triton Error [CUDA]: the provided PTX was compiled with an unsupported "
                                           "toolchain."))
    assert not po._cuda_fault(RuntimeError("Triton Error [CUDA]: too many resources requested for launch"))
    assert not po._cuda_fault(RuntimeError("CUDA error: no kernel image is available for execution on the device"))


def test_eer_movie_bytes(tmp_path, monkeypatch):
    """An EER movie's decoded size: fractions of eer_grouping frames, (4096 x upsampling)^2, uint8 (read_eer's)."""
    import tifffile

    class Ser:
        shape = (400, 4096, 4096)

    class TF:
        series = [Ser()]

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(tifffile, "TiffFile", TF)
    n = len(pp.eer_fractions(400, 40)) - 1
    assert po._movie_bytes("m.eer", dict(eer_grouping=40, eer_upsampling=1)) == n * 4096 * 4096
    assert po._movie_bytes("m.eer", dict(eer_grouping=40, eer_upsampling=2)) == n * 8192 * 8192


def test_empty_low_band_is_the_old_fit():
    """A low-resolution stage under 1 px (box_a < max(10 A, 2 x the resolution)): no crash, and the tracks of
    _fit_tracks, whose empty stage still advanced Adam's step count."""
    c = _case(torch.device("cpu"), seed=5)
    band = c["band"]
    G = (c["X"][..., band] * c["ref"][:, None][..., band].conj()) * c["wl_full"][:, band][None]
    lo_r = 0.5
    lo = c["kr"][band] <= lo_r
    assert not bool(lo.any())
    c0 = po._fit_tracks(G, c["basis"], c["prior"], c["kyf"][band], c["kxf"][band], lo)
    tb = po._TrackBand(c["wl_full"], band, lo_r, c["fy"], c["fx"], c["box_a"])
    assert len(tb.lo_rows) == 0 and tb.lo_cols == 0
    c1 = po._fit_tracks_box(tb.terms(c["X"], c["ref"]), tb, c["basis"], c["prior"])
    assert float((c0 - c1).abs().max()) < 1e-4
    empty = torch.zeros_like(band)                                          # no band at all: zero tracks
    tb = po._TrackBand(c["wl_full"], empty, lo_r, c["fy"], c["fx"], c["box_a"])
    assert float(po._fit_tracks_box(tb.terms(c["X"], c["ref"]), tb, c["basis"], c["prior"]).abs().max()) == 0.0


def test_fused_kernel_probed_once_and_faults_raised(monkeypatch):
    """The fused track kernel is tried once per box size (not per batch); a build error falls back to the matrix
    products for that box only, a device fault is raised."""
    from celeris import splat
    c = _case(torch.device("cpu"), seed=6)
    tb = po._TrackBand(c["wl_full"], c["band"], c["lo_r"], c["fy"], c["fx"], c["box_a"])
    G = tb.terms(c["X"], c["ref"])
    calls = []

    def fused(g, cf, basis, ky, kx):
        calls.append(tuple(g.shape))
        M = torch.cat([g.real, g.imag], -1)
        return po._ramp_grad(M, cf, basis, ky, kx)
    monkeypatch.setattr(splat, "enabled", lambda t: True)
    monkeypatch.setattr(po, "_ramp_grad_fused", fused)
    monkeypatch.setattr(po, "_FUSED", {})
    a = po._fit_tracks_box(G, tb, c["basis"], c["prior"])
    po._fit_tracks_box(G, tb, c["basis"], c["prior"])
    assert len(calls) == 2 * (50 + 70) + 2                                   # two probes, one per box size
    monkeypatch.setattr(po, "_FUSED", {})

    def broken(g, cf, basis, ky, kx):
        raise RuntimeError("PTXAS error: cannot build")
    monkeypatch.setattr(po, "_ramp_grad_fused", broken)
    b = po._fit_tracks_box(G, tb, c["basis"], c["prior"])                    # the matrix products
    assert float((a - b).abs().max()) < 1e-5
    monkeypatch.setattr(po, "_FUSED", {})

    def fault(g, cf, basis, ky, kx):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")
    monkeypatch.setattr(po, "_ramp_grad_fused", fault)
    try:
        po._fit_tracks_box(G, tb, c["basis"], c["prior"])
        raise AssertionError("a device fault was taken for a missing kernel")
    except RuntimeError as e:
        assert "illegal memory access" in str(e)


def test_upload_falls_back_to_the_host_and_releases_blocks(monkeypatch):
    """_Upload: a failed upload (pinned memory refused, ...) hands that movie and the rest over on the host, logged once;
    only the frame window goes up, nothing without stored motion; a movie asked for out of order releases its block."""
    from celeris import engine, gpu, pipeline
    released = []
    monkeypatch.setattr(pipeline, "_release", lambda blk: released.append(blk))
    monkeypatch.setattr(gpu, "stream", lambda dev: object())
    monkeypatch.setattr(engine, "gpu_free", lambda dev=None: 1e12)

    class Reader:
        def get(self, m):
            return f"blk{m}", np.full((6, 4, 4), m, np.uint8)
    put, logs = [], []

    def fake_put(self, sub):
        put.append(sub.shape)
        if len(put) == 2:
            raise RuntimeError("pinned memory refused")
        return torch.as_tensor(sub)
    monkeypatch.setattr(po._Upload, "_put", fake_put)
    window = lambda m, fr: None if m == 3 else (1, 5)                       # noqa: E731 - movie 3: no stored motion
    up = po._Upload(Reader(), [1, 2, 3, 4], torch.device("cpu"), window=window, log=logs.append)
    blk, fr, t = up.get(1)
    assert t is not None and tuple(t.shape) == (4, 4, 4)                    # frames 1..4 only
    assert up.get(2)[2] is None and len(logs) == 1                          # the failure: host path, logged
    assert up.get(3)[2] is None and up.get(4)[2] is None and len(put) == 2  # (3: no motion; 4: uploads stopped)
    up.close()
    up = po._Upload(Reader(), [1, 2], torch.device("cpu"), log=logs.append)
    released.clear()
    try:
        up.get(2)
        raise AssertionError("an out-of-order movie was handed over")
    except RuntimeError:
        pass
    assert released == ["blk1"]
    up.close()


def test_writer_error_does_not_hide_the_first_one(capsys):
    w = po._Writer(lambda m, r: (_ for _ in ()).throw(OSError("disk full")))
    w.put(0, 0)
    w.close(raise_error=False, failing=RuntimeError("the worker's own error"))   # logged, not raised over it
    assert "disk full" in capsys.readouterr().out
    w = po._Writer(lambda m, r: (_ for _ in ()).throw(OSError("disk full")))
    w.put(0, 0)
    import time
    t0 = time.time()
    while w.err is None and time.time() - t0 < 10:
        time.sleep(0.01)
    w.close(raise_error=False, failing=w.err)                                 # its own error on the way out: silent
    assert "disk full" not in capsys.readouterr().out


@pytest.mark.skipif(gpu.kind() != "cuda",                     # (CELERIS_DEVICE=cpu: no upload, even with a GPU)
                    reason="needs a CUDA GPU (pinned staging, side stream)")
def test_staged_upload_on_the_gpu():
    """The pinned double-buffered upload on a CUDA GPU: uint8 and uint16 movies over several staging chunks come back
    byte for byte while the worker's stream computes, and close() ends the thread."""
    rng = np.random.default_rng(0)
    movies = {1: rng.integers(0, 65535, (5, 3001, 3003), dtype=np.uint16), 2: rng.integers(0, 255, (3, 999, 1001),
                                                                                              dtype=np.uint8),
              3: rng.integers(0, 65535, (5, 3001, 3007), dtype=np.uint16)}

    readers = set()

    class Reader:
        def get(self, m):
            readers.add(threading.current_thread())
            return None, movies[m]
    dev = torch.device("cuda")
    up = po._Upload(Reader(), list(movies), dev)
    try:
        for m in movies:
            _, fr, t = up.get(m)
            busy = torch.randn(2048, 2048, device=dev) @ torch.randn(2048, 2048, device=dev)
            assert t is not None and t.device.type == "cuda"
            got = t.view(torch.int16).cpu().numpy().view(np.uint16) if t.dtype == torch.uint16 else t.cpu().numpy()
            assert np.array_equal(got, fr), m
            del t, busy
    finally:
        up.close()
    assert len(readers) == 1 and not next(iter(readers)).is_alive()


def test_stored_motion_replays_odd_movies_on_motion_corrections_grid():
    """A 99 x 96 movie at bin 1: motion correction makes 98 x 96 at 1.0102 A/px (preprocess.binned_shape: never above
    the frame), while Polish's replay of the stored motion rebuilt 100 x 96 at 0.99 A/px - other particle cuts and
    local-motion coordinates than the micrograph's. The replay uses the same rule, and keeps the grid a MotionCtf job
    recorded (one made before the rule: 100 x 96) so old jobs replay as before."""
    rng = np.random.default_rng(3)
    fr = rng.poisson(20.0, (4, 99, 96)).astype(np.uint8)
    ref = pp.motion_correct(fr, None, 1.0, 5.0, bin=1.0, patches=0, keep_frames=True, device="cpu")
    st = dict(shifts=ref.shifts.tolist(), local=None)
    got = po._stored_frames(fr, None, 1.0, 1.0, st, torch.device("cpu"))
    assert tuple(ref.sum.shape) == (98, 96) and got.shape[1:] == (98, 96)
    assert abs(got.apix - ref.apix) < 1e-9 and abs(ref.apix - 99 / 98) < 1e-9
    old = po._stored_frames(fr, None, 1.0, 1.0, st, torch.device("cpu"), shape=(100, 96))     # the job's micrographs
    assert old.shape[1:] == (100, 96) and abs(old.apix - 0.99) < 1e-9
    assert po._stored_frames(fr, None, 1.0, 1.0, st, torch.device("cpu"), shape=(60, 96)).shape[1:] == (98, 96)


def test_recorded_grid_read_from_the_stats_without_a_catalog_row():
    """Polish's replay keeps the grid MotionCtf recorded: from the catalog row, but a repair that removes the row and
    leaves the Stats JSON fell back to the current rule (an old 100 x 96 job replayed at 98 x 96, 1.0102 A/px). The
    Stats file's shape is the record then."""
    class Prj:
        def micrograph(self, job, movie_id):
            raise KeyError(movie_id)
    assert po._recorded_shape(Prj(), None, 1, dict(shape=[100, 96])) == (100, 96)
    assert po._recorded_shape(Prj(), None, 1, dict()) is None and po._recorded_shape(Prj(), None, 1, None) is None


def test_track_replay_preserves_batches_and_tails(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = gpu.default()
    c = _case(dev)
    tb = po._TrackBand(c["wl_full"], c["band"], c["lo_r"], c["fy"], c["fx"], c["box_a"])
    X, ref = c["X"], c["ref"]
    monkeypatch.setenv("CELERIS_POLISH_GRAPH", "1")
    fit = po._TrackFitter(tb, c["basis"], c["prior"], len(X), 2**32)
    results = []
    eager = po._fit_tracks_box
    calls = []

    def record(g: torch.Tensor, *args: Any) -> torch.Tensor:
        calls.append(len(g))
        return eager(g, *args)

    monkeypatch.setattr(po, "_fit_tracks_box", record)
    for x in (X[:2], X, -X, X[:2], -X[:1], X.flip(0)):
        r = ref[:len(x)]
        expected = eager(tb.terms(x, r), tb, c["basis"], c["prior"])
        results.append((expected, fit(x, r)))
    for expected, actual in results:
        assert torch.equal(actual, expected)
    arch = gpu.nvidia_arch(dev)
    assert (fit.replay is not None) == bool(arch and arch[1] >= (8, 0))
    if fit.replay is not None and not torch.are_deterministic_algorithms_enabled():
        assert calls == [2, len(X), len(X)]  # initial tail, warmup and capture
    assert not po._TrackFitter(tb, c["basis"], c["prior"], len(X), 0).enabled
    monkeypatch.setenv("CELERIS_POLISH_GRAPH", "0")
    assert not po._TrackFitter(tb, c["basis"], c["prior"], len(X), 2**32).enabled


@pytest.mark.parametrize("bi,bw,sign", [(192, 192, -1.), (225, 160, 1.), (224, 159, -1.)])
def test_fused_cut_exact_and_recovers_partial_output(
    monkeypatch: pytest.MonkeyPatch, bi: int, bw: int, sign: float, triton_device: str,
) -> None:
    from celeris import splat
    dev = triton_device
    movie = torch.randn(11, 243, 285, device=dev)
    pos = torch.rand(11, 9, 2, device=dev).transpose(0, 1) * 400 - 60
    pos[0] = torch.tensor([0.5, 242.5], device=dev)
    monkeypatch.setenv("CELERIS_POLISH_FUSED", "0")
    expected = po._cut(movie, pos, bi, sign, bw)
    monkeypatch.setenv("CELERIS_POLISH_FUSED", "1")
    calls = []
    original = splat.cut_frames

    def run(*args: Any) -> None:
        calls.append(True)
        if len(calls) == 2:
            args[-1][:, 0].fill_(float("nan"))
            raise RuntimeError("interrupted store")
        original(*args)

    failures = []
    monkeypatch.setattr(splat, "cut_frames", run)
    monkeypatch.setattr(gpu, "kernel_fallback", lambda what, exc: failures.append(str(exc)))
    assert torch.equal(expected, po._cut(movie, pos, bi, sign, bw))
    assert calls and not failures
    assert torch.equal(expected, po._cut(movie, pos, bi, sign, bw))
    assert failures == ["interrupted store"]

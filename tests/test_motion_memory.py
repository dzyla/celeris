# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MotionCtf sized from free GPU memory (preprocess._motion_plan): a movie whose frame stack and patch alignment do not
fit beside each other degrades to smaller batches or a stack in host memory instead of running out of memory, with
the same micrograph. CPU: engine.gpu_free on the CPU is the free RAM capped by CELERIS_VRAM_GB, so the cap drives the
same plan a small GPU would (a few seconds).

    CELERIS_DEVICE=cpu pytest -q tests/test_motion_memory.py
"""
import numpy as np
import pytest
import torch

from celeris import preprocess as pp

N, NY, NX, APIX, PATCHES = 24, 1024, 1024, 1.0, 3


def _movie(seed=0):
    """Poisson frames (N, NY, NX) of one smooth image drifting 12 / -8 A with a little local warp."""
    g = torch.Generator().manual_seed(seed)
    ky, kx = pp._grid(NY, NX, APIX, "cpu")
    F0 = torch.fft.rfft2(torch.randn(NY, NX, generator=g)) * torch.exp(-(ky ** 2 + kx ** 2) * 16)
    t = torch.linspace(0, 1, N)
    true = torch.stack([12 * t, -8 * t ** 2], 1)
    fr = torch.fft.irfft2(F0[None] * pp._shift_phase(ky, kx, true[:, 1], true[:, 0]), s=(NY, NX))
    fr = fr / fr.std() * 0.5 + 2.0
    return torch.poisson(fr.clamp_min(0), generator=g).to(torch.uint8).numpy()


def _sizes():
    ny, nx = NY, NX
    na = ma = min(ny, max(64, int(round(ny * APIX / 4.0 / 2)) * 2))
    return ny, nx, na, ma


def _plan(free):
    ny, nx, na, ma = _sizes()
    return pp._motion_plan(N, NY, NX, ny, nx, na, ma, APIX, PATCHES, 512, "cpu", free=free)


def _free_for(want):
    """The largest free memory (bytes, 1 MB steps) whose plan satisfies want(plan)."""
    for mb in range(4000, 0, -1):
        if want(_plan(mb * 1_000_000 + pp.MOTION_SPARE)):
            return mb * 1_000_000 + pp.MOTION_SPARE
    raise AssertionError("no free memory gives that plan")


def _run(fr, free, monkeypatch):
    if free is None:
        monkeypatch.delenv("CELERIS_VRAM_GB", raising=False)
    else:
        monkeypatch.setenv("CELERIS_VRAM_GB", repr(free / 1e9))
    return pp.motion_correct(fr, None, APIX, 1.0, patches=PATCHES, device="cpu")


def test_plan_for_a_long_super_resolution_movie():
    """EMPIAR-10526: 80 K2 super-resolution frames of 7676 x 7420 at bin 1 ran out of memory on a 24 GB card in the
    patch alignment (the 18 GB frame stack, then all patches' spectra and their shifted copies beside it). On that
    card's free memory the plan keeps the stack there and the patch spectra in host memory; on 12 GB the stack goes to
    host memory; on a large card nothing changes."""
    n, NY_, NX_, p = 80, 7420, 7676, 0.8283
    na = int(round(NY_ * p / 4 / 2)) * 2
    ma = int(round(NX_ * p / 4 / 2)) * 2
    _, _, nap, map_ = pp.patch_size(NY_, NX_, p, 5)
    stack = n * NY_ * (NX_ // 2 + 1) * 8
    free = int(22.5e9)                                     # gpu_free of a 24 GB card (RTX 4500 Ada)
    old = stack + 25 * n * nap * (map_ // 2 + 1) * 8 * 3   # what holding all at once takes: stack, patch spectra, the
    assert stack > 18e9 and old > free                     # phase ramps and the shifted copy of all patches
    pl = pp._motion_plan(n, NY_, NX_, NY_, NX_, na, ma, p, 5, 512, "cpu", free=free)
    assert pl["stack"] == "device" and pl["patch_store"] == "cpu", pl
    pl = pp._motion_plan(n, NY_, NX_, NY_, NX_, na, ma, p, 5, 512, "cpu", free=int(20e9))
    assert pl["stack"] == "host" and pl["stream"] == "strip", pl
    pl = pp._motion_plan(n, NY_, NX_, NY_, NX_, na, ma, p, 5, 512, "cpu", free=int(12e9))
    assert pl["stack"] == "host" and pl["stream"] == "strip", pl
    pl = pp._motion_plan(n, NY_, NX_, NY_, NX_, na, ma, p, 5, 512, "cpu", free=int(200e9))
    assert pl["stack"] == "device" and pl["group"] is None and pl["elems"] == pp.TILE_BATCH_ELEMS, pl


def test_small_memory_same_micrograph(monkeypatch):
    """The same movie under shrinking memory caps: every plan finishes with the micrograph, halves and shifts of the
    unconstrained run (on the CPU bit for bit: the degraded plans only change where the stack lives and how the
    patches / tiles are batched, never the arithmetic per element)."""
    fr = _movie()
    ref = _run(fr, None, monkeypatch)
    assert ref.memory["stack"] == "device" and ref.memory["group"] is None
    plans = {
        "device, smaller batches": lambda p: p["stack"] == "device" and p["elems"] < pp.TILE_BATCH_ELEMS,
        "host, strips": lambda p: p["stack"] == "host" and p["stream"] == "strip",
        "host, tiles, patches in host memory": lambda p: (p["stack"] == "host" and p["stream"] == "tiles"
                                                          and p["patch_store"] == "cpu"),
    }
    for name, want in plans.items():
        free = _free_for(want)
        mic = _run(fr, free, monkeypatch)
        assert want(mic.memory), (name, mic.memory)
        for a, b in ((mic.sum, ref.sum), (mic.sum_dw, ref.sum_dw), (mic.halves[0], ref.halves[0])):
            assert torch.allclose(a, b, rtol=0, atol=1e-5 * float(b.abs().max())), (name, float((a - b).abs().max()))
        assert np.allclose(mic.shifts, ref.shifts, atol=1e-4), name
        assert np.allclose(mic.local["measured"], ref.local["measured"], atol=1e-4), name


def test_patch_groups_same_shifts():
    """align_frames in groups of patches: the same shifts as all patches at once (the stop test covers all groups)."""
    g = torch.Generator().manual_seed(1)
    F = torch.fft.rfft2(torch.randn(7, 12, 64, 64, generator=g))
    a = pp.align_frames(F, 2.0, bfactor=500.0, max_shift_a=40.0)
    for grp in (1, 3, 7):
        b = pp.align_frames(F, 2.0, bfactor=500.0, max_shift_a=40.0, group=grp)
        assert torch.allclose(a, b, atol=1e-5), grp


def test_memory_tier_words():
    """The plan in the words MotionCtf logs and writes to each micrograph's Stats (motion_memory)."""
    from celeris.pipeline import memory_tier
    assert memory_tier(None) is None
    assert memory_tier(_plan(10 ** 12)) == "device"
    small = _plan(_free_for(lambda p: p["stack"] == "host" and p["stream"] == "strip"))
    assert memory_tier(small).startswith("host, strip"), memory_tier(small)


@pytest.mark.parametrize("ny,nx", [(96, 99), (99, 96), (127, 127)])
def test_unbinned_frames_of_width_3_mod_4(ny, nx):
    """motion_correct at bin 1 rounded the output size to even with round(n / 2) * 2, which for n = 3 mod 4 is n + 1:
    the spectrum had one column fewer than the array it was put into (RuntimeError at F[i] = f), and a row count n + 1
    repeated the middle row. The output is at most the frame's size (n - 1 for odd n)."""
    g = np.random.default_rng(0)
    frames = g.poisson(2.0, (4, ny, nx)).astype(np.float32)
    mic = pp.motion_correct(frames, None, 1.0, 1.0, bin=1, patches=0, device="cpu")
    assert mic.sum.shape == (ny // 2 * 2, nx // 2 * 2)


@pytest.mark.parametrize("n,before,after", [(10, 3, 4), (10, 9, 9), (384, 256, 384), (150, 256, 362), (1, 2, 3)])
def test_reflect_index_any_pad(n, before, after):
    """_local_sums pads each axis by tile / 2 + more by reflection; _reflect_index folded only once, so frames under
    ~396 px (a heavily binned movie) gave negative indices (wrapped to the far side) or, under ~171 px, out of range."""
    got = pp._reflect_index(n, before, after, "cpu").numpy()
    want = np.pad(np.arange(n), (before, after), mode="reflect") if n > 1 else np.zeros(n + before + after, int)
    assert np.array_equal(got, want)


def _numpy_reflect_index(n, before, after, dev):     # the reference: numpy's reflect padding of the indices
    if n == 1:
        return torch.zeros(n + before + after, dtype=torch.long, device=dev)
    return torch.as_tensor(np.pad(np.arange(n), (before, after), mode="reflect"), device=dev)


@pytest.mark.parametrize("ny,nx", [(300, 280), (128, 128)])
def test_local_motion_on_small_frames(ny, nx, monkeypatch):
    """Local motion on small frames. 300 x 280 came out finite with the one-fold reflection too (its negative indices
    wrapped to the far side), so finite output alone tested nothing: the sums (plain and dose-weighted, with a drift,
    so the edges read the reflected margin) must equal those with numpy's reflection of the indices; 128 px frames,
    whose one-fold indices left the frame, run too."""
    g = np.random.default_rng(1)
    frames = g.poisson(2.0, (6, ny, nx)).astype(np.float32)
    mic = pp.motion_correct(frames, None, 1.0, 1.0, bin=1, patches=5, align_apix=2.0, device="cpu")
    assert mic.sum.shape == (ny, nx) and torch.isfinite(torch.as_tensor(mic.sum)).all()
    R = torch.as_tensor(frames)
    sh = torch.as_tensor(np.cumsum(np.full((6, 2), 1.5), 0) - 5.25, dtype=torch.float32)
    def model(cxy, t):                               # a local motion growing towards the corners
        return 2.0 * cxy[:, None, :] * t[None, :, None]
    got = pp._local_sums(R, sh, model, 1.0, 1.0, tile=512)
    monkeypatch.setattr(pp, "_reflect_index", _numpy_reflect_index)
    want = pp._local_sums(R, sh, model, 1.0, 1.0, tile=512)
    for a, b in zip(got[:2], want[:2]):
        torch.testing.assert_close(a, b)


def test_patch_shifts_on_non_square_patches():
    """patch_shifts measured both axes in y's cropped pixel size (apix py / na) though x's is apix px / ma: on patches
    whose crops differ (a frame 320 x 500 at 1 A/px: py 64, px 100, na = ma = 64) x shifts came out 0.64 of their size
    (an 11 A drift read 6.5 A in x, 9.1 A in y; now 10.2 A in x)."""
    import torch
    from celeris import preprocess as pp
    g = torch.Generator().manual_seed(0)
    ny, nx, apix = 320, 500, 1.0
    base = torch.randn(ny + 60, nx + 60, generator=g)
    k2 = torch.fft.rfftfreq(nx + 60)[None] ** 2 + torch.fft.fftfreq(ny + 60)[:, None] ** 2
    base = torch.fft.irfft2(torch.fft.rfft2(base) * torch.exp(-0.5 * k2 / 0.03 ** 2), s=base.shape)
    n = 12
    d = list(range(n))                                           # the same drift in x and y, px
    fr = torch.stack([base[30 - 11 + v:30 - 11 + v + ny, 30 - 11 + v:30 - 11 + v + nx] for v in d])
    fr = fr + 0.05 * base.std() * torch.randn(fr.shape, generator=g)
    _, out = pp.patch_shifts(fr, apix, grid=5, align_apix=2.6, bfactor=50.0)
    m = out.mean(0)                                              # (n, 2) A, (x, y)
    sx, sy = float(m[-1, 0] - m[0, 0]), float(m[-1, 1] - m[0, 1])
    true = (n - 1) * apix                                        # A, |end - start| on each axis
    # (both axes read a little short on such small patches - y, 64 px tall, more: 0.83 - but x was 0.59 of the truth)
    assert 0.88 < abs(sx) / true < 1.1 and 0.75 < abs(sy) / true < 1.1, (sx, sy)


def test_laptop_mode_unbinned_movie_gets_the_plan(monkeypatch):
    """Laptop / screen mode (real_bin) bins in real space only for a whole binning >= 2; at bin 1 the movie takes the
    Fourier path. That path had no memory plan in those modes (the plan was skipped for real_bin as a whole), so the
    whole frame stack went on the device - out of memory where the default mode keeps it in host memory. Now the same
    plan and the same micrograph as the default mode under the same cap."""
    fr = _movie()
    free = _free_for(lambda p: p["stack"] == "host" and p["stream"] == "strip")
    monkeypatch.setenv("CELERIS_VRAM_GB", repr(free / 1e9))
    ref = pp.motion_correct(fr, None, APIX, 1.0, patches=PATCHES, device="cpu")
    mic = pp.motion_correct(fr, None, APIX, 1.0, patches=PATCHES, device="cpu", real_bin=True)
    assert mic.memory is not None and mic.memory["stack"] == "host", mic.memory
    assert torch.equal(mic.sum_dw, ref.sum_dw)
    assert np.array_equal(mic.shifts, ref.shifts)

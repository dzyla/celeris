# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""slabproj.py's fused kernels give tomo_align's torch numbers: the sum of tilts back-projected into a slab
(backproject_one), its reprojection through a tilt (reproject, with and without plane weights), the progressive
engine's reference and the planes' variance - on odd and rectangular images and slabs, a block of planes at a time.
On a CUDA GPU the compiled kernels; without one, Triton's interpreter on the CPU (skipped without Triton)."""
import importlib.util

import numpy as np
import pytest
import torch

from celeris import gpu, slabproj
from celeris import tomo_align as ta
from celeris.tomo_io import tilt_matrices

pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="Triton not installed")

APIX = 10.0


@pytest.fixture
def kernels(monkeypatch):
    """The kernels on the device the tests run on: compiled on a GPU, interpreted on the CPU (built afresh, and
    dropped afterwards so no other test gets interpreted kernels)."""
    dev = gpu.default()
    if not gpu.is_gpu(dev):
        import sys
        tl = sys.modules.get("triton.language")
        if tl is not None and type(tl.zeros).__name__ != "InterpretedFunction":
            pytest.skip("Triton was imported without its interpreter earlier in this process: run test_slabproj alone")
        monkeypatch.setenv("TRITON_INTERPRET", "1")
        monkeypatch.setattr(slabproj, "_K", {})
        monkeypatch.setattr(slabproj, "_STATE", {"ok": None, "why": ""})
    monkeypatch.setenv("CELERIS_SLABPROJ", "1")
    if not slabproj.enabled(torch.zeros(1, device=dev)):
        pytest.skip(f"fused kernels unavailable: {slabproj._STATE['why']}")
    return dev


def _series(dev, h=47, w=58, T=6, seed=0):
    rng = np.random.default_rng(seed)
    tilts = np.linspace(-54, 51, T)
    A = tilt_matrices(np.zeros(T), tilts, np.full(T, -95.9))
    sh = rng.normal(0, 25.0, (T, 2))
    stack = torch.as_tensor(rng.normal(size=(T, h, w)).astype(np.float32), device=dev)
    return stack, A, sh


def _tol(ref):
    return 2e-5 * float(ref.abs().max()) + 1e-6


@pytest.mark.parametrize("nz,shape", [(21, (47, 58)), (16, (40, 40)), (9, (33, 50))])
def test_backprojection_sum_matches_backproject_one(kernels, nz, shape):
    stack, A, sh = _series(kernels, *shape)
    idx = [3, 0, 5, 2]
    ref = None
    for k in idx:
        b = ta.backproject_one(stack[k], APIX, A[k], sh[k], (nz,) + shape)
        ref = b if ref is None else ref + b
    got = torch.cat([slabproj.backproject_block(stack, idx, A, sh, APIX, nz, p0, min(5, nz - p0))
                     for p0 in range(0, nz, 5)])
    assert got.shape == ref.shape
    assert float((got - ref).abs().max()) < _tol(ref)


@pytest.mark.parametrize("weighted", [False, True])
def test_reference_matches_backproject_then_reproject(kernels, weighted):
    """The progressive engine's reference (near tilts back-projected, reprojected through tilt t), whole and in
    blocks of planes that do not divide the slab; with plane weights the reprojection alone."""
    h, w, nz = 47, 58, 23
    stack, A, sh = _series(kernels, h, w)
    near, t = [1, 4, 0], 2
    vol = None
    for k in near:
        b = ta.backproject_one(stack[k], APIX, A[k], sh[k], (nz, h, w))
        vol = b if vol is None else vol + b
    if weighted:
        wz = torch.linspace(0.2, 1.0, nz, device=kernels)
        ref = ta.reproject(vol, APIX, A[t], sh[t], (h, w), wz)
        out = torch.zeros((h, w), device=kernels)
        for p0 in range(0, nz, 6):
            slabproj.reproject_block(vol[p0:p0 + 6], A[t], sh[t], APIX, nz, p0, out, wz)
        got = out / abs(A[t][2, 2])
    else:
        ref = ta.reproject(vol, APIX, A[t], sh[t], (h, w))
        got = slabproj.reference(stack, near, A, sh, APIX, nz, t, block=6)
        whole = slabproj.reference(stack, near, A, sh, APIX, nz, t, block=nz)
        assert float((got - whole).abs().max()) < _tol(ref)
    assert float(ref.abs().max()) > 0 and float((got - ref).abs().max()) < _tol(ref)


def test_plane_variance_matches(kernels, monkeypatch):
    """The planes' variance of the whole series' back-projection (the slab's centre and thickness), in blocks, against
    tomo_engines._plane_variance's torch path."""
    from celeris.tomo_engines import _plane_variance
    h, w, nz = 40, 52, 30
    stack, A, sh = _series(kernels, h, w)
    got = slabproj.plane_variance(stack, range(len(stack)), A, sh, APIX, nz, block=7)
    monkeypatch.setenv("CELERIS_SLABPROJ", "0")
    ref = _plane_variance(list(stack), APIX, A, sh, nz)
    assert float((got - ref).abs().max()) < 1e-4 * float(ref.max())


def test_off_and_outside_the_image(kernels, monkeypatch):
    """CELERIS_SLABPROJ=0: None (the torch paths run); a shift that puts the tilt outside the slab gives zeros, not
    reads outside the image; NaN shifts read nothing."""
    stack, A, sh = _series(kernels, 32, 32)
    sh2 = sh.copy()
    sh2[1] = (1e5, -1e5)
    sh2[2] = (np.nan, 0.0)
    vol = slabproj.backproject_block(stack, [1, 2], A, sh2, APIX, 8, 0, 8)
    assert float(vol.abs().max()) == 0.0
    monkeypatch.setenv("CELERIS_SLABPROJ", "0")
    assert slabproj.reference(stack, [0], A, sh, APIX, 8, 1) is None


def _coherent_offset(err, gu, gv):
    """Least-squares (du, dv) px with err ~ du gu + dv gv: a coordinate offset shared by every voxel."""
    m = gu.abs() + gv.abs() > 0
    G = torch.stack([gu[m], gv[m]], 1).double()
    return torch.linalg.solve(G.T @ G, G.T @ err[m].double()).cpu().numpy()     # normal equations (2 x 2)


def test_no_coherent_offset_at_detector_size(kernels):
    """A tilt image 1800 px wide (64 rows: the centre's size along x is what matters), sub-pixel shifts that put
    s / apix + w // 2 (and the reprojection's constant) 0.49 float32 spacings off a float32 value: the kernels'
    back-projection and reference have no offset along x shared by every voxel against a float64 truth beyond float32
    rounding. Rounding that constant once per tilt (as the kernels did before the image centre was added voxel by
    voxel) put every voxel 3.0e-5 px off, which the progressive engine's tilt-by-tilt passes carried into its shifts.
    The torch path (backproject_one / reproject, through grid_sample's normalised grid) is itself 3 - 5e-5 px off on
    a 1824-px image; it is not the reference here."""
    import torch.nn.functional as Fn
    dev, apix, h, w, nz = kernels, 5.4, 64, 1800, 6
    ulp = 2.0 ** -14                                 # float32 spacing between 512 and 1024 (the centre, 900)
    off = lambda x: (np.floor(np.asarray(x) / ulp) + 0.49) * ulp
    g = torch.Generator(device="cpu").manual_seed(0)
    im = torch.randn(1, 1, h + 16, w + 16, generator=g, dtype=torch.float64)
    k = torch.exp(-torch.arange(-6, 7, dtype=torch.float64) ** 2 / 8.0)
    im = Fn.conv2d(Fn.conv2d(im, (k / k.sum()).view(1, 1, 1, -1)), (k / k.sum()).view(1, 1, -1, 1))[0, 0, :h, :w]
    im = (im / im.std()).to(dev)
    tilts = np.array([-48.0, 6.0, 30.0])
    A = tilt_matrices(np.zeros(3), tilts, np.full(3, 3.0))       # tilt axis near the rows: x spans the 1800 px
    sh = np.c_[off([12.3, -4.7, 30.1]), off([-7.9, 21.4, 0.6])] * apix
    M = np.asarray(A[1], np.float64)[:2, :2]          # tilt 1's reprojection constant -(M^-1 s) / apix: 0.49 ulp off
    sh[1] = -apix * M @ off([-3.3, 17.2])
    stack = im.float()[None].repeat(3, 1, 1).contiguous()

    def grid(A_, s, du=0.0, dv=0.0):
        a = torch.as_tensor(np.asarray(A_, np.float64), device=dev)
        Z, Y, X = torch.meshgrid(*(torch.arange(n, device=dev, dtype=torch.float64) - n // 2 for n in (nz, h, w)),
                                 indexing="ij")
        u = a[0, 0] * X + a[0, 1] * Y + a[0, 2] * Z + float(s[0]) / apix + w // 2 + du
        v = a[1, 0] * X + a[1, 1] * Y + a[1, 2] * Z + float(s[1]) / apix + h // 2 + dv
        return torch.stack([2 * u / (w - 1) - 1, 2 * v / (h - 1) - 1], -1).reshape(1, -1, w, 2)

    def bp64(t, du=0.0, dv=0.0):
        return Fn.grid_sample(im[None, None], grid(A[t], sh[t], du, dv), align_corners=True).reshape(nz, h, w)

    def rp64(vol, t, du=0.0, dv=0.0):
        a = np.asarray(A[t], np.float64)
        Mi = np.linalg.inv(a[:2, :2])
        dz = Mi @ a[:2, 2]
        I, J = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float64) - h // 2 + dv,
                              torch.arange(w, device=dev, dtype=torch.float64) - w // 2 + du, indexing="ij")
        U, V = J * apix - sh[t][0], I * apix - sh[t][1]
        out = torch.zeros((h, w), device=dev, dtype=torch.float64)
        for p in range(nz):
            zc = (p - nz // 2) * apix
            gx = (Mi[0, 0] * U + Mi[0, 1] * V - dz[0] * zc) / apix + w // 2
            gy = (Mi[1, 0] * U + Mi[1, 1] * V - dz[1] * zc) / apix + h // 2
            gg = torch.stack([2 * gx / (w - 1) - 1, 2 * gy / (h - 1) - 1], -1)[None]
            out += Fn.grid_sample(vol[p][None, None], gg, align_corners=True)[0, 0]
        return out / abs(a[2, 2])

    e, OFFS = 1e-3, []
    for t in range(3):                               # each tilt alone, against float64 at exact coordinates
        tru = bp64(t)
        gu, gv = (bp64(t, du=e) - bp64(t, du=-e)) / (2 * e), (bp64(t, dv=e) - bp64(t, dv=-e)) / (2 * e)
        got = slabproj.backproject_block(stack, [t], A, sh, apix, nz, 0, nz)
        OFFS.append(_coherent_offset(got.double() - tru, gu, gv)[0])
        del tru, gu, gv
    vol = bp64(0) + bp64(2)                          # the reference of tilt 1 from tilts 0 and 2
    tru = rp64(vol, 1)
    gu = (rp64(vol, 1, du=e) - rp64(vol, 1, du=-e)) / (2 * e)
    gv = (rp64(vol, 1, dv=e) - rp64(vol, 1, dv=-e)) / (2 * e)
    got = slabproj.reference(stack, [0, 2], A, sh, apix, nz, 1)
    OFFS.append(_coherent_offset(got.double() - tru, gu, gv)[0])
    print("offsets along x (px):", OFFS)
    assert np.abs(OFFS).max() < 2e-5                  # 28c4baae: -2.9e-5, -3.0e-5 (tilts 0, 2), -7.0e-5 (reference); now <= 1.3e-5


def _phantom_series(dev, size, tilts, seed=0):
    from tomo_sim import phantom, tilt_series
    vol, _ = phantom((24, size, size), n_beads=6, n_blobs=40, bead_r=3.0, seed=seed)
    rng = np.random.default_rng(seed + 3)
    sh = rng.normal(0, 20, (len(tilts), 2))
    sh[np.argmin(np.abs(tilts))] = 0
    ims, A = tilt_series(vol, APIX, tilts, 85.7, sh, (size + 8, size + 8), noise=0.3)
    return [torch.as_tensor(x, device=dev) for x in ims], A, sh


def test_progressive_match_is_unchanged_by_the_kernels(kernels, monkeypatch):
    """The progressive engine's passes (tomo_engines.progressive_match) on a simulated series give the same shifts
    and moves with the fused kernels as with the torch paths."""
    from celeris.tomo_engines import progressive_match
    tilts = np.arange(-60.0, 61.0, 10.0)
    ims, A, _ = _phantom_series(kernels, 56, tilts)
    start = np.zeros((len(tilts), 2))
    out = {}
    for on in ("0", "1"):
        monkeypatch.setenv("CELERIS_SLABPROJ", on)
        out[on] = progressive_match(ims, APIX, A, start, tilts, 200.0, iters=3, control="aretomo")
    assert np.abs(out["1"][0]).max() > 5.0                  # the passes moved the tilts (the coarse start is 0)
    assert np.abs(out["0"][0] - out["1"][0]).max() < 1e-3 and np.allclose(out["0"][1], out["1"][1], atol=0.011)


@pytest.mark.skipif(not gpu.available(), reason="a whole engine run: GPU only (minutes in the interpreter)")
@pytest.mark.parametrize("opts", [dict(prog_control="settle", prog_reslab=False), {}])
def test_progressive_engine_is_unchanged_by_the_kernels(kernels, monkeypatch, opts):
    """align_by_progressive on test_tomo_align's simulated series (41 tilts, 240 px, beads and blobs, noise 0.5):
    the same shifts (to 1e-3 Å), slab and passes with the fused kernels as with the torch paths."""
    from celeris.tomo_engines import align_by_progressive
    from tomo_sim import phantom, tilt_series
    tilts = np.arange(-60, 61, 3.0)
    vol, _ = phantom((50, 200, 200), n_beads=20, n_blobs=150, seed=0)
    sh = np.random.default_rng(3).normal(0, 40, (len(tilts), 2))
    sh[np.argmin(np.abs(tilts))] = 0
    ims, A = tilt_series(vol, APIX, tilts, 85.7, sh, (240, 240), noise=0.5)
    out = {}
    for on in ("0", "1"):
        monkeypatch.setenv("CELERIS_SLABPROJ", on)
        out[on] = align_by_progressive(list(ims), APIX, tilts, 85.7, ta.TomoAlignSettings(fiducial_nm=0.0, **opts))
    a, b = out["0"], out["1"]
    assert np.abs(a.shifts - b.shifts).max() < 1e-3
    assert a.info["passes"] == b.info["passes"] and a.info["slabs"] == b.info["slabs"]


def test_on_by_default_and_off_by_env(kernels, monkeypatch):
    """Unset: the kernels run where they can; CELERIS_SLABPROJ=0 turns them off, =var leaves the plane variance only."""
    t = torch.zeros(1, device=kernels)
    monkeypatch.delenv("CELERIS_SLABPROJ", raising=False)
    assert slabproj.enabled(t) and slabproj.enabled(t, "var")
    monkeypatch.setenv("CELERIS_SLABPROJ", "0")
    assert not slabproj.enabled(t) and not slabproj.enabled(t, "var")
    monkeypatch.setenv("CELERIS_SLABPROJ", "var")
    assert not slabproj.enabled(t) and slabproj.enabled(t, "var")


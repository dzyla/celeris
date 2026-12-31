# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""splat.py's fused kernels (Triton) give the torch paths' numbers: Volume.project (keep mask or the whole half plane,
both spectrum layouts, magnification) and Volume.insert (with and without symmetry operators, pad 1 and 2).
On a CUDA GPU the compiled kernels; without one, Triton's interpreter on the CPU (skipped without Triton)."""
from typing import Any
import importlib.util
import os

import pytest
import torch

from celeris import _orientation_search as panelscan
from celeris import abinitio as ab, gpu, splat

pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="Triton not installed")


@pytest.fixture
def kernels(monkeypatch):
    """The kernels on the device the tests run on: compiled on a GPU, interpreted on the CPU (built afresh, and
    dropped afterwards so no other test gets interpreted kernels)."""
    dev = gpu.default()
    cpu = not gpu.is_gpu(dev)
    if cpu:
        import sys
        tl = sys.modules.get("triton.language")
        if tl is not None and type(tl.zeros).__name__ != "InterpretedFunction":
            # Triton's language was imported for compiled kernels earlier in this process (another test): its
            # built-in functions are not the interpreter's, and interpreted kernels calling them fail
            pytest.skip("Triton was imported without its interpreter earlier in this process: run test_splat alone")
        monkeypatch.setenv("TRITON_INTERPRET", "1")
        monkeypatch.setattr(splat, "_K", {})
        monkeypatch.setattr(splat, "_STATE", {"ok": None, "why": ""})
    monkeypatch.setenv("CELERIS_SPLAT", "1")
    if not splat.enabled(torch.zeros(1, device=dev)):
        pytest.skip(f"fused kernels unavailable: {splat._STATE['why']}")
    return dev


def _need_scatter(dev):
    """The grid-adding kernels are not built below compute capability 7.0 (splat._old_nvidia): a test of them skips."""
    if gpu.is_gpu(dev) and splat._old_nvidia(torch.zeros(1, device=dev)):
        pytest.skip("the grid-adding kernels need compute capability 7.0")


def _both(fn, monkeypatch):
    monkeypatch.setenv("CELERIS_SPLAT", "0")
    a = fn()
    monkeypatch.setenv("CELERIS_SPLAT", "1")
    return a, fn()


@pytest.mark.parametrize("sym,odd,nch", [("D2", False, 3), ("C4", False, 3), ("D7", False, 3), ("I", False, 3),
                                         ("D2", True, 3), ("C4", True, 4), ("D7", False, 4)])
def test_symmetrize_matches_torch(kernels, monkeypatch, sym, odd, nch):
    """Volume.symmetrize by splat.symmetrize = the torch loop (points within the reach; the x = 0 plane completed;
    Friedel reads conjugated), on accumulators filled by a real insertion and on random ones; even and odd boxes, 3
    channels and 4 (a noise-group Volume: + the variance channel). The kernel must have run (no silent fallback to the
    loop on either side of the comparison). Compiled on a GPU, its float arithmetic (fused multiply-add) may differ
    from the loop's within the tolerance; a whole refinement with it is compared in tests/test_refdenmod.py."""
    dev = kernels
    b = (32 if gpu.is_gpu(dev) else 16) + (1 if odd else 0)
    torch.manual_seed(2)
    ops = ab.symmetry_ops(sym).to(dev)
    n = 7
    A = ab.euler_to_matrix(torch.rand(n) * 360, torch.rand(n) * 180, torch.rand(n) * 360).to(dev)
    x = torch.randn(n, b, b // 2 + 1, dtype=torch.complex64, device=dev)
    w = torch.rand(n, b, b // 2 + 1, device=dev)
    V0 = ab.Volume(b, dev, pad=2, spectrum=False)
    if nch == 4:
        V0.nch = 4
        V0.clear()
        V0.insert(x, w, A, kmax=b / 2 - 3, v2=w * w)
    else:
        V0.insert(x, w, A, kmax=b / 2 - 3)
    V0._finish()
    acc_ins = V0.acc.clone()
    assert acc_ins.shape[1] == nch
    acc_rnd = torch.randn_like(acc_ins) * (acc_ins != 0).any(1, keepdim=True)
    calls = []
    real_ = splat.symmetrize

    def spy(*a, **k):
        calls.append(1)
        return real_(*a, **k)
    monkeypatch.setattr(splat, "symmetrize", spy)
    monkeypatch.setitem(ab._SYM_KERNEL_STATE, "on", True)

    def run(acc, open_):
        def go():
            W = ab.Volume(b, dev, pad=2, spectrum=False)
            W.nch = nch
            W.acc, W._open = acc.clone(), open_
            W.symmetrize(ops)
            return W.acc.clone()
        return go
    # (random values: their x = 0 plane completed first, as symmetrize does for inserted ones - a point read a
    # rounding error either side of x = 0 is read at itself or at its conjugate mate, the same value only then)
    for acc, open_ in ((acc_ins, False), (acc_rnd, True)):
        n0 = len(calls)
        a0, a1 = _both(run(acc, open_), monkeypatch)
        assert len(calls) == n0 + 1 and ab._SYM_KERNEL_STATE["on"], "the kernel did not run (fallback)"
        assert float((a0 - a1).abs().max() / a0.abs().max()) < 1e-5, sym


@pytest.mark.parametrize("pad,layout,mag", [(2, False, False), (1, True, False), (2, True, True)])
def test_project_matches_torch(kernels, monkeypatch, pad, layout, mag):
    dev = kernels
    b = 32 if gpu.is_gpu(dev) else 20
    torch.manual_seed(0)
    V = ab.Volume(b, dev, pad=pad, grid_correct=pad == 1)
    V.set_real(torch.randn(b, b, b, device=dev))
    if layout:
        V.projection_layout()
    if mag:
        V.mag = torch.tensor([[1.02, 0.01], [-0.01, 0.98]], device=dev)
    A = ab.euler_to_matrix(torch.rand(7) * 360, torch.rand(7) * 180, torch.rand(7) * 360)
    keep = V.kr <= b / 2 - 3
    for k in (keep, None):
        p0, p1 = _both(lambda: V.project(A, k), monkeypatch)
        assert p0.shape == p1.shape
        assert float((p0 - p1).abs().max() / p0.abs().max()) < 1e-5


@pytest.mark.parametrize("pad,sym,mag,ewald", [(2, "C1", False, False), (1, "D2", False, False), (2, "C3", True, False),
                                               (2, "C1", False, True), (1, "C3", True, True)])
def test_insert_matches_torch(kernels, monkeypatch, pad, sym, mag, ewald):
    """... and with an Ewald side band (insert(kz=): every frequency lifted along the beam, reconstruct.backproject(
    ewald=)), the kernel's lift = the torch path's."""
    dev = kernels
    b = 32 if gpu.is_gpu(dev) else 20
    torch.manual_seed(1)
    n = 9
    A = ab.euler_to_matrix(torch.rand(n) * 360, torch.rand(n) * 180, torch.rand(n) * 360).to(dev)
    x = torch.randn(n, b, b // 2 + 1, dtype=torch.complex64, device=dev)
    w = torch.rand(n, b, b // 2 + 1, device=dev)
    ops = ab.symmetry_ops(sym).to(dev)
    kz = None
    if ewald:                                        # an exaggerated curvature: up to ~1 cycle / box off the plane
        V0 = ab.Volume(b, dev, pad=pad, spectrum=False)
        kz = 0.1 * (V0.fy[:, None] ** 2 + V0.fx[None, :] ** 2) / b

    def run():
        W = ab.Volume(b, dev, pad=pad, spectrum=False)
        if mag:
            W.mag = torch.tensor([[1.02, 0.01], [-0.01, 0.98]], device=dev)
        W.insert(x, w, A, kmax=b / 2 - 2, ops=ops if len(ops) > 1 else None, kz=kz)
        W.insert(x[:3], w[:3], A[:3], kmax=b / 2 - 5, kz=None if kz is None else -kz)
        # (completed: a point on the x = 0 plane may go in as itself or as its mate, by the sign of a rounding error -
        # the 2-fold operators of D2 put many there; the completed plane holds both either way)
        W._finish()
        return W.acc.clone()
    a0, a1 = _both(run, monkeypatch)
    assert float((a0 - a1).abs().max() / a0.abs().max()) < 1e-5


@pytest.mark.parametrize("pad,sym", [(2, "C1"), (1, "C3")])
def test_insert_support_matches_shifted_inserts(kernels, monkeypatch, pad, sym):
    """Volume.insert_support (each particle at K rotations and shifts, weighted; only some rows) = K insert() calls
    of the shifted, weighted images of those rows (refine_particles' marginalised back-projection)."""
    _need_scatter(kernels)
    dev = kernels
    b = 32 if gpu.is_gpu(dev) else 20
    torch.manual_seed(2)
    n, K, box_a = 8, 3, 40.0
    ph = 2 * torch.pi / box_a
    A = ab.euler_to_matrix(torch.rand(n) * 360, torch.rand(n) * 180, torch.rand(n) * 360).to(dev)
    D = ab.euler_to_matrix(torch.rand(n * K) * 4, torch.rand(n * K) * 4, torch.rand(n * K) * 4).to(dev).reshape(n, K, 3, 3)
    Ak = D @ A[:, None]
    tk = (torch.rand(n, K, 2, device=dev) - 0.5) * 6
    wv, wd = torch.rand(n, K, device=dev), torch.rand(n, K, device=dev)
    wd[0, 1] = 0.0                                   # a left-out point
    x = torch.randn(n, b, b // 2 + 1, dtype=torch.complex64, device=dev)
    ctf = torch.randn(n, b, b // 2 + 1, device=dev)
    rows = torch.tensor([0, 2, 3, 6], device=dev)
    ops = ab.symmetry_ops(sym).to(dev) if sym != "C1" else None
    kmax = b / 2 - 3

    def fused():
        W = ab.Volume(b, dev, pad=pad, spectrum=False)
        assert W.insert_support(x, ctf, rows, Ak, tk, wv, wd, kmax, ph, ops)
        W._finish()
        return W.acc.clone()

    def plain():
        W = ab.Volume(b, dev, pad=pad, spectrum=False)
        fy, fx = W.fy, W.fx
        for k in range(K):
            keep = rows[wd[rows, k] != 0]
            t_ = tk[keep, k]
            e = torch.exp(1j * ph * (fx[None, None, :] * t_[:, 0, None, None] + fy[None, :, None] * t_[:, 1, None, None]))
            W.insert(x[keep] * e * ctf[keep] * wv[keep, k, None, None], ctf[keep] ** 2 * wd[keep, k, None, None],
                     Ak[keep, k], kmax=kmax, ops=ops)
        W._finish()
        return W.acc.clone()
    monkeypatch.setenv("CELERIS_SPLAT", "0")
    a0 = plain()
    monkeypatch.setenv("CELERIS_SPLAT", "1")
    monkeypatch.setenv("CELERIS_SPLAT_SCATTER", "1")     # the kernel itself, also on ROCm (off there by default)
    a1 = fused()
    assert float((a0 - a1).abs().max() / a0.abs().max()) < 1e-5



def test_score_local_matches_projections(kernels, monkeypatch):
    """Volume.score_local (slices scored where they are sampled) = refine_particles' scores of stored projections:
    cross over the 3 x 3 shift grid (s = row-major in y, x) and the CTF-weighted power."""
    dev = kernels
    if not gpu.is_gpu(dev):
        # Triton's CPU interpreter cannot run this kernel: from Triton 3.6 its per-row scalar loads (tl.load(rows_ptr +
        # r)) raise "only 0-dimensional arrays can be converted to Python scalars", even in a process of its own (and
        # before, the interpreter's state between kernels broke it after other suites). The compiled kernel is checked
        # on a GPU (12 passed on an RTX 5080).
        pytest.skip("score_local's kernel runs compiled on a GPU only (Triton's CPU interpreter cannot run it)")
    b = 32 if gpu.is_gpu(dev) else 20
    torch.manual_seed(4)
    V = ab.Volume(b, dev, pad=2).projection_layout()
    V.set_real(torch.randn(b, b, b, device=dev))
    n, J, box_a, d = 6, 9, 40.0, 0.7
    ph = 2 * torch.pi / box_a
    keep = V.kr <= b / 2 - 3
    F = int(keep.sum())
    A = ab.euler_to_matrix(torch.rand(n) * 360, torch.rand(n) * 180, torch.rand(n) * 360).to(dev)
    Al = ab.local_rotations(2.0, 1).to(dev)[None] @ A[:, None]                   # (n, 9, 3, 3)
    q = torch.randn(n, F, dtype=torch.complex64, device=dev)
    c2 = torch.rand(n, F, device=dev)
    _, kx, ky = V._masked(keep)[:3]
    ts = torch.tensor([-1.0, 0.0, 1.0], device=dev) * d
    sx, sy = torch.meshgrid(ts, ts, indexing="xy")
    sg = torch.stack([sx.reshape(-1), sy.reshape(-1)], 1)
    E = torch.exp(-1j * ph * (sg[:, 0, None] * kx[None] + sg[:, 1, None] * ky[None]))     # (9, F)
    rows = torch.tensor([1, 4, 5], device=dev)
    monkeypatch.setenv("CELERIS_SPLAT", "0")
    P = V.project(Al[rows].reshape(-1, 3, 3), keep).reshape(len(rows), J, F)
    cr0 = (P @ (q[rows][..., None] * E.T[None])).real
    pw0 = (P.abs() ** 2 * c2[rows][:, None]).sum(-1)
    monkeypatch.setenv("CELERIS_SPLAT", "1")
    cr1, pw1 = V.score_local(Al[rows], keep, rows, q, c2, torch.exp(-1j * ph * d * kx), torch.exp(-1j * ph * d * ky))
    assert float((cr0 - cr1).abs().max() / cr0.abs().max()) < 1e-4
    assert float((pw0 - pw1).abs().max() / pw0.abs().max()) < 1e-4


def test_score_tile_choice(monkeypatch):
    """The tiled score kernel (SCORE_TILE orientations of a row per program) runs on NVIDIA GPUs for rows of at least
    SCORE_TILE_MIN_J orientations; fewer orientations, ROCm, XPU, the CPU and CELERIS_SPLAT_SCORE_TILE=0 keep the
    kernel with one orientation per program."""
    from types import SimpleNamespace
    cuda, other = SimpleNamespace(is_cuda=True), SimpleNamespace(is_cuda=False)
    monkeypatch.setattr(gpu, "is_rocm", lambda: False)
    monkeypatch.delenv("CELERIS_SPLAT_SCORE_TILE", raising=False)
    assert splat.score_tile(27, cuda) == splat.SCORE_TILE and splat.score_tile(splat.SCORE_TILE_MIN_J, cuda)
    assert splat.score_tile(splat.SCORE_TILE_MIN_J - 1, cuda) is None and splat.score_tile(27, other) is None
    jt, blk, nw = splat.SCORE_TILE
    assert jt & (jt - 1) == 0 and blk & (blk - 1) == 0 and nw >= 1          # tl.arange needs powers of two
    monkeypatch.setenv("CELERIS_SPLAT_SCORE_TILE", "0")
    assert splat.score_tile(27, cuda) is None
    monkeypatch.delenv("CELERIS_SPLAT_SCORE_TILE")
    monkeypatch.setattr(gpu, "is_rocm", lambda: True)
    assert splat.score_tile(27, cuda) is None


@pytest.mark.parametrize("J", [4, 7, 16, 27, 33])
@pytest.mark.parametrize("half", [False, True])
def test_score_tiles_match_one_orientation_per_program(kernels, monkeypatch, J, half):
    """splat.score with SCORE_TILE orientations per program (the last tile of a row partly empty) gives the scores of
    the kernel with one orientation per program, for the float32 spectrum and fastsearch's float16 copy, on a subset
    of the rows."""
    dev = kernels
    if not gpu.is_gpu(dev) or splat.score_tile(16, torch.zeros(1, device=dev)) is None:
        pytest.skip("the tiled score kernel runs compiled on an NVIDIA GPU only")
    b = 48
    torch.manual_seed(7)
    V = ab.Volume(b, dev, pad=2).projection_layout()
    V.set_real(torch.randn(b, b, b, device=dev))
    keep = V.kr <= b / 2 - 4
    n, box_a, d = 11, 60.0, 0.8
    ph = 2 * torch.pi / box_a
    F = int(keep.sum())
    A = ab.euler_to_matrix(torch.rand(n) * 360, torch.rand(n) * 180, torch.rand(n) * 360).to(dev)
    jit = ab.euler_to_matrix(torch.rand(n * J) * 4, torch.rand(n * J) * 4, torch.rand(n * J) * 4).to(dev)
    Al = (jit.view(n, J, 3, 3) @ A[:, None]).contiguous()
    q = torch.randn(n, F, dtype=torch.complex64, device=dev)
    c2 = torch.rand(n, F, device=dev)
    kx, ky, chk = V._kxy(keep)
    ex, ey = torch.exp(-1j * ph * d * kx), torch.exp(-1j * ph * d * ky)
    rows = torch.tensor([0, 3, 4, 9, 10], device=dev)
    ft = V.ft.half() if half else V.ft
    monkeypatch.setenv("CELERIS_SPLAT_SCORE_TILE", "0")
    cr0, pw0 = splat.score(ft, Al[rows], rows, q, c2, kx, ky, chk, ex, ey)
    monkeypatch.setenv("CELERIS_SPLAT_SCORE_TILE", "1")
    assert splat.score_tile(J, ft) is not None
    cr1, pw1 = splat.score(ft, Al[rows], rows, q, c2, kx, ky, chk, ex, ey)
    assert torch.isfinite(cr1).all() and torch.isfinite(pw1).all()
    assert float((cr0 - cr1).abs().max() / cr0.abs().max()) < 1e-4
    assert float((pw0 - pw1).abs().max() / pw0.abs().max()) < 1e-4


@pytest.mark.parametrize("C", [1, 8, 12])
def test_slices_match_torch(kernels, monkeypatch, C):
    """covmodes' multi-channel half-grid slices and their adjoint: the kernel = the grid_sample path."""
    from celeris import covmodes as cm
    dev = kernels
    b, n = (24 if gpu.is_gpu(dev) else 12), 6
    torch.manual_seed(2)
    G = 2 * b
    fth = cm.ft_half(torch.randn(C, b, b, b, device=dev), G)
    A = ab.euler_to_matrix(torch.rand(n) * 360, torch.rand(n) * 180, torch.rand(n) * 360).to(dev)
    from celeris.engine import freqs
    fy, fx = freqs(b, dev)
    band = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) <= b / 2 - 1
    kx = fx[None, :].expand(b, -1)[band].float() * 2
    ky = fy[:, None].expand(-1, len(fx))[band].float() * 2
    w = torch.rand(n, len(kx), device=dev)
    ref = cm._slices_torch(fth, A, kx, ky, w)
    out = splat.slices(fth, A, kx, ky, w)
    assert float((out - ref).abs().max()) < 1e-5 * float(ref.abs().max())
    _need_scatter(dev)
    R = torch.randn_like(ref)
    x = torch.zeros_like(fth).requires_grad_(True)
    (cm._slices_torch(x, A, kx, ky, w) * R).sum().backward()
    g = splat.slices_adjoint(torch.zeros_like(fth), R, A, kx, ky, w)
    assert float((g - x.grad).abs().max()) < 1e-5 * float(x.grad.abs().max())


def test_ramp_grad_is_the_matrix_products(kernels):
    """Polish's fused track-gradient kernel (splat.ramp_grad) against its matrix-product form (polish._ramp_grad)."""
    from celeris import polish as po
    dev = kernels
    g = torch.Generator().manual_seed(4)
    # one row block (R 37 < BR 64), three with a partial last one (R 150, BR 64), five narrow blocks with BC 256 > C
    for B, n, R, C in ((3, 7, 37, 19), (2, 5, 150, 19), (2, 4, 37, 140)):
        G = torch.randn(B, n, R, C, generator=g, dtype=torch.complex64).to(dev)
        cf = torch.randn(B, 3, 2, generator=g).to(dev)
        ky, kx = (torch.randn(R, generator=g) * 0.2).to(dev), (torch.rand(C, generator=g) * 0.2).to(dev)
        basis = po._basis(n, dev)
        M = torch.cat([G.real, G.imag], -1).reshape(B * n, R, 2 * C)
        a = po._ramp_grad(M, cf, basis, ky, kx)
        b = po._ramp_grad_fused(G.reshape(B * n, R, C), cf, basis, ky, kx)
        assert float((a - b).abs().max() / a.abs().max()) < 1e-5, (R, C)


def test_tile_sums_are_the_torch_sums(kernels):
    """Motion correction's fused sums over a tile's frames (splat.tile_sums) against the in-place products and sums
    (preprocess._tile_sums): an even and an odd number of frames, a point count that is not a multiple of the block."""
    from celeris import preprocess as pp
    dev = kernels
    g = torch.Generator().manual_seed(7)
    for n, T, H in ((6, 3, 32), (5, 2, 24), (1, 1, 16)):
        W = H // 2 + 1
        ft = torch.randn(n, T, H, W, generator=g, dtype=torch.complex64).to(dev)
        ky, kx = pp._grid(H, H, 1.3, dev)
        sh = (torch.randn(n * T, 2, generator=g) * 4).to(dev)
        ey, ex = pp._shift_factors(ky, kx, sh[:, 1], sh[:, 0])
        w = torch.rand(n, H, W, generator=g).to(dev)
        a = pp._tile_sums(ft.clone(), ey.view(n, T, H, 1), ex.view(n, T, 1, W), w)
        b = splat.tile_sums(ft, ey.view(n, T, H), ex.view(n, T, W), w)
        assert a.shape == b.shape == (T, 4, H, W)
        assert float((a - b).abs().max() / a.abs().max()) < 1e-5, (n, T, H)
        # the weighted sum over all frames is the even frames' plus the odd frames'
        assert float((b[:, 1] - b[:, 2] - b[:, 3]).abs().max()) < 1e-5 * float(b.abs().max())


def test_tile_sums_keep_a_frame_s_non_finite_value_in_its_own_parity(kernels):
    """A NaN / inf spectrum value of one frame: in the plain sum, the weighted sum and its own parity's sum, not in
    the other parity's - as the torch sums over every second frame (a product with the parity as 0 / 1 put it in
    both)."""
    from celeris import preprocess as pp
    dev = kernels
    g = torch.Generator().manual_seed(9)
    n, T, H = 5, 2, 16
    W = H // 2 + 1
    ft = torch.randn(n, T, H, W, generator=g, dtype=torch.complex64)
    ft[2, 0, 3, 4] = float("nan")                    # an even frame of tile 0
    ft[1, 1, 5, 6] = complex(float("inf"), 0.0)      # an odd frame of tile 1
    ft = ft.to(dev)
    ky, kx = pp._grid(H, H, 1.3, dev)
    sh = (torch.randn(n * T, 2, generator=g) * 4).to(dev)
    ey, ex = pp._shift_factors(ky, kx, sh[:, 1], sh[:, 0])
    w = (0.2 + torch.rand(n, H, W, generator=g)).to(dev)
    a = pp._tile_sums(ft.clone(), ey.view(n, T, H, 1), ex.view(n, T, 1, W), w)
    b = splat.tile_sums(ft, ey.view(n, T, H), ex.view(n, T, W), w)
    fin = lambda x: torch.isfinite(torch.view_as_real(x)).all(-1)
    assert torch.equal(fin(a), fin(b))
    assert bool(fin(b[0, 3]).all()) and not bool(fin(b[0, 2, 3, 4]))      # tile 0: odd sum clean, even sum not
    assert bool(fin(b[1, 2]).all()) and not bool(fin(b[1, 3, 5, 6]))      # tile 1: even sum clean, odd sum not
    ok = fin(a)
    assert float((a[ok] - b[ok]).abs().max() / a[ok].abs().max()) < 1e-5


@pytest.mark.parametrize("b,pad,sym,sh,mag", [(32, 2, "C1", 9, False), (31, 1, "C3", 25, True),
                                                 (64, 2, "C1", 9, False)])
def test_soft_insert_matches_individual_hypotheses(kernels, monkeypatch, b, pad, sym, sh, mag):
    """The grouped kernel equals explicit posterior-weighted insertions, including repeated particles, odd-box
    centring, anisotropic magnification, symmetry, zero weights and unequal contrast / particle weights."""
    _need_scatter(kernels)
    dev = kernels
    torch.manual_seed(71)
    n = 4
    rows = torch.tensor([0, 0, 1, 1, 1, 3, 3], device=dev)
    if b == 64:
        # Partial frequency tile and a final group with just five valid rotations.
        monkeypatch.setattr(splat, "_soft_rows", lambda *args: 16)
        rows = rows.repeat_interleave(3)
    R = len(rows)
    A = ab.euler_to_matrix(torch.rand(R) * 360, torch.rand(R) * 180, torch.rand(R) * 360).to(dev)
    t0 = torch.randn(n, 2, device=dev)
    t = t0[rows]
    weights = torch.rand(R, sh, device=dev)
    weights[weights < 0.5] = 0
    weights[0] = 0
    weights /= weights.sum().clamp_min(1e-30)
    wv = torch.rand(n, device=dev)[rows]
    wd = wv * (0.2 + torch.rand(n, device=dev)[rows])
    x = torch.randn(n, b, b // 2 + 1, dtype=torch.complex64, device=dev)
    ctf = torch.randn(n, b, b // 2 + 1, device=dev)
    gs = torch.arange(int(sh ** 0.5), device=dev).float() - int(sh ** 0.5) // 2
    sg = torch.stack(torch.meshgrid(gs, gs, indexing="xy"), -1).reshape(-1, 2) * 0.3
    ph, kmax = 2 * torch.pi / 43, b / 2 - 3
    ops = ab.symmetry_ops(sym).to(dev)

    def volume():
        v = ab.Volume(b, dev, pad=pad, spectrum=False)
        if mag:
            v.mag = torch.tensor([[1.02, 0.01], [-0.01, 0.98]], device=dev)
        return v

    monkeypatch.setenv("CELERIS_SPLAT", "0")
    plain = volume()
    for s in range(sh):
        tk = t + sg[s]
        ramp = torch.exp(1j * ph * (plain.fx[None, None, :] * tk[:, 0, None, None]
                                   + plain.fy[None, :, None] * tk[:, 1, None, None]))
        w = weights[:, s, None, None]
        plain.insert(x[rows] * ctf[rows] * ramp * (wv[:, None, None] * w),
                     ctf[rows].square() * (wd[:, None, None] * w), A, kmax, ops)
    plain._finish()
    monkeypatch.setenv("CELERIS_SPLAT", "1")
    monkeypatch.setenv("CELERIS_SPLAT_SCATTER", "1")
    fused = volume()
    assert fused.insert_soft(x, ctf, rows, A, t, wv, wd * weights.sum(1), weights, sg, kmax, ph, ops)
    fused._finish()
    assert (plain.acc - fused.acc).abs().max() / plain.acc.abs().max() < 2e-5


@pytest.mark.parametrize("b,pad,sh,layout", [(32, 2, 9, True), (31, 1, 25, False)])
def test_soft_moments_keep_posterior_variance(kernels, monkeypatch, b, pad, sh, layout):
    dev = kernels
    if not gpu.is_gpu(dev):
        pytest.skip("streaming moments require compiled GPU kernels")
    torch.manual_seed(72)
    n, J = 3, 11  # not a multiple of the rotation tile
    v = ab.Volume(b, dev, pad=pad)
    v.set_real(torch.randn(b, b, b, device=dev))
    if layout:
        v.projection_layout()
    v.mag = torch.tensor([[1.02, 0.01], [-0.01, 0.98]], device=dev)
    A = ab.euler_to_matrix(torch.rand(n * J) * 360, torch.rand(n * J) * 180, torch.rand(n * J) * 360).to(dev).reshape(n, J, 3, 3)
    keep = v.kr <= b / 2 - 3
    weights = torch.rand(n, J, sh, device=dev)
    weights[:, ::3] = 0
    weights /= weights.sum((1, 2), keepdim=True)
    # Also exercise a concentrated posterior and a best slice whose posterior mass was left out.
    weights[0] = 0
    weights[0, 1, 0] = 1
    best_j = torch.tensor([0, 4, 7], device=dev)
    _, fx, fy = v._masked(keep)[:3]
    sg = torch.randn(sh, 2, device=dev)
    phases = torch.exp(-1j * 0.15 * (sg[:, 0, None] * fx + sg[:, 1, None] * fy))
    monkeypatch.setenv("CELERIS_SPLAT", "0")
    P = v.project(A.reshape(-1, 3, 3), keep).reshape(n, J, -1)
    H = ((weights.transpose(1, 2).to(torch.complex64) @ P) * phases).sum(1)
    power = (weights.sum(2)[..., None] * P.abs().square()).sum(1)
    monkeypatch.setenv("CELERIS_SPLAT", "1")
    hm, pm, bm = v.soft_moments(A, keep, weights, phases, best_j)
    for actual, expected in ((hm, H), (pm, power), (bm, P[torch.arange(n, device=dev), best_j])):
        assert (actual - expected).abs().max() / expected.abs().max() < 2e-5
    # The expected residual equals the explicit sum over every hypothesis; |x - E(model)|^2 is insufficient.
    x = torch.randn_like(H) * P.abs().mean()
    residual = x.abs().square() - 2 * (x.conj() * hm).real + pm
    explicit = torch.zeros_like(residual)
    for s in range(sh):
        explicit += (weights[:, :, s, None] * (x[:, None] - P * phases[s]).abs().square()).sum(1)
    # A concentrated posterior can nearly cancel x and the model. Bound roundoff by the input power,
    # rather than requiring relative accuracy against a residual arbitrarily close to zero.
    error_bound = 3e-5 * (x.abs().square() + power)
    assert ((residual - explicit).abs() <= error_bound.clamp_min(1e-10)).all()
    mean_only = (x - hm).abs().square()
    assert (explicit[1:] - mean_only[1:]).abs().max() > 0.1 * power[1:].max()


@pytest.mark.skipif(not gpu.available() or gpu.count() < 2, reason="needs two GPUs")
def test_a_run_on_the_second_gpu_uses_the_fused_kernels(monkeypatch, capsys):
    """An inline / API run pinned to GPU 1 left GPU 0 current: Triton launches on the current device, refused every
    fused kernel ("Pointer argument cannot be accessed from Triton (cpu tensor?)") and the run went on the torch
    paths. pick_devices makes the run's GPU current, and the projection there is the fused kernel's."""
    from celeris import cli
    monkeypatch.setenv("CELERIS_GPU_LOCKS", "off")
    monkeypatch.setattr(splat, "_STATE", {"ok": None, "why": ""})
    monkeypatch.setenv("CELERIS_SPLAT", "1")
    torch.cuda.set_device(0)
    try:
        devs = cli.pick_devices("1", 10)
        assert devs == [gpu.device(1)] and torch.cuda.current_device() == 1
        dev = devs[0]
        V = ab.Volume(32, dev, pad=2)
        V.set_real(torch.randn(32, 32, 32, device=dev))
        A = ab.euler_to_matrix(torch.rand(5) * 360, torch.rand(5) * 180, torch.rand(5) * 360)
        p = V.project(A)
        torch.cuda.synchronize(dev)
        assert splat._STATE["ok"] is True and p.device == torch.device(dev)
        assert "unavailable" not in capsys.readouterr().out
    finally:
        torch.cuda.set_device(0)


def test_fused_kernels_on_a_gpu_that_is_not_current(monkeypatch):
    """Triton launches on the current device: a projection / insertion on another card, the current device left
    alone (a run that did not go through pick_devices: api inline, scripts), read that card's memory from the wrong
    one. Every launch goes through gpu.launch(kernel, grid, the tensors' device): the fused kernels on the last card
    equal the torch paths there. Needs two GPUs."""
    if not gpu.is_gpu(gpu.default()) or gpu.count() < 2:
        pytest.skip("needs two GPUs")
    other = gpu.device(gpu.count() - 1)
    assert torch.device(other).index != gpu._current()
    monkeypatch.setattr(splat, "_STATE", {"ok": None, "why": ""})
    torch.manual_seed(0)
    V = ab.Volume(32, other, pad=2)
    V.set_real(torch.randn(32, 32, 32, device=other))
    A = ab.euler_to_matrix(torch.rand(5) * 360, torch.rand(5) * 180, torch.rand(5) * 360)
    p0, p1 = _both(lambda: V.project(A), monkeypatch)
    gpu.synchronize(other)
    assert splat._STATE["ok"] is True and p1.device == torch.device(other)
    assert float((p0 - p1).abs().max() / p0.abs().max()) < 1e-5


def test_grid_adding_kernels_are_not_built_below_sm70(monkeypatch):
    """On an NVIDIA GPU below compute capability 7.0 (GTX 1080 Ti: ptxas refuses the relaxed float atomics) the
    grid-adding kernels are not tried - before any build - and the reading kernels stay on (a failed build turned
    off every kernel); the capability is read per device."""
    import types
    built = []
    monkeypatch.setattr(splat, "_STATE", {"ok": None, "why": ""})
    monkeypatch.setattr(splat, "_OLD", {})
    monkeypatch.setattr(splat, "_build", lambda: built.append(1))
    monkeypatch.setattr(splat.gpu, "is_rocm", lambda: False)
    monkeypatch.setattr(splat.gpu, "kernel_fallback", lambda *a, **k: pytest.fail("a kernel was turned off"))
    for var in ("CELERIS_SPLAT", "CELERIS_SPLAT_SCATTER", "CELERIS_SPLAT_SCORE"):
        monkeypatch.delenv(var, raising=False)
    caps = {0: (6, 1), 1: (8, 9), 2: (7, 0)}
    monkeypatch.setattr(splat.gpu, "nvidia_arch", lambda dev: ("GPU", caps[dev.index], []))
    t = {i: types.SimpleNamespace(is_cuda=True, device=torch.device("cuda", i)) for i in caps}
    assert splat.enabled(t[0], scatter=True) is False and not built        # refused before the build
    assert splat.enabled(t[1], scatter=True) is True and splat.enabled(t[2], scatter=True) is True
    assert splat.enabled(t[0]) and splat.enabled(t[0], score=True)         # reading / scoring kernels on
    assert splat.enabled(t[0], scatter=True) is False and splat._STATE["ok"] and len(built) == 1
    monkeypatch.setenv("CELERIS_SPLAT_SCATTER", "1")
    assert splat.enabled(t[0], scatter=True) is False                      # cannot be built there at all


@pytest.mark.parametrize("sym", ["C1", "D2"])
def test_noise_variance_channel_matches_torch(kernels, monkeypatch, sym):
    """A noise-group Volume (nch 4: + each point's squared value weight x trilinear weight^2, refdenmod.combine_groups)
    filled by the support kernel (weighted, shifted points) = the torch path's insert(v2=); and insert()'s kernel =
    its torch path; symmetrised by the kernel = by the loop."""
    _need_scatter(kernels)
    dev = kernels
    b = 32 if gpu.is_gpu(dev) else 16
    torch.manual_seed(3)
    n, K, box_a = 6, 2, 40.0
    ph = 2 * torch.pi / box_a
    A = ab.euler_to_matrix(torch.rand(n) * 360, torch.rand(n) * 180, torch.rand(n) * 360).to(dev)
    D = ab.euler_to_matrix(torch.rand(n * K) * 4, torch.rand(n * K) * 4, torch.rand(n * K) * 4).to(dev).reshape(n, K, 3, 3)
    Ak = D @ A[:, None]
    tk = (torch.rand(n, K, 2, device=dev) - 0.5) * 6
    wv, wd = torch.rand(n, K, device=dev), torch.rand(n, K, device=dev)
    x = torch.randn(n, b, b // 2 + 1, dtype=torch.complex64, device=dev)
    ctf = torch.randn(n, b, b // 2 + 1, device=dev)
    rows = torch.arange(n, device=dev)
    ops = ab.symmetry_ops(sym).to(dev)
    kmax = b / 2 - 3

    def vol():
        W = ab.Volume(b, dev, pad=2, spectrum=False)
        W.nch = 4
        W.clear()
        return W

    def fused():
        W = vol()
        assert W.insert_support(x, ctf, rows, Ak, tk, wv, wd, kmax, ph, None)
        W.symmetrize(ops)
        return W.acc.clone()

    def plain():
        W = vol()
        fy, fx = W.fy, W.fx
        for k in range(K):
            t_ = tk[:, k]
            e = torch.exp(1j * ph * (fx[None, None, :] * t_[:, 0, None, None] + fy[None, :, None] * t_[:, 1, None, None]))
            W.insert(x * e * ctf * wv[:, k, None, None], ctf ** 2 * wd[:, k, None, None], Ak[:, k], kmax=kmax,
                     v2=(ctf * wv[:, k, None, None]) ** 2)
        W.symmetrize(ops)
        return W.acc.clone()
    monkeypatch.setenv("CELERIS_SPLAT", "0")
    a0 = plain()
    monkeypatch.setenv("CELERIS_SPLAT", "1")
    monkeypatch.setenv("CELERIS_SPLAT_SCATTER", "1")
    a1, a2 = fused(), plain()
    assert a0.shape[1] == 4 and float(a0[:, 3].abs().max()) > 0
    for a in (a1, a2):
        assert float((a0 - a).abs().max() / a0.abs().max()) < 1e-5


@pytest.mark.parametrize("box,pad", [(14, 1), (17, 2), (32, 2)])
def test_fused_solve_grid(kernels: str, monkeypatch: pytest.MonkeyPatch, box: int, pad: int) -> None:
    """Include the origin, the Nyquist plane, truncated shell tables and halfway radii."""
    if not gpu.is_gpu(kernels):
        pytest.skip("requires compiled round-to-nearest division")
    v = ab.Volume(box, kernels, pad=pad, spectrum=False)
    v.clear()
    v.acc.copy_(torch.randn_like(v.acc))
    v.acc[:, 2].abs_()
    v._open = True
    reg = torch.arange(1, box // 2 + 1, device=kernels, dtype=torch.float32)
    monkeypatch.setenv("CELERIS_SPLAT", "0")
    v.solve(reg)
    out = torch.full_like(v.ft, float("nan"))
    splat.solve_grid(v.acc, reg, out, pad)
    assert torch.equal(out, v.ft)


@pytest.mark.parametrize("topk", [1, 8])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("shifts", [1, 9, 21, 25, 49, 57, 61])
def test_profiled_scan_across_chunks(
    kernels: str, monkeypatch: pytest.MonkeyPatch, topk: int, shifts: int, scaled: bool,
    no_kernel_fallback: None,
) -> None:
    if not gpu.is_gpu(kernels):
        pytest.skip("requires compiled round-to-nearest division")
    sel = torch.tensor([1, 3, 4], device=kernels)
    xs = torch.randn(shifts * len(sel), 32, device=kernels, dtype=torch.complex64)
    c2 = torch.rand(len(sel), 32, device=kernels)
    pk = torch.randn(64, 73, device=kernels)
    p2k = torch.rand(32, 73, device=kernels)

    def scan(enabled: bool) -> Any:
        monkeypatch.setattr(splat, "enabled", lambda t: enabled)
        shape = (5, topk) if topk > 1 else (5,)
        scores = torch.full(shape, -torch.inf, device=kernels)
        indices = torch.zeros(shape, dtype=torch.long, device=kernels)
        out = (scores, indices, indices.clone())
        panelscan._global_scan_kept(xs, c2, pk, p2k, 32, shifts, sel, scaled, None, out)
        return out

    torch.testing.assert_close(scan(True), scan(False), rtol=0, atol=0)


@pytest.mark.parametrize("g,pad", [(256, 1), (256, 2), (258, 2)])
def test_gluon_shell_totals(
    g: int, pad: int, monkeypatch: pytest.MonkeyPatch, sm80_device: str, no_kernel_fallback: None,
) -> None:
    """Check every bin including axis, Nyquist, rounding ties and empty inputs."""
    dev = sm80_device
    pytest.importorskip("triton.experimental.gluon")
    monkeypatch.setenv("CELERIS_GLUON_SHELLS", "1")
    h = g // 2
    v = ab.Volume(g // pad, dev, pad=pad, spectrum=False)
    v._acc()
    r = torch.arange(-h, h, dtype=torch.double, device=dev).square()
    bins = ((r[:, None, None] + r[None, :, None] + r[None, None, h:]).sqrt() / pad).round().long()
    weights = torch.ones_like(r[h:]) * 2
    weights[0] = 1
    weights = weights.expand_as(bins).flatten()
    counts = torch.bincount(bins.flatten(), weights)
    for scale in (0, 1):
        v.acc[:, 2].uniform_().mul_(scale)
        sums = torch.bincount(bins.flatten(), weights * v.acc[:, 2])
        actual, copies = ab._shell_totals(v, len(counts))
        torch.testing.assert_close(copies, counts, rtol=0, atol=0)
        torch.testing.assert_close(actual, sums, rtol=0, atol=0)


@pytest.mark.parametrize("filtered", [False, True])
def test_projection_window_preserves_coordinates_and_fallback(
    kernels: str, filtered: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if gpu.nvidia_arch(kernels) is None:
        pytest.skip("NVIDIA reference window")
    dev, b, band = kernels, 192, 51
    torch.manual_seed(18)
    v = ab.Volume(b, dev, pad=2, grid_correct=True, spectrum=False).projection_layout()
    src = torch.randn((b, b, b), device=dev)
    v.set_real(src)
    args = (b / band, b) if filtered else None
    if filtered:
        ab.lowpass(v, *args)
    checked = v.real() if filtered else None
    full = v.ft
    keep = v.kr <= band
    n, j, f = 3, 5, int(keep.sum())
    A = ab.euler_to_matrix(torch.rand(n*j) * 360, torch.rand(n*j) * 180,
                           torch.rand(n*j) * 360).to(dev).reshape(n, j, 3, 3)
    q = torch.randn((n, f), dtype=torch.complex64, device=dev)
    c2 = torch.rand((n, f), device=dev)
    phases = torch.randn((9, f), dtype=torch.complex64, device=dev)
    weights = torch.rand((n, j, 9), device=dev)
    rows = torch.arange(n, device=dev)

    def samples() -> tuple[torch.Tensor, ...]:
        return (v.project(A.flatten(0, 1), keep),
                *v.score_local(A, keep, rows, q, c2, phases[0], phases[1]),
                *v.soft_moments(A, keep, weights, phases, rows))

    expected = samples()
    wide = v.project(2 * A.flatten(0, 1), keep)
    v._window_reference(src, band, args, checked)
    assert v.has_spectrum() and v._ft is None
    assert v._projection_storage().shape[-1] == 2 * (2 * band + 3)
    for got, want in zip(samples(), expected):
        assert torch.equal(got, want)
    if filtered:
        cached = v.real()
        assert torch.equal(cached, checked) and cached.data_ptr() != checked.data_ptr()
    # Build one full batch and a tail from the same rotations. The
    # checked grids must be valid for any subset used by either half.
    poses, rotations = A[:, :1], A[0]
    refs = (v, v)
    angles, grids = ab._local_window_grid(refs, keep, poses, rotations, 2)
    expected_angles = torch.cat([rotations[None, None] @ p[:, :, None] for p in poses.split(2)])
    assert torch.equal(angles, expected_angles)
    for grid in grids:
        assert grid[0] is v._window.cube
        for fn, args_ in [(v.score_local, (rows, q, c2, phases[0], phases[1])),
                          (v.soft_moments, (weights, phases, rows))]:
            ordinary = fn(angles[:, 0], keep, *args_)
            cached = fn(angles[:, 0], keep, *args_, grid)
            assert all(torch.equal(a, b) for a, b in zip(ordinary, cached))
    # Re-projecting winners (or multiple marginal poses) must not repeat
    # the GPU-to-host bounds check already done for the full angle table.
    for subset in (angles[:, 0, 0], angles[:, 0, :2].flatten(0, 1)):
        expected_subset = v.project(subset, keep)
        with monkeypatch.context() as patch:
            patch.setattr(v, "_window_grid", lambda *args: pytest.fail("rechecked a validated subset"))
            assert torch.equal(v.project(subset, keep, _checked=grids[0]), expected_subset)
    assert ab._local_window_grid(refs, keep, 2 * poses, rotations, 2) == (None, (None, None))
    assert ab._local_window_grid(refs, keep, poses, rotations, n) == (None, (None, None))
    assert v._window is not None
    def fail_after_release(source: Any) -> None:
        v.ft = None
        raise gpu.OutOfMemoryError("simulated FFT workspace exhaustion")

    with monkeypatch.context() as patch:
        patch.setattr(v, "set_real", fail_after_release)
        with pytest.raises(gpu.OutOfMemoryError):
            _ = v.ft
    assert v._window is not None and torch.equal(samples()[0], expected[0])
    # Same mask, nonorthogonal matrices request frequencies outside the window.
    assert torch.equal(v.project(2 * A.flatten(0, 1), keep), wide)
    assert v._window is None and torch.equal(v.ft, full)
    v._window_reference(src, band, args, checked)
    v.ft = None
    assert not v.has_spectrum() and v.ft is None


@pytest.mark.parametrize("shifts,height", [(5, 88), (7, 46), (9, 70)])
def test_class_shift_reference_slice(kernels: str, shifts: int, height: int) -> None:
    arch = gpu.nvidia_arch(kernels)
    if not arch or arch[1] < (8, 0):
        pytest.skip("Class2D real shift kernel requires SM80 or later")
    generator = torch.Generator(device=kernels).manual_seed(180)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, device=kernels, dtype=torch.complex64)

    phase = rand(shifts, height)
    # Odd particle count, incomplete final block and non-contiguous output.
    spectra = rand(height, 63, 301 * shifts)
    scores = torch.full((shifts, 68, 301, shifts), -1., device=kernels)
    dst = scores[:, 2:65]
    splat.class_shift(phase, spectra, dst)
    expected = (phase @ spectra.flatten(1)).real.view_as(dst)
    assert torch.equal(dst.view(torch.int32), expected.view(torch.int32))
    power = rand(301, 68).real.contiguous()[:, 2:65]
    prior = rand(68).real.contiguous()[2:65]
    splat.class_shift(phase, spectra, dst, power, prior)
    expected = 2 * expected - power.T[None, :, :, None] + prior[None, :, None, None]
    assert torch.equal(dst.view(torch.int32), expected.view(torch.int32))
    assert (scores[:, :2] == -1).all() and (scores[:, 65:] == -1).all()


def test_chunked_shift_ties_and_tail(kernels: str) -> None:
    if not gpu.is_gpu(kernels):
        pytest.skip("requires a GPU matrix product")
    rows = torch.zeros(49, 7, 1, device=kernels)
    rows[16:18, 0] = 2.
    rows[34, 1] = 3.
    rows[48, 2] = 4.
    rows[18, 3] = rows[47, 3] = float("nan")
    rows[0, 4] = rows[34, 4] = 1.
    rows[48, 5] = 1.
    rows[:, 6] = -float("inf")
    panel = torch.ones(1, 137, device=kernels)
    power = torch.ones(7, 137, device=kernels)
    power[5] = 2. ** 31
    saved = power.clone()
    expected = ((rows @ panel) - 0.5 * power).max(0)
    scores, offsets = splat.shift_chunks(rows.flatten(0, 1), panel, power, 49, 17)
    assert torch.equal(power, saved)
    torch.testing.assert_close(scores, expected.values, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(offsets.long(), expected.indices)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_complex_power_preserves_separate_rounding(dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    dev = gpu.default()
    x = torch.randn(3, 5, 257, dtype=dtype, generator=torch.Generator().manual_seed(121)).to(dev)
    if gpu.sm80_or_newer(x.device) and splat.enabled(x):
        monkeypatch.setattr(gpu, "kernel_fallback", lambda name, exc: pytest.fail(str(exc)))
    for view in (x, x.transpose(0, 1), x[:, :, :0], x.detach().requires_grad_()):
        expected = torch.view_as_real(view).square().sum(-1)
        got = splat.complex_power(view)
        assert torch.equal(got, expected)
        if view.requires_grad:
            assert torch.equal(torch.autograd.grad(got.sum(), view)[0], 2 * view)
    if dtype == torch.complex64 and gpu.sm80_or_newer(x.device) and splat.enabled(x):
        # Exercise the fused path above its launch threshold with a partial final block.
        large = x.repeat(2177, 1, 1)
        assert torch.equal(splat.complex_power(large), torch.view_as_real(large).square().sum(-1))


@pytest.mark.parametrize("shared", [True, False])
def test_score_inputs(shared: bool, no_kernel_fallback: None) -> None:
    dev = gpu.default()
    gen = torch.Generator(device=dev).manual_seed(28)
    def rand(shape: tuple[int, ...], dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.randn(shape, device=dev, generator=gen, dtype=dtype)

    shape = (7, 513)
    x, phase = rand(shape, torch.complex64), rand(shape, torch.complex64)
    ctf, inv = rand(shape), rand(shape[1:] if shared else shape)
    weight = ctf * inv
    for view in (x, x.conj(), x.detach().requires_grad_()):
        q, power = splat.score_inputs(view, phase, ctf, inv)
        assert torch.equal(q, view.conj() * phase * weight)
        assert torch.equal(power, ctf * weight)
        assert q.requires_grad == view.requires_grad
    if gpu.sm80_or_newer(x.device) and splat.enabled(x, score=True):
        # Cross the fusion threshold with a partial block and both weight layouts.
        x, phase, ctf = (v.repeat(1, 2337) for v in (x, phase, ctf))
        inv = inv.repeat(2337) if shared else inv.repeat(1, 2337)
        q, power = splat.score_inputs(x, phase, ctf, inv)
        assert torch.equal(q, x.conj() * phase * (ctf * inv))
        assert torch.equal(power, ctf * (ctf * inv))


def test_tomo_window_bits(kernels: str) -> None:
    """Exercise both kernels directly, including padding, row boundaries and a partial block."""
    if not gpu.sm80_or_newer(kernels):
        pytest.skip("Tomography windows require SM80 or later")
    from celeris.tomo_refine_terms import _sample_origins

    rng = torch.Generator(device=kernels).manual_seed(47)
    opts = dict(device=kernels, generator=rng)
    m, rotations, freqs, width = 7, 11, 43, 13
    x = torch.randn(m, freqs, dtype=torch.complex64, **opts)
    proj = torch.randn(m, rotations, freqs, dtype=torch.complex64, **opts)
    rc = torch.randperm(width**2, **opts)[:freqs]
    padded = splat.tomo_spectrum(x, proj, rc, width**2)
    expected = torch.zeros_like(padded)
    expected[:, rc] = (x[:, None] * proj).flatten(0, 1)
    assert torch.equal(padded.view(torch.int32), expected.view(torch.int32))

    grid = torch.randn(padded.shape, **opts).view(m, rotations, -1)
    xy = torch.randint(width - 1, (m, 2, freqs), **opts)
    frac = torch.rand(m, 2, freqs, **opts)
    index = (xy[:, 1] * width + xy[:, 0]).int()
    actual = splat.tomo_origins(grid, index, frac, width)
    expected = _sample_origins(grid, xy, frac, width, None)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))

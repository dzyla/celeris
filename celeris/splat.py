# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fused GPU kernels (Triton) for the two hot loops of 3D refinement: inserting image spectra into a Volume's
half-grid accumulators (trilinear splatting with the Friedel mate rule) and sampling central slices (projection);
Polish's track gradient (ramp_grad: the phase-ramp sums of every particle's frames, polish._fit_tracks_box); the
symmetrisation of accumulators by resampling (symmetrize: Volume.symmetrize's sum, one grid point per lane); and
motion correction's shifted, dose-weighted sums over the frames of a tile (tile_sums: preprocess._local_sums).

The torch paths in abinitio.Volume build every intermediate as a tensor - the 3D coordinates of every point, eight
index and value arrays per point for index_add_, grid_sample's normalised grid and its two-channel output - and the
memory traffic of those, not the arithmetic, sets their speed. Here each point is one thread: its coordinates come
from the orientation and its 2D frequency, and the 8 corners are added (insert) or read (project) in place.

The same numbers as the torch paths (float32; the additions' order differs, as it does between runs of index_add_):
tests/test_splat.py compares both on the GPU. Used only on CUDA devices (NVIDIA, and ROCm, whose PyTorch answers to
"cuda") with Triton importable; CELERIS_SPLAT=0 turns it off (the torch paths). Any failure to compile or launch
turns it off for the process and falls back.

The kernels that add into a grid (insert, insert_support, slices_adjoint: tl.atomic_add of float32) are off on ROCm
by default (`scatter`): on an AMD Instinct MI100 (gfx908, ROCm 7.1 PyTorch, Triton 3.7) the fused insertion was slower
than the torch path (index_add_) - box 240 0.084 vs 0.059 ms per image, box 360 C3 0.59 vs 0.28 ms; Reconstruct of
4,000 images at box 256 0.81 vs 0.53 s - while on NVIDIA it is 3-4x faster (RTX 5090 box 240 0.0075 vs 0.023 ms).
The fused scoring (score: the local search's and score_poses' 3 x 3 shift grids) is off there too (`score`): on the
MI100 PyTorch's scoring path made the Refine3D benchmark (4,000 images at box 256, 3 iterations, warm FFT cache)
63-68 s against 93-101 s, iterations 6.4-6.9 / 13.6-13.9 / 18.6-19.1 s against 8.9 / 17.3 / 22.8 s, the same 3.99 A.
The other reading kernels (project, slices, ramp_grad) stay on (TemplateMatch's are tm2d's own: 0.84 vs 3.0 s on the
MI100). CELERIS_SPLAT_SCATTER / CELERIS_SPLAT_SCORE = 1 turn those kernels on there, 0 off everywhere.
On NVIDIA GPUs below compute capability 7.0 the grid-adding kernels are never built (relaxed atomics need sm_70).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any
import os

import torch

from . import gpu

_STATE = {"ok": None, "why": ""}


def _interpret() -> bool:
    return os.environ.get("TRITON_INTERPRET", "") == "1"


def enabled(t: torch.Tensor, scatter: bool = False, score: bool = False) -> bool:
    """Whether the kernels may run on tensor t's device. scatter: a kernel adding into a grid with float atomics;
    score: the fused scoring - both off on ROCm unless CELERIS_SPLAT_SCATTER / CELERIS_SPLAT_SCORE=1 (slower there
    than the torch paths, module docstring), off everywhere with 0."""
    if os.environ.get("CELERIS_SPLAT", "1") == "0":
        return False
    for on, var in ((scatter, "CELERIS_SPLAT_SCATTER"), (score, "CELERIS_SPLAT_SCORE")):
        if not on:
            continue
        sc = os.environ.get(var, "")
        if sc == "0":
            return False
        if sc != "1" and t.is_cuda:
            if gpu.is_rocm():
                return False
    if not (t.is_cuda or (t.device.type == "xpu" and os.environ.get("CELERIS_XPU_TRITON", "1") != "0")
            or (_interpret() and t.device.type == "cpu")):
        return False
    if scatter and t.is_cuda and _old_nvidia(t):
        return False
    if _STATE["ok"] is None:
        try:
            import triton  # noqa: F401
            import triton.language  # noqa: F401
            _build()
            _STATE["ok"] = True
        except Exception as e:  # no Triton (Windows wheels, XPU), or a broken install
            _STATE["ok"], _STATE["why"] = False, f"{type(e).__name__}: {e}"
            if not isinstance(e, ImportError):          # (Triton there but not working: said; none at all: silent)
                gpu.kernel_fallback("3D projection / insertion (splat.py)", e)
    return bool(_STATE["ok"])


def _old_nvidia(t: torch.Tensor) -> bool:
    """An NVIDIA GPU below compute capability 7.0 (Maxwell, Pascal): ptxas refuses the grid-adding kernels' relaxed
    float atomics there ("Feature '.relaxed' requires .target sm_70 or higher"; GTX 1080 Ti, Triton 3.8), and the
    failed build would turn off every kernel of this module. Those kernels are not tried there; the reading kernels
    are."""
    i = t.device.index
    if i not in _OLD:
        a = gpu.nvidia_arch(t.device)
        _OLD[i] = bool(a) and tuple(a[1]) < (7, 0)
    return _OLD[i]


_OLD: dict = {}


def disable(e: Exception):
    """A kernel failed: the torch paths from now on; a WARNING in the job's run log (gpu.kernel_fallback)."""
    _STATE["ok"], _STATE["why"] = False, f"{type(e).__name__}: {e}"
    gpu.kernel_fallback("3D projection / insertion (splat.py)", e)


_K = {}


def _build():
    # Triton's CPU interpreter resolves helper calls in module globals.
    global _trilinear, _slice_values
    if _K:
        return
    import triton
    import triton.language as tl

    # Publish only a complete registry, even when two workers start together.
    kernels = {}

    def kernel(fn: Callable | None = None, **options: Any) -> Callable:
        if fn is None:
            return lambda function: kernel(function, **options)
        compiled = triton.jit(fn, **options)
        kernels[fn.__name__] = compiled
        return compiled

    @kernel
    def insert(
        acc_ptr: 'tl.tensor', v_ptr: 'tl.tensor', w_ptr: 'tl.tensor', a_ptr: 'tl.tensor', kx_ptr: 'tl.tensor',
        ky_ptr: 'tl.tensor', kz_ptr: 'tl.tensor', v2_ptr: 'tl.tensor', n_pts: 'tl.tensor', P: 'tl.tensor',
        G: 'tl.tensor', H: 'tl.tensor', half_g: 'tl.tensor', HAS_KZ: tl.constexpr, NCH: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        # one point per lane: image i, frequency p; A row-major (n, 3, 3); v (n P 2) float (re, im); w (n P);
        # HAS_KZ: each frequency also lifted by kz (P,) along the beam, A^T (kx, ky, kz) (an Ewald side band)
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_pts
        i = offs // P
        p = offs - i * P
        kx = tl.load(kx_ptr + p, mask=m, other=0.0)
        ky = tl.load(ky_ptr + p, mask=m, other=0.0)
        a = a_ptr + i * 9
        qx = kx * tl.load(a + 0, mask=m, other=0.0) + ky * tl.load(a + 3, mask=m, other=0.0)
        qy = kx * tl.load(a + 1, mask=m, other=0.0) + ky * tl.load(a + 4, mask=m, other=0.0)
        qz = kx * tl.load(a + 2, mask=m, other=0.0) + ky * tl.load(a + 5, mask=m, other=0.0)
        if HAS_KZ:
            kz = tl.load(kz_ptr + p, mask=m, other=0.0)
            qx += kz * tl.load(a + 6, mask=m, other=0.0)
            qy += kz * tl.load(a + 7, mask=m, other=0.0)
            qz += kz * tl.load(a + 8, mask=m, other=0.0)
        vr = tl.load(v_ptr + 2 * offs, mask=m, other=0.0)
        vi = tl.load(v_ptr + 2 * offs + 1, mask=m, other=0.0)
        ww = tl.load(w_ptr + offs, mask=m, other=0.0)
        if NCH == 4:                    # (a noise-variance Volume: each point's squared value weight)
            vv = tl.load(v2_ptr + offs, mask=m, other=0.0)
        neg = qx < 0                    # into the x >= 0 half as the Friedel mate (conjugate)
        qx = tl.where(neg, -qx, qx)
        qy = tl.where(neg, -qy, qy) + half_g
        qz = tl.where(neg, -qz, qz) + half_g
        vi = tl.where(neg, -vi, vi)
        x0f = tl.floor(qx)
        y0f = tl.floor(qy)
        z0f = tl.floor(qz)
        fx = qx - x0f
        fy = qy - y0f
        fz = qz - z0f
        x0 = x0f.to(tl.int64)
        y0 = y0f.to(tl.int64)
        z0 = z0f.to(tl.int64)
        for dz in tl.static_range(2):
            wz = fz if dz == 1 else 1.0 - fz
            zz = z0 + dz
            okz = (zz >= 0) & (zz < G)
            for dy in tl.static_range(2):
                wy = fy if dy == 1 else 1.0 - fy
                yy = y0 + dy
                okzy = okz & (yy >= 0) & (yy < G)
                for dx in tl.static_range(2):
                    wx = fx if dx == 1 else 1.0 - fx
                    xx = x0 + dx
                    ok = m & okzy & (xx < H)
                    wt = wz * wy * wx
                    base = ((zz * G + yy) * H + xx) * NCH
                    tl.atomic_add(acc_ptr + base, vr * wt, mask=ok, sem="relaxed")
                    tl.atomic_add(acc_ptr + base + 1, vi * wt, mask=ok, sem="relaxed")
                    tl.atomic_add(acc_ptr + base + 2, ww * wt, mask=ok, sem="relaxed")
                    if NCH == 4:
                        tl.atomic_add(acc_ptr + base + 3, vv * wt * wt, mask=ok, sem="relaxed")

    # Projection, scoring and moments use the full grid centre for FP32
    # interpolation. Only integer addresses shift into a reference window.
    @triton.jit
    def _trilinear(
        ft_ptr: 'tl.tensor', qx: 'tl.tensor', qy: 'tl.tensor', qz: 'tl.tensor', m: 'tl.tensor', G: 'tl.tensor',
        origin: 'tl.tensor', sc: 'tl.tensor', sz: 'tl.tensor', sy: 'tl.tensor', sx: 'tl.tensor',
    ) -> 'tuple[tl.tensor, tl.tensor]':
        x0f = tl.floor(qx)
        y0f = tl.floor(qy)
        z0f = tl.floor(qz)
        fx = qx - x0f
        fy = qy - y0f
        fz = qz - z0f
        x0 = x0f.to(tl.int64) - origin
        y0 = y0f.to(tl.int64) - origin
        z0 = z0f.to(tl.int64) - origin
        re = tl.zeros(qx.shape, dtype=tl.float32)
        im = tl.zeros(qx.shape, dtype=tl.float32)
        for dz in tl.static_range(2):
            wz = fz if dz == 1 else 1.0 - fz
            zz = z0 + dz
            okz = (zz >= 0) & (zz < G)
            for dy in tl.static_range(2):
                wy = fy if dy == 1 else 1.0 - fy
                yy = y0 + dy
                okzy = okz & (yy >= 0) & (yy < G)
                for dx in tl.static_range(2):
                    wx = fx if dx == 1 else 1.0 - fx
                    xx = x0 + dx
                    ok = m & okzy & (xx >= 0) & (xx < G)
                    o = zz * sz + yy * sy + xx * sx
                    wt = wz * wy * wx
                    re += wt * tl.load(ft_ptr + o, mask=ok, other=0.0)
                    im += wt * tl.load(ft_ptr + o + sc, mask=ok, other=0.0)
        return re, im

    @triton.jit
    def _slice_values(
        ft_ptr: 'tl.tensor', a_ptr: 'tl.tensor', kx_ptr: 'tl.tensor', ky_ptr: 'tl.tensor', chk_ptr: 'tl.tensor',
        i: 'tl.tensor', p: 'tl.tensor', m: 'tl.tensor', G: 'tl.tensor', half_g: 'tl.tensor', origin: 'tl.tensor',
        sc: 'tl.tensor', sz: 'tl.tensor', sy: 'tl.tensor', sx: 'tl.tensor',
    ) -> 'tuple[tl.tensor, tl.tensor]':
        kx = tl.load(kx_ptr + p, mask=m, other=0.0)
        ky = tl.load(ky_ptr + p, mask=m, other=0.0)
        c = tl.load(chk_ptr + p, mask=m, other=0.0)
        a = a_ptr + i * 9
        qx = kx * tl.load(a + 0, mask=m, other=0.0) + ky * tl.load(a + 3, mask=m, other=0.0) + half_g
        qy = kx * tl.load(a + 1, mask=m, other=0.0) + ky * tl.load(a + 4, mask=m, other=0.0) + half_g
        qz = kx * tl.load(a + 2, mask=m, other=0.0) + ky * tl.load(a + 5, mask=m, other=0.0) + half_g
        re, im = _trilinear(ft_ptr, qx, qy, qz, m, G, origin, sc, sz, sy, sx)
        return re * c, im * c

    @kernel
    def project(
        out_ptr: 'tl.tensor', ft_ptr: 'tl.tensor', a_ptr: 'tl.tensor', kx_ptr: 'tl.tensor', ky_ptr: 'tl.tensor',
        chk_ptr: 'tl.tensor', n_pts: 'tl.tensor', P: 'tl.tensor', G: 'tl.tensor', half_g: 'tl.tensor',
        origin: 'tl.tensor', sc: 'tl.tensor', sz: 'tl.tensor', sy: 'tl.tensor', sx: 'tl.tensor',
        BLOCK: tl.constexpr,
    ) -> None:
        # trilinear sample of the (2, G, G, G) spectrum (strides sc, sz, sy, sx) at A^T (kx, ky, 0) + G/2, zero outside
        # the grid (grid_sample's padding "zeros", align_corners False: voxel centres at integer coordinates)
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_pts
        i = offs // P
        p = offs - i * P
        re, im = _slice_values(ft_ptr, a_ptr, kx_ptr, ky_ptr, chk_ptr, i, p, m, G, half_g, origin,
                               sc, sz, sy, sx)
        tl.store(out_ptr + 2 * offs, re, mask=m)
        tl.store(out_ptr + 2 * offs + 1, im, mask=m)

    @kernel
    def support(
        acc_ptr: 'tl.tensor', x_ptr: 'tl.tensor', c2_ptr: 'tl.tensor', rows_ptr: 'tl.tensor', a_ptr: 'tl.tensor',
        t_ptr: 'tl.tensor', wv_ptr: 'tl.tensor', wd_ptr: 'tl.tensor', kx_ptr: 'tl.tensor', ky_ptr: 'tl.tensor',
        fx_ptr: 'tl.tensor', fy_ptr: 'tl.tensor', g_ptr: 'tl.tensor', ef_ptr: 'tl.tensor', n_pts: 'tl.tensor',
        K: 'tl.tensor', P: 'tl.tensor', G: 'tl.tensor', H: 'tl.tensor', half_g: 'tl.tensor', ph: 'tl.tensor',
        SH: tl.constexpr, GROUPED: tl.constexpr, ROWS: tl.constexpr, NCH: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # one point per lane: row r (particle i = rows[r]), support point k, frequency p. x (n P 2) the CTF-weighted
        # image (re, im) at the band's frequencies, c2 (n P) its weight; A (n K 3 3), t (n K 2) the support's rotations
        # and shifts (A), wv / wd (n K) the weights of the value and of c2 (0: left out). The shift's phase
        # exp(i ph (fx tx + fy ty)) on the image's own frequencies, the grid position from kx / ky (padded, magnified).
        if GROUPED:
            # Adjacent rotations of a particle visit nearby voxels. Schedule
            # them at the same frequencies before advancing to the next tile.
            lane = tl.arange(0, BLOCK)
            r = tl.program_id(0).to(tl.int64) * ROWS + lane % ROWS
            p = tl.program_id(1).to(tl.int64) * (BLOCK // ROWS) + lane // ROWS
            m = (p < P) & (r < n_pts // P)
        else:
            offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n_pts
            r = offs // (K * P)
            rem = offs - r * (K * P)
            k = rem // P
            p = rem - k * P
        i = tl.load(rows_ptr + r, mask=m, other=0).to(tl.int64)
        ik = r if GROUPED else i * K + k
        wd = tl.load(wd_ptr + ik, mask=m, other=0.0)
        m = m & (wd != 0.0)
        wv = tl.load(wv_ptr + ik, mask=m, other=0.0)
        kx = tl.load(kx_ptr + p, mask=m, other=0.0)
        ky = tl.load(ky_ptr + p, mask=m, other=0.0)
        a = a_ptr + ik * 9
        qx = kx * tl.load(a + 0, mask=m, other=0.0) + ky * tl.load(a + 3, mask=m, other=0.0)
        qy = kx * tl.load(a + 1, mask=m, other=0.0) + ky * tl.load(a + 4, mask=m, other=0.0)
        qz = kx * tl.load(a + 2, mask=m, other=0.0) + ky * tl.load(a + 5, mask=m, other=0.0)
        ip = i * P + p
        xr = tl.load(x_ptr + 2 * ip, mask=m, other=0.0)
        xi = tl.load(x_ptr + 2 * ip + 1, mask=m, other=0.0)
        c2v = tl.load(c2_ptr + ip, mask=m, other=0.0)
        ww = c2v * wd
        phi = ph * (tl.load(fx_ptr + p, mask=m, other=0.0) * tl.load(t_ptr + 2 * ik, mask=m, other=0.0)
                    + tl.load(fy_ptr + p, mask=m, other=0.0) * tl.load(t_ptr + 2 * ik + 1, mask=m, other=0.0))
        cs = tl.cos(phi)
        sn = tl.sin(phi)
        if GROUPED:
            # One packed row per retained (particle, rotation). Sum its shifts before splatting, so every
            # frequency visits the grid's eight corners once, regardless of the number of retained shifts.
            er = tl.full((BLOCK,), 0.0, tl.float32)
            ei = tl.full((BLOCK,), 0.0, tl.float32)
            for sh in range(SH):
                w = tl.load(g_ptr + r * SH + sh, mask=m, other=0.0)
                er += w * tl.load(ef_ptr + 2 * (sh * P + p), mask=m, other=0.0)
                ei += w * tl.load(ef_ptr + 2 * (sh * P + p) + 1, mask=m, other=0.0)
            cs, sn = cs * er - sn * ei, cs * ei + sn * er
        vr = (xr * cs - xi * sn) * wv
        vi = (xr * sn + xi * cs) * wv
        if NCH == 4:
            vv = c2v * wv * wv * (cs * cs + sn * sn)
        neg = qx < 0
        qx = tl.where(neg, -qx, qx)
        qy = tl.where(neg, -qy, qy) + half_g
        qz = tl.where(neg, -qz, qz) + half_g
        vi = tl.where(neg, -vi, vi)
        x0f = tl.floor(qx)
        y0f = tl.floor(qy)
        z0f = tl.floor(qz)
        fx = qx - x0f
        fy = qy - y0f
        fz = qz - z0f
        x0 = x0f.to(tl.int64)
        y0 = y0f.to(tl.int64)
        z0 = z0f.to(tl.int64)
        for dz in tl.static_range(2):
            wz = fz if dz == 1 else 1.0 - fz
            zz = z0 + dz
            okz = (zz >= 0) & (zz < G)
            for dy in tl.static_range(2):
                wy = fy if dy == 1 else 1.0 - fy
                yy = y0 + dy
                okzy = okz & (yy >= 0) & (yy < G)
                for dx in tl.static_range(2):
                    wx = fx if dx == 1 else 1.0 - fx
                    xx = x0 + dx
                    ok = m & okzy & (xx < H)
                    wt = wz * wy * wx
                    base = ((zz * G + yy) * H + xx) * NCH
                    tl.atomic_add(acc_ptr + base, vr * wt, mask=ok, sem="relaxed")
                    tl.atomic_add(acc_ptr + base + 1, vi * wt, mask=ok, sem="relaxed")
                    tl.atomic_add(acc_ptr + base + 2, ww * wt, mask=ok, sem="relaxed")
                    if NCH == 4:
                        tl.atomic_add(acc_ptr + base + 3, vv * wt * wt, mask=ok, sem="relaxed")

    @kernel
    def score(
        cross_ptr: 'tl.tensor', pw_ptr: 'tl.tensor', ft_ptr: 'tl.tensor', a_ptr: 'tl.tensor',
        rows_ptr: 'tl.tensor', q_ptr: 'tl.tensor', c2_ptr: 'tl.tensor', kx_ptr: 'tl.tensor', ky_ptr: 'tl.tensor',
        chk_ptr: 'tl.tensor', exr_ptr: 'tl.tensor', exi_ptr: 'tl.tensor', eyr_ptr: 'tl.tensor',
        eyi_ptr: 'tl.tensor', order_ptr: 'tl.tensor', J: 'tl.tensor', P: 'tl.tensor', G: 'tl.tensor',
        half_g: 'tl.tensor', origin: 'tl.tensor', sc: 'tl.tensor', sz: 'tl.tensor', sy: 'tl.tensor',
        sx: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        # one program per (row r, orientation j): the slice P at A (r, j) over the band, never stored -
        # power sum_p |P|^2 c2 and the 9 cross terms Re sum_p P q ex^ax ey^ay (ax, ay in -1, 0, 1: the 3 x 3 shift
        # grid, ex = exp(-i ph d fx), ey likewise; shift index s = (ay + 1) 3 + ax + 1)
        pid = tl.program_id(0).to(tl.int64)
        r = pid // J
        i = tl.load(rows_ptr + r).to(tl.int64)
        a = a_ptr + pid * 9
        a0 = tl.load(a + 0)
        a1 = tl.load(a + 1)
        a2 = tl.load(a + 2)
        a3 = tl.load(a + 3)
        a4 = tl.load(a + 4)
        a5 = tl.load(a + 5)
        pw = tl.zeros((BLOCK,), dtype=tl.float32)
        c00 = tl.zeros((BLOCK,), dtype=tl.float32)
        c01 = tl.zeros((BLOCK,), dtype=tl.float32)
        c02 = tl.zeros((BLOCK,), dtype=tl.float32)
        c10 = tl.zeros((BLOCK,), dtype=tl.float32)
        c11 = tl.zeros((BLOCK,), dtype=tl.float32)
        c12 = tl.zeros((BLOCK,), dtype=tl.float32)
        c20 = tl.zeros((BLOCK,), dtype=tl.float32)
        c21 = tl.zeros((BLOCK,), dtype=tl.float32)
        c22 = tl.zeros((BLOCK,), dtype=tl.float32)
        for f0 in range(0, P, BLOCK):
            p = f0 + tl.arange(0, BLOCK)
            m = p < P
            if order_ptr is not None:
                # Read nearby trilinear corners together. All operands stay
                # in the original layout and use the same frequency index.
                p = tl.load(order_ptr + p, mask=m, other=0)
            kx = tl.load(kx_ptr + p, mask=m, other=0.0)
            ky = tl.load(ky_ptr + p, mask=m, other=0.0)
            qx = kx * a0 + ky * a3 + half_g
            qy = kx * a1 + ky * a4 + half_g
            qz = kx * a2 + ky * a5 + half_g
            pr, pi = _trilinear(ft_ptr, qx, qy, qz, m, G, origin, sc, sz, sy, sx)
            c = tl.load(chk_ptr + p, mask=m, other=0.0)
            pr = pr * c
            pi = pi * c
            ip = i * P + p
            qr = tl.load(q_ptr + 2 * ip, mask=m, other=0.0)
            qi = tl.load(q_ptr + 2 * ip + 1, mask=m, other=0.0)
            pw += (pr * pr + pi * pi) * tl.load(c2_ptr + ip, mask=m, other=0.0)
            zr = pr * qr - pi * qi                      # z = P q
            zi = pr * qi + pi * qr
            er = tl.load(exr_ptr + p, mask=m, other=0.0)
            ei = tl.load(exi_ptr + p, mask=m, other=0.0)
            gr = tl.load(eyr_ptr + p, mask=m, other=0.0)
            gi = tl.load(eyi_ptr + p, mask=m, other=0.0)
            # w = z ey^ay: ay -1 (conj ey), 0, +1
            w0r = zr * gr + zi * gi
            w0i = zi * gr - zr * gi
            w2r = zr * gr - zi * gi
            w2i = zi * gr + zr * gi
            # Re(w ex^ax): ax -1 (conj ex): wr er + wi ei; 0: wr; +1: wr er - wi ei
            c00 += w0r * er + w0i * ei
            c01 += w0r
            c02 += w0r * er - w0i * ei
            c10 += zr * er + zi * ei
            c11 += zr
            c12 += zr * er - zi * ei
            c20 += w2r * er + w2i * ei
            c21 += w2r
            c22 += w2r * er - w2i * ei
        tl.store(pw_ptr + pid, tl.sum(pw, axis=0))
        o9 = cross_ptr + pid * 9
        tl.store(o9 + 0, tl.sum(c00, axis=0))
        tl.store(o9 + 1, tl.sum(c01, axis=0))
        tl.store(o9 + 2, tl.sum(c02, axis=0))
        tl.store(o9 + 3, tl.sum(c10, axis=0))
        tl.store(o9 + 4, tl.sum(c11, axis=0))
        tl.store(o9 + 5, tl.sum(c12, axis=0))
        tl.store(o9 + 6, tl.sum(c20, axis=0))
        tl.store(o9 + 7, tl.sum(c21, axis=0))
        tl.store(o9 + 8, tl.sum(c22, axis=0))

    @triton.jit
    def _score_tile_kernel(cross_ptr, pw_ptr, ft_ptr, a_ptr, rows_ptr, q_ptr, c2_ptr, kx_ptr, ky_ptr, chk_ptr,
                           exr_ptr, exi_ptr, eyr_ptr, eyi_ptr, J, NT, P, G, half_g, sc, sz, sy, sx,
                           JT: tl.constexpr, BLOCK: tl.constexpr):
        # _score_kernel's sums with JT orientations of one row per program: the row's frequencies, q, c2 and the
        # shift phases are read once per block of frequencies for all JT slices (one program per orientation read
        # them J times)
        pid = tl.program_id(0).to(tl.int64)
        r = pid // NT
        j = (pid % NT) * JT + tl.arange(0, JT)
        mj = j < J
        i = tl.load(rows_ptr + r).to(tl.int64)
        a = a_ptr + (r * J + j) * 9
        a0 = tl.load(a + 0, mask=mj, other=0.0)[:, None]
        a1 = tl.load(a + 1, mask=mj, other=0.0)[:, None]
        a2 = tl.load(a + 2, mask=mj, other=0.0)[:, None]
        a3 = tl.load(a + 3, mask=mj, other=0.0)[:, None]
        a4 = tl.load(a + 4, mask=mj, other=0.0)[:, None]
        a5 = tl.load(a + 5, mask=mj, other=0.0)[:, None]
        pw = tl.zeros((JT, BLOCK), dtype=tl.float32)
        c00 = tl.zeros((JT, BLOCK), dtype=tl.float32)
        c01 = tl.zeros((JT, BLOCK), dtype=tl.float32)
        c02 = tl.zeros((JT, BLOCK), dtype=tl.float32)
        c10 = tl.zeros((JT, BLOCK), dtype=tl.float32)
        c11 = tl.zeros((JT, BLOCK), dtype=tl.float32)
        c12 = tl.zeros((JT, BLOCK), dtype=tl.float32)
        c20 = tl.zeros((JT, BLOCK), dtype=tl.float32)
        c21 = tl.zeros((JT, BLOCK), dtype=tl.float32)
        c22 = tl.zeros((JT, BLOCK), dtype=tl.float32)
        for f0 in range(0, P, BLOCK):
            p = f0 + tl.arange(0, BLOCK)
            m1 = p < P
            kx = tl.load(kx_ptr + p, mask=m1, other=0.0)[None, :]
            ky = tl.load(ky_ptr + p, mask=m1, other=0.0)[None, :]
            m = mj[:, None] & m1[None, :]
            qx = kx * a0 + ky * a3 + half_g
            qy = kx * a1 + ky * a4 + half_g
            qz = kx * a2 + ky * a5 + half_g
            x0f = tl.floor(qx)
            y0f = tl.floor(qy)
            z0f = tl.floor(qz)
            fx = qx - x0f
            fy = qy - y0f
            fz = qz - z0f
            x0 = x0f.to(tl.int64)
            y0 = y0f.to(tl.int64)
            z0 = z0f.to(tl.int64)
            pr = tl.zeros((JT, BLOCK), dtype=tl.float32)
            pi = tl.zeros((JT, BLOCK), dtype=tl.float32)
            for dz in tl.static_range(2):
                wz = fz if dz == 1 else 1.0 - fz
                zz = z0 + dz
                okz = (zz >= 0) & (zz < G)
                for dy in tl.static_range(2):
                    wy = fy if dy == 1 else 1.0 - fy
                    yy = y0 + dy
                    okzy = okz & (yy >= 0) & (yy < G)
                    for dx in tl.static_range(2):
                        wx = fx if dx == 1 else 1.0 - fx
                        xx = x0 + dx
                        ok = m & okzy & (xx >= 0) & (xx < G)
                        o = zz * sz + yy * sy + xx * sx
                        wt = wz * wy * wx
                        pr += wt * tl.load(ft_ptr + o, mask=ok, other=0.0).to(tl.float32)
                        pi += wt * tl.load(ft_ptr + o + sc, mask=ok, other=0.0).to(tl.float32)
            c = tl.load(chk_ptr + p, mask=m1, other=0.0)[None, :]
            pr = pr * c
            pi = pi * c
            ip = i * P + p
            qr = tl.load(q_ptr + 2 * ip, mask=m1, other=0.0)[None, :]
            qi = tl.load(q_ptr + 2 * ip + 1, mask=m1, other=0.0)[None, :]
            pw += (pr * pr + pi * pi) * tl.load(c2_ptr + ip, mask=m1, other=0.0)[None, :]
            zr = pr * qr - pi * qi
            zi = pr * qi + pi * qr
            er = tl.load(exr_ptr + p, mask=m1, other=0.0)[None, :]
            ei = tl.load(exi_ptr + p, mask=m1, other=0.0)[None, :]
            gr = tl.load(eyr_ptr + p, mask=m1, other=0.0)[None, :]
            gi = tl.load(eyi_ptr + p, mask=m1, other=0.0)[None, :]
            w0r = zr * gr + zi * gi
            w0i = zi * gr - zr * gi
            w2r = zr * gr - zi * gi
            w2i = zi * gr + zr * gi
            c00 += w0r * er + w0i * ei
            c01 += w0r
            c02 += w0r * er - w0i * ei
            c10 += zr * er + zi * ei
            c11 += zr
            c12 += zr * er - zi * ei
            c20 += w2r * er + w2i * ei
            c21 += w2r
            c22 += w2r * er - w2i * ei
        o1 = r * J + j
        tl.store(pw_ptr + o1, tl.sum(pw, axis=1), mask=mj)
        o9 = cross_ptr + o1 * 9
        tl.store(o9 + 0, tl.sum(c00, axis=1), mask=mj)
        tl.store(o9 + 1, tl.sum(c01, axis=1), mask=mj)
        tl.store(o9 + 2, tl.sum(c02, axis=1), mask=mj)
        tl.store(o9 + 3, tl.sum(c10, axis=1), mask=mj)
        tl.store(o9 + 4, tl.sum(c11, axis=1), mask=mj)
        tl.store(o9 + 5, tl.sum(c12, axis=1), mask=mj)
        tl.store(o9 + 6, tl.sum(c20, axis=1), mask=mj)
        tl.store(o9 + 7, tl.sum(c21, axis=1), mask=mj)
        tl.store(o9 + 8, tl.sum(c22, axis=1), mask=mj)

    @kernel
    def moments(
        mean_ptr: 'tl.tensor', power_ptr: 'tl.tensor', best_ptr: 'tl.tensor', ft_ptr: 'tl.tensor',
        a_ptr: 'tl.tensor', w_ptr: 'tl.tensor', e_ptr: 'tl.tensor', best_j_ptr: 'tl.tensor', kx_ptr: 'tl.tensor',
        ky_ptr: 'tl.tensor', chk_ptr: 'tl.tensor', J: 'tl.tensor', P: 'tl.tensor', G: 'tl.tensor',
        half_g: 'tl.tensor', origin: 'tl.tensor', sc: 'tl.tensor', sz: 'tl.tensor', sy: 'tl.tensor',
        sx: 'tl.tensor', SH: tl.constexpr, BJ: tl.constexpr, BF: tl.constexpr,
    ) -> None:
        # One particle and frequency tile per program; stream rotations instead of storing (n, J, P) slices.
        # Keep E_q P exp(-i f.s) AND E_q |P|^2: squaring the mean would drop posterior variance.
        i = tl.program_id(0).to(tl.int64)
        p = tl.program_id(1).to(tl.int64) * BF + tl.arange(0, BF)
        kx = tl.load(kx_ptr + p, mask=p < P, other=0.0)[None, :]
        ky = tl.load(ky_ptr + p, mask=p < P, other=0.0)[None, :]
        c = tl.load(chk_ptr + p, mask=p < P, other=0.0)[None, :]
        best_j = tl.load(best_j_ptr + i)
        mr = tl.zeros((BJ, BF), tl.float32)
        mi = tl.zeros((BJ, BF), tl.float32)
        pp = tl.zeros((BJ, BF), tl.float32)
        br = tl.zeros((BJ, BF), tl.float32)
        bi = tl.zeros((BJ, BF), tl.float32)
        for j0 in range(0, J, BJ):
            j = j0 + tl.arange(0, BJ)
            wr = tl.zeros((BJ, BF), tl.float32)
            wi = tl.zeros((BJ, BF), tl.float32)
            mass = tl.zeros((BJ,), tl.float32)
            for sh in range(SH):
                w = tl.load(w_ptr + (i * J + j) * SH + sh, mask=j < J, other=0.0)
                mass += w
                ep = 2 * (sh * P + p)
                er = tl.load(e_ptr + ep, mask=p < P, other=0.0)
                ei = tl.load(e_ptr + ep + 1, mask=p < P, other=0.0)
                wr += w[:, None] * er[None, :]
                wi += w[:, None] * ei[None, :]
            mj = (j[:, None] < J) & ((mass[:, None] > 0) | (j[:, None] == best_j))
            m = mj & (p[None, :] < P)
            # the rotation's pointers (one per row) broadcast to the mask's (BJ, BF) here: Triton 3.4 (NVIDIA's PyTorch
            # 25.10 container) does not broadcast them to a larger mask itself (CompilationError). The same code as
            # newer Triton's implicit broadcast: bitwise the same moments on Triton 3.6; a (BJ, 1) row
            # mask instead compiled too but changed the float32 rounding (1e-6 relative)
            a = tl.broadcast_to(a_ptr + (i * J + j[:, None]) * 9, (BJ, BF))
            qx = kx * tl.load(a + 0, mask=m, other=0.0) + ky * tl.load(a + 3, mask=m, other=0.0) + half_g
            qy = kx * tl.load(a + 1, mask=m, other=0.0) + ky * tl.load(a + 4, mask=m, other=0.0) + half_g
            qz = kx * tl.load(a + 2, mask=m, other=0.0) + ky * tl.load(a + 5, mask=m, other=0.0) + half_g
            re, im = _trilinear(ft_ptr, qx, qy, qz, m, G, origin, sc, sz, sy, sx)
            re, im = re * c, im * c
            mr += re * wr - im * wi
            mi += re * wi + im * wr
            pp += (re * re + im * im) * mass[:, None]
            br += tl.where(j[:, None] == best_j, re, 0.0)
            bi += tl.where(j[:, None] == best_j, im, 0.0)
        ip = i * P + p
        tl.store(mean_ptr + 2 * ip, tl.sum(mr, axis=0), mask=p < P)
        tl.store(mean_ptr + 2 * ip + 1, tl.sum(mi, axis=0), mask=p < P)
        tl.store(power_ptr + ip, tl.sum(pp, axis=0), mask=p < P)
        tl.store(best_ptr + 2 * ip, tl.sum(br, axis=0), mask=p < P)
        tl.store(best_ptr + 2 * ip + 1, tl.sum(bi, axis=0), mask=p < P)

    @kernel
    def slices(
        out_ptr: 'tl.tensor', ft_ptr: 'tl.tensor', a_ptr: 'tl.tensor', kx_ptr: 'tl.tensor', ky_ptr: 'tl.tensor',
        w_ptr: 'tl.tensor', n_pts: 'tl.tensor', P: 'tl.tensor', G: 'tl.tensor', H: 'tl.tensor', C2: 'tl.tensor',
        half_g: 'tl.tensor', BACK: tl.constexpr, BLOCK: tl.constexpr, CB: tl.constexpr,
    ) -> None:
        # C2 real channels (C complex maps as re / im pairs) of a Hermitian half-grid spectrum, channels last:
        # ft (G, G, H, C2), x >= 0 (index kx), y / z centred (index k + G / 2). One point (image i, frequency p) per
        # row of the tile, its C2 channels along the other axis: a point with A^T (kx, ky, 0) at x < 0 reads the
        # Friedel mate (conjugate) at -q. out (n, C, P, 2) = w (n, P) x the slice. BACK: the adjoint - out is read
        # (the gradient of the slices) and added into ft (atomics) at the 8 corners.
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_pts
        i = offs // P
        p = offs - i * P
        kx = tl.load(kx_ptr + p, mask=m, other=0.0)
        ky = tl.load(ky_ptr + p, mask=m, other=0.0)
        a = a_ptr + i * 9
        qx = kx * tl.load(a + 0, mask=m, other=0.0) + ky * tl.load(a + 3, mask=m, other=0.0)
        qy = kx * tl.load(a + 1, mask=m, other=0.0) + ky * tl.load(a + 4, mask=m, other=0.0)
        qz = kx * tl.load(a + 2, mask=m, other=0.0) + ky * tl.load(a + 5, mask=m, other=0.0)
        neg = qx < 0
        qx = tl.where(neg, -qx, qx)
        qy = tl.where(neg, -qy, qy) + half_g
        qz = tl.where(neg, -qz, qz) + half_g
        x0f = tl.floor(qx)
        y0f = tl.floor(qy)
        z0f = tl.floor(qz)
        fx = qx - x0f
        fy = qy - y0f
        fz = qz - z0f
        x0 = x0f.to(tl.int64)
        y0 = y0f.to(tl.int64)
        z0 = z0f.to(tl.int64)
        ch = tl.arange(0, CB)
        chm = ch < C2
        odd = (ch % 2) == 1
        sgn = tl.where(neg[:, None] & odd[None, :], -1.0, 1.0)
        ww = tl.load(w_ptr + offs, mask=m, other=0.0)
        o2 = i[:, None] * (C2 * P) + (ch // 2)[None, :] * (2 * P) + 2 * p[:, None] + (ch % 2)[None, :]
        mo = m[:, None] & chm[None, :]
        if BACK:
            g = tl.load(out_ptr + o2, mask=mo, other=0.0) * sgn * ww[:, None]
        else:
            acc = tl.zeros((BLOCK, CB), dtype=tl.float32)
        for dz in tl.static_range(2):
            wz = fz if dz == 1 else 1.0 - fz
            zz = z0 + dz
            okz = (zz >= 0) & (zz < G)
            for dy in tl.static_range(2):
                wy = fy if dy == 1 else 1.0 - fy
                yy = y0 + dy
                okzy = okz & (yy >= 0) & (yy < G)
                for dx in tl.static_range(2):
                    wx = fx if dx == 1 else 1.0 - fx
                    xx = x0 + dx
                    ok = m & okzy & (xx < H)
                    wt = wz * wy * wx
                    o = ((zz * G + yy) * H + xx) * C2
                    pt = ft_ptr + o[:, None] + ch[None, :]
                    mk = ok[:, None] & chm[None, :]
                    if BACK:
                        tl.atomic_add(pt, g * wt[:, None], mask=mk, sem="relaxed")
                    else:
                        acc += wt[:, None] * tl.load(pt, mask=mk, other=0.0)
        if not BACK:
            tl.store(out_ptr + o2, acc * sgn * ww[:, None], mask=mo)

    @kernel
    def ramp_grad(
        out_ptr: 'tl.tensor', g_ptr: 'tl.tensor', d_ptr: 'tl.tensor', ky_ptr: 'tl.tensor', kx_ptr: 'tl.tensor',
        R: tl.constexpr, C: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr, PACKED: tl.constexpr,
    ) -> None:
        # one (particle, frame) per program: Im sum_k G(k) exp(2 pi i (kx dx + ky dy)) (kx, ky) over the box (R, C) of
        # G (complex, interleaved), the ramp as its column factor (once) times its row factor (per row block). R, C
        # constexpr: two box sizes per Polish job (and Triton's interpreter cannot loop to a runtime bound)
        b = tl.program_id(0).to(tl.int64)
        d0 = tl.load(d_ptr + 2 * b)
        d1 = tl.load(d_ptr + 2 * b + 1)
        cols = tl.arange(0, BC)
        mc = cols < C
        kx = tl.load(kx_ptr + cols, mask=mc, other=0.0)
        ax = 6.283185307179586 * d0 * kx
        cx = tl.cos(ax)
        sx = tl.sin(ax)
        accx = tl.zeros((BR, BC), dtype=tl.float32)
        accy = tl.zeros((BR, BC), dtype=tl.float32)
        for r0 in range(0, R, BR):
            rows = r0 + tl.arange(0, BR)
            mr = rows < R
            ky = tl.load(ky_ptr + rows, mask=mr, other=0.0)
            ay = 6.283185307179586 * d1 * ky
            p = tl.cos(ay)
            q = tl.sin(ay)
            er = p[:, None] * cx[None, :] - q[:, None] * sx[None, :]
            ei = p[:, None] * sx[None, :] + q[:, None] * cx[None, :]
            o = ((b * R + rows[:, None]) * C + cols[None, :]) * 2
            m = mr[:, None] & mc[None, :]
            if PACKED:
                # o counts FP32 lanes. Read each aligned complex64 pair together.
                # Keep the lane index above to preserve the tested reduction layout.
                word = tl.load(g_ptr.to(tl.pointer_type(tl.uint64)) + o // 2, mask=m, other=0)
                gr = word.to(tl.uint32).to(tl.float32, bitcast=True)
                gi = (word >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
            else:
                gr = tl.load(g_ptr + o, mask=m, other=0.0)
                gi = tl.load(g_ptr + o + 1, mask=m, other=0.0)
            im = gr * ei + gi * er
            accx += im * kx[None, :]
            accy += im * ky[:, None]
        tl.store(out_ptr + 2 * b, 6.283185307179586 * tl.sum(tl.sum(accx, 1), 0))
        tl.store(out_ptr + 2 * b + 1, 6.283185307179586 * tl.sum(tl.sum(accy, 1), 0))

    from . import _kernels_search
    _kernels_search.register(kernel)

    @kernel
    def symmetrize(
        out_ptr: 'tl.tensor', src_ptr: 'tl.tensor', ops_ptr: 'tl.tensor', n_rot: 'tl.tensor', P: 'tl.tensor',
        G: 'tl.tensor', H: 'tl.tensor', half_g: 'tl.tensor', n_id: 'tl.tensor', reach2: 'tl.tensor',
        NCH: tl.constexpr, BLOCK: tl.constexpr,
    ) -> None:
        # one grid point of the half spectrum per lane (Volume.symmetrize's sum, point by point in its order): the
        # identity's n_id x its own value, then per operator S the trilinear read at S p (at its Friedel mate -S p,
        # numerator conjugated, where S p has x < 0); points beyond reach2 (squared radius) stay 0
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        GH = G * H
        iz = offs // GH
        rem = offs - iz * GH
        iy = rem // H
        ix = rem - iy * H
        px = ix.to(tl.float32)
        py = (iy - G // 2).to(tl.float32)
        pz = (iz - G // 2).to(tl.float32)
        m = (offs < P) & (pz * pz + (py * py + px * px) <= reach2)
        t0 = tl.load(src_ptr + NCH * offs, mask=m, other=0.0) * n_id
        t1 = tl.load(src_ptr + NCH * offs + 1, mask=m, other=0.0) * n_id
        t2 = tl.load(src_ptr + NCH * offs + 2, mask=m, other=0.0) * n_id
        t3 = tl.load(src_ptr + NCH * offs + (NCH - 1), mask=m & (NCH == 4), other=0.0) * n_id
        for s in range(n_rot):
            o = ops_ptr + s * 9
            qx = px * tl.load(o + 0) + py * tl.load(o + 1) + pz * tl.load(o + 2)
            qy = px * tl.load(o + 3) + py * tl.load(o + 4) + pz * tl.load(o + 5)
            qz = px * tl.load(o + 6) + py * tl.load(o + 7) + pz * tl.load(o + 8)
            neg = qx < 0
            qx = tl.where(neg, -qx, qx)
            qy = tl.where(neg, -qy, qy) + half_g
            qz = tl.where(neg, -qz, qz) + half_g
            x0f = tl.floor(qx)
            y0f = tl.floor(qy)
            z0f = tl.floor(qz)
            fx = qx - x0f
            fy = qy - y0f
            fz = qz - z0f
            x0 = x0f.to(tl.int64)
            y0 = y0f.to(tl.int64)
            z0 = z0f.to(tl.int64)
            p0 = tl.zeros([BLOCK], dtype=tl.float32)
            p1 = tl.zeros([BLOCK], dtype=tl.float32)
            p2 = tl.zeros([BLOCK], dtype=tl.float32)
            p3 = tl.zeros([BLOCK], dtype=tl.float32)
            for dz in tl.static_range(2):
                wz = fz if dz == 1 else 1.0 - fz
                zz = z0 + dz
                okz = (zz >= 0) & (zz < G)
                for dy in tl.static_range(2):
                    wzy = wz * (fy if dy == 1 else 1.0 - fy)
                    yy = y0 + dy
                    okzy = okz & (yy >= 0) & (yy < G)
                    for dx in tl.static_range(2):
                        xx = x0 + dx
                        ok = m & okzy & (xx >= 0) & (xx < H)
                        wt = wzy * (fx if dx == 1 else 1.0 - fx)
                        base = tl.where(ok, ((zz * G + yy) * H + xx) * NCH, 0)
                        p0 += tl.where(ok, tl.load(src_ptr + base, mask=ok, other=0.0) * wt, 0.0)
                        p1 += tl.where(ok, tl.load(src_ptr + base + 1, mask=ok, other=0.0) * wt, 0.0)
                        p2 += tl.where(ok, tl.load(src_ptr + base + 2, mask=ok, other=0.0) * wt, 0.0)
                        if NCH == 4:
                            p3 += tl.where(ok, tl.load(src_ptr + base + 3, mask=ok, other=0.0) * wt, 0.0)
            t0 += p0
            t1 += tl.where(neg, -p1, p1)
            t2 += p2
            t3 += p3
        tl.store(out_ptr + NCH * offs, t0, mask=m)
        tl.store(out_ptr + NCH * offs + 1, t1, mask=m)
        tl.store(out_ptr + NCH * offs + 2, t2, mask=m)
        if NCH == 4:
            tl.store(out_ptr + NCH * offs + 3, t3, mask=m)

    @triton.jit
    def _tile_sums_kernel(out_ptr, f_ptr, ey_ptr, ex_ptr, w_ptr, par_ptr, T, H, W, N: tl.constexpr,
                          BLOCK: tl.constexpr):
        # one tile per program row, BLOCK spectrum points per program: over the tile's N frame spectra F (complex,
        # interleaved, frame-major: frame n of tile t at n T + t) the sums of F ramp, F ramp w (all frames, even frames,
        # odd frames) - the ramp as its row factor times its column factor, w the dose weight of the frame at the point.
        # Each spectrum value is read once, where the torch path wrote the ramps and rewrote the spectra twice. N
        # constexpr: a movie job's frame count (and Triton's interpreter cannot loop to a runtime bound)
        t = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        P = H * W
        m = offs < P
        y = offs // W
        x = offs - y * W
        sr = tl.zeros([BLOCK], dtype=tl.float32)
        si = tl.zeros([BLOCK], dtype=tl.float32)
        er = tl.zeros([BLOCK], dtype=tl.float32)
        ei = tl.zeros([BLOCK], dtype=tl.float32)
        qr = tl.zeros([BLOCK], dtype=tl.float32)
        qi = tl.zeros([BLOCK], dtype=tl.float32)
        for n in range(N):
            b = n * T + t
            of = 2 * (b * P + offs)
            fr = tl.load(f_ptr + of, mask=m, other=0.0)
            fi = tl.load(f_ptr + of + 1, mask=m, other=0.0)
            oy = 2 * (b * H + y)
            ar = tl.load(ey_ptr + oy, mask=m, other=0.0)
            ai = tl.load(ey_ptr + oy + 1, mask=m, other=0.0)
            ox = 2 * (b * W + x)
            br = tl.load(ex_ptr + ox, mask=m, other=0.0)
            bi = tl.load(ex_ptr + ox + 1, mask=m, other=0.0)
            pr = ar * br - ai * bi
            pi = ar * bi + ai * br
            vr = fr * pr - fi * pi
            vi = fr * pi + fi * pr
            sr += vr
            si += vi
            w = tl.load(w_ptr + n * P + offs, mask=m, other=0.0)
            even = tl.load(par_ptr + n) > 0.5
            wr = vr * w
            wi = vi * w
            # (selected, not multiplied by 0 / 1: a frame's non-finite value stays out of the other parity's sum, as
            # in the torch sums over every second frame)
            er += tl.where(even, wr, 0.0)
            ei += tl.where(even, wi, 0.0)
            qr += tl.where(even, 0.0, wr)
            qi += tl.where(even, 0.0, wi)
        o = 2 * (t * 4 * P + offs)
        tl.store(out_ptr + o, sr, mask=m)
        tl.store(out_ptr + o + 1, si, mask=m)
        tl.store(out_ptr + o + 2 * P, er + qr, mask=m)
        tl.store(out_ptr + o + 2 * P + 1, ei + qi, mask=m)
        tl.store(out_ptr + o + 4 * P, er, mask=m)
        tl.store(out_ptr + o + 4 * P + 1, ei, mask=m)
        tl.store(out_ptr + o + 6 * P, qr, mask=m)
        tl.store(out_ptr + o + 6 * P + 1, qi, mask=m)

    kernels.update(tile_sums=_tile_sums_kernel, score_tile=_score_tile_kernel)
    _K.update(kernels)


BLOCK = 256


def _launch_1d(name: str, count: int, first: torch.Tensor, *args: Any, block: int = BLOCK, **options: Any) -> None:
    """Keep a 1D launch grid and its kernel's BLOCK parameter in sync."""
    grid = (triton_cdiv(count, block),)
    gpu.launch(_K[name], grid, first.device)(first, *args, BLOCK=block, **options)


def ctf_plane(
    s2: torch.Tensor, angle: torch.Tensor, quartic: torch.Tensor, du: torch.Tensor, dv: torch.Tensor,
    da: torch.Tensor, phase: torch.Tensor, scale: torch.Tensor, pi_lam: float, k3: float, intact: bool,
) -> torch.Tensor:
    """Ordinary FP32 CTF, retaining eager rounding between operations on the phase."""
    out = s2.new_empty((len(du), *s2.shape))
    grid = (len(du), triton_cdiv(s2.numel(), BLOCK))
    go = gpu.launch(_K["ctf"], grid, out.device)
    go(out, s2.contiguous(), angle.contiguous(), quartic.contiguous(), du.contiguous(), dv.contiguous(),
       da.contiguous(), phase.contiguous(), scale.contiguous(), pi_lam, k3, s2.numel(),
       INTACT=intact, BLOCK=BLOCK, enable_fp_fusion=False)
    return out


def insert(acc: torch.Tensor, v: torch.Tensor, w: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor,
           G: int, H: int, kz: torch.Tensor | None = None, v2: torch.Tensor | None = None):
    """Add points into the half-grid accumulators acc (G G H, 3): v (n, P) complex values (already weighted), w (n, P)
    float weights, A (n, 3, 3) orientations, kx / ky (P,) the points' 2D frequencies times the padding (and the
    magnification), kz (P,) their lift along the beam times the padding (an Ewald side band; None: the central
    plane). As Volume._insert."""
    n, P = v.shape
    if n * P == 0:
        return
    vr = torch.view_as_real(v.resolve_conj().contiguous()).reshape(-1)
    w = w.float().contiguous().reshape(-1)
    A = A.float().contiguous()
    grid = (triton_cdiv(n * P, BLOCK),)
    kx = kx.float().contiguous()
    go = gpu.launch(_K["insert"], grid, acc.device)
    nch = int(acc.shape[1])
    if nch == 4 and v2 is None:
        raise ValueError("splat.insert into a 4-channel accumulator needs v2")
    go(acc, vr, w, A, kx, ky.float().contiguous(), kx if kz is None else kz.float().contiguous(),
       w if nch < 4 else v2.float().contiguous().reshape(-1), n * P, P, G, H, float(G // 2), HAS_KZ=kz is not None,
       NCH=nch, BLOCK=BLOCK)


def insert_support(acc: torch.Tensor, x: torch.Tensor, c2: torch.Tensor, rows: torch.Tensor, A: torch.Tensor,
                   t: torch.Tensor, wv: torch.Tensor, wd: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor,
                   fx: torch.Tensor, fy: torch.Tensor, ph: float, G: int, H: int):
    """Add particles rows (R,) of x (n, P) complex (CTF-weighted, at the band's frequencies) and their weights c2 (n, P)
    at every point k of their support - rotation A (n, K, 3, 3), shift t (n, K, 2) A (the phase exp(i ph (fx tx + fy
    ty)) on the image frequencies fx / fy), value weight wv (n, K), weight wd (n, K) on c2 (0: skipped) - into the
    half-grid accumulators acc (G G H, 3); kx / ky (P,) are the frequencies times the padding (and magnification)."""
    R, K, P = len(rows), A.shape[1], x.shape[1]
    if R * K * P == 0:
        return
    xr = torch.view_as_real(x.resolve_conj().contiguous()).reshape(-1)
    grid = (triton_cdiv(R * K * P, BLOCK),)
    go = gpu.launch(_K["support"], grid, acc.device)
    go(acc, xr, c2.float().contiguous(), rows.contiguous(), A.float().contiguous(),
       t.float().contiguous(), wv.float().contiguous(), wd.float().contiguous(),
       kx.float().contiguous(), ky.float().contiguous(), fx.float().contiguous(),
       fy.float().contiguous(), wd, xr, R * K * P, K, P, G, H, float(G // 2), float(ph),
       SH=1, GROUPED=False, ROWS=1, NCH=int(acc.shape[1]), BLOCK=BLOCK)


def _soft_rows(dev: torch.device | str, n: int, rotations: int, frequencies: int) -> int:
    """Group neighbouring rotations of a particle within a warp on dense supports."""
    if rotations >= max(128, 4 * n) and 8192 <= frequencies <= 65535 * 32:
        arch = gpu.nvidia_arch(dev)
        if arch and arch[1] >= (8, 0) and not torch.are_deterministic_algorithms_enabled():
            return 16
    return 1


def insert_soft(acc: torch.Tensor, x: torch.Tensor, c2: torch.Tensor, rows: torch.Tensor, A: torch.Tensor,
                t: torch.Tensor, wv: torch.Tensor, wd: torch.Tensor, weights: torch.Tensor, phases: torch.Tensor,
                kx: torch.Tensor, ky: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor, ph: float, G: int, H: int):
    """Insert one packed row per (particle, rotation), with the shifts summed inside the kernel. rows (R,) indexes
    the original x / c2 (n, P); A (R, 3, 3), t (R, 2), wv / wd (R,) include particle weights and scales; weights
    (R, Sh) are posterior weights, phases (Sh, P) the shift ramps. wd includes weights.sum(1)."""
    R, P = len(rows), x.shape[1]
    if R * P == 0:
        return
    xr = torch.view_as_real(x.resolve_conj().contiguous())
    block = 512 if P >= 512 else BLOCK
    tile = _soft_rows(acc.device, len(x), R, P)
    grid = (triton_cdiv(R, tile), triton_cdiv(P, block // tile))
    go = gpu.launch(_K["support"], grid, acc.device)
    go(
        acc, xr, c2.float().contiguous(), rows.long().contiguous(), A.float().contiguous(),
        t.float().contiguous(), wv.float().contiguous(), wd.float().contiguous(),
        kx.float().contiguous(), ky.float().contiguous(), fx.float().contiguous(), fy.float().contiguous(),
        weights.float().contiguous(), torch.view_as_real(phases.resolve_conj().contiguous()),
        R * P, 1, P, G, H, float(G // 2), float(ph), SH=weights.shape[1], GROUPED=True, ROWS=tile, NCH=int(acc.shape[1]), BLOCK=block)


def project(ft: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, chk: torch.Tensor,
            out: torch.Tensor | None = None, *, origin=0) -> torch.Tensor:
    """Central slices of the spectrum ft (2, G, G, G; any strides) at orientations A (n, 3, 3) for the frequencies
    kx / ky (P,) times the padding (and magnification), times the checkerboard chk (P,): (n, P) complex64. As
    Volume.project."""
    n, P = len(A), len(kx)
    G = ft.shape[-1]
    if out is None:
        out = torch.empty((n, P), dtype=torch.complex64, device=ft.device)
    if n * P == 0:
        return out
    A = A.float().contiguous()
    sc, sz, sy, sx = ft.stride()
    grid = (triton_cdiv(n * P, BLOCK),)
    go = gpu.launch(_K["project"], grid, out.device)
    go(torch.view_as_real(out), ft, A, kx.float().contiguous(), ky.float().contiguous(),
       chk.float().contiguous(), n * P, P, G, float(G // 2 + origin), origin, sc, sz, sy, sx, BLOCK=BLOCK)
    return out


def soft_moments(ft, A, weights, phases, best_j, kx, ky, chk, *, origin=0):
    """Return the posterior mean slice (with shifts), expected slice power, and best rotation's slice.
    A (n, J, 3, 3), weights (n, J, Sh), phases (Sh, P): no (n, J, P) projection tensor is allocated."""
    n, J = A.shape[:2]
    P = len(kx)
    mean = torch.empty((n, P), device=ft.device, dtype=torch.complex64)
    power = torch.empty((n, P), device=ft.device)
    best = torch.empty_like(mean)
    if n * P:
        sc, sz, sy, sx = ft.stride()
        go = gpu.launch(_K["moments"], (n, triton_cdiv(P, 64)), mean.device)
        go(
            torch.view_as_real(mean), power, torch.view_as_real(best), ft, A.float().contiguous(),
            weights.float().contiguous(), torch.view_as_real(phases.resolve_conj().contiguous()), best_j.contiguous(),
            kx.float().contiguous(), ky.float().contiguous(), chk.float().contiguous(),
            J, P, ft.shape[-1], float(ft.shape[-1] // 2 + origin), origin, sc, sz, sy, sx,
            SH=weights.shape[2], BJ=4, BF=64, num_warps=4)
    return mean, power, best


def score(ft: torch.Tensor, A: torch.Tensor, rows: torch.Tensor, q: torch.Tensor, c2: torch.Tensor, kx: torch.Tensor,
          ky: torch.Tensor, chk: torch.Tensor, ex: torch.Tensor, ey: torch.Tensor, *, order=None, origin=0):
    """The local search's scores without its projections in memory: for rows (R,) of q (n, P) complex (conj(x) e_t
    CTF / sigma2) and c2 (n, P) (CTF^2 / sigma2) and their orientations A (R, J, 3, 3), the slices P of ft (2, G, G,
    G) at kx / ky (P,) (padded, magnified) times chk give cross (R, J, 9) = Re sum_p P q E_s (E_s = ex^ax ey^ay, the
    3 x 3 shift grid, s = (ay + 1) 3 + ax + 1; ex / ey (P,) complex) and power (R, J) = sum_p |P|^2 c2."""
    R, J, P = len(rows), A.shape[1], len(kx)
    cross = torch.empty((R, J, 9), dtype=torch.float32, device=ft.device)
    pw = torch.empty((R, J), dtype=torch.float32, device=ft.device)
    if R * J == 0:
        return cross, pw
    sc, sz, sy, sx = ft.stride()
    exr = torch.view_as_real(ex.resolve_conj().contiguous())
    eyr = torch.view_as_real(ey.resolve_conj().contiguous())
    tile = score_tile(J, ft)
    if tile is not None:
        jt, blk, nw = tile
        nt = triton_cdiv(J, jt)
        go = gpu.launch(_K["score_tile"], (R * nt,), cross.device)
        go(cross, pw, ft, A.float().contiguous(), rows.contiguous(),
           torch.view_as_real(q.resolve_conj().contiguous()), c2.float().contiguous(),
           kx.float().contiguous(), ky.float().contiguous(), chk.float().contiguous(),
           exr[:, 0].contiguous(), exr[:, 1].contiguous(), eyr[:, 0].contiguous(), eyr[:, 1].contiguous(),
           J, nt, P, ft.shape[-1], float(ft.shape[-1] // 2), sc, sz, sy, sx, JT=jt, BLOCK=blk, num_warps=nw)
        return cross, pw
    go = gpu.launch(_K["score"], (R * J,), cross.device)
    go(cross, pw, ft, A.float().contiguous(), rows.contiguous(),
       torch.view_as_real(q.resolve_conj().contiguous()), c2.float().contiguous(),
       kx.float().contiguous(), ky.float().contiguous(), chk.float().contiguous(),
       exr[:, 0].contiguous(), exr[:, 1].contiguous(), eyr[:, 0].contiguous(), eyr[:, 1].contiguous(),
       order, J, P, ft.shape[-1], float(ft.shape[-1] // 2 + origin), origin, sc, sz, sy, sx, BLOCK=SCORE_BLOCK,
       num_warps=score_warps(ft))
    return cross, pw


SCORE_BLOCK = 128
SCORE_TILE = (16, 64, 8)    # (orientations per program, frequencies per block, warps) of the tiled score kernel: one
                            # program scores 16 orientations of a row, so the row's frequencies, q, c2 and shift phases
                            # are read once per block for all of them. RTX 4500 Ada, 2,048 rows x 27 orientations
                            # against random spectra (old kernel / tiled, ms): box 256 to k 87 float16 copy 161.9 /
                            # 81.4, float32 215.6 / 134.7; box 336 to k 107 float32 336.4 / 239.1; box 256 to k 60
                            # float16 143.1 / 33.0; box 150 to k 34 float32 73.1 / 18.2; 7 orientations 41.5 / 28.8;
                            # scores equal to float32 rounding (largest difference 2.2e-5 of the largest score: the sums'
                            # order). Other shapes measured: 32 x 32 x 8 1.3-2.5x, 16 x 64 x 16 1.2-4.3x, 4 x 128 x 8
                            # 1.1-2.2x (bit for bit), 16 x 64 x 4 0.6-2.8x
SCORE_TILE_MIN_J = 4        # rows with fewer orientations: one orientation per program (a tile would be mostly empty)


def score_tile(J: int, t: torch.Tensor):
    """(JT, BLOCK, warps) of the tiled score kernel for rows of J orientations on tensor t's device, or None: the
    kernel with one orientation per program (fewer than SCORE_TILE_MIN_J orientations; ROCm and XPU, where the tiled
    kernel was not measured; CELERIS_SPLAT_SCORE_TILE=0)."""
    if J < SCORE_TILE_MIN_J or os.environ.get("CELERIS_SPLAT_SCORE_TILE", "1") == "0":
        return None
    if not t.is_cuda or gpu.is_rocm():
        return None
    return SCORE_TILE


def score_warps(t: torch.Tensor) -> int:
    """Warps of the score kernel: SCORE_BLOCK lanes, one warp's width each (64-lane wavefronts on AMD's CDNA GPUs:
    Triton's default of 4 warps ran 256 threads on a 128-wide block). MI100, box 256 pad 2, 256 rows x 27
    orientations: 266 -> 148 ms, the same scores bit for bit; NVIDIA keeps 4 (RTX 5090: 6.9 ms; 2 warps 8.5 ms).
    CELERIS_SPLAT_SCORE_WARPS sets it."""
    w = os.environ.get("CELERIS_SPLAT_SCORE_WARPS", "")
    if w:
        return int(w)
    return max(1, SCORE_BLOCK // 64) if gpu.is_rocm() and gpu.warp_size(t.device) >= 64 else 4


def _slice_blocks(C2: int):
    cb = 1
    while cb < C2:
        cb *= 2
    return max(16, 4096 // cb), cb


def slices(fth: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Central slices of C maps' Hermitian half-grid spectra fth (G, G, H, 2C) (float32, channels last: re / im of each
    map; x >= 0, y / z centred) at orientations A (n, 3, 3) for the frequencies kx / ky (P,) times the padding, times
    w (n, P): (n, C, 2P) float32 (re / im interleaved per frequency)."""
    G, H, C2 = fth.shape[0], fth.shape[2], fth.shape[3]
    n, P = len(A), len(kx)
    out = torch.empty((n, C2 // 2, 2 * P), dtype=torch.float32, device=fth.device)
    if n * P == 0:
        return out
    blk, cb = _slice_blocks(C2)
    go = gpu.launch(_K["slices"], (triton_cdiv(n * P, blk),), out.device)
    go(out, fth.contiguous(), A.float().contiguous(), kx.float().contiguous(),
       ky.float().contiguous(), w.float().contiguous(), n * P, P, G, H, C2,
       float(G // 2), BACK=False, BLOCK=blk, CB=cb)
    return out


def slices_adjoint(grad: torch.Tensor, gout: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor,
                   w: torch.Tensor):
    """The adjoint of slices: gout (n, C, 2P) (the gradient of the slices) added into grad (G, G, H, 2C) (float32,
    contiguous, in place)."""
    G, H, C2 = grad.shape[0], grad.shape[2], grad.shape[3]
    n, P = len(A), len(kx)
    if n * P == 0:
        return grad
    blk, cb = _slice_blocks(C2)
    go = gpu.launch(_K["slices"], (triton_cdiv(n * P, blk),), grad.device)
    go(gout.float().contiguous(), grad, A.float().contiguous(),
       kx.float().contiguous(), ky.float().contiguous(), w.float().contiguous(),
       n * P, P, G, H, C2, float(G // 2), BACK=True, BLOCK=blk, CB=cb)
    return grad


def ramp_grad(g: torch.Tensor, d: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor) -> torch.Tensor:
    """Polish's track gradient terms: for each of the n rows of g (n, R, C) complex (spectrum values on a box of rows
    ky (R,) and columns kx (C,), 1/A) and its shift d (n, 2) A, 2 pi Im sum G(k) exp(2 pi i k.d) (kx, ky): (n, 2) float32.
    As polish._ramp_grad's matrix products (the sums in another order)."""
    n, R, C = g.shape
    out = torch.empty((n, 2), dtype=torch.float32, device=g.device)
    if n * R * C == 0:
        return out.zero_()
    bc = 1
    while bc < C:
        bc *= 2
    arch = gpu.nvidia_arch(g.device)
    packed = bool(arch and arch[1] >= (8, 0) and g.dtype == torch.complex64 and not _interpret())
    go = gpu.launch(_K["ramp_grad"], (n,), out.device)
    go(out, torch.view_as_real(g.resolve_conj().contiguous()), d.float().contiguous(),
       ky.float().contiguous(), kx.float().contiguous(), R, C, BR=max(1, 2048 // bc), BC=bc, PACKED=packed)
    return out


def tile_sums(ft: torch.Tensor, ey: torch.Tensor, ex: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Motion correction's sums over the frames of a batch of tiles (preprocess._local_sums): for tile spectra ft
    (n, T, H, W) complex64 (n frames of T tiles), their shift ramps as row factors ey (n, T, H) and column factors ex
    (n, T, W) (complex64) and the frames' dose weights w (n, H, W) float32, (T, 4, H, W) complex64 holding sum_n ft
    ramp, sum_n ft ramp w, and that sum over the even and over the odd frames. As preprocess._tile_sums (the sums in
    another order; the sum over all frames is the even plus the odd one): tests/test_splat.py compares them."""
    n, T, H, W = ft.shape
    out = torch.empty((T, 4, H, W), dtype=torch.complex64, device=ft.device)
    if T * n * H * W == 0:
        return out.zero_()
    par = (torch.arange(n, device=ft.device) % 2 == 0).float()
    go = gpu.launch(_K["tile_sums"], (T, triton_cdiv(H * W, BLOCK)), out.device)
    go(torch.view_as_real(out), torch.view_as_real(ft.resolve_conj().contiguous()),
       torch.view_as_real(ey.resolve_conj().contiguous()), torch.view_as_real(ex.resolve_conj().contiguous()),
       w.float().contiguous(), par, T, H, W, N=n, BLOCK=BLOCK)
    return out


def symmetrize(acc: torch.Tensor, rot: torch.Tensor, n_id: int, G: int, H: int, reach2: float) -> torch.Tensor:
    """Volume.symmetrize's sum in one kernel: a new (G G H, C) accumulator array (any number of channels C: 3, or 4 with
    a noise group's variance) whose points within reach2 (squared radius, grid units) hold n_id x their own values plus
    the trilinear reads at every rotation of rot (R, 3, 3) (the Friedel rule as there); the others 0. Reads acc only
    (it is not changed). The torch loop's sum in the same order; compiled, the float rounding may differ (fused
    multiply-add): tests/test_splat.py compares them (D2 / C4 / D7 / I, even and odd boxes, 3 and 4 channels) to 1e-5
    of the peak."""
    P = G * G * H
    out = torch.zeros_like(acc)
    go = gpu.launch(_K["symmetrize"], (triton_cdiv(P, BLOCK),), acc.device)
    go(out, acc, rot.float().contiguous().reshape(-1), int(len(rot)), P, G, H, float(G // 2), float(n_id),
       float(reach2), NCH=int(acc.shape[1]), BLOCK=BLOCK)
    return out


def triton_cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def read_spectra(
    values: torch.Tensor, scales: torch.Tensor | None, shells: torch.Tensor | None, rows: torch.Tensor,
    packed: torch.Tensor, count: int, b: int, scale: float,
) -> torch.Tensor:
    """Gather a resident packed store directly into a zero-padded Fourier grid."""
    device = values.device
    out = torch.empty((len(rows), b, b // 2 + 1), device=device, dtype=torch.complex64)
    block = 256
    grid = (len(rows), triton_cdiv(len(packed), block))
    go = gpu.launch(_K["read_spectra"], grid, device)
    # A caller can reuse a pinned index buffer immediately after get returns.
    indices = rows.contiguous().to(device, non_blocking=not rows.is_pinned())
    go(values, scales, shells, indices, packed, torch.view_as_real(out),
       values.size(1), 0 if scales is None else scales.size(1), count, len(packed),
       1.0 / scale if scales is None else 1.0, block)
    return out


def class_shift(
    phase: torch.Tensor, spectra: torch.Tensor, dst: torch.Tensor, power: torch.Tensor | None = None,
    prior: torch.Tensor | None = None,
) -> None:
    """Write the real shift product or its fixed-scale score, 2 * product - power + prior."""
    # Only the shift grid fixes the loop unroll and tile. Sharing one binary
    # across alignment classes avoids recompiling as iteration sizes change.
    shifts, height = phase.shape
    rows = dst.view(shifts, -1)
    if (shifts not in (5, 7, 9) or height <= 0 or spectra.shape[0] != height
            or spectra.dtype != torch.complex64 or phase.dtype != torch.complex64 or dst.dtype != torch.float32
            or dst.shape[0] != shifts or rows.shape[1] * height != spectra.numel()
            or rows.stride(1) != 1 or not spectra.is_contiguous() or not phase.is_contiguous()
            or not (phase.device == spectra.device == dst.device)):
        raise ValueError("invalid Class2D shift tile")
    n = spectra.numel() // height
    if power is not None:
        if (prior is None or power.requires_grad or prior.requires_grad
                or power.shape != (dst.shape[2], dst.shape[1]) or power.stride(1) != 1
                or prior.shape != (dst.shape[1],) or not prior.is_contiguous()
                or power.dtype != torch.float32 or prior.dtype != torch.float32
                or not (power.device == prior.device == dst.device)):
            raise ValueError("invalid Class2D power or prior slice")
    _launch_1d("class_shift", n, torch.view_as_real(phase), torch.view_as_real(spectra), dst, power, prior,
        dst.shape[2], 0 if power is None else power.stride(0), n, height, dst.stride(0),
        shifts, 1 << (shifts - 1).bit_length(), block=128)


def class_pose_max(
    phase: torch.Tensor, spectra: torch.Tensor, power: torch.Tensor, prior: torch.Tensor, rotations: int,
    scores: torch.Tensor, poses: torch.Tensor,
) -> None:
    """Unscaled coarse Class2D winners, using a real shift panel as the only scratch."""
    shifts = len(phase)
    n, rows = power.shape
    cross = power.new_empty((shifts, rows, n, shifts))
    class_shift(phase, spectra, cross)
    go = gpu.launch(_K["class_pose"], (n, rows // rotations), power.device)
    go(cross, power, prior, scores, poses, rows, n, rotations, power.stride(0), shifts,
       1 << (rotations * shifts * shifts - 1).bit_length(), enable_fp_fusion=False)

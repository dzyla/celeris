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
import functools
import math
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
    if scatter and torch.are_deterministic_algorithms_enabled():
        return False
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
    global _load_pair, _rotate_plane, _cell, _half_cell, _corner, _trilinear, _slice_values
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

    @triton.jit
    def _rotate_plane(
        a: 'tl.tensor', kx_ptr: 'tl.tensor', ky_ptr: 'tl.tensor', p: 'tl.tensor', m: 'tl.tensor',
    ) -> 'tuple[tl.tensor, tl.tensor, tl.tensor]':
        kx = tl.load(kx_ptr + p, mask=m, other=0.0)
        ky = tl.load(ky_ptr + p, mask=m, other=0.0)
        qx = kx * tl.load(a + 0, mask=m, other=0.0) + ky * tl.load(a + 3, mask=m, other=0.0)
        qy = kx * tl.load(a + 1, mask=m, other=0.0) + ky * tl.load(a + 4, mask=m, other=0.0)
        qz = kx * tl.load(a + 2, mask=m, other=0.0) + ky * tl.load(a + 5, mask=m, other=0.0)
        return qx, qy, qz

    @triton.jit
    def _cell(
        x: 'tl.tensor', y: 'tl.tensor', z: 'tl.tensor', origin: 'tl.tensor', AXIAL: tl.constexpr,
    ) -> 'tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor, tl.tensor, tl.tensor]':
        # Shift only the integer addresses into the reference window.
        x0, y0 = tl.floor(x), tl.floor(y)
        z0 = z if AXIAL else tl.floor(z)
        return (x0.to(tl.int64) - origin, y0.to(tl.int64) - origin, z0.to(tl.int64) - origin,
                x - x0, y - y0, z - z0)

    @triton.jit
    def _half_cell(
        qx: 'tl.tensor', qy: 'tl.tensor', qz: 'tl.tensor', half_g: 'tl.tensor',
    ) -> 'tuple[tl.tensor, tuple[tl.tensor, ...]]':
        # Fold negative x into the stored half. The caller conjugates the value.
        neg = qx < 0
        x = tl.where(neg, -qx, qx)
        y = tl.where(neg, -qy, qy) + half_g
        z = tl.where(neg, -qz, qz) + half_g
        return neg, _cell(x, y, z, 0, False)

    @triton.jit
    def _corner(
        cell: 'tl.tensor', m: 'tl.tensor', G: 'tl.tensor', H: 'tl.tensor', corner: tl.constexpr,
        AXIAL: tl.constexpr = False,
    ) -> 'tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor, tl.tensor]':
        # Keep x fastest and multiply weights in z, y, x order for FP32 parity.
        x0, y0, z0, fx, fy, fz = cell
        dx = tl.constexpr(corner & 1)
        dy = tl.constexpr((corner >> 1) & 1)
        dz = tl.constexpr(corner >> 2)
        x, y, z = x0 + dx, y0 + dy, z0 + dz
        wx = fx if dx else 1.0 - fx
        wy = fy if dy else 1.0 - fy
        valid = (z >= 0) & (z < G) & (y >= 0) & (y < G)
        if AXIAL:
            weight = wy * wx
        else:
            wz = fz if dz else 1.0 - fz
            weight = wz * wy * wx
        return z, y, x, weight, m & valid & (x < H)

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
        qx, qy, qz = _rotate_plane(a_ptr + i * 9, kx_ptr, ky_ptr, p, m)
        if HAS_KZ:
            a = a_ptr + i * 9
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
    def _load_pair(ptr: 'tl.tensor', offset: 'tl.tensor', mask: 'tl.tensor') -> 'tuple[tl.tensor, tl.tensor]':
        # Offsets count complex samples. Read one aligned complex64 word, preserving both bit patterns.
        word = tl.load(ptr.to(tl.pointer_type(tl.uint64)) + offset, mask=mask, other=0)
        return (word.to(tl.uint32).to(tl.float32, bitcast=True),
                (word >> 32).to(tl.uint32).to(tl.float32, bitcast=True))

    @triton.jit
    def _trilinear(
        ft_ptr: 'tl.tensor', qx: 'tl.tensor', qy: 'tl.tensor', qz: 'tl.tensor', m: 'tl.tensor', G: 'tl.tensor',
        origin: 'tl.tensor', sc: 'tl.tensor', sz: 'tl.tensor', sy: 'tl.tensor', sx: 'tl.tensor',
        HALF: tl.constexpr = False, AXIAL: tl.constexpr = False, PACKED: tl.constexpr = False,
    ) -> 'tuple[tl.tensor, ...]':
        # Full spectra have two strided channels. Half-grid accumulators also
        # interpolate the denominator and conjugate negative x frequencies.
        if HALF:
            mate = qx < 0
            qx = tl.abs(qx)
            qy = tl.where(mate, -qy, qy) + G // 2
            qz = tl.where(mate, -qz, qz) + G // 2
        cell = _cell(qx, qy, qz, origin, AXIAL)
        re = tl.zeros(qx.shape, dtype=tl.float32)
        im = tl.zeros(qx.shape, dtype=tl.float32)
        den = tl.zeros(qx.shape, dtype=tl.float32)
        # An axial rotation selects one integer plane and four neighbours.
        for corner in tl.static_range(4 if AXIAL else 8):
            z, y, x, wt, ok = _corner(cell, m, G, G // 2 if HALF else G, corner, AXIAL)
            ok = ok & (x >= 0)  # Full grids and cropped windows can have negative x indices.
            o = z * sz + y * sy + x * sx
            if PACKED:
                real, imag = _load_pair(ft_ptr, o, ok)
            else:
                real = tl.load(ft_ptr + o, mask=ok, other=0.0)
                imag = tl.load(ft_ptr + o + sc, mask=ok, other=0.0)
            re += wt * real
            im += wt * imag
            if HALF:
                den += wt * tl.load(ft_ptr + o + 2, mask=ok, other=0.0)
        if HALF:
            return re, tl.where(mate, -im, im), den
        else:
            return re, im

    @triton.jit
    def _slice_values(
        ft_ptr: 'tl.tensor', a_ptr: 'tl.tensor', kx_ptr: 'tl.tensor', ky_ptr: 'tl.tensor', chk_ptr: 'tl.tensor',
        i: 'tl.tensor', p: 'tl.tensor', m: 'tl.tensor', G: 'tl.tensor', half_g: 'tl.tensor', origin: 'tl.tensor',
        sc: 'tl.tensor', sz: 'tl.tensor', sy: 'tl.tensor', sx: 'tl.tensor', PACKED: tl.constexpr = False,
    ) -> 'tuple[tl.tensor, tl.tensor]':
        qx, qy, qz = _rotate_plane(a_ptr + i * 9, kx_ptr, ky_ptr, p, m)
        c = tl.load(chk_ptr + p, mask=m, other=0.0)
        re, im = _trilinear(ft_ptr, qx + half_g, qy + half_g, qz + half_g, m, G, origin, sc, sz, sy, sx, PACKED=PACKED)
        return re * c, im * c

    @kernel
    def project(
        out_ptr: 'tl.tensor', ft_ptr: 'tl.tensor', a_ptr: 'tl.tensor', kx_ptr: 'tl.tensor', ky_ptr: 'tl.tensor',
        chk_ptr: 'tl.tensor', n_pts: 'tl.tensor', P: 'tl.tensor', G: 'tl.tensor', half_g: 'tl.tensor',
        origin: 'tl.tensor', sc: 'tl.tensor', sz: 'tl.tensor', sy: 'tl.tensor', sx: 'tl.tensor',
        BLOCK: tl.constexpr, TILED: tl.constexpr, PACKED: tl.constexpr,
    ) -> None:
        # trilinear sample of the (2, G, G, G) spectrum (strides sc, sz, sy, sx) at A^T (kx, ky, 0) + G/2, zero outside
        # the grid (grid_sample's padding "zeros", align_corners False: voxel centres at integer coordinates)
        if TILED:
            # Consecutive programs reuse the same frequency tile across orientations.
            i = tl.full((BLOCK,), tl.program_id(0), tl.int32)
            p = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            m = p < P
            offs = tl.program_id(0).to(tl.int64) * P + p
        else:
            offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n_pts
            i = offs // P
            p = offs - i * P
        re, im = _slice_values(ft_ptr, a_ptr, kx_ptr, ky_ptr, chk_ptr, i, p, m, G, half_g, origin,
                               sc, sz, sy, sx, PACKED)
        tl.store(out_ptr + 2 * offs, re, mask=m)
        tl.store(out_ptr + 2 * offs + 1, im, mask=m)

    @kernel
    def project_panel(
        rows: 'tl.tensor', power: 'tl.tensor', ft: 'tl.tensor', a: 'tl.tensor', kx: 'tl.tensor', ky: 'tl.tensor',
        chk: 'tl.tensor', h: 'tl.tensor', f: 'tl.tensor', G: 'tl.tensor', half_g: 'tl.tensor', origin: 'tl.tensor',
        sc: 'tl.tensor', sz: 'tl.tensor', sy: 'tl.tensor', sx: 'tl.tensor', ld: 'tl.tensor',
        TRANSPOSE: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
    ) -> None:
        # Sample adjacent frequencies. Transpose within the
        # program for the frequency-major GEMM operands.
        lane = tl.arange(0, R * C)
        i = tl.program_id(0) * R + lane // C
        p = tl.program_id(1) * C + lane % C
        valid = (i < h) & (p < f)
        re, im = _slice_values(ft, a, kx, ky, chk, i, p, valid, G, half_g, origin, sc, sz, sy, sx)
        # Keep the interpolation FMAs, but round both power terms
        # separately as in projection_pack.
        rr = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $1;", constraints="=f,f",
                                       args=[re], dtype=tl.float32, is_pure=True, pack=1)
        ii = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $1;", constraints="=f,f",
                                       args=[im], dtype=tl.float32, is_pure=True, pack=1)
        dest = tl.trans(tl.reshape(p * ld + i, (R, C)))
        live = tl.trans(tl.reshape(valid, (R, C)))
        tl.store(power + dest, tl.trans(tl.reshape(rr + ii, (R, C))), live)
        if TRANSPOSE:
            tl.store(rows + dest, tl.trans(tl.reshape(re, (R, C))), live)
            tl.store(rows + f * ld + dest, tl.trans(tl.reshape(im, (R, C))), live)
        else:
            out = rows + i * (2 * f) + p
            tl.store(out, re, valid)
            tl.store(out + f, im, valid)

    @kernel
    def pack_support(
        x: 'tl.tensor', ctf: 'tl.tensor', flat: 'tl.tensor', checker: 'tl.tensor', hw: 'tl.tensor',
        xb: 'tl.tensor', c2: 'tl.tensor', width: 'tl.tensor', count: 'tl.tensor', zero: 'tl.tensor',
        neg_zero: 'tl.tensor', BLOCK: tl.constexpr,
    ) -> None:
        # Keep the CTF products rounded before applying the half-plane weights.
        row = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        valid = j < count
        src = row * width + tl.load(flat + j, valid, 0)
        dst = row * count + j
        c = tl.load(ctf + src, valid, 0.)
        w = tl.load(hw + j, valid, 0.)
        scale = tl.load(checker + j, valid, 0.) * w
        re = tl.load(x + 2 * src, valid, 0.)
        im = tl.load(x + 2 * src + 1, valid, 0.)
        # Torch promotes the two real factors to complex. Include their
        # zero imaginary parts to preserve signs at zero crossings.
        a = tl.fma(re, c, im * neg_zero)
        b = tl.fma(re, zero, im * c)
        tl.store(xb + 2 * dst, tl.fma(a, scale, b * neg_zero), valid)
        tl.store(xb + 2 * dst + 1, tl.fma(a, zero, b * scale), valid)
        tl.store(c2 + dst, (c * c) * w, valid)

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
        qx, qy, qz = _rotate_plane(a_ptr + ik * 9, kx_ptr, ky_ptr, p, m)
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
        chk_ptr: 'tl.tensor', ex_ptr: 'tl.tensor', ey_ptr: 'tl.tensor', order_ptr: 'tl.tensor', J: 'tl.tensor',
        P: 'tl.tensor', G: 'tl.tensor', half_g: 'tl.tensor', origin: 'tl.tensor', sc: 'tl.tensor', sz: 'tl.tensor',
        sy: 'tl.tensor', sx: 'tl.tensor', BLOCK: tl.constexpr,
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
            er = tl.load(ex_ptr + 2 * p, mask=m, other=0.0)
            ei = tl.load(ex_ptr + 2 * p + 1, mask=m, other=0.0)
            gr = tl.load(ey_ptr + 2 * p, mask=m, other=0.0)
            gi = tl.load(ey_ptr + 2 * p + 1, mask=m, other=0.0)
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
                           exr_ptr, exi_ptr, eyr_ptr, eyi_ptr, J, NT, P, G, half_g, origin, sc, sz, sy, sx,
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
            x0 = x0f.to(tl.int64) - origin
            y0 = y0f.to(tl.int64) - origin
            z0 = z0f.to(tl.int64) - origin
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
        qx, qy, qz = _rotate_plane(a_ptr + i * 9, kx_ptr, ky_ptr, p, m)
        neg, cell = _half_cell(qx, qy, qz, half_g)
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
        for corner in tl.static_range(8):
            z, y, x, wt, ok = _corner(cell, m, G, H, corner)
            voxel = (z * G + y) * H + x
            pt = ft_ptr + (voxel * C2)[:, None] + ch[None, :]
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
                gr, gi = _load_pair(g_ptr, o // 2, m)
            else:
                gr = tl.load(g_ptr + o, mask=m, other=0.0)
                gi = tl.load(g_ptr + o + 1, mask=m, other=0.0)
            im = gr * ei + gi * er
            accx += im * kx[None, :]
            accy += im * ky[:, None]
        tl.store(out_ptr + 2 * b, 6.283185307179586 * tl.sum(tl.sum(accx, 1), 0))
        tl.store(out_ptr + 2 * b + 1, 6.283185307179586 * tl.sum(tl.sum(accy, 1), 0))

    from . import _kernels_movie, _kernels_filter, _kernels_volume, _kernels_search

    @triton.jit
    def complex_product(
        a: 'tl.tensor', b: 'tl.tensor', c: 'tl.tensor', d: 'tl.tensor', FUSE_XI: tl.constexpr,
    ) -> 'tuple[tl.tensor, tl.tensor]':
        # Match the installed PyTorch's complex64 multiplication order.
        imag = tl.fma(b, c, a * d) if FUSE_XI else tl.fma(a, d, b * c)
        return tl.fma(a, c, -b * d), imag

    _kernels_volume.register(kernel, _trilinear)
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
    _kernels_filter.register(kernel)
    _kernels_movie.register(kernel, complex_product)
    _kernels_search.register(kernel, complex_product)
    _K.update(kernels)


BLOCK = 256


def _raw_inputs(first: torch.Tensor, *others: torch.Tensor) -> bool:
    """Raw pointer kernels need dense inputs on one device with no lazy view bits or autograd."""
    return all(t.device == first.device and t.is_contiguous() and not (t.requires_grad or t.is_conj() or t.is_neg())
               for t in (first, *others))


def _launch_1d(name: str, count: int, first: torch.Tensor, *args: Any, block: int = BLOCK, **options: Any) -> None:
    """Keep a 1D launch grid and its kernel's BLOCK parameter in sync."""
    grid = (triton_cdiv(count, block),)
    gpu.launch(_K[name], grid, first.device)(first, *args, BLOCK=block, **options)


def slab_planes(src: torch.Tensor, depth: int) -> torch.Tensor:
    """Normalize a depth crop of the unscaled inverse FFT and pack it as spatial planes."""
    steps, rows, height, width = src.shape
    plane = height * width
    if (src.stride(1) != 1 or src.stride(3) != depth or src.stride(2) != width * depth
            or (steps > 1 and src.stride(0) != plane * depth) or steps * plane * depth >= 2**31):
        return src.mul(1.0 / depth).contiguous()
    out = src.new_empty(src.shape)
    tile = 64
    grid = (triton_cdiv(plane, tile), triton_cdiv(rows, tile), steps)
    go = gpu.launch(_K["slab_planes"], grid, src.device)
    go(src, out, depth, plane, rows, 1.0 / depth, TILE=tile, num_warps=4)
    return out


def ctf_plane(
    s2: torch.Tensor, angle: torch.Tensor, quartic: torch.Tensor, du: torch.Tensor, dv: torch.Tensor,
    da: torch.Tensor, phase: torch.Tensor, scale: torch.Tensor, pi_lam: float, k3: float, intact: bool,
    bf: torch.Tensor | None = None,
    *, dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Evaluate the FP32 CTF, or its square for a search band."""
    out = s2.new_empty((len(du), *s2.shape), dtype=dtype)
    grid = (len(du), triton_cdiv(s2.numel(), BLOCK))
    go = gpu.launch(_K["ctf"], grid, out.device)
    go(out, s2.contiguous(), angle.contiguous(), quartic.contiguous(), du.contiguous(), dv.contiguous(),
       da.contiguous(), None if phase is None else phase.contiguous(),
       None if scale is None else scale.contiguous(), None if bf is None else bf.contiguous(),
       pi_lam, k3, s2.numel(),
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


def pack_support(
    x: torch.Tensor, ctf: torch.Tensor, flat: torch.Tensor, checker: torch.Tensor, hw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather an even box's frequency band and apply CTF and centring weights."""
    n, count = len(x), len(flat)
    xb = x.new_empty((n, count))
    c2 = ctf.new_empty((n, count))
    go = gpu.launch(_K["pack_support"], (n, triton_cdiv(count, BLOCK)), x.device)
    go(torch.view_as_real(x), ctf, flat, checker, hw, torch.view_as_real(xb), c2,
       x[0].numel(), count, 0., -0., BLOCK, enable_fp_fusion=False)
    return xb, c2


def insert_support(acc: torch.Tensor, x: torch.Tensor, c2: torch.Tensor, rows: torch.Tensor, A: torch.Tensor,
                   t: torch.Tensor, wv: torch.Tensor, wd: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor,
                   fx: torch.Tensor, fy: torch.Tensor, ph: float, G: int, H: int, *, weights=None, phases=None):
    """Add particles rows (R,) of x (n, P) complex (CTF-weighted, at the band's frequencies) and their weights c2 (n, P)
    at every point k of their support - rotation A (n, K, 3, 3), shift t (n, K, 2) A (the phase exp(i ph (fx tx + fy
    ty)) on the image frequencies fx / fy), value weight wv (n, K), weight wd (n, K) on c2 (0: skipped) - into the
    half-grid accumulators acc (G G H, 3); kx / ky (P,) are the frequencies times the padding (and magnification).
    With shift posteriors, each row has one rotation and the kernel sums the shifts (see insert_soft)."""
    grouped = weights is not None
    R, K, P = len(rows), 1 if grouped else A.shape[1], x.shape[1]
    if R * K * P == 0:
        return
    xr = torch.view_as_real(x.resolve_conj().contiguous())
    if grouped:
        block = 512 if P >= 512 else BLOCK
        tile = _soft_rows(acc.device, len(x), R, P)
        grid = (triton_cdiv(R, tile), triton_cdiv(P, block // tile))
        shifts = weights.shape[1]
        weights = weights.float().contiguous()
        phases = torch.view_as_real(phases.resolve_conj().contiguous())
    else:
        block, tile, shifts = BLOCK, 1, 1
        grid = (triton_cdiv(R * K * P, block),)
        weights, phases = wd, xr  # unused by the single-shift specialization
    go = gpu.launch(_K["support"], grid, acc.device)
    go(acc, xr, c2.float().contiguous(), rows.contiguous(), A.float().contiguous(),
       t.float().contiguous(), wv.float().contiguous(), wd.float().contiguous(),
       kx.float().contiguous(), ky.float().contiguous(), fx.float().contiguous(), fy.float().contiguous(),
       weights, phases, R * K * P, K, P, G, H, float(G // 2), float(ph),
       SH=shifts, GROUPED=grouped, ROWS=tile, NCH=int(acc.shape[1]), BLOCK=block)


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
    insert_support(acc, x, c2, rows.long(), A, t, wv, wd, kx, ky, fx, fy, ph, G, H,
                   weights=weights, phases=phases)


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
    # Keep flat launches for small slices, and respect grid.y and the int32 matrix index.
    tiles = triton_cdiv(P, BLOCK)
    tiled = (P >= 4096 and n * P >= 2**23 and tiles <= 65535 and 9 * n < 2**31
             and gpu.sm80_or_newer(ft.device))
    packed = (tiled and sc == 1 and (sz | sy | sx) % 2 == 0 and ft.data_ptr() % 8 == 0)
    if packed:
        sz, sy, sx = sz // 2, sy // 2, sx // 2
    grid = (n, tiles) if tiled else (triton_cdiv(n * P, BLOCK),)
    go = gpu.launch(_K["project"], grid, out.device)
    go(torch.view_as_real(out), ft, A, kx.float().contiguous(), ky.float().contiguous(),
       chk.float().contiguous(), n * P, P, G, float(G // 2 + origin), origin, sc, sz, sy, sx,
       BLOCK=BLOCK, TILED=tiled, PACKED=packed)
    return out


def project_panel(
    ft: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, chk: torch.Tensor,
    *, origin: int, transpose: bool, out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a streamed tile or write a slice of the retained search matrices."""
    h, f, g = len(A), len(kx), ft.shape[-1]
    if out is None:
        rows = ft.new_empty((2 * f, h)) if transpose else ft.new_empty((h, 2 * f)).T
        power = ft.new_empty((f, h))
    else:
        rows, power = out
    r, c = 32, 16
    grid = (triton_cdiv(h, r), triton_cdiv(f, c))
    go = gpu.launch(_K["project_panel"], grid, ft.device)
    go(rows, power, ft, A.float().contiguous(), kx.float().contiguous(), ky.float().contiguous(),
       chk.float().contiguous(), h, f, g, float(g // 2 + origin), origin, *ft.stride(), power.stride(0),
       transpose, r, c)
    return rows, power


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
           J, nt, P, ft.shape[-1], float(ft.shape[-1] // 2 + origin), origin, sc, sz, sy, sx, JT=jt, BLOCK=blk, num_warps=nw)
        return cross, pw
    go = gpu.launch(_K["score"], (R * J,), cross.device)
    go(cross, pw, ft, A.float().contiguous(), rows.contiguous(),
       torch.view_as_real(q.resolve_conj().contiguous()), c2.float().contiguous(),
       kx.float().contiguous(), ky.float().contiguous(), chk.float().contiguous(),
       exr, eyr,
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


def _apply_slices(
    volume: torch.Tensor, planes: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor,
    w: torch.Tensor,
    *, back: bool,
) -> None:
    count = len(A) * len(kx)
    if not count:
        return
    if back:
        planes = planes.float().contiguous()
    else:
        volume = volume.contiguous()
    G, _, H, channels = volume.shape
    block, cb = _slice_blocks(channels)
    _launch_1d("slices", count, planes, volume, A.float().contiguous(), kx.float().contiguous(),
               ky.float().contiguous(), w.float().contiguous(), count, len(kx), G, H, channels,
               float(G // 2), BACK=back, block=block, CB=cb)


def slices(fth: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Central slices of C maps' Hermitian half-grid spectra fth (G, G, H, 2C) (float32, channels last: re / im of each
    map; x >= 0, y / z centred) at orientations A (n, 3, 3) for the frequencies kx / ky (P,) times the padding, times
    w (n, P): (n, C, 2P) float32 (re / im interleaved per frequency)."""
    out = fth.new_empty((len(A), fth.shape[3] // 2, 2 * len(kx)), dtype=torch.float32)
    _apply_slices(fth, out, A, kx, ky, w, back=False)
    return out


def slices_adjoint(grad: torch.Tensor, gout: torch.Tensor, A: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor,
                   w: torch.Tensor):
    """The adjoint of slices: gout (n, C, 2P) (the gradient of the slices) added into grad (G, G, H, 2C) (float32,
    contiguous, in place)."""
    _apply_slices(grad, gout, A, kx, ky, w, back=True)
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


def axial_symmetry(src: torch.Tensor, ops: list, G: int, identities: int) -> bool:
    """Symmetrize complete pairs of planes. False leaves src untouched for the general path."""
    H, dev = G // 2, src.device
    # Bound the coordinate table and keep voxel indices within signed int32.
    # Channel offsets in the large accumulator use 64-bit arithmetic.
    if (not 128 <= G <= 1536 or G % 2 or not 1 <= len(ops) <= 15 or gpu.nvidia_arch(dev) is None
            or gpu.tf32() or torch.is_autocast_enabled()):
        return False
    committed = False
    try:
        matrices = torch.stack(ops)
        if not bool(((matrices[:, 2, 2].abs() == 1) & (matrices[:, 2, :2] == 0).all(1)
                     & (matrices[:, :2, 2] == 0).all(1) & (matrices.abs() <= 1).all((1, 2))).all()):
            return False
        blocks = triton_cdiv(G * G * H, 1024)
        maxima = torch.empty(blocks, device=dev, dtype=torch.int32)
        gpu.launch(_K["extent"], (blocks,), dev)(src, maxima, G, BLOCK=1024)
        radius2 = int(maxima.max())
        if radius2 == 2147483647:
            return False
        if radius2 < 0:
            return True
        reach2 = (radius2 ** 0.5 + 2.) ** 2
        # As in Volume.symmetrize, rotate with FP32 matmul, without snapping
        # near-integer coordinates. z=1 gives the sign for every other plane.
        y, x = torch.meshgrid(torch.arange(-H, H, device=dev, dtype=torch.float32),
                              torch.arange(H, device=dev, dtype=torch.float32), indexing="ij")
        xy = torch.stack((x, y, torch.ones_like(x)), -1).view(-1, 3)
        points = src.new_empty((len(ops), G * H, 3))
        for dst, op in zip(points, ops):
            torch.mm(xy, op.T, out=dst)
        # The negative Nyquist and zero planes are each self-contained.
        # The remaining pairs are independent, so only a small batch is live.
        order = [0, H] + [i for z in range(1, H) for i in (z, G - z)]
        planes = torch.tensor(order, device=dev, dtype=torch.long)
        batch = min(G, max(4, (8_000_000 // (G * H * 4)) * 4))
        tmp = src.new_empty((batch, G * H, 3))
        grid = src.view(G, G * H, 3)
        for start in range(0, G, batch):
            ids = planes[start:start + batch]
            go = gpu.launch(_K["axial"], (triton_cdiv(G * H, BLOCK), len(ids)), dev)
            go(src, points, ids, tmp, reach2, G, len(ops), identities, BLOCK=BLOCK, enable_fp_fusion=False)
            committed = True
            grid.index_copy_(0, ids, tmp[:len(ids)])
        return True
    except Exception as e:
        if committed:  # Never reapply symmetry to a partially updated grid.
            raise
        gpu.kernel_fallback("axial symmetry", e)
        return False


def symmetry_sample(src: torch.Tensor, points: torch.Tensor, G: int) -> torch.Tensor:
    """Trilinear read of a half-grid accumulator, with Friedel conjugation."""
    out = torch.empty_like(points, memory_format=torch.contiguous_format)
    _launch_1d("symmetry", len(points), src, points.contiguous(), out, len(points), G, G // 2, enable_fp_fusion=False)
    return out


def merge_slab(
    a: torch.Tensor, b: torch.Tensor | None, factors: torch.Tensor | None, pad: float, start: int,
    width: int | None,
    *, rows: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Pack one spectrum or a filtered mean. No width requests a full centred grid."""
    ra, rb = rows or (None, None)
    G = a.shape[1] if ra is None else math.isqrt(ra.numel() - 1)
    shift = width is not None
    width = width if shift else G
    out = a.new_empty((G, G, width, 2) if shift else (2, G, G, G))
    _launch_1d("merge", G * G * width, a, b, ra, rb, a.numel() // 2, 0 if b is None else b.numel() // 2,
               factors, out, start, width, len(factors) if factors is not None else 0, G=G, PAD=int(pad),
               HALF=ra is not None or a.shape[-1] == G // 2, SHIFT=shift)
    return torch.view_as_complex(out) if shift else out


def rotate_channels(vol: torch.Tensor, rotations: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Sample a contiguous channel-first cube for each (R, t) without a coordinate grid."""
    c, n = vol.shape[:2]
    out = vol.new_empty((len(rotations), c, n, n, n))
    block = 256
    go = gpu.launch(_K["rotate"], (triton_cdiv(n**3, block), len(rotations)), vol.device)
    go(vol, rotations.contiguous(), shifts.contiguous(), out, 1.0/n, N=n, C=c, BLOCK=block, enable_fp_fusion=False)
    return out


def shortlist_density(samples: torch.Tensor, edge: float, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted, centred densities and spreads for translation search.

    Keep PyTorch's reduction order. Recompute the cheap envelope in
    registers and overwrite both temporary arrays after reducing them.
    """
    rows, width = samples.shape
    first, second = torch.empty_like(samples), torch.empty_like(samples)
    block = 512
    go = gpu.launch(_K["envelope"], (triton_cdiv(width, block), rows), samples.device)
    inverse = 1. / max(threshold, 1e-30)
    go(samples, edge, inverse, None, first, second, width, BLOCK=block, enable_fp_fusion=False)
    mean = second.sum(1) / first.sum(1).clamp_min(1e-6)
    go(samples, edge, inverse, mean, first, second, width, BLOCK=block, enable_fp_fusion=False)
    return first, second.sum(1).clamp_min(1e-30).sqrt()


def correlation_reference(ref: torch.Tensor) -> torch.Tensor:
    """Pack a reused CUDA spectrum once in the layout of batched real FFTs."""
    if (gpu.uses_cuda(ref.device) and ref.dtype == torch.complex64 and not ref.requires_grad and ref.nbytes <= 512 << 20
            and not torch.is_autocast_enabled() and not torch.are_deterministic_algorithms_enabled()):
        if gpu.nvidia_arch(ref.device) is not None and enabled(ref):
            try:
                return ref.contiguous()
            except gpu.OutOfMemoryError:
                pass
    return ref


def cross_spectrum(ref: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Multiply by the conjugate without materializing a conjugated FFT batch."""
    if (gpu.uses_cuda(batch.device) and batch.dtype == ref.dtype == torch.complex64
            and batch.shape[1:] == ref.shape and 0 < batch.numel() < 2**30
            and _raw_inputs(ref, batch)
            and not torch.is_autocast_enabled() and not torch.are_deterministic_algorithms_enabled()
            and not gpu.is_rocm() and enabled(batch)):
        with gpu.optional_kernel("cross spectrum"):
            order = _complex_order(batch.device)
            out = torch.empty_like(batch)
            _launch_1d("cross_spectrum", batch.numel(), torch.view_as_real(ref), torch.view_as_real(batch),
                       torch.view_as_real(out), batch.numel(), ref.numel(), order, enable_fp_fusion=False)
            return out
        out = None  # release a failed launch's buffer before the eager retry
    return ref[None] * batch.conj()


def translation_peak(
    num: torch.Tensor, spread: torch.Tensor, den: torch.Tensor, positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Peak over selected translation voxels. Only per-tile winners reach memory."""
    block = 2048
    grid = (triton_cdiv(len(positions), block), len(num))
    values = num.new_empty((grid[1], grid[0]))
    indices = torch.empty_like(values, dtype=torch.int32)
    go = gpu.launch(_K["translation_peak"], grid, num.device)
    go(num, spread, den, positions, values, indices, num.stride(0), len(positions),
       BLOCK=block, enable_fp_fusion=False)
    score, tile = values.max(1)
    return score, indices.gather(1, tile[:, None])[:, 0].long()


def add_density(
    vol: torch.Tensor, centres: torch.Tensor, radii: torch.Tensor, factors: torch.Tensor, amplitude: torch.Tensor,
    n: int,
) -> None:
    """Accumulate five separable FP32 electron scattering terms per atom."""
    size = factors.shape[2]
    block = 256
    go = gpu.launch(_K["density"], (len(centres), triton_cdiv(size**3, block)), vol.device)
    go(vol, centres, radii, factors, amplitude, n, H=size // 2, BLOCK=block)


def solve_rows(acc: torch.Tensor, reg: torch.Tensor, G: int) -> tuple | None:
    """Offsets of the nonempty prefixes in a half grid, or None for dense grids.

    An omitted triplet solves to +0 only when its regulariser is positive.
    Combine that check and the allocation size in one host read.
    """
    h = G // 2
    if (not 0 < G <= 1024 or G % 2 or acc.shape != (G * G * h, 3)
            or acc.dtype != torch.float32 or not acc.is_contiguous()):
        raise ValueError("invalid accumulator for row packing")
    lengths = torch.empty(G * G, dtype=torch.int32, device=acc.device)
    go = gpu.launch(_K["row_lengths"], (G * G,), acc.device)
    go(acc.view(torch.int32), lengths, h, 1 << (3 * h - 1).bit_length())
    offsets = lengths.new_zeros(G * G + 1)
    torch.cumsum(lengths, 0, dtype=torch.int32, out=offsets[1:])
    size, width = torch.stack((torch.where((reg > 0).all(), offsets[-1], 0), lengths.max())).tolist()
    if not 0 < size < G * G * h * .9:
        return None
    return offsets, size, width


def shell_inputs(
    acc: torch.Tensor, bins: torch.Tensor, weighted: torch.Tensor, start: int, G: int, pad: float,
) -> None:
    """Fill a half-grid slab with shell indices and weighted denominators."""
    _launch_1d("shell_inputs", len(bins), acc, bins, weighted, start, len(bins), G, PAD=int(pad))


def solve_grid(
    acc: torch.Tensor, reg: torch.Tensor, out: torch.Tensor, pad: float,
    *, rows: torch.Tensor | None = None,
) -> None:
    """Write the positive half alone or both halves with zero Nyquist."""
    G = out.shape[-2] if rows is None else math.isqrt(rows.numel() - 1)
    half = rows is not None or out.shape[-1] == G // 2
    _launch_1d("solve", G * G * (G // 2), acc, reg, out, rows, out.numel() // 2, len(reg), G=G, PAD=int(pad), HALF=half)
    if not half:
        out[..., 0].zero_()


def friedel(
    half: torch.Tensor, start: int = 0, width: int | None = None,
    *, rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recreate the full centred grid or an inverse FFT input slab."""
    return merge_slab(half, None, None, 1, start, width, rows=(rows, None))


def phase_product(ft: torch.Tensor, ph: torch.Tensor, replace: torch.Tensor) -> None:
    """Write the randomized Fourier coefficients into the disposable noise FFT."""
    _launch_1d("phase_product", ft.numel(),
        torch.view_as_real(ft), torch.view_as_real(ph), replace, ft.numel(), ft.size(0) * ft.size(1),
        ft.size(2), ft.stride() != replace.stride(), enable_fp_fusion=False, enable_reflect_ftz=False)


def squared_axis(n: int, dev: torch.device | str) -> torch.Tensor:
    """Squared FFT frequencies in cycles per box, preserving fftfreq rounding."""
    return (torch.fft.fftfreq(n, device=dev, dtype=torch.float32) * n).square()


def fsc_grid(n: int, dev: torch.device | str, dtype: torch.dtype, transposed: bool) -> torch.Tensor:
    """Round kgrid3 directly into the requested storage order, with one squared axis table."""
    k2 = squared_axis(n, dev)
    shape = (n // 2 + 1, n, n) if transposed else (n, n, n // 2 + 1)
    out = torch.empty(shape, device=dev, dtype=dtype)
    _launch_1d("fsc_grid", out.numel(), k2, out, out.numel(), n, transposed, enable_fp_fusion=False)
    return out.movedim(0, 2) if transposed else out


def fsc_sums(
    a: torch.Tensor, b: torch.Tensor, shells: torch.Tensor, full: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read the complex64 rfftn outputs in storage order, including the x-major FFT layout."""
    x_first = not a.is_contiguous()
    if x_first:
        a, b, shells = (t.permute(2, 0, 1) for t in (a, b, shells))
    if not (a.is_contiguous() and b.is_contiguous() and a.shape == b.shape == shells.shape):
        raise ValueError("unsupported FSC layout")
    shells = shells.contiguous()
    n = a.shape[1]
    nb = n // 2 + 1
    copies = min(gpu.SPREAD_MAX, max(1, a.numel() // (8 * nb)))
    sums = torch.zeros((3, nb, copies), device=a.device, dtype=torch.float32)
    _launch_1d("fsc", a.numel(),
        torch.view_as_real(a), torch.view_as_real(b), shells, sums, a.numel(), n, full, copies, x_first)
    return sums.sum(dim=-1).unbind()


def pack_strips(data: torch.Tensor, offsets: torch.Tensor, lengths: torch.Tensor, stride: int) -> torch.Tensor:
    """Align validated compressed strip payloads in device memory."""
    out = data.new_empty((len(offsets), stride))
    grid = (len(offsets), triton_cdiv(stride, BLOCK))
    go = gpu.launch(_K["pack_strips"], grid, data.device)
    go(data, offsets, lengths, out, stride, BLOCK)
    return out


def squared_distance(mask: torch.Tensor) -> torch.Tensor:
    """Exact squared distance to the closest False voxel on a small cubic grid."""
    n = len(mask)
    rows = 16
    tiles = triton_cdiv(n, rows)
    width = 1 << (n - 1).bit_length()
    src = mask.contiguous().to(torch.int32).mul_(1 << 25)
    dst = torch.empty_like(src)
    go = gpu.launch(_K["distance_axis"], (n * n * tiles,), mask.device)
    for _ in range(3):
        go(src, dst, n, tiles, width, rows)
        src, dst = dst, src
    return src


def band_filter(kk: torch.Tensor, low: float, log_ratio: float, j: int, last: bool) -> torch.Tensor:
    """Cosine-squared Fourier band with flat outer edges."""
    out = torch.empty_like(kk)
    _launch_1d("band_filter", kk.numel(),
        kk, 1.0 / low, 1.0 / log_ratio, float(j), int(last), out, kk.numel(), enable_fp_fusion=False)
    return out


def band_product(
    ft: torch.Tensor, k2: torch.Tensor, low: float, log_ratio: float, j: int, last: bool,
    curve: torch.Tensor | None = None,
) -> torch.Tensor:
    """Filter a complex rfftn spectrum in physical order, retaining its layout."""
    out = torch.empty_like(ft)
    _launch_1d("band_product", ft.numel(), torch.view_as_real(ft), k2, 1.0 / low, 1.0 / log_ratio, float(j), int(last),
        curve, 0 if curve is None else len(curve) - 1, torch.view_as_real(out), ft.numel(),
        len(k2), j == 0, not ft.is_contiguous(), enable_fp_fusion=False)
    return out


def octant_product(ft: torch.Tensor, index: torch.Tensor, weights: torch.Tensor, out: torch.Tensor | None) -> None:
    """Multiply a cubic rFFT using shell indices packed in the FFT's storage order."""
    _launch_1d("octant_product", ft.numel(), torch.view_as_real(ft), index, weights, torch.view_as_real(out), ft.shape[0],
        not ft.is_contiguous())


def blend_level(
    lr: torch.Tensor, lp: torch.Tensor, out: torch.Tensor, wsum: torch.Tensor, left: float, centre: float,
    right: float, first: bool, last: bool,
) -> None:
    """Accumulate one filtered resolution level without storing the hat weights."""
    _launch_1d("blend", lr.numel(), lr, lp, out, wsum, left, centre, right, 1.0 / max(centre - left, 1e-9),
        1.0 / max(right - centre, 1e-9), int(first), int(last), lr.numel(), enable_fp_fusion=False)


def shell_curve(kk: torch.Tensor, curve: torch.Tensor, *, linear: bool) -> torch.Tensor:
    """Expand a radial curve without a volume of int64 gather indices."""
    out = torch.empty_like(kk)
    _launch_1d("shell_curve", kk.numel(),
        kk, curve.contiguous(), len(curve) - 1, out, kk.numel(), linear, enable_fp_fusion=False)
    return out


def gaussian_inplace(ft: torch.Tensor, n: int, scale: float, k2: torch.Tensor | None = None) -> None:
    """Weight a fresh complex64 FFT buffer using the squared frequencies of _kk."""
    if k2 is None:
        k2 = squared_axis(n, ft.device)
    _launch_1d("gaussian", ft.numel(),
        torch.view_as_real(ft), k2, scale, 1.0 / n, ft.numel(), n, not ft.is_contiguous(), enable_fp_fusion=False)


def resize_band(ft: torch.Tensor, n: int) -> torch.Tensor:
    """Crop or zero-pad one complex64 half spectrum. Copy both FP32 lanes as raw bits."""
    m = ft.shape[0]
    out = (ft.new_empty((n // 2 + 1, n, n)).movedim(0, 2) if n > m
           else ft.new_empty((n, n, n // 2 + 1)))
    tile = 32
    grid = (triton_cdiv(n // 2 + 1, tile), triton_cdiv(n, tile), n)
    go = gpu.launch(_K["resize_band"], grid, ft.device)
    go(ft.view(torch.int64), out.view(torch.int64), *ft.stride(), n, m, n > m, tile)
    return out


def gridding_iv(axis: torch.Tensor) -> torch.Tensor:
    """Expand the separable gridding correction directly into inverse variance."""
    n = axis.numel()
    out = axis.new_empty((n, n, n))
    _launch_1d("gridding_iv", out.numel(), axis, out, n, enable_fp_fusion=False)
    return out


def masked_power_inplace(
    band: torch.Tensor, mask: torch.Tensor | None, iv: torch.Tensor | None, norm: float = 1.0,
) -> None:
    """Normalize and square a disposable inverse FFT, optionally applying a mask and inverse variance."""
    _launch_1d("masked_power", band.numel(), band, mask, iv, norm, band.numel(), enable_fp_fusion=False)


def local_gain(
    power: torch.Tensor, noise: float, bias: float, rho: float, k: float, resolution: torch.Tensor | None,
    *, synthesis: tuple[torch.Tensor, torch.Tensor] | None = None, keep_gain: bool = True, scale: float = 1.0,
    power_norm: float = 1.0, band_norm: float = 1.0,
) -> torch.Tensor | None:
    """Update the finest supported band. Synthesis consumes the power scratch
    buffer and adds the weighted band to the running map, without FMA."""
    if synthesis is None:
        band = result = None
        out = torch.empty_like(power)
    else:
        band, result = synthesis
        out = power
    # Use scalar arguments for scale and keep so cropped bands and both
    # halves can share one compiled synthesis kernel.
    keep = synthesis is None or keep_gain
    _launch_1d("local_gain", power.numel(),
        power, power_norm, band_norm, scale, 1.0 / noise, float(bias), float(rho), out, float(k), resolution, band, result,
        keep, power.numel(), enable_fp_fusion=False)
    return out if keep else None


def motion_sum(
    ft: torch.Tensor, shifts: torch.Tensor, weights: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor,
) -> torch.Tensor:
    """Shift each frame in registers and return plain, weighted, even and odd sums."""
    tiles, frames, h, w = ft.shape
    if frames % 8 or shifts.shape != (tiles, frames, 2) or weights.shape != (frames, h, w):
        raise ValueError("Expected full groups of eight frames, one shift and dose weight grid per frame")
    out = ft.new_empty((tiles, 4, h, w))
    grid = (triton_cdiv(h * w, 128), tiles)
    go = gpu.launch(_K["motion_sum"], grid, ft.device)
    go(torch.view_as_real(ft), shifts, weights, ky, kx, torch.view_as_real(out),
       frames, ft.stride(0), ft.stride(1), h, w, _complex_order(ft.device), 128, enable_fp_fusion=False)
    return out


def cut_frames(
    movie: torch.Tensor, centres: torch.Tensor, bi: int, px: torch.Tensor, py: torch.Tensor, out: torch.Tensor,
) -> None:
    """Gather one frame of boxes at a time. Apply both phases while storing its FFT."""
    batch, frames, h, w = out.shape
    _, ny, nx = movie.shape
    dev = movie.device
    fuse_xi = _complex_order(dev)
    boxes = movie.new_empty((batch, bi, bi))
    gather = gpu.launch(_K["cut_frame"], (triton_cdiv(bi * bi, 256), batch), dev)
    store = gpu.launch(_K["cut_phase"], (triton_cdiv(h * w, 256), batch), dev)
    cols, rows, dst = map(torch.view_as_real, (px, py, out))
    with gpu.use(dev):
        for i in range(frames):
            gather(movie, centres, boxes, ny, nx, frames, i, bi, 256)
            ft = torch.fft.rfft2(boxes, norm="forward")
            if not ft.is_contiguous():
                raise ValueError("unexpected rfft2 layout")
            store(torch.view_as_real(ft), cols, rows, dst, frames, i, h, w, bi, fuse_xi, 256, enable_fp_fusion=False)
            del ft


def add_moment(
    mom: torch.Tensor, flat: torch.Tensor, neg: torch.Tensor, weight: torch.Tensor, out: torch.Tensor,
) -> None:
    """Accumulate one complex64 magnification moment into a private spectrum."""
    if not all(t.is_contiguous() for t in (mom, flat, neg, weight, out)):
        raise ValueError("Magnification moment requires contiguous tensors")
    size = flat.numel()
    go = gpu.launch(_K["add_moment"], (triton_cdiv(size, 256), len(mom)), mom.device)
    go(torch.view_as_real(mom), flat, neg, torch.view_as_real(weight), torch.view_as_real(out),
       size, 256, enable_fp_fusion=False)


def polish_sum(x: torch.Tensor, weights: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    """Weighted complex frame sum. The caller supplies whole groups of four frames."""
    b, n, h, w = x.shape
    out = x.new_empty((b, h, w))
    _launch_1d("polish_sum", out.numel(), torch.view_as_real(x), weights, torch.view_as_real(px), torch.view_as_real(py),
        torch.view_as_real(out), out.numel(), n, h, w, _complex_order(x.device), enable_fp_fusion=False, block=128)
    return out


def pack_pixels(x: torch.Tensor, hot: torch.Tensor, prefix: torch.Tensor, count: int, block: int) -> torch.Tensor:
    """Preserve flattened order so torch.mean uses the same reduction tree."""
    out = x.new_empty(count)
    _launch_1d("pack_pixels", x.numel(), x, hot, prefix, out, x.numel(), block=block)
    return out


def defocus_terms(
    phase: torch.Tensor, env: torch.Tensor, radius2: torch.Tensor, offsets: torch.Tensor, q: torch.Tensor,
    r: torch.Tensor, tile: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat CTF correlation terms. Keep Torch's FP32 sum order on contiguous rows."""
    n, f = phase.shape
    width = min(tile, offsets.shape[1])
    num, den = (phase.new_empty((n * width, f)) for _ in range(2))
    go = gpu.launch(_K["defocus_terms"], (n, triton_cdiv(f, BLOCK)), phase.device)
    cross, power = [], []
    for delta in offsets.split(width, 1):
        count = delta.shape[1]
        go(phase, env, radius2, delta.contiguous(), q, r, num, den, f, count, BLOCK,
           enable_fp_fusion=False)
        cross.append(num[:n * count].view(n, count, f).sum(-1))
        power.append(den[:n * count].view(n, count, f).sum(-1))
    return torch.cat(cross, 1), torch.cat(power, 1)


@functools.cache
def _shift_config(device: torch.device | str) -> tuple | None:
    """Return capability and imaginary FMA order, or defer to torch for unknown rounding."""
    # (1+e)(1-e) rounds to 1 in FP32. Only a fused multiply-add retains
    # the residual after subtracting 1. Test both orders once per device.
    arch = gpu.nvidia_arch(device)
    if arch is None:
        return None
    with gpu.use(device):
        if gpu.stream_capturing():
            # Do not synchronize during capture or cache a missing result.
            raise RuntimeError("complex64 probe needs a warmup outside graph capture")
    e = 2.0 ** -13
    x = torch.tensor([complex(1 + e, 1), complex(1 + e, -1), complex(-1, 1 + e)],
                     device=device, dtype=torch.complex64)
    p = torch.tensor([complex(1 - e, 1), complex(1, 1 - e), complex(1 - e, 1)],
                     device=device, dtype=torch.complex64)
    real, first, second = (x * p).tolist()
    if real.real != -e * e:  # The real part requires fma(xr, pr, -xi * pi).
        return None
    residual = [first.imag, second.imag]
    if residual == [-e * e, 0.]:
        return arch[1], False
    if residual == [0., -e * e]:
        return arch[1], True
    return None


def _complex_order(device: torch.device | str) -> bool:
    config = _shift_config(device)
    if config is None:
        # The caller's optional kernel guard retries the eager operation.
        raise RuntimeError("unrecognized complex64 rounding order")
    return config[1]


def complex_power(x: torch.Tensor) -> torch.Tensor:
    """Squared magnitude with separately rounded products, as in view_as_real(x).square().sum(-1)."""
    n = x.numel()
    if (gpu.uses_cuda(x.device) and x.dtype == torch.complex64 and 2**23 <= n < 2**30 and x.is_contiguous()
            and not (x.requires_grad or x.is_conj() or x.is_neg()) and gpu.sm80_or_newer(x.device) and enabled(x)):
        with gpu.optional_kernel("complex power"):
            out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
            go = gpu.launch(_K["complex_power"], (triton_cdiv(n, BLOCK),), x.device)
            go(torch.view_as_real(x), out, n, BLOCK, enable_fp_fusion=False)
            return out
    return x.real.square().add_(x.imag.square())


def score_inputs(
    x: torch.Tensor, phase: torch.Tensor, ctf: torch.Tensor, inv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the particle side of the local score without materializing weighted CTFs or conjugates."""
    n = x.numel()
    if (gpu.uses_cuda(x.device) and 2**23 <= n < 2**30 and x.ndim == 2 and x.shape == phase.shape == ctf.shape
            and inv.shape in (x.shape, x.shape[1:]) and x.dtype == phase.dtype == torch.complex64
            and ctf.dtype == inv.dtype == torch.float32 and gpu.sm80_or_newer(x.device)
            and _raw_inputs(x, phase, ctf, inv) and enabled(x, score=True)):
        with gpu.optional_kernel("local score inputs"):
            order = _complex_order(x.device)
            q, power = torch.empty_like(x), torch.empty_like(ctf)
            go = gpu.launch(_K["score_inputs"], (triton_cdiv(n, BLOCK),), x.device)
            go(torch.view_as_real(x), torch.view_as_real(phase), ctf, inv, torch.view_as_real(q), power,
               n, x.shape[1], inv.ndim == 1, BLOCK, order, enable_fp_fusion=False)
            return q, power
    weight = ctf * inv
    return x.conj() * phase * weight, ctf * weight


def shifted_spectra(q: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor, d: torch.Tensor, ph: float) -> torch.Tensor:
    """(images, frequencies) complex spectra shifted by (images, 2, candidates) displacements."""
    m, f = q.shape
    n = d.size(-1)
    order = _complex_order(q.device)
    out = q.new_empty((m, f, n))
    go = gpu.launch(_K["shifted_spectra"], (triton_cdiv(out.numel(), BLOCK),), q.device)
    go(torch.view_as_real(q), fx, fy, d, torch.view_as_real(out), ph, f, n, out.numel(), BLOCK, order,
       enable_fp_fusion=False)
    return out


def shift_pack(x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor | None:
    """Shift m spectra by each offset, packed as real rows for global search."""
    config = _shift_config(x.device)
    if config is None:
        return None
    capability, fuse_xi = config
    paired = capability == (10, 3) and os.environ.get("CELERIS_GB300_SHIFT_PACK") == "1"
    m, f = x.shape
    out = torch.empty((len(phases) * m, 2 * f), device=x.device, dtype=torch.float32)
    block = 512 if paired else BLOCK
    grid = (len(out), triton_cdiv(f, block))
    go = gpu.launch(_K["shift_pack"], grid, x.device)
    go(torch.view_as_real(x), torch.view_as_real(phases), out, m, f, block, paired, fuse_xi,
       enable_fp_fusion=False)
    return out


def inverse_crop(src: torch.Tensor, dst: torch.Tensor, weights: torch.Tensor, start: int, pre: bool) -> None:
    """Finish a pad-two inverse transform in the destination slab."""
    rows, b, G = src.shape
    if (G != 2*b or not 256 <= b <= 1024 or src.numel() >= 2**30
            or src.dtype != torch.complex64 or dst.shape != (rows, b, b)
            or weights.shape != (b,) or start < 0 or start + rows > b
            or dst.dtype != torch.float32 or weights.dtype != torch.float32
            or not _raw_inputs(src, dst, weights)):
        raise ValueError("invalid inverse crop slab")
    go = gpu.launch(_K["inverse_crop"], (rows * b,), src.device)
    go(torch.view_as_real(src), dst, weights, start, 1.0 / (8*b), b, G, pre,
       1 << (b - 1).bit_length(), enable_fp_fusion=False)


def corrected_slab(src: torch.Tensor, weights: torch.Tensor, out: torch.Tensor, start: int) -> None:
    """Prepare contiguous real input for the padded last-axis transform."""
    rows, b, G = out.shape
    block = 512
    go = gpu.launch(_K["corrected_slab"], (rows * b, triton_cdiv(G, block)), src.device)
    go(src, weights, torch.view_as_real(out), start, b, G, block, enable_fp_fusion=False)


def lowpass(ft: torch.Tensor, weights: torch.Tensor) -> None:
    """Apply the three separable factors in order, with one read and write per component."""
    G = len(weights)
    channels = 2 if ft.stride(0) == 1 else 1
    block = 512
    grid = (2 * G * G // channels, triton_cdiv(G * channels, block))
    go = gpu.launch(_K["lowpass"], grid, ft.device)
    go(ft, weights, G, channels, block, enable_fp_fusion=False)


def filter_slab(ft: torch.Tensor, weights: torch.Tensor, cube: torch.Tensor, start: int, scale: float) -> None:
    """Scale a normalized complex64 FFT slab in place, retaining its central frequencies."""
    _launch_1d("filter_slab", 2 * ft.numel(),
        torch.view_as_real(ft), weights, torch.view_as_real(cube), len(weights), len(cube) // 2,
        start, ft.shape[2], float(scale), enable_fp_fusion=False)


def projection_pack(p: torch.Tensor, *, transpose: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Build both real GEMM operands from one read of a complex projection tile."""
    h, f = p.shape
    rows = torch.empty((2 * f, h) if transpose else (h, 2 * f), device=p.device, dtype=torch.float32)
    power = torch.empty((f, h), device=p.device, dtype=torch.float32)
    tile = 32
    grid = (triton_cdiv(h, tile), triton_cdiv(f, tile))
    go = gpu.launch(_K["projection_pack"], grid, p.device)
    # Match separate FP32 squares and addition in the eager path.
    go(torch.view_as_real(p), rows, power, h, f, tile, transpose, enable_fp_fusion=False)
    return (rows if transpose else rows.T), power


def tilt_cross(
    g: torch.Tensor, d: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, grad: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shifted real correlations or their displacement gradient, reduced in PyTorch."""
    out = kx.new_empty((len(d), kx.numel()))
    dy = None if grad is None else torch.empty_like(out)
    _launch_1d("tilt_cross", out.numel(), torch.view_as_real(g), d, kx, ky, grad, out, dy,
               out.numel(), kx.numel(), g.ndim == 1, block=1024, enable_fp_fusion=False)
    return out.sum(1) if dy is None else torch.stack((out.sum(1), dy.sum(1)), 1)


def orientation_max(cross: torch.Tensor, power: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Profile and reduce a single-shift orientation tile in one pass."""
    rows, width = cross.shape
    scores = cross.new_empty(rows)
    indices = torch.empty(rows, dtype=torch.long, device=cross.device)
    block = 1 << (width - 1).bit_length()
    go = gpu.launch(_K["orientation_max"], (rows,), power.device)
    go(cross, power, scores, indices, width, block, num_warps=8 if block >= 4096 else 4)
    return scores, indices


def read_spectra(
    values: torch.Tensor, scales: torch.Tensor, shells: torch.Tensor, rows: torch.Tensor,
    packed: torch.Tensor, count: int, b: int,
) -> torch.Tensor:
    """Gather a resident int8 store directly into a zero-padded Fourier grid."""
    device = values.device
    out = torch.empty((len(rows), b, b // 2 + 1), device=device, dtype=torch.complex64)
    block = 256
    grid = (len(rows), triton_cdiv(len(packed), block))
    go = gpu.launch(_K["read_spectra"], grid, device)
    # A caller can reuse a pinned index buffer immediately after get returns.
    indices = rows.contiguous().to(device, non_blocking=not rows.is_pinned())
    go(values, scales, shells, indices, packed, torch.view_as_real(out),
       values.size(1), scales.size(1), count, len(packed), block)
    return out


def cubic_samples(vol: torch.Tensor, points: torch.Tensor) -> torch.Tensor | None:
    """Catmull-Rom interpolation for contiguous cubic FP32 maps on NVIDIA."""
    n = vol.shape[0]
    if (vol.shape != (n, n, n) or vol.numel() >= 2**31 or not n or vol.dtype != torch.float32
            or points.shape[-1] != 3 or not 0 < points.numel() < 2**31
            or points.dtype not in (torch.float32, torch.float64) or not _raw_inputs(vol, points)
            or not enabled(vol)):
        return None
    if not gpu.sm80_or_newer(vol.device):
        return None
    out = vol.new_empty(points.shape[:-1])
    _launch_1d("cubic", out.numel(), vol, points, out, out.numel(), n, enable_fp_fusion=False, block=128)
    return out


def half_turn_max(
    real: torch.Tensor, imag: torch.Tensor, power: torch.Tensor, shifts: int,
    *, offsets: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Two shift searches from the same real and imaginary dot products.

    The panel width and particle count change the alignment of the
    imaginary and power slices. Share the kernel across those layouts.
    """
    m, width = power.shape
    if (shifts not in (21, 25) or not m or not width or real.numel() >= 2**31
            or real.shape != (m * shifts, width) or imag.shape != real.shape
            or any(t.dtype != torch.float32 or t.device != power.device or not t.is_contiguous()
                   or t.requires_grad for t in (real, imag, power)) or not enabled(power)):
        raise ValueError("invalid half-turn score panels")
    scores = power.new_empty((m, 2 * width))
    indices = torch.empty_like(scores, dtype=torch.uint8) if offsets else None
    _launch_1d("half_turn", power.numel(), real, imag, power, scores, indices, power.numel(), width, shifts, block=128)
    return scores, indices


def axial_warp(xy: torch.Tensor, values: torch.Tensor, shape: tuple[int, ...], apix: float) -> torch.Tensor:
    """Displace a contiguous grid of XY pairs using four FP64 control points."""
    h, w = shape
    if (xy.dtype != torch.float32 or xy.shape[-1] != 2 or not xy.is_contiguous() or xy.requires_grad
            or not 0 < xy.numel() < 2**31 or values.shape != (4, 2) or values.dtype != torch.float64
            or values.device != xy.device or not values.is_contiguous() or min(h, w) <= 1):
        raise ValueError("unsupported axial warp buffers")
    dst = torch.empty_like(xy)
    n = xy.numel() // 2
    _launch_1d("axial_warp", n, xy, values, dst, n, int(w), int(h), float(apix), enable_fp_fusion=False)
    return dst


def holdout_update(
    img: torch.Tensor, centers: torch.Tensor, offsets: torch.Tensor, dst: torch.Tensor, apix: float,
    subtract: bool,
) -> None:
    """Add or remove one tilt without writing the feature × voxel grid to HBM."""
    h, w = img.shape
    m, n = len(centers), len(offsets)
    if (not 0 < m <= 65535 or min(h, w, n) <= 1 or max(img.numel(), m * n, 2 * n) >= 2**31
            or centers.shape != (m, 2) or offsets.shape != (n, 2) or dst.shape != (m, n)
            or any(t.dtype != torch.float32 or not t.is_contiguous() or t.requires_grad or t.device != dst.device
                   for t in (img, centers, offsets, dst))):
        raise ValueError("unsupported holdout buffers")
    go = gpu.launch(_K["holdout"], (triton_cdiv(n, 256), m), dst.device)
    go(img, centers, offsets, dst, 1. / float(apix), 1. / (w - 1), 1. / (h - 1), w, h, n,
       subtract, 256, enable_fp_fusion=False)


def tomo_spectrum(x: torch.Tensor, projection: torch.Tensor, rc: torch.Tensor, width: int) -> torch.Tensor:
    """Multiply particle spectra by projections directly into the padded DFT input."""
    m, rotations, freqs = projection.shape
    inverse = torch.full((width,), -1, dtype=torch.int32, device=x.device)
    inverse[rc] = torch.arange(freqs, dtype=torch.int32, device=x.device)
    out = projection.new_empty((m * rotations, width))
    _launch_1d("tomo_spectrum", out.numel(), torch.view_as_real(x.contiguous()), torch.view_as_real(projection),
               inverse, torch.view_as_real(out), out.numel(), freqs, rotations, width, _complex_order(x.device),
               enable_fp_fusion=False, enable_reflect_ftz=False)
    return out


def tomo_origins(grid: torch.Tensor, index: torch.Tensor, fraction: torch.Tensor, width: int) -> torch.Tensor:
    """Interpolate a non-wrapping DFT window with the eager FP32 rounding order."""
    rotations, origins = grid.size(1), index.size(1)
    out = grid.new_empty((*grid.shape[:2], origins))
    _launch_1d("tomo_origins", out.numel(), grid, index, fraction, out, out.numel(),
               rotations, origins, width, enable_fp_fusion=False, enable_reflect_ftz=False)
    return out


def class_add_rows(dst: torch.Tensor, rows: torch.Tensor, update: torch.Tensor) -> bool:
    """Add packed denominator rows to unique destinations."""
    if not (dst.ndim == 2 and rows.ndim == 1 and update.shape == (len(rows), dst.size(1))
            and 2**23 <= update.numel() < 2**31 and _raw_inputs(dst, rows, update)
            and dst.dtype == torch.float32 and rows.dtype == torch.long
            and update.dtype in (torch.float16, torch.float32)
            and gpu.sm80_or_newer(dst.device) and enabled(dst)):
        return False
    with gpu.optional_kernel("Class2D denominator accumulation"):
        _launch_1d("class_add_rows", update.numel(), dst, rows, update, dst.size(1), update.numel(), block=512)
        return True
    return False


def class_group_max(groups: torch.Tensor) -> torch.Tensor:
    """Maxima for the Class2D shortlist, preserving group and particle order."""
    rows, width, n, t = groups.shape
    if (width in (5, 10) and t in (5, 7, 9) and groups.dtype == torch.float32
            and groups.is_contiguous() and not groups.is_neg() and not groups.requires_grad
            and 0 < groups.numel() < 2**31 and gpu.sm80_or_newer(groups.device) and enabled(groups)):
        with gpu.optional_kernel("Class2D group maxima"):
            out = groups.new_empty((rows, n))
            _launch_1d("class_group_max", out.numel(), groups, out, n, out.numel(), width, t,
                       16 if t == 9 else 8, block=32)
            return out
    return groups.amax((1, 3))


# Keep 512 partial sums per warp (16 lanes per row for five shifts, 32 otherwise).
CLASS_MARGINAL_BLOCK = {5: 32, 7: 16, 9: 16}


def _class_marginal(ll: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    t, m, n, _ = ll.shape
    out = ll.new_empty((m, n))
    # Round even subnormal expf outputs before adding them to the marginal.
    _launch_1d("class_marginal", m * n, ll, lse, out, m * n, n, t,
               block=CLASS_MARGINAL_BLOCK[t], num_warps=1, enable_fp_fusion=False)
    return out


@functools.lru_cache(None)
def _class_sum_matches(device: torch.device | str, t: int) -> bool:
    """Check the installed CUDA reduction order before changing any scores."""
    scores = torch.arange(t * 513 * t, device=device, dtype=torch.float32).reshape(t, 3, 171, t).sin() * 11
    norm = scores.logsumexp((0, 1, 3))
    weights = (scores - norm[None, None, :, None]).exp()
    sums = _class_marginal(scores, norm)
    return torch.equal(scores, weights) and torch.equal(sums, weights.sum((0, 3)))


def _class_exp_enabled(ll: torch.Tensor, lse: torch.Tensor) -> bool:
    size = ll.numel()
    return (gpu.uses_cuda(ll.device) and 2**22 <= size < 2**31 and ll.dtype == lse.dtype == torch.float32
            and lse.shape == (ll.size(2),) and ll.device == lse.device and ll.is_contiguous() and lse.is_contiguous()
            and not (ll.requires_grad or lse.requires_grad or ll.is_neg() or lse.is_neg())
            and not torch.are_deterministic_algorithms_enabled() and gpu.sm80_or_newer(ll.device) and enabled(ll))


def class_logsumexp(ll: torch.Tensor, peak: torch.Tensor) -> torch.Tensor:
    """Reuse the best pose score and retain torch.logsumexp's sum order."""
    peak = peak.contiguous()
    if _class_exp_enabled(ll, peak):
        with gpu.optional_kernel("Class2D logsumexp"):
            # Like torch.logsumexp, leave infinite maxima unshifted.
            offset = peak.masked_fill(peak.isinf(), 0.)
            weights = torch.empty_like(ll)
            _launch_1d("class_posterior", ll.numel(), ll, offset, weights, ll.numel(), ll.size(2), ll.size(3), block=1024)
            return weights.sum((0, 1, 3)).log_().add_(offset)
    return ll.logsumexp((0, 1, 3))


def class_posterior_(ll: torch.Tensor, lse: torch.Tensor, *, marginal: bool = False) -> torch.Tensor:
    """Normalize in place. Optionally return the sums over both shifts."""
    size = ll.numel()
    normalized = False
    if _class_exp_enabled(ll, lse):
        with gpu.optional_kernel("Class2D posterior"):
            t = ll.size(3)
            if (marginal and ll.size(0) == t and t in CLASS_MARGINAL_BLOCK
                    and not gpu.stream_capturing()
                    and _class_sum_matches(ll.device, t)):
                return _class_marginal(ll, lse)
            _launch_1d("class_posterior", size, ll, lse, ll, size, ll.size(2), t, block=1024)
            normalized = True
    if not normalized:
        ll.sub_(lse[None, None, :, None]).exp_()
    return ll.sum((0, 3)) if marginal else ll


def class_rows(y: torch.Tensor, phase: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    n, b, f = y.shape
    t = phase.size(1)
    g1 = torch.empty((b, n * t, 2 * f), device=y.device, dtype=dtype)
    g2 = torch.empty_like(g1)
    go = gpu.launch(_K["class_rows"], (n * b, triton_cdiv(t * f, BLOCK)), y.device)
    go(torch.view_as_real(y), torch.view_as_real(phase), g1, g2, n, b, f, t, _complex_order(y.device),
       BLOCK, enable_fp_fusion=False)
    return g1, g2


def class_shift(
    phase: torch.Tensor, spectra: torch.Tensor, dst: torch.Tensor, power: torch.Tensor | None = None,
    prior: torch.Tensor | None = None,
) -> None:
    """Write the real shift product or its fixed-scale score, 2 * product - power + prior."""
    # Each column is independent. Four columns per lane keep the phase
    # loads shared without coordinating multiple warps per block.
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
        shifts, block=128, num_warps=1)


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


def shift_chunks(
    rows: torch.Tensor, panel: torch.Tensor, power: torch.Tensor, shifts: int, chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bound the fixed-scale scan workspace while retaining the first winning offset."""
    m, width = power.shape
    if (not 0 < chunk <= shifts <= 256 or rows.shape != (shifts * m, panel.shape[0])
            or panel.shape[1] != width or not power.is_contiguous() or power.numel() >= 2**31
            or any(t.dtype != torch.float32 or t.device != power.device or t.requires_grad
                   for t in (rows, panel, power))):
        raise ValueError("invalid chunked shift inputs")
    scores = torch.empty_like(power)
    indices = torch.empty_like(power, dtype=torch.uint8)
    go = gpu.launch(_K["shift_max"], (triton_cdiv(power.numel(), BLOCK),), power.device)
    for start in range(0, shifts, chunk):
        end = min(shifts, start + chunk)
        cross = torch.mm(rows[start * m:end * m], panel)
        go(cross, power, None, scores, indices, power.numel(), width, 0.5, end - start, start or None, False, BLOCK,
           enable_fp_fusion=False)
        del cross
    return scores, indices


def shift_max(
    cross: torch.Tensor, power: torch.Tensor,
    *, consume_raw_power: bool = False, scaled: bool = True, prior: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Best score and shift per particle and orientation. The scan supplies
    disposable GEMM output before scaling by 1/2. Each lane can replace
    its own power with the winning score and store a byte-sized offset."""
    scores = power if consume_raw_power else torch.empty_like(power)
    compact = consume_raw_power and len(cross) <= 256
    indices = torch.empty_like(power, dtype=torch.uint8 if compact else torch.long)
    _launch_1d("shift_max", power.numel(),
        cross, power, prior, scores, indices, power.numel(), power.shape[1],
        0.5 if consume_raw_power else 1., len(cross), None, scaled,
        enable_fp_fusion=False)
    return scores, indices

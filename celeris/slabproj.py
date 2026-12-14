# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fused GPU kernels (Triton) for TomoAlign's progressive engine: the sum of several tilt images back-projected into
a slab (tomo_align.backproject_one summed over tilts) and a slab's projection through one tilt (tomo_align.reproject),
a block of planes at a time.

The torch paths build, for every tilt and every block of 16 - 32 planes, the sampling coordinates of every voxel as
tensors (u, v, the normalised two-channel grid and its temporaries), a whole slab volume per tilt (nz x h x w, 6 GB
at 5.4 A for a 4096-pixel detector and a 2500 A slab) that is then added into the sum, and the same again for the
reprojection: memory traffic, not arithmetic, set their speed (EMPIAR-13735: 3 - 4.5 min per progressive pass on an
RTX 4500 Ada, 85 % of TomoAlign's time). Here each voxel (back-projection) or output pixel (reprojection) is one
lane: its coordinates come from the tilt's affine map, the tilts are summed in registers, and only the block of
planes being projected is written.

The same numbers as the torch paths: bilinear interpolation with zeros outside (grid_sample, align_corners=True),
the tilts summed in the order given, the planes in order; float32 throughout, the coordinates from float64 affine
coefficients (the torch paths round them a little differently: values agree to ~1e-6 of the slab's range;
tests/test_slabproj.py). Used on CUDA devices with Triton importable (Triton's interpreter on the CPU for the tests);
CELERIS_SLABPROJ=0 runs the torch paths instead, =var the kernels for the plane variance only. Rounding: the image /
volume centre is added voxel by voxel, not rounded into each tilt's constant (that rounding put a coherent -3e-5 to
-7e-5 px offset into every tilt at an 1800-pixel width; now <= 1.3e-5 px, the torch path's own +3e-5 to +7e-5 px).
With the progressive engine's 2D quadratic peak (tomo_engines.PROG_PEAK_2D) the kernels and the torch path give the same
alignments: EMPIAR-13735, 14 series on an RTX 4500 Ada, 12 within 0.009 A, the same engines chosen on all 14, held-out
scores within 0.0009; the exception is a series whose passes do not settle (largest move of the last pass 0.6 / 2.4 px:
6 A apart). TomoAlign took 2,929 s instead of 17,146 s. Any failure to compile or launch turns the kernels off for the
process (a WARNING in the run log) and the torch paths run.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from . import gpu

SLAB_BLOCK = 32                          # planes per block: fixed, so the sums (and the result) do not depend on the
                                         # card's free memory; 32 x 1824^2 float32 = 0.43 GB
_STATE = {"ok": None, "why": ""}
_K = {}


def _interpret() -> bool:
    return os.environ.get("TRITON_INTERPRET", "") == "1"


def enabled(t: torch.Tensor, what: str = "ref") -> bool:
    """Whether the kernels may run on tensor t's device: what = "ref" (the references) or "var" (the plane variance).
    CELERIS_SLABPROJ=0 turns both off, =var leaves only the plane variance on; unset or 1: both on."""
    mode = os.environ.get("CELERIS_SLABPROJ", "1")
    if mode == "0" or (mode == "var" and what != "var"):
        return False
    if not (t.is_cuda or (_interpret() and t.device.type == "cpu")):
        return False
    if _STATE["ok"] is None:
        try:
            import triton  # noqa: F401
            import triton.language  # noqa: F401
            _build()
            _STATE["ok"] = True
        except Exception as e:                       # noqa: BLE001 - no Triton, or a broken install
            _STATE["ok"], _STATE["why"] = False, f"{type(e).__name__}: {e}"
            if not isinstance(e, ImportError):
                gpu.kernel_fallback("slab back-projection / reprojection (slabproj.py)", e)
    return bool(_STATE["ok"])


def disable(e: Exception):
    _STATE["ok"], _STATE["why"] = False, f"{type(e).__name__}: {e}"
    gpu.kernel_fallback("slab back-projection / reprojection (slabproj.py)", e)


def _build():
    if _K:
        return
    import triton
    import triton.language as tl

    @triton.jit
    def _bilinear(base, u, v, h, w, m):
        # base: one plane (h, w) row-major; (u, v) continuous pixel coordinates (x, y); zeros outside (and at NaN)
        m = m & (u == u) & (v == v)
        u = tl.where(m, u, -2.0)
        v = tl.where(m, v, -2.0)
        u = tl.minimum(tl.maximum(u, -2.0), w + 1.0)
        v = tl.minimum(tl.maximum(v, -2.0), h + 1.0)
        x0f = tl.floor(u)
        y0f = tl.floor(v)
        fx = u - x0f
        fy = v - y0f
        x0 = x0f.to(tl.int32)
        y0 = y0f.to(tl.int32)
        x1 = x0 + 1
        y1 = y0 + 1
        okx0 = (x0 >= 0) & (x0 < w)
        okx1 = (x1 >= 0) & (x1 < w)
        oky0 = (y0 >= 0) & (y0 < h)
        oky1 = (y1 >= 0) & (y1 < h)
        r0 = y0.to(tl.int64) * w
        r1 = y1.to(tl.int64) * w
        v00 = tl.load(base + r0 + x0, mask=m & okx0 & oky0, other=0.0)
        v01 = tl.load(base + r0 + x1, mask=m & okx1 & oky0, other=0.0)
        v10 = tl.load(base + r1 + x0, mask=m & okx0 & oky1, other=0.0)
        v11 = tl.load(base + r1 + x1, mask=m & okx1 & oky1, other=0.0)
        gx = 1.0 - fx
        gy = 1.0 - fy
        return v00 * (gx * gy) + v01 * (fx * gy) + v10 * (gx * fy) + v11 * (fx * fy)

    globals()["_bilinear"] = _bilinear               # (the kernels find it among the module's names)

    @triton.jit
    def _bp_kernel(stack, par, idx, out, K, npl, ny, nx, h, w, p0, cz, hw, TY: tl.constexpr, TX: tl.constexpr):
        # one lane per voxel of planes p0 .. p0 + npl - 1 of an (nz, ny, nx) slab (centre plane cz, centre voxel
        # (ny // 2, nx // 2)), a TY x TX tile of one plane per program (neighbouring lanes read neighbouring pixels
        # whatever the tilt axis' direction); out (npl, ny, nx) = sum over j < K of image idx[j] of stack (T, h, w) at
        # u = a0 xc + a1 yc + a2 zc + a3, v = a4 xc + a5 yc + a6 zc + a7 (par (K, 8))
        pid = tl.program_id(0)
        ntx = tl.cdiv(nx, TX)
        per = ntx * tl.cdiv(ny, TY)
        zi = pid // per
        tile = pid % per
        y = (tile // ntx) * TY + tl.arange(0, TY)[:, None]
        x = (tile % ntx) * TX + tl.arange(0, TX)[None, :]
        m = (y < ny) & (x < nx)
        xc = (x - nx // 2).to(tl.float32)
        yc = (y - ny // 2).to(tl.float32)
        zc = (zi + p0 - cz).to(tl.float32)
        cu = (w // 2) * 1.0                         # the image centre added after the small terms, voxel by voxel
        cv = (h // 2) * 1.0                         # (as backproject_one: a constant rounded once biased every tilt)
        acc = tl.zeros([TY, TX], dtype=tl.float32)
        for j in range(K):
            k = tl.load(idx + j).to(tl.int64)
            q = par + j * 8
            u = (tl.load(q + 0) * xc + tl.load(q + 1) * yc + tl.load(q + 2) * zc + tl.load(q + 3)) + cu
            v = (tl.load(q + 4) * xc + tl.load(q + 5) * yc + tl.load(q + 6) * zc + tl.load(q + 7)) + cv
            acc += _bilinear(stack + k * hw, u, v, h, w, m)
        o = zi.to(tl.int64) * ny * nx + y.to(tl.int64) * nx + x
        tl.store(out + o, acc, mask=m)

    @triton.jit
    def _rp_kernel(vol, wz, out, par, npl, ny, nx, h, w, p0, cz, plane, HAS_W: tl.constexpr, TY: tl.constexpr,
                   TX: tl.constexpr):
        # one lane per output pixel (h, w), a TY x TX tile per program: out += sum over the block's planes p of vol[p]
        # at gx = b0 jc + b1 ic + b2 zc + b3, gy = b4 jc + b5 ic + b6 zc + b7 (par (8,)), x wz[p0 + p] with HAS_W
        pid = tl.program_id(0)
        ntx = tl.cdiv(w, TX)
        ii = (pid // ntx) * TY + tl.arange(0, TY)[:, None]
        jj = (pid % ntx) * TX + tl.arange(0, TX)[None, :]
        m = (ii < h) & (jj < w)
        jc = (jj - w // 2).to(tl.float32)
        ic = (ii - h // 2).to(tl.float32)
        gx0 = tl.load(par + 0) * jc + tl.load(par + 1) * ic + tl.load(par + 3)
        gy0 = tl.load(par + 4) * jc + tl.load(par + 5) * ic + tl.load(par + 7)
        cx = (nx // 2) * 1.0
        cy = (ny // 2) * 1.0
        bz = tl.load(par + 2)
        dz = tl.load(par + 6)
        acc = tl.zeros([TY, TX], dtype=tl.float32)
        base = vol
        for p in range(npl):
            zc = (p + p0 - cz).to(tl.float32)
            val = _bilinear(base, (gx0 + bz * zc) + cx, (gy0 + dz * zc) + cy, ny, nx, m)
            if HAS_W:
                val = val * tl.load(wz + p0 + p)
            acc += val
            base += plane
        o = ii.to(tl.int64) * w + jj
        prev = tl.load(out + o, mask=m, other=0.0)
        tl.store(out + o, prev + acc, mask=m)

    _K.update(bp=_bp_kernel, rp=_rp_kernel)


def bp_coeffs(A, shift_a, apix: float, image_shape: tuple) -> np.ndarray:
    """(8,) float64: image pixel (u, v) of the voxel at centred indices (xc, yc, zc) = backproject_one's map,
    u = (a00 xc + a01 yc + a02 zc + s0 / apix) + w // 2 (and v likewise with row 1, h // 2); the kernel adds the
    centre w // 2, h // 2 itself."""
    A = np.asarray(A, np.float64)
    s = np.asarray(shift_a, np.float64)
    h, w = image_shape
    return np.array([A[0, 0], A[0, 1], A[0, 2], s[0] / apix, A[1, 0], A[1, 1], A[1, 2], s[1] / apix])


def rp_coeffs(A, shift_a, apix: float, vol_shape: tuple) -> np.ndarray:
    """(8,) float64: volume (x, y) of output pixel (jc, ic) at plane zc = reproject's map: M^-1 ((jc, ic) apix - s)
    / apix - M^-1 A[:2, 2] zc, M = A[:2, :2]; the kernel adds the centre (nx // 2, ny // 2) itself."""
    A = np.asarray(A, np.float64)
    s = np.asarray(shift_a, np.float64)
    ny, nx = vol_shape
    Mi = np.linalg.inv(A[:2, :2])
    dz = Mi @ A[:2, 2]
    c = -(Mi @ s) / apix
    return np.array([Mi[0, 0], Mi[0, 1], -dz[0], c[0], Mi[1, 0], Mi[1, 1], -dz[1], c[1]])


TILE = (16, 16)                          # (rows, columns) of a program's tile


def _launch(name, planes, rows, cols, dev, *args, **kw):
    import triton
    ty, tx = TILE
    n = int(planes) * triton.cdiv(int(rows), ty) * triton.cdiv(int(cols), tx)
    gpu.launch(_K[name], (n,), dev)(*args, TY=ty, TX=tx, **kw)


def _bp_args(stack, idx, A, shifts, apix):
    h, w = stack.shape[1:]
    idx = [int(k) for k in idx]
    co = np.stack([bp_coeffs(A[k], shifts[k], apix, (h, w)) for k in idx]) if idx else np.zeros((1, 8))
    both = np.concatenate([co.astype(np.float32).reshape(-1),
                           np.asarray(idx or [0], np.int32).view(np.float32)])      # one copy to the device
    t = torch.as_tensor(both, device=stack.device)
    return t[:co.size], t[co.size:].view(torch.int32), len(idx)


def backproject_block(stack: torch.Tensor, idx, A, shifts, apix: float, nz: int, p0: int, npl: int,
                      vol_shape: tuple | None = None, out: torch.Tensor | None = None, args=None) -> torch.Tensor:
    """Planes p0 .. p0 + npl - 1 of sum_k backproject_one(stack[k], apix, A[k], shifts[k], (nz, ny, nx)), k in idx (in
    that order): (npl, ny, nx). stack (T, h, w) float32 contiguous; vol_shape (ny, nx), default the images'. args:
    _bp_args of the same (a caller doing many blocks)."""
    T, h, w = stack.shape
    ny, nx = vol_shape or (h, w)
    dev = stack.device
    par, it, K = args if args is not None else _bp_args(stack, idx, A, shifts, apix)
    if out is None:
        out = torch.empty((npl, ny, nx), device=dev, dtype=torch.float32)
    _launch("bp", npl, ny, nx, dev, stack, par, it, out, K, int(npl), int(ny), int(nx), int(h), int(w),
            int(p0), int(nz // 2), int(h * w))
    return out


def reproject_block(vol: torch.Tensor, A, shift_a, apix: float, nz: int, p0: int, out: torch.Tensor,
                    z_weight: torch.Tensor | None = None, par: torch.Tensor | None = None) -> torch.Tensor:
    """out (h, w) += the planes of vol (npl, ny, nx) = planes p0 .. p0 + npl - 1 of an nz-plane slab, projected
    through A / shift_a as tomo_align.reproject does, BEFORE its division by |A[2, 2]| (the caller divides once).
    par: rp_coeffs of the same on the device (a caller doing many blocks)."""
    npl, ny, nx = vol.shape
    h, w = out.shape
    dev = vol.device
    if par is None:
        par = torch.as_tensor(rp_coeffs(A, shift_a, apix, (ny, nx)).astype(np.float32), device=dev)
    wz = z_weight if z_weight is not None else par
    _launch("rp", 1, h, w, dev, vol, wz, out, par, int(npl), int(ny), int(nx), int(h), int(w), int(p0), int(nz // 2),
            int(ny * nx), HAS_W=z_weight is not None)
    return out


def reference(stack: torch.Tensor, idx, A, shifts, apix: float, nz: int, t: int, block: int = SLAB_BLOCK):
    """tomo_align.reproject(sum_k backproject_one(stack[k], ..., (nz, h, w)), apix, A[t], shifts[t], (h, w)) for k in
    idx, the slab a block of planes at a time; None when the kernels cannot run (the caller's torch path then)."""
    if not enabled(stack):
        return None
    try:
        T, h, w = stack.shape
        r = torch.zeros((h, w), device=stack.device, dtype=torch.float32)
        buf = torch.empty((min(block, nz), h, w), device=stack.device, dtype=torch.float32)
        args = _bp_args(stack, idx, A, shifts, apix)
        rp = torch.as_tensor(rp_coeffs(A[t], shifts[t], apix, (h, w)).astype(np.float32), device=stack.device)
        for p0 in range(0, int(nz), block):
            n = min(block, int(nz) - p0)
            vol = backproject_block(stack, idx, A, shifts, apix, nz, p0, n, out=buf[:n], args=args)
            reproject_block(vol, A[t], shifts[t], apix, nz, p0, r, par=rp)
        del buf
        return r / max(abs(float(np.asarray(A[t], np.float64)[2, 2])), 1e-3)
    except Exception as e:                           # noqa: BLE001
        disable(e)
        return None


def plane_variance(stack: torch.Tensor, idx, A, shifts, apix: float, nz: int, block: int = SLAB_BLOCK):
    """Per-plane variance (nz,) of sum_k backproject_one(stack[k], ..., (nz, h, w)), k in idx; None when the kernels
    cannot run."""
    if not enabled(stack, "var"):
        return None
    try:
        T, h, w = stack.shape
        buf = torch.empty((min(block, nz), h, w), device=stack.device, dtype=torch.float32)
        args = _bp_args(stack, idx, A, shifts, apix)
        out = []
        for p0 in range(0, int(nz), block):
            n = min(block, int(nz) - p0)
            vol = backproject_block(stack, idx, A, shifts, apix, nz, p0, n, out=buf[:n], args=args)
            out.append(vol.reshape(n, -1).var(1))
        del buf
        return torch.cat(out)
    except Exception as e:                           # noqa: BLE001
        disable(e)
        return None

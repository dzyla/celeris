# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fast 3D template matching in tomograms: the engine of TomoPick's template mode.

The score is the same fast local normalised cross-correlation (FLCF, Roseman 2003) as tomo_pick.match: per voxel the
correlation of a rotated template - zero-mean, unit variance under a soft spherical mask, given the tomogram's
transfer function (missing wedge, CTF x dose) after the rotation - with the band-passed tomogram, divided by the
tomogram's local spread under the mask. What changes is how it is computed.

Exhaustive search (`exhaustive`), per batch of rotations:
  - the tomogram is placed at an offset of half a template box in a zero-padded grid of 2-3-5-7-smooth sizes (at
    least n + b - 1 per axis: no wrapped correlation), transformed once, and kept as the conjugate of its spectrum;
  - each template (cut to the mask's support, `support`) is transformed onto that grid by a pruned transform - along
    x for its b x b rows only, along y for its b planes only, along z as one complex matrix product with the Nz x b
    DFT matrix - instead of a transform of the zero-padded volume;
  - spectrum x conj(tomogram spectrum) (Triton), one inverse transform: the correlation reversed (index -c holds
    centre c);
  - one fused pass (`_reduce_kernel`, Triton) reads the batch of maps once and merges, per voxel of the tomogram,
    the score (map x 1 / (N sigma_local), zero outside the tomogram) into the running maximum and its rotation, the
    running per-voxel sum and sum of squares over rotations (optional) and per-block partial sums for the global
    mean and sigma over every rotation and voxel (pytom-match-pick's statistic, Chaillet et al. 2025).
  tomo_pick.match did a zero-padded forward transform, an inverse transform and five full-volume torch passes per
  rotation.

Cascade (`cascade`), coarse to fine as tm2d's cascade: (1) a sieve - the exhaustive search on the tomogram binned to
`sieve_apix` with a coarser rotation grid; (2) sites - local maxima of the sieve's score map above a low cut; (3) local
refinement of every site at the full voxel size: rotations on a cube of rotation vectors (spacing = the final
angular step, within `local_deg` of the sieve's best rotation), positions within a few voxels, scored by the same FLCF
on a small box around the site (batched FFTs); (4) the threshold from the statistic of the full-resolution exhaustive
search it stands in for: mean and sigma of the score over every voxel for a random sample of rotations of the fine
grid (`sample_stats`), N = voxels x the fine grid's rotation count (a cube of rotation-vector spacing d has the
density of a uniform grid of 8 pi^2 / d^3 rotations).

Coordinates: score maps are (nz, ny, nx) on the tomogram's voxels; rotations M (3, 3) act on (x, y, z) as in
tomo_pick.rotate (the template rotated by M: out(X) = t(M^T X)).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import gpu
from .multigpu import unit_progress

# bytes per voxel of the padded grid that one rotation in a batch holds: the template's spectrum (complex, N / 2
# values: 4 N), the correlation map (4 N) and cuFFT's work area for the inverse transform (~4 N), plus the pruned
# forward transform's last stage (~4 N, freed before the inverse)
BYTES_PER_ROT = 16
MAX_BATCH = 8          # larger batches made the inverse transform slower per map (RTX PRO 6000: 4 / 16 / 32: 11.0 /
                       # 11.5 / 15.5 ms per rotation)


def smooth_size(n: int) -> int:
    """The smallest even 2^a 3^b 5^c 7^d size >= n."""
    m = int(math.ceil(n))
    m += m % 2
    while True:
        r = m
        for p in (2, 3, 5, 7):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 2


def grid_shape(shape, b: int) -> tuple:
    """Padded grid for a tomogram of `shape` and a template of box b: smooth sizes >= n + b - 1 per axis."""
    return tuple(smooth_size(n + b - 1) for n in shape)


# ------------------------------------------------------------------------------------------------ rotations
def rotvec_matrix(w: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (n, 3, 3) of rotation vectors (n, 3) (rad; Rodrigues)."""
    w = w.double()
    th = w.norm(dim=1).clamp_min(1e-12)
    k = w / th[:, None]
    K = torch.zeros((len(w), 3, 3), dtype=torch.float64)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - K.transpose(1, 2)
    s, c = th.sin()[:, None, None], th.cos()[:, None, None]
    return torch.eye(3, dtype=torch.float64)[None] + s * K + (1 - c) * (K @ K)


def local_grid(step_deg: float, radius_deg: float) -> torch.Tensor:
    """Small rotations (K, 3, 3) on a cube of rotation vectors of spacing step_deg within radius_deg (the identity
    first): the density of a uniform SO(3) grid of 8 pi^2 / step^3 rotations."""
    n = int(math.floor(radius_deg / step_deg + 1e-9))
    a = torch.arange(-n, n + 1, dtype=torch.float64) * math.radians(step_deg)
    w = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
    w = w[w.norm(dim=1) <= math.radians(radius_deg) + 1e-9]
    w = w[torch.argsort(w.norm(dim=1), stable=True)]
    return rotvec_matrix(w)


def so3_count(step_deg: float) -> float:
    """Rotations of a uniform SO(3) grid of this step: 8 pi^2 / step^3 (step in rad)."""
    return 8 * math.pi ** 2 / math.radians(step_deg) ** 3


# ------------------------------------------------------------------------------------------------ templates
_ROT = None


def _rotate_kernel():
    """Triton kernel: trilinear rotation of one b^3 volume by many matrices, the sampling coordinates computed per
    voxel (tomo_pick.rotate's grid_sample builds a (R, b^3, 3) coordinate tensor first: 5.7 of the local refinement's
    15 us per template, RTX PRO 4000, b 24)."""
    global _ROT
    if _ROT is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def kern(vol, M, out, b, c, n, BLOCK: tl.constexpr):
                r = tl.program_id(1)
                p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = p < n
                X = (p % b - c).to(tl.float32)
                Y = ((p // b) % b - c).to(tl.float32)
                Z = (p // (b * b) - c).to(tl.float32)
                mp = M + r * 9
                m00 = tl.load(mp)
                m01 = tl.load(mp + 1)
                m02 = tl.load(mp + 2)
                m10 = tl.load(mp + 3)
                m11 = tl.load(mp + 4)
                m12 = tl.load(mp + 5)
                m20 = tl.load(mp + 6)
                m21 = tl.load(mp + 7)
                m22 = tl.load(mp + 8)
                sx = m00 * X + m10 * Y + m20 * Z + c
                sy = m01 * X + m11 * Y + m21 * Z + c
                sz = m02 * X + m12 * Y + m22 * Z + c
                x0f = tl.floor(sx)
                y0f = tl.floor(sy)
                z0f = tl.floor(sz)
                fx = sx - x0f
                fy = sy - y0f
                fz = sz - z0f
                x0 = x0f.to(tl.int32)
                y0 = y0f.to(tl.int32)
                z0 = z0f.to(tl.int32)
                acc = tl.zeros([BLOCK], dtype=tl.float32)
                for dz in range(2):
                    zz = z0 + dz
                    wz = fz if dz == 1 else 1.0 - fz
                    for dy in range(2):
                        yy = y0 + dy
                        wy = fy if dy == 1 else 1.0 - fy
                        for dx in range(2):
                            xx = x0 + dx
                            wx = fx if dx == 1 else 1.0 - fx
                            ok = m & (xx >= 0) & (xx < b) & (yy >= 0) & (yy < b) & (zz >= 0) & (zz < b)
                            v = tl.load(vol + (zz * b + yy) * b + xx, mask=ok, other=0.0)
                            acc += v * (wx * wy * wz)
                tl.store(out + r.to(tl.int64) * n + p, acc, mask=m)
            _ROT = kern
        except Exception:                                          # noqa: BLE001
            _ROT = False
    return _ROT or None


def rotate(vol: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """tomo_pick.rotate (out_r(X) = vol(M_r^T X), trilinear, zero outside; (R, b, b, b)), by a Triton kernel on a GPU."""
    global _ROT
    from .tomo_pick import rotate as rotate_torch
    M = M.float().to(vol.device).contiguous()
    kern = _rotate_kernel() if gpu.is_gpu(vol.device) and _triton_ok() else None
    if kern is not None:
        try:
            b = vol.shape[-1]
            n = b ** 3
            out = torch.empty((len(M), b, b, b), device=vol.device)
            gpu.launch(kern, ((n + 255) // 256, len(M)), out.device)(vol.float().contiguous(), M, out, b, b // 2, n,
                                                                      BLOCK=256)
            return out
        except Exception as e:                                     # noqa: BLE001 - torch below
            gpu.kernel_fallback("template rotation (tomo_tm)", e)
            _ROT = False
    return rotate_torch(vol, M)


def support(mask: torch.Tensor) -> slice:
    """The central part of a b^3 box (centre b // 2) holding every non-zero voxel of the mask: a templates' values
    are zero outside it, so correlations need only that box (HIV CA: a 200 Å mask in a 48-voxel box at 10 Å)."""
    b = mask.shape[-1]
    half = 0
    for ax in range(3):                                            # the largest extent on any axis
        nz = torch.nonzero(mask.abs().amax(dim=tuple(d for d in range(3) if d != ax)) > 0).reshape(-1)
        if not len(nz):
            return slice(0, b)
        half = max(half, b // 2 - int(nz.min()), int(nz.max()) - b // 2)
    if 2 * half + 1 >= b:
        return slice(0, b)
    return slice(b // 2 - half, b // 2 + half + 1)


def make_templates(base: torch.Tensor, mask: torch.Tensor, M: torch.Tensor, transfer: torch.Tensor | None):
    """Templates: base (b^3, band-passed) rotated by M (B, 3, 3), times the transfer function (rfftn grid of b^3) if
    given, zero-mean and unit variance under the mask, zero outside it (tomo_pick.normalise_in_mask), cut to the
    mask's support (B, c, c, c), centre c // 2."""
    from .tomo_pick import normalise_in_mask
    b = base.shape[-1]
    t = rotate(base, M)
    if transfer is not None:
        t = torch.fft.irfftn(torch.fft.rfftn(t, dim=(-3, -2, -1)) * transfer, s=(b, b, b), dim=(-3, -2, -1))
    sl = support(mask)
    return normalise_in_mask(t, mask)[:, sl, sl, sl].contiguous()


def pruned_rfftn(t: torch.Tensor, shape) -> torch.Tensor:
    """rfftn of t (B, b, b, b) zero-padded to `shape` (placed at the origin), transformed axis by axis on the non-zero
    part only: x for the b^2 rows, y for the b planes, then z."""
    Nz, Ny, Nx = shape
    X = torch.fft.rfft(t, n=Nx, dim=-1)
    X = torch.fft.fft(X, n=Ny, dim=-2)
    return torch.fft.fft(X, n=Nz, dim=-3)


_CMUL = None


def _cmul_kernel():
    """Triton kernel: X[b] *= S for every b of a batch of complex grids (S read once per element, not B times)."""
    global _CMUL
    if _CMUL is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def kern(x, s, n, B, BLOCK: tl.constexpr):
                p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)   # (int64: grids of > 2^30)
                m = p < n
                sr = tl.load(s + 2 * p, mask=m)
                si = tl.load(s + 2 * p + 1, mask=m)
                ptr = x + 2 * p
                step = n.to(tl.int64) * 2
                for _ in range(B):
                    xr = tl.load(ptr, mask=m)
                    xi = tl.load(ptr + 1, mask=m)
                    tl.store(ptr, xr * sr - xi * si, mask=m)
                    tl.store(ptr + 1, xr * si + xi * sr, mask=m)
                    ptr += step
            _CMUL = kern
        except Exception:                                          # noqa: BLE001
            _CMUL = False
    return _CMUL or None


_EZ: dict = {}


def spectrum_times(t: torch.Tensor, prep: "Prepared") -> torch.Tensor:
    """The templates' spectra on the padded grid times the tomogram's conjugate spectrum (B, Nz, Ny, Nx // 2 + 1):
    the pruned transform's x and y stages, the z stage as one complex matrix product with the (Nz, b) DFT matrix
    (cuBLAS; the zero-padded FFT along z took 2.4 vs 0.8 ms per rotation on the 360 x 672 x 672 grid of TS_027 at
    20 Å, RTX PRO 6000; relative error 4e-7), then the product (Triton: 1.0 vs 1.3 ms)."""
    global _CMUL
    Nz, Ny, Nx = prep.shape
    B, b = t.shape[0], t.shape[-3]
    Nxh = Nx // 2 + 1
    Y = torch.fft.fft(torch.fft.rfft(t, n=Nx, dim=-1), n=Ny, dim=-2)          # (B, b, Ny, Nxh)
    if not gpu.is_gpu(t.device):
        X = torch.fft.fft(Y, n=Nz, dim=-3)
        X.mul_(prep.cspec)
        return X
    key = (str(t.device), Nz, b)
    E = _EZ.get(key)
    if E is None:
        kz = torch.arange(Nz, dtype=torch.float64)[:, None]
        z = torch.arange(b, dtype=torch.float64)[None, :]
        E = torch.exp(-2j * math.pi * (kz * z % Nz) / Nz).to(torch.complex64).to(t.device)
        if len(_EZ) > 16:                                  # (one per device and grid; several GPUs share the dict)
            _EZ.clear()
        _EZ[key] = E
    X = torch.matmul(E, Y.reshape(B, b, Ny * Nxh)).reshape(B, Nz, Ny, Nxh)
    del Y
    kern = _cmul_kernel() if _triton_ok() else None
    if kern is not None:
        try:
            n = Nz * Ny * Nxh
            gpu.launch(kern, ((n + 1023) // 1024,), X.device)(torch.view_as_real(X), torch.view_as_real(prep.cspec), n, B,
                                                              BLOCK=1024)
            return X
        except Exception as e:                                     # noqa: BLE001 - torch below
            gpu.kernel_fallback("the spectrum product (tomo_tm)", e)
            _CMUL = False
    X.mul_(prep.cspec)
    return X


# ------------------------------------------------------------------------------------------------ the tomogram side
@dataclass
class Prepared:
    """A tomogram (or a piece of one along x) ready for matching: conj of the spectrum of the padded band-passed data,
    the per-voxel score scale 1 / (N_mask sigma_local) (0 where the mask is less than min_cover inside the tomogram),
    the grid; output voxels are (nz, ny, nxp) - the piece's own x range."""
    cspec: torch.Tensor
    inv: torch.Tensor
    shape: tuple                  # padded grid (Nz, Ny, Nx)
    out: tuple                    # (nz, ny, nxp)
    b: int
    std: torch.Tensor | None = None


def _place(v: torch.Tensor, shape, h: int, x0: int, x1: int, fill: bool = False) -> torch.Tensor:
    """The grid of `shape` for the output voxels x0 .. x1: grid index (g_z, g_y, g_x) holds v at (g_z - h, g_y - h,
    x0 + g_x - h) (zeros outside v), so that a template at the grid's origin (centre h) correlates at grid index g
    with the tomogram centred at output voxel g. fill: the indicator of the inside instead of v."""
    nz, ny, nx = v.shape
    b1 = shape[2] - (x1 - x0)                                       # >= b - 1
    out = v.new_zeros(shape)
    a, c = max(0, x0 - h), min(nx, x1 + b1 - h)
    if c > a:
        if fill:
            out[h:h + nz, h:h + ny, a - x0 + h:c - x0 + h] = 1
        else:
            out[h:h + nz, h:h + ny, a - x0 + h:c - x0 + h] = v[:, :, a:c]
    return out


def prepare(v: torch.Tensor, mask: torch.Tensor, x0: int = 0, x1: int | None = None, min_cover: float = 0.6,
            floor: float | None = None, keep_std: bool = False) -> Prepared:
    """v (nz, ny, nx): the band-passed tomogram (on the matching device). The piece of output voxels x0 .. x1 (all:
    None) with b - 1 voxels of neighbouring data (zeros outside the tomogram). floor: the local spread's floor (default
    0.1 x the median spread of this piece, tomo_pick.match's rule from the whole tomogram)."""
    nz, ny, nx = v.shape
    x1 = nx if x1 is None else x1
    sl = support(mask)
    mask = mask[sl, sl, sl]
    b = mask.shape[-1]
    h = b // 2
    shape = grid_shape((nz, ny, x1 - x0), b)
    n_w = float(mask.sum())
    n_2 = float((mask * mask).sum())
    out = (nz, ny, x1 - x0)
    vp = _place(v, shape, h, x0, x1)
    spec = torch.fft.rfftn(vp)
    mf = pruned_rfftn(mask[None].float(), shape)[0].conj()
    sl = (slice(0, nz), slice(0, ny), slice(0, x1 - x0))
    mean = torch.fft.irfftn(spec * mf, s=shape)[sl] / n_w
    vp.square_()
    var = torch.fft.irfftn(torch.fft.rfftn(vp) * mf, s=shape)[sl] / n_w
    var -= mean * mean
    del mean
    std = var.clamp_min_(1e-12).sqrt_()
    del var
    vp = _place(v, shape, h, x0, x1, fill=True)                    # the inside of the tomogram: the mask's cover
    cover = torch.fft.irfftn(torch.fft.rfftn(vp) * mf, s=shape)[sl] / n_w
    del vp, mf
    if floor is None:
        floor = 0.1 * float(std[::2, ::2, ::2].median())
    inv = 1.0 / (n_2 * std.clamp_min(floor))
    inv = torch.where(cover >= min_cover, inv, torch.zeros_like(inv)).contiguous()
    del cover
    return Prepared(gpu.conj_(spec).contiguous(), inv, shape, out, b, std if keep_std else None)


def _cropped(mask: torch.Tensor) -> int:
    sl = support(mask)
    return sl.stop - sl.start


def spread_floor(v: torch.Tensor, mask: torch.Tensor) -> float:
    """0.1 x the median local spread of the whole tomogram (every other voxel), as tomo_pick.match; in pieces along x
    when the GPU budget needs them."""
    samples = []
    for x0, x1 in pieces(v.shape, _cropped(mask), v.device, 1):
        p = prepare(v, mask, x0, x1, floor=1e-30, keep_std=True)
        samples.append(p.std[::2, ::2, x0 % 2::2].reshape(-1).cpu())
        del p
    return 0.1 * float(torch.cat(samples).median())


# ------------------------------------------------------------------------------------------------ the fused reduction
_RED = None


def _triton_ok() -> bool:
    from .tm2d_search import _TRITON
    return bool(_TRITON) and os.environ.get("CELERIS_TOMO_TM_TRITON", "1") != "0"


def _reduce_kernel():
    """Triton kernel: per output voxel (z, y, x) of a batch of reversed correlation maps (B, Nz, Ny, Nx; centre c at
    index -c mod N), score = map x inv; running max / argmax, optional per-voxel sum and sum of squares, per-block
    partial sums of score and score^2 (global statistics) - one read of the maps."""
    global _RED
    if _RED is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def kern(cc, inv, best, arg, s1, s2, p1, p2, B, NN, NZ, NY, NX, ny, nx, n, off,
                     VOX: tl.constexpr, BLOCK: tl.constexpr):
                pid = tl.program_id(0)
                p = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)   # (int64: pieces of > 2^31 voxels)
                m = p < n
                x = p % nx
                t = p // nx
                y = t % ny
                z = t // ny
                zz = tl.where(z == 0, 0, NZ - z)
                yy = tl.where(y == 0, 0, NY - y)
                xx = tl.where(x == 0, 0, NX - x)
                src = (zz * NY + yy) * NX + xx
                w = tl.load(inv + p, mask=m, other=0.0)
                cur = tl.load(best + p, mask=m, other=0.0)
                k = tl.load(arg + p, mask=m, other=0)
                a1 = tl.zeros([BLOCK], dtype=tl.float32)
                a2 = tl.zeros([BLOCK], dtype=tl.float32)
                ptr = cc + src
                for j in range(B):
                    v = tl.load(ptr, mask=m, other=0.0) * w
                    up = v > cur
                    cur = tl.where(up, v, cur)
                    k = tl.where(up, off + j, k)
                    a1 += v
                    a2 += v * v
                    ptr += NN
                tl.store(best + p, cur, mask=m)
                tl.store(arg + p, k, mask=m)
                if VOX:
                    tl.store(s1 + p, tl.load(s1 + p, mask=m, other=0.0) + a1, mask=m)
                    tl.store(s2 + p, tl.load(s2 + p, mask=m, other=0.0) + a2, mask=m)
                tl.store(p1 + pid, tl.sum(a1, axis=0))
                tl.store(p2 + pid, tl.sum(a2, axis=0))
            _RED = kern
        except Exception:                                          # noqa: BLE001
            _RED = False
    return _RED or None


BLOCK = 1024


def reduce_batch(cc: torch.Tensor, prep: Prepared, best, arg, off: int, s1=None, s2=None) -> tuple:
    """Merge a batch of reversed correlation maps cc (B, Nz, Ny, Nx) into best / arg (and s1 / s2 per voxel) in
    place; returns (sum, sum of squares) of the batch's scores over the valid voxels (float, float)."""
    nz, ny, nx = prep.out
    n = nz * ny * nx
    B = cc.shape[0]
    kern = _reduce_kernel() if gpu.is_gpu(cc.device) and _triton_ok() and cc.is_contiguous() else None
    if kern is not None:
        nb = (n + BLOCK - 1) // BLOCK
        p1 = torch.empty(nb, device=cc.device)
        p2 = torch.empty(nb, device=cc.device)
        vox = s1 is not None
        Nz, Ny, Nx = prep.shape
        gpu.launch(kern, (nb,), cc.device)(cc, prep.inv, best, arg, s1 if vox else best, s2 if vox else best, p1, p2, B,
                                           Nz * Ny * Nx, Nz, Ny, Nx, ny, nx, n, int(off), VOX=vox, BLOCK=BLOCK)
        return float(p1.double().sum()), float(p2.double().sum())
    # torch: the centre c at index -c mod N (flip + roll by one)
    sel = cc.flip((-3, -2, -1)).roll((1, 1, 1), (-3, -2, -1))[:, :nz, :ny, :nx] * prep.inv
    bm, bi = sel.max(0)
    up = bm > best
    best.copy_(torch.where(up, bm, best))
    arg.copy_(torch.where(up, (bi + off).to(arg.dtype), arg))
    if s1 is not None:
        s1 += sel.sum(0)
        s2 += sel.square().sum(0)
    return float(sel.sum(dtype=gpu.wide(sel))), float(sel.square().sum(dtype=gpu.wide(sel)))


def free_bytes(dev) -> int:
    """engine.gpu_free plus what torch's allocator holds cached but unused (blocks this process freed: mem_get_info
    counts them as used, and a 24 GB card planned TS_026's sieve in 86 pieces after the raw tomogram left)."""
    from .engine import gpu_free
    return int(gpu_free(dev) + max(0, gpu.memory_reserved(dev) - gpu.memory_allocated(dev)))


def batch_size(prep: Prepared, dev, budget: int | None = None) -> int:
    if not gpu.is_gpu(dev):
        return 2
    N = float(np.prod(prep.shape))
    free = budget if budget is not None else free_bytes(dev)
    return int(max(1, min(MAX_BATCH, 0.8 * free // (BYTES_PER_ROT * N))))


# ------------------------------------------------------------------------------------------------ exhaustive search
@dataclass
class Result:
    """Per voxel: best score (-1 outside the scored region), its rotation index; per-voxel mean / sd over rotations
    (if asked); the global mean and sigma over every rotation x valid voxel, the counts, seconds."""
    best: torch.Tensor
    arg: torch.Tensor
    mean: float = 0.0
    sigma: float = 0.0
    voxels: int = 0
    rotations: int = 0
    vox_mean: torch.Tensor | None = None
    vox_sd: torch.Tensor | None = None
    seconds: float = 0.0
    info: dict = field(default_factory=dict)


def pieces(shape, b: int, dev, rot_batch: int = 4, budget: int | None = None) -> list:
    """x ranges (x0, x1): the fewest pieces whose preparation and a batch of rot_batch rotations fit the budget (each
    piece repeats b - 1 voxels of its neighbours: TS_026 at 16.9 Å on 24 GB, planned for batches of 4, ran in 24
    pieces of 32 + 29 voxels)."""
    nz, ny, nx = shape
    if not gpu.is_gpu(dev):
        return [(0, nx)]
    free = budget if budget is not None else free_bytes(dev)
    # prepare: ~ 5 complex / real grids at once; the search: the conj spectrum (4 N) + inv (4 n) + best / arg / sums
    per_n = BYTES_PER_ROT * rot_batch + 4 + 24
    k = 1
    while k < nx:
        w = int(math.ceil(nx / k))
        N = float(np.prod(grid_shape((nz, ny, w), b)))
        if per_n * N <= 0.85 * free:
            break
        k += 1
    w = int(math.ceil(nx / k))
    return [(x0, min(nx, x0 + w)) for x0 in range(0, nx, w)]


def exhaustive(v: torch.Tensor, base: torch.Tensor, mask: torch.Tensor, M, transfer=None, per_voxel: bool = False,
               min_cover: float = 0.6, log=None, batch: int = 0, floor: float | None = None,
               progress=None, n_pieces: int = 0) -> Result:
    """Every rotation M (R, 3, 3) of the band-passed template base (b^3) against the band-passed tomogram v (nz, ny,
    nx) on its device: Result. floor: the local spread's floor (None: spread_floor of the whole tomogram); n_pieces > 0:
    that many pieces along x (else as the GPU budget needs)."""
    dev = v.device
    t0 = time.perf_counter()
    M = torch.as_tensor(np.asarray(M), dtype=torch.float32)
    R = len(M)
    b = _cropped(mask)
    if floor is None:
        floor = spread_floor(v, mask)
    nz, ny, nx = v.shape
    best = torch.full((nz, ny, nx), -3.0e38, device=dev)
    arg = torch.zeros((nz, ny, nx), dtype=torch.int32, device=dev)
    S1 = torch.zeros_like(best) if per_voxel else None
    S2 = torch.zeros_like(best) if per_voxel else None
    valid = torch.zeros((nz, ny, nx), dtype=torch.bool, device=dev)
    tot1 = tot2 = 0.0
    if n_pieces > 0:                                               # (tests: a given number of pieces along x)
        w = int(math.ceil(nx / n_pieces))
        spans = [(x0, min(nx, x0 + w)) for x0 in range(0, nx, w)]
    else:
        spans = pieces(v.shape, b, dev, max(1, batch or 1))
    if log and len(spans) > 1:
        log(f"[tomo tm] {len(spans)} pieces along x ({spans[0][1] - spans[0][0]} voxels each) within the GPU budget")
    last = time.perf_counter()
    for pi, (x0, x1) in enumerate(spans):
        prep = prepare(v, mask, x0, x1, min_cover, floor)
        sl = (slice(None), slice(None), slice(x0, x1))
        bp = best[sl].contiguous()
        ap = arg[sl].contiguous()
        s1 = S1[sl].contiguous() if per_voxel else None
        s2 = S2[sl].contiguous() if per_voxel else None
        valid[sl] = prep.inv > 0
        B = batch or batch_size(prep, dev)
        if not batch and gpu.is_gpu(dev):                          # the templates are made on the full box first
            B = int(max(1, min(B, 0.2 * free_bytes(dev) // (base.shape[-1] ** 3 * 4 * 6))))
        for i0 in range(0, R, B):
            Mi = M[i0:i0 + B]
            t = make_templates(base, mask, Mi, transfer)
            X = spectrum_times(t, prep)
            del t
            cc = torch.fft.irfftn(X, s=prep.shape, dim=(-3, -2, -1))
            del X
            a, q = reduce_batch(cc, prep, bp, ap, i0, s1, s2)
            del cc
            tot1 += a
            tot2 += q
            done = (pi * R + i0 + len(Mi)) / (len(spans) * R)
            if progress is not None:
                progress(done)
            if log and not unit_progress(log, done, f"{R} rotations", "[tomo tm]") and \
                    time.perf_counter() - last > 30:            # (several GPUs: one line for all their tomograms)
                last = time.perf_counter()
                log(f"[tomo tm] {done:.0%} of {R} rotations x {len(spans)} pieces ({time.perf_counter() - t0:.0f} s)")
        best[sl], arg[sl] = bp, ap
        if per_voxel:
            S1[sl], S2[sl] = s1, s2
        del prep
    nv = int(valid.sum())
    cnt = max(1.0, float(nv) * R)
    mu = tot1 / cnt
    sg = math.sqrt(max(tot2 / cnt - mu * mu, 0.0))
    best = torch.where(valid, best, torch.full_like(best, -1.0))
    res = Result(best, arg, mu, sg, nv, R, seconds=time.perf_counter() - t0)
    if per_voxel:
        m = S1 / R
        res.vox_mean = m
        res.vox_sd = (S2 / R - m * m).clamp_min_(0).sqrt_()
    if gpu.is_gpu(dev):
        gpu.synchronize(dev)
    res.seconds = time.perf_counter() - t0
    return res


def sample_stats(v: torch.Tensor, base, mask, M, transfer=None, min_cover: float = 0.6, floor=None, batch: int = 0):
    """(mean, sigma, valid voxels) of the score over every voxel for the rotations M: the global statistic of an
    exhaustive search estimated from a sample of its rotations."""
    r = exhaustive(v, base, mask, M, transfer, False, min_cover, floor=floor, batch=batch)
    return r.mean, r.sigma, r.voxels


def scale_map(v: torch.Tensor, mask: torch.Tensor, floor: float, min_cover: float = 0.6) -> torch.Tensor:
    """Prepared.inv of the whole tomogram (nz, ny, nx), made in pieces along x when the GPU budget needs them."""
    inv = torch.empty(tuple(v.shape), device=v.device)
    for x0, x1 in pieces(v.shape, _cropped(mask), v.device, 1):
        p = prepare(v, mask, x0, x1, min_cover, floor)
        inv[:, :, x0:x1] = p.inv
        del p
    return inv


# ------------------------------------------------------------------------------------------------ local refinement
def _patches(v: torch.Tensor, centres: np.ndarray, size: int, lo: int) -> torch.Tensor:
    """Cubes (n, size, size, size) of v starting at centre - lo (zeros outside v)."""
    nz, ny, nx = v.shape
    c = torch.as_tensor(np.asarray(centres, np.int64), device=v.device)
    r = torch.arange(size, device=v.device) - lo
    z = c[:, 0, None] + r
    y = c[:, 1, None] + r
    x = c[:, 2, None] + r
    ok = ((z >= 0) & (z < nz))[:, :, None, None] & ((y >= 0) & (y < ny))[:, None, :, None] & \
         ((x >= 0) & (x < nx))[:, None, None, :]
    g = gpu.gather_patches(v, z.clamp(0, nz - 1)[:, :, None, None], y.clamp(0, ny - 1)[:, None, :, None],
                           x.clamp(0, nx - 1)[:, None, None, :])
    return g * ok


def refine_sites(v: torch.Tensor, inv: torch.Tensor, base, mask, centres: np.ndarray, M0: np.ndarray,
                 local: torch.Tensor, shift: int, transfer=None, chunk: int = 0) -> dict:
    """Local search at each site: rotations local_k @ M0_s (local (K, 3, 3)), centres within +-shift voxels of the
    site (n, 3) (z, y, x integer voxels), scored by the FLCF: v the band-passed tomogram, inv its per-voxel scale
    (Prepared.inv on the whole tomogram: 1 / (N sigma_local), 0 outside). Returns dict(score (n,), pos (n, 3) voxels
    (z, y, x; sub-voxel by a parabola per axis), M (n, 3, 3), k (n,) the local rotation index)."""
    dev = v.device
    bf = base.shape[-1]
    b = _cropped(mask)                                              # the templates' box (make_templates' crop)
    h = b // 2
    s = int(shift)
    w = 2 * s + 1
    P = smooth_size(b + 2 * s)
    nz, ny, nx = v.shape
    n = len(centres)
    K = len(local)
    M0 = torch.as_tensor(np.asarray(M0), dtype=torch.float64)
    L = local.double()
    out_s = np.full(n, -1.0, np.float32)
    out_p = np.zeros((n, 3), np.float64)
    out_M = np.zeros((n, 3, 3), np.float64)
    out_k = np.zeros(n, np.int64)
    if n == 0:
        return dict(score=out_s, pos=out_p, M=out_M, k=out_k)
    per_rot = P ** 3 * 4 * 6 + bf ** 3 * 4 * 6
    if gpu.is_gpu(dev) and K > 1:
        from .engine import gpu_free
        kc = int(max(1, 0.5 * free_bytes(dev) // per_rot))
        if kc < K:                                                   # big templates: the local rotations in slices
            parts = [refine_sites(v, inv, base, mask, centres, M0.numpy(), local[k0:k0 + kc], shift, transfer, 1)
                     for k0 in range(0, K, kc)]
            sc = np.stack([q["score"] for q in parts])
            j = np.argmax(sc, 0)
            r = np.arange(n)
            return dict(score=sc[j, r], pos=np.stack([q["pos"] for q in parts])[j, r],
                        M=np.stack([q["M"] for q in parts])[j, r],
                        k=np.stack([q["k"] for q in parts])[j, r] + j * kc)
    if chunk <= 0:
        per = K * P ** 3 * 4 * 6 + K * bf ** 3 * 4 * 6
        if gpu.is_gpu(dev):
            from .engine import gpu_free
            chunk = int(max(1, min(512, 0.5 * free_bytes(dev) // per)))
        else:
            chunk = 4
    # the score scale around each site: inv on the (w, w, w) neighbourhood
    for i0 in range(0, n, chunk):
        c = np.asarray(centres[i0:i0 + chunk], np.int64)
        m = len(c)
        Ms = (L[None] @ M0[i0:i0 + m, None]).reshape(-1, 3, 3)        # (m K, 3, 3)
        t = make_templates(base, mask, Ms, transfer)                    # (m K, b, b, b)
        T = torch.fft.rfftn(t, s=(P, P, P), dim=(-3, -2, -1))
        del t
        pt = _patches(v, c, P, s + h)                                    # patch index 0 = centre - s - h
        V = torch.fft.rfftn(pt, dim=(-3, -2, -1))
        del pt
        X = gpu.conj_(T.reshape(m, K, P, P, P // 2 + 1))
        X.mul_(V[:, None])
        del V, T
        cc = torch.fft.irfftn(X, s=(P, P, P), dim=(-3, -2, -1))[..., :w, :w, :w]   # index j = centre - s + j
        del X
        sc = _patches(inv, c, w, s)[:, None] * cc                        # (m, K, w, w, w)
        del cc
        ok = _patches(inv, c, w, s) > 0
        sc = torch.where(ok[:, None], sc, torch.full_like(sc, -1.0))
        flat = sc.reshape(m, -1)
        bv, bi = flat.max(1)
        bi = bi.cpu().numpy()
        kk = bi // (w ** 3)
        rem = bi % (w ** 3)
        jz, jy, jx = rem // (w * w), (rem // w) % w, rem % w
        sc_np = sc[torch.arange(m), torch.as_tensor(kk, device=dev)].cpu().numpy()     # (m, w, w, w) at the best k
        for q in range(m):
            loc = np.array([jz[q], jy[q], jx[q]], np.float64)
            vol = sc_np[q]
            j = (jz[q], jy[q], jx[q])
            for d in range(3):                                           # parabola per axis
                if 0 < j[d] < w - 1:
                    lo_ = list(j)
                    hi_ = list(j)
                    lo_[d] -= 1
                    hi_[d] += 1
                    a_, c0, b_ = vol[tuple(lo_)], vol[j], vol[tuple(hi_)]
                    den = a_ - 2 * c0 + b_
                    if abs(den) > 1e-9 and a_ > -1 and b_ > -1:
                        loc[d] += float(np.clip(0.5 * (a_ - b_) / den, -0.5, 0.5))
            out_p[i0 + q] = c[q] - s + loc
        out_s[i0:i0 + m] = bv.cpu().numpy()
        out_k[i0:i0 + m] = kk
        out_M[i0:i0 + m] = Ms.reshape(m, K, 3, 3)[np.arange(m), kk].numpy()
        del sc, flat
    return dict(score=out_s, pos=out_p, M=out_M, k=out_k)


# ------------------------------------------------------------------------------------------------ the cascade
def nms(pos: np.ndarray, score: np.ndarray, min_dist: float, max_n: int = 0) -> np.ndarray:
    """Indices of positions (n, 3) kept best first, none closer than min_dist to a better one."""
    from scipy.spatial import cKDTree
    o = np.argsort(-np.asarray(score), kind="stable")
    if not len(o):
        return o
    tree = cKDTree(np.asarray(pos)[o])
    gone = np.zeros(len(o), bool)
    keep = []
    for i in range(len(o)):
        if gone[i]:
            continue
        keep.append(o[i])
        gone[tree.query_ball_point(np.asarray(pos)[o[i]], min_dist)] = True
        if max_n and len(keep) >= max_n:
            break
    return np.asarray(keep, np.int64)


def binned(v: torch.Tensor, apix: float, to_apix: float):
    """v Fourier-binned to about to_apix: (volume, its voxel size)."""
    from .tomo_pick import Tomogram, rebin
    t = rebin(Tomogram(v, (apix,) * 3), to_apix)
    return t.data.contiguous(), tuple(float(a) for a in t.apix)


def sieve_template(base: torch.Tensor, apix: float, to_apix: float) -> torch.Tensor:
    from .tomo_pick import resample_map
    return torch.as_tensor(resample_map(base.cpu().numpy(), apix, to_apix), device=base.device)


SIEVE_VOXELS = 14.0     # automatic sieve voxel: the mask's diameter this many voxels across (EMPIAR-10988 ribosomes,
                        # 280 A at 13.48 A, 7 deg: sieve at 20 A best F1 0.748 in 74 s, at 27 A 0.729 in 43 s, at
                        # 13.48 A see records/benchmarks/tomo-template-matching.md)
def crowther_deg(res_a: float, diameter_a: float) -> float:
    """The angular step that moves the particle's edge by one resolution element: degrees(res / diameter)."""
    return math.degrees(res_a / max(diameter_a, 1e-6))


def sieve_defaults(step_deg: float, sieve_step: float, apix: float, sieve_apix: float, diameter_a: float,
                   res_a: float = 0.0) -> tuple:
    """(sieve step, sieve voxel) when not given: the step twice the final one but at most twice the angular step the
    band supports (crowther_deg at res_a), never finer than the final step; the voxel the diameter SIEVE_VOXELS voxels
    across, at most res_a / 2 (the band's Nyquist: binning keeps all of it), never finer than apix. HIV CA (200 Å,
    10 Å voxels, low-pass 25 Å, 15° C6): 30° at 14.3 Å lost a third of the best F1 (0.42 vs 0.50)."""
    if not sieve_step:
        lim = 2.0 * crowther_deg(res_a, diameter_a) if res_a > 0 else 2.0 * step_deg
        sieve_step = max(step_deg, min(2.0 * step_deg, lim))
    if not sieve_apix:
        sieve_apix = diameter_a / SIEVE_VOXELS
        if res_a > 0:
            sieve_apix = min(sieve_apix, 0.5 * res_a)
        sieve_apix = max(apix, sieve_apix)
    return float(sieve_step), float(sieve_apix)


def cascade_cost(step_deg: float, sieve_step: float, apix: float, sieve_apix: float) -> float:
    """The sieve's work relative to the exhaustive search: rotations x voxels."""
    return (step_deg / sieve_step) ** 3 * (apix / max(sieve_apix, apix)) ** 3


CASCADE_MAX_COST = 0.4  # template_mode runs the exhaustive search instead when the sieve would cost more than this
                        # (the refinement and statistics add ~10-40 % of the sieve)
SITE_Z = 5.0            # sieve local maxima at least this many sieve sigmas above its mean become sites
LOCAL_FRAC = 1.0        # local rotations within this x the sieve step of the sieve's best rotation
STATS_ROTATIONS = 96    # rotations sampled from the fine grid for the full-resolution score statistic


def cascade(v: torch.Tensor, base: torch.Tensor, mask_radius_px: float, transfer_of, apix: float, step_deg: float,
            symmetry: str, min_dist_px: float, sieve_step: float = 0.0, sieve_apix: float = 0.0,
            local_deg: float = 0.0, site_z: float = 0.0, max_sites: int = 0, shift: int = 0, fp_ratio: float = 1.0,
            stats_rotations: int = 0, seed: int = 0, res_a: float = 0.0, log=None) -> dict:
    """Coarse-to-fine template matching (module docstring). v: the band-passed tomogram (nz, ny, nx) at apix, or a
    one-element list holding it (emptied here: no reference stays with the caller, so the tomogram can wait on the
    host during a binned sieve); base:
    the band-passed template (b^3) at apix; mask_radius_px: the mask's radius at apix (soft edge 2 voxels);
    transfer_of(box, apix) -> the transfer weight on that template grid (or None); step_deg / symmetry: the fine
    rotation grid it stands in for (tomo_pick.rotation_grid). sieve_step, sieve_apix (0: sieve_defaults; res_a = the
    band's low-pass),
    local_deg (0: LOCAL_FRAC x sieve_step), site_z (0: SITE_Z), max_sites (0: 50,000), shift (0: the sieve's voxel in
    full voxels + 1). Returns dict(pos (n, 3) voxels (z, y, x) best first, NMS'ed at min_dist_px, score (n,), M (n, 3,
    3), cutoff (erfc for fp_ratio false picks over voxels x the fine grid), mean / sigma (full resolution), sites,
    times)."""
    from .tomo_pick import rotation_grid, soft_ball, erfc_cutoff
    if isinstance(v, list):                                 # a holder the caller gives up: v may wait on the host
        v = v.pop()
    dev = v.device
    t0 = time.perf_counter()
    b = base.shape[-1]
    mask = soft_ball(b, mask_radius_px, 2.0, dev)
    W = transfer_of(b, apix)
    sieve_step, sieve_apix = sieve_defaults(step_deg, sieve_step, apix, sieve_apix, 2.0 * mask_radius_px * apix,
                                            res_a)
    local_deg = local_deg or LOCAL_FRAC * sieve_step
    site_z = site_z or SITE_Z
    max_sites = max_sites or 50000
    stats_rotations = stats_rotations or STATS_ROTATIONS
    fine = rotation_grid(step_deg, symmetry)
    n_fine = len(fine)
    times = {}
    # 1. the sieve
    if sieve_apix > apix * 1.05:
        vs, a_axes = binned(v, apix, sieve_apix)
        a_s = float(np.mean(a_axes))
        bs = sieve_template(base, apix, a_s)
        ms = soft_ball(bs.shape[-1], mask_radius_px * apix / a_s, 2.0, dev)
        Ws = transfer_of(bs.shape[-1], a_s)
    else:
        vs, a_s, bs, ms, Ws = v, apix, base, mask, W
        a_axes = (apix,) * 3
    s_shape = tuple(vs.shape)
    coarse = rotation_grid(sieve_step, symmetry)
    host = None
    if vs is not v and gpu.is_gpu(dev):                     # the full tomogram waits on the host during the sieve
        host = v.cpu()
        v = None
    r_s = exhaustive(vs, bs, ms, coarse, Ws, log=log)
    if host is not None:
        v = host.to(dev)
        del host
    times["sieve"] = round(r_s.seconds, 2)
    if log:
        log(f"[tomo tm] sieve: {len(coarse)} rotations at {sieve_step:g}° on {tuple(vs.shape)} voxels of {a_s:.2f} Å "
            f"({r_s.seconds:.1f} s; score {r_s.mean:.4f} +- {r_s.sigma:.4f})")
    # 2. sites
    from .tomo_pick import peaks
    t1 = time.perf_counter()
    ratio = apix / a_s
    floor = r_s.mean + site_z * r_s.sigma
    idx = peaks(r_s.best, max(1.0, 0.5 * min_dist_px * ratio), max_sites, floor=floor)
    M0 = np.asarray(coarse)[r_s.arg[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy()] if len(idx) else np.zeros((0, 3, 3))
    sieve_score = r_s.best[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy() if len(idx) else np.zeros(0)
    s_mean, s_sigma = r_s.mean, r_s.sigma
    site_min_z = float((sieve_score.min() - s_mean) / max(s_sigma, 1e-12)) if len(sieve_score) else float("nan")
    del r_s
    if vs is not v:
        del vs
    # sieve voxel -> full voxel (both grids centred at n // 2 as tomo_pick.Tomogram)
    cen_a = (idx - np.array(s_shape) // 2) * np.array(a_axes)
    cen = np.round(cen_a / apix + np.array(v.shape) // 2).astype(np.int64)
    cen = np.clip(cen, 0, np.array(v.shape) - 1)
    times["sites"] = round(time.perf_counter() - t1, 2)
    # 3. full-resolution statistics from a sample of the fine grid, and the per-voxel scale
    t1 = time.perf_counter()
    floor_v = spread_floor(v, mask)
    g = np.random.default_rng(seed)
    samp = fine[g.choice(n_fine, min(stats_rotations, n_fine), replace=False)]
    r_f = exhaustive(v, base, mask, samp, W, floor=floor_v)
    mean, sigma, voxels = r_f.mean, r_f.sigma, r_f.voxels
    del r_f
    inv = scale_map(v, mask, floor_v)
    times["stats"] = round(time.perf_counter() - t1, 2)
    # 4. local refinement
    t1 = time.perf_counter()
    local = local_grid(step_deg, local_deg)
    sh = int(shift or (math.ceil(a_s / apix) + 1))
    ref = refine_sites(v, inv, base, mask, cen, M0, local, sh, W)
    times["refine"] = round(time.perf_counter() - t1, 2)
    del inv
    keep = nms(ref["pos"], ref["score"], min_dist_px)
    cutoff = erfc_cutoff(sigma, float(voxels) * n_fine, fp_ratio, mean)
    times["total"] = round(time.perf_counter() - t0, 2)
    if log:
        capped = (f" (the max_sites cap; the weakest {site_min_z:.1f} sieve sigmas)" if len(idx) >= max_sites
                  else "")
        log(f"[tomo tm] {len(idx)} sites{capped}, {len(local)} local rotations each (+-{sh} voxels) -> "
            f"{len(keep)} candidates; "
            f"full-resolution score {mean:.4f} +- {sigma:.4f}, cut-off {cutoff:.4f} for {n_fine} rotations ({times})")
    return dict(pos=ref["pos"][keep], score=ref["score"][keep], M=ref["M"][keep], cutoff=cutoff, mean=mean,
                sigma=sigma, voxels=voxels, rotations=n_fine, sites=len(idx), sites_capped=len(idx) >= max_sites,
                site_min_z=round(site_min_z, 3) if len(idx) else None, local=len(local), shift=sh,
                sieve_rotations=len(coarse), sieve_apix=a_s, sieve_step=sieve_step, sieve_mean=s_mean,
                sieve_sigma=s_sigma, sieve_score=sieve_score[keep] if len(keep) else sieve_score,
                times=times)

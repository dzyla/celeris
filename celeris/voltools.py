# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Map tools (VolumeTools): flip the hand, resample to another pixel size / box, align one map to another (rotation,
shift, hand) with their FSC, stitch focused refinements into a composite map, fetch a map from the EMDB; and the VolumeTools
job that does one of these on a job's map (or an .mrc file).

Grid convention (as everywhere in Celeris): arrays (z, y, x), the map's centre at voxel n // 2 of each axis, positions
(x, y, z) in voxels or A from that centre.

    flip_hand(v)                       mirror z about the centre voxel n // 2 (a plain flip moves it by one voxel)
    v2, apix2 = resample(v, 1.06, 1.2, 200)       exact Fourier crop / pad (pixel size), then window to the box
    r = align_maps(mov, ref, apix)     r["aligned"](x) = mov_hand(R (x - t)); r["R"], r["t_a"], r["flipped"], FSC
    c = composite_map(cons, [l1, l2], [m1, m2])   partition-of-unity weights; also the halves

Hand: flip_hand(v)[i] = v[(2 c - i) mod n] along the axis, c = n // 2: the centre voxel stays, x - c -> c - x. For an
even box this is torch.roll(torch.flip(v), 1); for an odd box the plain flip (n - 1 - i = 2 c - i). The plain flip of
an even box (what scripts and ChimeraX's "vop zflip" on the array give) also moves the map by one voxel along z,
which a refinement started from it has to undo.

Resampling: the spectrum (fftn of the map with its centre moved to voxel 0, so the centre stays the centre) cropped or
zero-padded to the new size: values are kept (a map sampled more or less finely), and every Fourier shell below the
smaller grid's Nyquist is the same shell of the same field of view, so the FSC of two resampled maps equals theirs.
The Nyquist component of the smaller grid is split between +- Nyquist when padding and summed when cropping (pad then
crop is the identity). A pixel-size ratio that no box size reaches exactly (n apix_in / apix_out not an integer) is
reached by first padding the map in real space with its edge value to a size that makes it one (within 1e-4); the
pixel size actually reached is returned.

Alignment: both maps on the reference's grid; a global rotation search on 48^3 copies (Gaussian low-pass, both hands
with check_hand), the best few refined locally on finer copies with the translation re-estimated at each step.
Without a mask (_Part): each rotation at its best position, mov's centre of mass put at every voxel of the box at once
(by FFT, padded so nothing wraps round), scored by the correlation normalised locally under mov's envelope - neither
the centres of mass (they differ when mov is one part of a crowded reference, e.g. a model map of one subunit) nor a
brighter region of another shape decides the place; refinement turns about mov's centre where it lies. With a mask, or
local: each map's centre of mass on the mask's / box centre, the NCC in the mask, rotations about the reference's
centre of mass (the search before this one). The score reported is the NCC in the comparison mask;
the final transform applied once to the full map (trilinear on a 2x Fourier-upsampled copy where it fits, so the
interpolation does not cost high-resolution FSC). local=True skips the global search (maps already close, e.g. a
LocalRefine map against its consensus).

Composite: w_k = clip(mask_k, 0, 1) for each focused map, w_0 = max(0, 1 - sum w_k) for the consensus; the composite
is sum w_k V_k / max(1, sum w_k) (weights that sum to one everywhere, overlapping masks averaged). Each focused map is
first scaled to the consensus by the density inside its mask (blurring keeps it) so the seams show no amplitude steps;
its half maps get the same weights and scale, so the composite half maps give a composite FSC and local resolution.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
import gzip
import math
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import pathmap
from . import netssl
from . import gpu, splat
from .splat import correlation_reference, cross_spectrum
from .jobspec import params_of, settings_of, warn_mark
from .maputil import read_mrc, resolution_from_fsc, write_mrc
from .project import Job, Project, logged


def _dev():
    return gpu.default() if gpu.available() else torch.device("cpu")


def _tensor(v, dev=None) -> torch.Tensor:
    t = v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v, np.float32))
    return t.to(dev or _dev()).float()


# --------------------------------------------------------------------------------------------- hand
def flip_hand(vol, axis: int = 0):
    """The mirror image of a map along one array axis (0 = z), about the centre voxel n // 2: voxel i -> (2 c - i) mod n
    (for an even box the first plane i = 0 has no partner and stays). Same type (numpy / torch) as the input."""
    is_np = not torch.is_tensor(vol)
    v = torch.as_tensor(np.asarray(vol)) if is_np else vol
    n = v.shape[axis]
    if n and n % 2 == 0:
        # Read planes 0, n-1, ..., 1 directly. Broadcasting the index vector
        # avoids both a map-sized index and a second volume for the roll.
        shape = [1] * v.ndim
        shape[axis] = n
        planes = (-torch.arange(n, device=v.device)) % n
        out = v.gather(axis, planes.reshape(shape).expand_as(v))
    else:
        out = torch.flip(v, [axis])
    return out.numpy() if is_np else out


# --------------------------------------------------------------------------------------------- resampling
def _resize_axis(X: torch.Tensor, m: int, dim: int) -> torch.Tensor:
    """An unshifted spectrum along dim (length n) cropped / zero-padded to length m. Frequencies |k| < min(n, m) / 2
    are kept; an even smaller size's Nyquist component is split between +-m/2 when padding, summed when cropping."""
    n = X.shape[dim]
    if m == n:
        return X
    k = min(n, m)
    h = (k - 1) // 2                                        # 0..h and -h..-1: below the smaller Nyquist
    shape = list(X.shape)
    shape[dim] = m
    out = torch.zeros(shape, dtype=X.dtype, device=X.device)
    out.narrow(dim, 0, h + 1).copy_(X.narrow(dim, 0, h + 1))
    if h:
        out.narrow(dim, m - h, h).copy_(X.narrow(dim, n - h, h))
    if k % 2 == 0:
        q = k // 2
        if m < n:                                           # crop: +-q of the input fold onto the output's Nyquist
            out.narrow(dim, q, 1).copy_(X.narrow(dim, q, 1) + X.narrow(dim, n - q, 1))
        else:                                               # pad: the input's Nyquist split between +-q
            half = 0.5 * X.narrow(dim, q, 1)
            out.narrow(dim, q, 1).copy_(half)
            out.narrow(dim, m - q, 1).copy_(half)
    return out


def _crop_spectrum(X: torch.Tensor, m: int) -> torch.Tensor:
    """Crop a cubic spectrum, folding the even Nyquist planes in axis order."""
    from itertools import product
    q = m // 2
    tail = m - q - 1
    sides = (slice(0, q + 1), slice(-tail, None)) if tail else (slice(0, q + 1),)
    out = X.new_empty((m,) * 3)
    for block in product(sides, repeat=3):
        out[block].copy_(X[block])
    if m % 2 == 0:
        # At each axis the preceding ones already include both signs of
        # Nyquist. Reproduce that order on just the incoming negative plane.
        for axis in range(3):
            plane = X.select(axis, X.shape[axis] - q)
            for prev in range(axis):
                plane = _resize_axis(plane, m, prev)
            target = out.select(axis, q)
            for block in product(sides, repeat=2 - axis):
                region = (slice(None),) * axis + block
                target[region].add_(plane[region])
    return out


def _pad_spectrum_(X: torch.Tensor, m: int) -> torch.Tensor:
    """Consume a private cubic FFT and place its eight corners directly on the larger grid."""
    from itertools import product
    n = X.shape[0]
    q = n // 2
    if n % 2 == 0:
        # Both signs include the same Nyquist plane. Halve once per axis,
        # including twice at edges and three times at their intersection.
        for axis in range(3):
            X.select(axis, q).mul_(0.5)
    out = X.new_zeros((m,) * 3)
    for block in product((slice(0, q + 1), slice(-q, None)), repeat=3):
        out[block].copy_(X[block])
    return out


def _shift_blocks(n: int) -> Iterator:
    """Source and destination corners for fftshift. Swap them for ifftshift."""
    from itertools import product
    q = n // 2
    for corner in product((False, True), repeat=3):
        src = tuple(slice(-q, None) if high else slice(None, -q) for high in corner)
        dst = tuple(slice(None, q) if high else slice(q, None) for high in corner)
        yield src, dst


def _centered_fft(v: torch.Tensor) -> torch.Tensor:
    """Shift large cubes in one pass. Keep CUDA input real for the same cuFFT plan."""
    n = len(v)
    # Eight copies cost more than the native shifts on small CUDA grids.
    pack_cpu = v.device.type == "cpu" and n >= 128
    if ((pack_cpu or (gpu.uses_cuda(v.device) and n >= 256)) and v.shape == (n,) * 3
            and v.dtype == torch.float32 and not v.requires_grad):
        x = v.new_empty(v.shape, dtype=torch.complex64 if pack_cpu else v.dtype)
        for dst, src in _shift_blocks(n):
            x[dst].copy_(v[src])
        return torch.fft.fftn(x)
    return torch.fft.fftn(torch.fft.ifftshift(v))


def _center_real(v: torch.Tensor, scale: float | None = None) -> torch.Tensor:
    """Centre a cubic real view of the inverse FFT with an optional scale."""
    if len(v) < (192 if scale is None else 128) or v.requires_grad or v.shape != (len(v),) * 3:
        shifted = torch.fft.fftshift(v)
        return shifted if scale is None else shifted * scale
    out = v.new_empty(v.shape)
    for src, dst in _shift_blocks(len(v)):
        if scale is None:
            out[dst].copy_(v[src])
        else:
            torch.mul(v[src], scale, out=out[dst])
    return out


def fourier_resize(vol: torch.Tensor, m: int) -> torch.Tensor:
    """A cubic map (n^3) resampled to m^3 over the same field of view (pixel size n / m times the old one), values
    kept, the centre voxel n // 2 -> m // 2."""
    n = vol.shape[0]
    if m == n:
        return vol.clone()
    X = _centered_fft(vol.float())
    if 1 < m < n and X.shape == (n, n, n) and not X.requires_grad:
        X = _crop_spectrum(X, m)
    elif 1 < n < m and X.shape == (n, n, n) and not X.requires_grad:
        X = _pad_spectrum_(X, m)
    else:
        for d in range(3):
            X = _resize_axis(X, m, d)
    real = torch.fft.ifftn(X).real
    del X
    return _center_real(real, (m / n) ** 3)


def window(vol: torch.Tensor, b: int, fill: float = 0.0) -> torch.Tensor:
    """Crop or pad a cubic map to b^3 about its centre voxel (n // 2 -> b // 2); new voxels get fill."""
    n = vol.shape[0]
    if b == n:
        return vol
    out = torch.full((b, b, b), float(fill), dtype=vol.dtype, device=vol.device)
    m = min(n, b)
    a, c = n // 2 - m // 2, b // 2 - m // 2
    out[c:c + m, c:c + m, c:c + m] = vol[a:a + m, a:a + m, a:a + m]
    return out


def edge_value(vol: torch.Tensor) -> float:
    """Mean of the box faces (the solvent level a padded map should continue with)."""
    v = vol
    faces = torch.cat([v[0].reshape(-1), v[-1].reshape(-1), v[:, 0].reshape(-1), v[:, -1].reshape(-1),
                       v[:, :, 0].reshape(-1), v[:, :, -1].reshape(-1)])
    return float(faces.mean())


def resample(vol, apix_in: float, apix_out: float, box_out: int = 0, max_pad: float = 1.0, dev=None):
    """A map at apix_in resampled to apix_out (exact Fourier crop / pad) and windowed to box_out (0: the same field of
    view). Returns (map as a tensor on dev (default: the GPU if there is one), the pixel size reached). If no box size
    gives apix_out exactly, the map is padded with its edge value first (up to max_pad x its size) to one that does
    (pixel size within 1e-4); otherwise the nearest size is used and the pixel size reached differs a little."""
    v = _tensor(vol, dev)
    n = v.shape[0]
    ratio = float(apix_in) / float(apix_out)
    if abs(ratio - 1) < 1e-6:
        out, ap = v, float(apix_in)
    else:
        best = None
        for n_p in range(n, n + int(max_pad * n) + 1):
            m = max(2, int(round(n_p * ratio)))
            err = abs(n_p * apix_in / m / apix_out - 1)
            if best is None or err < best[0] - 1e-12:
                best = (err, n_p, m)
            if err < 1e-4:
                break
        _, n_p, m = best
        if n_p != n:
            v = window(v, n_p, edge_value(v))
        out, ap = fourier_resize(v, m), n_p * apix_in / m
    b = box_out or int(round(n * apix_in / ap))
    return window(out, b, edge_value(out) if b > out.shape[0] else 0.0), ap


# --------------------------------------------------------------------------------------------- transforms
def _points(b: int, dev) -> torch.Tensor:
    c = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    return torch.stack([x, y, z], -1).reshape(-1, 3)


def sample(vol: torch.Tensor, R: torch.Tensor, t: torch.Tensor | None = None, out_b: int | None = None,
           scale: float = 1.0) -> torch.Tensor:
    """vol sampled at R (x - t) for each R (n, 3, 3) and t (n, 3) (voxels, x y z, about the centre voxels) -> (n, b^3)
    (trilinear, zero outside). scale: vol's voxels per output voxel (2 for a 2x upsampled copy)."""
    return _sample_channels(vol[None], R, t, out_b, scale)[:, 0]


def _sample_channels(
    vol: torch.Tensor, R: torch.Tensor, t: torch.Tensor | None, out_b: int | None = None, scale: float = 1.0,
) -> torch.Tensor:
    """Interpolate all channels with one grid per transform."""
    nb = vol.shape[1]
    b = out_b or nb
    dev = vol.device
    R = R.to(dev).float()
    t = torch.zeros(len(R), 3, device=dev) if t is None else t.to(dev).float().reshape(-1, 3)
    # Rotation searches use many transforms of the same small cube.
    # Keep the generic sampler for rescaling, gradients and other layouts.
    if (not torch.are_deterministic_algorithms_enabled() and b == nb and scale == 1.0 and 32 <= nb <= 256
            and len(vol) in (1, 2) and vol.shape[1:] == (nb, nb, nb)
            and 1 <= len(R) <= 65535 and len(R) * vol.numel() < 2**31
            and R.shape == (len(R), 3, 3) and len(t) == len(R)
            and vol.is_contiguous() and vol.dtype == torch.float32
            and not any(a.requires_grad or a.is_neg() for a in (vol, R, t))):
        if gpu.uses_cuda(vol.device) and gpu.nvidia_arch(dev) is not None and splat.enabled(vol):
            with gpu.optional_kernel("rotation sampling", fallback_on_oom=True):
                return splat.rotate_channels(vol, R, t)
        if dev.type == "cpu" and nb % 8 == 0:
            try:
                from ._cpu import rotate_map
            except ImportError:
                pass
            else:
                dst = vol.new_empty((len(R), len(vol), nb, nb, nb))
                if rotate_map(vol.numpy(), R.contiguous().numpy(), t.contiguous().numpy(), dst.numpy(),
                              nb, torch.get_num_threads()):
                    return dst
                del dst
    r = _points(b, dev)
    out = []
    per = max(1, int(3e7 // r.shape[0]))
    for i in range(0, len(R), per):
        p = ((r[None] - t[i:i + per, None]) @ R[i:i + per].transpose(1, 2)) * scale
        g = ((p + nb // 2 + 0.5) / nb * 2 - 1).reshape(-1, b, b, b, 3)
        out.append(F.grid_sample(vol[None].expand(len(g), -1, nb, nb, nb), g, align_corners=False))
        del p, g
    return out[0] if len(out) == 1 else torch.cat(out)


def upsampled_copy(vol, upsample: int = 0, dev=None) -> tuple:
    """(the copy transform_map interpolates in, its factor): the map Fourier-upsampled 2x where that fits in memory
    (upsample 0: automatic), else the map itself (1). Made once for several transforms of one map (symmetrize_map:
    every operator read the same copy, made again each time - 24 times for O)."""
    from .engine import gpu_free
    v = _tensor(vol, dev)
    n = v.shape[0]
    if not upsample:
        need = 4 * (2 * n) ** 3 * 4                      # the 2x copy, its spectrum (complex) and work space
        upsample = 2 if (not gpu.is_gpu(v.device) or need < 0.6 * gpu_free(v.device)) and n <= 400 else 1
    return (fourier_resize(v, upsample * n) if upsample > 1 else v), int(upsample)


def transform_map(vol, R, t_px=None, upsample: int = 0, dev=None, src=None) -> torch.Tensor:
    """The map moved: out(x) = vol(R (x - t)) (x, t in voxels about the centre; out(t + R^T y) = vol(y): the map is
    rotated by R^T, then shifted by t). Trilinear on a Fourier-upsampled copy (upsample 2 where it fits in memory, 0:
    automatic) so that interpolation does not damp the high resolutions; in slabs of z. On dev (None: the default
    GPU, if any). src: upsampled_copy(vol)'s pair, made by the caller once for several transforms."""
    v = _tensor(vol, dev)
    n = v.shape[0]
    dev = v.device
    src, upsample = upsampled_copy(v, upsample, dev) if src is None else src
    R = torch.as_tensor(R, dtype=torch.float32, device=dev).reshape(3, 3)
    t = torch.zeros(3, device=dev) if t_px is None else torch.as_tensor(t_px, dtype=torch.float32, device=dev)
    nb = src.shape[0]
    c = torch.arange(n, device=dev, dtype=torch.float32) - n // 2
    out = torch.empty((n, n, n), device=dev)
    s = max(1, int(8e6 // (n * n)))
    for z0 in range(0, n, s):
        zz = c[z0:z0 + s]
        z, y, x = torch.meshgrid(zz, c, c, indexing="ij")
        p = (torch.stack([x, y, z], -1) - t) @ R.T * upsample
        g = (p + nb // 2 + 0.5) / nb * 2 - 1
        out[z0:z0 + s] = F.grid_sample(src[None, None], g[None], align_corners=False)[0, 0]
    return out


def fourier_shift(vol: torch.Tensor, t_px) -> torch.Tensor:
    """vol moved by t (voxels, x y z): out(x) = vol(x - t), as a phase ramp (exact, periodic)."""
    n = vol.shape[0]
    k = torch.fft.fftfreq(n, device=vol.device)
    kz, ky, kx = torch.meshgrid(k, k, k, indexing="ij")
    tx, ty, tz = (float(a) for a in t_px)
    ph = torch.exp(-2j * math.pi * (kx * tx + ky * ty + kz * tz))
    return torch.fft.ifftn(torch.fft.fftn(vol) * ph).real


def rotation_angle(R) -> float:
    """Rotation angle (deg) of a 3x3 rotation matrix."""
    R = gpu.exact(R) if torch.is_tensor(R) else torch.as_tensor(R, dtype=torch.float64)    # (MPS: on the CPU)
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(R)) - 1) / 2))))


# --------------------------------------------------------------------------------------------- FSC
def map_fsc(a, b, apix: float, mask=None) -> dict:
    """FSC of two maps on one grid (unmasked, and masked by mask when given): curves and the 0.5 / 0.143 crossings
    (A)."""
    from .abinitio import _fsc_plan, _fsc_spectra
    ta, tb = _tensor(a), _tensor(b)
    box_a = ta.shape[0] * apix
    sh, selected = _fsc_plan(ta, tb)[:2]

    def curve(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _fsc_spectra(torch.fft.rfftn(x), torch.fft.rfftn(y), sh, selected).cpu().numpy()

    out = dict(fsc=curve(ta, tb))
    if mask is not None:
        m = _tensor(mask, ta.device).clamp(0, 1)
        out["fsc_masked"] = curve(ta * m, tb * m)
    for k in list(out):
        out[f"{k}_0.5_a"] = round(resolution_from_fsc(out[k], box_a, 0.5), 2)
        out[f"{k}_0.143_a"] = round(resolution_from_fsc(out[k], box_a, 0.143), 2)
    out["box_a"] = box_a
    return out


# --------------------------------------------------------------------------------------------- alignment
def _gauss_lowpass(v: torch.Tensor, apix: float, res_a: float) -> torch.Tensor:
    n = v.shape[0]
    k = torch.fft.fftfreq(n, d=apix, device=v.device)
    kk = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    return torch.fft.ifftn(torch.fft.fftn(v) * torch.exp(-0.5 * kk * (res_a / 2.0) ** 2)).real


def _com(v: torch.Tensor) -> torch.Tensor:
    """Centre of mass (x, y, z voxels from the centre) of the density above the box-edge level."""
    w = (v - edge_value(v)).clamp_min(0)
    w = w * (w > 0.1 * w.max())
    r = _points(v.shape[0], v.device)
    return (w.reshape(-1, 1) * r).sum(0) / w.sum().clamp_min(1e-12)


def _sphere(b: int, centre: torch.Tensor, radius: float, edge: float, dev) -> torch.Tensor:
    r = _points(b, dev) - centre.to(dev)
    d = r.norm(dim=1).reshape(b, b, b)
    return 0.5 + 0.5 * torch.cos(math.pi * ((d - radius) / max(edge, 1e-3)).clamp(0, 1))


def _alignment_resize(sizes: tuple[int, ...]) -> Callable:
    """Build each map's working grids from one full FFT, scoped to a single alignment."""
    cache = {}

    def resize(v: torch.Tensor, side: int) -> torch.Tensor:
        n = len(v)
        if n < 256 or v.requires_grad or side not in sizes:
            return fourier_resize(v, side)
        if v not in cache:
            spectrum = _centered_fft(v.float())
            cache[v] = {}
            for m in sizes:
                small = torch.fft.ifftn(_crop_spectrum(spectrum, m)).real
                cache[v][m] = _center_real(small, (m / n) ** 3)
        return cache[v][side]

    return resize


class _Level:
    """Both maps at one working size (Fourier-cropped, low-passed) with the comparison mask."""

    def __init__(self, mov: torch.Tensor, ref: torch.Tensor, nb: int, apix: float, res_a: float, mask, c_ref, resize=fourier_resize):
        n = ref.shape[0]
        self.nb, self.s = nb, n / nb                       # full-grid voxels per level voxel
        ap = apix * self.s
        lp = max(res_a, 2.2 * ap)
        # The inverse FFT returns a strided real view. Pack it once for the rotation kernels.
        self.mov = _gauss_lowpass(resize(mov, nb), ap, lp).contiguous()
        self.ref = _gauss_lowpass(resize(ref, nb), ap, lp)
        dev = ref.device
        self.c_ref = _com(self.ref) * self.s if c_ref is None else c_ref
        if mask is not None:
            self.mask = resize(mask, nb).clamp(0, 1)
        else:
            self.mask = _sphere(nb, self.c_ref / self.s, 0.42 * nb, 0.06 * nb, dev)
        r = self.ref * self.mask
        self.mask_sum = self.mask.sum()
        r = r - (r.sum() / self.mask_sum) * self.mask
        self.rz = r / r.norm().clamp_min(1e-12)

    def _poses(self, R: torch.Tensor, u: torch.Tensor, c_ref: torch.Tensor, batch: int) -> Iterator:
        """Sample R (x - c) + u as R (x - t) on the level grid."""
        uu = u.expand(len(R), 3) if u.dim() == 1 else u
        t = (c_ref / self.s)[None] - (R.transpose(1, 2) @ (uu / self.s)[:, :, None]).squeeze(-1)
        for i in range(0, len(R), batch):
            yield R[i:i + batch], t[i:i + batch]

    def scores(self, R: torch.Tensor, u: torch.Tensor, c_ref: torch.Tensor) -> torch.Tensor:
        """Normalised correlation in the reference mask for each pose."""
        mask, ref = self.mask.reshape(1, -1), self.rz.reshape(-1)
        out = []
        for Ri, ti in self._poses(R, u, c_ref, 48):
            y = sample(self.mov, Ri, ti).flatten(1)
            if y.requires_grad or mask.requires_grad:
                # Keep separate mask views and reductions for the backward accumulation order.
                y = y * self.mask.reshape(1, -1)
                y = y - (y.sum(1, keepdim=True) / self.mask.sum()) * self.mask.reshape(1, -1)
            else:
                y.mul_(mask)
                mean = y.sum(1, keepdim=True) / self.mask_sum
                # Limit the broadcast temporary to about 32 MiB without changing the reductions.
                rows = max(1, (8 << 20) // mask.numel())
                for j in range(0, len(y), rows):
                    y[j:j + rows].sub_(mean[j:j + rows] * mask)
            out.append((y @ ref) / y.norm(dim=1).clamp_min(1e-12))
            del y
        return torch.cat(out)

    def shift(self, R: torch.Tensor, u: torch.Tensor, c_ref: torch.Tensor, max_px: float) -> torch.Tensor:
        """The translation (full-grid voxels, x y z) that best moves mov (at R, u) onto the reference: the peak of their
        cross-correlation (in the mask), sub-voxel by a parabola per axis."""
        s, nb = self.s, self.nb
        t = (c_ref / s) - R.T @ (u / s)
        y = sample(self.mov, R[None], t[None]).reshape(nb, nb, nb)
        if not hasattr(self, "_shift_fft"):
            self._shift_fft = torch.fft.fftn(self.ref * self.mask)
        cc = torch.fft.ifftn(self._shift_fft * torch.fft.fftn(y * self.mask).conj()).real
        return self._peak(cc, max_px / s)

    def _peak(self, cc: torch.Tensor, limit: float) -> torch.Tensor:
        """Keep FFT tie order and one neighbouring voxel for the parabolic fit on each axis."""
        nb = self.nb
        if getattr(self, "_shift_limit", None) != limit:
            edge = math.ceil(limit) + 1
            k = torch.fft.fftfreq(nb, d=1.0 / nb, device=cc.device)
            self._shift_axis = None
            if 2 * edge + 1 < nb:
                axis = torch.arange(nb, device=cc.device)
                self._shift_axis = torch.cat((axis[:edge + 1], axis[-edge:]))
                k = k[self._shift_axis]
            kz, ky, kx = torch.meshgrid(k, k, k, indexing="ij")
            self._outside = kx ** 2 + ky ** 2 + kz ** 2 > limit ** 2
            self._shift_limit = limit
        axis = self._shift_axis
        if axis is not None:
            cc = cc[axis[:, None, None], axis[None, :, None], axis[None, None, :]]
        cc = cc.masked_fill(self._outside, -float("inf"))
        nb = len(cc)
        if nb <= 32:
            cc = cc.cpu()  # one transfer for small windows
        peak = np.unravel_index(int(cc.argmax()), cc.shape)
        # A large search transfers only the seven values needed for interpolation.
        axes = np.eye(3, dtype=np.intp)
        neighbours = np.vstack((peak, peak - axes, peak + axes)) % nb
        centre, *sides = cc[tuple(neighbours.T)].tolist()
        d = []
        for i, left, right in zip(peak, sides[:3], sides[3:]):
            den = left - 2 * centre + right
            frac = 0.5 * (left - right) / den if math.isfinite(den) and den < 0 else 0.0
            x = int(i) + frac
            d.append(x - nb if x > nb / 2 else x)
        return torch.tensor(d[::-1], device=self.ref.device) * self.s


def _local_rotations(step: float) -> torch.Tensor:
    from .abinitio import local_rotations, rotz
    return (rotz(torch.tensor([-step, 0.0, step]))[:, None] @ local_rotations(step, 1)[None]).reshape(-1, 3, 3)


def _refine(lv: _Level, R, u, c_ref, steps, max_shift_px, n_rep: int = 3):
    """Coarse-to-fine local search of R (rotations about c_ref; for a _Part level about mov's centre of mass where it
    lies, so an off-centre part does not swing sideways) with the translation re-estimated after each step."""
    dev = c_ref.device
    best = float(lv.scores(R[None], u, c_ref)[0])
    for step in steps:
        rotations = _local_rotations(step).to(dev)
        for _ in range(n_rep):
            cand = R[None] @ rotations        # R dR: turns about c_ref in the reference frame
            if isinstance(lv, _Part):
                # mov's centre stays: cand (p - c) + u' = c_mov with p - c = R^T (c_mov - u)
                uc = lv.c_mov[None] - (cand @ (R.T @ (lv.c_mov - u))[None, :, None]).squeeze(-1)
            else:
                uc = u[None].expand(len(cand), 3)
            sc = lv.scores(cand, uc, c_ref)
            i = int(sc.argmax())
            moved = float(sc[i]) > best + 1e-7
            if moved:
                R, u, best = cand[i], uc[i], float(sc[i])
            d = lv.shift(R, u, c_ref, max_shift_px)
            if float(d.norm()) > 1e-3:
                u2 = u - R @ d
                s2 = float(lv.scores(R[None], u2, c_ref)[0])
                if s2 > best:
                    u, best, moved = u2, s2, True
            if not moved:
                break
    return R, u, best


def _rotation_grid(step_deg: float, dev: torch.device | str) -> torch.Tensor:
    from .abinitio import euler_to_matrix, rotz, sphere_directions
    rot, tilt = sphere_directions(step_deg)
    Ad = euler_to_matrix(rot, tilt, torch.zeros_like(rot))
    npsi = int(round(360 / step_deg))
    psi = torch.arange(npsi, dtype=torch.float32) * 360 / npsi
    return (rotz(psi)[:, None] @ Ad[None]).reshape(-1, 3, 3).to(dev)


class _Part(_Level):
    """The unmasked global alignment's level: the correlation of mov with the reference normalised locally, under mov's
    envelope (its density over the box-edge level above 5 % of its peak, turned with it), so that neither
    the centres of mass (they differ when mov is one part of a crowded reference) nor a brighter region of another
    shape decides the place; the reference's variance under the envelope is floored (as FitModel's). The reported
    score stays _Level's NCC."""

    def __init__(self, mov: torch.Tensor, ref: torch.Tensor, nb: int, apix: float, res_a: float, c_ref, resize=fourier_resize):
        super().__init__(mov, ref, nb, apix, res_a, None, c_ref, resize)
        s = self.s
        self.e = edge_value(self.mov)
        a = self.mov - self.e
        self.thr = 0.05 * float(a.max())
        self.envmap = (a > self.thr).float()               # the envelope, turned with mov (trilinear: soft edge)
        w = self._env(a)
        self.sw = max(float(self.envmap.sum()), 1.0)       # the whole envelope (before any turn)
        self.c_mov = _com(self.mov) * s                     # full-grid voxels (x, y, z) from the centre
        pts = torch.nonzero(w > 0).float()
        d = (pts[:, [2, 1, 0]] - nb // 2 - self.c_mov / s).norm(dim=1) if len(pts) else torch.zeros(1, device=a.device)
        self.rad_env = float(d.max()) + 1.0
        core = torch.nonzero(a > 0.2 * a.max()).float()
        dc = (core[:, [2, 1, 0]] - nb // 2 - self.c_mov / s).norm(dim=1) if len(core) > 1 else d
        self.rad = min(float(torch.quantile(dc[:: max(1, len(dc) // 1_000_000)], 0.99)) + 1.0, 0.5 * nb)
        r = self.ref.reshape(-1)
        dense = r[r > r.mean() + 1.5 * r.std()]
        v = float(dense.var()) if dense.numel() > 10 else 0.0
        if not (math.isfinite(v) and v > 0):
            v = float(r.var())
        self.floor = 0.05 * v if math.isfinite(v) and v > 0 else 1e-12
        self.r = self.ref
        self._channels = torch.stack((self.mov, self.envmap))
        self.mov, self.envmap = self._channels.unbind()

    def _rotated(self, R: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pair = _sample_channels(self._channels, R, t).flatten(2)
        return pair[:, 0] - self.e, pair[:, 1].contiguous()

    SHIFT_PX = 2.0                                          # a translation step's reach (level voxels)

    def _env(self, a: torch.Tensor) -> torch.Tensor:
        return (a / max(self.thr, 1e-30) - 0.5).clamp(0, 1)

    def _batch(self, bytes_per: float) -> int:
        from .engine import gpu_free
        dev = self.ref.device
        if not gpu.is_gpu(dev):
            return 8
        # The exact translation grid and finest score batches can otherwise
        # each hold several GB of intermediates on a large device.
        budget = min(1024**3, 0.3 * gpu_free(dev))
        return int(max(1, min(256, budget // bytes_per)))

    def _den(self, s1: torch.Tensor, s2: torch.Tensor, sw: torch.Tensor) -> torch.Tensor:
        return (s2 - s1 * s1 / sw).clamp_min(self.floor * sw).clamp_min(1e-30).sqrt()

    def _stats(self, a: torch.Tensor, w: torch.Tensor):
        """Centred values and spread of mov's values a (B, m) under the weights w (B, m): w, w (a - mean), sqrt(sum
        w (a - mean)^2), sum w."""
        sw = w.sum(1, keepdim=True).clamp_min(1e-6)
        ym = a - (w * a).sum(1, keepdim=True) / sw
        centred = w * ym
        return w, centred, (centred * ym).sum(1).clamp_min(1e-30).sqrt(), sw[:, 0]

    def scores(self, R: torch.Tensor, u: torch.Tensor, c_ref: torch.Tensor) -> torch.Tensor:
        """The local correlation of mov at R (x - c) + u (R (n, 3, 3); u (3,) or (n, 3), full-grid voxels): the
        correlation under mov's envelope where it lies in the box, times the square root of the share of the envelope
        inside (a part pushed out of the box does not score on what is left)."""
        rf = self.r.reshape(1, -1)
        out = []
        for Ri, ti in self._poses(R, u, c_ref, self._batch(24.0 * self.nb ** 3)):
            a, w = self._rotated(Ri, ti)
            w, yc, dy, sw = self._stats(a, w)
            wr = w * rf
            second = w * rf if wr.requires_grad else wr
            den = self._den(wr.sum(1), (second * rf).sum(1), sw)
            del wr, second, a, w
            out.append((yc * rf).sum(1) / (dy * den) * (sw / self.sw).clamp_max(1.0).sqrt())
            del yc
        return torch.cat(out)

    def _shortlist_density(self, samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (gpu.uses_cuda(samples.device) and samples.is_contiguous() and samples.dtype == torch.float32
                and not samples.requires_grad and samples.numel() < 2**31
                and not torch.is_autocast_enabled() and gpu.nvidia_arch(samples.device) is not None):
            if splat.enabled(samples):
                with gpu.optional_kernel("alignment envelope"):
                    return splat.shortlist_density(samples, self.e, self.thr)
        a = samples - self.e
        _, yc, dy, _ = self._stats(a, self._env(a))
        return yc, dy

    def _translation_peaks(
        self, R: torch.Tensor, exact: bool, ctx: dict, idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Best correlation and position within idx for each rotation of mov."""
        nb, s, pad, N = self.nb, self.s, ctx["pad"], ctx["N"]
        dims, shp = (1, 2, 3), (N, N, N)
        t = -(R.transpose(1, 2) @ (self.c_mov / s)[:, None]).squeeze(-1)    # mov's centre on the box centre
        B = len(R)
        if exact:
            a, w = self._rotated(R, t)
            w, yc, dy, sw = self._stats(a, w)
            del a
            w = w.reshape(B, nb, nb, nb)
        else:
            # The shortlist derives the envelope from the turned map.
            yc, dy = self._shortlist_density(sample(self.mov, R, t).reshape(B, -1))
        yc = yc.reshape(B, nb, nb, nb)
        if N != nb:
            yc = F.pad(yc, pad)
        spectra = torch.fft.rfftn(yc, dim=dims)
        del yc
        product = cross_spectrum(ctx["fr"], spectra)
        del spectra
        num = torch.fft.irfftn(product, s=shp, dim=dims)
        del product
        if exact:
            fw = torch.fft.rfftn(F.pad(w, pad), dim=dims)
            sw4 = sw[:, None, None, None]
            del w
            s1 = torch.fft.irfftn(cross_spectrum(ctx["fr"], fw), s=shp, dim=dims)
            s2 = torch.fft.irfftn(cross_spectrum(ctx["fr2"], fw), s=shp, dim=dims)
            del fw
            den = self._den(s1, s2, sw4)
            del s1, s2
        else:
            den = ctx["den"][None]
            # The shortlist shares one denominator across all rotations.
            # Fuse normalization, selection and maximum without a dense copy.
            if (gpu.uses_cuda(num.device) and num.numel() < 2**31 and len(idx) and not torch.is_autocast_enabled()
                    and num.dtype == dy.dtype == den.dtype == torch.float32
                    and all(t.is_contiguous() and not t.requires_grad for t in (num, dy, den, idx))
                    and gpu.nvidia_arch(num.device) is not None):
                if splat.enabled(num):
                    with gpu.optional_kernel("translation peak"):
                        return splat.translation_peak(num, dy, den, idx)
        return num.div_(dy[:, None, None, None] * den).reshape(B, -1)[:, idx].max(1)

    def _ctx(self, exact: bool) -> dict:
        if exact in self.__dict__.setdefault("_ctxs", {}):
            return self._ctxs[exact]
        nb, dev = self.nb, self.ref.device
        # exact: padded so that an envelope about any voxel of the box that wraps round lands in the padding (never
        # more than half a box). The shortlist is not padded: what wraps there only perturbs a ranking redone exactly
        N = nb + min(math.ceil(self.rad_env) + 1, nb // 2) if exact else nb
        while True:
            q = N
            for f in (2, 3, 5):
                while q % f == 0:
                    q //= f
            if q == 1 and N % 2 == 0:
                break
            N += 1
        lo = N // 2 - nb // 2
        pad = (lo, N - nb - lo) * 3
        rN = F.pad(self.r, pad)
        ctx = dict(N=N, pad=pad, fr=torch.fft.rfftn(rN), fr2=torch.fft.rfftn(rN * rN))
        if not exact:                       # the reference's variance under a sphere about mov's centre
            ws = _sphere(N, torch.zeros(3, device=dev), self.rad, 2.0, dev)     # (on the FFT grid: nb 47 -> N 48)
            sws = float(ws.sum())
            fw = torch.fft.rfftn(ws).conj()
            s1 = torch.fft.irfftn(ctx["fr"] * fw, s=rN.shape)
            s2 = torch.fft.irfftn(ctx["fr2"] * fw, s=rN.shape)
            den = (s2 - s1 * s1 / sws).clamp_min(self.floor * sws).clamp_min(1e-30).sqrt()
            ctx["den"] = den * (self.sw / sws) ** 0.5
        k = torch.fft.fftfreq(N, d=1.0 / N, device=dev)
        kz, ky, kx = torch.meshgrid(k, k, k, indexing="ij")
        ctx["d"] = torch.stack([kx, ky, kz], -1).reshape(-1, 3)              # level voxels (x, y, z) per index
        ctx["fr"] = correlation_reference(ctx["fr"])
        if exact:
            ctx["fr2"] = correlation_reference(ctx["fr2"])
        self._ctxs[exact] = ctx
        return ctx

    def search(self, R: torch.Tensor, c_ref: torch.Tensor, max_px: float = 0.0, exact: bool = True,
               *, scores_only: bool = False) -> tuple:
        """For each R (n, 3, 3): mov turned about its centre of mass, its centre put at every voxel of the box at once
        (by FFT); the best position per rotation. exact: the local correlation of scores (the grid padded: nothing
        wraps round onto the reference); otherwise, to shortlist rotations at the cost of one cross-correlation, the
        same numerator over the reference's variance under a sphere about mov's centre (the same for every rotation).
        With max_px, positions within that distance (full-grid voxels) of the reference's centre of mass only.
        Returns the scores and the translations u (n, 3) at the peaks. A rotation shortlist needs only
        the scores and receives None for the translations."""
        s, nb = self.s, self.nb
        R = R.to(self.ref.device)
        ctx = self._ctx(exact)
        d_all = ctx["d"]
        ok = (d_all.abs() <= nb // 2 - 1).all(1)                            # mov's centre inside the box
        if max_px:
            near = (d_all * s - c_ref[None]).norm(dim=1)
            ok &= near <= max(max_px, float(near[ok].min()))
        idx = torch.nonzero(ok).squeeze(1)
        peaks = []
        scores = []
        per = self._batch((40.0 if exact else 24.0) * ctx["N"] ** 3)
        # Keep padded exact FFTs small. The more numerous unpadded
        # transforms need larger batches for throughput.
        if gpu.nvidia_arch(R.device) is not None and not torch.are_deterministic_algorithms_enabled():
            per = min(per, 32 if exact else 192)
        for i in range(0, len(R), per):
            Ri = R[i:i + per]
            v, j = self._translation_peaks(Ri, exact, ctx, idx)
            scores.append(v)
            if not scores_only:
                peaks.append(j)
        values = torch.cat(scores)
        if scores_only:
            return values, None
        # Gather the winning positions only, then transform them in one batch.
        p = d_all[idx[torch.cat(peaks)]] * s
        u = self.c_mov[None] - (R @ (p - c_ref[None])[:, :, None]).squeeze(-1)
        return values, u

    def shift(self, R: torch.Tensor, u: torch.Tensor, c_ref: torch.Tensor, max_px: float) -> torch.Tensor:
        """The translation (full-grid voxels, x y z) that best moves mov (at R, u) onto the reference: the peak of the
        cross-correlation of mov centred under its envelope within SHIFT_PX level voxels (and max_px), sub-voxel by a
        parabola per axis; _refine keeps it only when the local correlation rises."""
        s, nb = self.s, self.nb
        t = (c_ref / s) - R.T @ (u / s)
        a, w = self._rotated(R[None], t[None])
        _, yc, _, _ = self._stats(a, w)
        if not hasattr(self, "_shift_fft"):
            self._shift_fft = torch.fft.rfftn(self.r)
        cc = torch.fft.irfftn(self._shift_fft * torch.fft.rfftn(yc.reshape(nb, nb, nb)).conj(), s=(nb,) * 3)
        return self._peak(cc, min(max_px / s, self.SHIFT_PX))


def _distinct_rotations(cand: torch.Tensor, cos_min: float, short: int) -> torch.Tensor:
    """Greedy rotation shortlist, in descending score order."""
    dev = cand.device
    kept = torch.zeros(len(cand), dtype=torch.bool, device=dev)
    if not len(cand):
        return kept
    alive = torch.ones(len(cand), dtype=torch.bool, device=dev)
    for _ in range(min(short, len(cand))):
        if gpu.uses_cuda(dev):
            # Stay on device. When no candidates survive, argmax returns
            # zero, which was already selected on the first iteration.
            j = alive.to(torch.int8).argmax().reshape(1)
        else:
            j = torch.nonzero(alive).flatten()[:1]
            if not len(j):
                break
        kept.index_fill_(0, j, True)
        tr = (cand.index_select(0, j) * cand).sum((1, 2))
        alive &= (tr - 1) / 2 < cos_min
    return kept


def _global(lv: _Level, step_deg: float, keep: int, max_px: float, short: int = 200):
    """Distinct starting poses. A part searches translations, a masked map starts at its centre of mass."""
    Rs = _rotation_grid(step_deg, lv.ref.device)
    if isinstance(lv, _Part):
        # Shortlist rotations at least 1.5 steps apart before the padded translation search.
        sc, _ = lv.search(Rs, lv.c_ref, max_px, exact=False, scores_only=True)
        cand = Rs[torch.argsort(sc, descending=True)[:20 * short]]
        Rs = cand[_distinct_rotations(cand, math.cos(math.radians(1.5 * step_deg)), short)]
        sc, positions = lv.search(Rs, lv.c_ref, max_px, exact=True)
        order = torch.argsort(sc, descending=True)
    else:
        centre = _com(lv.mov) * lv.s
        positions = centre.expand(len(Rs), 3)
        sc = lv.scores(Rs, centre, lv.c_ref)
        order = torch.topk(sc, min(keep * 20, len(sc))).indices
    out = []
    for j in order.tolist():
        if all(rotation_angle(Rs[j].T @ Rs[k]) > 2 * step_deg for k in out):
            out.append(j)
        if len(out) == keep:
            break
    return [(Rs[j], positions[j]) for j in out]


def align_maps(mov, ref, apix: float, check_hand: bool = True, mask=None, res_a: float = 0.0, apix_mov: float = 0.0,
               local: bool = False, max_angle_deg: float = 10.0, max_shift_a: float = 0.0, step_deg: float = 6.0,
               log=print) -> dict:
    """Align map mov to map ref (apix; mov at apix_mov if different: resampled to ref's grid first).

    Returns aligned (mov in ref's frame), R (3, 3) and t_a (x, y, z in A) with aligned(x) = mov_h(R (x - t)) (mov_h:
    mov, hand-flipped when flipped), flipped, score (NCC of the low-passed maps in the mask, finest level), score_coarse
    / score_other_hand (this hand's / the other's search score at the search level, where the hand is chosen: without
    a mask the local correlation of _Part, else the NCC), angle_deg (of R), and the FSC of aligned vs ref (unmasked, and
    masked by mask). mask: a mask on ref's grid for the scores and the masked FSC; with a mask, or local, the search
    places mov's centre of mass on the reference's (the mask's) and scores the NCC in the mask. res_a: low-pass of the
    comparison (0: 2.2 x the working pixel). local: no global search (maps already within max_angle_deg). max_shift_a:
    without a mask, the global search's positions within this distance of the reference's centre of mass; the largest
    translation of each local step (0: anywhere in the box; a quarter of the box per step)."""
    t0 = time.perf_counter()
    dev = _dev()
    r = _tensor(ref, dev)
    n = r.shape[0]
    m0 = _tensor(mov, dev)
    if apix_mov and abs(apix_mov - apix) > 1e-4 * apix or m0.shape[0] != n:
        m0, _ = resample(m0, apix_mov or apix, apix, n)
    mk = None if mask is None else _tensor(mask, dev).clamp(0, 1)
    if not math.isfinite(max_shift_a) or max_shift_a < 0:
        raise ValueError(f"max_shift_a {max_shift_a}: a distance in A (0: no limit)")
    max_px = (max_shift_a / apix) if max_shift_a else n / 4
    part = mk is None and not local              # the search for a part anywhere in the box (else as before)
    hands = [False, True] if (check_hand and not local) else [False]
    resize = _alignment_resize((64, 160) if local else (48, 64, 160))

    def level(m: torch.Tensor, side: int, centre: torch.Tensor | None) -> _Level:
        if part:
            return _Part(m, r, min(n, side), apix, res_a, centre, resize)
        return _Level(m, r, min(n, side), apix, res_a, mk, centre, resize)

    results = []
    for flip in hands:
        m = flip_hand(m0) if flip else m0
        if local:
            c_ref = torch.zeros(3, device=dev) if mk is None else _com(mk)
            steps = [max(1.0, max_angle_deg / 4), 1.0, 0.5]
            best = _refine(level(m, 64, c_ref), torch.eye(3, device=dev), c_ref.clone(), c_ref, steps, max_px)
        else:
            lv0 = level(m, 48, None)
            c_ref = lv0.c_ref
            starts = _global(lv0, step_deg, keep=4, max_px=max_px if max_shift_a else 0.0)
            lv1 = lv0 if n <= 48 else level(m, 64, c_ref)
            cands = []
            for R, u0 in starts:
                R2, u2, _ = _refine(lv0, R, u0, c_ref, [step_deg / 2], max_px, n_rep=2)
                cands.append(_refine(lv1, R2, u2, c_ref, [step_deg / 4, step_deg / 8], max_px))
            best = max(cands, key=lambda c: c[2])
            del lv0, lv1
        results.append((flip, m, c_ref, best))
    results.sort(key=lambda x: -x[3][2])
    flip, m, c_ref, (R, u, sc) = results[0]
    other = results[1][3][2] if len(results) > 1 else None
    # final steps on the finest copies (~2 A or the full grid)
    lvf = level(m, 160, c_ref)
    resize = results = None
    R, u, sc_f = _refine(lvf, R, u, c_ref, [0.4, 0.2, 0.1], max_px, n_rep=3)
    if part:
        sc_f = float(_Level.scores(lvf, R[None], u, c_ref)[0])          # the NCC in the mask, as reported before
    del lvf
    t_px = c_ref - R.T @ u
    aligned = transform_map(m, R, t_px)
    f = map_fsc(aligned, r, apix, mk)
    out = dict(aligned=aligned, R=R.cpu(), t_a=(t_px * apix).cpu(), flipped=bool(flip), score=round(sc_f, 4),
               score_coarse=round(sc, 4), score_other_hand=None if other is None else round(other, 4),
               angle_deg=round(rotation_angle(R.cpu()), 3), seconds=round(time.perf_counter() - t0, 1), **f)
    log(f"[voltools] aligned: {'hand flipped, ' if flip else ''}rotation {out['angle_deg']:.2f} deg, shift "
        f"{np.round(out['t_a'].numpy(), 2).tolist()} A, score {sc_f:.3f}"
        + (f" (hands at the search level: this {sc:.3f}, other {other:.3f})" if other is not None else "")
        + f"; FSC 0.5 at {f['fsc_0.5_a']} A, 0.143 at {f['fsc_0.143_a']} A ({out['seconds']} s)")
    return out


# --------------------------------------------------------------------------------------------- composite
def composite_weights(masks: list, n: int | None = None, dev=None) -> tuple[torch.Tensor, list]:
    """Partition-of-unity weights: (consensus weight, [weight of each focused map]); they sum to one everywhere."""
    ws = [_tensor(m, dev).clamp(0, 1) for m in masks]
    tot = torch.stack(ws).sum(0)
    norm = tot.clamp_min(1.0)
    return (1 - tot).clamp_min(0), [w / norm for w in ws]


def _match_scale(v: torch.Tensor, ref: torch.Tensor, w: torch.Tensor) -> float:
    """Scale of v to ref by the density inside the mask w (each above its box-edge level): blurring keeps the
    integrated density, so a consensus blurred in the flexible region still gives the right scale (a least-squares
    fit of the voxel values was biased low by the blur: 0.89 of the true scale in the test)."""
    a = ((v - edge_value(v)) * w).sum()
    b = ((ref - edge_value(ref)) * w).sum()
    return float(b / a) if float(a) > 0 else 1.0


def composite_map(consensus, local_maps: list, local_masks: list, apix: float = 1.0, consensus_halves=None,
                  local_halves=None, match_scale: bool = True, log=print) -> dict:
    """The consensus and K focused maps (same grid, the consensus frame) stitched with partition-of-unity weights
    (w_k = mask_k, w_0 = 1 - sum w_k; overlaps averaged). match_scale: each focused map (and its halves) scaled to the
    consensus over its mask first. consensus_halves / local_halves: (h1, h2) per map -> composite halves.
    Returns map, half1, half2 (or None), weights (consensus, per map), scales."""
    dev = _dev()
    c = _tensor(consensus, dev)
    maps = [_tensor(v, dev) for v in local_maps]
    if len(maps) != len(local_masks):
        raise ValueError(f"{len(maps)} focused maps but {len(local_masks)} masks")
    for v in maps:
        if v.shape != c.shape:
            raise ValueError(f"focused map {tuple(v.shape)} is not on the consensus grid {tuple(c.shape)}")
    w0, ws = composite_weights(local_masks, dev=dev)
    scales = [(_match_scale(v, c, w) if match_scale else 1.0) for v, w in zip(maps, ws)]
    out = w0 * c
    for v, w, s in zip(maps, ws, scales):
        out = out + w * (s * v)
    halves = [None, None]
    if consensus_halves is not None and local_halves is not None and all(h is not None for h in local_halves):
        for h in range(2):
            hv = w0 * _tensor(consensus_halves[h], dev)
            for lh, w, s in zip(local_halves, ws, scales):
                hv = hv + w * (s * _tensor(lh[h], dev))
            halves[h] = hv
    log(f"[voltools] composite of the consensus and {len(maps)} focused map(s); scales "
        + ", ".join(f"{s:.3f}" for s in scales) + "; share of the box per map "
        + ", ".join(f"{float(w.mean()) * 100:.1f}%" for w in [w0] + ws))
    return dict(map=out, half1=halves[0], half2=halves[1], weights=(w0, ws), scales=scales)


# --------------------------------------------------------------------------------------------- shift, crop, filter
def shift_map(vol, d_px, mode: str = "fourier", dev=None) -> torch.Tensor:
    """The map's density moved by d (voxels, x y z), box and pixel size kept: out(r) = vol(r - d), so density at r0
    lands at r0 + d. mode fourier: an exact sub-voxel phase ramp (periodic: what leaves one face comes in at the
    other); roll: whole voxels (d rounded), no interpolation, also periodic. On dev (None: the default GPU, if any)."""
    v = _tensor(vol, dev)
    d = [float(x) for x in d_px]
    if mode == "roll":
        k = [int(round(x)) for x in d]
        return torch.roll(v, shifts=(k[2], k[1], k[0]), dims=(0, 1, 2))
    if mode != "fourier":
        raise ValueError(f"shift_mode {mode!r}: fourier or roll")
    n = v.shape
    kz = torch.fft.fftfreq(n[0], device=v.device)
    ky = torch.fft.fftfreq(n[1], device=v.device)
    kx = torch.fft.rfftfreq(n[2], device=v.device)
    ph = (torch.exp(-2j * math.pi * kz * d[2])[:, None, None] * torch.exp(-2j * math.pi * ky * d[1])[None, :, None]
          * torch.exp(-2j * math.pi * kx * d[0])[None, None, :])
    return torch.fft.irfftn(torch.fft.rfftn(v) * ph, s=n)


def auto_level(vol, dev=None) -> float:
    """A contour level above the solvent: the box faces' mean + max(5 x their sd, 0.15 x (peak - that mean))."""
    v = _tensor(vol, dev)
    f = torch.cat([v[0].reshape(-1), v[-1].reshape(-1), v[:, 0].reshape(-1), v[:, -1].reshape(-1),
                   v[:, :, 0].reshape(-1), v[:, :, -1].reshape(-1)])
    m, sd = float(f.mean()), float(f.std())
    return m + max(5 * sd, 0.15 * (float(v.max()) - m))


def body_mask(vol, mask=None, level: float | None = None, dev=None) -> torch.Tensor:
    """The voxels that hold the particle: mask > 0.5 when a mask is given, else the density above level (None:
    auto_level, the solvent's noise left out). On dev (None: the default GPU, if any)."""
    v = _tensor(vol, dev)
    if mask is not None:
        return _tensor(mask, v.device) > 0.5
    return v > (auto_level(v, v.device) if level is None else level)


def edge_report(body: torch.Tensor, d_px, margin_px: float) -> dict:
    """Where the particle's voxels (body) go when moved by d (voxels, x y z) in a periodic box: the share that wraps
    round to the other side, and the share that ends within margin_px of a face (wrapped ones not counted)."""
    idx = torch.nonzero(body).float()                       # (z, y, x)
    out = dict(voxels=int(len(idx)), wrapped=0.0, near_edge=0.0)
    if not len(idx):
        return out
    n = torch.tensor(body.shape, dtype=torch.float32, device=idx.device)
    new = idx + torch.tensor([d_px[2], d_px[1], d_px[0]], dtype=torch.float32, device=idx.device)
    wrapped = ((new < -0.5) | (new > n - 0.5)).any(1)
    near = (~wrapped) & ((new < margin_px - 0.5) | (new > n - 0.5 - margin_px)).any(1)
    out.update(wrapped=round(float(wrapped.float().mean()), 4), near_edge=round(float(near.float().mean()), 4))
    return out


def parse_point(text) -> tuple:
    """"x, y, z" (A from the map's corner) -> three floats."""
    try:
        p = tuple(float(x) for x in re.split(r"[\s,;]+", str(text).strip()) if x)
    except ValueError:
        p = ()
    if len(p) != 3:
        raise ValueError(f"point {text!r}: write x, y, z in A from the map's corner (e.g. 120, 120, 96)")
    return p


def centre_of(vol, how: str, apix: float, mask=None, point: str = "") -> tuple[torch.Tensor, str]:
    """A point of the map (x, y, z voxels from the centre voxel n // 2) and its description: "com" the centre of mass of
    the density above the contour (auto_level), "mask" the mask's weighted centre, "point" a point given as "x, y, z"
    in A from the map's corner (voxel i at i x apix, as the fulcrum picker and ChimeraX show a map at the origin),
    "none" the box centre."""
    v = _tensor(vol)
    n = v.shape[0]
    how = (how or "none").strip().lower()
    r = _points(n, v.device)
    if how in ("none", "", "box"):
        return torch.zeros(3, device=v.device), "the box centre"
    if how == "com":
        w = ((v - edge_value(v)) * body_mask(v)).clamp_min(0).reshape(-1, 1)
        if float(w.sum()) <= 0:
            raise ValueError("centre_on com: no density above the contour")
        return (w * r).sum(0) / w.sum(), "the centre of mass of the density above the contour"
    if how == "mask":
        if mask is None:
            raise ValueError("centre_on mask: give a mask (mask), or use a map whose job has one")
        w = _tensor(mask, v.device).clamp(0, 1).reshape(-1, 1)
        if float(w.sum()) <= 0:
            raise ValueError("centre_on mask: the mask is empty")
        return (w * r).sum(0) / w.sum(), "the mask's centre"
    if how == "point":
        p = parse_point(point)
        return (torch.tensor(p, dtype=torch.float32, device=v.device) / apix - n // 2,
                f"the point {', '.join(f'{x:g}' for x in p)} A from the map's corner")
    raise ValueError(f"centre_on {how!r}: none, com, mask or point")


def crop_pad(vol, b: int, c_px=None, mode: str = "fourier") -> torch.Tensor:
    """A b^3 box about the point c (voxels x y z from the centre voxel; None: the centre), pixel size kept: out(r) =
    vol(r + c), the point c at the new centre voxel b // 2. The map is padded with its edge value first, so neither a
    larger box nor an off-centre point brings density wrapped from the other side."""
    v = _tensor(vol)
    n = v.shape[0]
    c = [0.0, 0.0, 0.0] if c_px is None else [float(x) for x in c_px]
    m = max(n, b + 2 * int(math.ceil(max(abs(x) for x in c))) + 2)
    big = window(v, m, edge_value(v)) if m > n else v
    if any(abs(x) > 1e-6 for x in c):
        big = shift_map(big, [-x for x in c], mode)
    return window(big, b, edge_value(v))


def filter_map(vol, apix: float, res_a: float = 0.0, bfactor: float = 0.0, edge_shells: float = 2.0) -> torch.Tensor:
    """The map times exp(-B s^2 / 4) (s in 1/A: B < 0 sharpens, B > 0 blurs, as RELION's and Sharpen's B) and, with
    res_a, a low-pass at 1 / res_a with a raised-cosine edge edge_shells Fourier shells wide (centred there)."""
    v = _tensor(vol)
    from .mapfilter import finite_map, sharpening_gain
    finite_map(v)
    if not math.isfinite(apix) or apix <= 0 or not math.isfinite(res_a) or res_a < 0 or edge_shells <= 0:
        raise ValueError("invalid pixel size, low-pass resolution or edge width")
    n = v.shape
    kz = torch.fft.fftfreq(n[0], d=apix, device=v.device)
    ky = torch.fft.fftfreq(n[1], d=apix, device=v.device)
    kx = torch.fft.rfftfreq(n[2], d=apix, device=v.device)
    s2 = kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2
    w = torch.ones_like(s2)
    if res_a and res_a > 0:
        k0, dk = 1.0 / res_a, edge_shells / (n[0] * apix)
        w = w * (0.5 + 0.5 * torch.cos(math.pi * ((s2.sqrt() - (k0 - dk / 2)) / dk).clamp(0, 1)))
    w = sharpening_gain(s2, bfactor, w)
    return finite_map(torch.fft.irfftn(torch.fft.rfftn(v) * w, s=n))


def symmetrize_map(vol, sym: str) -> tuple[torch.Tensor, list]:
    """The map averaged over a user-given point group about the box centre (RELION's axes: Cn about z, the Dn 2-fold
    about x, T / O / I as abinitio.symmetry_ops): out(x) = mean_g vol(g x), each copy trilinear on a 2x Fourier-
    upsampled map (transform_map). Also the correlation of each operator's copy with the map over the density above
    the contour: how well the map already holds that symmetry (near 1 for every operator). It is never looked for."""
    from .abinitio import symmetry_ops
    v = _tensor(vol)
    ops = symmetry_ops(sym)
    if len(ops) < 2:
        raise ValueError("symmetrize: give a point group with more than one operator (C2 ... I); C1 is no symmetry")
    body = body_mask(v)
    a = v[body] - v[body].mean()
    acc = torch.zeros_like(v)
    ccs = []
    src = upsampled_copy(v)             # (one copy, one interpolation grid for every operator)
    for g in ops:
        cp = v if torch.allclose(g, torch.eye(3)) else transform_map(v, g.to(v.device), src=src)
        acc += cp
        b = cp[body] - cp[body].mean()
        ccs.append(round(float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12)), 4))
    return acc / len(ops), ccs


def fit_scale(a, b, w=None) -> tuple[float, float]:
    """Least-squares s, o with a ~ s b + o (over the weights w, else every voxel)."""
    ta = _tensor(a).reshape(-1)
    ta = ta.to(gpu.wide(ta))                                   # (float32 on MPS)
    tb = _tensor(b, ta.device).reshape(-1).to(ta.dtype)
    ww = torch.ones_like(ta) if w is None else _tensor(w, ta.device).reshape(-1).to(ta.dtype).clamp(0, 1)
    sw = ww.sum().clamp_min(1e-12)
    ma, mb = (ww * ta).sum() / sw, (ww * tb).sum() / sw
    var = (ww * (tb - mb) ** 2).sum()
    s = float((ww * (ta - ma) * (tb - mb)).sum() / var.clamp_min(1e-30))
    return s, float(ma - s * mb)


PROTEIN_A3_PER_DA = 1.21           # A^3 per dalton of protein (density ~1.37 g / cm^3)


def map_statistics(vol, apix: float, contour: float = 0.0, mass_kda: float = 0.0, mask=None) -> dict:
    """Mean, sd, RMS, the box faces' (solvent) mean and sd, the levels at 1-6 sd above the mean with the volume each
    encloses (A^3, and the protein mass that volume would hold at PROTEIN_A3_PER_DA), the volume at a given contour
    (0: auto_level), and with mass_kda the level enclosing that mass's expected volume."""
    v = _tensor(vol)
    vox = apix ** 3
    flat = v.reshape(-1)
    mean, sd = float(flat.mean()), float(flat.std())
    f = torch.cat([v[0].reshape(-1), v[-1].reshape(-1), v[:, 0].reshape(-1), v[:, -1].reshape(-1),
                   v[:, :, 0].reshape(-1), v[:, :, -1].reshape(-1)])
    out = dict(mean=mean, sd=sd, rms=float(flat.pow(2).mean().sqrt()), min=float(flat.min()), max=float(flat.max()),
               edge_mean=float(f.mean()), edge_sd=float(f.std()), box=int(v.shape[0]), apix=apix)

    def enclosed(level):
        nv = int((flat > level).sum())
        return dict(level=round(level, 6), voxels=nv, volume_a3=round(nv * vox, 1),
                    mass_kda=round(nv * vox / PROTEIN_A3_PER_DA / 1000, 1))
    out["sigma_levels"] = [dict(sigma=k, **enclosed(mean + k * sd)) for k in range(1, 7)]
    lv = float(contour) if contour else auto_level(v)
    out["contour"] = dict(auto=not contour, **enclosed(lv))
    if mask is not None:
        m = _tensor(mask, v.device).reshape(-1) > 0.5
        out["in_mask"] = dict(voxels=int(m.sum()), mean=float(flat[m].mean()) if m.any() else None,
                              sd=float(flat[m].std()) if int(m.sum()) > 1 else None)
    if mass_kda and mass_kda > 0:
        k = int(round(mass_kda * 1000 * PROTEIN_A3_PER_DA / vox))
        if 1 <= k < flat.numel():
            level = float(torch.topk(flat, k).values[-1])
            out["mass_level"] = dict(mass_kda=mass_kda, expected_volume_a3=round(mass_kda * 1000 * PROTEIN_A3_PER_DA, 1),
                                     level=round(level, 6), sigma=round((level - mean) / max(sd, 1e-30), 2))
        else:
            out["mass_level"] = dict(mass_kda=mass_kda, level=None,
                                     note="the expected volume is not between one voxel and the whole box")
    return out


# --------------------------------------------------------------------------------------------- poses with the map
def poses_for(A: torch.Tensor, t_a: torch.Tensor, R=None, c_a=None, flipped: bool = False):
    """Poses (A (n, 3, 3), shifts t (n, 2) in A) moved with their map, so the particles give the same images against
    the new map: new map out(r) = vol_h(R r + c) (r, c in A, x y z; vol_h the z-mirrored map when flipped) ->
    (A' R, t + (A' c)_xy), A' = diag(-1, -1, 1) A diag(-1, -1, 1) when flipped (helical.transform_poses /
    flip_hand_poses). A shift of the density by d (out(r) = vol(r - d)) is R = I, c = -d: t' = t - (A d)_xy."""
    from .helical import flip_hand_poses, transform_poses
    A = flip_hand_poses(A) if flipped else A
    R = torch.eye(3) if R is None else torch.as_tensor(R, dtype=torch.float32).reshape(3, 3)
    c = torch.zeros(3) if c_a is None else torch.as_tensor(c_a, dtype=torch.float32).reshape(3)
    return transform_poses(A, t_a, R, c)


# --------------------------------------------------------------------------------------------- EMDB
EMDB_EBI = "https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-{id}/{sub}/{name}"
# The wwPDB partners mirror the same archive; from a workstation in North America 20 MB of EMD-42593 took 21 s from the EBI
# (1.0 MB/s), 0.9 s from wwPDB (24 MB/s), 0.5 s from RCSB (43 MB/s). The EBI refuses hosts that download heavily, so
# it is the last resort: `_fastest_mirror` times a 1 MB range on the PDBj / RCSB / wwPDB mirrors only (EMDB_PROBED) and
# puts the EBI after them unprobed; its files are fetched only when every other mirror failed.
EMDB_PROBED = ("https://files.pdbj.org/pub/emdb/structures/EMD-{id}/{sub}/{name}",
               "https://files.rcsb.org/pub/emdb/structures/EMD-{id}/{sub}/{name}",
               "https://files.wwpdb.org/pub/emdb/structures/EMD-{id}/{sub}/{name}")
EMDB_MIRRORS = EMDB_PROBED + (EMDB_EBI,)
PROBE_BYTES = 1 << 20


def _download(url: str, path: str, max_bytes: float, timeout: float = 60.0) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "celeris"})
    with netssl.urlopen(req, timeout=timeout) as r:
        size = int(r.headers.get("Content-Length") or 0)
        if size and size > max_bytes:
            raise ValueError(f"{url}: {size / 1e9:.2f} GB, more than the limit of {max_bytes / 1e9:.1f} GB")
        tmp = path + ".part"
        n = 0
        with open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                n += len(chunk)
                if n > max_bytes:
                    raise ValueError(f"{url}: more than {max_bytes / 1e9:.1f} GB")
                f.write(chunk)
    if size and n != size:
        os.remove(tmp)
        raise ValueError(f"{url}: received {n} of {size} bytes")
    pathmap.replace(tmp, path)
    return n


def _probe(url: str, timeout: float = 10.0) -> float:
    """Seconds to read the first PROBE_BYTES of url (inf when it fails)."""
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "celeris", "Range": f"bytes=0-{PROBE_BYTES - 1}"})
        with netssl.urlopen(req, timeout=timeout) as r:
            n = 0
            while n < PROBE_BYTES:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                n += len(chunk)
        return time.perf_counter() - t0 if n else float("inf")
    except Exception:                                # noqa: BLE001 - a mirror that fails is skipped
        return float("inf")


def _fastest_mirror(eid: str, name: str, log=print, sub: str = "map") -> list:
    """EMDB_MIRRORS in the order to try: the probed mirrors (EMDB_PROBED) by how fast each serves the first MB of the
    entry's file sub/name (timed at once), those that fail after them in their listed order, the EBI last and never
    probed - a download reaches it only when every other mirror failed."""
    from concurrent.futures import ThreadPoolExecutor
    urls = [m.format(id=eid, sub=sub, name=name) for m in EMDB_PROBED]
    with ThreadPoolExecutor(len(urls)) as ex:
        t = list(ex.map(_probe, urls))
    order = sorted(range(len(urls)), key=lambda i: (t[i], i))
    if t[order[0]] < float("inf"):
        host = urllib.parse.urlparse(urls[order[0]]).netloc
        log(f"[voltools] EMD-{eid}: downloading from {host} (1 MB in "
            + ", ".join(f"{urllib.parse.urlparse(urls[i]).netloc} {t[i]:.1f} s" if t[i] < float("inf")
                        else f"{urllib.parse.urlparse(urls[i]).netloc} failed" for i in range(len(urls))) + ")")
    return [EMDB_PROBED[i] for i in order] + [m for m in EMDB_MIRRORS if m not in EMDB_PROBED]


MAX_UNPACKED_GB = 24.0              # an EMDB map unpacked (also never closer than 1 GB to a full disk)


def gunzip_limited(src: str, dst: str, limit: float) -> int:
    """src (gzip) unpacked into dst, stopped beyond `limit` bytes or 1 GB short of a full disk (the partial dst
    removed). Returns the bytes written."""
    import gzip
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(dst)) or ".").free - (1 << 30)
    lim, n = min(float(limit), float(max(free, 0))), 0
    try:
        with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
            while True:
                b = fi.read(1 << 20)
                if not b:
                    break
                n += len(b)
                if n > lim:
                    raise ValueError(f"{os.path.basename(src)}: unpacked, more than the limit of {lim / 1e9:.2f} GB "
                                     f"({'free disk' if lim < limit else 'MAX_UNPACKED_GB'})")
                fo.write(b)
    except BaseException:
        if os.path.exists(dst):
            os.remove(dst)
        raise
    return n


def _get_file(eid: str, mirrors, sub: str, name: str, path: str, required: bool, max_gb: float, log=print):
    """One file of EMD-<eid> (sub/name: map/emd_1.map.gz, other/..., masks/emd_1_msk_1.map) from the fastest mirror (the
    others in turn if it fails) into path, unpacked when it is gzipped and checked as an MRC map. Returns {url, bytes,
    shape, apix}; None for an optional file that is not there (required: ValueError)."""
    import mrcfile
    gz = name.lower().endswith(".gz")
    part = path + (".gz" if gz else ".part")
    err, url, nbytes, absent = None, None, 0, False
    for m in mirrors:
        if absent and m not in EMDB_PROBED:          # (a wwPDB mirror said it is absent: the EBI is not asked)
            break
        url = m.format(id=eid, sub=sub, name=name)
        try:
            nbytes = _download(url, part, max_gb * 1e9)
            err = None
            break
        except Exception as e:                       # noqa: BLE001 - next mirror; half maps are often not deposited
            err = e
            if isinstance(e, urllib.error.HTTPError) and e.code == 404:
                absent = True                        # (the mirrors hold the same files; one may lag: the others too)
    if err is not None:
        if required:
            raise ValueError(f"EMD-{eid}: {url} could not be downloaded ({err})") from err
        log(f"[voltools] EMD-{eid}: no {name} ({err})")
        return None
    try:
        if gz:
            gunzip_limited(part, path, MAX_UNPACKED_GB * 1e9)
        else:
            pathmap.replace(part, path)
        with mrcfile.open(path, permissive=True, header_only=True) as f:
            nx, ny, nz = (int(f.header.nx), int(f.header.ny), int(f.header.nz))
            ap = float(f.voxel_size.x)
            per = {0: 1, 1: 2, 2: 4, 3: 4, 4: 8, 6: 2, 12: 2}.get(int(f.header.mode))
            want = 1024 + int(f.header.nsymbt) + nx * ny * nz * (per or 0)
        if not per or nx * ny * nz <= 0 or os.path.getsize(path) < want:      # (a map shorter than its header says)
            raise ValueError(f"{os.path.getsize(path)} bytes, its header announces {want}")
    except Exception as e:                           # noqa: BLE001
        if os.path.exists(path):                     # (no partial map left to be taken for a good one)
            os.remove(path)
        raise ValueError(f"EMD-{eid}: {name} is not a valid {'gzip-compressed ' if gz else ''}MRC map ({e})") from e
    finally:
        if os.path.exists(part):
            os.remove(part)
    log(f"[voltools] EMD-{eid}: {os.path.basename(path)} {nx} x {ny} x {nz} at {ap:.3f} A/px "
        f"({nbytes / 1e6:.1f} MB {'compressed' if gz else 'downloaded'})")
    return dict(url=url, bytes=nbytes, shape=[nz, ny, nx], apix=round(ap, 4))


# --------------------------------------------------------------------------------------------- EMDB files
# An entry's map files (Studio's Open card, `open EMD-N map half1`): the archive's folders - map/ (the primary map), other/
# (half maps, additional maps), masks/ - as listed by the server (names and sizes; the EMDB API's own names can differ:
# EMD-7770's API says emd_7770_additional_1.map.gz, the archive holds emd_7770_additional.map.gz), each annotated from the
# API (its description, unpacked size, box, pixel size, recommended contour). Keys: primary, half1, half2, additionalN, maskN.
EMDB_API = "https://www.ebi.ac.uk/emdb/api/entry/EMD-{id}"
EMDB_FOLDERS = ("map", "other", "masks")
EMDB_FILE_KEY = re.compile(r"^(primary|half[12]|additional\d{1,2}|mask\d{1,2})$")
_MAP_NAME = re.compile(r"\.(map|mrc|ccp4)(\.gz)?$", re.I)
# A row of a folder index: the link, its date, its size - Apache's table (EBI: '... 53M'), Apache's preformatted list
# (PDBj: '<a ...>name</a>   2018-05-22 22:05   53M'), RCSB / wwPDB's table ('... 97.3 MB').
_CELL = r'(?:\s*</td>\s*<td[^>]*>)?'
_INDEX_ROW = re.compile(r'<a href="([^"?/][^"]*)">[^<]*</a>' + _CELL + r'\s*(?:\d{4}-\d\d-\d\d[ T]\d\d:\d\d(?::\d\d)?)?'
                        + _CELL + r'\s*(-|\d[\d.]*(?:\s?(?:[KMGT]i?B?|B|bytes))?)\s*(?=<|$)', re.I)


def _numbered(x):
    """An index entry's sort key: by the number in its name (msk_2 before msk_10), then by name."""
    m = re.search(r"_(\d+)\.(?:map|mrc|ccp4)", x[0])
    return (int(m.group(1)) if m else 0, x[0])


def _get_text(url: str, timeout: float = 20.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "celeris"})
    with netssl.urlopen(req, timeout=timeout) as r:
        return r.read(4 << 20).decode("utf-8", "replace")


def _index_size(t: str):
    """An index's size column ('147M', ' 53M', '4.2K', '812', '97.3 MB', '103 MB', '812 B') -> bytes (approximate), None
    for '-'."""
    t = t.strip().upper().replace(" ", "")
    if not t or t == "-":
        return None
    for suf in ("BYTES", "IB", "B"):
        if t.endswith(suf) and len(t) > len(suf):
            t = t[:-len(suf)]
            break
    k = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}.get(t[-1], 1)
    try:
        return int(float(t.rstrip("KMGT")) * k)
    except ValueError:
        return None


def parse_index(html: str) -> list:
    """The files of a web server's folder index (Apache's table): [(name, bytes or None)], folders left out."""
    # (a file's own name only - letters, digits, '.', '_', '+', '-': it goes into a download URL, never a local path)
    return [(n, _index_size(sz)) for n, sz in ((urllib.parse.unquote(a), b) for a, b in _INDEX_ROW.findall(html or ""))
            if re.fullmatch(r"[\w.+-]{1,200}", n) and not n.startswith(".")]


def _api_maps(d: dict) -> dict:
    """The EMDB API's entry -> {primary: [rec], half: [...], additional: [...], mask: [...]} (each rec: file, label,
    unpacked bytes, shape, apix, contour)."""
    def rec(m):
        if not isinstance(m, dict):
            return None
        dim, ps = m.get("dimensions") or {}, (m.get("pixel_spacing") or {}).get("x") or {}
        cl = (m.get("contour_list") or {}).get("contour") or []
        best = next((c for c in cl if c.get("primary")), cl[0] if cl else None)
        try:
            ap = float(ps.get("valueOf_")) if ps.get("valueOf_") is not None else None
        except (TypeError, ValueError):
            ap = None
        return dict(file=m.get("file"), label=str(m.get("annotation_details") or "").strip(),
                    unpacked=int(m["size_kbytes"]) * 1024 if m.get("size_kbytes") else None,
                    shape=[dim.get("sec"), dim.get("row"), dim.get("col")] if dim else None, apix=ap,
                    contour=float(best["level"]) if best and best.get("level") is not None else None)

    def many(x, k):
        v = (x or {}).get(k) or []
        return [r for r in (rec(m) for m in (v if isinstance(v, list) else [v])) if r and r["file"]]
    i = d.get("interpretation") or {}
    p = rec(d.get("map"))
    return dict(primary=[p] if p and p["file"] else [], half=many(i.get("half_map_list"), "half_map"),
                additional=many(i.get("additional_map_list"), "additional_map"),
                mask=many(i.get("segmentation_list"), "segmentation"))


def emdb_files(emdb_id: str, timeout: float = 20.0, get_text=None, log=print) -> dict:
    """EMD-<id>'s map files: {emdb_id, title, files: [{key, kind (primary | half | additional | mask), n (1-based within
    its kind), name, sub (the archive's folder), bytes (the download, from the folder's index; None: not listed),
    unpacked (bytes, from the API), label, shape [z, y, x], apix, contour}]}. The folders' indexes name the files (the
    mirrors in turn); without any, the API's names. get_text(url) -> str (tests: no network)."""
    import json
    get_text = get_text or (lambda u: _get_text(u, timeout))
    eid = str(emdb_id).upper().replace("EMD-", "").replace("EMD_", "").strip()
    if not re.fullmatch(r"\d{3,6}", eid):
        raise ValueError(f"EMDB id {emdb_id!r}: expected digits (e.g. 11638 or EMD-11638)")
    try:
        d = json.loads(get_text(EMDB_API.format(id=eid)))
    except Exception as e:                           # noqa: BLE001 - the folders alone
        log(f"[voltools] EMD-{eid}: the EMDB API did not answer ({e})")
        d = {}
    api = _api_maps(d if isinstance(d, dict) else {})
    listed = {}
    for sub in EMDB_FOLDERS:
        answered = False                             # (a wwPDB mirror answered - a page or 404: the EBI is not asked)
        for m in EMDB_MIRRORS:
            if answered and m not in EMDB_PROBED:
                break
            try:
                rows = parse_index(get_text(m.format(id=eid, sub=sub, name="")))
            except urllib.error.HTTPError as e:
                if e.code == 404:                    # (no such folder: an entry without masks; or a mirror behind)
                    answered = True
                    listed.setdefault(sub, [])
                continue
            except Exception:                        # noqa: BLE001 - the next mirror
                continue
            answered = True
            if rows:                                 # (a page without any file row: the next mirror's)
                listed[sub] = [x for x in rows if _MAP_NAME.search(x[0])]
                break
    pre = f"emd_{eid}"
    found = {"primary": [], "half": [], "additional": [], "mask": []}
    if any(listed.values()):                         # (folders that answered with files; none: the API's names)
        for name, size in listed.get("map", []):
            if name.lower() in (f"{pre}.map.gz", f"{pre}.map"):
                found["primary"].append(("map", name, size))
        for name, size in sorted(listed.get("other", []), key=_numbered):
            low = name.lower()
            if "half_map" in low:
                found["half"].append(("other", name, size))
            elif "additional" in low:
                found["additional"].append(("other", name, size))
        for name, size in sorted(listed.get("masks", []), key=_numbered):
            found["mask"].append(("masks", name, size))
    else:                                            # (no index: the API's own names)
        for kind, sub in (("primary", "map"), ("half", "other"), ("additional", "other"), ("mask", "masks")):
            found[kind] = [(sub, r["file"], None) for r in api[kind]]
    out = []
    for kind in ("primary", "half", "additional", "mask"):
        for k, (sub, name, size) in enumerate(found[kind]):
            # (the API's record: by name, else by place in its list - its names can differ from the archive's)
            a = next((r for r in api[kind] if r["file"] == name), api[kind][k] if k < len(api[kind]) else {})
            # (the number the archive gives it - msk_2 stays mask 2 beside msk_10 -, else its place)
            m = re.search({"half": r"half_map_(\d+)", "additional": r"additional_(\d+)", "mask": r"msk_(\d+)"}.get(kind, r"^$"), name)
            n = int(m.group(1)) if m else k + 1
            if any(x["kind"] == kind and x["n"] == n for x in out):
                n = max(x["n"] for x in out if x["kind"] == kind) + 1
            key = "primary" if kind == "primary" else f"{kind}{n}"
            out.append(dict(key=key, kind=kind, n=n, name=name, sub=sub, bytes=size, unpacked=a.get("unpacked"),
                            label=a.get("label") or "", shape=a.get("shape"), apix=a.get("apix"),
                            contour=a.get("contour")))
    title = str((d.get("admin") or {}).get("title") or "").strip() if isinstance(d, dict) else ""
    if not out:
        raise ValueError(f"EMD-{eid}: no map files found (no such entry, or the archive did not answer)")
    return dict(emdb_id=eid, title=title, files=out)


def fetch_emdb_file(emdb_id: str, key: str, path: str, listing: dict | None = None, max_gb: float = 4.0,
                    log=print) -> dict:
    """One map file of EMD-<id> (key: primary, half1, half2, additionalN, maskN; listing: emdb_files' answer, fetched
    when not given) downloaded, unpacked and checked into path. Returns {file (the listing's entry), url, bytes, shape,
    apix}."""
    eid = str(emdb_id).upper().replace("EMD-", "").replace("EMD_", "").strip()
    key = str(key or "primary").lower().replace(" ", "")
    if not EMDB_FILE_KEY.match(key):
        raise ValueError(f"EMD-{eid}: '{key}' is not a map of an entry (primary, half1, half2, additional N, mask N)")
    listing = listing or emdb_files(eid, log=log)
    f = next((x for x in listing["files"] if x["key"] == key), None)
    if f is None:
        have = ", ".join(x["key"] for x in listing["files"])
        raise ValueError(f"EMD-{eid} has no {key} (its maps: {have})")
    mirrors = _fastest_mirror(eid, f["name"], log=log, sub=f["sub"])
    r = _get_file(eid, mirrors, f["sub"], f["name"], path, True, max_gb, log)
    return dict(r, file=f)


def fetch_emdb(emdb_id: str, out_dir: str, halves: bool = True, max_gb: float = 4.0, log=print) -> dict:
    """Download EMD-<id>'s primary map (and its half maps when deposited) over HTTPS (_fastest_mirror: the EBI last), check the gzip
    stream and the MRC header, and write emd_<id>.mrc (+ emd_<id>_half_map_{1,2}.mrc). Returns paths, apix, box."""
    eid = str(emdb_id).upper().replace("EMD-", "").replace("EMD_", "").strip()
    if not eid.isdigit():
        raise ValueError(f"EMDB id {emdb_id!r}: expected digits (e.g. 11638 or EMD-11638)")
    os.makedirs(out_dir, exist_ok=True)
    files = [("map", f"emd_{eid}.map.gz", f"emd_{eid}.mrc", True)]
    if halves:
        files += [("other", f"emd_{eid}_half_map_{h}.map.gz", f"emd_{eid}_half_map_{h}.mrc", False) for h in (1, 2)]
    out = dict(emdb_id=eid, files={})
    mirrors = _fastest_mirror(eid, files[0][1], log=log)

    def get(entry):
        sub, name, dst, required = entry
        r = _get_file(eid, mirrors, sub, name, os.path.join(out_dir, dst), required, max_gb, log)
        return None if r is None else (dst, r)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(len(files)) as ex:      # the map and both half maps at once
        done = list(ex.map(get, files))
    for r in done:
        if r is not None:
            out["files"][r[0]] = r[1]
    return out


# --------------------------------------------------------------------------------------------- the job
OPERATIONS = ("flip_hand", "resample", "align", "composite", "fetch_emdb", "shift", "crop_pad", "filter", "invert",
              "arithmetic", "symmetrize", "stats", "local_scale", "amplify", "attenuate")
# operations whose map is for viewing only (localscale.py): no half maps are written and the summary says so
DISPLAY_OPS = ("local_scale", "amplify", "attenuate")
DISPLAY_NOTE = ("Modified for display: this map shows weak regions at a level closer to (amplify) or further from "
                "(attenuate) the strongest region's. It holds no information the input map lacks. Do not use it for "
                "refinement, FSC, local resolution or validation; use the input map for those.")
SCALE_NOTE = ("The local scale of the map (0 - 1): each region's level against the strongest region's, on a low-passed "
              "copy. A partly occupied or flexible region reads low. For viewing only, not a resolution or an "
              "occupancy measurement.")
SHIFT_UNITS = ("A", "px")
SHIFT_MODES = ("fourier", "roll")
CENTRE_ON = ("none", "com", "mask", "point")
ARITH = ("subtract", "add", "match")
RIGID = ("shift", "crop_pad", "align")     # operations that move the map rigidly: move_poses moves the poses with it
# operations that do one thing to each half map on its own, the same for both: the job carries the half-set record of
# the job its half maps came from (validation.inherited) and says what it did. arithmetic (the halves with another
# map's halves - two splits unless one lineage; match returns the reference's) and composite (halves of several
# refinements stitched together) do not: not assessed. fetch_emdb and map_path have no job behind them.
HALVES_KEPT = dict(
    flip_hand="Both halves mirrored alike (hand flipped).",
    resample="Both halves resampled alike to the new pixel size / box.",
    align="Both halves moved by the one rigid transform found for the map (and resampled to the reference's grid).",
    shift="Both halves shifted alike.",
    crop_pad="Both halves cropped / padded alike.",
    filter="Both halves filtered with one filter (low-pass / B-factor).",
    invert="Both halves' contrast inverted.",
    symmetrize="Each half symmetrised on its own ({sym}): their FSC is that of the symmetrised halves, not the crossing "
               "the record tested.",
    stats="The halves are unchanged (statistics of the map only).")
# (map inputs take every job that holds a map: jobinputs.HOLDS, read by job_maps)


@dataclass
class VolumeToolsSettings:
    operation: str = "flip_hand"    # flip_hand: mirror the map (z about the centre voxel); resample: to apix / box;
                                    # align: onto the reference map (rotation, shift, hand); composite: the map with
                                    # the focused maps of LocalRefine jobs (locals); fetch_emdb: a map from the EMDB;
                                    # shift: move the density in its box; crop_pad: a new box about a point; filter:
                                    # low-pass / B-factor; invert: contrast; arithmetic: with the reference map;
                                    # symmetrize: average over a given point group; stats: levels and volumes
    map_path: str = ""              # an .mrc file instead of the map input (absolute, or relative to the project)
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    apix: float = 0.0               # resample: new pixel size (A); 0: unchanged. align: the reference's grid is used
    box: int = 0                    # resample: new box (px); 0: the same field of view. crop_pad: the new box (px)
    reference_path: str = ""        # align / arithmetic: an .mrc file instead of the reference input
    check_hand: bool = True         # align: also try the mirrored map and keep the better hand
    local: bool = False             # align: maps already close (within max_angle_deg): local search only
    max_angle_deg: float = 10.0     # ... the local search's range
    mask: str = ""                  # align: a MaskCreate job or .mrc (on the reference) for the scores and a masked FSC;
                                    # shift / crop_pad centre_on mask: the mask whose centre is used (empty: the map's
                                    # own); arithmetic: where the scale is fitted; stats: values inside it
    maps: tuple = ()                # align: more maps aligned onto the same reference, each into a job of its own
                                    # (numbers or "job:class")
    shift_x: float = 0.0            # shift: move the map's density along x (in shift_units; + = towards higher x)
    shift_y: float = 0.0            # shift: ... along y
    shift_z: float = 0.0            # shift: ... along z (e.g. -20 with shift_units A: 20 A lower than it was)
    shift_units: str = "A"          # shift: A (angstroms) or px (voxels of the map)
    shift_mode: str = "fourier"     # shift / crop_pad: fourier = exact sub-voxel phase shift (periodic: density that
                                    # leaves one face comes in at the other); roll = whole voxels (rounded), no
                                    # interpolation, also periodic
    centre_on: str = "none"         # shift / crop_pad: none; com (centre of mass of the density above the contour),
                                    # mask (its centre), point (centre_point) - that point goes to the box centre and
                                    # shift_x / _y / _z are added after it
    centre_point: str = ""          # centre_on point: "x, y, z" in A from the map's corner (picked on the map)
    edge_margin_a: float = 10.0     # shift / crop_pad: warn when density above the contour comes this close to the
                                    # box edge, or wraps round to the other side
    move_poses: bool = True         # shift / crop_pad / align: also write the poses of the map's particles (its own
                                    # refinement's) moved with it, so a refinement, Reconstruct or a re-centred Extract
                                    # continues in the new frame. On by default (a shifted map
                                    # without its particles' centres cannot be refined further); ignored - stored off - for the
                                    # other operations and for a map with no particles behind it (an imported map)
    filter_res_a: float = 0.0       # filter: low-pass to this resolution (A), raised-cosine edge; 0: none
    bfactor: float = 0.0            # filter: B-factor (A^2) as exp(-B s^2 / 4): negative sharpens, positive blurs
    arith: str = "subtract"         # arithmetic: subtract (map - reference), add (map + reference), match (the
                                    # reference scaled to the map)
    arith_scale: bool = True        # arithmetic: the reference scaled and offset to the map by least squares first
                                    # (inside mask, else over the maps' density above the contour)
    sym: str = "C1"                 # symmetrize: the point group imposed (Cn, Dn, T, O, I in RELION's axes about the
                                    # box centre); given by you, never applied unless the user states it
    contour: float = 0.0            # stats: the level whose enclosed volume is reported (0: above the solvent)
    mass_kda: float = 0.0           # stats: the particle's mass (kDa): the level enclosing its expected volume
    locals: tuple = ()              # composite: LocalRefine jobs (numbers) whose maps are stitched into the map
    local_masks: tuple = ()         # composite: a mask per local map (MaskCreate job or .mrc); empty: each job's mask
    match_scale: bool = True        # composite: scale each focused map to the consensus over its mask first
    align_locals: bool = False      # composite: align each focused map to the consensus within its mask first (local)
    halves: bool = True             # apply the operation to the half maps too (when the input has them)
    emdb_id: str = ""               # fetch_emdb: the entry (e.g. 11638 or EMD-11638)
    scale_gamma: float = 2.0        # amplify / attenuate: how strongly. amplify brings a region of local scale S
                                    # towards full scale (its voxels times S^(1/gamma - 1)), attenuate lowers it (times
                                    # S^(gamma - 1)); 1: no change, larger: stronger. At least 1
    scale_cap: float = 5.0          # amplify: the largest factor any voxel is multiplied by (at least 1)
    scale_lowpass_a: float = 8.0    # local_scale / amplify / attenuate: the low-pass (A) of the copy the local scale is
                                    # estimated from; coarser than the map's resolution, so that regions of different
                                    # resolution are not read as regions of different scale
    scale_kernel_a: float = 0.0     # local_scale / amplify / attenuate: the diameter (A) of the region whose highest
                                    # value sets a voxel's level; 0: twice scale_lowpass_a
    solvent_guard: bool = True      # amplify / attenuate: leave the solvent as it is - each voxel is changed in
                                    # proportion to how unlikely its value is for solvent (a Gaussian fitted to the
                                    # map's histogram); off: every voxel, the solvent's noise too


def volume_tools_job(project: Project, map_in, reference, s: VolumeToolsSettings, label: str = "") -> Job:
    """A VolumeTools job: map_in (a job with a map, or None with s.map_path / fetch_emdb), reference (align: the job
    whose map is the target; or s.reference_path)."""
    op = s.operation.strip().lower()
    if op not in OPERATIONS:
        raise ValueError(f"operation {s.operation!r}: one of {OPERATIONS}")
    ins, params = [], dict(params_of(s), operation=op)
    if op == "fetch_emdb":
        if not s.emdb_id:
            raise ValueError("fetch_emdb: set emdb_id")
    elif map_in in (None, "", 0):
        if not s.map_path:
            raise ValueError(f"{op}: give a map input or map_path")
    else:
        from .jobinputs import need
        mj = need(project, map_in, who="VolumeTools")
        ins.append(mj)
        params["map"] = mj.id
    if op in ("align", "arithmetic"):
        if reference not in (None, "", 0):
            from .jobinputs import need
            rj = need(project, reference, who="VolumeTools")
            ins.append(rj)
            params["reference"] = rj.id
        elif not s.reference_path:
            raise ValueError(f"{op}: give a reference input or reference_path")
    if op == "align" and s.maps:
        from .jobinputs import need, ref_list
        params["maps"] = ref_list(s.maps)
        for r in params["maps"]:
            ins.append(need(project, r, who="VolumeTools"))
    elif s.maps:
        raise ValueError("maps: more maps are aligned by operation align only")
    if op == "resample" and not (s.apix or s.box):
        raise ValueError("resample: set apix and / or box")
    if op in ("shift", "crop_pad"):
        if s.shift_units not in SHIFT_UNITS:
            raise ValueError(f"shift_units {s.shift_units!r}: A or px")
        if s.shift_mode not in SHIFT_MODES:
            raise ValueError(f"shift_mode {s.shift_mode!r}: fourier or roll")
        if s.centre_on not in CENTRE_ON:
            raise ValueError(f"centre_on {s.centre_on!r}: one of {CENTRE_ON}")
        if s.centre_on == "point":
            parse_point(s.centre_point)
        if op == "shift" and s.centre_on == "none" and not any((s.shift_x, s.shift_y, s.shift_z)):
            raise ValueError("shift: set shift_x / shift_y / shift_z, or centre_on")
        if op == "crop_pad" and not s.box > 0:
            raise ValueError("crop_pad: set the new box (box, px)")
    if op == "filter" and not (s.filter_res_a > 0 or s.bfactor):
        raise ValueError("filter: set filter_res_a and / or bfactor")
    if op in DISPLAY_OPS:
        if not s.scale_gamma >= 1:
            raise ValueError(f"{op}: scale_gamma must be at least 1 (1: no change)")
        if not s.scale_cap >= 1:
            raise ValueError(f"{op}: scale_cap must be at least 1")
        if not s.scale_lowpass_a > 0:
            raise ValueError(f"{op}: scale_lowpass_a must be positive (A)")
        if s.scale_kernel_a < 0:
            raise ValueError(f"{op}: scale_kernel_a must be 0 (automatic) or positive (A)")
    if op == "arithmetic" and s.arith not in ARITH:
        raise ValueError(f"arith {s.arith!r}: one of {ARITH}")
    if op == "symmetrize":
        from .abinitio import symmetry_ops
        if len(symmetry_ops(s.sym)) < 2:
            raise ValueError("symmetrize: give the point group (sym: C2 ... I); it is never applied unless the user states it")
    held = None                                   # (images job, alignment job) of the particles it will hold
    src = _poses_source(project, params.get("map"), s.cls) if s.move_poses and op in RIGID else None
    if src is not None:                           # known now, so a job queued on it resolves them
        from .jobinputs import images_of
        from .jobs import pose_particles
        try:
            held = images_of(project, src[0]).id, pose_particles(project, src[0]).id
        except ValueError:                        # a map job without its particles (copied / imported project)
            held = None
    if held is None:                              # nothing to move: not a rigid move, or no particles behind the map -
        params["move_poses"] = s.move_poses = False   # the job holds a map only
    else:
        params.update(particles=held[0], aligned_to=held[1])
    if op in DISPLAY_OPS:                         # a map for viewing only: no half maps (stored off, as move_poses)
        params["halves"] = s.halves = False
    if s.mask:
        from .jobs import mask_jobs
        ins += mask_jobs(project, s.mask)
    if op == "composite":
        if not s.locals:
            raise ValueError("composite: list the LocalRefine jobs in locals")
        for k in s.locals:
            lj = project.job(k)
            if lj.type not in ("LocalRefine", "MultiBody", "Refine3D", "VolumeTools"):
                raise ValueError(f"composite: {lj.name} is not a LocalRefine job")
            ins.append(lj)
        if s.local_masks and len(s.local_masks) != len(s.locals):
            raise ValueError("composite: one mask per local map (or none)")
    seen, uniq = set(), []
    for j in ins:
        if j.id not in seen:
            seen.add(j.id)
            uniq.append(j)
    tag = {"fetch_emdb": f"emd{s.emdb_id}", "resample": f"{s.apix:g}A_{s.box}px", "crop_pad": f"box{s.box}",
           "symmetrize": f"sym{s.sym}", "arithmetic": s.arith,
           "shift": (f"centre_{s.centre_on}" if s.centre_on != "none" else "shift")}.get(op, op)
    return project.new_job("VolumeTools", params, uniq,
                           label or (tag + (f"_on{params['map']:03d}" if "map" in params else "")))


def _read(path: str):
    """A map as a cube (a non-cubic map, e.g. from the EMDB, padded with its edge value about its centre voxels; its
    origin then is cube_origin's, not the header's)."""
    v, ap = read_mrc(path, cubic=True)             # voxels that are not cubes: resampled to cubes
    if v.ndim == 3 and len(set(v.shape)) > 1:
        n = max(v.shape)
        out = np.full((n, n, n), edge_value(torch.as_tensor(v)), np.float32)
        sl = tuple(slice(n // 2 - s // 2, n // 2 - s // 2 + s) for s in v.shape)
        out[sl] = v
        v = out
    return v, ap


def cube_origin(path: str, apix: float, n: int | None = None) -> np.ndarray:
    """The origin (x, y, z, A) of a map file as _read returns it: a non-cubic file is padded to an n cube about its
    centre (n: its largest side), so its first voxel moves by the padding (as importmap._cube). A cubic file: its
    header's origin (modelval._origin)."""
    import mrcfile
    from .maputil import anisotropic, cubic_shape, header_voxel_sizes, mrc_axes
    from .modelval import _origin
    o = np.asarray(_origin(path, apix), float)
    with mrcfile.open(path, permissive=True, header_only=True) as f:
        h = f.header
        crs = (int(h.nx), int(h.ny), int(h.nz))
        axes = mrc_axes(h)
        vs = header_voxel_sizes(h)
    xyz = [crs[axes.index(k)] for k in (1, 2, 3)]
    if anisotropic(vs):                               # _read resampled it to cubic voxels: that map's size
        xyz = list(cubic_shape(xyz[::-1], vs))[::-1]
    n = max(xyz) if n is None else int(n)
    return o - np.array([n // 2 - s // 2 for s in xyz], float) * apix


def _path(project: Project, p: str) -> str:
    return project.abs(p)


def job_maps(project: Project, ref, cls: int = 0, halves: bool = True) -> dict:
    """The map of any job that holds one (jobinputs.map_paths; ref may be "job:class", cls: the class of a job with
    classes, 0: the largest): dict(map, half1, half2 (arrays or None), apix, mask (path or None), source (path), name,
    cls, resolution_a (or None), sym, origin (x, y, z A of the map's first voxel as read: cube_origin)). Half maps on
    another grid than the map are resampled to it. halves=False: the map alone. A map made from these on their grid
    is written with `origin` (an imported map's frame, which its model is in)."""
    from .jobinputs import map_paths, parse_ref, resolution
    jr, k = parse_ref(ref)
    j = project.job(jr)
    m = map_paths(j, int(k or cls or 0), project)
    if m["map"] is None:
        raise ValueError(f"{j.name} has no map" + (f" for class {m['cls']}" if m["cls"] else ""))
    v, ap = _read(m["map"])
    h1 = h2 = None
    if halves and m["half1"] and m["half2"]:
        (h1, a1), (h2, _) = _read(m["half1"]), _read(m["half2"])
        if h1.shape != v.shape or abs(a1 - ap) > 1e-4 * ap:          # (a Sharpen job's map is its refinement's grid)
            h1, h2 = (resample(h, a1, ap, v.shape[0])[0].cpu().numpy() for h in (h1, h2))
    summ = project.summary_of(j) if j.status == "finished" else {}
    return dict(map=v, half1=h1, half2=h2, apix=ap, mask=m["mask"], source=m["map"], cls=m["cls"],
                name=j.name, resolution_a=resolution(summ, m["cls"]), sym=map_symmetry(project, j, summ),
                origin=tuple(float(x) for x in cube_origin(m["map"], ap, v.shape[0])))


# map jobs that filter one input map and keep its symmetry: the setting naming that input. Neither records a symmetry of
# its own, so a Sharpen / DensityModify map of a C3 refinement read as C1: ModelFromSequence then took the three copies'
# sites for rival placements of one copy (no fragment passed the gap) and FitModel's sym auto docked in C1
SAME_SYMMETRY = {"Sharpen": "refine", "DensityModify": "maps"}
OWN_HELICAL_SYM = ("HelicalSearch", "HelicalSymmetry")   # map jobs whose map's point group is their summary's helical_sym (the map they
#                                        symmetrised; a later refinement's choice is that refinement's own)


def map_symmetry(project: Project, j, summ: dict | None = None) -> str | None:
    """The point group of job j's map (upper case), None when nothing states one: its summary's or settings' sym (a
    HelicalSearch: helical_sym), else, for a Sharpen / DensityModify job (SAME_SYMMETRY), that of the map it filtered
    (followed through chains of them)."""
    from .jobinputs import parse_ref
    seen = set()
    while j is not None and j.id not in seen:
        seen.add(j.id)
        if summ is None:
            summ = project.summary_of(j) if j.status == "finished" else {}
        sym = summ.get("sym") or (j.params or {}).get("sym") or \
            (summ.get("helical_sym") if j.type in OWN_HELICAL_SYM else None)
        if sym:
            return str(sym).upper()
        ref = (j.params or {}).get(SAME_SYMMETRY.get(j.type, ""))
        if ref in (None, "", 0):
            return None
        try:
            j = project.job(parse_ref(ref)[0])
        except (KeyError, ValueError, OSError):
            return None
        summ = None
    return None


def _input_maps(project: Project, job: Job, s: VolumeToolsSettings) -> dict:
    if s.map_path:
        v, ap = _read(_path(project, s.map_path))
        return dict(map=v, half1=None, half2=None, apix=ap, mask=None, source=s.map_path,
                    name=os.path.basename(s.map_path),
                    origin=tuple(float(x) for x in cube_origin(_path(project, s.map_path), ap, v.shape[0])))
    return job_maps(project, job.params["map"], s.cls)


@logged
def run_volume_tools(project: Project, job, log=print) -> dict:
    from .plots3d import fsc_figure, map_views_figure
    job = project.job(job)
    s = settings_of(job, VolumeToolsSettings)
    op = s.operation.strip().lower()
    t0 = time.perf_counter()
    summ = dict(operation=op, warnings=[])
    move = before = None                          # the rigid move of the map (move_poses); the map before (figure)
    origin = None                                 # the output's header origin (x, y, z A): the input map's frame kept
    used_cls = s.cls                              # the class of a job with classes whose map is used (1-based)
    if op == "fetch_emdb":
        tmp = os.path.join(job.path, "download")
        r = fetch_emdb(s.emdb_id, tmp, halves=s.halves, log=log)
        eid = r["emdb_id"]
        v, ap = _read(os.path.join(tmp, f"emd_{eid}.mrc"))
        out = dict(map=v)
        origin = cube_origin(os.path.join(tmp, f"emd_{eid}.mrc"), ap, v.shape[0])
        hs = [os.path.join(tmp, f"emd_{eid}_half_map_{h}.mrc") for h in (1, 2)]
        if all(os.path.exists(f) for f in hs):              # (both or none: one half map has no FSC)
            out["half1"], out["half2"] = (_read(f)[0] for f in hs)
        elif any(os.path.exists(f) for f in hs):
            summ["warnings"].append(f"EMD-{eid}: only one half map could be downloaded; the half maps are left out")
        shutil.rmtree(tmp, ignore_errors=True)
        summ.update(emdb_id=eid, source=f"EMD-{eid}", files=r["files"])
        src_name = f"EMD-{eid}"
    else:
        inp = _input_maps(project, job, s)
        ap = inp["apix"]
        src_name = inp["name"]
        origin = np.asarray(inp["origin"], float)
        n_in = int(inp["map"].shape[0])
        if inp.get("cls"):
            used_cls = int(inp["cls"])
            how = "chosen" if s.cls or ":" in str(job.params.get("map") or "") else "the class with most particles"
            log(f"[voltools] map: {src_name} class {used_cls} ({how})")
            summ["map_class"] = used_cls
            if how != "chosen":
                summ["warnings"].append(
                    f"{src_name} has classes and none was chosen: class {used_cls}, the one with most particles, was used "
                    f"(choose a class on the map input's class card or with cls)")
        src_p = str(inp["source"])
        summ["source"] = pathmap.rel(src_p, project.root) if src_p.startswith(str(project.root)) else src_p
        hv = [inp["half1"], inp["half2"]] if s.halves and inp["half1"] is not None else None
        out = {}
        if op == "flip_hand":
            out["map"] = flip_hand(inp["map"])
            if hv:
                out["half1"], out["half2"] = (flip_hand(h) for h in hv)
            summ["hand_flipped"] = True
        elif op == "resample":
            new_ap = s.apix or ap
            box = s.box or 0
            v, ap2 = resample(inp["map"], ap, new_ap, box)
            out["map"] = v.cpu().numpy()
            if hv:
                out["half1"], out["half2"] = (resample(h, ap, new_ap, box)[0].cpu().numpy() for h in hv)
            if abs(ap2 / new_ap - 1) > 1e-4:
                summ["warnings"].append(f"pixel size {ap2:.5f} A reached (asked {new_ap:.5f} A)")
            summ.update(apix_in=round(ap, 5), box_in=int(inp["map"].shape[0]))
            origin = origin + (n_in // 2) * ap - (int(out["map"].shape[0]) // 2) * ap2   # (the centre voxel stays)
            ap = ap2
        elif op == "align":
            ref, ref_ap, ref_name, mask = _reference(project, job, s, need_mask=True)
            hmask = None if mask is not None or s.map_path else helical_fsc_mask(project, job.params.get("map"),
                                                                                 inp["map"], ap, inp.get("cls") or 0)
            out, info, move = _align_one(job, s, inp, hv, ref, ref_ap, ref_name, mask, src_name, log, hmask=hmask)
            summ["warnings"] += info.pop("warnings", [])     # (before the update: it would put info's list in summ,
            summ.update(info)                                 # then add that list to itself - each warning twice)
            ap = ref_ap
            origin = _reference_origin(project, job, s, ref.shape[0], ref_ap)
        elif op in ("shift", "crop_pad"):
            out, info, move = _shift_or_crop(project, job, s, op, inp, hv, log)
            summ["warnings"] += info.pop("warnings", [])
            summ.update(info)
            if op == "crop_pad":                  # the new box about c: its first voxel in the input map's frame
                origin = origin + (n_in // 2 + np.asarray(info["crop_centre_px"], float)
                                   - int(out["map"].shape[0]) // 2) * ap
        elif op in ("filter", "invert", "symmetrize", "stats"):
            out, info = _map_op(project, s, op, inp, hv, log)
            summ["warnings"] += info.pop("warnings", [])
            summ.update(info)
        elif op in DISPLAY_OPS:
            out, info = _local_scale_op(project, job, s, op, inp, log)
            summ["warnings"] += info.pop("warnings", [])
            summ.update(info)
        elif op == "arithmetic":
            out, info = _arithmetic(project, job, s, inp, hv, log)
            summ["warnings"] += info.pop("warnings", [])
            summ.update(info)
        elif op == "composite":
            out, info = _composite(project, job, s, inp, hv, log)
            summ.update(info)
        else:
            raise ValueError(f"unknown operation {op!r}")
        before = np.asarray(inp["map"]) if op in ("shift", "crop_pad", "symmetrize", "filter", "amplify",
                                                  "attenuate") else None
    fr = output_frame(project, job, s, op, summ)
    if fr:                                # (frames.frame_of reads it: masks and maps made on this job follow it)
        summ["frame"] = fr
    if move is not None and s.move_poses:
        # the poses of the class whose map was moved (cls 0 on a job with classes = the largest: map_class's rule)
        summ.update(_move_poses(project, job, job.params.get("map"), used_cls, move, summ, log))
    _finish(project, job, s, op, out, ap, src_name, summ, t0, before, log, origin=origin)
    if op == "align" and job.params.get("maps") and project.remote:
        # a cluster node makes no jobs (Project.new_job): the other maps are aligned here, files and numbers in this job
        summ["aligned_here"] = [_align_here(project, job, s, k, ref, ref_ap, ref_name, mask, log)
                                for k in job.params["maps"]]
        summ["warnings"].append("run on a cluster node: the other maps were aligned inside this job (files "
                                "alignedNNN_*, summary aligned_here), not as jobs of their own, and their poses were "
                                "not moved")
        project.write_summary(job, summ)
    elif op == "align" and job.params.get("maps"):
        kids = [_align_child(project, job, s, k, ref, ref_ap, ref_name, mask, log) for k in job.params["maps"]]
        project.update_params(job, children=[c.id for c in kids])
        summ["children"] = [dict(job=c.name, map=str(r), **{k: project.summary_of(c).get(k) for k in
                                                            ("rotation_deg", "hand_flipped", "fsc_05_a", "score")})
                            for c, r in zip(kids, job.params["maps"])]
        project.write_summary(job, summ)
    return summ


def _finish(project: Project, job: Job, s: VolumeToolsSettings, op: str, out: dict, ap: float, src_name: str,
            summ: dict, t0: float, before=None, log=print, origin=None):
    """A VolumeTools job's files (map.mrc = map_nomask.mrc, half maps), its map views (before and after where the
    operation moves or changes the map), the half-map FSC, the half-set note, and finished. origin: the header origin
    (x, y, z A) of the files - the input map's (an imported map's frame, which its model and masks are in), the
    reference's for align; None: 0."""
    from .plots3d import map_views_figure
    og = None if origin is None else tuple(float(x) for x in origin)
    write_mrc(job.out("map.mrc"), out["map"], ap, origin_a=og)
    write_mrc(job.out("map_nomask.mrc"), out["map"], ap, origin_a=og)
    for h in (1, 2):
        if out.get(f"half{h}") is not None:
            write_mrc(job.out(f"half{h}_unfil.mrc"), out[f"half{h}"], ap, origin_a=og)
    n = int(np.asarray(out["map"]).shape[0])
    maps, labels = [np.asarray(out["map"])], [f"{op}"]
    if before is not None and np.asarray(before).ndim == 3:
        maps, labels = [np.asarray(before), maps[0]], ["before", f"after {op}"]
    map_views_figure(job.out("map_views.png"), maps, labels, f"{job.name} · {op} · {src_name}")
    summ.update(apix=round(float(ap), 5), box=n, half_maps=out.get("half1") is not None,
                seconds=round(time.perf_counter() - t0, 1))
    if out.get("half1") is not None:
        from .abinitio import fsc_maps
        f = fsc_maps(_tensor(out["half1"]), _tensor(out["half2"])).cpu().numpy()
        summ["resolution_unmasked_a"] = round(resolution_from_fsc(f, n * ap, 0.143), 2)
    from .validation import inherited, not_assessed
    why = (f"A map operation ({op}) does not assess half-set independence: see the record of the job its maps came "
           f"from ({src_name}).")
    step = HALVES_KEPT.get(op)
    if step and out.get("half1") is not None and not s.map_path and job.params.get("map") not in (None, ""):
        # each half on its own, the same operation on both: the record of the job the half maps came from
        inherited(summ, project, job.params["map"], step.format(sym=(s.sym or "").upper()), why=why, cls=s.cls,
                  job=job, log=log)
    else:                           # combined with other maps' halves (arithmetic, composite), no halves, or a file
        not_assessed(summ, why)
    project.set_status(job, "finished", summ)
    log(f"[voltools] {job.name}: {op} done, box {n} at {ap:.4f} A/px ({summ['seconds']} s)")


def _reference(project: Project, job: Job, s: VolumeToolsSettings, need_mask: bool = False):
    """The reference map (align / arithmetic): (map, apix, name, mask on its grid or None)."""
    if s.reference_path:
        ref, ref_ap = _read(_path(project, s.reference_path))
        ref_name = os.path.basename(s.reference_path)
    else:
        rr = job_maps(project, job.params["reference"])
        ref, ref_ap, ref_name = rr["map"], rr["apix"], rr["name"]
    mask = None
    if s.mask and need_mask:
        from .jobs import load_mask
        mask = load_mask(project, s.mask, ref.shape[0], ref_ap)
    return ref, ref_ap, ref_name, mask


FRAME_KEPT = ("filter", "invert", "symmetrize", "stats", "resample", "arithmetic", "composite") + DISPLAY_OPS


def output_frame(project: Project, job: Job, s: VolumeToolsSettings, op: str, summ: dict) -> dict | None:
    """The re-centred region's frame (frames.frame_of) a VolumeTools output is in, or None (the consensus frame, or
    none that can be stated). The operations that leave the map on its box centre (FRAME_KEPT; crop_pad about the
    centre) keep the input map's frame, as Sharpen / MaskCreate / DensityModify do: without the record a filtered
    region-frame map, and a mask made on it, was read as a consensus-frame map - the region's offset away. An
    aligned map is on its reference's grid: the reference's frame (a reference_path file inside a job folder: that
    job's). shift, crop_pad about another point and flip_hand
    move the map (their poses move with VolumeTools' pose rule): not the input's frame, none claimed."""
    from .frames import frame_of
    if op == "align":
        return frame_of(project, _path(project, s.reference_path) if s.reference_path else job.params.get("reference"))
    kept = op in FRAME_KEPT or (op == "crop_pad" and not np.abs(np.asarray(summ.get("crop_centre_px") or 0.0)).max() > 1e-3)
    ref = job.params.get("map")
    if not kept or (ref in (None, "", 0) and not s.map_path):
        return None
    return frame_of(project, ref if ref not in (None, "", 0) else _path(project, s.map_path))


def _reference_origin(project: Project, job: Job, s: VolumeToolsSettings, n: int, apix: float):
    """The header origin (x, y, z A) of the reference map as _reference reads it: an aligned map is on its grid."""
    if s.reference_path:
        return cube_origin(_path(project, s.reference_path), apix, n)
    from .jobinputs import map_paths, parse_ref
    jr, k = parse_ref(job.params["reference"])
    return cube_origin(map_paths(project.job(jr), int(k or 0), project)["map"], apix, n)


def helical_fsc_mask(project: Project, ref, vol, apix: float, cls: int = 0):
    """The helical FSC mask of a helical refinement's map (the job ref, or the refinement a Sharpen / DensityModify /
    VolumeTools job of it came from): its cylinder about z times the taper beyond the central z_percentage
    (helical.helical_masks), on the grid of vol; None for any other map. A helical map is tapered along z and the map it
    is compared with usually is not: unmasked, their FSC crossed 0.5 near 36 A whether the lattice was right or not
    (TMV against EMD-55006: right lattice 0.5 at 2.16 A in this mask, the neighbouring lattice at 27 A). cls: the class
    of the map where ref names none (a HeteroRefine's helical record is one per class); a job with classes reached with
    no class named gives its largest class's (jobinputs.map_class, as a job made on it with class 0 took)."""
    from .helparams import summary_record
    from .jobinputs import map_class, parse_ref
    seen = set()
    try:
        jr, k = parse_ref(ref) if ref not in (None, "", 0) else (None, 0)
        j = project.job(jr) if jr is not None else None
    except (KeyError, ValueError):
        return None
    k = int(k or cls or 0)
    while j is not None and j.id not in seen:
        seen.add(j.id)
        summ = project.summary_of(j)
        try:
            h = summary_record(summ, map_class(j, k, summ))
        except ValueError:
            h = {}
        if h.get("outer_diameter_a") and h.get("z_percentage"):
            from . import helical as hx
            n = int(np.asarray(vol).shape[0])
            return hx.helical_masks(n, apix, 0.5 * float(h["outer_diameter_a"]), 0.0, float(h["z_percentage"]),
                                    _tensor(vol).device)[1]
        nxt = next((j.params.get(x) for x in ("refine", "map", "maps", "half_maps")      # (DensityModify: maps)
                    if j.params.get(x) not in (None, "", 0) and not isinstance(j.params.get(x), (list, tuple))), None)
        try:
            jr, k2 = parse_ref(nxt) if nxt is not None else (None, 0)
            k = int(k2 or j.params.get("cls") or k or 0)     # (a Sharpen / DensityModify of one class: its cls)
            j = project.job(jr) if jr is not None else None
        except (KeyError, ValueError, TypeError):
            j = None
    return None


def _align_one(job: Job, s: VolumeToolsSettings, inp: dict, hv, ref, ref_ap, ref_name, mask, src_name, log,
               prefix: str = "", hmask=None):
    """One map aligned onto the reference: (out maps, summary entries, the move for its poses). prefix: of its FSC
    files in the job (another map aligned inside the job: _align_here). hmask: the map's helical FSC mask on its own
    grid (helical_fsc_mask; without a mask of the user's), moved with it: the masked FSC."""
    from .diagnostics import write_fsc
    from .plots3d import fsc_figure
    ap = inp["apix"]
    out = {}
    r = align_maps(inp["map"], ref, ref_ap, check_hand=s.check_hand, mask=mask, apix_mov=ap, local=s.local,
                   max_angle_deg=s.max_angle_deg, log=log)
    out["map"] = r["aligned"].cpu().numpy()
    if hv:
        for h in (1, 2):
            m = _tensor(inp[f"half{h}"])
            if abs(ap - ref_ap) > 1e-4 * ref_ap or m.shape[0] != ref.shape[0]:
                m, _ = resample(m, ap, ref_ap, ref.shape[0])
            m = flip_hand(m) if r["flipped"] else m
            out[f"half{h}"] = transform_map(m, r["R"], r["t_a"] / ref_ap).cpu().numpy()
    hel_note = None
    if hmask is not None and "fsc_masked" not in r:
        m = _tensor(hmask)
        if abs(ap - ref_ap) > 1e-4 * ref_ap or m.shape[0] != ref.shape[0]:
            m, _ = resample(m, ap, ref_ap, ref.shape[0])
        m = flip_hand(m) if r["flipped"] else m
        m = transform_map(m, r["R"], r["t_a"] / ref_ap).clamp(0, 1)
        fm = map_fsc(out["map"], ref, ref_ap, mask=m)
        r.update({k: fm[k] for k in ("fsc_masked", "fsc_masked_0.5_a", "fsc_masked_0.143_a")})
        hel_note = "the map's helical FSC mask (its cylinder and z taper), moved with it"
        log(f"[voltools] FSC in {hel_note}: 0.5 at {r['fsc_masked_0.5_a']} A, 0.143 at {r['fsc_masked_0.143_a']} A "
            f"(unmasked 0.5 at {r['fsc_0.5_a']} A: a helical map is tapered along z)")
    fsc = [("aligned vs reference", r["fsc"])] + ([("aligned vs reference, masked", r["fsc_masked"])]
                                                  if "fsc_masked" in r else [])
    fsc_figure(job.out(f"{prefix}fsc.png"), fsc, r["box_a"], ref_ap, f"{job.name} · {src_name} onto {ref_name}",
               heading="Map vs map FSC")
    write_fsc(job.out(f"{prefix}fsc.json")[:-5], dict(unmasked=r["fsc"], **({"masked": r["fsc_masked"]}
                                                                  if "fsc_masked" in r else {})),
              r["box_a"], main="masked" if "fsc_masked" in r else "unmasked", title=job.name,
              extra=dict(compares="reference"))       # (not two half maps: the page names the curves by this)
    info = dict(reference=ref_name, hand_flipped=r["flipped"], rotation_deg=r["angle_deg"],
                rotation_matrix=np.round(r["R"].numpy(), 6).tolist(),
                shift_a=np.round(r["t_a"].numpy(), 3).tolist(), score=r["score"],
                score_other_hand=r["score_other_hand"], score_hand=r["score_coarse"], fsc_05_a=r["fsc_0.5_a"],
                fsc_0143_a=r["fsc_0.143_a"],
                **({"fsc_masked_05_a": r["fsc_masked_0.5_a"], "fsc_masked_0143_a": r["fsc_masked_0.143_a"]}
                   if "fsc_masked" in r else {}), **({"fsc_mask": hel_note} if hel_note else {}), warnings=[])
    # (the hands are compared at the search level: score is the finest level's, lower for maps that differ in detail -
    # EMPIAR-13411's wrong-symmetry maps read 0.53 there against 0.76 for the other hand at the search level)
    if r["score_other_hand"] is not None and abs(r["score_coarse"] - r["score_other_hand"]) < 0.02:
        info["warnings"].append(f"the two hands score alike ({r['score_coarse']:.3f} vs {r['score_other_hand']:.3f}):"
                                f" the hand is not decided by this comparison (low resolution?)")
    if abs(ap - ref_ap) > 1e-4 * ref_ap:
        info["warnings"].append(f"the map was resampled from {ap:.4f} to the reference's {ref_ap:.4f} A/px: its "
                                f"particles' shifts stay in A, but extract them at that pixel size to refine there")
    # aligned(x) = mov_h(R (x - t)) = mov_h(R x + c), c = -R t (A): the poses' transform
    move = dict(R=r["R"].float(), c_a=-(r["R"].float() @ r["t_a"].float()), flipped=bool(r["flipped"]))
    return out, info, move


def _align_here(project: Project, job: Job, s: VolumeToolsSettings, ref_in, ref, ref_ap, ref_name, mask, log) -> dict:
    """One more map of an align job aligned inside the job (on a cluster node, where no job can be made): its map /
    half maps as alignedNNN[cK]_map.mrc / _half1|2_unfil.mrc, its FSC as alignedNNN[cK]_fsc.*; returns its numbers."""
    from .jobinputs import parse_ref
    t0 = time.perf_counter()
    jr, k = parse_ref(ref_in)
    mj = project.job(jr)
    inp = job_maps(project, mj.id, int(k or 0))
    hv = [inp["half1"], inp["half2"]] if s.halves and inp["half1"] is not None else None
    pre = f"aligned{mj.id:03d}" + (f"c{int(k)}" if k else "") + "_"
    hmask = None if mask is not None else helical_fsc_mask(project, mj.id, inp["map"], inp["apix"], inp["cls"] or 0)
    out, info, _ = _align_one(job, s, inp, hv, ref, ref_ap, ref_name, mask, inp["name"], log, prefix=pre, hmask=hmask)
    og = tuple(float(x) for x in _reference_origin(project, job, s, ref.shape[0], ref_ap))
    write_mrc(job.out(f"{pre}map.mrc"), out["map"], ref_ap, origin_a=og)
    for h in (1, 2):
        if out.get(f"half{h}") is not None:
            write_mrc(job.out(f"{pre}half{h}_unfil.mrc"), out[f"half{h}"], ref_ap, origin_a=og)
    info.pop("rotation_matrix", None)
    log(f"[voltools] {inp['name']} onto {ref_name}: rotation {info['rotation_deg']:.2f} deg, hand "
        f"{'flipped' if info['hand_flipped'] else 'kept'} (score {info['score']:.4f}; at the search level this hand "
        f"{info['score_hand']:.4f}, the other {info['score_other_hand']}), FSC 0.5 {info['fsc_05_a']} A, 0.143 {info['fsc_0143_a']} A "
        f"({time.perf_counter() - t0:.1f} s)")
    return dict(map=str(ref_in), source=inp["name"], file=f"{pre}map.mrc", **info)


def _align_child(project: Project, parent: Job, s: VolumeToolsSettings, ref_in, ref, ref_ap, ref_name, mask, log):
    """One more map of an align job (its maps setting) aligned onto the same reference, as a finished VolumeTools job of
    its own (made by the parent; its poses moved too with move_poses)."""
    from .jobinputs import parse_ref
    t0 = time.perf_counter()
    jr, k = parse_ref(ref_in)
    mj = project.job(jr)
    p = dict(params_of(s), operation="align", map=mj.id, cls=int(k or 0), maps=[], made_by=parent.id,
             child_of=parent.id)
    for key in ("reference",):
        if parent.params.get(key) not in (None, "", 0):
            p[key] = parent.params[key]
    ins = [mj] + ([project.job(p["reference"])] if p.get("reference") else []) + [parent]
    cj = project.new_job("VolumeTools", p, ins, f"align_on{mj.id:03d}" + (f"c{int(k)}" if k else ""))
    try:
        cs = settings_of(cj, VolumeToolsSettings)
        inp = job_maps(project, mj.id, int(k or 0))
        hv = [inp["half1"], inp["half2"]] if cs.halves and inp["half1"] is not None else None
        hmask = None if mask is not None else helical_fsc_mask(project, mj.id, inp["map"], inp["apix"], inp["cls"] or 0)
        out, info, move = _align_one(cj, cs, inp, hv, ref, ref_ap, ref_name, mask, inp["name"], log, hmask=hmask)
        summ = dict(operation="align", warnings=info.pop("warnings", []), source=inp["name"], child_of=parent.name,
                    **info)
        if cs.move_poses:
            summ.update(_move_poses(project, cj, mj.id, int(k or 0), move, summ, log))
        fr = output_frame(project, cj, cs, "align", summ)
        if fr:
            summ["frame"] = fr
        _finish(project, cj, cs, "align", out, ref_ap, inp["name"], summ, t0, None, log,
                origin=_reference_origin(project, cj, cs, ref.shape[0], ref_ap))
    except BaseException as e:
        project.set_status(project.job(cj.id), "failed", dict(error=f"made by {parent.name}: {e!r}"[:500]))
        raise
    return project.job(cj.id)


def _shift_or_crop(project: Project, job: Job, s: VolumeToolsSettings, op: str, inp: dict, hv, log):
    """shift: the density moved by d in its box (centre_on: the point c first moved to the box centre, d = -c + the
    shift asked); crop_pad: a new box about c. Header origin: shift keeps the input's, crop_pad's is the new box's
    first voxel in the input's frame (run_volume_tools). Returns (out, info, move)
    with the poses' move out(r) = vol(r + c'): shift c' = -d; crop_pad c' = c."""
    ap = inp["apix"]
    v = _tensor(inp["map"])
    n = v.shape[0]
    mask = None
    mref = s.mask or ("" if not inp.get("mask") else inp["mask"])
    if mref and (s.centre_on == "mask" or s.mask):
        from .jobs import load_mask
        mask = _tensor(load_mask(project, mref, n, ap), v.device)
    c, what = centre_of(v, s.centre_on, ap, mask if s.centre_on == "mask" else None, s.centre_point)
    unit = 1.0 if s.shift_units == "px" else 1.0 / ap
    extra = torch.tensor([s.shift_x, s.shift_y, s.shift_z], dtype=torch.float32, device=v.device) * unit
    info = dict(warnings=[], centre_on=s.centre_on, centre=what, centre_px=np.round(c.cpu().numpy(), 3).tolist(),
                centre_a=np.round((c * ap).cpu().numpy(), 2).tolist(), shift_mode=s.shift_mode,
                origin="header origin unchanged" if op == "shift" else "header origin: the new box's place in the input map")
    if op == "shift":
        d = -c + extra
        if s.shift_mode == "roll":
            d = torch.round(d)
        dl = d.cpu().tolist()
        out = dict(map=shift_map(v, dl, s.shift_mode).cpu().numpy())
        if hv:
            out["half1"], out["half2"] = (shift_map(h, dl, s.shift_mode).cpu().numpy() for h in hv)
        body = body_mask(v, mask if mask is not None and s.mask else None)
        rep = edge_report(body, dl, s.edge_margin_a / ap)
        info.update(shift_px=[round(x, 3) for x in dl], shift_a=[round(x * ap, 3) for x in dl],
                    shift_moved_by=f"density moved by ({', '.join(f'{x * ap:+.2f}' for x in dl)}) A (x, y, z)",
                    edge=rep, pose_rule=POSE_RULE_SHIFT,
                    pose_shift_note="poses of the map's particles: A unchanged, t' = t - (A d)_xy with d the shift "
                                    "above in A (move_poses writes them)")
        if rep["wrapped"] > 0:
            info["warnings"].append(f"{rep['wrapped'] * 100:.1f} % of the density above the contour wrapped round to "
                                    f"the other side of the box: a smaller shift, or crop_pad to a bigger box first")
        elif rep["near_edge"] > 0:
            info["warnings"].append(f"{rep['near_edge'] * 100:.1f} % of the density above the contour is now within "
                                    f"{s.edge_margin_a:g} A of the box edge")
        log(f"[voltools] shift: {info['shift_moved_by']} ({what} first: {np.round(info['centre_a'], 1).tolist()} A "
            f"from the centre); {rep['wrapped'] * 100:.1f} % wrapped, {rep['near_edge'] * 100:.1f} % near the edge")
        return out, info, dict(R=torch.eye(3), c_a=(-d * ap).cpu(), flipped=False)
    # crop_pad: c (+ the shift asked, as a move of the box's centre the other way) at the new centre
    b = int(s.box)
    cc = c - extra
    if s.shift_mode == "roll":
        cc = torch.round(cc)
    cl = cc.cpu().tolist()
    out = dict(map=crop_pad(v, b, cl, s.shift_mode).cpu().numpy())
    if hv:
        out["half1"], out["half2"] = (crop_pad(h, b, cl, s.shift_mode).cpu().numpy() for h in hv)
    body = body_mask(v, mask if mask is not None and s.mask else None)
    # density of the old box in the new one: inside if |r - c| stays within the new half box (less the margin)
    idx = torch.nonzero(body).float()
    if len(idx):
        r = idx[:, [2, 1, 0]] - n // 2 - cc.to(idx.device)
        lim = b // 2 - s.edge_margin_a / ap
        lost = float(((r < -(b // 2) - 0.5) | (r > b - b // 2 - 1 + 0.5)).any(1).float().mean())
        near = float((((r < -lim) | (r > lim)).any(1)).float().mean()) - lost
        info["edge"] = dict(voxels=int(len(idx)), cut_off=round(lost, 4), near_edge=round(max(near, 0.0), 4))
        if lost > 0:
            info["warnings"].append(f"{lost * 100:.1f} % of the density above the contour is outside the new {b} px box")
        elif near > 0:
            info["warnings"].append(f"{near * 100:.1f} % of the density above the contour is within "
                                    f"{s.edge_margin_a:g} A of the new box's edge")
    info.update(box_in=int(n), crop_centre_px=[round(x, 3) for x in cl], crop_centre_a=[round(x * ap, 3) for x in cl],
                pose_rule=POSE_RULE_SHIFT, pose_shift_note="poses: A unchanged, t' = t + (A c)_xy with c the new "
                                                           "box's centre in the old map (A from its centre)")
    log(f"[voltools] crop_pad: {n} -> {b} px about ({', '.join(f'{x * ap:.1f}' for x in cl)}) A from the centre")
    return out, info, dict(R=torch.eye(3), c_a=(cc * ap).cpu(), flipped=False)


POSE_RULE_SHIFT = ("A map moved as out(r) = vol(R r + c) (r, c in A from the centre voxel; a shift of the density by d is "
                   "R = I, c = -d) keeps its particles' images when each pose (A, t) becomes (A R, t + (A c)_xy): "
                   "image = shift_t(projection_A(map)), t the shift_x_a / shift_y_a of the particle tables.")


def _map_op(project: Project, s: VolumeToolsSettings, op: str, inp: dict, hv, log):
    """filter / invert / symmetrize / stats: the same operation on the map and its halves."""
    ap = inp["apix"]
    v = _tensor(inp["map"])
    info = dict(warnings=[])
    if op == "filter":
        f = lambda x: filter_map(x, ap, s.filter_res_a, s.bfactor).cpu().numpy()       # noqa: E731
        info.update(filter_res_a=s.filter_res_a, bfactor=s.bfactor)
        if s.filter_res_a and s.filter_res_a < 2 * ap:
            info["warnings"].append(f"filter_res_a {s.filter_res_a:g} A is finer than Nyquist ({2 * ap:.2f} A): no low-pass")
    elif op == "invert":
        f = lambda x: (-_tensor(x)).cpu().numpy()                                     # noqa: E731
        info["inverted"] = True
    elif op == "symmetrize":
        sv, ccs = symmetrize_map(v, s.sym)
        info.update(sym=s.sym.upper(), operator_cc=ccs, operator_cc_min=min(ccs))
        if min(ccs) < 0.5:
            info["warnings"].append(f"the map does not hold {s.sym.upper()} about the box centre in RELION's axes (an "
                                    f"operator's copy correlates {min(ccs):.2f}): align it to the symmetry frame first "
                                    f"(the result averages unrelated density)")
        log(f"[voltools] {s.sym.upper()}: copies vs the map r = " + ", ".join(f"{x:.3f}" for x in ccs))
        out = dict(map=sv.cpu().numpy())
        if hv:
            out["half1"], out["half2"] = (symmetrize_map(h, s.sym)[0].cpu().numpy() for h in hv)
        return out, info
    else:                                       # stats: the map as it is, its numbers in the summary
        mask = None
        if s.mask:
            from .jobs import load_mask
            mask = load_mask(project, s.mask, v.shape[0], ap)
        st = map_statistics(v, ap, s.contour, s.mass_kda, mask)
        info["stats"] = st
        info["contour_volume_a3"] = st["contour"]["volume_a3"]
        if "mass_level" in st:
            info["mass_level"] = st["mass_level"]["level"]
        log(f"[voltools] stats: mean {st['mean']:.4g}, sd {st['sd']:.4g}, solvent sd {st['edge_sd']:.4g}; at "
            f"{st['contour']['level']:.4g}: {st['contour']['volume_a3']:.0f} A^3 (~{st['contour']['mass_kda']} kDa)")
        out = dict(map=np.asarray(inp["map"]))
        if hv:
            out["half1"], out["half2"] = hv
        return out, info
    out = dict(map=f(v))
    if hv:
        out["half1"], out["half2"] = (f(h) for h in hv)
    return out, info


def _local_scale_op(project: Project, job: Job, s: VolumeToolsSettings, op: str, inp: dict, log):
    """local_scale / amplify / attenuate (localscale.py): the map only - no half maps, so that nothing measures an FSC,
    a local resolution or a half-set record on a map modified for display. local_scale writes the scale map (0 - 1)
    as the map and the solvent confidence as local_scale_confidence.mrc; amplify / attenuate write the modified map."""
    from . import localscale as lsc
    ap = inp["apix"]
    v = _tensor(inp["map"])
    est = lsc.estimate(v, ap, lp_a=s.scale_lowpass_a, kernel_a=s.scale_kernel_a,
                       solvent_guard=s.solvent_guard or op == "local_scale")
    sc = est["scale"]
    conf = est["confidence"]
    content = conf > 0.5
    q = (lambda x: [round(float(t), 3) for t in torch.quantile(x[::max(1, x.numel() // 2_000_000)],
                                                                torch.tensor([0.1, 0.5, 0.9], device=x.device))]
         if x.numel() else None)
    info = dict(display_only=True, modified_for="display", scale_lowpass_a=s.scale_lowpass_a,
                scale_kernel_px=int(est["k"]), scale_kernel_a=round(est["k"] * est["apix_est"], 1),
                scale_tau=round(est["tau"], 4), scale_in_density=q(sc[content]),
                solvent_level=[round(float(x), 6) for x in est["solvent"]], warnings=[])
    if op == "local_scale":
        out = dict(map=sc.cpu().numpy())
        write_mrc(job.out("local_scale_confidence.mrc"), conf.cpu().numpy(), ap, origin_a=inp.get("origin"))
        info["note"] = SCALE_NOTE
        log("[voltools] local scale estimated (the map written is the scale, 0 - 1)")
    else:
        if op == "amplify":
            f = lsc.amplify_factor(est, s.scale_gamma, s.scale_cap)
        else:
            f = lsc.attenuate_factor(est, s.scale_gamma)
        out = dict(map=(v * f).cpu().numpy())
        info.update(scale_gamma=s.scale_gamma, scale_cap=s.scale_cap if op == "amplify" else None,
                    solvent_guard=bool(s.solvent_guard), factor_in_density=q(f[content]), note=DISPLAY_NOTE)
        if not s.solvent_guard:
            info["warnings"].append("solvent_guard off: the solvent was changed too, its noise with it")
        log(f"[voltools] {op}: map modified for display (no half maps written)")
    info["warnings"].append(info["note"])
    return out, info


def _arithmetic(project: Project, job: Job, s: VolumeToolsSettings, inp: dict, hv, log):
    """The map with the reference map (on the map's grid): subtract / add (the reference scaled to the map by least
    squares first with arith_scale) or match (the reference scaled to the map). Half maps: each with the reference's
    same half when both have them."""
    ap = inp["apix"]
    a = _tensor(inp["map"])
    n = a.shape[0]
    from .jobs import map_to_box
    if s.reference_path:
        rb, rap = _read(_path(project, s.reference_path))
        rh = None
        rname = os.path.basename(s.reference_path)
    else:
        rr = job_maps(project, job.params["reference"])
        rb, rap, rname = rr["map"], rr["apix"], rr["name"]
        rh = [rr["half1"], rr["half2"]] if rr["half1"] is not None else None
    grid = lambda x: map_to_box(x, rap, n, ap).to(a.device)                           # noqa: E731
    b = grid(rb)
    info = dict(warnings=[], reference=rname, arith=s.arith)
    if b.shape != a.shape or abs(rap - ap) > 1e-4 * ap:
        info["warnings"].append(f"the reference ({rb.shape[0]} px at {rap:.4f} A) was put on the map's grid ({n} px at "
                                f"{ap:.4f} A) by Fourier resampling, not aligned")
    w = None
    if s.mask:
        from .jobs import load_mask
        w = _tensor(load_mask(project, s.mask, n, ap), a.device)
    else:
        w = (body_mask(a) | body_mask(b)).float()
    sc, off = fit_scale(a, b, w) if (s.arith_scale or s.arith == "match") else (1.0, 0.0)
    info.update(scale=round(sc, 6), offset=round(off, 6))
    def comb(x, y):                                # subtract: A - (s B + o), the offset levels the solvent too;
        x, y = _tensor(x, a.device), _tensor(y, a.device)     # add: A + s B; match: s B + o
        return {"subtract": lambda: x - (sc * y + off), "add": lambda: x + sc * y,
                "match": lambda: sc * y + off}[s.arith]()
    out = dict(map=comb(a, b).cpu().numpy())
    if hv and rh is not None:
        for h in (1, 2):
            out[f"half{h}"] = comb(hv[h - 1], grid(rh[h - 1])).cpu().numpy()
    elif hv:
        info["warnings"].append("the reference has no half maps: the result has none")
    sel = w > 0.5
    if bool(sel.any()):
        info["residual_rms_in_mask"] = round(float((a[sel] - (sc * b[sel] + off)).pow(2).mean().sqrt()), 6)
    log(f"[voltools] arithmetic {s.arith}: reference x {sc:.4g} + {off:.4g}" + (" (fitted)" if s.arith_scale else ""))
    return out, info


def _poses_source(project: Project, ref, cls: int = 0):
    """The job (and class) whose poses go with a map job's map: the job itself when it holds poses (a refinement, a
    VolumeTools job that moved them), a Sharpen's refinement, a DensityModify's maps job; None otherwise."""
    from .jobinputs import holds, parse_ref
    if ref in (None, "", 0):
        return None
    jr, k = parse_ref(ref)
    j = project.job(jr)
    k = int(k or cls or 0)
    for _ in range(6):
        if "poses" in holds(project, j):
            return j, k
        nxt = j.params.get("refine") if j.type == "Sharpen" else j.params.get("maps") if j.type == "DensityModify" else None
        if nxt in (None, "", 0):
            return None
        jr, k2 = parse_ref(nxt)
        j, k = project.job(jr), int(k2 or j.params.get("cls") or k or 0)
    return None


def _move_poses(project: Project, job: Job, map_ref, cls: int, move: dict, summ: dict, log) -> dict:
    """move_poses: the poses of the map's particles (its own refinement's: _poses_source; one class of a job with classes)
    moved with the map (poses_for) into this job's particles table, so this job holds poses: a Refine3D, Reconstruct,
    LocalRefine ... takes it as its particles and continues in the new frame. params particles (the images) /
    aligned_to (the extraction the shifts are relative to) / poses_from."""
    from .abinitio import euler_to_matrix, matrix_to_euler
    from .jobinputs import images_of
    from .jobs import pose_particles, refinement_poses
    src = _poses_source(project, map_ref, cls)
    if src is None:
        msg = "move_poses: the map's job holds no poses (no refinement behind it): none written"
        summ.setdefault("warnings", []).append(msg)
        log(f"[voltools] {msg}")
        return {}
    pj, k = src
    from .project import has_classes
    rows = refinement_poses(project, pj, k if has_classes(pj) else 0, log=log)
    if "rot" not in rows:
        raise ValueError(f"move_poses: {pj.name}'s particles have no 3D poses")
    A = euler_to_matrix(torch.as_tensor(rows["rot"]), torch.as_tensor(rows["tilt"]), torch.as_tensor(rows["psi"]))
    t = torch.stack([torch.as_tensor(rows["shift_x_a"], dtype=torch.float32),
                     torch.as_tensor(rows["shift_y_a"], dtype=torch.float32)], 1)
    A2, t2 = poses_for(A, t, move["R"], move["c_a"], move["flipped"])
    rr, tt, pp = (x.numpy().astype(np.float32) for x in matrix_to_euler(A2))
    cols = dict(uid=np.asarray(rows["uid"], np.int64), rot=rr, tilt=tt, psi=pp,
                shift_x_a=t2[:, 0].numpy().astype(np.float32), shift_y_a=t2[:, 1].numpy().astype(np.float32))
    for c in ("half", "fit", "maxprob", "used", "copy", "scale"):
        if c in rows:
            cols[c] = np.asarray(rows[c])
    project.table(job, "particles").write(cols, np.asarray(rows["movie"], np.int64))
    project.table(job, "particles").close()
    im, al = images_of(project, pj), pose_particles(project, pj)
    project.update_params(job, particles=im.id, aligned_to=al.id, poses_from=pj.id, poses_class=int(k))
    dt = (t2 - t).norm(dim=1)
    log(f"[voltools] move_poses: {len(cols['uid']):,} poses of {pj.name}" + (f" class {k}" if k else "")
        + f" moved with the map (shifts changed by {float(dt.median()):.2f} A median)")
    return dict(poses_moved=int(len(cols["uid"])), poses_from=pj.name + (f":{k}" if k else ""),
                poses_shift_change_a=round(float(dt.median()), 3), particles=int(len(cols["uid"])))


def _composite(project: Project, job: Job, s: VolumeToolsSettings, inp: dict, hv, log):
    from .jobs import load_mask
    ap, n = inp["apix"], inp["map"].shape[0]
    cons = _tensor(inp["map"])
    maps, masks, halves, names = [], [], [], []
    for i, k in enumerate(s.locals):
        lm = job_maps(project, k)
        names.append(lm["name"])
        v = _tensor(lm["map"])
        if abs(lm["apix"] - ap) > 1e-4 * ap or v.shape[0] != n:
            v, _ = resample(v, lm["apix"], ap, n)
        hl = None
        if lm["half1"] is not None:
            hl = [resample(lm[f"half{h}"], lm["apix"], ap, n)[0] for h in (1, 2)]
        mref = s.local_masks[i] if s.local_masks else (lm["mask"] or "")
        if not mref:
            raise ValueError(f"composite: {lm['name']} has no mask.mrc; give local_masks")
        m = torch.as_tensor(load_mask(project, mref, n, ap)).to(v.device)
        if s.align_locals:
            r = align_maps(v, cons, ap, mask=m, local=True, log=log)
            v = r["aligned"]
            if hl is not None:
                hl = [transform_map(h, r["R"], r["t_a"] / ap) for h in hl]
        maps.append(v)
        masks.append(m)
        halves.append(hl)
    use_halves = hv is not None and all(h is not None for h in halves)
    c = composite_map(cons, maps, masks, ap, consensus_halves=hv if use_halves else None,
                      local_halves=halves if use_halves else None, match_scale=s.match_scale, log=log)
    out = dict(map=c["map"].cpu().numpy())
    if c["half1"] is not None:
        out["half1"], out["half2"] = c["half1"].cpu().numpy(), c["half2"].cpu().numpy()
    w0, ws = c["weights"]
    wmap = torch.zeros_like(w0)
    for i, w in enumerate(ws):                        # which map wins each voxel (figure)
        wmap = torch.where(w > 0.5, torch.full_like(w0, i + 1.0), wmap)
    write_mrc(job.out("composite_weights.mrc"), wmap.cpu().numpy(), ap, origin_a=inp.get("origin"))
    info = dict(locals=names, scales=[round(x, 4) for x in c["scales"]],
                weight_share=[round(float(w.mean()), 4) for w in [w0] + ws])
    if c["half1"] is not None:
        from .abinitio import fsc_maps
        from .plots3d import fsc_figure
        box_a = n * ap
        curves = [("composite halves", fsc_maps(c["half1"], c["half2"]).cpu().numpy())]
        if hv is not None:
            curves.append(("consensus halves", fsc_maps(_tensor(hv[0]), _tensor(hv[1])).cpu().numpy()))
        fsc_figure(job.out("fsc.png"), curves, box_a, ap, f"{job.name} · composite of {inp['name']} + "
                   + ", ".join(names), heading="Half-map FSC (unmasked)")
    return out, info


def key(s: dict) -> str:
    op = s.get("operation", "")
    if not s.get("box"):
        return op
    out = {"align": lambda: (f"{'hand flipped · ' if s.get('hand_flipped') else ''}{s.get('rotation_deg', 0):.1f}° · "
                             f"FSC 0.5 {s.get('fsc_masked_05_a', s.get('fsc_05_a', ''))} Å"),
           "composite": lambda: f"composite of {1 + len(s.get('locals') or [])} maps",
           "fetch_emdb": lambda: f"EMD-{s.get('emdb_id', '')}",
           "flip_hand": lambda: "hand flipped",
           "shift": lambda: "moved " + ", ".join(f"{x:+.1f}" for x in (s.get("shift_a") or [0, 0, 0])) + " Å",
           "crop_pad": lambda: f"box {s.get('box_in', '')} → {s['box']}",
           "filter": lambda: " · ".join(x for x in (f"{s['filter_res_a']:g} Å" if s.get("filter_res_a") else "",
                                                     f"B {s['bfactor']:g}" if s.get("bfactor") else "") if x),
           "symmetrize": lambda: f"{s.get('sym', '')} · r ≥ {s.get('operator_cc_min', 0):.2f}",
           "arithmetic": lambda: f"{s.get('arith', '')} · ×{s.get('scale', 1):.3g}",
           "stats": lambda: f"{s.get('contour_volume_a3', 0) / 1000:.0f} nm³ at the contour",
           "invert": lambda: "inverted",
           "local_scale": lambda: "local scale · for display",
           "amplify": lambda: f"amplified γ {s.get('scale_gamma', 0):g} · for display",
           "attenuate": lambda: f"attenuated γ {s.get('scale_gamma', 0):g} · for display"}.get(op, lambda: op)()
    if s.get("poses_moved"):
        out += f" · {s['poses_moved']:,} poses"
    return f"{out} · {s['box']} px · {s.get('apix', 0):.3f} Å" + warn_mark(s)


def spec():
    """The VolumeTools entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("VolumeTools", "map tools: flip the hand, resample, align maps onto another (with the hand, their "
                   "FSC and optionally their particles' poses), move the map in its box, crop / pad about a point, "
                   "filter, invert, map arithmetic, symmetrise with a given point group, map statistics, composite of "
                   "focused maps, a map from the EMDB, or the local scale of a map and a copy amplified or attenuated by "
                   "it for display", VolumeToolsSettings,
                   (Input("map", (), optional=True, kind="map",
                          doc="the job whose map is used (or map_path / fetch_emdb)"),
                    Input("reference", (), optional=True, kind="map",
                          doc="align / arithmetic: the map aligned onto or combined with (or reference_path)"),
                    Input("maps", (), optional=True, kind="map", many=True, setting=True,
                          doc="align: more maps aligned onto the same reference, each into a job of its own"),
                    Input("locals", ("LocalRefine",), optional=True, kind="map", many=True, setting=True, exact=True,
                          classes=False, doc="composite: the LocalRefine jobs whose focused maps are stitched into "
                                             "the map")),
                   volume_tools_job, run_volume_tools, key=key, figures=("map_views.png", "fsc.png"),
                   holds=("map", "halves", "poses"))

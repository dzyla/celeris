# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""3D picking in tomograms (TomoPick job): template matching with a reference map over rotations, a blob (solid
sphere) mode, spheres (vesicles, virus-like particles: shells over a range of radii, then particles sampled on their
surfaces with the surface normal as their pose prior, as RELION 5's sphere picker), and importing picks from RELION 5
(a particles.star, or the sphere annotations of relion_python_tomo_pick spheres).

Matching (template and blob modes, and the shells of the spheres mode) is the fast local normalised
cross-correlation (FLCF, Roseman 2003) with a spherical mask, in Fourier space over the whole tomogram: score =
sum_mask(T (V - mean_V)) / (N sigma_T sigma_V,local), between -1 and 1. The template is what a particle looks like in
this tomogram: the reference resampled to the voxel size, dark if the tomogram is (dense = negative in a weighted
back-projection of micrographs), band-passed as the tomogram, and after each rotation multiplied in Fourier space by
the tomogram's transfer function: the planes its tilts filled (the missing wedge, from the tilt geometry itself) with
the CTF x dose weight of the tilt that filled each plane (|CTF| for a phase-flipped tomogram, none for a deconvolved
one). Rotations: near-uniform directions x in-plane steps; for Cn templates the in-plane range is 360 / n.

Candidates (local maxima at least min_distance_a apart) keep their scores, as 2D picks: the threshold is applied to
them (auto: a noise model of the candidate scores) and can be changed without matching again (`rethreshold`).

Coordinates: X (Å) in the alignment frame of tomo_io's geometry; a TomoReconstruct voxel (iz, iy, ix) is at
((ix - nx // 2) a, (iy - ny // 2) a, (iz - nz // 2) a + z_offset_a). RELION's centred coordinates of the same series
are X - (0, 0, z_offset_a) (write_relion_tilt_series moves the shifts accordingly).

Poses (RELION, abinitio.euler_to_matrix): rlnTomoSubtomogram (rot, tilt, psi) is the matrix that maps the reference
frame to the tomogram (a tilt's projection of the particle = the tilt's projection x that matrix). Template matching:
the best rotation. Spheres: as RELION's
get_particle_poses spheres - z along the outward normal, a random in-plane angle, the basis turned 90° about y so that
rlnAngleTilt = 90 (prior tilt 90, psi 0).

    j = jobs.new_job(project, "TomoPick", dict(tomograms=rec.id), dict(mode="template", reference="ref.mrc",
                     diameter_a=300, symmetry="C6"))
"""
from __future__ import annotations

import glob
import hashlib
import math
import os
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from . import pathmap
from . import gpu
from .splat import correlation_reference, cross_spectrum
from .engine import Optics, ctf_2d, gpu_free
from .jobspec import params_of, settings_of
from .clock import since
from .project import logged
from .tomo_live import series_live_cleared

PICK_COLUMNS = ("uid", "x_a", "y_a", "z_a", "score", "keep", "sub_rot", "sub_tilt", "sub_psi", "rot", "tilt", "psi",
                "tilt_prior", "psi_prior", "sphere", "subset")


# ------------------------------------------------------------------------------------------------ ids and poses
def particle_uids(name: str, X: np.ndarray, salt: str = "") -> np.ndarray:
    """63-bit ids of 3D picks: hash of the series name and the position (0.1 Å) - the same pick in every job.

    Unique within the call (one series): a pick within the 0.1 Å rounding of an earlier one (RELION stars hold such
    pairs: EMPIAR-10164's start, 5 pairs in 30,596) is hashed again with its occurrence number. Every reader keys the
    particles by (series, uid); a shared uid gave one particle both particles' tilt rows."""
    out = np.empty(len(X), np.int64)
    used, again = set(), {}
    for i, p in enumerate(np.round(np.asarray(X, np.float64), 1)):
        key = f"{name}|{p[0]:.1f}|{p[1]:.1f}|{p[2]:.1f}|{salt}"
        k = again.get(key, 0)
        while True:
            h = hashlib.sha256((key if k == 0 else f"{key}|{k}").encode()).digest()
            u = int.from_bytes(h[:8], "little") & ((1 << 63) - 1)
            k += 1
            if u not in used:
                break
        again[key] = k
        used.add(u)
        out[i] = u
    return out


def euler(M: np.ndarray) -> np.ndarray:
    """RELION (rot, tilt, psi) deg (n, 3) of matrices (n, 3, 3) (abinitio.matrix_to_euler)."""
    from .abinitio import matrix_to_euler
    if len(M) == 0:
        return np.zeros((0, 3), np.float32)
    r, t, p = matrix_to_euler(torch.as_tensor(np.asarray(M), dtype=torch.float64))
    return np.stack([r.numpy(), t.numpy(), p.numpy()], 1).astype(np.float32)


def matrices(angles: np.ndarray) -> np.ndarray:
    """(n, 3, 3) RELION matrices of (rot, tilt, psi) deg (n, 3)."""
    from .abinitio import euler_to_matrix
    a = np.asarray(angles, np.float64).reshape(-1, 3)
    return euler_to_matrix(a[:, 0], a[:, 1], a[:, 2]).double().numpy()


def fibonacci_sphere(n: int) -> np.ndarray:
    """n near-evenly spaced unit vectors (n, 3): the Fibonacci lattice offset for even nearest distances (eps 0.36,
    morphosamplers' sphere sampler, BSD 3-Clause: celeris/licenses/NOTICE; the one RELION 5's sphere picker uses)."""
    i = np.arange(n, dtype=np.float64)
    phi = 2 * np.pi * i / ((1 + 5 ** 0.5) / 2)
    eps = 0.36
    theta = np.arccos(np.clip(1 - 2 * (i + eps) / max(n - 1 + 2 * eps, 1e-9), -1, 1))
    return np.stack([np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), np.cos(theta)], 1)


def n_on_sphere(radius_a: float, spacing_a: float) -> int:
    """Points on a sphere for a spacing: the density of morphosamplers' sphere sampler, the one RELION 5's sphere picker
    uses (n = 1 / (A s^2) - B / A, s = spacing / radius, A = 0.07726122, B = 0.02657319: morphosamplers' fitted
    constants, BSD 3-Clause, celeris/licenses/NOTICE)."""
    s = spacing_a / max(radius_a, 1e-6)
    return max(1, int(1 / (s * s * 0.07726122) - 0.02657319 / 0.07726122))


def sphere_poses(centre_a, radius_a: float, spacing_a: float, rng: np.random.Generator):
    """Particles on a sphere: positions (n, 3) Å and RELION subtomogram angles (n, 3) - z along the outward normal,
    random in-plane angle, basis turned +90° about y (so the particle's rlnAngleTilt prior is 90)."""
    n = n_on_sphere(radius_a, spacing_a)
    z = fibonacci_sphere(n)
    pos = z * radius_a + np.asarray(centre_a, np.float64)
    from .tomogeom import oriented_poses
    return pos, oriented_poses(z, rng.uniform(0, 360, n))        # the subtomogram frame -> tomogram


# ------------------------------------------------------------------------------------------------ tomograms
@dataclass
class Tomogram:
    """A tomogram on the host or GPU: data (nz, ny, nx), voxel size per axis (z, y, x) Å, z offset (Å)."""
    data: torch.Tensor
    apix: tuple
    z_offset_a: float = 0.0

    @property
    def shape(self):
        return tuple(self.data.shape)

    def to_angstrom(self, idx: np.ndarray) -> np.ndarray:
        """Voxel indices (n, 3) (z, y, x), may be fractional -> X (n, 3) (x, y, z) Å in the alignment frame."""
        idx = np.asarray(idx, np.float64).reshape(-1, 3)
        nz, ny, nx = self.shape
        az, ay, ax = self.apix
        return np.stack([(idx[:, 2] - nx // 2) * ax, (idx[:, 1] - ny // 2) * ay,
                         (idx[:, 0] - nz // 2) * az + self.z_offset_a], 1)

    def to_voxel(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float64).reshape(-1, 3)
        nz, ny, nx = self.shape
        az, ay, ax = self.apix
        return np.stack([(X[:, 2] - self.z_offset_a) / az + nz // 2, X[:, 1] / ay + ny // 2, X[:, 0] / ax + nx // 2], 1)


def load_tomogram(project, ts_set, ts: int, device=None, copy=None) -> Tomogram:
    """The series' TomoReconstruct tomogram (tilt_series.json "tomogram"), or its copy in a Denoise / TomoDewedge job
    (copy: that job): the same field of view and centre, Fourier-binned or not, so each axis' voxel is the
    tomogram's x its size / the copy's."""
    import mrcfile
    ser = ts_set.series[ts]
    info = ser.get("tomogram")
    if not info:
        raise ValueError(f"{ser['name']}: no tomogram (pick from a TomoReconstruct job)")
    path = project.abs(info["path"]) if copy is None else copy_path(copy, ser["name"])
    with mrcfile.open(path, permissive=True) as m:
        v = torch.as_tensor(np.asarray(m.data, np.float32), device=device or "cpu")
        hdr = float(m.voxel_size.x)
    a = float(info["apix"])
    z0 = float(info.get("z_offset_a") or 0.0)
    if copy is None:
        return Tomogram(v, (a, a, a), z0)
    shape = info.get("shape") or v.shape
    ap = tuple(a * float(n) / float(m_) for n, m_ in zip(shape, v.shape))
    if v.dim() != 3 or (hdr > 0 and abs(hdr / ap[2] - 1) > 0.01):
        raise ValueError(f"{ser['name']}: {copy.name}'s tomogram ({tuple(v.shape)}, {hdr:.3f} Å) is not a binned copy "
                         f"of the reconstruction ({tuple(shape)}, {a:.3f} Å)")
    return Tomogram(v, ap, z0)


def rebin(tomo: Tomogram, apix: float) -> Tomogram:
    """Fourier binning to about apix (each axis exact: even size, voxel = old size x old n / new n)."""
    nz, ny, nx = tomo.shape
    new = [max(2, int(round(n * a / apix / 2)) * 2) for n, a in zip((nz, ny, nx), tomo.apix)]
    if tuple(new) == (nz, ny, nx):
        return tomo
    ft = torch.fft.rfftn(tomo.data.float(), norm="forward")
    # new voxel j samples old position j n / m, so the new centre m // 2 lands on n / 2: the old centre n // 2 (0 Å)
    # only for even n. An odd axis is moved by half an old voxel first, so voxel n // 2 stays at 0 Å.
    for ax, n in enumerate((nz, ny, nx)):
        if n % 2:
            f = (torch.fft.rfftfreq if ax == 2 else torch.fft.fftfreq)(n, device=ft.device)
            ramp = torch.exp(-1j * math.pi * f).to(ft.dtype)       # exp(-2 pi i f s), s = 1/2 voxel
            ft *= ramp.reshape([-1 if a == ax else 1 for a in range(3)])
    out = ft.new_zeros(new[0], new[1], new[2] // 2 + 1)
    hz, hy = min(new[0], nz) // 2, min(new[1], ny) // 2
    hx = min(new[2], nx) // 2 + 1
    for zs, zd in ((slice(0, hz), slice(0, hz)), (slice(nz - hz, nz), slice(new[0] - hz, new[0]))):
        for ys, yd in ((slice(0, hy), slice(0, hy)), (slice(ny - hy, ny), slice(new[1] - hy, new[1]))):
            out[zd, yd, :hx] = ft[zs, ys, :hx]
    del ft
    v = torch.fft.irfftn(out, s=new, norm="forward")
    return Tomogram(v, tuple(a * n / m for a, n, m in zip(tomo.apix, (nz, ny, nx), new)), tomo.z_offset_a)


def freq3(shape, apix, dev, half=True):
    """Frequency components (kz, ky, kx) in 1/Å of a (r)fftn grid, broadcastable."""
    nz, ny, nx = shape
    az, ay, ax = apix if isinstance(apix, (tuple, list)) else (apix,) * 3
    kz = torch.fft.fftfreq(nz, d=az, device=dev)[:, None, None]
    ky = torch.fft.fftfreq(ny, d=ay, device=dev)[None, :, None]
    kx = (torch.fft.rfftfreq if half else torch.fft.fftfreq)(nx, d=ax, device=dev)[None, None, :]
    return kz, ky, kx


def bandpass(ft: torch.Tensor, shape, apix, lo_a: float, hi_a: float) -> torch.Tensor:
    """Soft band-pass of an rfftn spectrum: Gaussian high-pass at 1 / lo_a (0: none), cosine low-pass to 1 / hi_a."""
    kz, ky, kx = freq3(shape, apix, ft.device)
    k = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
    w = torch.ones_like(k)
    if lo_a > 0:
        w = w * (1 - torch.exp(-0.5 * (k * lo_a) ** 2))
    if hi_a > 0:
        hi, lo = 1 / hi_a, 0.8 / hi_a
        w = w * torch.where(k <= lo, torch.ones_like(k), 0.5 * (1 + torch.cos(math.pi * ((k - lo) / (hi - lo)).clamp(0, 1))))
    return ft * w


# ------------------------------------------------------------------------------------------------ transfer function
@dataclass
class TiltTransfer:
    """What the tomogram's tilts did to its Fourier space: beam directions n_t (T, 3) in the tomogram frame, the CTF
    of each tilt (defocus U, V, angle, scale) and pre-exposure, how the tomogram treated the CTF."""
    normals: np.ndarray
    ctf: np.ndarray | None = None
    dose: np.ndarray | None = None
    optics: Optics | None = None
    mode: str = "none"                  # none (CTF in the tomogram) | flip (|CTF|) | deconv (corrected: no CTF)
    step_deg: float = 3.0

    @classmethod
    def of(cls, ts_set, ts: int, use_ctf: bool = True):
        ser = ts_set.series[ts]
        rows, A, _ = ts_set.geometry(ts)
        tilt = np.asarray(ts_set.tilts["tilt_deg"])[rows]
        st = float(np.median(np.diff(np.sort(tilt)))) if len(tilt) > 1 else 3.0
        ctf = None
        if use_ctf and ser.get("ctf"):
            from .tomo_extract import ctf_scale
            from .tomo_reconstruct import no_ctf_why, tilts_without_ctf
            bad = tilts_without_ctf(ts_set, rows)   # (a NaN defocus made the template's transfer function NaN)
            if bad.any():
                raise ValueError(f"{ser.get('name')}: {int(bad.sum())} tilts have no CTF values (tilt angles "
                                 f"{', '.join(f'{a:g}' for a in tilt[bad][:6])}){no_ctf_why(ts_set, rows, bad)}: leave "
                                 "them out (TomoAlign exclude) or give their defocus")
            sc = ctf_scale(ts_set, rows)
            ctf = np.c_[ts_set.column("defocus_u")[rows], ts_set.column("defocus_v")[rows],
                        ts_set.column("defocus_angle")[rows], sc]
        return cls(np.asarray(A[:, 2, :], np.float64), ctf, np.asarray(ts_set.tilts["pre_exposure"])[rows],
                   Optics(ser["kv"], ser["cs_mm"], ser["amp_contrast"]),
                   (ser.get("tomogram") or {}).get("ctf", "none"), max(st, 0.5))

    def weight(self, box: int, apix: float, dev) -> torch.Tensor:
        """Transfer function on the rfftn grid of a box^3 template: max over tilts of each plane's coverage (the
        wedge), times the coverage-weighted mean CTF x dose weight of the planes there (|CTF| for flip, none for
        deconv)."""
        kz, ky, kx = freq3((box,) * 3, apix, dev)
        k = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
        sig = torch.clamp(k * math.sin(math.radians(self.step_deg) / 2), min=1.0 / (box * apix))
        cover = torch.zeros_like(k)
        num = torch.zeros_like(k)
        den = torch.zeros_like(k)
        use_ctf = self.ctf is not None and self.mode != "deconv"
        if use_ctf:
            from .tomo_extract import dose_weight
            kk = torch.linspace(0, float(k.max()) * 1.001, 512, device=dev)
        for t, n in enumerate(self.normals):
            d = (kx * n[0] + ky * n[1] + kz * n[2]).abs()
            g = torch.exp(-0.5 * (d / sig) ** 2)
            cover = torch.maximum(cover, g)
            if use_ctf:
                c = self.ctf[t]
                p = torch.tensor([[0.5 * (c[0] + c[1]), 0.5 * (c[0] + c[1]), 0.0, 0.0, 0.0, c[3]]], dtype=gpu.wide(dev),
                                 device=dev)
                prof = ctf_2d(p, self.optics, kk, torch.zeros(1, device=dev), 1.0, bfactor=False)[0, :, 0]
                if self.mode == "flip":
                    prof = prof.abs()
                prof = prof * dose_weight(kk, torch.tensor([float(self.dose[t])], device=dev), self.optics.voltage_kv)[0]
                i = (k / kk[-1] * (len(kk) - 1)).round().long().clamp(0, len(kk) - 1)
                num += g * prof[i]
                den += g
        if use_ctf:
            return cover * num / den.clamp_min(1e-6)
        return cover


# ------------------------------------------------------------------------------------------------ templates
def soft_ball(box: int, radius_px: float, edge_px: float = 2.0, dev="cpu") -> torch.Tensor:
    """(box, box, box) 1 inside radius, cosine edge of edge_px; centre at box // 2."""
    r = torch.arange(box, device=dev, dtype=torch.float32) - box // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    e = max(edge_px, 1e-3)
    return torch.where(rr <= radius_px, torch.ones_like(rr),
                       torch.where(rr < radius_px + e, 0.5 + 0.5 * torch.cos(math.pi * (rr - radius_px) / e), torch.zeros_like(rr)))


def resample_map(vol: np.ndarray, apix_in: float, apix_out: float) -> np.ndarray:
    """A map Fourier-cropped / padded to about apix_out (even box, centre kept at n // 2)."""
    n = vol.shape[0]
    m = max(4, int(round(n * apix_in / apix_out / 2)) * 2)
    if m == n:
        return np.asarray(vol, np.float32)
    v = torch.as_tensor(np.asarray(vol, np.float32))
    ft = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(v), norm="forward"))
    out = torch.zeros((m, m, m), dtype=ft.dtype)
    k = min(n, m)                       # centre on centre: the zero frequency sits at n // 2 / m // 2 (an odd box
    a, b = n // 2 - k // 2, m // 2 - k // 2     # into an even one put it one bin off: a constant map came out -1..+1)
    out[b:b + k, b:b + k, b:b + k] = ft[a:a + k, a:a + k, a:a + k]
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(out), norm="forward")).real.numpy().astype(np.float32)


def shell(box: int, radius_px: float, width_px: float, dev="cpu") -> torch.Tensor:
    """A spherical shell of density (Gaussian profile, FWHM width_px) of radius radius_px, centre box // 2."""
    r = torch.arange(box, device=dev, dtype=torch.float32) - box // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    s = max(width_px, 1.0) / 2.355
    return torch.exp(-0.5 * ((rr - radius_px) / s) ** 2)


def rotate(vol: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """vol (b, b, b) (z, y, x; centre b // 2) rotated by matrices M (R, 3, 3) acting on (x, y, z): out_r(X) =
    vol(M_r^T X), trilinear, zero outside. Returns (R, b, b, b)."""
    b = vol.shape[0]
    dev = vol.device
    r = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    Z, Y, X = torch.meshgrid(r, r, r, indexing="ij")
    P = torch.stack([X, Y, Z], -1).reshape(-1, 3)                    # (b^3, 3) x, y, z
    src = P @ M.float()                                              # (R, b^3, 3): M^T X as row vectors
    g = (src + b // 2) / (b - 1) * 2 - 1                             # grid_sample: x, y, z order, align_corners
    g = g.reshape(len(M), b, b, b, 3)
    return torch.nn.functional.grid_sample(vol[None, None].expand(len(M), 1, b, b, b), g, mode="bilinear",
                                           padding_mode="zeros", align_corners=True)[:, 0]


def rotation_grid(step_deg: float, symmetry: str = "C1") -> np.ndarray:
    """RELION matrices (R, 3, 3) covering SO(3) at about step_deg: Fibonacci directions of the particle's z axis
    (psi, tilt) x rot in [0, 360 / n) for Cn (the whole circle otherwise)."""
    from .abinitio import sphere_directions
    if step_deg >= 180:
        return np.eye(3)[None]
    psi, tilt = sphere_directions(step_deg)
    sym = symmetry.upper().strip()
    n = int(sym[1:]) if sym.startswith("C") and sym[1:].isdigit() else 1
    rots = np.arange(0, 360.0 / n - 1e-6, step_deg)
    ang = np.array([[r, t, p] for t, p in zip(tilt.numpy(), psi.numpy()) for r in rots])
    return matrices(ang)


# ------------------------------------------------------------------------------------------------ matching
def local_stats(vf: torch.Tensor, shape, mask: torch.Tensor):
    """Mean and std of the tomogram under the mask at every voxel (FFT convolutions); vf = rfftn(tomogram)."""
    mp = pad_centred(mask, shape)
    mf = torch.fft.rfftn(mp)
    n = float(mask.sum())
    mean = torch.fft.irfftn(vf * mf.conj(), s=shape) / n
    v = torch.fft.irfftn(vf, s=shape)
    v2f = torch.fft.rfftn(v * v)
    del v
    var = torch.fft.irfftn(v2f * mf.conj(), s=shape) / n - mean * mean
    return mean, var.clamp_min_(1e-12).sqrt_()


def pad_centred(small: torch.Tensor, shape) -> torch.Tensor:
    """A box (b, b, b) with its centre at b // 2 placed at the origin of a volume of `shape` (wrapped)."""
    b = small.shape[-1]
    out = small.new_zeros(tuple(small.shape[:-3]) + tuple(shape))
    out[..., :b, :b, :b] = small
    return torch.roll(out, (-(b // 2),) * 3, (-3, -2, -1))


def normalise_in_mask(t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Templates (R, b, b, b) zero-mean, unit-variance under the mask, zero outside (weighted by the soft mask)."""
    w = mask[None]
    n = w.sum()
    m = (t * w).sum((-3, -2, -1), keepdim=True) / n
    t = (t - m) * w
    s = torch.sqrt((t * t).sum((-3, -2, -1), keepdim=True) / n).clamp_min(1e-12)
    return t / s


# working memory of the FLCF per voxel of a tile (float32 volumes: tomogram spectrum, local mean / std, cover, best,
# index, a template's spectrum, its correlation and the comparison's temporaries); a 1210 x 860 x 400 tomogram in one
# piece took 24.8 GB on the GPU at batch 1, past the budget (one of our tilt series, EMD-42593 template)
TILE_BYTES_PER_VOXEL = 56


def match(tomo: Tomogram, templates: torch.Tensor, mask: torch.Tensor, rotations: np.ndarray | None,
          transfer: torch.Tensor | None, band=(0.0, 0.0), log=None, batch: int = 0, min_cover: float = 0.6,
          tiles: int = 0, surface: "SurfaceField | None" = None, stats: dict | None = None):
    """Best FLCF score over templates x rotations at every voxel: (score (nz, ny, nx), best index (int32), lists of
    template / rotation per index). templates (K, b, b, b) on the tomogram's voxel size (e.g. shells of several
    radii, or one map); rotations (R, 3, 3) or None (rotation-free templates); transfer: rfftn weight on the b^3 grid
    applied after the rotation (missing wedge, CTF). band = (lo_a, hi_a) of the tomogram's band-pass (also on the
    templates). The tomogram is band-passed, then zero-padded by half a template box on every side (no wrapped
    correlation; a template larger than the slab's thickness still fits). Voxels whose mask is less than min_cover
    inside the tomogram score -1. The correlation runs on pieces along x (tiles; 0: as many as the GPU budget needs,
    engine.gpu_free), each with half a template box of its neighbours' data on both sides, so the scores are those of
    the whole tomogram. surface (SurfaceField): only voxels in its shell count, each only for rotations whose template
    z axis (M[:, 2]) lies within its cone about the voxel's membrane normal; the rest score -1. stats (a dict):
    filled with the mean and standard deviation of the score over every template x rotation and every voxel inside
    the tomogram (pytom-match-pick's sigma), the number of voxels and of templates x rotations."""
    dev = tomo.data.device
    shape0 = tomo.shape
    apix = tomo.apix
    a_iso = float(np.mean(apix))
    b = templates.shape[-1]
    p = b // 2 + 1
    v = torch.fft.irfftn(bandpass(torch.fft.rfftn(tomo.data.float()), shape0, apix, *band), s=shape0)
    v = torch.nn.functional.pad(v, (p, p, p, p, p, p)).cpu()
    shape = tuple(v.shape)
    nx = shape0[2]
    if tiles <= 0:                               # a piece is its core plus half a template box on each side: the
        tiles = 1                                # smallest number whose pieces (padding included) fit the budget
        if gpu.is_gpu(dev):                      # (counting the whole tomogram alone made 5 pieces of 100 + 146
            col = (TILE_BYTES_PER_VOXEL + (16 if surface is not None else 0)) * float(shape[0] * shape[1])   # voxels
            budget = max(0.85 * gpu_free(dev), 1.0)          # on a 5 GB share: out of memory in the first piece)
            while tiles < max(1, nx // max(p, 1)) and (math.ceil(nx / tiles) + 2 * p) * col > budget:
                tiles += 1
    tiles = int(min(tiles, max(1, nx // max(p, 1))))
    core = int(math.ceil(nx / tiles))
    spans = [(x0, min(nx, x0 + core)) for x0 in range(0, nx, core)]
    if log is not None and len(spans) > 1:
        log(f"[tomo pick] {len(spans)} pieces along x ({core} voxels each) within the GPU budget")
    n = float((mask * mask).sum())
    msum = float(mask.sum())

    def piece(x0, x1):
        sub = v[:, :, x0:x1 + 2 * p].to(dev)
        sh = tuple(sub.shape)
        vf = torch.fft.rfftn(sub)
        inside = torch.zeros(sh, device=dev)
        inside[p:p + shape0[0], p:p + shape0[1], :] = 1
        inside[:, :, :max(0, p - x0)] = 0                       # the zero padding beyond the tomogram's x edges
        inside[:, :, sh[2] - max(0, x1 + p - nx):] = 0
        del sub
        return vf, sh, inside

    # the std floor from the whole tomogram (every other voxel), as one piece would have it
    samples = []
    for x0, x1 in spans:
        vf, sh, _ = piece(x0, x1)
        _, std = local_stats(vf, sh, mask)
        g0 = x0 + (x0 % 2)                                       # global even x
        samples.append(std[p:p + shape0[0]:2, p:p + shape0[1]:2, p + g0 - x0:p + x1 - x0:2].reshape(-1).cpu())
        del vf, std
    floor = 0.1 * float(torch.cat(samples).median())
    del samples
    tb = bandpass(torch.fft.rfftn(templates.float(), dim=(-3, -2, -1)), (b, b, b), a_iso, *band)
    templates = torch.fft.irfftn(tb, s=(b, b, b), dim=(-3, -2, -1))
    R = [None] if rotations is None else list(range(len(rotations)))
    Mt = None if rotations is None else torch.as_tensor(np.asarray(rotations), dtype=torch.float32, device=dev)
    items = [(k, r) for k in range(len(templates)) for r in R]
    out_best = torch.full(shape0, -1.0)
    out_arg = torch.zeros(shape0, dtype=torch.int32)
    acc = [0.0, 0.0, 0.0]                                            # sum, sum of squares, count (stats)
    t0 = time.time()
    for ti, (x0, x1) in enumerate(spans):
        vf, sh, inside = piece(x0, x1)
        _, std = local_stats(vf, sh, mask)
        # back-projected corners hold (nearly) nothing: dividing by their local spread gave scores of 100 - 180 (the
        # FLCF is at most 1), the top picks of every tomogram (one of our tilt series)
        std = std.clamp_min(floor)
        cover = torch.fft.irfftn(torch.fft.rfftn(inside) * torch.fft.rfftn(pad_centred(mask, sh)).conj(), s=sh)
        cover /= msum
        del inside
        if stats is not None:                                    # the voxels this piece reports, inside the tomogram
            valid = torch.zeros(sh, dtype=torch.bool, device=dev)
            valid[p:p + shape0[0], p:p + shape0[1], p:p + x1 - x0] = True
            valid &= cover >= min_cover
            nvalid = float(valid.sum())
            valid = valid.reshape(-1).float()
        best = torch.full(sh, -1.0, device=dev)
        arg = torch.zeros(sh, dtype=torch.int32, device=dev)
        if surface is not None:                                  # this piece's normals / shell on the padded grid
            nrm = torch.zeros((3,) + sh)
            nrm[:, p:p + shape0[0], p:p + shape0[1], p:p + x1 - x0] = surface.normals[:, :, :, x0:x1].float()
            nrm = nrm.to(dev)
            axes = torch.as_tensor(np.asarray(rotations)[:, :, 2] if rotations is not None else np.zeros((1, 3)),
                                   dtype=torch.float32, device=dev)
        bt = batch
        if bt <= 0:
            per = np.prod(sh) * 4 * 6
            bt = max(1, min(16, int(0.4 * gpu_free(dev) / per))) if gpu.is_gpu(dev) else 2
        vf = correlation_reference(vf)
        for i0 in range(0, len(items), bt):
            chunk = items[i0:i0 + bt]
            ts = []
            for k, r in chunk:
                t = templates[k]
                if r is not None:
                    t = rotate(t, Mt[r:r + 1])[0]
                ts.append(t)
            t = torch.stack(ts)
            if transfer is not None:
                t = torch.fft.irfftn(torch.fft.rfftn(t, dim=(-3, -2, -1)) * transfer, s=(b, b, b), dim=(-3, -2, -1))
            t = normalise_in_mask(t, mask)
            tf = torch.fft.rfftn(pad_centred(t, sh), dim=(-3, -2, -1))
            tf = cross_spectrum(vf, tf)
            cc = torch.fft.irfftn(tf, s=sh, dim=(-3, -2, -1))
            del tf
            for j in range(len(chunk)):
                sc = cc[j] / (n * std)
                if stats is not None:                            # (dot products: no copy of the masked voxels)
                    sf = sc.reshape(-1)
                    acc[0] += float(torch.dot(sf, valid))
                    acc[1] += float(torch.dot(sf, sf * valid))
                    acc[2] += nvalid
                    del sf
                up = sc > best
                if surface is not None:
                    r = chunk[j][1]
                    dot = (nrm * axes[0 if r is None else r][:, None, None, None]).sum(0)
                    dot = dot.abs() if surface.sign == 0 else dot * surface.sign
                    up &= dot >= surface.cos_min                     # zero normals (outside the shell): never
                best = torch.where(up, sc, best)
                arg = torch.where(up, torch.full_like(arg, i0 + j), arg)
            del cc, t
            if log is not None and len(items) > 50 and (i0 // bt) % max(1, len(items) // bt // 10) == 0:
                done = (ti * len(items) + min(i0 + bt, len(items))) / len(spans)
                from .multigpu import unit_progress
                if not unit_progress(log, done / len(items), f"{len(items)} orientations", "[tomo pick]"):
                    log(f"[tomo pick] {done:.0f} of {len(items)} orientations ({since(t0):.0f} s)")
        best = torch.where(cover >= min_cover, best, torch.full_like(best, -1.0))   # mostly outside the tomogram
        crop = (slice(p, p + shape0[0]), slice(p, p + shape0[1]), slice(p, p + x1 - x0))
        out_best[:, :, x0:x1] = best[crop].cpu()
        out_arg[:, :, x0:x1] = arg[crop].cpu()
        del vf, std, cover, best, arg
        if surface is not None:
            del nrm
        if stats is not None:
            del valid
    if stats is not None and acc[2] > 0:
        mu = acc[0] / acc[2]
        stats.update(mean=mu, sigma=math.sqrt(max(acc[1] / acc[2] - mu * mu, 0.0)), voxels=int(acc[2] / len(items)),
                     orientations=len(items))
    return out_best.to(dev), out_arg.to(dev), items


def erfc_cutoff(sigma: float, n_search: float, fp_ratio: float = 1.0, mean: float = 0.0) -> float:
    """pytom-match-pick's cut-off (Chaillet et al. 2025, eq. 4): mean + sigma sqrt(2) erfc^-1(2 fp_ratio / n_search),
    the score a Gaussian of that spread exceeds about fp_ratio times in n_search draws (voxels x rotations)."""
    from scipy.special import erfcinv
    x = min(1.0, 2.0 * max(fp_ratio, 1e-12) / max(n_search, 1.0))
    return float(mean + sigma * math.sqrt(2.0) * erfcinv(x))


NULL_PEAKS = 20                           # null_cutoff: the null search's tail fitted above its 20th highest peak
NULL_FLOOR_Z = 0.25                       # ... or, when fewer stand above it, counted above the cascade's site cut
                                          # (site_z) + this: the cascade reports only the maxima of its sites (on the
                                          # TS_026 nulls 75-94 % of the exhaustive search's peaks above 5.25 sd)


def null_cutoff(null_scores, null_mean: float, null_sigma: float, mean: float, sigma: float, fp_ratio: float = 1.0,
                n_trials: float = math.inf, floor_z: float = -math.inf) -> tuple[float, dict]:
    """The cut-off for about fp_ratio false picks measured on a null search instead of counted from the search size
    (erfc_cutoff): the same search on a phase-randomised copy of the tomogram (the same amplitudes: the same noise
    power and correlation, no particles) gives peak scores z = (score - null_mean) / null_sigma. Above z_K, its K-th
    highest peak (K = NULL_PEAKS), the tail is taken as exponential (peaks over a threshold): rate
    b = (K - 1) / sum_{i<K} (z_i - z_K) (maximum likelihood), so about K exp(-b (z - z_K)) peaks stand above z and
    z* = z_K + ln(K / fp_ratio) / b. A Gaussian tail has b ~ z (the erfc rule with a smaller number of trials); a
    smooth tomogram's lighter tail (few independent samples under the mask) a larger b. With fewer than K peaks above
    floor_z (the cascade's: only maxima of its sites), the erfc rule with N_eff = n(z >= floor_z) / Q(floor_z) trials
    (Q the Gaussian tail; half a peak when none). The cut-off is mean + sigma z*, in the real search's own mean and sd,
    and never above the erfc cut-off of n_trials (voxels x rotations). A denoised or SIRT-weighted tomogram's noise
    is correlated over many voxels and rotations, so the erfc cut-off is far too high there
    (tests/test_tomo_pick_null.py). Returns (cut-off, dict(z, z0, peaks, rate, n_eff = the trials an erfc rule would
    need for the same z*, n_trials, null_mean, null_sigma, top))."""
    from scipy.special import erfc, erfcinv
    fp = max(float(fp_ratio), 1e-12)
    z = np.sort((np.asarray(null_scores, np.float64) - null_mean) / max(null_sigma, 1e-12))[::-1]
    z = z[z >= floor_z]
    k = NULL_PEAKS
    rate, z0 = None, None
    if len(z) >= k and float(np.sum(z[:k - 1] - z[k - 1])) > 0:
        z0 = float(z[k - 1])
        rate = (k - 1) / float(np.sum(z[:k - 1] - z0))
        zs = z0 + math.log(k / fp) / rate
    else:
        if np.isfinite(floor_z):
            z0, c = float(floor_z), float(max(len(z), 0.5))
        elif len(z):
            z0, c = float(z[-1]), float(len(z))
        else:
            z0, c = None, None
        n_eff = float(n_trials) if z0 is None else \
            min(float(n_trials), c / max(0.5 * float(erfc(z0 / math.sqrt(2.0))), 1e-300))
        zs = float(math.sqrt(2.0) * erfcinv(2.0 * min(0.5, fp / max(n_eff, 1.0))))
    if np.isfinite(n_trials):                        # never stricter than the search size allows
        zs = min(zs, float(math.sqrt(2.0) * erfcinv(2.0 * min(0.5, fp / max(float(n_trials), 1.0)))))
    q = 0.5 * float(erfc(zs / math.sqrt(2.0)))
    return float(mean + sigma * zs), dict(z=round(zs, 3), z0=None if z0 is None else round(z0, 3), peaks=int(len(z)),
                                          rate=None if rate is None else round(rate, 3),
                                          n_eff=float(f"{fp / max(q, 1e-300):.4g}"), n_trials=float(f"{n_trials:.4g}"),
                                          null_mean=float(null_mean), null_sigma=float(null_sigma),
                                          top=round(float(z[0]), 3) if len(z) else None)


FDR_QS = (0.01, 0.02, 0.05, 0.1, 0.2)        # the rates every null search records a cut-off for (stats null.fdr)


def null_false_count(z, null_z, z0, rate) -> np.ndarray:
    """Null peaks expected at or above z (null_cutoff's model): counted on the null search up to its NULL_PEAKS-th
    highest peak z0, the fitted exponential tail K exp(-rate (z - z0)) above it (the count alone where no tail was
    fitted)."""
    z = np.asarray(z, np.float64)
    nz = np.sort(np.asarray(null_z, np.float64))
    n = (len(nz) - np.searchsorted(nz, z, side="left")).astype(np.float64)
    if rate and z0 is not None:
        n = np.where(z >= z0, NULL_PEAKS * np.exp(-float(rate) * (z - float(z0))), n)
    return n


def fdr_cutoff(scores, null_scores, null_mean: float, null_sigma: float, mean: float, sigma: float, q: float,
               info: dict, floor_z: float = -math.inf) -> float | None:
    """The lowest cut-off at which the false picks the null search expects are at most the share q of the candidates
    above it (a false-discovery rate per tomogram, Benjamini-Hochberg's step-up on peak counts): with z the score in
    the real search's own mean and sd, E(z) = null_false_count and n(z) = the candidates at or above z, the lowest
    candidate z >= floor_z with E(z) / n(z) <= q. A count of expected false picks (null_cutoff's fp_ratio) ignores
    how many particles a tomogram holds: with 800 ribosomes it keeps the scores above the last false peak, a third of
    what the best cut-off keeps (EMPIAR-13735 sllt0064 / sllt0071: recall 0.26 / 0.22). The null is measured only down
    to floor_z (the cascade reports the maxima of its sites), so the cut-off never goes below it. info: null_cutoff's
    (z0, rate). None when no candidate passes."""
    sc = np.asarray(scores, np.float64)
    if not len(sc) or sigma <= 0:
        return None
    z = np.sort((sc - mean) / sigma)[::-1]
    z = z[z >= floor_z]
    if not len(z):
        return None
    nz = (np.asarray(null_scores, np.float64) - null_mean) / max(null_sigma, 1e-12)
    nz = nz[nz >= floor_z]
    e = null_false_count(z, nz, info.get("z0"), info.get("rate"))
    ok = np.nonzero(e / np.arange(1, len(z) + 1) <= float(q))[0]
    if not len(ok):
        return None
    return float(mean + sigma * z[ok[-1]])


def white_tophat(score: torch.Tensor) -> torch.Tensor:
    """score - its grey opening with the connectivity-1 3^3 cross (scipy.ndimage.white_tophat with
    generate_binary_structure(3, 1), as pytom-match-pick): what sticks out of the map by about a voxel."""
    def nb(v, op):
        p = torch.nn.functional.pad(v[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
        out = v.clone()
        for sl in ((slice(0, -2), slice(1, -1), slice(1, -1)), (slice(2, None), slice(1, -1), slice(1, -1)),
                   (slice(1, -1), slice(0, -2), slice(1, -1)), (slice(1, -1), slice(2, None), slice(1, -1)),
                   (slice(1, -1), slice(1, -1), slice(0, -2)), (slice(1, -1), slice(1, -1), slice(2, None))):
            out = op(out, p[sl])
        return out
    return score - nb(nb(score, torch.minimum), torch.maximum)


def tophat_cutoff(tophat: torch.Tensor, valid: torch.Tensor, fp_ratio: float = 1.0, bins: int = 200):
    """The tophat constraint's cut-off: a Gaussian fitted (a parabola to the log counts) to the noise part of the
    histogram of the positive tophat values - from its mode to where the counts fall below 1e-3 of it - and the erfc
    rule for fp_ratio false picks over the voxels. Returns (cut-off, mean, sigma) or (None, ...) if no fit."""
    t = tophat[valid & (tophat > 0)].float()
    if t.numel() < 1000:
        return None, 0.0, 0.0
    hi = float(torch.quantile(t[:: max(1, t.numel() // 1_000_000)], 0.9999))
    h = torch.histc(t.clamp_max(hi), bins, 0.0, hi).cpu().double().numpy()
    c = (np.arange(bins) + 0.5) * hi / bins
    m = int(np.argmax(h))
    end = m + int(np.argmax(h[m:] < 1e-3 * h[m])) if (h[m:] < 1e-3 * h[m]).any() else bins
    k = np.arange(m, max(end, m + 3))
    k = k[h[k] > 0]
    if len(k) < 3:
        return None, 0.0, 0.0
    a, b, _ = np.polyfit(c[k], np.log(h[k]), 2)
    if a >= 0:
        return None, 0.0, 0.0
    sig, mu = math.sqrt(-0.5 / a), -b / (2 * a)
    return erfc_cutoff(sig, float(valid.sum()), fp_ratio, mu), float(mu), float(sig)


PHASE_RANDOM_SLAB = 16                    # phase_random's noise: drawn this many planes at a time (host memory: a slab)
PHASE_RANDOM_BYTES = 5.0                  # room it needs on a GPU, in volumes of float32 (1000 x 1000 x 500 on the RTX
                                          # 5090: 4.5 volumes above the input with cuFFT's workspace)


def phase_random(vol, seed: int = 0):
    """A map with the same Fourier amplitudes and random phases (pytom-match-pick's phase-randomised template; the
    null_tomogram control). A tensor stays on its device (on the CPU when the GPU has no room for
    PHASE_RANDOM_BYTES x its size) and comes back a float32 tensor there; an array comes back an array. The phases are
    those of white noise drawn on the CPU from `seed` in slabs, so the map does not depend on the device. A 1000 x
    1000 x 500 tomogram (2.0 GB) above its own size: CPU +5.8 GB host, 3.8 s; RTX 5090 +9.0 GB on the card, +1.9 GB
    host, 3.2 s (the old version, always on the CPU and all at once: +10.7 GB host, 9.0 s)."""
    from .engine import gpu_free
    as_np = not torch.is_tensor(vol)
    v = torch.as_tensor(np.asarray(vol, np.float32)) if as_np else vol
    dev = v.device
    if gpu.is_gpu(dev) and gpu_free(dev) < PHASE_RANDOM_BYTES * 4 * v.numel():
        dev = torch.device("cpu")
    v = v.to(dev, torch.float32)
    amp = torch.fft.rfftn(v).abs()
    g = torch.Generator().manual_seed(int(seed))
    noise = torch.empty(tuple(v.shape), dtype=torch.float32, device=dev)
    for z0 in range(0, v.shape[0], PHASE_RANDOM_SLAB):
        z1 = min(v.shape[0], z0 + PHASE_RANDOM_SLAB)
        noise[z0:z1] = torch.randn((z1 - z0,) + tuple(v.shape[1:]), generator=g).to(dev)
    shape = tuple(v.shape)
    del v
    f = torch.fft.rfftn(noise)
    del noise
    f.div_(f.abs().clamp_min_(1e-12))
    f.mul_(amp)
    del amp
    out = torch.fft.irfftn(f, s=shape)
    del f
    return out.cpu().numpy() if as_np else out


def peaks(score: torch.Tensor, min_dist_px: float, max_n: int = 5000, floor: float = -1.0) -> np.ndarray:
    """Local maxima (n, 3) voxel indices (z, y, x), best first, at least min_dist_px apart (greedy), at most max_n."""
    r = max(1, int(math.floor(min_dist_px / 2)))
    mp = torch.nn.functional.max_pool3d(score[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]
    cand = torch.nonzero((score == mp) & (score > floor))
    if len(cand) == 0:
        return np.zeros((0, 3), np.int64)
    return greedy_nms(cand.cpu().numpy(), score[cand[:, 0], cand[:, 1], cand[:, 2]].cpu().numpy(), min_dist_px, max_n)


def greedy_nms(cand: np.ndarray, s: np.ndarray, min_dist_px: float, max_n: int) -> np.ndarray:
    """peaks' last step: of the local maxima cand (n, 3) with scores s, the best first, each at least min_dist_px from
    every one taken before, at most max_n (the best max(8 max_n, 1000) maxima considered)."""
    o = np.argsort(-np.asarray(s), kind="stable")[: max(max_n * 8, 1000)]
    cand = np.asarray(cand)[o]
    from scipy.spatial import cKDTree
    tree = cKDTree(cand)
    taken = np.zeros(len(cand), bool)
    gone = np.zeros(len(cand), bool)
    for i in range(len(cand)):
        if gone[i]:
            continue
        taken[i] = True
        gone[tree.query_ball_point(cand[i], min_dist_px)] = True
        if taken.sum() >= max_n:
            break
    return cand[taken]


def subvoxel(score: torch.Tensor, idx: np.ndarray) -> np.ndarray:
    """Peak positions refined by a parabola through the neighbours on each axis."""
    out = np.asarray(idx, np.float64).copy()
    s = score.cpu().numpy() if torch.is_tensor(score) else score
    for d in range(3):
        lo = idx.copy()
        hi = idx.copy()
        lo[:, d] = np.maximum(idx[:, d] - 1, 0)
        hi[:, d] = np.minimum(idx[:, d] + 1, s.shape[d] - 1)
        c = s[idx[:, 0], idx[:, 1], idx[:, 2]]
        a = s[lo[:, 0], lo[:, 1], lo[:, 2]]
        b = s[hi[:, 0], hi[:, 1], hi[:, 2]]
        den = a - 2 * c + b
        off = np.where(np.abs(den) > 1e-9, 0.5 * (a - b) / np.where(np.abs(den) > 1e-9, den, 1), 0.0)
        out[:, d] += np.clip(off, -0.5, 0.5)
    return out


def auto_threshold(score: np.ndarray, k: float = 4.0) -> float:
    """Score threshold from the candidates' noise: median + k x the robust spread (1.4826 MAD) of the lower 80 %
    of the candidate scores (most local maxima of a tomogram are noise)."""
    s = np.sort(np.asarray(score, np.float64))
    if len(s) < 20:
        return float(s.min()) if len(s) else 0.0
    low = s[: max(10, int(0.8 * len(s)))]
    med = float(np.median(low))
    mad = 1.4826 * float(np.median(np.abs(low - med)))
    return med + k * max(mad, 1e-6)


def _otsu(s: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold of the scores: the cut maximising the between-class variance of the two sides."""
    h, e = np.histogram(s, bins)
    c = 0.5 * (e[:-1] + e[1:])
    w = np.cumsum(h)
    m = np.cumsum(h * c)
    between = (m[-1] * w / w[-1] - m) ** 2 / np.maximum(w * (w[-1] - w), 1e-12)
    return float(c[int(np.argmax(between))])


def _two_gaussian_cut(s: np.ndarray, iters: int = 200) -> float:
    """Where the higher of two Gaussians fitted to the scores (EM) starts to outweigh the lower one."""
    s = np.asarray(s, np.float64)
    mu = np.percentile(s, [30, 90]).astype(np.float64)
    sd = np.full(2, s.std() / 2 + 1e-12)
    pi = np.array([0.6, 0.4])
    for _ in range(iters):
        p = pi / sd * np.exp(-0.5 * ((s[:, None] - mu) / sd) ** 2) + 1e-300
        r = p / p.sum(1, keepdims=True)
        n = r.sum(0) + 1e-12
        pi, mu = n / len(s), (r * s[:, None]).sum(0) / n
        sd = np.sqrt((r * (s[:, None] - mu) ** 2).sum(0) / n) + 1e-12
    hi = int(np.argmax(mu))
    lo = 1 - hi
    xs = np.linspace(mu[lo], mu[hi], 400)
    f = lambda x, k: pi[k] / sd[k] * np.exp(-0.5 * ((x - mu[k]) / sd[k]) ** 2)    # noqa: E731
    above = np.flatnonzero(f(xs, hi) > f(xs, lo))
    return float(xs[above[0]] if len(above) else mu[hi])


def blob_threshold(score: np.ndarray) -> float:
    """Blob mode's automatic threshold: the median of three splits of the candidates' scores into background and
    particles - Otsu's, the crossing of a two-Gaussian fit and median + 1 robust sd of all candidates. A spherical
    blob filter scores every dense object of a crowded cell, so the candidates (up to max_candidates) are no longer
    mostly noise and auto_threshold's median + 4 robust sd of the lower 80 % sat far above the particles. Public
    series with annotated ribosomes (one-to-one within half a diameter; ramp and SIRT-like tomograms): the 5 series this
    rule was chosen on, mean F1 0.13 at the old threshold, 0.32 here, 0.38 at the best threshold; 2 more series 0.17 /
    0.22 / 0.26; lower than the old one on 5 of 21 tomograms (at most -0.11), higher on 16 (up to +0.54)
    (scripts/tomo_pick_weighting.py). Scores that
    are not finite are left out; under 20 finite scores: auto_threshold's rule."""
    s = np.asarray(score, np.float64).ravel()
    s = s[np.isfinite(s)]
    if len(s) < 20:
        return auto_threshold(s)
    med = float(np.median(s))
    mad = 1.4826 * float(np.median(np.abs(s - med)))
    return float(np.median([_otsu(s), _two_gaussian_cut(s), med + mad]))


# ------------------------------------------------------------------------------------------------ the pickers
def picks_table(name: str, X: np.ndarray, score, sub=None, part=None, prior=None, sphere=None, subset=None,
                salt: str = "") -> dict:
    """Columns of a series' picks (see PICK_COLUMNS; keep is set by the threshold later)."""
    n = len(X)
    sub = np.zeros((n, 3), np.float32) if sub is None else np.asarray(sub, np.float32).reshape(n, 3)
    part = np.zeros((n, 3), np.float32) if part is None else np.asarray(part, np.float32).reshape(n, 3)
    prior = np.zeros((n, 2), np.float32) if prior is None else np.asarray(prior, np.float32).reshape(n, 2)
    X = np.asarray(X, np.float32).reshape(n, 3)
    return dict(uid=particle_uids(name, X, salt), x_a=X[:, 0], y_a=X[:, 1], z_a=X[:, 2],
                score=np.asarray(score, np.float32).reshape(n), keep=np.ones(n, bool),
                sub_rot=sub[:, 0], sub_tilt=sub[:, 1], sub_psi=sub[:, 2], rot=part[:, 0], tilt=part[:, 1],
                psi=part[:, 2], tilt_prior=prior[:, 0], psi_prior=prior[:, 1],
                sphere=np.full(n, -1, np.int32) if sphere is None else np.asarray(sphere, np.int32),
                subset=np.zeros(n, np.int8) if subset is None else np.asarray(subset, np.int8))


def prepare_reference(path: str, apix: float, lowpass_a: float, invert: bool) -> np.ndarray:
    """A reference map (.mrc) at the tomogram's voxel size, low-passed, dark if invert (as dense matter is in an
    unprocessed WBP tomogram). A map that is not a cube (many EMDB entries: EMD-5592 is 250 x 274 x 261) is padded to
    one about its centre with its edge value, as every other map reader does (voltools._read)."""
    import mrcfile
    from .voltools import _read
    with mrcfile.open(path, permissive=True, header_only=True) as f:
        h = f.header
        stack = int(h.ispg) == 0 and len({int(h.nx), int(h.ny), int(h.nz)}) > 1 and int(h.nz) > 1
    if stack:          # by the header, not the name: a cubic volume written with ispg 0 (IMOD) or named .mrcs is a map
        raise ValueError(f"{path}: an image stack (MRC space group 0, {int(h.nx)} x {int(h.ny)} x {int(h.nz)}), "
                         "not a 3D map; give a map as the template")
    v, a_ref = _read(path)                  # (z, y, x) whatever the file's axis order, as a cube
    a_ref = a_ref or apix
    if v.ndim != 3:
        raise ValueError(f"{path}: a 3D map is needed, not {v.shape}")
    v = resample_map(v, a_ref, apix)
    if lowpass_a > 0:
        t = bandpass(torch.fft.rfftn(torch.as_tensor(v)), v.shape, apix, 0.0, lowpass_a)
        v = torch.fft.irfftn(t, s=v.shape).numpy()
    return -v if invert else v


@dataclass
class SurfaceField:
    """Where on membranes a template may sit: per voxel of the (binned) tomogram the outward unit normal of the
    vesicle it belongs to (zero outside every shell) and that vesicle's id (-1 outside); template z axes within
    acos(cos_min) of the normal (sign +1: z outward, -1: inward, 0: either way)."""
    normals: torch.Tensor          # (3, nz, ny, nx) float16, CPU: x, y, z components
    owner: torch.Tensor            # (nz, ny, nx) int32, CPU
    cos_min: float
    sign: int


def surface_field(tomo: Tomogram, centres: np.ndarray, radii: np.ndarray, h_min: float, h_max: float,
                  cone_deg: float, sign: int = 1) -> SurfaceField:
    """SurfaceField of spheres (centres (n, 3) Å alignment frame, membrane radii Å): voxels h_min..h_max Å outside a
    membrane (the template centre's height above it), each owned by the sphere whose membrane is nearest; the cone
    cone_deg (>= 180 or <= 0: any orientation)."""
    nz, ny, nx = tomo.shape
    normals = torch.zeros((3, nz, ny, nx), dtype=torch.float16)
    owner = torch.full((nz, ny, nx), -1, dtype=torch.int32)
    best = torch.full((nz, ny, nx), float("inf"))
    for i, (c, r) in enumerate(zip(np.asarray(centres, np.float64), np.asarray(radii, np.float64))):
        lo = np.floor(tomo.to_voxel((c - (r + h_max))[None])[0]).astype(int)
        hi = np.ceil(tomo.to_voxel((c + (r + h_max))[None])[0]).astype(int) + 1
        lo, hi = np.maximum(lo, 0), np.minimum(hi, [nz, ny, nx])
        if (hi <= lo).any():
            continue
        zz, yy, xx = torch.meshgrid(*[torch.arange(lo[k], hi[k], dtype=torch.float64) for k in range(3)],
                                    indexing="ij")
        X = torch.as_tensor(tomo.to_angstrom(torch.stack([zz, yy, xx], -1).reshape(-1, 3).numpy()))
        d = X - torch.as_tensor(c)
        rr = d.norm(dim=1)
        h = rr - r
        sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        shp = tuple(hi - lo)
        cur = best[sl]
        take = ((h >= h_min) & (h <= h_max)).reshape(shp) & (h.abs().reshape(shp).float() < cur)
        nv = (d / rr.clamp_min(1e-6)[:, None]).T.reshape((3,) + shp).half()
        normals[(slice(None),) + sl] = torch.where(take[None], nv, normals[(slice(None),) + sl])
        owner[sl] = torch.where(take, torch.full(shp, i, dtype=torch.int32), owner[sl])
        best[sl] = torch.where(take, h.abs().reshape(shp).float(), cur)
    cos_min = -1.0 if cone_deg <= 0 or cone_deg >= 180 else float(np.cos(np.radians(cone_deg)))
    return SurfaceField(normals, owner, cos_min, int(sign))


def normalise_by_owner(score: torch.Tensor, owner: torch.Tensor) -> torch.Tensor:
    """Scores as robust z within each vesicle's shell ((s - median) / (1.4826 MAD) of that shell's scored voxels):
    membranes and dense neighbourhoods raise every correlation around them; outside every shell -1."""
    out = torch.full_like(score, -1.0)
    sc, ow = score.cpu(), owner
    o = out.cpu()
    for i in torch.unique(ow):
        if int(i) < 0:
            continue
        k = (ow == i) & (sc > -1)
        if int(k.sum()) < 20:
            continue
        v = sc[k]
        med = v.median()
        mad = (v - med).abs().median().clamp_min(1e-6) * 1.4826
        o[k] = (v - med) / mad
    return o.to(score.device)


def _bandpassed(v: torch.Tensor, apix, band) -> torch.Tensor:
    """A volume band-passed as match() band-passes the tomogram (apix per axis: a binned tomogram's sizes round per
    axis) and the templates."""
    sh = tuple(v.shape)
    return torch.fft.irfftn(bandpass(torch.fft.rfftn(v.float()), sh, apix, *band), s=sh)


SEARCHES = ("exhaustive", "cascade", "legacy")


def template_mode(tomo: Tomogram, transfer: TiltTransfer | None, ref: np.ndarray, diameter_a: float,
                  step_deg: float, symmetry: str, band, min_dist_a: float, max_n: int, log=None,
                  surface: SurfaceField | None = None, local_norm: bool = False, stats: dict | None = None,
                  phase_random_template: bool = False, tophat: bool = False, fp_ratio: float = 1.0, seed: int = 0,
                  search: str = "exhaustive", sieve_step: float = 0.0, sieve_apix: float = 0.0, site_z: float = 0.0):
    """Template matching: voxel indices (n, 3), scores, RELION subtomogram angles (n, 3) of the best rotation, and
    the score map (None for the cascade, which scores only around its sites). search: exhaustive (tomo_tm.exhaustive:
    every rotation at every voxel), cascade (tomo_tm.cascade: a coarse sieve, then local refinement of its sites at
    the full grid's step) or legacy (match(): the same scores as exhaustive, slower). surface: only on membranes
    (SurfaceField; always the legacy search: its rotations are restricted per voxel); local_norm: scores as z within
    each vesicle's shell. pytom-match-pick's statistics (Chaillet et al. 2025): stats (a dict) gets the score's mean
    and sigma over every rotation and voxel and the search size, and `cutoff` = the erfc cut-off for fp_ratio false
    picks (the cascade: of the exhaustive search it stands in for); phase_random_template subtracts the score map of a
    phase-randomised template (its mean added back); tophat keeps only candidates whose white tophat clears its own
    erfc cut-off (stats["tophat_cutoff"]). The last two need a score map: the cascade falls back to exhaustive.
    The exhaustive and cascade searches hold tomo.data on the host while they run (GPU memory); it is back on its own
    device on return, also after an error, so a caller's next search on the same tomogram runs where the first did."""
    dev = tomo.data.device
    try:
        return _template_mode(tomo, transfer, ref, diameter_a, step_deg, symmetry, band, min_dist_a, max_n, log,
                              surface, local_norm, stats, phase_random_template, tophat, fp_ratio, seed, search,
                              sieve_step, sieve_apix, site_z)
    finally:
        if tomo.data.device != dev:
            tomo.data = tomo.data.to(dev)


def _template_mode(tomo, transfer, ref, diameter_a, step_deg, symmetry, band, min_dist_a, max_n, log, surface,
                   local_norm, stats, phase_random_template, tophat, fp_ratio, seed, search, sieve_step, sieve_apix,
                   site_z):
    """template_mode's search; it may leave tomo.data on the host."""
    from . import tomo_tm
    dev = tomo.data.device
    a = float(np.mean(tomo.apix))
    b = ref.shape[0]
    rad = min(0.5 * diameter_a / a, b / 2 - 2)
    mask = soft_ball(b, rad, 2.0, dev)
    if step_deg <= 0:                                       # automatic: one resolution element at the particle's edge
        step_deg = max(1.0, round(tomo_tm.crowther_deg(band[1] if band[1] > 0 else 2 * a, diameter_a), 1))
    rots = rotation_grid(step_deg, symmetry)
    if search not in SEARCHES:
        raise ValueError(f"search: one of {', '.join(SEARCHES)}")
    if surface is not None:
        search = "legacy"
    elif search == "cascade" and (phase_random_template or tophat):
        if log:
            log("[tomo pick] the scrambled-template subtraction and the tophat test need a score map: exhaustive search")
        search = "exhaustive"
    elif search == "cascade":
        st_, sa_ = tomo_tm.sieve_defaults(step_deg, sieve_step, a, sieve_apix, 2 * rad * a, band[1])
        if tomo_tm.cascade_cost(step_deg, st_, a, sa_) > tomo_tm.CASCADE_MAX_COST:
            if log:
                log(f"[tomo pick] a sieve at {st_:g}° and {sa_:.2f} Å would save little at {step_deg:g}° and "
                    f"{a:.2f} Å: exhaustive search")
            search = "exhaustive"
    if log:
        log(f"[tomo pick] template {b}^3 at {a:.2f} Å, {len(rots)} rotations ({step_deg:g}°, {symmetry}), {search} search"
            + ("" if surface is None else f", on {int((surface.owner >= 0).sum()):,} shell voxels, cone "
               f"{np.degrees(np.arccos(max(-1.0, surface.cos_min))):.0f}° (sign {surface.sign:+d})"))
    w = transfer.weight(b, a, dev) if transfer is not None else None
    st = {} if (stats is not None or tophat) else None
    if search == "cascade":
        tb = _bandpassed(torch.as_tensor(ref, device=dev), a, band)
        vb = _bandpassed(tomo.data, tomo.apix, band)
        if gpu.is_gpu(dev):                                 # (GPU memory for the search: the raw data to the host)
            tomo.data = tomo.data.cpu()
        holder = [vb]
        del vb
        res = tomo_tm.cascade(holder, tb, rad, (lambda bx, ax: transfer.weight(bx, ax, dev)) if transfer is not None
                              else (lambda bx, ax: None), a, step_deg, symmetry, min_dist_a / a, sieve_step=sieve_step,
                              sieve_apix=sieve_apix, site_z=site_z, fp_ratio=fp_ratio, seed=seed, res_a=band[1],
                              log=log)
        n = min(len(res["score"]), max_n)
        if stats is not None:
            stats.update(step_deg=step_deg, mean=res["mean"], sigma=res["sigma"], voxels=res["voxels"],
                         orientations=res["rotations"],
                         cutoff=res["cutoff"], search="cascade", sites=res["sites"],
                         sites_capped=res["sites_capped"], site_min_z=res["site_min_z"],
                         sieve_rotations=res["sieve_rotations"], sieve_apix=round(res["sieve_apix"], 3),
                         local_rotations=res["local"], times=res["times"])
        return res["pos"][:n], res["score"][:n], euler(res["M"][:n]), None
    if search == "legacy":
        score, arg, items = match(tomo, torch.as_tensor(ref, device=dev)[None], mask, rots, w, band, log,
                                  surface=surface, stats=st)
        rot_of = np.array([it[1] for it in items])
    else:
        vb = _bandpassed(tomo.data, tomo.apix, band)
        if gpu.is_gpu(dev) and surface is None:             # (GPU memory for the search: the raw data to the host)
            tomo.data = tomo.data.cpu()
        r = tomo_tm.exhaustive(vb, _bandpassed(torch.as_tensor(ref, device=dev), a, band), mask, rots, w, log=log)
        score, arg = r.best, r.arg
        rot_of = np.arange(len(rots))
        if st is not None:
            st.update(mean=r.mean, sigma=r.sigma, voxels=r.voxels, orientations=r.rotations)
        del r
    valid = score > -1
    if phase_random_template:
        if log:
            log("[tomo pick] the phase-randomised template")
        if search == "legacy":
            rnd, _, _ = match(tomo, torch.as_tensor(phase_random(ref, seed), device=dev)[None], mask, rots, w, band,
                              log, surface=surface)
        else:
            rnd = tomo_tm.exhaustive(vb, _bandpassed(torch.as_tensor(phase_random(ref, seed), device=dev), a, band),
                                     mask, rots, w, log=log).best
        m_r = float(rnd[valid].mean()) if bool(valid.any()) else 0.0
        score = torch.where(valid, score - rnd + m_r, score)
        del rnd
        if st is not None:
            st["phase_random_mean"] = m_r
    if search != "legacy":
        del vb
    if st is not None and "sigma" in st:
        st["cutoff"] = erfc_cutoff(st["sigma"], float(st["voxels"]) * st["orientations"], fp_ratio, st["mean"])
    if surface is not None:
        score = torch.where(surface.owner.to(score.device) >= 0, score, torch.full_like(score, -1.0))
        if local_norm:
            score = normalise_by_owner(score, surface.owner)
    idx = peaks(score, min_dist_a / a, max_n)
    if tophat and len(idx):
        th_map = white_tophat(score)
        cut, mu, sg = tophat_cutoff(th_map, valid, fp_ratio)
        if cut is not None:
            k = (th_map[idx[:, 0], idx[:, 1], idx[:, 2]] >= cut).cpu().numpy()
            st.update(tophat_cutoff=cut, tophat_mean=mu, tophat_sigma=sg, tophat_dropped=int((~k).sum()))
            idx = idx[k]
        del th_map
    if stats is not None and st is not None:
        stats.update(st, search=search, step_deg=step_deg)
    best = arg[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy() if len(idx) else np.zeros(0, int)
    ang = euler(rots[rot_of[best]]) if len(idx) else np.zeros((0, 3), np.float32)
    s = score[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy() if len(idx) else np.zeros(0, np.float32)
    return subvoxel(score, idx), s, ang, score


def blob_mode(tomo: Tomogram, transfer, diameter_a: float, invert: bool, band, min_dist_a: float, max_n: int):
    """Solid spheres of a diameter: voxel indices, scores and the score map."""
    dev = tomo.data.device
    a = float(np.mean(tomo.apix))
    r = 0.5 * diameter_a / a
    b = int(math.ceil(2 * 1.6 * r + 6)) // 2 * 2
    ball = soft_ball(b, r, 1.5, dev) * (-1.0 if invert else 1.0)
    mask = soft_ball(b, 1.5 * r, 2.0, dev)
    w = transfer.weight(b, a, dev) if transfer is not None else None
    score, _, _ = match(tomo, ball[None], mask, None, w, band)
    idx = peaks(score, min_dist_a / a, max_n)
    s = score[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy() if len(idx) else np.zeros(0, np.float32)
    return subvoxel(score, idx), s, score


def shells_mode(tomo: Tomogram, transfer, r_min_a: float, r_max_a: float, width_a: float, invert: bool, band,
                max_n: int = 500, log=None):
    """Spherical shells (vesicles, capsids) with radii in [r_min_a, r_max_a] (steps of a quarter shell width):
    centres (voxel indices), radii (Å), scores, and the score map. Voxels whose best radius is the smallest or the
    largest searched do not count (on the RELION 5 tutorial most false spheres - gold beads, edges, clusters - sit
    at a limit of the range). Sphere centres are at least r_min_a apart."""
    dev = tomo.data.device
    a = float(np.mean(tomo.apix))
    n_r = max(3, min(24, int(round((r_max_a - r_min_a) / max(a, 0.25 * width_a))) + 1))
    radii = np.linspace(r_min_a, r_max_a, n_r)
    b = int(math.ceil(2 * (r_max_a + 1.5 * width_a) / a + 6)) // 2 * 2
    sgn = -1.0 if invert else 1.0
    temps = torch.stack([shell(b, r / a, width_a / a, dev) * sgn for r in radii])
    # one mask for all radii (the largest sphere's): every radius is judged against the same neighbourhood
    mask = soft_ball(b, (r_max_a + width_a) / a, 2.0, dev)
    w = transfer.weight(b, a, dev) if transfer is not None else None
    if log:
        log(f"[tomo pick] shells {r_min_a:g}-{r_max_a:g} Å ({n_r} radii) in a {b}^3 box at {a:.2f} Å")
    score, arg, items = match(tomo, temps, mask, None, w, band, log)
    score = torch.where((arg == 0) | (arg == n_r - 1), torch.full_like(score, -1.0), score)
    idx = peaks(score, r_min_a / a, max_n)
    if len(idx) == 0:
        return idx, np.zeros(0), np.zeros(0, np.float32), score
    k = arg[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy()
    rad = radii[[items[i][0] for i in k]]
    s = score[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy()
    return subvoxel(score, idx), rad, s, score


# ------------------------------------------------------------------------------------------------ RELION picks in
def _relion_global(ser: dict, project=None):
    """The RELION global row of an imported series (its tilt_series.star / tomograms.star), or None."""
    from .tomo_io import series_file
    src = series_file(project, ser, "source")              # (Project.abs: path_map on a cluster node)
    if not str(src).endswith(".star") or not os.path.exists(src):
        return None
    from .star import read_star
    g = read_star(src).get("global")
    if g is None:
        return None
    r = g[g["rlnTomoName"].astype(str) == ser["name"]]
    return r.iloc[0].to_dict() if len(r) else None


FRAME_MARK = "celeris_frame"   # a comment per tilt series in a particles.star Celeris writes: the frame of its
#                                coordinates (relion_frame_comments; read by frame_marks)
FRAME_TOL_A = 0.5              # tilt shifts that agree within this are one alignment (Å)


def relion_frame_comments(src, tables: dict) -> list[str]:
    """One comment line per tilt series for the particles.star of relion_particle_rows: the z offset its coordinates
    were written at (they are X - (0, 0, z0), the frame of the tomograms.star written with them) and, to recognise
    the frame again, the tilt angle and the shift (Å) in the series' own alignment frame of its highest enabled
    tilt. RELION skips comment lines."""
    out = []
    for ts in sorted(tables):
        if not len(tables[ts]["x_a"]):
            continue
        ser = src.series[ts]
        if any(ch.isspace() for ch in ser["name"]):
            continue
        z0 = float((ser.get("tomogram") or {}).get("z_offset_a") or 0.0)
        try:
            r, _, sh = src.geometry(ts)
            ang = np.asarray(src.tilts["y_tilt"], np.float64)[r]
            k = int(np.argmax(np.abs(ang)))
            out.append(f"{FRAME_MARK} {ser['name']} z_offset_a={z0!r} tilt_deg={float(ang[k])!r} "
                       f"shift_a={float(sh[k, 0])!r},{float(sh[k, 1])!r}")
        except (AttributeError, KeyError, IndexError, ValueError):   # (no alignment: nothing to recognise it by)
            continue
    return out


def frame_marks(path: str) -> dict:
    """{series name: dict(z0, tilt_deg, shift)} of a particles.star's FRAME_MARK comments ({}: none, not ours)."""
    from .star import header_comments
    out = {}
    try:
        lines = header_comments(path)
    except OSError:
        return out
    for line in lines:
        w = line.split()
        if len(w) != 5 or w[0] != FRAME_MARK:
            continue
        try:
            kv = dict(x.split("=", 1) for x in w[2:])
            out[w[1]] = dict(z0=float(kv["z_offset_a"]), tilt_deg=float(kv["tilt_deg"]),
                             shift=np.array([float(v) for v in kv["shift_a"].split(",")]))
        except (KeyError, ValueError):
            continue
    return out


def solved_frame_offset(cols: dict, ts_set, ts: int) -> np.ndarray | None:
    """The offset d (3,) Å of a RELION tilt-series star's frame against a series' alignment frame, X_ours = X_star +
    d, from the two sets of tilt shifts: with the same tilt matrices A_t the star's shifts are ours + [A_t d]_xy
    (write_relion_tilt_series moves a tomogram's z offset into the shifts this way). cols: the star's columns of that
    series (read_relion_tilt_series). None when the star's tilts are not ours with the same matrices (another
    alignment), fewer than 3 pair, or the shifts differ by more than one offset explains (FRAME_TOL_A)."""
    from .tomo_io import tilt_matrices
    try:
        _, A, sh = ts_set.geometry(ts)
        A2 = tilt_matrices(np.asarray(cols["x_tilt"], np.float64), np.asarray(cols["y_tilt"], np.float64),
                           np.asarray(cols["z_rot"], np.float64))
        sh2 = np.c_[np.asarray(cols["x_shift_a"], np.float64), np.asarray(cols["y_shift_a"], np.float64)]
    except (AttributeError, KeyError, IndexError, ValueError):
        return None
    if not len(A) or not len(A2) or not (np.isfinite(A).all() and np.isfinite(A2).all()):
        return None
    diff = np.abs(A2[:, None] - A[None]).max((2, 3))             # (star row, our row)
    j = diff.argmin(1)
    ok = diff[np.arange(len(A2)), j] < 1e-4
    if ok.sum() < 3 or len(set(j[ok].tolist())) != int(ok.sum()) or not (ok.all() or ok.sum() == len(A)):
        return None                                              # (one must hold the other's tilts)
    M = A[j[ok], :2].reshape(-1, 3)
    ds = (sh2[ok] - sh[j[ok]]).reshape(-1)
    d = np.linalg.lstsq(M, ds, rcond=None)[0]
    if not np.isfinite(d).all() or np.abs(M @ d - ds).max() > FRAME_TOL_A:
        return None
    return d


FRAME_MAP_MIN = 5              # star_frame_map: tilts the star and the series must share (by nominal tilt angle),
FRAME_MAP_SPAN_DEG = 20.0      # ... spread over at least this range of tilt angles,
FRAME_MAP_MAX_SCALE = 0.02     # ... a map within 2 % of a rotation (no scale or shear: a rigid frame change),
FRAME_MAP_MAX_RMS_A = 100.0    # ... with the two alignments' images of a test grid this close (rms, Å): more is another
                               # specimen frame than a gauge move explains (the other hand, other tilts)


class FrameRefused(ValueError):
    """A RELION star's frame that no rigid frame change maps onto a series' alignment (star_frame_map)."""


def star_frame_map(cols: dict, ts_set, ts: int):
    """X_star (N, 3) -> X_ours (N, 3) for a RELION tilt-series star whose alignment is not this series' (the series
    aligned again: other tilt matrices and shifts, a frame moved by a 3D gauge and turned a little): each point projected
    into the tilts the two share (paired by nominal tilt angle, within 0.25 deg, the pre-exposure breaking ties) with
    the star's alignment and triangulated with ours, so that it lands on the same image positions (the particle the
    star's tomogram showed). None when fewer than FRAME_MAP_MIN tilts pair. Returns (function, rms Å of the
    reprojection on a test grid: what the two alignments disagree by). Raises FrameRefused when the tilts pair but the
    map is not a rigid frame change (the other hand, scale / shear, > FRAME_MAP_MAX_RMS_A): the picks would land
    elsewhere, so the import refuses rather than reads them some other way."""
    from .tomo_io import tilt_matrices
    from .tomo_quality import triangulate
    try:
        r, A, sh = ts_set.geometry(ts)
        nom = np.asarray(ts_set.tilts["tilt_deg"], np.float64)[r]
        pre = np.asarray(ts_set.tilts["pre_exposure"], np.float64)[r] if "pre_exposure" in ts_set.tilts \
            else np.zeros(len(r))
        A2 = tilt_matrices(np.asarray(cols["x_tilt"], np.float64), np.asarray(cols["y_tilt"], np.float64),
                           np.asarray(cols["z_rot"], np.float64))
        sh2 = np.c_[np.asarray(cols["x_shift_a"], np.float64), np.asarray(cols["y_shift_a"], np.float64)]
        nom2 = np.asarray(cols["tilt_deg"], np.float64)
        pre2 = np.asarray(cols.get("pre_exposure", np.zeros(len(nom2))), np.float64)
    except (AttributeError, KeyError, IndexError, ValueError, TypeError):
        return None
    ok2 = np.isfinite(A2).all((1, 2)) & np.isfinite(sh2).all(1) & np.isfinite(nom2)
    ok1 = np.isfinite(A).all((1, 2)) & np.isfinite(sh).all(1) & np.isfinite(nom)
    pairs, used = [], set()
    pre, pre2 = np.nan_to_num(pre, nan=0.0), np.nan_to_num(pre2, nan=0.0)
    for k in np.flatnonzero(ok2):                    # (usable, not yet paired rows within 0.25 deg only; then the
        da = np.abs(nom - nom2[k])                   # nearest angle, the pre-exposure breaking ties)
        cand = np.flatnonzero(ok1 & (da < 0.25))
        cand = np.array([j for j in cand if j not in used], int)
        if not len(cand):
            continue
        j = int(cand[np.lexsort((np.abs(pre[cand] - pre2[k]), np.round(da[cand], 3)))[0]])
        pairs.append((int(k), j))
        used.add(j)
    ang = np.array([nom[j] for _, j in pairs]) if pairs else np.zeros(0)
    if len(pairs) < FRAME_MAP_MIN or np.ptp(ang) < FRAME_MAP_SPAN_DEG:      # (too few views to place a depth)
        return None
    ks, js = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])

    def f(X):
        X = np.asarray(X, np.float64).reshape(-1, 3)
        u = np.einsum("tij,nj->tni", A2[ks, :2], X) + sh2[ks][:, None]
        return triangulate(A[js], sh[js], u)
    g = np.stack(np.meshgrid(*(np.linspace(-1000.0, 1000.0, 3),) * 3, indexing="ij"), -1).reshape(-1, 3)
    Xo = f(g)
    u = np.einsum("tij,nj->tni", A2[ks, :2], g) + sh2[ks][:, None]
    v = np.einsum("tij,nj->tni", A[js, :2], Xo) + sh[js][:, None]
    rms = float(np.sqrt(np.mean(np.sum((u - v) ** 2, -1))))
    J = np.linalg.lstsq(np.c_[g, np.ones(len(g))], Xo, rcond=None)[0][:3].T
    sv = np.linalg.svd(J, compute_uv=False)
    if np.linalg.det(J) <= 0:
        raise FrameRefused("the star's alignment is the other hand of this series' (a mirror maps one onto the other)")
    if rms > FRAME_MAP_MAX_RMS_A or np.abs(sv - 1).max() > FRAME_MAP_MAX_SCALE:
        raise FrameRefused(f"the star's alignment and this series' disagree by more than a frame change ({rms:.0f} Å "
                           f"rms in the images, scale {sv.min():.3f} - {sv.max():.3f})")
    return f, rms


def _frame_rotation(f, h: float = 100.0) -> np.ndarray:
    """The rotation (3, 3) nearest the linear part of a frame map f (star_frame_map): its Jacobian by differences over
    h Å, made orthonormal (polar decomposition)."""
    o = f(np.zeros((1, 3)))[0]
    J = np.stack([(f(h * np.eye(3)[k][None])[0] - o) / h for k in range(3)], 1)
    U, _, Vt = np.linalg.svd(J)
    return U @ Vt                                    # (star_frame_map refuses improper maps: a proper rotation here)


def _source_frame_map(ser: dict, ts_set, ts: int, project=None):
    """star_frame_map of the RELION tomograms star a series was imported from, when it can be read (a series aligned
    again since its import); else None."""
    from .tomo_io import read_relion_tilt_series
    src = str(ser.get("source") or "")
    if not src.endswith(".star"):
        return None
    try:
        path = project.abs(src) if project is not None and hasattr(project, "abs") else src
        got = read_relion_tilt_series(path, (ser["name"],))
    except (OSError, ValueError, KeyError):
        return None
    try:
        return next((star_frame_map(cols, ts_set, ts) for s2, cols in got if s2["name"] == ser["name"]), None)
    except FrameRefused as e:
        raise FrameRefused(f"{ser['name']}: picks in the frame of the RELION star it was imported from: {e}; not "
                           "imported") from None


def _particles_tomograms(path: str, pfile: str) -> list[str]:
    """The tomograms star that came with a particles.star: the optimisation set's (path, when it is one), then the
    tomograms.star / the optimisation set beside the particles file (the layout Celeris writes)."""
    from .star import read_star
    from .tomo_io_star import relion_file
    out = []

    def of_set(p):
        try:
            blk = next((b for b in read_star(p).values() if "rlnTomoTomogramsFile" in b.columns), None)
        except (OSError, ValueError):
            return
        if blk is not None:
            rel = str(blk["rlnTomoTomogramsFile"].iloc[0])
            out.append(relion_file(p, rel))
    of_set(path)
    folder = os.path.dirname(os.path.abspath(pfile))
    out.append(os.path.join(folder, "tomograms.star"))
    if os.path.abspath(path) == os.path.abspath(pfile) and os.path.exists(os.path.join(folder, "optimisation_set.star")):
        of_set(os.path.join(folder, "optimisation_set.star"))
    seen, uniq = set(), []
    for p in out:
        if p not in seen and os.path.exists(p):
            seen.add(p)
            uniq.append(p)
    return uniq


def relion_frame_offsets(path: str, pfile: str, ts_set, series, log=None) -> dict:
    """{series index: (d (3,) Å or a function X -> X, how)}: what to add to (or apply to) the centred coordinates of a
    RELION particles.star so that they are in each series' alignment frame. The star's coordinates are in the frame of the tilt-series star they were
    written with, which differs from ours by the z offset of the tomogram at the time of an export (Celeris:
    X - (0, 0, z0)) - not by the z offset of the series record they are read with now. In order:
    1. the tomograms star that came with the particles (_particles_tomograms) holds the series with our tilts: the
       offset solved from its tilt shifts against ours (solved_frame_offset) - 0 for a series imported from that
       star as it is, (0, 0, z0) for our own export whatever the record's z offset is now; with another alignment
       of the same tilts (the series aligned again: a 3D gauge move, -535 .. +120 Å in z on the HIV tutorial), a
       function instead of d (star_frame_map: projected with the star's alignment, triangulated with ours);
    2. the particles.star carries Celeris' frame mark and the series' alignment is the one it names (its highest
       tilt's shift): the mark's z offset; the shift is the mark's moved by that offset (the series was imported
       from the exported tomograms star): 0;
    3. neither: 0 for a series whose alignment is an imported RELION star's as it is (the particles of that
       project), triangulated from that star's alignment for such a series aligned again since (_source_frame_map),
       else the z offset of the series' tomogram record (a star written before the mark, read with the
       record it was written with)."""
    from .tomo_io import read_relion_tilt_series, tilt_matrices
    log = log or (lambda m: None)
    names = [ts_set.series[ts]["name"] for ts in series]
    parts, differs = {}, set()
    for c in _particles_tomograms(path, pfile):
        try:
            got = read_relion_tilt_series(c, tuple(names))
        except (OSError, ValueError, KeyError):
            continue
        for ser, cols in got:
            parts.setdefault(ser["name"], cols)
    marks = frame_marks(pfile)
    out = {}
    for ts in series:
        ser = ts_set.series[ts]
        name = ser["name"]
        z_rec = float((ser.get("tomogram") or {}).get("z_offset_a") or 0.0)
        if name in parts:
            d = solved_frame_offset(parts[name], ts_set, ts)
            if d is not None:
                out[ts] = (d, "tomograms star")
                continue
            try:
                fm = star_frame_map(parts[name], ts_set, ts)
            except FrameRefused as e:
                raise FrameRefused(f"RELION picks of {name}: {e}; not imported (give the series the alignment the "
                                   "picks were made with: TomoImport of that tomograms star)") from None
            if fm is not None:                       # aligned again since: through the images (the D1 case: RELION's
                out[ts] = (fm[0], "tomograms star, another alignment: triangulated")   # picks on our alignment
                log(f"RELION picks of {name}: the star's tilt alignment is not this series'; the coordinates are "
                    f"projected into the tilts with the star's alignment and triangulated with this series' "
                    f"({fm[1]:.1f} Å rms apart in the images)")
                continue
            differs.add(name)
        m = marks.get(name)
        if m is not None:
            try:
                r, A, sh = ts_set.geometry(ts)
                ang = np.asarray(ts_set.tilts["y_tilt"], np.float64)[r]
                k = int(np.argmin(np.abs(ang - m["tilt_deg"])))
                if abs(ang[k] - m["tilt_deg"]) < 0.01:
                    if np.abs(sh[k] - m["shift"]).max() < FRAME_TOL_A:
                        out[ts] = (np.array([0.0, 0.0, m["z0"]]), "frame mark")
                        continue
                    if np.abs(sh[k] - (m["shift"] + A[k, :2, 2] * m["z0"])).max() < FRAME_TOL_A:
                        out[ts] = (np.zeros(3), "frame mark (series imported from the exported star)")
                        continue
            except (AttributeError, KeyError, IndexError, ValueError):
                pass
            differs.add(name)
        as_is = str(ser.get("source") or "").endswith(".star") and not ser.get("alignment")
        fm = None if as_is or name in differs else _source_frame_map(ser, ts_set, ts)
        if fm is not None:                           # a RELION star's series aligned again since its import: the
            out[ts] = (fm[0], "imported star, aligned again: triangulated")      # picks taken as in that star's frame
            log(f"RELION picks of {name}: no tomograms star with them; read in the frame of the RELION star the series "
                f"was imported from (aligned again since), triangulated into this alignment ({fm[1]:.1f} Å rms apart in "
                "the images) - give the optimisation set the picks were made with if they came from another one")
            continue
        out[ts] = (np.zeros(3), "imported alignment") if as_is else (np.array([0.0, 0.0, z_rec]), "series record")
    if differs:
        log(f"RELION picks of {', '.join(sorted(differs))}: the star's tilt alignment is not this series' (other "
            "tilts, matrices or shifts) - the coordinates are taken as they are" +
            (" plus the tomogram's z offset" if any(out[ts][1] == "series record" for ts in series) else "") +
            "; import that alignment (TomoImport star) for an exact frame")
    return out


def read_relion_particles(path: str, ts_set, apply_offsets: bool = True, particle_names: dict | None = None,
                          info: dict | None = None, log=None) -> dict:
    """{series index: picks table} from a RELION 5 particles.star (or optimisation_set.star): centred coordinates
    (minus the subtomogram-rotated origins if apply_offsets, as relion_tomo_subtomo does), subtomogram and particle
    angles, priors, rlnRandomSubset, rlnTomoManifoldIndex (else rlnHelicalTubeID - 1: filaments). Coordinates move
    into the alignment frame by the star's own frame offset (relion_frame_offsets: an export -> import round trip
    is exact whatever z offset the reading series' tomogram has; info["frame"]: {series name: how}).
    particle_names (a dict): filled with {series index: rlnTomoParticleName per pick} (the keys of a trajectory
    set)."""
    from .star import read_star
    from .tomo_io_star import relion_file
    d = read_star(path)
    pfile = path
    blk = next((b for b in d.values() if "rlnTomoParticlesFile" in b.columns), None)
    if blk is not None:
        rel = str(blk["rlnTomoParticlesFile"].iloc[0])
        pfile = relion_file(path, rel)
        d = read_star(pfile)
    p = d.get("particles", next(iter(d.values())))
    names = {s["name"]: i for i, s in enumerate(ts_set.series)}
    out = {}

    def get(df, c, default=0.0):
        return df[c].to_numpy(np.float64) if c in df else np.full(len(df), default)
    need = ["rlnTomoName"] + [f"rlnCenteredCoordinate{a}Angst" for a in "XYZ"]
    miss = [c for c in need if c not in p]
    if miss:                        # (a missing coordinate read as 0: every pick at the tomogram's centre)
        old = [c for c in ("rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ") if c in p]
        raise ValueError(f"{os.path.basename(pfile)} has no {', '.join(miss)}: a RELION 5 particles star is read "
                         "(tomogram name, centred coordinates in Å)" + (
                             "; its rlnCoordinateX/Y/Z are pixel coordinates of a RELION 4 / Warp star, whose pixel "
                             "size and origin the star does not say - write the picks as RELION 5 centred coordinates (Å from "
                             "the tomogram's centre) first" if old else ""))
    if info is not None:            # filaments without RELION's halves: TomoExtract makes them (by object)
        info["filaments"] = "rlnHelicalTubeID" in p
        info["subsets"] = "rlnRandomSubset" in p
    present = [names[n] for n in dict.fromkeys(p["rlnTomoName"].astype(str)) if n in names]
    frame = relion_frame_offsets(path, pfile, ts_set, present, log=log)
    if info is not None:
        info["frame"] = {ts_set.series[t]["name"]: frame[t][1] for t in present}
    for name, df in p.groupby(p["rlnTomoName"].astype(str), sort=False):
        if name not in names:
            continue
        ts = names[name]
        X = np.c_[get(df, "rlnCenteredCoordinateXAngst"), get(df, "rlnCenteredCoordinateYAngst"),
                  get(df, "rlnCenteredCoordinateZAngst")]
        sub = np.c_[get(df, "rlnTomoSubtomogramRot"), get(df, "rlnTomoSubtomogramTilt"),
                    get(df, "rlnTomoSubtomogramPsi")]
        if apply_offsets and "rlnOriginXAngst" in df:
            o = np.c_[get(df, "rlnOriginXAngst"), get(df, "rlnOriginYAngst"), get(df, "rlnOriginZAngst")]
            X = X - np.einsum("nij,nj->ni", matrices(sub), o)
        if callable(frame[ts][0]):                 # another alignment's frame: positions through the images, the
            f = frame[ts][0]                         # subtomogram axes turned with the frame (its rotation part)
            R = _frame_rotation(f)
            X = f(X)
            if info is not None:
                info.setdefault("frame_rotation", {})[ts] = R
            if np.abs(R - np.eye(3)).max() > 1e-6:
                sub = euler(np.einsum("ij,njk->nik", R, matrices(sub)))
        else:
            X = X + frame[ts][0][None]
        part = np.c_[get(df, "rlnAngleRot"), get(df, "rlnAngleTilt"), get(df, "rlnAnglePsi")]
        prior = np.c_[get(df, "rlnAngleTiltPrior", np.nan), get(df, "rlnAnglePsiPrior", np.nan)]
        prior = np.where(np.isnan(prior), part[:, 1:], prior)     # none in the star: its own angles (not tilt 0)
        score = get(df, "rlnMaxValueProbDistribution", 1.0)
        obj = get(df, "rlnTomoManifoldIndex", -1) if "rlnTomoManifoldIndex" in df or "rlnHelicalTubeID" not in df \
            else get(df, "rlnHelicalTubeID", 0) - 1                 # filaments: RELION's 1-based tube id
        obj = np.where(np.isfinite(obj), obj, -1)                   # ("nan" in a star written before the columns
        half = np.nan_to_num(get(df, "rlnRandomSubset", 0), nan=0.0)   # were decided over all series: none)
        out[ts] = picks_table(name, X, score, sub, part, prior, obj.astype(np.int32), half.astype(np.int8))
        if particle_names is not None:
            particle_names[ts] = df["rlnTomoParticleName"].astype(str).to_numpy() if "rlnTomoParticleName" in df else \
                np.array([f"{name}/{i + 1}" for i in range(len(df))])
    return out


def relion_trajectories_file(star: str, setting: str = "") -> str | None:
    """The trajectory set a star import uses: the setting's path, else the optimisation set's
    rlnTomoTrajectoriesFile (None: none, or the setting "none")."""
    from .star import read_star
    from .tomo_io_star import relion_file
    if str(setting).strip().lower() == "none":
        return None
    if setting:
        return setting
    d = read_star(star)
    blk = next((b for b in d.values() if "rlnTomoTrajectoriesFile" in b.columns), None)
    if blk is None:
        return None
    rel = str(blk["rlnTomoTrajectoriesFile"].iloc[0])
    return relion_file(star, rel) if rel and rel.lower() not in ("", "none") else None


def _relion_tilt_stars(star: str, ts_set, project=None) -> dict:
    """{series name: tilt-series STAR path} for the trajectories' row order: the optimisation set's tomograms file,
    else the RELION tomograms star each series was imported from."""
    from .star import read_star
    from .tomo_io import series_file
    from .tomo_io_star import relion_file
    cands = []
    d = read_star(star)
    blk = next((b for b in d.values() if "rlnTomoTomogramsFile" in b.columns), None)
    if blk is not None:
        rel = str(blk["rlnTomoTomogramsFile"].iloc[0])
        cands.append(relion_file(star, rel))
    cands += [series_file(project, s, "source") for s in ts_set.series]
    out = {}
    for c in cands:
        if not str(c).endswith(".star") or not os.path.exists(c):
            continue
        g = read_star(c).get("global")
        if g is None or "rlnTomoTiltSeriesStarFile" not in g:
            continue
        for _, r in g.iterrows():
            nm, rel = str(r["rlnTomoName"]), str(r["rlnTomoTiltSeriesStarFile"])
            if nm not in out:
                out[nm] = relion_file(c, rel)
    return out


def import_trajectories(project, job, src, tables: dict, names: dict, traj_path: str, star: str, log=print,
                        rotations: dict | None = None) -> dict:
    """A RELION 5 trajectory set as the picks' per-image shifts: for every kept pick and enabled tilt, D = its row
    for that tilt (tomo_trajectory: rows in the tilt-series STAR's order, matched to our tilts by tilt_key), written
    to the job's ishifts/ as dx_a, dy_a = [A_t D]_xy (Å; what TomoExtract cuts at) and mx_a, my_a, mz_a = D. rotations
    {series index: R (3, 3)}: picks read through another alignment's frame (star_frame_map) - their D turned with it
    (R D). Returns a summary (particles with a trajectory, rms of the image shifts)."""
    import shutil
    from . import tomo_trajectory as tt
    traj = tt.read_trajectory_set(traj_path)
    stars = _relion_tilt_stars(star, src, project)
    cols = dict(uid=[], tilt_uid=[], dx_a=[], dy_a=[], mx_a=[], my_a=[], mz_a=[], frame=[])
    keys_ts, found, missing, rms = [], 0, 0, []
    for ts in sorted(tables):
        c = tables[ts]
        nm = names.get(ts)
        if nm is None or not len(c["x_a"]):
            continue
        ser = src.series[ts]
        if ser["name"] not in stars:
            raise ValueError(f"trajectories: no RELION tilt-series STAR for {ser['name']} (import the optimisation "
                             "set, whose tomograms file names them)")
        star_keys, _ = tt.star_rows(stars[ser["name"]])
        r, A, _ = src.geometry(ts)
        allr = src.rows(ts)
        fl = ser.get("files", {})
        at = [int(np.flatnonzero(allr == q)[0]) for q in r]       # (each enabled tilt's place in the series' lists)
        mv, mc = list(fl.get("movie") or []), list(fl.get("micrograph") or [])
        keys = tt.tilt_keys(mv, mc)                               # (per tilt: its movie, else its micrograph - star_rows')
        mic_keys = tt.tilt_keys([], mc)
        ours = [keys[i] if i < len(keys) else "" for i in at]
        alt = [mic_keys[i] if i < len(mic_keys) else "" for i in at]
        try:
            m = tt.row_map(star_keys, ours, alt)
        except ValueError as e:
            raise ValueError(f"trajectories of {ser['name']}: {e} ({stars[ser['name']]})") from None
        if (m < 0).all():
            raise ValueError(f"trajectories: no tilt of {ser['name']} matches a row of {stars[ser['name']]}")
        pre = np.asarray(src.tilts["pre_exposure"], np.float64)[r]
        frame = np.argsort(np.argsort(pre, kind="stable"), kind="stable").astype(np.int16)
        tu = np.asarray(src.tilts["tilt_uid"], np.int64)[r]
        for p in np.flatnonzero(np.asarray(c["keep"], bool)):
            t_ = traj.get(str(nm[p]))
            if t_ is None or len(t_) != len(star_keys):
                missing += 1
                continue
            found += 1
            D = np.where(m[:, None] >= 0, t_[np.maximum(m, 0)], 0.0)            # (T, 3) per enabled tilt
            if rotations and ts in rotations:
                D = D @ np.asarray(rotations[ts], np.float64).T
            d2 = np.einsum("tij,tj->ti", A[:, :2], D)
            rms.append(d2)
            cols["uid"].append(np.full(len(r), int(c["uid"][p]), np.int64))
            cols["tilt_uid"].append(tu)
            cols["dx_a"].append(d2[:, 0])
            cols["dy_a"].append(d2[:, 1])
            for k_, i_ in (("mx_a", 0), ("my_a", 1), ("mz_a", 2)):
                cols[k_].append(D[:, i_])
            cols["frame"].append(frame)
            keys_ts.append(np.full(len(r), ts, np.int32))
    if not found:
        raise ValueError(f"trajectories: none of the picks' names is in {traj_path}")
    p_ = os.path.join(job.path, "ishifts")
    if os.path.isdir(p_):
        shutil.rmtree(p_)
    dt = dict(uid=np.int64, tilt_uid=np.int64, frame=np.int16)
    project.table(job, "ishifts").write({k: np.concatenate(v).astype(dt.get(k, np.float32)) for k, v in cols.items()},
                                        np.concatenate(keys_ts))
    d = np.concatenate(rms)
    out = dict(file=traj_path, particles=found, without=missing,
               image_shift_rms_a=round(float(np.sqrt((d ** 2).sum(1).mean())), 3))
    log(f"[{job.name}] trajectories of {traj_path}: {found:,} picks ({missing} without one), image shifts "
        f"{out['image_shift_rms_a']:.2f} Å rms (TomoExtract cuts at them)")
    return out


def read_relion_spheres(path: str, ts_set, project=None) -> dict:
    """{series index: (centres (n, 3) Å alignment frame, radii (n,) Å)} from RELION 5 sphere annotations (a folder of
    <TS>_spheres.star, or one such star): voxels of RELION's tomogram x its voxel size (tilt-series pixel x
    rlnTomoTomogramBinning) minus its centre, (size / 2 - 1) x pixel as relion_python_tomo_get_particle_poses does,
    from the RELION tomograms star the series was imported from."""
    from .star import read_star
    files = sorted(glob.glob(os.path.join(path, "*_spheres.star"))) if os.path.isdir(path) else [path]
    names = {s["name"]: i for i, s in enumerate(ts_set.series)}
    out = {}
    for f in files:
        for df in read_star(f).values():
            if "rlnSphereRadius" not in df:
                continue
            tag = df["rlnTomoName"].astype(str) if "rlnTomoName" in df else \
                np.full(len(df), os.path.basename(f).rsplit("_spheres", 1)[0])
            for name, g in df.groupby(tag):
                if name not in names:
                    continue
                ts = names[name]
                row = _relion_global(ts_set.series[ts], project)
                if row is None or "rlnTomoTomogramBinning" not in row:
                    raise ValueError(f"{name}: sphere annotations need the RELION tomograms star the series was "
                                     "imported from (its tomogram binning and size)")
                px = float(row["rlnTomoTiltSeriesPixelSize"])
                scale = px * float(row["rlnTomoTomogramBinning"])
                size = np.array([row["rlnTomoSizeX"], row["rlnTomoSizeY"], row["rlnTomoSizeZ"]], float)
                c = g[["rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"]].to_numpy(np.float64) * scale \
                    - (size / 2 - 1) * px
                # (in the frame of that star: ours when the series holds its alignment as imported, whatever z
                # offset our tomogram has; realigned since, the record's z offset as before)
                ser_ = ts_set.series[ts]
                if not (str(ser_.get("source") or "").endswith(".star") and not ser_.get("alignment")):
                    fm = _source_frame_map(ser_, ts_set, ts, project)
                    if fm is not None:                 # aligned again since: through the images (star_frame_map)
                        c = fm[0](c)
                    else:
                        c[:, 2] += float((ser_.get("tomogram") or {}).get("z_offset_a") or 0.0)
                prev = out.get(ts, (np.zeros((0, 3)), np.zeros(0)))
                out[ts] = (np.r_[prev[0], c], np.r_[prev[1], g["rlnSphereRadius"].to_numpy(np.float64) * scale])
    return out


SPHERE_LINK = 0.75     # spheres whose picks come closer than this x the picks' own spacing are one object (halves)


def sphere_groups(X: np.ndarray, sphere: np.ndarray, link: float = SPHERE_LINK) -> np.ndarray:
    """Objects of a spheres pick (one series): spheres joined when a pick of one lies within link x the median
    nearest-neighbour spacing of picks on one sphere of a pick of the other - two shells fitted to one vesicle, or
    vesicles touching. The object id of every pick (the smallest sphere id in it). On our vesicle series
    (279 shells, r 120-800 A) 32 pairs of shells shared membrane (picks of both within 50 A)."""
    from scipy.spatial import cKDTree
    X = np.asarray(X, np.float64)
    sph = np.asarray(sphere, np.int64)
    ids = np.unique(sph)
    if len(X) < 2 or len(ids) < 2:
        return sph.copy()
    tree = cKDTree(X)
    d, j = tree.query(X, k=min(8, len(X)))
    same = sph[j] == sph[:, None]
    same[:, 0] = False                                            # the pick itself
    own = np.where(same, d, np.inf).min(1)
    own = own[np.isfinite(own)]
    if not len(own):
        return sph.copy()
    r = link * float(np.median(own))
    parent = {int(s): int(s) for s in ids}

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in tree.query_pairs(r, output_type="ndarray"):
        sa, sb = root(int(sph[a])), root(int(sph[b]))
        if sa != sb:
            parent[max(sa, sb)] = min(sa, sb)
    return np.array([root(int(s)) for s in sph], np.int64)


def sphere_halves(X: np.ndarray, sphere: np.ndarray) -> np.ndarray:
    """Half sets (1 / 2) of picks on spheres: every object (`sphere_groups`) in one half, objects to the half with
    fewer picks so far, largest first - except an object holding more than SPLIT_OBJECT_SHARE of the series' picks,
    which no assignment of whole objects can balance: it is cut in two by a plane (`split_dominant`), as picks that
    are not on spheres are (the two x-halves of a series). EMPIAR-10164 TS_43, 93 touching spheres at an automatic threshold: one object of
    56,760 of 57,224 picks, halves 56,760 / 464 before."""
    grp = split_dominant(np.asarray(X, np.float64), sphere_groups(X, sphere))
    g, cnt = np.unique(grp, return_counts=True)
    out = np.zeros(len(grp), np.int8)
    size = [0, 0]
    for k in np.lexsort((g, -cnt)):                               # largest object first, ties by id
        h = int(size[1] < size[0])
        out[grp == g[k]] = h + 1
        size[h] += int(cnt[k])
    return out


# an object holding more than this share of a series' picks is cut in two (split_dominant): the other objects
# together then hold less than half of it, so halves of whole objects would differ more than 2 : 1
SPLIT_OBJECT_SHARE = 2.0 / 3.0


def split_dominant(X: np.ndarray, grp: np.ndarray) -> np.ndarray:
    """Object ids with every object of more than SPLIT_OBJECT_SHARE of the picks cut in two at the median of its picks
    along the axis of its largest extent (two new ids): contiguous halves, so only picks near the cut have neighbours
    in the other half set."""
    out = np.asarray(grp).copy()
    n = len(out)
    if n < 4:
        return out
    g, cnt = np.unique(out, return_counts=True)
    nxt = int(out.max()) + 1
    for gi, c in zip(g, cnt):
        if c <= SPLIT_OBJECT_SHARE * n:
            continue
        idx = np.flatnonzero(out == gi)
        P = X[idx]
        ax = int(np.argmax(np.ptp(P, axis=0)))
        order = np.argsort(P[:, ax], kind="stable")
        out[idx[order[len(order) // 2:]]] = nxt
        nxt += 1
    return out


# summary key of a TomoPick whose picks' half sets are final: kept per uid across threshold changes and re-picks
# (inherit_halves), every candidate given one (fill_halves). TomoExtract uses such picks' halves as they are; for
# older jobs it makes the split by object again from the picks it cuts (the halves then follow the threshold)
HALVES_KEY = "halves_per_uid"


HALVES_PARAM = "pick_halves"   # 2: halves per uid (recorded, inherited, fill_halves); 1: a job of an older
                               # version - its behaviour (TomoExtract splits its picks again) kept for good


def halves_per_uid(project, job) -> bool:
    """Whether the job records and inherits half sets per uid (HALVES_PARAM 2). Decided once and stored on the job: 2
    for a job with no picks yet (or one that already has a halves record), 1 for one that picked before - its stored
    halves (spheres: by sphere id, made before the split by object) are never frozen into a record; its extraction
    keeps regrouping them as before. A copy made by rethreshold carries the original's value."""
    v = job.params.get(HALVES_PARAM)
    if v in (1, 2):
        return v == 2
    old = os.path.isdir(os.path.join(job.path, "picks")) and not job.find(HALVES_FILE)
    v = 1 if old else 2
    project.update_params(job, **{HALVES_PARAM: v})
    return v == 2


def x_halves(x, uid) -> np.ndarray:
    """Halves 1 / 2 of one series' picks by the plane through their median x: the lower half of the x order in half 1,
    the upper in half 2 (neighbours share background: never split at random). The middle pick of an odd count goes to
    the half its uid's parity gives (uids are hashes of the series and position), so over many series the halves stay
    even - `x < median(x)` put it in half 2 always: one pick per series (a lamella with one complex) gave every
    particle half 2 and an empty half 1, three per series 1 : 2."""
    x = np.asarray(x, np.float64)
    n = len(x)
    out = np.full(n, 2, np.int8)
    if not n:
        return out
    u = np.asarray(uid, np.int64) if uid is not None and len(uid) == n else np.arange(n)
    rank = np.empty(n, np.int64)
    rank[np.lexsort((u, x))] = np.arange(n)
    m = n // 2
    out[rank < m] = 1
    if n % 2:
        mid = rank == m
        out[mid] = 1 + (u[mid] % 2).astype(np.int8)
    return out


def fill_halves(cols: dict) -> dict:
    """Half sets (1 / 2) of every candidate of a series that has none (template / blob / star picks without
    rlnRandomSubset): picks that all lie on objects (sphere >= 0: a star's filaments or manifolds) by object
    (sphere_halves); the others by the plane x = the median of the picks kept now (all candidates when none is kept), the split
    TomoExtract made of the kept picks before - so a batch job's halves are as they were - but given to every
    candidate, kept or not, and recorded (save_halves_record): a later threshold change moves no particle into the
    other half (the median of the kept picks moved with the threshold)."""
    sub = np.asarray(cols.get("subset", np.zeros(0)), np.int8)
    x = np.asarray(cols.get("x_a", np.zeros(0)), np.float64)
    if not len(x) or (sub > 0).all():
        return cols
    out = dict(cols)
    sph = np.asarray(cols.get("sphere", np.zeros(0)))
    if len(sph) == len(x) and (sph >= 0).all():
        # picks on objects (a star's rlnHelicalTubeID / rlnTomoManifoldIndex): every object in one half, as
        # TomoExtract split them before halves were kept per uid - the x plane put every filament or tube crossing
        # it into both half sets, its overlapping neighbours at the cut in different half maps
        new = sphere_halves(np.c_[x, cols["y_a"], cols["z_a"]], sph)
        out["subset"] = np.where(sub > 0, sub, new).astype(np.int8)
        return out
    k = np.asarray(cols.get("keep", np.zeros(len(x), bool)), bool)
    k = k if k.any() else np.ones(len(x), bool)
    uid = cols.get("uid")
    new = np.where(x < np.median(x[k]), 1, 2).astype(np.int8)        # (candidates not kept now: as before)
    new[k] = x_halves(x[k], None if uid is None else np.asarray(uid)[k])
    out["subset"] = np.where(sub > 0, sub, new).astype(np.int8)
    return out


HALVES_FILE = "pick_halves.npz"     # every (series, uid) -> half a TomoPick job has given (data/jNNN_pick_halves.npz)


def halves_record(job) -> dict:
    """{series name: {uid: half}} of every pick the job has made, kept or not now (written by save_halves_record)."""
    p = job.find(HALVES_FILE)
    if not p:
        return {}
    z = np.load(p, allow_pickle=False)
    out = {}
    for n, u, h in zip(z["series"], z["uid"], z["half"]):
        out.setdefault(str(n), {})[int(u)] = int(h)
    return out


def save_halves_record(job, rec: dict, tables: dict, names: dict) -> dict:
    """rec with every pick of tables ({ts: cols}; names {ts: series name}) added, written atomically."""
    for t, c in tables.items():
        d = rec.setdefault(names[t], {})
        for u, h in zip(c.get("uid", ()), c.get("subset", ())):
            if int(h) > 0:
                d[int(u)] = int(h)
    ser = [n for n, d in rec.items() for _ in d]
    uid = [u for d in rec.values() for u in d]
    half = [h for d in rec.values() for h in d.values()]
    p = job.out(HALVES_FILE)
    tmp = p + f".tmp{os.getpid()}.npz"
    np.savez(tmp, series=np.asarray(ser, dtype=str), uid=np.asarray(uid, np.int64), half=np.asarray(half, np.int8))
    pathmap.replace(tmp, p)
    return rec


def inherit_halves(old, new: dict) -> tuple[dict, int]:
    """new's half sets with every uid given a half before keeping it (old: the series' {uid: half} record, or its
    earlier picks table; the same uid is the same pick: the series and its position) - also a pick dropped by one
    threshold and kept again by the next. A new uid on an object (sphere_groups) that holds such picks takes the half
    of the nearest of them on that object - one membrane never in both halves -; other new uids keep their own split.
    Returns (cols, how many picks have a half other than new's own split). EMPIAR-10164 replay: TS_03 laid again at
    0.08 instead of the automatic 0.0793 put 2,611 of the 10,468 particles it kept in the other half, and a Live
    refinement then held their images in both half maps."""
    if isinstance(old, dict) and "uid" in old:
        have = {int(u): int(h) for u, h in zip(old["uid"], np.asarray(old["subset"], np.int8)) if h > 0}
    else:
        have = dict(old or {})
    if not have or not len(new.get("uid", ())):
        return new, 0
    sub = np.asarray(new["subset"], np.int8).copy()
    own = sub.copy()
    given = np.array([have.get(int(u), 0) for u in new["uid"]], np.int8)
    k = given > 0
    sub[k] = given[k]
    sph = np.asarray(new.get("sphere", np.full(len(sub), -1)), np.int64)
    if (~k).any() and k.any() and len(sph) and (sph >= 0).all():
        from scipy.spatial import cKDTree
        X = np.c_[new["x_a"], new["y_a"], new["z_a"]].astype(np.float64)
        grp = sphere_groups(X, sph)
        for g in np.unique(grp[~k]):
            m_old, m_new = (grp == g) & k, np.flatnonzero((grp == g) & ~k)
            if not m_old.any():
                continue
            ref = np.flatnonzero(m_old)
            _, j = cKDTree(X[ref]).query(X[m_new])
            sub[m_new] = sub[ref[np.atleast_1d(j)]]
    out = dict(new)
    out["subset"] = sub
    return out, int((sub != own).sum())


def sphere_rng(seed: int, centre, radius: float) -> np.random.Generator:
    """The in-plane angles' generator of one sphere: from the seed and the sphere itself (centre and radius at 0.1 Å),
    so a sphere's particles get the same poses whichever other spheres a threshold keeps and in whatever order."""
    # (as the spheres table stores them, float32: a pass's float64 centres and reflag's stored ones give one key)
    v = np.r_[np.asarray(centre, np.float32).ravel(), np.float32(radius)].astype(np.float64)
    key = np.round(v * 10).astype(np.int64)
    h = hashlib.sha256(key.tobytes()).digest()
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, int.from_bytes(h[:8], "little")])


def spheres_to_particles(name: str, centres: np.ndarray, radii: np.ndarray, spacing_a: float, first_id: int,
                         seed: int = 0, inside=None, scores=None, per_sphere: bool = False) -> dict:
    """Particles sampled on spheres (RELION's sphere picker): positions, subtomogram poses, particle angles and
    priors (0, 90, 0 / tilt 90, psi 0), sphere id (first_id + i) and half set by object (`sphere_halves`: spheres
    sharing membrane stay together in one half). inside(X) -> bool drops points outside the tomogram. per_sphere: each
    sphere's in-plane angles from its own generator (sphere_rng; jobs with halves per uid); else one stream over the
    spheres in order (jobs made before: their poses as they were)."""
    rng = np.random.default_rng(seed)
    Xs, subs, ids, sc = [], [], [], []
    for i, (c, r) in enumerate(zip(centres, radii)):
        X, sub = sphere_poses(c, float(r), spacing_a, sphere_rng(seed, c, r) if per_sphere else rng)
        if inside is not None:
            k = inside(X)
            X, sub = X[k], sub[k]
        Xs.append(X)
        subs.append(sub)
        ids.append(np.full(len(X), first_id + i, np.int32))
        sc.append(np.full(len(X), 1.0 if scores is None else scores[i], np.float32))
    if not Xs:
        return picks_table(name, np.zeros((0, 3)), np.zeros(0))
    X, sub, ids, sc = np.concatenate(Xs), np.concatenate(subs), np.concatenate(ids), np.concatenate(sc)
    n = len(X)
    return picks_table(name, X, sc, sub, np.tile([0.0, 90.0, 0.0], (n, 1)), np.tile([90.0, 0.0], (n, 1)), ids,
                       sphere_halves(X, ids), salt="sphere")


# ------------------------------------------------------------------------------------------------ TomoPick job
@dataclass
class TomoPickSettings:
    mode: str = "template"              # template (a reference map over rotations) | blob (solid spheres of a
                                        # diameter) | spheres (vesicles / capsids: shells, then particles on their
                                        # surfaces) | star (a RELION 5 particles.star) | annotations (RELION 5
                                        # sphere annotations, *_spheres.star, then particles on their surfaces) |
                                        # learned (a 3D U-Net trained on your picks: tomonet.py) | pretrained (a 3D
                                        # U-Net trained in advance on public annotations, shipped with Celeris:
                                        # tomonet_multi.py; picks with no picks given) | filament (filaments
                                        # traced in 3D, segments along them: tomo_filament.py) | membrane (particles
                                        # on segmented membranes or hand-drawn surfaces, the normal as their pose
                                        # prior: `surfaces`) | filament_net (filaments found by a 3D network trained
                                        # on trusted filaments)
    reference: str = ""                 # template: the map (.mrc), dense = bright (any pixel size: resampled)
    diameter_a: float = 0.0             # template: mask diameter (0: 0.9 x the reference's box); blob, learned: the
                                        # particle
    symmetry: str = "C1"                # template: the reference's point group (Cn shortens the in-plane search)
    angle_step_deg: float = 0.0         # template: angular step of the rotation search (deg; 0: automatic, the step
                                        # that moves the particle's edge by one resolution element of the low-pass,
                                        # degrees(lowpass / diameter))
    search: str = "cascade"             # template: cascade (a coarse sieve, then each site refined locally at
                                        # angle_step_deg: tomo_tm.cascade) | exhaustive (every rotation at every voxel)
                                        # | legacy (the exhaustive scores computed voxel by voxel, 3-6x slower)
    sieve_step_deg: float = 0.0         # cascade: the sieve's angular step (deg; 0: 2 x angle_step_deg, at most 2 x the
                                        # step the low-pass supports, never finer than angle_step_deg)
    sieve_apix: float = 0.0             # cascade: the sieve's voxel size (Å; 0: the mask's diameter 14 voxels across,
                                        # at most half the low-pass, never finer than the matching voxel size)
    site_z: float = 0.0                 # cascade: sieve maxima this many sigmas above its mean are refined (0: 5)
    pick_apix: float = 0.0              # match on the tomogram binned to this voxel size (Å; never finer than the
                                        # tomogram; -1: the tomogram as it is; 0: template TEMPLATE_PICK_APIX 12.8,
                                        # spheres: shell width / 6, filament: the width / 6, learned: the diameter / 16, others
                                        # the tomogram's).
                                        # Ribosomes on 5 FIB-lamella tomograms of EMPIAR-13735 (9.6 A tomograms,
                                        # annotated sets, 150 A matches):
                                        # F1 at the automatic cut-off 19.2 A 0.38 / 0.32, 12.8 A 0.73 / 0.54, 9.6 A
                                        # 0.74 / 0.60 (sllt0064 / 71) at 85 / 450 / 2580 s per tomogram; held-out
                                        # series at 12.8 A 0.62 / 0.71 / 0.81. Measured on ribosomes only.
    lowpass_a: float = 0.0              # low-pass of tomogram and template (Å; 0: 2.5 voxels; spheres: 2/3 of the
                                        # shell width: a shell is a low-resolution feature)
    highpass_a: float = 0.0             # high-pass (Å; 0: 2 x the particle diameter, 4 x the largest sphere radius; learned:
                                        # 3 x the diameter)
    ctf: bool = True                    # weight the template by the tilts' CTF x dose (as the tomogram has them)
    wedge: bool = True                  # apply the missing wedge (from the tilt geometry) to the template
    invert: bool = True                 # particles are dark in the tomogram (a WBP of micrographs; off for a
                                        # tomogram with white particles)
    min_distance_a: float = 0.0         # candidates at least this far apart (Å; 0: 0.8 x the diameter; membrane:
                                        # across all surfaces of a tomogram, 0 = only each surface's own spacing)
    max_candidates: int = 5000          # per tomogram
    threshold: float | None = None      # keep candidates scoring at least this; empty: auto (template: as cutoff
                                        # says - by default the null search after a cascade or on denoised / filled /
                                        # SIRT-like tomograms, the candidate noise model for an exhaustive search on a
                                        # raw tomogram; blob: as blob_threshold says; sphere_refine:
                                        # sphere_completeness; others: the candidate noise model)
    threshold_k: float = 4.0            # auto threshold: median + k x robust spread of the candidates' scores
    blob_threshold: str = "noise"       # blob, threshold empty: noise (median + threshold_k x robust spread of the
                                        # lower 80 % of the candidates: they are taken as mostly noise) | split (the
                                        # median of three background / particle splits of the scores: blob_threshold
                                        # - for crowded cells, where most candidates are dense objects). Ribosomes in
                                        # 7 public cellular series, F1 at the threshold, mean over ramp and SIRT-like
                                        # tomograms: noise 0.13 / split 0.32 / best 0.38 (the 5 series split was chosen
                                        # on), 0.17 / 0.22 / 0.26 (2 more); split overpicks a sparse sample (10 balls in
                                        # simulated noise: 496 picks of 2,456 candidates)
    margin_a: float = 0.0               # drop picks this close to the tomogram's x / y / z edges (Å)
    radius_min_a: float = 300.0         # spheres: smallest shell radius (Å)
    radius_max_a: float = 600.0         # spheres: largest shell radius (Å)
    shell_width_a: float = 60.0         # spheres: thickness of the shell density (Å; a membrane ~40; HIV-1 Gag
                                        # virus-like particles, lattice and membrane: 120)
    radius_offset_a: float = 0.0        # spheres / annotations: particles this far outside (+) or inside (-) the shell
    sphere_refine: bool = False         # spheres: fit each candidate's centre and radius on the tomogram along the
                                        # rays its tilts can show (tomo_spheres.py) and keep spheres by completeness
                                        # (the share of those rays holding the shell) instead of by the shell score
    sphere_completeness: float = 0.5    # ... the completeness kept when threshold is empty (0-1)
    spacing_a: float = 60.0           # spheres / annotations / membrane: spacing of the particles on the surfaces
                                        # (Å; about one particle per spacing^2)
    surfaces: str = ""                  # membrane: the surfaces - a MembraneSegment job (number; its labels, each
                                        # meshed at 2 x binning and put back on the label's edge) or a TomoHandPick
                                        # job (its surface / sphere / ellipsoid models)
    membrane_labels: str = ""           # membrane: the MembraneSegment labels to use (comma list of ids; empty: all)
    membrane_side: str = "out"          # membrane: out | in | both - the face particles sit on. A label vertex is in
                                        # when the point 2 x bin x voxel along its normal lies in the label's filled
                                        # cavity: the inside of a closed vesicle. Open sheets have no inside (both
                                        # their faces are out). Hand models: out = the side clicked for a surface,
                                        # outside for spheres / ellipsoids
    membrane_offset_a: float = 0.0      # membrane: particles this far from the membrane's face along its normal (Å)
    star: str = ""                      # star: RELION 5 particles.star / optimisation_set.star; annotations: the
                                        # folder of *_spheres.star (or one star)
    apply_offsets: bool = True          # star: add the refined origins to the coordinates
    trajectories: str = ""              # star: a RELION 5 trajectory set (motion.star of relion_tomo_align --motion):
                                        # each particle's per-tilt 3D displacement, written as the picks' per-image
                                        # shifts (ishifts/) that TomoExtract cuts at; empty: the one the optimisation
                                        # set names (rlnTomoTrajectoriesFile), if any; "none": positions without it
    seed: int = 0                       # in-plane angles of sphere particles
    surface: str = ""                   # template: search only on the vesicles of this spheres TomoPick job (a job
                                        # number; its fitted membranes), between surface_min_a and surface_max_a
                                        # above them
    surface_min_a: float = 60.0         # template on a surface: the template centre at least this far outside the
                                        # membrane (Å; prefusion F's head ~ 6-18 nm above it)
    surface_max_a: float = 180.0        # ... and at most this far (Å)
    normal_cone_deg: float = 0.0        # template on a surface: the template's z axis (its symmetry axis) within this
                                        # angle of the membrane normal (deg; 0: any orientation)
    normal_sign: int = 1                # ... +1: template z pointing away from the membrane, -1: towards it, 0: either
    local_norm: bool = False            # template on a surface: scores as robust z within each vesicle's shell
                                        # (membranes raise every correlation near them)
    tm_statistics: bool = False         # template: the cut-off of Chaillet et al. 2025, sigma sqrt(2)
                                        # erfc^-1(2 fp_ratio / N):
                                        # sigma of the score over every rotation and voxel, N = voxels x rotations
                                        # (~ fp_ratio false picks per tomogram); replaces the candidate noise model
    fp_ratio: float = 1.0               # ... false picks expected per tomogram
    tomogram: str = "raw"               # template / blob / spheres / filament: pick in the input's tomograms as
                                        # reconstructed (raw), in the newest finished Denoise job's copies of them
                                        # (denoised: Noise2Noise on the half tomograms) or the newest finished
                                        # TomoDewedge job's (wedge_filled); the job is fixed when this one is made
                                        # (params tomogram_job). A Denoise / TomoDewedge job as the tomograms input sets
                                        # it to that job's copies (tomogram_source; tomograms = its TomoReconstruct).
                                        # Only the positions come from it: TomoExtract cuts the particles from the tilt
                                        # images. EMPIAR-10988 TS_026 ribosomes (cascade 10 deg at 20 Å, best F1 over
                                        # thresholds): raw 0.589, denoised 0.629
    cutoff: str = "auto"                # template, threshold empty: null (the same search on a phase-randomised copy
                                        # of the tomogram measures the noise peaks' tail: null_cutoff, never above the
                                        # erfc one; the search runs twice) | erfc (the cascade's / tm_statistics'
                                        # cut-off with voxels x rotations as independent trials, Chaillet et al. 2025;
                                        # the exhaustive search's candidate-noise threshold) | auto (null on
                                        # denoised / wedge-filled / sirt_like tomograms; on raw ones null in place of
                                        # the erfc cut-off - the cascade, tm_statistics - while an exhaustive search
                                        # keeps its candidate-noise threshold: null_wanted). EMPIAR-10988 TS_026 (838
                                        # ribosomes, cascade 10°): denoised / sirt_like erfc kept 0-91, null F1
                                        # 0.59-0.63; raw erfc 0.38 (445 picks) -> null 0.52 (757). RELION 5 HIV
                                        # tutorial, 5 raw 10 Å tomograms, cascade 10°: null = erfc on 4 (the null tail
                                        # reaches the erfc cap: near-white noise), TS_54 0.287 -> 0.290; exhaustive
                                        # 10° null vs candidate noise -0.028 / +0.005 / -0.012 / -0.014 / +0.004.
                                        # Controls (null_tomogram) 0-5 picks per tomogram; +4.5 s per HIV tomogram.
    null_rule: str = "count"            # template, null cut-off: count (about fp_ratio false picks per tomogram,
                                        # whatever it holds) | fdr (per tomogram the lowest cut-off at which the
                                        # null search's expected false picks are at most null_fdr_q of the candidates
                                        # above it, never above the count rule's: fdr_cutoff). Every null search
                                        # records both (score_stats null: cutoff_count, fdr per rate)
    null_fdr_q: float = 0.05            # template, null_rule fdr: the false discovery rate against a phase-randomised
                                        # copy (no membranes, gold or ice edges: a lower bound on the real one)
    tophat: bool = False                # template: also a cut-off on the white tophat of the score map (a sharp peak;
                                        # the same erfc rule on a Gaussian fitted to its histogram's noise part).
                                        # Off: on band-limited score maps peaks are a few voxels wide - EMPIAR-10988
                                        # ribosomes, 20 Å voxels, 15°: erfc alone F1 0.73 (1,573 picks), + tophat 0.13 (128)
    phase_random_template: bool = False  # template: the scores of a phase-randomised template (same amplitudes)
                                        # subtracted voxel by voxel, its mean added back (Chaillet et al. 2025); the
                                        # erfc cut-off stays the unsubtracted search's, too high then. EMPIAR-10988:
                                        # best F1 0.57 vs 0.73 without, 2x the time
    hand_check: bool = True             # template: also match the reference's mirror (one more search, 1.8-21 s per
                                        # tomogram at 20 A) and compare the two at the best sites of either
                                        # (hand_compare): particles that score higher against the mirror mean a mirrored
                                        # tomogram (the wrong hand) - reported and warned, nothing flipped. The defocus
                                        # gradient cannot see a mirrored tilt stack (TomoImport hand). TomoAlign bench,
                                        # 13 annotated series x deposited / auto alignment (ribosome templates): 23 of
                                        # 26 tomograms called right, 0 wrong, 3 unclear (a misaligned tomogram, two
                                        # with 77 - 180 particles); development numbers (HAND_T set on this bench)
    specificity: bool = False           # template: score control templates at the picks (tomo_specificity.py) -
                                        # scrambled copies of the reference (its radial density profile and power
                                        # spectrum kept, its shape phase-randomised), its mirror image and the decoy
                                        # below: each finds its own pose at each pick in the search band, then all
                                        # are scored at those poses in the band above the low-pass, which the
                                        # search never saw (at the picks themselves the search band favours the
                                        # reference by selection: noise picks read as specific). Warns when the
                                        # reference's lead is not above the controls' own spread; drops nothing
    specificity_decoy: str = ""         # template, specificity: also this map (.mrc, dense = bright; another
                                        # complex of about the particle's size) as one more control, posed and
                                        # scored as the others
    positives: str = ""               # learned: the picks to learn from - a job (number) holding picks (a TomoHandPick,
                                        # a TomoPick - e.g. RELION picks imported in star mode -, or a TomoRefine3D) or a
                                        # RELION particles.star; its tomograms are the training set
    negatives: str = ""                 # learned, filament_net: candidates rejected by hand as certain background - a TomoHandPick job
                                        # (number; its rejected candidates, review -1). Voxels near one are background
                                        # at full weight, never counted as unlabelled; a quarter of the training crops
                                        # are centred near them. Off by default
    network: str = ""                   # learned: pick with the network of this earlier learned TomoPick job (its
                                        # number) instead of training one; pretrained: of an earlier pretrained job
                                        # fine-tuned on positives
    pretrained_class: str = "generic"   # pretrained: the heatmap picked from - generic (any particle of diameter_a)
                                        # or a class the network was trained on (ribosome, apo-ferritin, beta-amylase,
                                        # beta-galactosidase, thyroglobulin, virus-like-particle, groel; their
                                        # diameters unless diameter_a is given). Held-out in-cell ribosomes, generic,
                                        # no references, F1 at the best threshold (IoU > 0.6): 0.55-0.60 on 2 of 3
                                        # sets, 0.26 on the third; small / untrained proteins ~0
    pretrained_threshold: str = "auto"  # pretrained, automatic threshold: auto (validation zero-shot - fdr for a class
                                        # without a validation threshold -, heldout when fine-tuned) | validation (the shipped network's per-class threshold, best
                                        # F-beta 4 on validation tomograms - recall first, for over-picking then
                                        # classifying; the generic class's from in-cell ribosomes) | fdr (fdr_q
                                        # against phase-randomised copies: on the generic class it under-picks, the
                                        # copies score as high: 298 picks for 353 ribosomes) | heldout (positives)
    train_series: tuple[str, ...] = ()  # learned: train on these series only (names; empty: every series with
                                        # positives)
    steps: int = 1500                   # learned: training steps (8 crops of 64^3 voxels each)
    finetune_steps: int = 500           # pretrained with positives: fine-tuning steps (30 in-cell ribosome picks, 3
                                        # seeds, F1 at the best threshold within 135 Å: 500 at learning rate 1e-4
                                        # 0.513, 1500 at 3e-4 0.40; zero-shot 0.538 - fine-tuning on a few dozen
                                        # picks did not help)
    loss: str = "focal"                 # learned: focal (CenterNet's penalty-reduced focal loss + PU risk on the
                                        # unlabelled voxels) | mse (weighted (y + 0.1)(p - y)^2 + PU risk)
    expected_factor: float = 2.0        # learned: particles per training tomogram = this x its positives (the PU
                                        # prior: the particles nobody picked; 1: every particle is picked)
    expected: int = 0                   # learned: particles per training tomogram, when known roughly (count them
                                        # in a few slices); 0: expected_factor x positives. Too low a prior teaches
                                        # the network that unpicked particles are background: HIV, 42 of ~4,000 per
                                        # tomogram picked, factor 2: held-back recall 0.38 at the lowest score
    threshold_rule: str = "fdr"         # learned, automatic threshold: fdr (false discovery rate fdr_q against the
                                        # network on phase-randomised copies of the tomograms) | heldout (keep 95 %
                                        # of held-back positives). EMPIAR-10988 ribosomes, 9 runs of 50-300 labels:
                                        # F1 fdr 0.57-0.78, heldout 0.34-0.51 (recall 0.9, 3-4x too many picks)
    fdr_q: float = 0.1                  # learned: the false discovery rate of the fdr rule, against phase-randomised
                                        # tomograms (no membranes, gold, carbon or ice): a lower bound on the real one
    membranes: str = ""                 # learned, optional second input: distance to membranes - a spheres TomoPick
                                        # job (number) or a membrane segmentation (.mrc, or a folder with one per
                                        # series named after it; same grid as the tomogram)
    filament_left_out: str = "auto"     # filament_net: filaments left out of training (neither trusted nor
                                        # background) - auto: every candidate of the filament TomoPick up the
                                        # positives' chain, except where it runs along a trusted filament; none; or job
                                        # numbers. Unlabelled, the 2D network learnt that untraced filaments are
                                        # background (filamentnet.py)
    filament_label_score: float | None = None   # filament_net: only trusted filaments whose median segment score
                                        # (a refinement's fit, a tracer's z) is >= this; the others are left out.
                                        # Empty: every kept filament
    filament_label_min_segments: int = 3    # filament_net: trusted filaments with fewer kept segments are left out
                                        # (not filaments drawn in a TomoHandPick: trusted however short)
    filament_prior: float = 0.0         # filament_net: the PU class prior as a multiple of the trusted share (the
                                        # untraced, unmarked filaments); 0: 0.15 with tracer candidates left out,
                                        # 1.5 without (filamentnet.py's values)
    filament_arrays: bool = True        # filament_net: tubes packed side by side in arrays (filaments 0.8 - 1.4
                                        # widths apart; closer than one width only when filament_width_a is set below
                                        # the tubes' outer diameter) - the direction filter on P at 0.4 x the width
                                        # (tomo_filnet.DIR_FRAC), and a weaker parallel trace >= 0.75 widths from a
                                        # stronger one kept in a regular array - a third parallel trace beyond the
                                        # weaker one at the pair's gap +-25 % (tomo_filament.ARRAY_TOL); two unequal
                                        # walls of one hollow tube stay one filament when the weaker wall's median P
                                        # is under 0.6 of the stronger's and nothing parallel lies beyond it at the
                                        # walls' spacing (walls >= 0.6 of each other: two filaments either way); off:
                                        # the full width and the classical side-lobe rule (jobs before settings
                                        # version 6). Simulated P, 10 ridges, peaks uniform 0.5-0.9, noise sd 0.03, 8
                                        # maps: 0.84 widths apart 6-8 followed off, 9-10 on; 1.0 - 1.1
                                        # widths 5-8 off, 10 on; with equal peaks at >= 1.0 widths both follow 10
    null_tomogram: bool = False         # template, filament: a control - each tomogram phase-randomised before
                                        # picking (same amplitudes, so the same noise power and missing wedge; no
                                        # particles): every pick above the cut-off is a false one. Compare its picks
                                        # with the real run's
    filament_width_a: float = 0.0       # filament: its diameter (Å; actin ~70, a microtubule ~250)
    filament_step_a: float = 0.0        # filament: spacing of the segments along each filament (Å; 0: half the width;
                                        # the helical rise or a multiple of it when it is known)
    filament_bend_deg: float = 20.0     # filament: the most a filament turns over one width (deg)
    filament_min_length_a: float = 0.0  # filament: shorter traces dropped (Å; 0: 3 widths)
    filament_max_elevation_deg: float = 50.0    # filament: traces steeper than this out of the specimen plane dropped
                                        # (deg): the missing wedge elongates noise and density along the beam, read as
                                        # short filaments along z (phantoms: every false trace within 40 deg of z);
                                        # 90: none dropped
    filament_bundles: bool = False      # filament: dense bundles (stress fibres, filopodia) - filaments stacked along
                                        # z, which the missing wedge merges into what looks like a sheet, are kept (the
                                        # sheet test only looks across within the specimen plane) and seeds start from
                                        # weaker evidence (z 3, not 5). Membranes standing across the specimen plane (a
                                        # vesicle's sides) are then traced as filaments, and the automatic threshold is
                                        # conservative: set the threshold from the picks (RPE1 stress fibre: 3.5)
    filament_sheet_test: str = "auto"   # filament: the test that drops traces on sheets (membranes): "auto" (in the
                                        # specimen plane with filament_bundles, else in every direction), "full",
                                        # "plane" (moves within 40 deg of the specimen plane - the tomogram's xy plane:
                                        # flat tubes side by side under others in a thick lamella, which the missing
                                        # wedge joins along z, are kept; membranes lying flat in xy are still dropped,
                                        # membranes standing across it - a vesicle's sides - pass), "off" (no test:
                                        # membranes are traced too). The plane test moves at most 40 deg out of xy: a
                                        # lamella tilted further needs a tomogram turned onto it first
    filament_seed_z: float = 0.0        # filament: seeds start where both half bars score >= this z (0: 5, or 3 with
                                        # filament_bundles; otherwise >= 2.5, where a trace stops). Lower seeds start
                                        # more traces; the automatic threshold still keeps filaments of median z >= 4
    exclude_series: tuple[str, ...] = () # whole tilt series left out, by name or pattern (TS_046, NAV_*): shown and
                                        # left without picks, as a series without a tomogram
    gpus: str = "auto"                  # the GPU (nvidia-smi number) the queue runs it on; "auto": a free one;
                                        # template matching on several ("any:2", "all", a list): a tomogram per GPU

    VERSION: ClassVar[int] = 8          # 8: template pick_apix 0 = 12.8 A (jobs before it: -1, the tomogram's voxel)
                                        # 7: `null_rule` (jobs before it: count, the cut-off they were made with)
                                        # 6: `filament_arrays` (filament_net; off for older jobs)
                                        # 5: mode membrane (`surfaces`, `membrane_*`)
                                        # 4: `negatives`; 2: `search` (jobs before it ran tomo_pick.match: now "exhaustive", the same
                                        # scores and threshold rule); 3: `cutoff` auto = null on raw tomograms in place of
                                        # the erfc cut-off (null_wanted)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        if from_version < 2:
            params = dict(params)
            params.setdefault("search", "exhaustive")
        if from_version < 3:
            # a job made before version 3 keeps its cut-off when rerun or re-thresholded: no `cutoff` (the
            # oldest jobs) = erfc on every tomogram; auto = null on a copy (denoised / wedge_filled), erfc on raw ones
            # (a raw sirt_like auto job of that version, null then, reads erfc: its reconstruction is not known here)
            c = params.get("cutoff", "erfc")
            if c == "auto":
                c = "erfc" if params.get("tomogram", "raw") == "raw" else "null"
            params = dict(params, cutoff=c)
        if from_version < 4:
            params = dict(params)
            params.setdefault("negatives", "")              # no rejected candidates as negatives
        if from_version < 5:
            params = dict(params)                           # (no membrane mode before: its settings unused)
            for k, v in (("surfaces", ""), ("membrane_labels", ""), ("membrane_side", "out"),
                         ("membrane_offset_a", 0.0)):
                params.setdefault(k, v)
        if from_version < 6:
            params = dict(params)
            params.setdefault("filament_arrays", False)     # (traced on P at the full width, classical side lobes)
        if from_version < 7:
            params = dict(params)
            params.setdefault("null_rule", "count")         # (the expected-false-count cut-off they were made with)
        if from_version < 8 and params.get("mode", "template") == "template" and not params.get("pick_apix"):
            params = dict(params, pick_apix=-1.0)           # (matched on the tomogram as it was)
        return params


MODES = ("template", "blob", "spheres", "star", "annotations", "learned", "filament", "membrane", "filament_net",
         "pretrained")
NET_MODES = ("learned", "pretrained")                      # _run_learned's modes (tomonet / tomonet_multi)
PRETRAINED_UNUSED = ("pick_apix", "lowpass_a", "highpass_a")   # the pretrained network's input is fixed (10 Å, its band)
PRETRAINED_THRESHOLDS = ("auto", "validation", "fdr", "heldout")


def validation_thresholds() -> dict:
    """{channel: threshold} the shipped pretrained network carries (best F-beta 4 on validation tomograms), {} when it
    is not installed. Read once."""
    global _VAL_TH
    if _VAL_TH is None:
        try:
            from .tomonet_multi import shipped_meta
            _VAL_TH = dict(shipped_meta().get("thresholds") or {})
        except (OSError, ValueError):
            _VAL_TH = {}
    return _VAL_TH


_VAL_TH = None
FILAMENT_MODES = ("filament", "filament_net")              # modes whose picks are filament segments (object = filament)
SURFACE_TYPES = ("MembraneSegment", "TomoHandPick")         # TomoPickSettings.surfaces (mode membrane)
HAND_SURFACES = ("surface", "sphere", "ellipsoid")         # the TomoHandPick models membrane mode samples
TOMOGRAMS = ("raw", "denoised", "wedge_filled")            # TomoPickSettings.tomogram
CUTOFFS = ("auto", "erfc", "null")                         # TomoPickSettings.cutoff


def tomogram_copies(project, tomo_job, kind: str):
    """The finished job whose copies of a TomoReconstruct job's tomograms TomoPick reads for `tomogram` = kind:
    denoised = the newest Denoise job (denoise.latest_for), wedge_filled = the newest TomoDewedge job; ValueError when
    there is none or it is not finished."""
    tj = project.job(tomo_job)
    if tj.type != "TomoReconstruct":
        raise ValueError(f"tomogram {kind}: pick from a Reconstruct tomograms job ({tj.name} is {tj.type})")
    if kind == "denoised":
        from .denoise import latest_for
        cj, what = latest_for(project, tj, "tomograms"), "Denoise"
    elif kind == "wedge_filled":
        from .dewedge import latest_for
        cj, what = latest_for(project, tj), "TomoDewedge"
    else:
        raise ValueError(f"tomogram: one of {', '.join(TOMOGRAMS)}")
    if cj is None:
        raise ValueError(f"tomogram {kind}: no {what} job of {tj.name} - run one first")
    if cj.status != "finished":
        raise ValueError(f"tomogram {kind}: {cj.name} is {cj.status} - pick when it has finished")
    return cj


COPY_JOBS = {"Denoise": "denoised", "TomoDewedge": "wedge_filled"}    # tomograms inputs holding copies of a
COPY_MODES = ("template", "blob", "spheres", "filament")               # TomoReconstruct's tomograms; the modes that
                                                                       # read them


def tomogram_source(project, job) -> tuple:
    """(the TomoReconstruct (or tilt-series) job, the copy job or None, its kind or None) of a tomograms input: a
    Denoise job of tomograms / a TomoDewedge job stands for its TomoReconstruct job's tomograms as it denoised / filled
    them (TomoPick tomogram denoised / wedge_filled with that job's copies; TomoHandPick shows them)."""
    j = project.job(job)
    if getattr(j, "type", None) not in COPY_JOBS:   # (settings are checked before the job is used)
        return j, None, None
    src = j.params.get("tomograms")
    if src in (None, "", 0):
        raise ValueError(f"{j.name} denoised micrographs, not tomograms: choose a Reconstruct tomograms job, or a "
                         "Denoise job of one")
    rec = project.job(int(src))
    if rec.type != "TomoReconstruct":
        raise ValueError(f"{j.name}: its tomograms come from {rec.name} ({rec.type}), not a Reconstruct tomograms job")
    return rec, j, COPY_JOBS[j.type]


def copy_job_usable(job) -> None:
    """A Denoise / TomoDewedge job given as tomograms: finished, or queued / running (the queue waits for it); a
    failed or stopped one is refused, as tomogram_copies refuses one for the setting."""
    if job.status not in ("finished", "queued", "running"):
        raise ValueError(f"{job.name} is {job.status}: choose a finished {job.type} job (or one queued or running, "
                         "which the job waits for)")


def tomogram_after_change(project, job, tomogram: str) -> str:
    """The tomogram setting a settings change (scheduler.change_settings) leaves on a TomoPick: a job made on a
    Denoise / TomoDewedge job keeps that job's kind whatever the form sent (the input decides, as at make); else the
    value sent (change_inputs resets it to raw when the job leaves a copy job, and the form - dash.js tomoCopyForm -
    shows and sends raw then)."""
    cid = job.params.get("tomograms_input")
    if cid:
        try:
            kind = COPY_JOBS.get(project.job(int(cid)).type)
        except (KeyError, ValueError):
            kind = None
        if kind:
            return kind
    return tomogram


def default_label(project, job) -> str:
    """The label tomo_pick_job / tomohandpick.handpick_job give a job made without one (mode tag, surface, the copy
    kind's _dn / _dw): change_inputs makes such a label again for the new input; a user's own label stays."""
    p = job.params
    if job.type == "TomoHandPick":
        base = f"of{int(p['candidates']):03d}" if p.get("candidates") not in (None, "", 0) else "hand"
    else:
        from .jobspec import settings_of
        s = settings_of(job, TomoPickSettings)
        base = mode_tag(s)
        if s.surface:
            try:
                base += f"_on{project.job(int(s.surface) if str(s.surface).isdigit() else s.surface).id:03d}"
            except (KeyError, ValueError):
                pass
    return base + ({"denoised": "_dn", "wedge_filled": "_dw"}.get(p.get("tomogram"), "")
                   if p.get("tomogram_job") and p.get("tomogram") != "raw" else "")


def mode_tag(s) -> str:
    return {"template": "tm", "blob": f"blob{s.diameter_a:g}", "spheres": f"sph{s.spacing_a:g}", "star": "relion",
            "annotations": f"ann{s.spacing_a:g}", "learned": "net", "filament": f"fil{s.filament_width_a:g}",
            "membrane": f"mem{s.spacing_a:g}", "filament_net": f"filnet{s.filament_width_a:g}",
            "pretrained": f"pre_{s.pretrained_class}"}[s.mode]


def missing_copies(project, rec, copy_job, exclude_series: str = "") -> list:
    """The series of rec with a tomogram (not left out by exclude_series) that copy_job holds no copy of."""
    from .tomo_io import TiltSeriesSet, series_left_out
    return [ser["name"] for ser in TiltSeriesSet.load(project, rec.id).series
            if ser.get("tomogram") and not series_left_out(ser["name"], exclude_series)
            and not os.path.exists(copy_path(copy_job, ser["name"]))]


def missing_text(kind: str, copy_job, missing: list) -> str:
    return (f"tomogram {kind}: {copy_job.name} has no copy of {', '.join(missing[:8])}"
            + (f" and {len(missing) - 8} more" if len(missing) > 8 else "")
            + " (leave them out with exclude_series, or run it on every tomogram)")


def copy_path(copy_job, name: str) -> str:
    """A series' tomogram in a Denoise / TomoDewedge job (data/NNN/Tomograms/<series>.mrc)."""
    return os.path.join(copy_job.data_path, "Tomograms", name + ".mrc")


def cutoff_rule(project, s, tomo_job) -> str:
    """The template cut-off a TomoPick job uses with an empty threshold: erfc, null or auto (TomoPickSettings.cutoff).
    auto = null on a denoised / wedge-filled tomogram or a sirt_like reconstruction; on other raw tomograms "auto",
    which _template_series resolves per series: null where the threshold would be the erfc cut-off (the cascade,
    tm_statistics), the candidate-noise threshold of an exhaustive search otherwise (null_wanted). Jobs made before
    settings version 3 had erfc on raw tomograms: TomoPickSettings.migrate keeps it."""
    if s.cutoff in ("erfc", "null"):
        return s.cutoff
    if s.tomogram != "raw":
        return "null"
    try:
        tj = project.job(tomo_job)
    except (KeyError, ValueError):
        return "auto"
    return "null" if tj.type == "TomoReconstruct" and tj.params.get("weighting") == "sirt_like" else "auto"


def null_wanted(rule: str, s, tm_st: dict) -> bool:
    """Whether a series' template search is followed by the null search (cutoff_rule's rule, the real search's
    statistics): null, or auto where the cut-off would otherwise be the erfc one - the cascade as it ran (tm_st
    "search": a cascade that fell back to the exhaustive search keeps the candidate-noise threshold) or tm_statistics.
    RELION 5 HIV tutorial, raw 10 Å tomograms: against the exhaustive search's candidate-noise threshold the null
    cut-off lost F1 on 3 of 5 tomograms (up to 0.028 at 10°)."""
    if s.threshold is not None or "sigma" not in tm_st:
        return False
    return rule == "null" or (rule == "auto" and (s.tm_statistics or tm_st.get("search") == "cascade"))


from .pickjobs import PICK_JOB_TYPES  # noqa: E402,F401  (every consumer of a TomoPick job takes them all: tests/test_pick_job_types.py)
EXTRA_DTYPES = dict(model=np.int32, model_kind=np.int8, review=np.int8)    # TomoHandPick's columns beside PICK_COLUMNS


def tomo_pick_job(project, tomograms, s: TomoPickSettings, label: str = ""):
    import dataclasses
    from .tomojobs import ensure_types
    ensure_types()
    s = dataclasses.replace(s)                       # (its own copy: the values it derives are not the caller's)
    j, given, kind = tomogram_source(project, tomograms)
    if given is not None:                            # a Denoise / TomoDewedge job as the input: its copies, whatever
        s.tomogram = kind                            # tomogram said (a value left from another input)
        copy_job_usable(given)
    if s.mode not in MODES:
        raise ValueError(f"mode: one of {', '.join(MODES)}")
    if s.mode == "template" and not s.reference:
        raise ValueError("template matching needs a reference map")
    if s.search not in SEARCHES:
        raise ValueError(f"search: one of {', '.join(SEARCHES)}")
    if s.mode == "blob" and s.diameter_a <= 0:
        raise ValueError("blob picking needs the particle diameter")
    if s.mode in ("star", "annotations") and not s.star:
        raise ValueError(f"mode {s.mode} needs the RELION file (star)")
    if s.mode == "filament" and s.filament_width_a <= 0:
        raise ValueError("filament picking needs the filament's width (filament_width_a)")
    if s.mode == "filament":
        from .tomo_filament import LOW_Z, seed_z_for, sheet_test_for
        try:
            sheet_test_for(s.filament_sheet_test, bool(s.filament_bundles))
        except ValueError:
            raise ValueError(f"filament_sheet_test {s.filament_sheet_test!r}: auto, full, plane or off") from None
        try:
            seed_z_for(s.filament_seed_z, bool(s.filament_bundles))
        except ValueError:
            raise ValueError(f"filament_seed_z {s.filament_seed_z}: 0 (the default) or at least {LOW_Z:g}, the z "
                             "at which a trace stops") from None
    if s.tomogram not in TOMOGRAMS:
        raise ValueError(f"tomogram: one of {', '.join(TOMOGRAMS)}")
    if s.cutoff not in CUTOFFS:
        raise ValueError(f"cutoff: one of {', '.join(CUTOFFS)}")
    extra = {}
    copy = None
    if s.tomogram != "raw":
        if s.mode not in COPY_MODES and given is not None:
            raise ValueError(f"TomoPick mode {s.mode} reads the reconstructed tomograms; choose the TomoReconstruct "
                             f"{j.name} as the tomograms input (not {given.name}: template, blob, spheres and "
                             "filament picking read its copies)")
        if s.mode not in COPY_MODES:
            raise ValueError(f"tomogram {s.tomogram}: template, blob, spheres and filament picking only (learned and "
                             "pretrained picking, membranes and RELION picks read the reconstructed tomograms)")
        if given is not None:                        # that job's copies; one still running: the queue waits for it
            copy = given
        else:
            copy = tomogram_copies(project, j, s.tomogram)
        if copy.status == "finished" or given is None:
            missing = missing_copies(project, j, copy, s.exclude_series)
            if missing:
                raise ValueError(missing_text(s.tomogram, copy, missing))
        extra["tomogram_job"] = copy.id
        if given is not None:                        # the input as chosen (jobspec.input_refs: a rerun, Copy and
            extra["tomograms_input"] = given.id      # the form take this job again, not the newest copy job)
    net_ins: list = []
    if s.mode == "filament_net":                     # (sets the width from the label jobs: the job's name has it)
        _filament_net_inputs(project, s, net_ins)
    tag = mode_tag(s)                                # (default_label: the same, for change_inputs)
    ins = [j] + net_ins
    if s.mode == "membrane":
        ins.append(_surfaces_job(project, s))
    if s.mode == "learned":
        if s.diameter_a <= 0:
            raise ValueError("learned picking needs the particle diameter")
        if not (s.positives or s.network):
            raise ValueError("learned picking needs positives (a job holding picks, or a RELION particles.star) or "
                             "the network of an earlier learned TomoPick job")
        if s.loss not in ("focal", "mse") or s.threshold_rule not in ("heldout", "fdr"):
            raise ValueError("loss: focal or mse; threshold_rule: heldout or fdr")
        for ref, what in ((s.positives, "positives"), (s.negatives, "negatives"), (s.network, "network"),
                          (s.membranes, "membranes")):
            if str(ref).isdigit():
                rj = project.job(int(ref))
                if what == "negatives" and rj.type != "TomoHandPick":
                    raise ValueError(f"negatives: {rj.name} is not a TomoHandPick job")
                if what == "network" and (rj.type != "TomoPick" or rj.params.get("mode") != "learned"):
                    raise ValueError(f"network: {rj.name} is not a learned TomoPick job")
                if what == "membranes" and (rj.type != "TomoPick" or rj.params.get("mode") not in ("spheres", "annotations")):
                    raise ValueError(f"membranes: {rj.name} is not a spheres TomoPick job")
                if rj.id not in [x.id for x in ins]:
                    ins.append(rj)
    if s.mode == "pretrained":
        _pretrained_checks(project, s, ins)
    if s.surface:
        if s.mode != "template":
            raise ValueError("surface: template matching only")
        sj = project.job(int(s.surface) if str(s.surface).isdigit() else s.surface)
        if sj.type != "TomoPick" or sj.params.get("mode") not in ("spheres", "annotations"):
            raise ValueError(f"surface: {sj.name} is not a spheres TomoPick job")
        if s.surface_max_a <= s.surface_min_a:
            raise ValueError("surface_max_a must be above surface_min_a")
        ins.append(sj)
        tag += f"_on{sj.id:03d}"
    if copy is not None:
        ins.append(copy)
        tag += {"denoised": "_dn", "wedge_filled": "_dw"}[s.tomogram]
    return project.new_job("TomoPick", dict(params_of(s), tomograms=j.id, **extra), ins, label or tag)


def _pretrained_checks(project, s: TomoPickSettings, ins: list):
    """mode pretrained: the class, the diameter the generic heatmap needs, positives (fine-tune here) or network (an
    earlier pretrained job fine-tuned on positives), the threshold rule, the input settings the network does not
    use; the referenced jobs added to the job's inputs."""
    from .tomonet_multi import CHANNELS, GENERIC
    if s.pretrained_class not in CHANNELS:
        raise ValueError(f"pretrained_class: one of {', '.join(CHANNELS)}")
    if s.pretrained_class == GENERIC and s.diameter_a <= 0:
        raise ValueError("pretrained picking with the generic class needs the particle diameter (diameter_a)")
    if str(s.positives).strip() and str(s.network).strip():
        raise ValueError("pretrained: positives (fine-tune here) or network (an earlier job's fine-tuned network), "
                         "not both")
    tuned = bool(str(s.positives).strip() or str(s.network).strip())
    if s.pretrained_threshold not in PRETRAINED_THRESHOLDS:
        raise ValueError(f"pretrained_threshold: one of {', '.join(PRETRAINED_THRESHOLDS)}")
    if s.pretrained_threshold == "heldout" and not tuned:
        raise ValueError("pretrained_threshold heldout needs positives (picks held back from fine-tuning) or a "
                         "fine-tuned network: without them use auto, validation or fdr, or give a threshold")
    if s.pretrained_threshold == "validation" and tuned:
        raise ValueError("pretrained_threshold validation: the shipped network's thresholds do not hold for a "
                         "fine-tuned one; use auto (heldout), heldout or fdr")
    if s.pretrained_threshold == "validation" and s.pretrained_class not in validation_thresholds():
        raise ValueError(f"pretrained_threshold validation: no validation threshold for {s.pretrained_class} "
                         "(no validation tomograms label it); use auto (fdr) or fdr")
    d = TomoPickSettings()
    if not str(s.positives).strip():                 # (nothing is trained: the training settings do nothing)
        idle = [k for k in ("finetune_steps", "train_series", "expected_factor")
                if (list(getattr(s, k)) != list(getattr(d, k)) if k == "train_series" else getattr(s, k) != getattr(d, k))]
        if idle:
            raise ValueError(f"pretrained without positives trains nothing: {', '.join(idle)} would do nothing; set "
                             "them back to their defaults")
    unused = [k for k in PRETRAINED_UNUSED if getattr(s, k) != getattr(d, k)]
    if unused:
        raise ValueError(f"pretrained does not use {', '.join(unused)} (the network reads the tomogram at its own "
                         "10 Å voxel and band); set them back to their defaults")
    for ref, what in ((s.positives, "positives"), (s.network, "network")):
        if not str(ref).isdigit():
            continue
        rj = project.job(int(ref))
        if what == "network":
            if rj.type != "TomoPick" or rj.params.get("mode") != "pretrained" or not str(rj.params.get("positives") or "").strip():
                raise ValueError(f"network: {rj.name} is not a pretrained TomoPick job fine-tuned on positives")
            if rj.params.get("pretrained_class", GENERIC) != s.pretrained_class:
                raise ValueError(f"network: {rj.name} was fine-tuned for pretrained_class "
                                 f"{rj.params.get('pretrained_class', GENERIC)}, not {s.pretrained_class}")
        if rj.id not in [x.id for x in ins]:
            ins.append(rj)


FILNET_UNUSED = ("filament_sheet_test", "filament_seed_z", "filament_bundles", "null_tomogram", "membranes")
                                    # classical-tracer settings a filament_net job refuses when not at their defaults


def _filament_net_inputs(project, s: TomoPickSettings, ins: list):
    """filament_net: the label jobs (positives: jobs holding filaments; negatives: TomoHandPick jobs; left out: job
    numbers) or an earlier filament_net job's network checked, and added to the job's inputs."""
    from . import tomo_filnet as tfn
    if not (str(s.positives).strip() or str(s.network).strip()):
        raise ValueError("filament_net needs trusted filaments (positives: a filament TomoPick, a TomoHandPick with "
                         "filaments, or a refinement of filament segments) or the network of an earlier filament_net "
                         "TomoPick job")
    if str(s.network).strip() and str(s.positives).strip():
        raise ValueError("filament_net: positives (train here) or network (an earlier job's network), not both")
    if s.threshold_rule not in ("heldout", "fdr"):
        raise ValueError("threshold_rule: heldout or fdr")
    d = TomoPickSettings()
    unused = [k for k in FILNET_UNUSED if getattr(s, k) != getattr(d, k)]
    if unused:
        raise ValueError(f"filament_net does not use {', '.join(unused)} (the classical tracer's settings: the network "
                         "has learnt what a filament is); set them back to their defaults")
    jobs = []
    for r in tfn.refs(s.positives):
        j = project.job(int(r) if r.isdigit() else r)
        why = tfn.filament_refusal(project, j.id)
        if why:
            raise ValueError(f"positives: {why}")
        jobs.append(j)
    for r in tfn.refs(s.negatives):
        j = project.job(int(r) if r.isdigit() else r)
        if j.type != "TomoHandPick":
            raise ValueError(f"negatives: {j.name} is not a TomoHandPick job")
        jobs.append(j)
    if str(s.network).strip():
        j = project.job(int(s.network) if str(s.network).isdigit() else s.network)
        if j.type != "TomoPick" or j.params.get("mode") != "filament_net":
            raise ValueError(f"network: {j.name} is not a filament_net TomoPick job")
        jobs.append(j)
        nw = float(j.params.get("filament_width_a") or 0)
        if s.filament_width_a > 0 and nw > 0 and abs(s.filament_width_a - nw) > 0.01 * nw:
            raise ValueError(f"network: {j.name} was trained for {nw:g} Å filaments, not {s.filament_width_a:g} "
                             "(filament_width_a): leave it 0 or train a network for this width")
    if str(s.network).strip() and s.filament_width_a <= 0:               # the job's width (its name, its params)
        s.filament_width_a = float(jobs[-1].params.get("filament_width_a") or 0)
    if not str(s.network).strip() and s.filament_width_a <= 0:
        s.filament_width_a = tfn.width_of(project, s.positives)
        if s.filament_width_a <= 0:
            raise ValueError("filament_net needs the filament's width (filament_width_a): the positives come from no "
                             "filament TomoPick job that has one")
    lo = str(s.filament_left_out or "auto").strip().lower()
    if lo not in ("auto", "none", "off", "0", ""):
        for r in tfn.refs(s.filament_left_out):
            j = project.job(int(r) if r.isdigit() else r)
            why = tfn.filament_refusal(project, j.id)
            if why:
                raise ValueError(f"filament_left_out: {why}")
            jobs.append(j)
    for j in jobs:
        if j.id not in [x.id for x in ins]:
            ins.append(j)


def membrane_labels(text) -> list:
    """The label ids of `membrane_labels` ("3, 7"; empty: [] = all)."""
    out = []
    for x in str(text or "").replace(";", ",").split(","):
        x = x.strip()
        if not x:
            continue
        if not x.isdigit() or int(x) < 1:
            raise ValueError(f"membrane_labels: label ids (whole numbers from 1) separated by commas, not {x!r}")
        out.append(int(x))
    return out


def _surfaces_job(project, s: TomoPickSettings):
    """The checked `surfaces` job of a membrane pick (a ValueError naming what is accepted)."""
    if not str(s.surfaces).strip():
        raise ValueError("membrane picking needs surfaces: a MembraneSegment or a TomoHandPick job (its number)")
    if s.membrane_side not in ("out", "in", "both"):
        raise ValueError(f"membrane_side: out, in or both, not {s.membrane_side!r}")
    if not s.spacing_a > 0:
        raise ValueError("membrane picking needs spacing_a above 0")
    membrane_labels(s.membrane_labels)
    ref = str(s.surfaces).strip()
    sj = project.job(int(ref) if ref.isdigit() else ref)
    if sj.type not in SURFACE_TYPES:
        raise ValueError(f"surfaces: a {' or a '.join(SURFACE_TYPES)} job, not {sj.name} ({sj.type})")
    if s.membrane_labels and sj.type != "MembraneSegment":
        raise ValueError("membrane_labels: label ids of a MembraneSegment job (a TomoHandPick's models are all used)")
    return sj


def _membrane_surfaces(project, sj, infos: dict, s: TomoPickSettings, log) -> dict:
    """{series name: callable(rng) -> samples dict(X, normals, label, side, labels, open, counts)} of a membrane pick:
    a MembraneSegment job's label maps on the tomograms' frames, or a TomoHandPick's surface / sphere / ellipsoid
    models (kept ones)."""
    from . import tomogeom as tg
    from .membranes import _paths, _read, label_z_offset
    from .placeseg import frame
    out = {}
    if sj.type == "MembraneSegment":
        want = membrane_labels(s.membrane_labels)
        for name, U in infos.items():
            p = _paths(sj, name)["labels"]
            if not os.path.exists(p):
                continue

            def f(rng, p=p, U=dict(U, name=name), z0=label_z_offset(project, sj, name)):
                v, apix, _ = _read(p)
                lab = np.rint(v).astype(np.int32)
                del v
                return tg.label_surface_samples(lab, apix, frame(lab.shape, apix, U, z0, "centred"), want, s.membrane_side,
                                                s.membrane_offset_a, s.spacing_a, rng)
            out[name] = f
        return out
    from . import tomohandpick as thp
    st = thp.load_state(sj)
    by_ts: dict = {}
    for m in sorted(st["models"], key=lambda m: m["id"]):
        if m["kind"] in HAND_SURFACES and m["ts"] in infos and \
                thp.model_review(m, thp.series_threshold(st, m["ts"]))[0]:
            by_ts.setdefault(m["ts"], []).append(m)
    for name, ms in by_ts.items():
        def f(rng, ms=ms):
            parts, used, counts = [], [], {}
            for m in ms:
                try:
                    V, T, N = hand_mesh(m)
                except ValueError as e:                    # (GeometryError: a model the page could not fit either)
                    log(f"[membrane] model {m['id']} ({m['kind']}) in {m['ts']}: {e}; left out")
                    continue
                smp = tg.side_samples(V, T, N, s.membrane_side, s.membrane_offset_a, s.spacing_a, rng)
                smp["label"] = np.full(len(smp["X"]), m["id"], np.int32)
                parts.append(smp)
                used.append(int(m["id"]))
                counts[int(m["id"])] = int(len(smp["X"]))
            res = {k: np.concatenate([p[k] for p in parts]) if parts else np.zeros((0, 3) if k in ("X", "normals")
                                                                                     else 0)
                   for k in ("X", "normals", "label", "side")}
            res.update(labels=used, open=[], counts=counts)
            return res
        out[name] = f
    return out


def hand_mesh(m: dict) -> tuple:
    """(vertices, triangles, unit normals) of a TomoHandPick surface / sphere / ellipsoid model: normals outward for
    spheres and ellipsoids, towards the side clicked for a surface."""
    from . import tomogeom as tg
    p = m.get("params") or {}
    if m["kind"] == "sphere":
        r = float(p["radius"])
        return tg.ellipsoid_mesh(dict(centre=p["centre"], radii=[r, r, r], axes=np.eye(3)))
    if m["kind"] == "ellipsoid":
        return tg.ellipsoid_mesh(dict(centre=p["centre"], radii=p["radii"], axes=p["axes"]))
    V, T = tg.contour_mesh(m["contours"])
    return V, T, tg.orient_normals(V, T, m.get("side"))


def _membrane_series(name: str, sampler, s: TomoPickSettings, rng, inside, half_start: list | None = None) -> tuple:
    """One tomogram's membrane picks: (picks columns, info dict(labels, open, per_label, too_close, outside)).
    half_start: the job's half-set sizes so far (filament_halves start)."""
    from scipy.spatial import cKDTree
    from .tomo_filament import filament_halves
    from .tomogeom import oriented_poses
    smp = sampler(rng)
    X, N, lab = smp["X"], smp["normals"], smp["label"]
    n0 = len(X)
    k = inside(X) if (inside is not None and n0) else np.ones(n0, bool)
    X, N, lab = X[k], N[k], lab[k]
    near = 0
    if s.min_distance_a > 0 and len(X) > 1:             # across surfaces: the earlier label's sample stays
        tree = cKDTree(X)
        gone = np.zeros(len(X), bool)
        keep = np.zeros(len(X), bool)
        for i in range(len(X)):
            if gone[i]:
                continue
            keep[i] = True
            gone[tree.query_ball_point(X[i], s.min_distance_a * (1 - 1e-9))] = True
        near = int((~keep).sum())
        X, N, lab = X[keep], N[keep], lab[keep]
    n = len(X)
    sub = oriented_poses(N, rng.uniform(0, 360, n)) if n else np.zeros((0, 3), np.float32)
    half = filament_halves(X, lab, link_a=s.spacing_a, start=half_start) if n else np.zeros(0, np.int8)
    cols = picks_table(name, X, np.ones(n), sub, np.tile([0.0, 90.0, 0.0], (n, 1)), np.tile([90.0, 0.0], (n, 1)),
                       lab, half, salt="membrane")
    ids, cnt = np.unique(lab, return_counts=True)
    got = dict(zip(ids.tolist(), cnt.tolist()))
    per = [dict(series=name, label=int(i), picks=int(got.get(int(i), 0)), open=int(i) in smp["open"])
           for i in smp["labels"]]
    return cols, dict(labels=len(smp["labels"]), open=len(smp["open"]), per_label=per, too_close=near,
                      outside=int(n0 - int(k.sum())), samples=n0)


def _surface_spheres(project, job) -> dict:
    """{series name: (centres (n, 3) Å, radii (n,) Å)} of the kept spheres of a spheres / annotations TomoPick job."""
    from .tomo_io import TiltSeriesSet
    j = project.job(int(job) if str(job).isdigit() else job)
    if j.type != "TomoPick" or j.params.get("mode") not in ("spheres", "annotations"):
        raise ValueError(f"surface: {j.name} is not a spheres TomoPick job")
    names = [ser["name"] for ser in TiltSeriesSet.load(project, j.id).series]
    out = {}
    for t, c in load_spheres(project, j.id).items():
        k = np.asarray(c["keep"], bool)
        out[names[t]] = (np.c_[c["x_a"], c["y_a"], c["z_a"]][k].astype(np.float64),
                         np.asarray(c["radius_a"], np.float64)[k])
    return out


def threshold_picks(cols: dict, threshold: float | None, k: float = 4.0) -> float:
    """Set cols["keep"] from the threshold (auto if None); returns the threshold used."""
    th = auto_threshold(cols["score"], k) if threshold is None else float(threshold)
    cols["keep"] = np.asarray(cols["score"]) >= th
    return th


def _extent(ser) -> tuple | None:
    """Half extents (x, y, z) Å and centre height of a series' tomogram (ours, else RELION's size), or None."""
    t = ser.get("tomogram")
    if t:
        nz, ny, nx = t["shape"]
        return (0.5 * nx * t["apix"], 0.5 * ny * t["apix"], 0.5 * nz * t["apix"]), float(t.get("z_offset_a") or 0)
    sz = ser.get("relion_tomo_size_px")
    px = ser.get("mic_apix") or ser.get("apix")
    if sz and px:
        return (0.5 * sz[0] * px, 0.5 * sz[1] * px, 0.5 * sz[2] * px), 0.0
    return None


def _inside(ext, margin_a: float):
    """Predicate: points (n, 3) Å inside the tomogram (half extents, centre height) less a margin."""
    (hx, hy, hz), z0 = ext

    def f(X):
        X = np.asarray(X)
        return (np.abs(X[:, 0]) <= hx - margin_a) & (np.abs(X[:, 1]) <= hy - margin_a) & \
               (np.abs(X[:, 2] - z0) <= hz - margin_a)
    return f


def _transfer(src, ts, s: TomoPickSettings):
    if not (s.wedge or s.ctf):
        return None
    t = TiltTransfer.of(src, ts, s.ctf)
    if not s.wedge:                                  # CTF only: every direction filled (wide planes)
        t.step_deg = 180.0
    return t


def _wsl(p: str) -> str:
    from .moviejobs import _wsl as w
    return w(p) if p else p


TEMPLATE_PICK_APIX = 12.8                 # template mode's matching voxel when pick_apix is 0 (Å; TomoPickSettings)


def _pick_inputs(project, src, ts: int, s: TomoPickSettings, dev, copy=None):
    """(tomogram on dev at the matching voxel size, TiltTransfer or None, low-pass Å) of one series (copy: the
    Denoise / TomoDewedge job whose copy of it is picked in: TomoPickSettings.tomogram)."""
    tomo = load_tomogram(project, src, ts, dev, copy)
    pa = s.pick_apix or (s.shell_width_a / 6 if s.mode == "spheres" else
                         s.filament_width_a / 6 if s.mode == "filament" else
                         TEMPLATE_PICK_APIX if s.mode == "template" else 0.0)
    if pa > float(np.mean(tomo.apix)):
        tomo = rebin(tomo, pa)
    a = float(np.mean(tomo.apix))
    lp = s.lowpass_a or (max(2.5 * a, 0.66 * s.shell_width_a) if s.mode == "spheres" else 2.5 * a)
    if s.null_tomogram and s.mode in ("template", "filament"):   # the control: no particle left, the same spectrum
        tomo.data = phase_random(tomo.data, seed=s.seed + 1000 + ts).to(tomo.data.device, tomo.data.dtype)
    return tomo, _transfer(src, ts, s), lp


SPHERE_CANDIDATE_K = 1.0                  # sphere_refine: shell candidates above median + this x robust spread are fitted
                                          # (HIV dev series: 2.0 missed an edge VLP of TS_03, 1.0 none; ~100 a tomogram)
SPHERE_MAX_FITTED = 200                   # ... at most this many per tomogram (best shell scores first)


def _refined_spheres(project, src, ts: int, s: TomoPickSettings, copy, dev, C: np.ndarray, rad: np.ndarray,
                     sc: np.ndarray, log) -> dict:
    """sphere_refine: the shell candidates above SPHERE_CANDIDATE_K fitted on the tomogram (binned to no coarser
    than shell width / 12) and judged by completeness (tomo_spheres.refine)."""
    from . import tomo_spheres
    sc = np.asarray(sc, np.float64)
    order = np.argsort(-sc, kind="stable")
    cut = auto_threshold(sc, SPHERE_CANDIDATE_K) if len(sc) else np.inf
    order = order[sc[order] >= cut][:SPHERE_MAX_FITTED]
    full = load_tomogram(project, src, ts, "cpu", copy)
    if s.shell_width_a / 12 > float(np.mean(full.apix)):
        full = rebin(full, s.shell_width_a / 12)
    if gpu.is_gpu(dev) and len(order):               # (the band-pass holds ~6 volume-sized buffers: on the host when
        if 6 * 4 * full.data.numel() < 0.8 * gpu_free(dev):   # the GPU has not that much free)
            full.data = full.data.to(dev)
    try:
        beams = TiltTransfer.of(src, ts, False).normals
    except (KeyError, ValueError, IndexError):                 # (no tilt geometry: every direction used)
        beams = None
    t0 = time.time()
    out = tomo_spheres.refine(full, beams, C[order], np.asarray(rad)[order], s.shell_width_a, s.invert,
                              s.radius_min_a, s.radius_max_a)
    out["shell"] = order[out["shell"]] if len(out["shell"]) else out["shell"]
    del full
    log(f"[tomo pick] {src.series[ts]['name']}: {len(order)} shell candidates fitted at "
        f"{max(s.shell_width_a / 12, 0.0):.3g} Å or finer, {len(out['score'])} distinct spheres "
        f"({time.time() - t0:.1f} s)")
    return out


HAND_TOP = 100                            # hand_compare: the best sites of each search compared
HAND_T = 3.0                              # ... the paired t at which the hand is called (set on the TomoAlign
                                          # bench: development numbers, no held-out set)
HAND_MIN_DIFF = 1e-3                      # ... and no call when |mean d| < this x the top scores: a reference with a
                                          # mirror plane searches the same as its mirror, up to rounding (smallest bench
                                          # call 0.026 x, smallest bench |mean d| 0.0098 x)


def mirror_reference(ref: np.ndarray, axis: int = 0) -> np.ndarray:
    """The reference's mirror image across the plane through its centre (b // 2, as rotate()) normal to `axis` (0 z,
    2 x). A plain array flip mirrors about (b - 1) / 2: for an even box the mirror then sits a voxel off the centre,
    and its rotations lose more at the box edge - on planted particles of a reference with a mirror plane that read as
    the hand (t -1.9 to -3.2, a false call at -3.2); centred, |t| <= 1.3."""
    ref = np.asarray(ref)
    return np.ascontiguousarray(np.roll(np.flip(ref, axis), 1 - ref.shape[axis] % 2, axis))


def hand_compare(Xr: np.ndarray, sr: np.ndarray, Xm: np.ndarray, sm: np.ndarray, radius: float,
                 k: int = HAND_TOP) -> dict:
    """The hand of a tomogram from template matching with a reference (picks Xr (n, 3), scores sr) and with its mirror
    (Xm, sm): at the k best sites of each (one site where two lie within radius), each search's best score within
    radius (its lowest candidate's score where it has none); d = mirror - reference per site. verdict mirror (the
    tomogram is the mirror image: mean d / its standard error >= HAND_T), reference (<= -HAND_T) or unclear (also
    under 10 finite picks in either search, or a mean difference below HAND_MIN_DIFF of the top scores)."""
    from scipy.spatial import cKDTree
    Xr, Xm = np.asarray(Xr, float).reshape(-1, 3), np.asarray(Xm, float).reshape(-1, 3)
    sr, sm = np.asarray(sr, float), np.asarray(sm, float)
    kr, km = np.isfinite(sr) & np.isfinite(Xr).all(1), np.isfinite(sm) & np.isfinite(Xm).all(1)
    Xr, sr, Xm, sm = Xr[kr], sr[kr], Xm[km], sm[km]
    out = dict(verdict="unclear", sites=0)
    if len(sr) < 10 or len(sm) < 10:
        return out
    a, b = Xr[np.argsort(-sr)[:k]], Xm[np.argsort(-sm)[:k]]
    if len(a):
        near = cKDTree(a).query(b, distance_upper_bound=radius)[0]
        b = b[~np.isfinite(near)]
    sites = np.r_[a, b]

    def best(X, s):
        d, i = cKDTree(X).query(sites, k=8, distance_upper_bound=radius)
        ok = np.isfinite(d)
        v = np.where(ok, s[np.minimum(i, len(s) - 1)], -np.inf).max(1)
        return np.where(np.isfinite(v), v, float(s.min()))
    d = best(Xm, sm) - best(Xr, sr)
    n = len(d)
    se = float(d.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
    t = float(d.mean()) / se if se > 0 else 0.0
    scale = max(abs(float(np.sort(sr)[::-1][:k].mean())), abs(float(np.sort(sm)[::-1][:k].mean())), 1e-12)
    small = abs(float(d.mean())) < HAND_MIN_DIFF * scale
    verdict = "unclear" if small else "mirror" if t >= HAND_T else "reference" if t <= -HAND_T else "unclear"
    return dict(verdict=verdict, t=round(t, 2), sites=int(n), mirror_higher=round(float((d > 0).mean()), 3),
                mean_difference=round(float(d.mean()), 5), reference_top=round(float(np.sort(sr)[::-1][:k].mean()), 5),
                mirror_top=round(float(np.sort(sm)[::-1][:k].mean()), 5))


def _template_series(project, src, ts: int, s: TomoPickSettings, tomo: Tomogram, transfer, lp: float, surfaces,
                     log, rule: str = "erfc") -> dict:
    """Template matching of one series: dict(X (n, 3) Å, score, angles (RELION subtomogram), stats). rule null, or
    auto where null_wanted (and no threshold given): stats["cutoff"] from the same search on a phase-randomised copy
    (null_cutoff), the erfc one kept as cutoff_erfc."""
    name = src.series[ts]["name"]
    dev = tomo.data.device
    a = float(np.mean(tomo.apix))
    ref = prepare_reference(_wsl(s.reference), a, lp, s.invert)
    diam = s.diameter_a or 0.9 * ref.shape[0] * a
    surf = None
    if s.surface:
        c_r = (surfaces or {}).get(name)
        if c_r is None:
            raise ValueError(f"{name}: no spheres in surface job {s.surface}")
        surf = surface_field(tomo, c_r[0], c_r[1], s.surface_min_a, s.surface_max_a, s.normal_cone_deg,
                             s.normal_sign)
    t0 = time.time()
    tm_st = {}
    idx, sc, ang, _ = template_mode(tomo, transfer, ref, diam, s.angle_step_deg, s.symmetry,
                                    (s.highpass_a or 2 * diam, lp), s.min_distance_a or 0.8 * diam, s.max_candidates,
                                    log, surface=surf, local_norm=s.local_norm, stats=tm_st,
                                    phase_random_template=s.phase_random_template, tophat=s.tophat,
                                    fp_ratio=s.fp_ratio, seed=s.seed + ts, search=s.search,
                                    sieve_step=s.sieve_step_deg, sieve_apix=s.sieve_apix, site_z=s.site_z)
    if rule in ("null", "auto") and s.threshold is None:
        if "sigma" not in tm_st:
            if rule == "null":
                log(f"[tomo pick] {name}: no score statistics for the null cut-off: the automatic threshold")
        elif null_wanted(rule, s, tm_st):
            t1 = time.time()
            null = Tomogram(phase_random(tomo.data.to(dev), seed=s.seed + 2000 + ts).to(dev), tomo.apix,
                            tomo.z_offset_a)
            nst = {}
            parked = gpu.is_gpu(tomo.data.device)          # (GPU memory for the null search: the raw data waits
            if parked:                                     # on the host, as during its own search)
                tomo.data = tomo.data.cpu()
            try:
                _, nsc, _, _ = template_mode(null, transfer, ref, diam, s.angle_step_deg, s.symmetry,
                                             (s.highpass_a or 2 * diam, lp), s.min_distance_a or 0.8 * diam,
                                             s.max_candidates, None, surface=surf, local_norm=s.local_norm, stats=nst,
                                             phase_random_template=s.phase_random_template, tophat=s.tophat,
                                             fp_ratio=s.fp_ratio, seed=s.seed + ts, search=s.search,
                                             sieve_step=s.sieve_step_deg, sieve_apix=s.sieve_apix, site_z=s.site_z)
            finally:
                if parked:
                    tomo.data = tomo.data.to(dev)
            del null
            if nst.get("search") == "cascade":           # its candidates: maxima of sites above site_z on the sieve
                floor = (s.site_z or 5.0) + NULL_FLOOR_Z
            else:                                        # every maximum, unless max_candidates cut them
                floor = -math.inf if len(nsc) < s.max_candidates else \
                    (float(np.min(nsc)) - nst["mean"]) / max(nst["sigma"], 1e-12)
            cut, info = null_cutoff(nsc, nst["mean"], nst["sigma"], tm_st["mean"], tm_st["sigma"], s.fp_ratio,
                                    float(tm_st["voxels"]) * tm_st["orientations"], floor)
            info["seconds"] = round(time.time() - t1, 1)
            info["cutoff_count"] = float(cut)              # (fp_ratio expected false picks: the rule before null_rule)
            info["fdr"] = {}
            for q in sorted(set(FDR_QS) | {float(getattr(s, "null_fdr_q", 0.05))}):
                c = fdr_cutoff(sc, nsc, nst["mean"], nst["sigma"], tm_st["mean"], tm_st["sigma"], q, info, floor)
                info["fdr"][f"{q:g}"] = None if c is None else round(min(c, float(cut)), 6)
            rule_used = "null"
            if getattr(s, "null_rule", "count") == "fdr":
                c = info["fdr"].get(f"{float(s.null_fdr_q):g}")
                if c is not None and c < cut:              # never fewer picks than the count rule keeps
                    cut, rule_used = float(c), "null_fdr"
            tm_st.update(cutoff_erfc=tm_st.get("cutoff"), cutoff=cut, cutoff_rule=rule_used, null=info)
    if s.hand_check and not s.null_tomogram:         # the same search with the reference's mirror: z reversed, or
        t1 = time.time()                             # x where a surface restricts the template's z axis (its normal)
        _ = None                                     # (the first search's score map, if any, is not kept meanwhile)
        mir = mirror_reference(ref, 2 if surf is not None else 0)
        idx_m, sc_m, _, _ = template_mode(tomo, transfer, mir, diam, s.angle_step_deg,
                                          s.symmetry, (s.highpass_a or 2 * diam, lp), s.min_distance_a or 0.8 * diam,
                                          s.max_candidates, None, surface=surf, local_norm=s.local_norm, stats={},
                                          phase_random_template=s.phase_random_template, tophat=s.tophat,
                                          fp_ratio=s.fp_ratio, seed=s.seed + ts, search=s.search,
                                          sieve_step=s.sieve_step_deg, sieve_apix=s.sieve_apix, site_z=s.site_z)
        hand = hand_compare(tomo.to_angstrom(idx), sc, tomo.to_angstrom(idx_m), sc_m, 0.5 * diam)
        hand["seconds"] = round(time.time() - t1, 1)
        tm_st["hand"] = hand
        log(f"[tomo pick] {name}: hand check: " + (
            "the particles match the reference's mirror image better; the tomogram is probably mirrored"
            if hand["verdict"] == "mirror" else "the particles match the reference better; the hand is right"
            if hand["verdict"] == "reference" else "no clear difference between the reference and its mirror image"))
    spec = None
    if getattr(s, "specificity", False) and not s.null_tomogram:
        spec = _specificity_series(project, src, ts, s, tomo, transfer, lp, idx, sc, tm_st, diam, log)
        tm_st["specificity"] = spec["summary"]
    tm_st["diameter_a"] = float(diam)                   # (the search's diameter, a record: diameter_a 0 = 0.9 x box)
    return dict(X=tomo.to_angstrom(idx), score=sc, angles=ang, stats=tm_st, seconds=time.time() - t0,
                specificity=spec)


def _specificity_series(project, src, ts: int, s: TomoPickSettings, tomo: Tomogram, transfer, lp: float,
                        idx: np.ndarray, sc: np.ndarray, tm_st: dict, diam: float, log) -> dict:
    """tomo_specificity.check at one series' picks: the candidates _keep_series keeps (threshold, edge margin)."""
    ser = src.series[ts]
    ext = _extent(ser)
    cols, _, _ = _keep_series(s, picks_table(ser["name"], tomo.to_angstrom(idx), sc), tm_st,
                              _inside(ext, s.margin_a) if ext else None)
    keep = np.asarray(cols["keep"], bool)
    return specificity_at(project, src, ts, s, tomo, transfer, lp, np.c_[cols["x_a"], cols["y_a"], cols["z_a"]][keep],
                          diam, float(tm_st.get("step_deg") or 0.0), log)


def specificity_at(project, src, ts: int, s: TomoPickSettings, tomo: Tomogram, transfer, lp: float, X: np.ndarray,
                   diam: float, step_deg: float = 0.0, log=print) -> dict:
    """tomo_specificity.check at picks X (n, 3) Å of one series: tomo = the tomogram the search ran on (_pick_inputs),
    the controls made from s.reference at the test band's voxel, the test band in the series' reconstructed tomogram
    (never a denoised / wedge-filled copy: its noise is not independent between bands) binned to test_apix. step_deg
    0: the search's automatic step. Returns check()'s dict with X."""
    from . import tomo_specificity as sp
    from .tomo_tm import crowther_deg
    name = src.series[ts]["name"]
    step = step_deg or s.angle_step_deg or max(1.0, round(crowther_deg(lp, diam), 1))
    raw = load_tomogram(project, src, ts, "cpu")
    a_t = sp.test_apix(float(np.mean(raw.apix)), lp)
    if a_t > float(np.mean(raw.apix)) * 1.01:
        raw = rebin(raw, a_t)
    a_t = float(np.mean(raw.apix))
    ref = prepare_reference(_wsl(s.reference), a_t, 0.0, s.invert)
    decoy = prepare_reference(_wsl(s.specificity_decoy), a_t, 0.0, s.invert) if s.specificity_decoy else None
    maps = sp.controls(ref, s.symmetry, s.seed + ts, None if decoy is None else sp.fit_box(decoy, ref.shape[0]))
    out = sp.check(tomo, raw, maps, a_t, diam, (s.highpass_a or 2 * diam, lp), tomo.to_voxel(X), step,
                   s.sieve_step_deg, (lambda b, a, d: transfer.weight(b, a, d)) if transfer is not None else None,
                   log=lambda m: log(m.replace("[tomo pick] ", f"[tomo pick] {name}: ")))
    out["X"] = np.asarray(X, np.float32).reshape(-1, 3)
    return out


def _keep_series(s, cols: dict, tm_st: dict, inside) -> tuple:
    """A template / blob series' candidates past the edge margin and the threshold: (cols with keep, threshold,
    info = dict(candidates, above (before the margin), picks, threshold, how: erfc | null | auto | blob_split |
    given))."""
    sc0 = np.asarray(cols["score"])
    n0 = len(sc0)
    if inside is not None and s.margin_a > 0 and n0:
        k = inside(np.c_[cols["x_a"], cols["y_a"], cols["z_a"]])
        cols = {c: v[k] for c, v in cols.items()}
    given, how = s.threshold, "given"
    if given is None and s.mode == "template" and "cutoff" in tm_st and \
            (s.tm_statistics or tm_st.get("search") == "cascade" or tm_st.get("cutoff_rule") in ("null", "null_fdr")):
        # pytom-match-pick's erfc cut-off (the cascade's candidates are only its sites: no noise model), or the same
        # rule with the effective trials of a phase-randomised copy (null_cutoff)
        given, how = tm_st["cutoff"], tm_st.get("cutoff_rule", "erfc")
    elif given is None and s.mode == "blob" and getattr(s, "blob_threshold", "noise") == "split" and \
            len(np.asarray(cols["score"])) >= 20:
        given, how = blob_threshold(np.asarray(cols["score"])), "blob_split"
    elif given is None:
        how = "auto"
    th = threshold_picks(cols, given, s.threshold_k)
    return cols, th, dict(candidates=n0, above=int((sc0 >= th).sum()) if np.isfinite(th) else n0,
                          picks=int(np.sum(cols["keep"])), threshold=float(th), how=how)


def picks_text(name: str, info: dict, s, tm_st: dict | None = None) -> str:
    """One series' line, written as soon as it is picked: "TS_041: 13743 candidates, 412 above the cut-off 0.194
    (7.4 sd; ~1 expected false) -> 398 picks after the 100 Å edge margin"."""
    th, how = info["threshold"], info["how"]
    tm_st = tm_st or {}
    if how in ("erfc", "null", "null_fdr"):
        sd = (th - tm_st.get("mean", 0.0)) / tm_st["sigma"] if tm_st.get("sigma") else None
        nl = tm_st.get("null") if how in ("null", "null_fdr") else None
        what = f"the {'null ' if nl else ''}cut-off {th:.4g} (" + (f"{sd:.1f} sd; " if sd is not None else "") + \
            (f"false discovery rate {s.null_fdr_q:g}" if how == "null_fdr" else f"~{s.fp_ratio:g} expected false") + \
            (f"; {nl['n_eff']:.2g} effective trials of {nl['n_trials']:.2g}, from a phase-randomised copy" if nl
             else "") + ")"
    elif how == "auto":
        what = f"the automatic threshold {th:.4g} (median + {s.threshold_k:g} x robust spread)"
    elif how == "blob_split":
        what = f"the automatic threshold {th:.4g} (background / particle split of the scores)"
    else:
        what = f"the threshold {th:.4g}"
    sites = f" (from {tm_st['sites']} sites)" if tm_st.get("sites") else ""
    tail = (f" -> {info['picks']} picks after the {s.margin_a:g} Å edge margin" if s.margin_a > 0
            else f" -> {info['picks']} picks")
    return f"{name}: {info['candidates']} candidates{sites}, {info['above']} above {what}{tail}"


def _filament_series(name: str, tomo: Tomogram, s: TomoPickSettings, first_id: int, ts: int, src, log,
                     half_start: list | None = None) -> tuple:
    """Filaments of one tomogram (tomo_filament): (picks columns, threshold, info: candidates = segments, above,
    picks, threshold, how, filaments traced, filaments_kept, null = the control's filament scores)."""
    from .tomo_filament import auto_threshold, filament_picks, trace_filaments
    try:                                     # the tilts' beam directions: which filaments' heights are in the data
        beams = TiltTransfer.of(src, ts, False).normals
    except Exception:
        beams = None
    fil = trace_filaments(tomo, s.filament_width_a, s.filament_bend_deg, s.filament_min_length_a,
                          "dark" if s.invert else "bright", s.margin_a, tomo.data.device, s.seed + ts,
                          max_elev_deg=s.filament_max_elevation_deg, beams=beams, bundles=s.filament_bundles,
                          z_seed=float(s.filament_seed_z) or None,
                          sheet=None if s.filament_sheet_test in ("", "auto") else s.filament_sheet_test)
    null = fil.stats.get("null_scores") or []
    th = auto_threshold(null, fil.stats.get("null_volume_share", 1.0)) if s.threshold is None else float(s.threshold)
    cols, th, info = filament_picks(name, tomo, fil, s.filament_step_a or 0.5 * s.filament_width_a, first_id, th,
                                    s.seed + ts, half_start=half_start)
    info.update(how="auto" if s.threshold is None else "given", null=len(null), traced=fil.stats)
    return cols, th, info


def filament_text(name: str, info: dict, s) -> str:
    """One series' line: "TS_01: 41 filaments traced (812 segments), 23 above the automatic threshold 5.2 (...) ->
    466 picks"."""
    th = info["threshold"]
    st = info.get("traced") or {}
    what = (f"the automatic threshold {th:.3g} (about one filament of a phase-randomised copy above it; "
            f"{info.get('null', 0)} traced in the copy)" if info["how"] == "auto" else f"the threshold {th:.3g}")
    dropped = ", ".join(f"{st[k]} {t}" for k, t in (("sheets", "on sheets"), ("steep", "too steep"),
                                                      ("no_height", "across the tilt axis"),
                                                      ("side_lobes", "side lobes")) if st.get(k))
    return (f"{name}: {info['filaments']} filaments traced ({info['candidates']} segments"
            + (f"; dropped: {dropped}" if dropped else "") + f"), {info['filaments_kept']} above {what} -> "
            f"{info['picks']} picks")


@logged
@series_live_cleared
def run_tomo_pick(project, job, log=print) -> dict:
    """Picks in every tomogram (tomo_stream.run: one pass, or passes as a Live session's tomograms come; the series an
    earlier run of this job picked are kept, tomo_stream.Carry)."""
    from .tomo_stream import run
    from . import pickthreshold as pth

    def one_pass():
        # the job is the one writer of its tables while it runs (the page only saves the threshold): a change saved
        # while it waited is applied to the series so far first, one saved during the pass after it
        pth.catch_up(project, project.job(job), log)
        out = _pick_pass(project, project.job(job), log)
        if pth.catch_up(project, project.job(job), log):
            out = {k: v for k, v in project.summary_of(project.job(job)).items() if k != "live"}
        return out
    return run(project, job, one_pass, log, input_key="tomograms",
               between=lambda: pth.catch_up(project, project.job(job), log))


def _pick_pass(project, job, log=print) -> dict:
    from .plots_tomo_sta import picks_figure
    from .tomo_io import TiltSeriesSet, image_frame_angles, note_angles
    from .tomo_stream import Carry
    s = settings_of(job, TomoPickSettings)
    src = TiltSeriesSet.load(project, job.params["tomograms"])
    angles = image_frame_angles(project, src, reader=job, log=lambda m: log(f"[{job.name}] {m}"))   # (the template's CTF)
    carry = Carry(project, job, src, log, settings=s) if s.mode not in ("learned", "filament_net", "pretrained") else None
    # (learned, pretrained, filament_net: the network trains on and picks every series in one pass)
    if carry is not None and carry.unchanged:
        return {k: v for k, v in project.summary_of(job).items() if k != "live"}
    kept = {}                                        # series picked before: {ts: (picks, spheres or None, row)}
    per_uid = halves_per_uid(project, job)           # (an older job keeps its behaviour)
    old_named = halves_record(job) if per_uid else {}    # every half given before, by series name (inherit_halves)
    if per_uid and carry is not None and carry.prev is not None and os.path.isdir(os.path.join(job.path, "picks")):
        try:                                         # (and the earlier tables: picks made before the record)
            for k_, c_ in load_picks(project, job, keep_only=False).items():
                if k_ < len(carry.prev.series):
                    d_ = old_named.setdefault(carry.prev.series[k_].get("name"), {})
                    for u_, h_ in zip(c_["uid"], c_["subset"]):
                        if int(h_) > 0:
                            d_.setdefault(int(u_), int(h_))
        except Exception as e:                       # noqa: BLE001 - no earlier picks to keep halves from
            log(f"[{job.name}] earlier picks not read ({type(e).__name__}: {e}): half sets made afresh")
    if carry is not None and carry.done:
        old_p = load_picks(project, job, keep_only=False)
        old_s = load_spheres(project, job)
        for t, k in carry.done.items():
            row = carry.prev.series[k].get("pick_stats")
            if row is None or (k not in old_p and row.get("candidates")):
                carry.todo.append(t)                 # (no record of it: picked again)
                continue
            kept[t] = (old_p.get(k) or picks_table(src.series[t]["name"], np.zeros((0, 3)), np.zeros(0)),
                       old_s.get(k), row)
        carry.done = {t: k for t, k in carry.done.items() if t in kept}
        carry.todo = sorted(set(carry.todo))
        carry.apply(src)
    dev = gpu.default()
    t_all = time.time()
    from .tomo_io import series_left_out
    for ser in src.series:                           # left out by hand: as a series without a tomogram
        if series_left_out(ser["name"], s.exclude_series):
            ser.pop("tomogram", None)
    no_tomo = [ser["name"] for ser in src.series if not ser.get("tomogram") or
               series_left_out(ser["name"], s.exclude_series)] if s.mode not in ("star", "annotations") \
        else [ser["name"] for ser in src.series if series_left_out(ser["name"], s.exclude_series)]
    if no_tomo:                                      # (TomoAlign / TomoReconstruct leave a series they cannot align out)
        if len(no_tomo) == len(src.series):
            raise ValueError("no tomograms to pick in (pick from a TomoReconstruct job)")
        log(f"[{job.name}] {len(no_tomo)} tilt series without a tomogram, left out: {', '.join(no_tomo[:12])}")
    if s.mode in NET_MODES:
        return _skipped_note(_run_learned(project, job, s, src, dev, log), no_tomo, project, job, angles)
    if s.mode == "filament_net":
        from .tomo_filnet import run_filament_net
        return _skipped_note(run_filament_net(project, job, s, src, dev, log), no_tomo, project, job, angles)
    copy = None                                      # tomogram denoised / wedge_filled: the job whose copies are read
    if s.tomogram != "raw" and s.mode in COPY_MODES:
        cid = job.params.get("tomogram_job")
        copy = project.job(int(cid)) if cid else None
        if copy is not None and COPY_JOBS.get(copy.type) != s.tomogram:
            copy = None                              # (tomogram changed in place to the other kind of copy)
        if copy is None:                             # (settings changed in place after make)
            copy = tomogram_copies(project, job.params["tomograms"], s.tomogram)
            project.update_params(job, tomogram_job=copy.id)
            project.add_inputs(job, copy)            # (lineage, dependents, delete_tree)
        missing = [n for n in missing_copies(project, project.job(job.params["tomograms"]), copy, s.exclude_series)
                   if n not in no_tomo]              # (made while that job ran: what it did not make is said here)
        if missing:
            raise ValueError(missing_text(s.tomogram, copy, missing))
        log(f"[{job.name}] picking in the {s.tomogram.replace('_', '-')} tomograms of {copy.name}")
    rule = cutoff_rule(project, s, job.params["tomograms"]) if s.mode == "template" else None
    if rule == "null" and s.threshold is None:
        log(f"[{job.name}] cut-off from a phase-randomised copy of each tomogram (cutoff {s.cutoff}): each search "
            "runs twice")
    elif rule == "auto" and s.threshold is None and (s.search == "cascade" or s.tm_statistics):
        log(f"[{job.name}] cut-off from a phase-randomised copy of each tomogram (cutoff auto; an exhaustive search "
            "keeps its candidate-noise threshold): each search runs twice")
    from .tomo_live import LiveSeries                # each tomogram's picks as it finishes, for the job page (tomoview)
    live = LiveSeries(job, [ser["name"] for ser in src.series], "picks", log)
    live.skip(no_tomo)
    per, tables, spheres_out, first_sphere = [], {}, {}, 0
    for t, (c, sp, row) in kept.items():             # object numbers go on after the kept series' (unique per job)
        if "sphere" in c and len(c["sphere"]):
            first_sphere = max(first_sphere, int(np.max(c["sphere"])) + 1)
    filaments_kept = {}
    star_names, star_info = {}, {}
    imported = read_relion_particles(_wsl(s.star), src, s.apply_offsets, particle_names=star_names,
                                     info=star_info, log=lambda m: log(f"[{job.name}] {m}")) \
        if s.mode == "star" else None
    ann = read_relion_spheres(_wsl(s.star), src, project) if s.mode == "annotations" else None
    surfaces = _surface_spheres(project, s.surface) if (s.mode == "template" and s.surface) else None
    membrane, mem_info = None, []                   # membrane: {series name: its samples}, each series' numbers
    if s.mode == "membrane":
        from .tomohandpick import tomo_info
        sj = _surfaces_job(project, s)
        membrane = _membrane_surfaces(project, sj, tomo_info(project, job.params["tomograms"]), s, log)
        log(f"[{job.name}] particles every {s.spacing_a:g} Å on the {s.membrane_side} side of the surfaces of "
            f"{sj.name}" + (f", {s.membrane_offset_a:g} Å off them" if s.membrane_offset_a else "")
            + (f" (labels {s.membrane_labels})" if s.membrane_labels else "") + f": {len(membrane)} tomogram(s) "
            "with surfaces")
    pre = {}
    from . import progress
    so_far = {}                                      # name -> picks: the run strip's "picks so far"

    def tally(name, n):
        so_far[name] = int(n)
        progress.note(picks=sum(so_far.values()), units=len(so_far),
                      text=f"picks so far: {sum(so_far.values()):,} in {len(so_far)} tomogram"
                           + ("s" if len(so_far) != 1 else ""))
    devs = gpu.job_devices(s.gpus) if s.mode == "template" else [dev]
    if len(devs) > 1:
        # template matching is the slow mode: one tomogram per GPU at a time (multigpu.map_devices), the picks, the
        # threshold, figures and tables below on this thread as before
        from .multigpu import UnitLog, map_devices
        log(f"[{job.name}] template matching on {len(devs)} GPUs, one tomogram each at a time")
        ulog = UnitLog(log, "tomograms")             # each worker's lines name its tilt series

        def work(d, ts):
            live.start(src.series[ts]["name"])
            tomo_d, transfer_d, lp_d = _pick_inputs(project, src, ts, s, d, copy)
            r = _template_series(project, src, ts, s, tomo_d, transfer_d, lp_d, surfaces, ulog, rule)
            del tomo_d
            gpu.empty_cache()
            return r
        from . import progress
        todo = [t for t, ser in enumerate(src.series) if ser["name"] not in no_tomo and t not in kept]
        msteps = progress.Steps(len(todo), "tomograms matched", log=log, tag=f"[{job.name}]", what="tomogram",
                                workers=len(devs))

        def took(ts, r):                             # (this thread) each tomogram's picks as soon as it is matched
            ser = src.series[ts]
            ext = _extent(ser)
            cols = picks_table(ser["name"], r["X"], r["score"], r["angles"])
            cols, th, info = _keep_series(s, cols, r["stats"], _inside(ext, s.margin_a) if ext else None)
            pre[ts] = dict(r, cols=cols, th=th, info=info)
            tally(ser["name"], info["picks"])
            log(f"[{job.name}] {picks_text(ser['name'], info, s, r['stats'])} ({r['seconds']:.0f} s)")
            msteps(len(pre))
            live.done(ser["name"], cols, _series_row(ser["name"], cols, th, r["seconds"], None, r["stats"], info))
        map_devices(devs, todo, work, done=took, label=lambda ts: src.series[ts]["name"], log=ulog, steps=msteps)
    from . import progress
    steps = progress.Steps(len(src.series), "tomograms", log=log, tag=f"[{job.name}]", what="tomogram")
    half_tot = [0.0, 0.0]        # picks by object (membrane, filament): the halves' sizes over the series so far
    for ts, ser in enumerate(src.series):
        steps(ts)
        name = ser["name"]
        if name in no_tomo:
            continue
        if ts in kept:                               # picked before: as it was
            tables[ts], sp, row = kept[ts]
            if "subset" in tables[ts] and "keep" in tables[ts]:      # (its picks count in the job's half balance)
                k_ = np.asarray(tables[ts]["keep"], bool)
                for h_ in (0, 1):
                    half_tot[h_] += float(np.sum(np.asarray(tables[ts]["subset"])[k_] == h_ + 1))
            if sp is not None:
                spheres_out[ts] = sp
            per.append(row)
            live.done(name, tables[ts], row)
            continue
        t0 = time.time()
        done, info = None, None
        live.start(name)
        ext = _extent(ser)
        inside = _inside(ext, s.margin_a) if ext else None
        tomo, score, tm_st = None, None, {}
        if s.mode == "star":
            cols = imported.get(ts) or picks_table(name, np.zeros((0, 3)), np.zeros(0))
            th = threshold_picks(cols, -np.inf if s.threshold is None else s.threshold)
        elif s.mode == "annotations":
            c, r = ann.get(ts, (np.zeros((0, 3)), np.zeros(0)))
            cols = spheres_to_particles(name, c, r + s.radius_offset_a, s.spacing_a, first_sphere, s.seed + ts,
                                        inside if s.margin_a > 0 else None, per_sphere=per_uid)
            spheres_out[ts] = dict(x_a=c[:, 0], y_a=c[:, 1], z_a=c[:, 2], radius_a=r, score=np.ones(len(r)),
                                   keep=np.ones(len(r), bool))
            first_sphere += len(r)
            th = threshold_picks(cols, -np.inf)
        elif s.mode == "membrane":
            sampler = membrane.get(name) or (lambda rng: dict(X=np.zeros((0, 3)), normals=np.zeros((0, 3)),
                                                               label=np.zeros(0, np.int32), side=np.zeros(0, np.int8),
                                                               labels=[], open=[], counts={}))
            cols, minfo = _membrane_series(name, sampler, s, np.random.default_rng([int(s.seed), ts]),
                                           inside if ext else None, half_start=half_tot)
            th = threshold_picks(cols, -np.inf)
            mem_info.append(minfo)
        else:
            done = pre.pop(ts, None) if s.mode == "template" else None
            if done is not None:                                     # matched on another GPU already
                tomo, transfer, lp = None, None, 0.0
            else:
                tomo, transfer, lp = _pick_inputs(project, src, ts, s, dev, copy)
            if s.mode == "template":
                r = done or _template_series(project, src, ts, s, tomo, transfer, lp, surfaces, log, rule)
                if r.get("specificity") is not None:
                    _save_specificity(job, name, r["specificity"])
                cols = picks_table(name, r["X"], r["score"], r["angles"])
                tm_st = r["stats"]
                t0 = min(t0, time.time() - r["seconds"])                # (matched on another GPU: its own time)
            elif s.mode == "blob":
                idx, sc, score = blob_mode(tomo, transfer, s.diameter_a, s.invert, (s.highpass_a or 2 * s.diameter_a, lp),
                                           s.min_distance_a or 0.8 * s.diameter_a, s.max_candidates)
                cols = picks_table(name, tomo.to_angstrom(idx), sc)
            elif s.mode == "filament":
                cols, th, info = _filament_series(name, tomo, s, first_sphere, ts, src, log, half_start=half_tot)
                first_sphere += info["filaments"]
                filaments_kept[ts] = info["filaments_kept"]
            else:                                                    # spheres
                idx, rad, sc, score = shells_mode(tomo, transfer, s.radius_min_a, s.radius_max_a, s.shell_width_a,
                                                  s.invert, (s.highpass_a or 4 * s.radius_max_a, lp),
                                                  max(50, s.max_candidates // 10), log)
                C = tomo.to_angstrom(idx)
                if s.sphere_refine:
                    fitted = _refined_spheres(project, src, ts, s, copy, dev, C, rad, sc, log)
                    C, rad, sc = np.c_[fitted["x_a"], fitted["y_a"], fitted["z_a"]], fitted["radius_a"], fitted["score"]
                    th = s.sphere_completeness if s.threshold is None else float(s.threshold)
                else:
                    th = auto_threshold(sc, s.threshold_k) if s.threshold is None else float(s.threshold)
                keep = np.asarray(sc, np.float64) >= th      # (as reflag compares: the same spheres either way)
                spheres_out[ts] = dict(x_a=C[:, 0], y_a=C[:, 1], z_a=C[:, 2], radius_a=rad, score=sc, keep=keep)
                cols = spheres_to_particles(name, C[keep], rad[keep] + s.radius_offset_a, s.spacing_a, first_sphere,
                                            s.seed + ts, inside, np.asarray(sc)[keep], per_sphere=per_uid)
                first_sphere += int(keep.sum())
            if s.mode not in ("spheres", "filament"):
                if done is not None:                                 # thresholded and reported as it came
                    cols, th, info = done["cols"], done["th"], done["info"]
                else:
                    cols, th, info = _keep_series(s, cols, tm_st, inside)
        moved = 0
        if per_uid and s.mode in ("template", "blob", "star"):
            cols = fill_halves(cols)
        if per_uid:
            cols, moved = inherit_halves(old_named.get(name), cols)
        if moved:
            log(f"[{job.name}] {name}: {moved} picks keep the half set they had")
        tables[ts] = cols
        row = _series_row(name, cols, th, time.time() - t0, spheres_out.get(ts), tm_st, info)
        if s.threshold is None and np.isfinite(th):  # (what "automatic" means for this series after a change: reflag)
            row["auto_threshold"] = round(float(th), 6)
        if s.mode == "filament":
            row.update(filaments=info["filaments_kept"], filament_candidates=info["filaments"])
        if s.mode == "membrane":
            row.update(labels=minfo["labels"], open_labels=minfo["open"])
        n_keep = row["picks"]
        per.append(row)
        ser["pick_stats"] = row
        live.done(name, cols, row)
        if s.mode in ("template", "blob") and done is None:
            tally(name, n_keep)
            log(f"[{job.name}] {picks_text(name, info, s, tm_st)} ({time.time() - t0:.1f} s)")
        elif s.mode == "filament":
            tally(name, n_keep)
            log(f"[{job.name}] {filament_text(name, info, s)} ({time.time() - t0:.1f} s)")
        elif s.mode == "spheres":
            tally(name, n_keep)
            log(f"[{job.name}] {name}: {row['sphere_candidates']} "
                + ("fitted spheres" if s.sphere_refine else "sphere candidates") + f", {row['spheres']} "
                + (f"at least {th:.3g} complete" if s.sphere_refine else
                   f"above the automatic threshold {th:.4g} (median + {s.threshold_k:g} x robust spread)"
                   if s.threshold is None else f"above the threshold {th:.4g}")
                + f" -> {n_keep} picks on their surfaces ({time.time() - t0:.1f} s)")
        elif s.mode == "membrane":
            tally(name, n_keep)
            log(f"[{job.name}] {name}: {n_keep} picks on {minfo['labels']} surface(s)"
                + (f" ({minfo['open']} open: no inside)" if minfo["open"] else "")
                + (f"; {minfo['outside']} samples outside the tomogram" if minfo["outside"] else "")
                + (f"; {minfo['too_close']} closer than {s.min_distance_a:g} Å to another" if minfo["too_close"]
                   else "") + f" ({time.time() - t0:.1f} s)")
        elif done is None:
            tally(name, n_keep)
            log(f"[{job.name}] {name}: {n_keep} picks of {len(cols['x_a'])} candidates ({time.time() - t0:.1f} s)")
        try:
            ft = tomo if tomo is not None else (load_tomogram(project, src, ts, copy=copy) if ser.get("tomogram")
                                                else None)
            if ft is not None:
                picks_figure(job.out(f"picks_{name}.png"), ft, cols, title=f"{job.name} · {name}",
                             spheres=spheres_out.get(ts),
                             scores=(spheres_out[ts]["score"] if s.mode == "spheres" else cols["score"])
                             if s.mode in ("template", "blob", "spheres", "filament") else None,
                             threshold=th if np.isfinite(th) else None)
        except Exception as e:                                       # a figure never fails a job
            log(f"[{job.name}] figure: {e!r}")
        del tomo, score
        if gpu.is_gpu(dev):
            gpu.empty_cache()
    half_cuts = []
    if s.mode in ("membrane", "filament"):       # whole objects could not balance the job's halves: the largest cut
        from . import tomo_filament as tfl
        new = {t: c for t, c in tables.items() if t not in kept}
        old = [0.0, 0.0]
        for t in kept:
            if t in tables and "subset" in tables[t]:
                k_ = np.asarray(tables[t]["keep"], bool)
                for h_ in (0, 1):
                    old[h_] += float(np.sum(np.asarray(tables[t]["subset"])[k_] == h_ + 1))
        half_cuts = tfl.balance_tables(new, s.spacing_a if s.mode == "membrane" else tfl.LINK * s.filament_width_a,
                                       old, {t: src.series[t]["name"] for t in new},
                                       log=lambda m: log(f"[{job.name}] {m}"))
    if carry is not None:
        carry.stamp(src)
    relion_notes = save_picks(project, job, src, tables, spheres_out, filaments=s.mode == "filament",
                              only=None if carry is None or not kept else set(tables) - set(kept))
    if per_uid:
        save_halves_record(job, old_named, tables, {t: src.series[t]["name"] for t in tables})
    traj = None
    if s.mode == "star":
        tf = relion_trajectories_file(_wsl(s.star), s.trajectories)
        if tf:
            traj = import_trajectories(project, job, src, tables, star_names, _wsl(tf), _wsl(s.star), log,
                                       rotations=star_info.get("frame_rotation"))
    live.remove()
    summ = dict(tilt_series=len(per), candidates=int(sum(p["candidates"] for p in per)),
                picks=int(sum(p["picks"] for p in per)), mode=s.mode, series=per[:50],
                picks_per_tomogram={p["name"]: p["picks"] for p in per},
                seconds=round(time.time() - t_all, 1), **({HALVES_KEY: True} if per_uid else {}))
    relion_warn(job, relion_notes, summ, log)
    if half_cuts:
        summ["objects_cut_for_halves"] = half_cuts
    if traj:
        summ["trajectories"] = traj
    if copy is not None:
        summ.update(tomogram=s.tomogram, tomogram_job=copy.name)
    if rule and s.threshold is None:              # auto (raw tomograms): null where any series ran the null search
        summ["cutoff"] = rule if rule != "auto" else \
            ("null" if any((p.get("score_stats") or {}).get("cutoff_rule") in ("null", "null_fdr") for p in per) else "erfc")
    if spheres_out:
        summ["spheres"] = int(sum(p.get("spheres", 0) for p in per))
    if s.mode == "filament":
        summ["filaments"] = int(sum(filaments_kept.values()))
    if no_tomo:                                   # (beside the RELION export's warning: it replaced it)
        summ.setdefault("warnings", []).insert(0, _skipped_warning(no_tomo))
    used = [float((p.get("score_stats") or {}).get("diameter_a") or 0) for p in per]
    if s.mode == "template" and max(used, default=0) > 0:
        summ["template_diameter_a"] = max(used)          # (a record; diameter_a 0: 0.9 x the resampled reference's box)
    hands = [p["hand"]["verdict"] for p in per if p.get("hand")]
    if hands:
        summ["hand"] = {v: hands.count(v) for v in ("reference", "mirror", "unclear") if v in hands}
        if "mirror" in hands:
            summ.setdefault("warnings", []).append(
                f"{hands.count('mirror')} of {len(hands)} tomograms are probably mirrored: their particles match the "
                "reference's mirror image better. Import the tilt series again with the other hand (TomoImport "
                "hand) and repeat the processing from TomoMotionCtf, or flip the hand of the final map.")
    if star_info.get("filaments"):
        summ["filaments"] = int(sum(len(np.unique(np.asarray(t["sphere"])[np.asarray(t["sphere"]) >= 0]))
                                    for t in imported.values()))
        if not star_info.get("subsets"):
            # TomoExtract then sets the halves by object, and cuts an object holding more than
            # SPLIT_OBJECT_SHARE of a series' picks in two: such a filament would lie in both half sets
            summ.setdefault("warnings", []).append(
                "the star file has filaments (rlnHelicalTubeID) but no rlnRandomSubset: the half sets are made by "
                "filament, but a filament holding most of a tilt series' segments is cut between the halves - "
                "import RELION's own half sets when there are few filaments per tilt series")
    if s.mode == "membrane":
        n_open = int(sum(x["open"] for x in mem_info))
        per_label = [r for x in mem_info for r in x["per_label"]]
        summ.update(surfaces=project.job(int(str(s.surfaces).strip()) if str(s.surfaces).strip().isdigit()
                                         else s.surfaces).name,
                    labels_used=int(sum(x["labels"] for x in mem_info)), open_labels=n_open,
                    per_label=per_label[:200], membrane_side=s.membrane_side, spacing_a=s.spacing_a,
                    too_close=int(sum(x["too_close"] for x in mem_info)),
                    outside=int(sum(x["outside"] for x in mem_info)))
        if n_open and s.membrane_side != "both":
            summ.setdefault("warnings", []).append(
                f"{n_open} of the {summ['labels_used']} labels are open sheets (no closed inside): "
                + ("both their faces count as out." if s.membrane_side == "out" else
                   "side in placed nothing on them (use out or both)."))
        if not summ["labels_used"]:
            summ.setdefault("warnings", []).append(f"no surfaces in {summ['surfaces']} for these tomograms"
                                                   + (f" with labels {s.membrane_labels}" if s.membrane_labels else ""))
    if s.null_tomogram and s.mode in ("template", "filament"):
        summ["control"] = "phase-randomised tomograms (null_tomogram): every pick is a false one"
        summ.setdefault("warnings", []).append("A control: the tomograms were phase-randomised before matching, so "
                                               "these picks are false ones - do not extract them.")
    if s.mode == "template" and getattr(s, "specificity", False) and not s.null_tomogram:
        _specificity_summary(job, summ, [p["name"] for p in per if p.get("specificity")])
    note_angles(summ, angles)
    return summ


def _save_specificity(job, name: str, spec: dict):
    """One series' specificity scores (data/jNNN_specificity_<series>.npz): per pick its position (Å) and each
    template's test-band and search-band score."""
    arrs = {"X": np.asarray(spec.get("X", np.zeros((0, 3))), np.float32)}
    for k, v in (spec.get("scores") or {}).items():
        arrs["test_" + k] = np.asarray(v, np.float32)
    for k, v in (spec.get("search") or {}).items():
        arrs["search_" + k] = np.asarray(v, np.float32)
    np.savez(job.out(f"specificity_{name}.npz"), **arrs)


def _specificity_summary(job, summ: dict, names: list):
    """The job's specificity over every pick of the series checked (their saved scores pooled: series kept from an
    earlier pass count too), the tomograms that are not specific, and the warnings (tomo_specificity)."""
    from . import tomo_specificity as sp
    pooled, verdicts, reasons = {}, {}, {}
    for p in summ.get("series") or []:
        v = (p.get("specificity") or {})
        if v:
            verdicts[p["name"]] = v.get("verdict")
            if v.get("reason"):
                reasons[p["name"]] = v["reason"]
    for nm in names:
        f = job.find(f"specificity_{nm}.npz")
        if not f:
            continue
        with np.load(f) as z:
            for k in z.files:
                if k.startswith("test_"):
                    pooled.setdefault(k[5:], []).append(z[k])
    if not verdicts:
        return
    lens = {len(v) for v in pooled.values()}
    over = sp.summarise({k: np.concatenate(v) for k, v in pooled.items()}) if pooled and len(lens) == 1 else \
        dict(picks=0, verdict="not assessed", reason="no scores")
    over["tomograms"] = {k: list(verdicts.values()).count(k) for k in ("specific", "weak", "not specific",
                                                                         "not assessed") if k in verdicts.values()}
    bad = [n for n, v in verdicts.items() if v in ("not specific", "weak")]
    if bad:
        over["not_specific"] = [n for n in bad if verdicts[n] == "not specific"][:50]
        over["weak"] = [n for n in bad if verdicts[n] == "weak"][:50]
    summ["specificity"] = over
    w = summ.setdefault("warnings", [])
    if over["verdict"] in ("not specific", "weak"):
        w.append(sp.warning_text(over))
    elif over["verdict"] == "not assessed":
        why = sorted(set(reasons.values()))
        w.append("Template specificity not assessed: " + (why[0] if why else over.get("reason", "")) + ".")
    elif bad:
        w.append(f"Template specificity: {len(bad)} of {len(verdicts)} tomograms are not (or only weakly) specific "
                 f"to the template ({', '.join(bad[:8])}{' ...' if len(bad) > 8 else ''}), though the picks as a "
                 "whole are.")
    if over.get("mirror_better"):
        m = over["mirror"]
        w.append(f"At the picks the template's mirror image scores higher than the template (lead {m['gap']:.4f}, "
                 f"z {m['z']:.1f}): the tomograms may be mirrored (see the hand check).")
    if not w:
        summ.pop("warnings")


def _skipped_warning(names) -> str:
    return (f"{len(names)} tilt series have no tomogram (not aligned) and were not picked: " + ", ".join(names[:12])
            + (" ..." if len(names) > 12 else ""))


def _skipped_note(summ, names, project, job, angles=None):
    """The learned / filament_net summary (set by their own run) with the series not picked and the astigmatism angles
    turned on reading (tomo_io.note_angles)."""
    if names or angles:
        from .tomo_io import note_angles
        summ = dict(summ, warnings=list(summ.get("warnings") or []) + ([_skipped_warning(names)] if names else []))
        if not summ["warnings"]:
            summ.pop("warnings")
        note_angles(summ, angles)
        project.set_status(job, "finished", summ)
    return summ


def learned_positives(project, ref, src) -> dict:
    """{series name: (n, 3) Å alignment frame} of the positives of a learned pick: the kept picks of a job holding
    picks (TomoPick, TomoRefine3D, TomoReconstructParticle; by series name), or a RELION particles.star (origins
    applied) on the series of `src`."""
    from .tomo_io import TiltSeriesSet
    ref = str(ref).strip()
    if ref.lower().endswith(".star"):
        return {src.series[t]["name"]: np.c_[c["x_a"], c["y_a"], c["z_a"]].astype(np.float64)
                for t, c in read_relion_particles(_wsl(ref), src).items()}
    j = project.job(int(ref) if ref.isdigit() else ref)
    names = [ser["name"] for ser in TiltSeriesSet.load(project, j.id).series]
    return {names[t]: np.c_[c["x_a"], c["y_a"], c["z_a"]].astype(np.float64)
            for t, c in load_picks(project, j.id).items() if len(c["x_a"])}


def learned_negatives(project, ref, src) -> dict:
    """{series name: (n, 3) Å alignment frame} of the candidates a TomoHandPick job rejected by hand (review == -1),
    by series name; empty for no job."""
    from .tomo_io import TiltSeriesSet
    ref = str(ref).strip()
    if not ref:
        return {}
    j = project.job(int(ref) if ref.isdigit() else ref)
    names = [ser["name"] for ser in TiltSeriesSet.load(project, j.id).series]
    out = {}
    for t, c in load_picks(project, j.id, keep_only=False).items():
        if "review" not in c:
            continue
        k = np.asarray(c["review"]) == -1
        if k.any():
            out[names[t]] = np.c_[c["x_a"][k], c["y_a"][k], c["z_a"][k]].astype(np.float64)
    return out


def _membrane_channel(project, s: TomoPickSettings, name: str, tomo: Tomogram, diameter_vox: float):
    """The learned picker's second input on the prepared grid (signed distance to membranes, diameters), or None."""
    from . import tomonet as tn
    ref = str(s.membranes).strip()
    if not ref:
        return None
    dev = tomo.data.device
    if ref.isdigit():
        sph = _surface_spheres(project, ref).get(name)
        if sph is None:
            return torch.full(tomo.shape, 2.0, device=dev)[None]
        C = tomo.to_voxel(sph[0])
        return tn.membrane_distance(tomo.shape, tomo.apix, C, sph[1] / float(np.mean(tomo.apix)), diameter_vox, dev)[None]
    import mrcfile
    p = _wsl(ref)
    if os.path.isdir(p):
        import re                                    # the name as a whole token: TS_1 is not in TS_10_seg.mrc
        tok = re.compile(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])")
        hits = sorted(f for f in glob.glob(os.path.join(p, "*.mrc")) if tok.search(os.path.basename(f)[:-4]))
        hits = [f for f in hits if os.path.basename(f)[:-4] == name] or hits
        if not hits:
            raise ValueError(f"membranes: no segmentation for {name} in {ref}")
        if len(hits) > 1:
            raise ValueError(f"membranes: several segmentations for {name} in {ref} "
                             f"({', '.join(os.path.basename(f) for f in hits[:4])}): keep one, or name it {name}.mrc")
        p = hits[0]
    with mrcfile.open(p, permissive=True) as m:
        seg = np.asarray(m.data, np.float32)
    return tn.segmentation_distance(seg, tomo.shape, diameter_vox, dev)[None]


def _null_input(data):
    """The grid phase_randomise works on: where it is, or a host copy when its spectra (about 6 grids of float32)
    would not fit in 80 % of what the process may use on the GPU (engine.gpu_free); refused when they do not fit in
    host memory either (engine._host_available)."""
    from .tomonet_multi import _free, _host_free
    if gpu.is_gpu(data.device) and 24 * data.numel() <= 0.8 * _free(data.device):
        return data
    if 24 * data.numel() > 0.8 * _host_free():
        raise ValueError("pretrained_threshold fdr: the phase-randomised copy of a tomogram this large does not fit in "
                         "memory; use pretrained_threshold auto or validation, or give a threshold")
    return data.cpu()


def _run_learned(project, job, s: TomoPickSettings, src, dev, log) -> dict:
    """Learned picking (tomonet): train on the positives' tomograms (or load an earlier job's network), heatmap +
    candidates on every tomogram and on a phase-randomised copy of it, thresholds held-out / FDR. Mode pretrained
    (tomonet_multi): the shipped network as it is, fine-tuned on positives, or an earlier pretrained job's fine-tuned
    network; one heatmap (pretrained_class) on the tomogram resampled to the network's 10 Å."""
    from . import tomonet as tn
    from .plots_tomo_sta import picks_figure
    t_all = time.time()
    multi = s.mode == "pretrained"
    val_th = {}
    if multi:
        from . import tomonet_multi as tm
        cls = s.pretrained_class
        diam = float(s.diameter_a) or tm.DIAMETER_A[cls]
        val_th = validation_thresholds()
    else:
        diam = float(s.diameter_a)
    names = [ser["name"] for ser in src.series]
    prep = dict(invert=s.invert, highpass_a=s.highpass_a, lowpass_a=s.lowpass_a, apix=s.pick_apix)

    def prepared(ts):
        if multi:                                   # (read on the host: prepare sizes its own device)
            t = tm.prepare(load_tomogram(project, src, ts), s.invert, dev)
            return t, float(np.mean(t.apix)), None
        t = tn.prepare(load_tomogram(project, src, ts, dev), diam, **prep)
        a = float(np.mean(t.apix))
        return t, a, _membrane_channel(project, s, names[ts], t, diam / a)

    def heat(data, extra):
        return tn.heatmap(net, data, extra, tn.WINDOW)

    info = {}
    held = {}
    if s.network:
        nj = project.job(int(s.network) if str(s.network).isdigit() else s.network)
        path = nj.find("tomonet_multi.pt" if multi else "tomonet.pt")
        if not path:
            raise ValueError(f"network: {nj.name} has no {'tomonet_multi.pt' if multi else 'tomonet.pt'}")
        net, info = (tm if multi else tn).load(path, dev)
        if multi and info.get("picked_class", cls) != cls:     # (make checks the job's setting; this, the file)
            raise ValueError(f"network: {nj.name}'s network was fine-tuned for {info.get('picked_class')}, not {cls}")
        info = {k: v for k, v in info.items() if k in ("train_seconds", "steps", "prior", "parameters", "loss_kind",
                                                       "positives", "negatives", "held_back", "train_series",
                                                       "threshold_heldout", "picked_class", "pretrained")}
        info["network_of"] = nj.id
    elif multi and not str(s.positives).strip():
        net, meta = tm.load(tm.shipped_path(), dev)
        info = dict(pretrained="shipped", picked_class=cls, trained=meta.get("trained"), data=meta.get("data"))
    else:
        if multi:
            net, _ = tm.load(tm.shipped_path(), dev)
        pos = learned_positives(project, s.positives, src)
        train_names = [n for n in (s.train_series or tuple(pos)) if n in pos and n in names]
        if not train_names:
            raise ValueError(f"no positives on the tomograms of this job (positives on {sorted(pos)[:5]})")
        neg = learned_negatives(project, s.negatives, src) if not multi else {}
        vols = []
        for k, n in enumerate(train_names):
            t, a, extra = prepared(names.index(n))
            V = t.to_voxel(pos[n])
            inside = ((V >= 0) & (V <= np.array(t.shape) - 1)).all(1)
            tr, hb = tn.split_held(V[inside], tn.HOLD_BACK, s.seed + k)
            held[n] = hb
            ng = np.zeros((0, 3))
            if n in neg:
                Vn = t.to_voxel(neg[n])
                ng = Vn[((Vn >= 0) & (Vn <= np.array(t.shape) - 1)).all(1)]
            if multi:                               # (the one channel picked from is labelled, on the host)
                vols.append(tm.Volume(data=t.data.half().cpu().numpy(), picks={cls: tr} if cls != tm.GENERIC else {},
                                      classes=(cls,) if cls != tm.GENERIC else (),
                                      generic_extra=np.c_[tr, np.full(len(tr), diam)] if cls == tm.GENERIC
                                      else np.zeros((0, 4)), expected=s.expected_factor,
                                      generic_expected=s.expected_factor, weight=max(1.0, len(tr))))
            else:
                vols.append(tn.TrainVolume(t.data, tr, hb, extra, weight=max(1.0, len(tr)), negatives=ng))
            log(f"[{job.name}] {n}: {len(tr)} positives to train on, {len(hb)} held back"
                + (f", {len(ng)} rejected candidates as negatives" if s.negatives else "")
                + f" ({t.shape[0]} x {t.shape[1]} x {t.shape[2]} voxels at {a:.2f} Å)")
        a = float(np.mean(t.apix))
        if multi:
            n_pos = int(sum(len(v.generic_extra) + sum(len(p) for p in v.picks.values()) for v in vols))
            info = tm.finetune(net, vols, cls, steps=s.finetune_steps, seed=s.seed, log=log)
            info.update(positives=n_pos, held_back=int(sum(len(h) for h in held.values())), negatives=0,
                        train_series=train_names, apix=a, pretrained="shipped", picked_class=cls)
        else:
            pi = tn.class_prior(vols, diam / a, [float(s.expected)] * len(vols) if s.expected > 0 else None,
                                factor=s.expected_factor)
            net, info = tn.train(vols, diam / a, steps=s.steps, batch=tn.BATCH, crop=tn.CROP, prior=pi,
                                 loss=s.loss, widths=tn.WIDTHS, seed=s.seed, log=log)
            info.update(positives=int(sum(len(v.picks) for v in vols)), held_back=int(sum(len(v.held) for v in vols)),
                        negatives=int(sum(len(v.negatives) for v in vols)), train_series=train_names, apix=a)
        del vols
    md = (s.min_distance_a or (tm.NMS_FRAC if multi else 0.5) * diam)    # (pretrained: as it was measured)
    cap = max(s.max_candidates, 3 * int(s.expected))                     # room above the expected count

    floor_k = {}                                   # pretrained generic, over-pick: candidates kept per tomogram at least
    rule_name = s.threshold_rule
    th_val = None
    if multi:
        rule_name = s.pretrained_threshold
        if rule_name == "auto":
            rule_name = "heldout" if (str(s.positives).strip() or s.network) else \
                ("validation" if cls in val_th else "fdr")
        th_val = val_th.get(cls) if rule_name == "validation" else None

    def cands(prob, a):
        return tn.candidates(prob, md / a, cap)
    tables, per, null_scores, real_scores, held_scores, row_of = {}, [], [], [], [], {}
    t_pick = time.time()
    from . import progress
    steps = progress.Steps(len(src.series), "tomograms", log=log, tag=f"[{job.name}]", what="tomogram")
    half_tot = [0.0, 0.0]        # picks by object (membrane, filament): the halves' sizes over the series so far
    for ts, ser in enumerate(src.series):
        steps(ts)
        t0 = time.time()
        name = ser["name"]
        if not ser.get("tomogram"):                  # (not aligned: run_tomo_pick says so in the summary)
            continue
        t, a, extra = prepared(ts)
        if multi and cls == tm.GENERIC:            # (tm.OVERPICK_PHI of the tomogram's volume in particle volumes)
            floor_k[ts] = tm.overpick_count(t.shape, t.apix, diam)
        if multi:                                   # (memory-bounded: no full map kept where it does not fit)
            ch = tm.channel_of(cls)
            n_ = max(cap, floor_k.get(ts) or 0)
            idx, sc = tm.candidates(net, t.data, ch, md / a, n_, tn.FLOOR, dev)
            nsc = np.zeros(0, np.float32)
            if rule_name == "fdr":                  # (the null copy only for the rule that reads it)
                idx_n, nsc = tm.candidates(net, tn.phase_randomise(_null_input(t.data), s.seed + 1000 + ts), ch,
                                           md / a, n_, tn.FLOOR, dev)
        else:
            prob = heat(t.data, extra)
            idx, sc = cands(prob, a)
            del prob
            null = heat(tn.phase_randomise(t.data, s.seed + 1000 + ts), extra)
            _, nsc = cands(null, a)
            del null
        if name in held and len(held[name]):
            held_scores.append(tn.match_scores(idx, sc, held[name], 0.25 * diam / a))
        cols = picks_table(name, t.to_angstrom(idx), sc)
        ext = _extent(ser)
        if ext and s.margin_a > 0 and len(cols["x_a"]):
            k = _inside(ext, s.margin_a)(np.c_[cols["x_a"], cols["y_a"], cols["z_a"]])
            cols = {c: v[k] for c, v in cols.items()}
        tables[ts] = cols
        real_scores.append(np.asarray(cols["score"]))
        null_scores.append(nsc)
        row_of[ts] = len(per)               # (per is in the order made: a series left out shifts the indices)
        per.append(dict(name=name, candidates=int(len(cols["x_a"])), null_candidates=int(len(nsc)),
                        seconds=round(time.time() - t0, 1)))
        del t
        if gpu.is_gpu(dev):
            gpu.empty_cache()
    hs = np.concatenate(held_scores) if held_scores else np.zeros(0)
    th_held = float(max(np.quantile(hs, 1 - tn.RECALL), tn.FLOOR)) if len(hs) else info.get("threshold_heldout")
    if multi and rule_name != "fdr":                 # (no null copies were made: the rule is not this job's)
        th_fdr, curve = None, dict(score=[], fdr=[], q=[])
    else:
        th_fdr, curve = tn.fdr_threshold(np.concatenate(real_scores) if real_scores else np.zeros(0),
                                         np.concatenate(null_scores) if null_scores else np.zeros(0), s.fdr_q)
    rule = {"fdr": th_fdr, "heldout": th_held, "validation": th_val}[rule_name]
    if s.threshold is not None:
        th = float(s.threshold)
    elif rule is not None:
        th = float(rule)
    else:                                                     # (no held-back picks / nothing passes the FDR)
        th = float(th_held if th_held is not None else 0.5)
    for ts, cols in tables.items():
        th_s = th
        if rule_name == "validation" and s.threshold is None and ts in floor_k and len(cols["score"]):
            sc_ = np.sort(np.asarray(cols["score"]))[::-1]           # (over-pick: at least floor_k[ts] kept)
            th_s = min(th, float(sc_[min(floor_k[ts], len(sc_)) - 1]))
        threshold_picks(cols, th_s)
        r = per[row_of[ts]]                 # (per[ts]: an IndexError, or another series' row, when a series before
        r.update(picks=int(np.sum(cols["keep"])), threshold=round(th_s, 4))   # it had no tomogram)
        src.series[ts]["pick_stats"] = r    # (the series' own record: the summary lists the first 50 only)
        log(f"[{job.name}] {r['name']}: {r['picks']} picks of {r['candidates']} candidates "
            f"({r['null_candidates']} on the phase-randomised copy, {r['seconds']} s)")
        try:
            picks_figure(job.out(f"picks_{r['name']}.png"), load_tomogram(project, src, ts), cols,
                         title=f"{job.name} · {r['name']}", scores=cols["score"], threshold=th)
        except Exception as e:                                # a figure never fails a job
            log(f"[{job.name}] figure: {e!r}")
    if multi and not s.network and str(s.positives).strip():           # (fine-tuned here: kept for `network`)
        info["threshold_heldout"] = th_held
        tm.save(net, job.out("tomonet_multi.pt"), **info)
    elif not s.network and not multi:
        info["threshold_heldout"] = th_held
        tn.save(net, job.out("tomonet.pt"), **info)
    relion_notes = save_picks(project, job, src, tables)
    pick_seconds = time.time() - t_pick
    summ = dict(tilt_series=len(per), candidates=int(sum(p["candidates"] for p in per)),
                picks=int(sum(p["picks"] for p in per)), mode=s.mode, series=per[:50],
                threshold=round(th, 4), threshold_rule="given" if s.threshold is not None else rule_name,
                threshold_validation=None if th_val is None else round(float(th_val), 4),
                overpick_floor=int(sum(floor_k.values())) if floor_k and rule_name == "validation"
                and s.threshold is None else None,
                threshold_heldout=None if th_held is None else round(float(th_held), 4),
                threshold_fdr=None if th_fdr is None else round(float(th_fdr), 4), fdr_q=s.fdr_q,
                held_back_recall=round(float(np.mean(hs >= th)), 4) if len(hs) else None,
                picks_at_heldout=None if th_held is None else int(sum(np.sum(r >= th_held) for r in real_scores)),
                picks_at_fdr=None if th_fdr is None else int(sum(np.sum(r >= th_fdr) for r in real_scores)),
                fdr_curve=curve, training={k: v for k, v in info.items() if k != "threshold_heldout"},
                pick_seconds_per_tomogram=round(pick_seconds / max(1, len(per)), 1),
                seconds=round(time.time() - t_all, 1))
    if len(hs) and float(np.mean(hs > tn.FLOOR)) < tn.RECALL and s.threshold is None:
        # the held-out rule fell to the lowest score: the network scores the held-back positives like background
        # (HIV CA, 42 positives: 0.38 of them above it, picks there 0.43 precise) - its picks are mostly noise
        summ.setdefault("warnings", []).append(
            f"only {np.mean(hs > tn.FLOOR):.0%} of the held-back positives score above the lowest candidate: the "
            "network did not learn these particles well; give more positives or the particle count (expected)"
            + (", or use the fdr rule" if s.threshold_rule == "heldout" else ""))
    if multi and cls == tm.GENERIC:
        summ.setdefault("warnings", []).append(
            "The pretrained network's generic class finds large, abundant particles such as ribosomes well; on "
            "smaller proteins and on proteins it was not trained on it found few or none of them. Its picks are "
            "generous on purpose: sort them by classification. For small particles use template matching or "
            "learned picking.")
    relion_warn(job, relion_notes, summ, log)
    project.set_status(job, "finished", summ)
    return summ


def _series_row(name: str, cols: dict, th: float, seconds: float, spheres: dict | None, tm_st: dict,
                info: dict | None = None) -> dict:
    """A series' line in the summary (and in the live file as it finishes; info: _keep_series')."""
    row = dict(name=name, candidates=int(len(cols["x_a"])), picks=int(np.sum(cols["keep"])),
               threshold=round(float(th), 4) if np.isfinite(th) else None, seconds=round(float(seconds), 1))
    if info is not None:
        row["above_threshold"] = info["above"]
    if spheres is not None:
        row["spheres"] = int(np.sum(spheres["keep"]))
        row["sphere_candidates"] = int(len(spheres["keep"]))
    if tm_st:
        row["score_stats"] = {k: (round(float(v), 5) if isinstance(v, float) else v) for k, v in tm_st.items()
                              if k not in ("hand", "specificity")}
        for k in ("hand", "specificity"):
            if k in tm_st:
                row[k] = tm_st[k]
    return row


def save_picks(project, job, src, tables: dict, spheres: dict | None = None, filaments: bool = False,
               extra: tuple = (), only=None) -> list:
    """picks/ (and spheres/) ShardedTables keyed by series, the tilt series, and relion/ (particles.star of the kept
    picks, RELION 5 Picks style: coordinates and poses, no images; tomograms.star; optimisation_set.star). extra:
    columns written beside PICK_COLUMNS (TomoHandPick's model, model_kind, review), in every series' table.
    The tilt series last: a job reading this one as it runs (a Live session's TomoExtract) finds the tables of every
    series its json names. only (a set of series): the tables hold the others already - only these series' rows are
    written (replaced per series: a reader never sees a table emptied), series not in `tables` dropped.
    Returns the RELION export's warnings (picks left out of it: relion_placed) for the job's log and summary
    (relion_warn)."""
    import shutil
    notes = []
    if only is not None and os.path.isdir(os.path.join(job.path, "picks")):
        _save_series_rows(project, job, tables, spheres, set(only), extra)
        src.save(job)
        write_relion_picks(project, os.path.join(job.path, "relion"), src, load_picks(project, job), filaments, notes)
        return notes
    keys = sorted(tables)
    names = PICK_COLUMNS + tuple(c for c in extra if c not in PICK_COLUMNS)
    if keys:
        cols = {c: np.concatenate([np.asarray(tables[k][c]) for k in keys]) for c in names}
        ts = np.concatenate([np.full(len(tables[k]["x_a"]), k, np.int32) for k in keys])
    else:                                   # no candidates in any series (a rethreshold of a job that found none:
        cols = picks_table("", np.zeros((0, 3)), np.zeros(0))       # load_picks gives {}): an empty table, typed
        cols.update({c: np.zeros(0, EXTRA_DTYPES.get(c, np.int32)) for c in names if c not in cols})
        ts = np.zeros(0, np.int32)
    for name, data, t in (("picks", cols, ts),) + ((("spheres", {c: np.concatenate(
            [np.asarray(spheres[k][c], bool if c == "keep" else np.float32) for k in sorted(spheres)])
            for c in ("x_a", "y_a", "z_a", "radius_a", "score", "keep")},
            np.concatenate([np.full(len(spheres[k]["score"]), k, np.int32) for k in sorted(spheres)])),) if spheres else ()):
        p = os.path.join(job.path, name)
        if os.path.isdir(p):
            shutil.rmtree(p)
        project.table(job, name).write(data, t)
    src.save(job)
    write_relion_picks(project, os.path.join(job.path, "relion"), src, load_picks(project, job), filaments, notes)
    return notes


def _save_series_rows(project, job, tables: dict, spheres: dict | None, only: set, extra: tuple = ()):
    """save_picks(only=...): the rows of the series in `only` appended (each replaces that series' rows), series no
    longer in `tables` dropped."""
    names = PICK_COLUMNS + tuple(c for c in extra if c not in PICK_COLUMNS)
    tab = project.table(job, "picks")
    have = {int(m) for m in np.unique(tab.read(columns=["keep"])["movie"])}
    gone = sorted(have - set(int(k) for k in tables))
    if gone:
        tab.drop(gone)
    for k in sorted(only):
        tab.append(int(k), {c: np.asarray(tables[k][c]) for c in names})
    if spheres:
        sp = project.table(job, "spheres")
        for k in sorted(only):
            if k in spheres:
                sp.append(int(k), {c: np.asarray(spheres[k][c], bool if c == "keep" else np.float32)
                                   for c in ("x_a", "y_a", "z_a", "radius_a", "score", "keep")})


def load_picks(project, job, keep_only: bool = True) -> dict:
    """{series index: columns} of a TomoPick job (kept picks only by default)."""
    z = project.table(job, "picks").read()
    ts = np.asarray(z.pop("movie"), np.int32)
    out = {}
    for t in np.unique(ts):
        k = ts == t
        if keep_only:
            k &= np.asarray(z["keep"], bool)
        out[int(t)] = {c: np.asarray(v)[k] for c, v in z.items()}
    return out


def load_spheres(project, job) -> dict:
    """{series index: columns (x_a, y_a, z_a, radius_a, score, keep)} of a spheres / annotations TomoPick job."""
    if not os.path.isdir(os.path.join(project.job(job).path, "spheres")):
        return {}
    z = project.table(job, "spheres").read()
    ts = np.asarray(z.pop("movie"), np.int32)
    return {int(t): {c: np.asarray(v)[ts == t] for c, v in z.items()} for t in np.unique(ts)}


def relion_particle_rows(src, tables: dict, filaments: bool = False):
    """RELION 5 particle rows (rlnTomoName, centred coordinates in RELION's frame, poses, priors, half sets) of
    picks; the object column as rlnTomoManifoldIndex (spheres) or, filaments, rlnHelicalTubeID (1-based)."""
    import pandas as pd
    rows = []
    # the columns are decided over all series: a column one series has and another lacks was written as the text
    # "nan" in an integer label for the rows without it (and read back as sphere -2147483648)
    full = [tables[ts] for ts in sorted(tables) if len(tables[ts]["x_a"])]
    all_obj = bool(full) and all((np.asarray(c["sphere"]) >= 0).all() for c in full)
    any_obj = any((np.asarray(c["sphere"]) >= 0).any() for c in full)
    all_sub = bool(full) and all((np.asarray(c["subset"]) > 0).all() for c in full)
    for ts in sorted(tables):
        c = tables[ts]
        n = len(c["x_a"])
        if not n:
            continue
        ser = src.series[ts]
        z0 = float((ser.get("tomogram") or {}).get("z_offset_a") or 0.0)
        f = lambda k: np.asarray(c[k], np.float64)
        d = pd.DataFrame(dict(rlnTomoName=[ser["name"]] * n, rlnCenteredCoordinateXAngst=f("x_a"),
                              rlnCenteredCoordinateYAngst=f("y_a"), rlnCenteredCoordinateZAngst=f("z_a") - z0,
                              rlnTomoSubtomogramRot=f("sub_rot"), rlnTomoSubtomogramTilt=f("sub_tilt"),
                              rlnTomoSubtomogramPsi=f("sub_psi"), rlnAngleRot=f("rot"), rlnAngleTilt=f("tilt"),
                              rlnAnglePsi=f("psi"), rlnAngleTiltPrior=f("tilt_prior"), rlnAnglePsiPrior=f("psi_prior")))
        if filaments and all_obj:
            d["rlnHelicalTubeID"] = np.asarray(c["sphere"], int) + 1
        elif any_obj:                                            # (-1: a pick on no object)
            d["rlnTomoManifoldIndex"] = np.asarray(c["sphere"], int)
        if all_sub:
            d["rlnRandomSubset"] = np.asarray(c["subset"], int)
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(dict(rlnTomoName=[]))


def relion_tomograms(src, project=None) -> dict:
    """{name: dict(binning, size_px, tomogram)} for write_relion_tilt_series: RELION places centred coordinates from
    the tomogram size (its centre)."""
    out = {}
    for s in src.series:
        t = s.get("tomogram")
        if t:
            out[s["name"]] = dict(binning=t["binning"], size_px=t["size_px"],
                                  tomogram=project.abs(t["path"]) if project is not None and t.get("path") else "")
        elif s.get("relion_tomo_size_px"):
            g = _relion_global(s, project) or {}
            out[s["name"]] = dict(binning=float(g.get("rlnTomoTomogramBinning", 1.0)), size_px=s["relion_tomo_size_px"],
                                  tomogram="")
    return out


def relion_placed(src, tables: dict, tomos: dict) -> tuple:
    """(tables, comments, warning, tomograms) of a RELION particle export: RELION places a particle from its tomogram's
    size, and the tomograms table holds the series whose size is known (tomo_io_star._global_rows). When only some
    are, the particles of the others are left out of particles.star - they named a tomogram the table does not hold -,
    a comment line in the file says which series, and `warning` (for the job's log and its summary's warnings:
    relion_warn) says how many particles of which series and what to do; else it is None. Every row of a table counts
    (relion_particle_rows writes them all). With no size known for any series that holds particles nothing is left out
    and the tomograms returned are none ({}: the table then holds every series, without sizes) - leaving every
    particle out wrote a particles.star of no particles and no coordinate columns that the job's own exports refused."""
    def n_of(c):
        return int(len(c["x_a"]))
    held = [t for t in sorted(tables) if n_of(tables[t])]
    out = [t for t in held if src.series[t]["name"] not in tomos]
    if not tomos or len(out) == len(held):
        return tables, [], None, ({} if held else tomos)
    if not out:
        return tables, [], None, tomos
    names = ", ".join(src.series[t]["name"] for t in out)
    each = ", ".join(f"{src.series[t]['name']} {n_of(tables[t]):,}" for t in out)
    n = sum(n_of(tables[t]) for t in out)
    warn = (f"{n:,} particle{'s' if n != 1 else ''} of {len(out)} tilt series ({each}) left out of the RELION export "
            "(relion/particles.star): the size of their tomograms is not known. Reconstruct a tomogram of each of "
            "these tilt series and run the job again on them to export their particles")
    return ({t: c for t, c in tables.items() if t not in out},
            [f"not in this file: the particles of {names} (the size of the tomogram is not known)"], warn, tomos)


RELION_LEFT = "left out of the RELION export"     # (in relion_placed's warning: relion_warn replaces an earlier one)
RELION_NO_DEFOCUS = "in the RELION files"         # (tomo_io_star.no_defocus_note's: replaced likewise)


def relion_warn(job, notes, summ: dict | None = None, log=None) -> None:
    """The RELION export's warnings (relion_placed) in the job's log and its summary's warnings. An earlier export's
    warning in the summary (a rethreshold copies its picked job's summary) is replaced: one that no longer holds was
    kept, and two counts were shown after a threshold changed them."""
    if summ is not None and summ.get("warnings"):
        summ["warnings"] = [w for w in summ["warnings"] if RELION_LEFT not in str(w) and RELION_NO_DEFOCUS not in str(w)]
    for x in notes or ():
        if log:
            log(f"[{job.name}] warning: {x}")
        if summ is not None and x not in summ.setdefault("warnings", []):
            summ["warnings"].append(x)


def pairs(d: dict):
    """A one-row DataFrame written as STAR key-value pairs."""
    import pandas as pd
    df = pd.DataFrame([d])
    df.attrs["star"] = "pairs"
    return df


def write_relion_picks(project, folder: str, src, tables: dict, filaments: bool = False, notes: list | None = None) -> str:
    """relion/particles.star + tomograms.star (+ tomograms/<ts>.star) + optimisation_set.star of picks
    (relion_tomo_subtomo extracts from the optimisation set). notes: gets relion_placed's warning (picks left out)."""
    from .star import write_star
    from .tomo_io import write_relion_tilt_series
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, "particles.star")
    tomos = relion_tomograms(src, project)
    tables, left, warn, tomos = relion_placed(src, tables, tomos)
    if warn and notes is not None:
        notes.append(warn)
    write_star(p, {"particles": relion_particle_rows(src, tables, filaments)},
               comments=relion_frame_comments(src, tables) + left)
    if all(s.get("aligned") for s in src.series):
        t = write_relion_tilt_series(project, src, folder, tomograms=tomos, warns=notes)
        pathmap.replace(t, os.path.join(folder, "tomograms.star"))
        write_star(os.path.join(folder, "optimisation_set.star"),
                   {"optimisation_set": pairs(dict(rlnTomoParticlesFile=os.path.abspath(p),
                                                   rlnTomoTomogramsFile=os.path.join(os.path.abspath(folder),
                                                                                     "tomograms.star")))})
    return p


def filament_objects(project, job) -> bool:
    """Whether the object ids (`sphere`) of a job's picks / particles are filaments: the TomoPick up its chain
    (picks of TomoExtract, stacks of TomoRefine3D / TomoReconstructParticle) ran in filament mode."""
    try:
        j = project.job(job)
        for _ in range(12):
            if j.type in PICK_JOB_TYPES:                    # (a TomoHandPick has no mode: not filament picks as a whole)
                return j.params.get("mode") in FILAMENT_MODES
            ref = j.params.get("picks") or j.params.get("stacks")
            if not ref:
                return False
            j = project.job(ref)
    except Exception:
        return False
    return False


# modes whose stored candidates a threshold change re-flags on the job itself (pickthreshold.set_threshold): spheres
# (sphere candidates kept again, their surface particles laid again), template / blob / star (picks kept again)
REFLAG_MODES = ("spheres", "template", "blob", "star")


def _auto_of(s, row: dict, scores: np.ndarray) -> float:
    """A series' automatic threshold (threshold empty): as it was picked (its row's auto_threshold), else the
    template search's cut-off where _keep_series would take it, blob mode's blob_threshold, else median +
    threshold_k x robust spread."""
    if row.get("auto_threshold") is not None:
        return float(row["auto_threshold"])
    if s.mode == "spheres" and getattr(s, "sphere_refine", False):    # (scores are completeness: picked with a given
        return float(s.sphere_completeness)                           # threshold, then cleared)
    st = row.get("score_stats") or {}
    if s.mode == "template" and st.get("cutoff") is not None and \
            (s.tm_statistics or st.get("search") == "cascade" or st.get("cutoff_rule") in ("null", "null_fdr")):
        return float(st["cutoff"])
    if s.mode == "star":
        return -np.inf
    if s.mode == "blob" and getattr(s, "blob_threshold", "noise") == "split" and len(scores) >= 20:
        return blob_threshold(scores)
    return auto_threshold(scores, s.threshold_k) if len(scores) else np.inf


def reflag(project, job, log=None) -> dict:
    """Every picked series kept again under the job's threshold now (pickthreshold: the same job, no matching): spheres
    = the sphere candidates above it and particles on their surfaces (as the pass lays them: same seed, object numbers
    in series order), other modes = the candidates above it. Tables, tilt series (each series' pick_stats) and summary
    written; a TomoExtract following the job sees its tilt_series.json change and cuts again only the series whose
    picks changed (_extract_key). The caller holds pickthreshold.lock(job) and is the job's one writer.
    {micrographs (= series), candidates, picks}."""
    from .tomo_io import TiltSeriesSet
    job = project.job(job)
    s = settings_of(job, TomoPickSettings)
    if s.mode not in REFLAG_MODES:
        raise ValueError(f"{job.name} picks in mode {s.mode}: its threshold is changed by a new job")
    if not os.path.exists(os.path.join(job.path, "tilt_series.json")):
        return dict(micrographs=0, candidates=0, picks=0)
    src = TiltSeriesSet.load(project, job)
    tables = load_picks(project, job, keep_only=False)
    spheres = load_spheres(project, job) if s.mode == "spheres" else {}
    first = 0
    n_cand = n_pick = n_moved = 0
    per_uid = halves_per_uid(project, job)
    record = halves_record(job) if per_uid else {}
    for t_, c_ in (tables.items() if per_uid else ()):   # (picks made before the record: their halves so far)
        d_ = record.setdefault(src.series[t_]["name"], {})
        for u_, h_ in zip(c_["uid"], c_["subset"]):
            if int(h_) > 0:
                d_.setdefault(int(u_), int(h_))
    for ts, ser in enumerate(src.series):
        row = dict(ser.get("pick_stats") or {})
        if s.mode == "spheres":
            sp = spheres.get(ts)
            if sp is None:
                continue
            sc = np.asarray(sp["score"], np.float64)
            th = _auto_of(s, row, sc) if s.threshold is None else float(s.threshold)
            keep = sc >= th
            sp["keep"] = keep
            C = np.c_[sp["x_a"], sp["y_a"], sp["z_a"]].astype(np.float64)
            ext = _extent(ser)
            laid = spheres_to_particles(ser["name"], C[keep], np.asarray(sp["radius_a"])[keep] + s.radius_offset_a,
                                        s.spacing_a, first, s.seed + ts, _inside(ext, s.margin_a) if ext else None,
                                        sc[keep], per_sphere=per_uid)
            tables[ts], moved = inherit_halves(record.get(ser["name"]), laid) if per_uid else (laid, 0)
            n_moved += moved
            first += int(keep.sum())
            row.update(spheres=int(keep.sum()), sphere_candidates=int(len(keep)))
            n_cand += len(keep)
        else:
            c = tables.get(ts)
            if c is None:
                continue
            sc = np.asarray(c["score"], np.float64)
            th = _auto_of(s, row, sc) if s.threshold is None else float(s.threshold)
            c["keep"] = sc >= th
            if per_uid and s.mode in ("template", "blob", "star"):     # (a candidate without a half yet)
                c = tables[ts] = fill_halves(c)
            n_cand += len(sc)
        n = int(np.sum(tables[ts]["keep"]))
        n_pick += n
        row.update(picks=n, threshold=round(float(th), 4) if np.isfinite(th) else None)
        if s.mode != "spheres":
            row["candidates"] = int(len(tables[ts]["x_a"]))
        ser["pick_stats"] = row
    relion_notes = save_picks(project, job, src, tables, spheres or None,   # (series by series: a reader never finds
                              only=set(tables) if os.path.isdir(os.path.join(job.path, "picks")) else None)  # a table emptied)
    if per_uid:
        save_halves_record(job, record, tables, {t: src.series[t]["name"] for t in tables})
    summ = dict(project.summary_of(job))
    per = [ser.get("pick_stats") for ser in src.series if ser.get("pick_stats")]
    summ.update(picks=n_pick, series=per[:50], picks_per_tomogram={r["name"]: r["picks"] for r in per})
    if s.mode == "spheres":
        summ["spheres"] = int(sum(r.get("spheres", 0) for r in per))
    summ["threshold"] = s.threshold
    if per_uid:
        summ[HALVES_KEY] = True
    relion_warn(job, relion_notes, summ, log)
    project.write_summary(job, summ)
    if log and n_moved:
        log(f"[{job.name}] {n_moved:,} picks kept the half set they had (laid again with another split)")
    if log:
        log(f"[{job.name}] threshold {'automatic' if s.threshold is None else f'{s.threshold:g}'}: {n_pick:,} picks "
            f"on {len(per)} tilt series" + (f" ({summ['spheres']} spheres)" if s.mode == "spheres" else ""))
    return dict(micrographs=len(per), candidates=n_cand, picks=n_pick)


def rethreshold(project, picks, threshold: float, label: str = ""):
    """A new job (of the picks' own type: TomoPick, TomoHandPick) with another threshold on the same candidates (no
    matching); the picks' extra columns (TomoHandPick's model, model_kind, review) are kept."""
    from .tomo_io import TiltSeriesSet
    picks = project.job(picks)
    own = {k: v for k, v in picks.params.items() if not k.startswith(("cluster_", "run_", "stuck_"))}    # (as pipeline.rethreshold)
    new = project.new_job(picks.type if picks.type in PICK_JOB_TYPES else "TomoPick", dict(own, threshold=threshold, rethreshold_of=picks.id),
                          [project.job(picks.inputs[0])], label or f"{picks.label}_th{threshold:g}")
    src = TiltSeriesSet.load(project, picks)
    allp = load_picks(project, picks, keep_only=False)
    for c in allp.values():
        threshold_picks(c, threshold)
    fil = picks.params.get("mode") in FILAMENT_MODES
    extra = tuple(sorted({c for t in allp.values() for c in t if c not in PICK_COLUMNS}
                         & set(EXTRA_DTYPES)))      # (TomoHandPick's columns: kept, with their dtypes)
    sph = picks.params.get("mode") == "spheres"      # (its lines are reflag's: spheres kept, particles laid again)
    above = {t: int(np.sum(c["keep"])) for t, c in allp.items()}
    # the edge margin again only where the picker put it into keep: filament_net stores segments past it with keep
    # False (tomo_filnet: _inside on the segments). The other modes store no such candidate (template / blob /
    # learned drop them, the filament tracer never seeds or follows past it) or never applied it (star)
    margin = float(picks.params.get("margin_a") or 0.0) if picks.params.get("mode") == "filament_net" else 0.0
    for t, c in (allp.items() if margin > 0 else ()):
        ext = _extent(src.series[t])
        if ext and len(c["x_a"]):
            c["keep"] = np.asarray(c["keep"], bool) & _inside(ext, margin)(np.c_[c["x_a"], c["y_a"], c["z_a"]])
    old = (project.summary_of(picks) or {}).get("series")        # (TomoHandPick's summary: a count, no lines)
    old = {r.get("name"): r for r in old if isinstance(r, dict)} if isinstance(old, list) else {}
    per = [] if sph else _rethreshold_rows(src, allp, threshold, fil, old, above)
    relion_notes = save_picks(project, new, src, allp, load_spheres(project, picks), filaments=fil, extra=extra)
    if sph:       # spheres above the new threshold, particles laid on them again
        summ = dict(project.summary_of(picks), rethreshold_of=picks.id)
        relion_warn(new, relion_notes, summ)
        project.write_summary(new, summ)
        reflag(project, new)                         # (finished only once its tables and summary are final)
        project.set_status(new, "finished", dict(project.summary_of(new)))
        return project.job(new.id)
    summ = dict(project.summary_of(picks))
    summ.update(picks=int(sum(int(np.sum(c["keep"])) for c in allp.values())), rethreshold_of=picks.id,
                threshold=float(threshold))
    if per:                                          # this job's own lines: picks and threshold per series
        if not isinstance(summ.get("series"), int):
            summ["series"] = per[:50]
        summ["picks_per_tomogram"] = {r["name"]: r["picks"] for r in per}
    if fil:                                          # whole filaments: every segment carries its filament's score
        summ["filaments"] = int(sum(len(np.unique(np.asarray(c["sphere"])[np.asarray(c["keep"], bool)]))
                                    for c in allp.values()))
    relion_warn(new, relion_notes, summ)
    project.set_status(new, "finished", summ)
    return new


def _rethreshold_rows(src, tables: dict, threshold: float, filaments: bool, old: dict | None = None,
                      above: dict | None = None) -> list:
    """The series' lines (pick_stats, the summary's series) of a rethreshold job: the picked job's lines with this
    job's picks, threshold and candidates (filament modes: the filaments kept). Set on src's series; a series the
    picked job had neither a line nor candidates for gets none. old: the picked job's summary lines by series name,
    for a series without a record of its own; above: candidates at or above the threshold per series, before the
    edge margin."""
    per = []
    for ts, ser in enumerate(src.series):
        c = tables.get(ts)
        base = ser.get("pick_stats") or (old or {}).get(ser["name"])
        if c is None and not base:
            continue
        row = dict(base or {}, name=ser["name"])
        keep = np.asarray(c["keep"], bool) if c is not None else np.zeros(0, bool)
        row.update(picks=int(keep.sum()), threshold=round(float(threshold), 4))
        if c is not None:
            row["candidates"] = int(len(c["x_a"]))
        if "above_threshold" in row:
            row["above_threshold"] = int((above or {}).get(ts, keep.sum()))
        if filaments and c is not None:
            row["filaments"] = int(len(np.unique(np.asarray(c["sphere"])[keep])))
        ser["pick_stats"] = row
        per.append(row)
    return per

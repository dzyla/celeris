# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Interoperability round trips: RELION / cryoSPARC particles imported into Celeris and exported again, judged by
rebuilding the map (or the class averages) from the exported values and comparing it with the original.

The rebuild here is independent of Celeris' own code: numpy only, with RELION's conventions as its documentation and
the published methods give them: Euler matrix A of (rot, tilt, psi) = rotations about z, the new y and the new z,
right-handed, rotating the reference into the particle image (RELION's documented conventions; Heymann et al. 2005), so
the projection is the central section F2D(k) = F3D(A^T k); the origin offsets translate the image to its centre (the
image shifted by +rlnOrigin is centred; documented conventions); CTF parameters as CTFFIND4 defines them (RELION's
documentation; Rohou & Grigorieff 2015, Eqs. 4-5): chi = pi lambda Df(theta) |k|^2 - pi / 2 Cs lambda^3 |k|^4 +
phase + atan(Q0 / sqrt(1 - Q0^2)), Df(theta) = (U + V) / 2 + (U - V) / 2 cos 2 (theta - angle); CTF = sin(chi), the
paper's -sin(chi) (Eq. 3) with the sign flipped for images with inverted contrast (white protein, as RELION's
particle extraction writes them). relion_reconstruct reads the same files as the oracle
(--relion-bin) in the real-data arms. cryoSPARC alignments3D: pose = rotation vector of A^T, shift = rlnOrigin in
pixels (the mapping Celeris' export documents; the real-data arm `cs3d` checks it against cryoSPARC's own maps).
Arrays are (z, y, x) / (y, x): x = column, y = row in file order, the box centre at index n // 2 (RELION's logical
origin). Used by tests/test_interop_roundtrip.py (synthetic, CPU) and by the real-data arms below.

Real data (a GPU is not needed; relion_reconstruct is the RELION oracle when --relion-bin is given):

    python scripts/interop_roundtrip.py relion3d --case CASE --star run_data.star --half1 H1.mrc --half2 H2.mrc \
        --work DIR [--relion-bin DIR] [--subset N] [--out record.json]
    python scripts/interop_roundtrip.py cs3d --case CASE --cs particles.cs --project-dir CSPROJECT --half1 H1.mrc \
        --half2 H2.mrc --work DIR [--relion-bin DIR] [--subset N] [--out record.json]
    python scripts/interop_roundtrip.py cs2d --case CASE --cs particles.cs --project-dir CSPROJECT \
        --classes class_averages.mrc --work DIR [--per-class N] [--out record.json]

relion3d / cs3d: the set is imported (ImportParticles: poses, CTF, optics, halves kept), a Reconstruct job is made
from the imported poses, the import job is exported to RELION .star and cryoSPARC .cs; then (1) per particle the
exported values against the original (rotation angle between the poses, shifts, defocus U / V / angle, phase shift,
pixel size, voltage, Cs, Q0, half set); (2) maps rebuilt from the original file and from each export (this module's
reconstructor; and relion_reconstruct --ctf of the original and the exported .star when --relion-bin is given), each
compared with the original half maps (FSC per shell, the 0.5 / 0.143 crossings, correlation in a soft sphere) and with
each other; (3) the original maps' headers read by Celeris (pixel size, origin, axis order) and written back.
cs2d: cryoSPARC's own class averages against evaluate_cs's rebuild of its alignments2D (the convention check of the
2D reader), then Celeris' 2D classification of the same particles (Classifier2D), its export, and evaluate_cs /
evaluate_frc rebuilds from the exported .cs / .star against Celeris' own class images.
Records keep no paths (scripts/public_record.public_arguments; --case is the anonymous ID).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------------------------------------------------
# RELION's documented conventions (independent of Celeris)

def relion_matrix(rot, tilt, psi) -> np.ndarray:
    """(n, 3, 3) rotation matrices A (image = A @ volume) of RELION Euler angles rot, tilt, psi (degrees).

    ZYZ as Heymann et al. 2005 write it: A = Rz(psi) Ry(tilt) Rz(rot) with the coordinate-system rotations
    Rz(a) = [[cos a, sin a, 0], [-sin a, cos a, 0], [0, 0, 1]], Ry(b) = [[cos b, 0, -sin b], [0, 1, 0],
    [sin b, 0, cos b]]; A[2] = (sin tilt cos rot, sin tilt sin rot, cos tilt) is the viewing direction."""
    a, b, g = (np.radians(np.atleast_1d(np.asarray(v, dtype=np.float64))) for v in (rot, tilt, psi))
    a, b, g = np.broadcast_arrays(a, b, g)

    def rz(t):
        c, s = np.cos(t), np.sin(t)
        o, l = np.zeros_like(t), np.ones_like(t)
        return np.stack([np.stack([c, s, o], -1), np.stack([-s, c, o], -1), np.stack([o, o, l], -1)], -2)

    def ry(t):
        c, s = np.cos(t), np.sin(t)
        o, l = np.zeros_like(t), np.ones_like(t)
        return np.stack([np.stack([c, o, -s], -1), np.stack([o, l, o], -1), np.stack([s, o, c], -1)], -2)

    return rz(g) @ ry(b) @ rz(a)


DEGENERATE_SIN_TILT = 1e-6     # relion_angles: |sin tilt| below this is a view along z (tilt 0 or 180): ~8 float32
# epsilons (1.2e-7), so a matrix that passed through float32 (a .star / .cs value) at tilt 0 is still read as one


def relion_angles(A: np.ndarray) -> tuple:
    """(rot, tilt, psi) degrees of (n, 3, 3) rotation matrices, in RELION's Euler convention (relion_matrix's
    inverse): tilt in [0, 180], rot and psi in (-180, 180]. From relion_matrix's product, the third row is
    sin tilt (cos rot, sin rot) / cos tilt and the third column sin tilt (-cos psi, sin psi). On a view along z (|sin
    tilt| < DEGENERATE_SIN_TILT) only rot + psi (tilt 0) or psi - rot (tilt 180) is defined: rot = 0 and psi holds
    the whole in-plane angle."""
    A = np.asarray(A, dtype=np.float64).reshape(-1, 3, 3)
    st = np.hypot(A[:, 2, 0], A[:, 2, 1])
    tilt = np.degrees(np.arctan2(st, A[:, 2, 2]))
    rot = np.degrees(np.arctan2(A[:, 2, 1], A[:, 2, 0]))
    psi = np.degrees(np.arctan2(A[:, 1, 2], -A[:, 0, 2]))
    deg = st < DEGENERATE_SIN_TILT
    if deg.any():
        up = A[deg, 2, 2] > 0
        # tilt 0: A = Rz(rot + psi), A[0] = (cos, sin, 0); tilt 180: A[0] = (-cos(psi - rot), sin(psi - rot), 0)
        tilt[deg] = np.where(up, 0.0, 180.0)
        rot[deg] = 0.0
        psi[deg] = np.degrees(np.arctan2(A[deg, 0, 1], np.where(up, A[deg, 0, 0], -A[deg, 0, 0])))

    def wrap(x):                                                          # (-180, 180]
        x = np.mod(x + 180.0, 360.0) - 180.0
        return np.where(x == -180.0, 180.0, x)

    return wrap(rot), tilt, wrap(psi)


def rotation_angle_deg(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Angle (deg) of the rotation between two sets of (n, 3, 3) matrices."""
    R = np.einsum("nji,njk->nik", A, B)
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def wavelength_a(kv: float) -> float:
    v = kv * 1e3
    return 12.2643247 / np.sqrt(v * (1.0 + v * 0.978466e-6))


def relion_ctf(kx, ky, dfu, dfv, ang_deg, kv=300.0, cs_mm=2.7, q0=0.1, phase_deg=0.0) -> np.ndarray:
    """The CTF of a RELION particle (sin(chi), chi of the module docstring; no B-factor), written with gamma = -chi as
    -sin(gamma), at spatial frequencies kx, ky (1/A, broadcast against the per-particle values given as (n, 1, 1)
    arrays).

    The defocus term is written as a 2 x 2 form: k^T B k = -(U cos^2(t - a) + V sin^2(t - a)) |k|^2, t the direction
    of k, a the astigmatism angle, B = -R(a) diag(U, V) R(a)^T."""
    lam = wavelength_a(kv)
    kx, ky = np.asarray(kx, dtype=np.float64), np.asarray(ky, dtype=np.float64)
    u, v, a = (np.asarray(x, dtype=np.float64) for x in (dfu, dfv, ang_deg))
    a = np.radians(a)
    c, s = np.cos(a), np.sin(a)
    bxx = -(u * c * c + v * s * s)                    # B = -R diag(U, V) R^T
    byy = -(u * s * s + v * c * c)
    bxy = -(u - v) * c * s
    quad = bxx * kx * kx + 2.0 * bxy * kx * ky + byy * ky * ky
    k2 = kx * kx + ky * ky
    cs_a = cs_mm * 1e7
    amp = np.arctan(q0 / np.sqrt(1.0 - q0 * q0))
    gamma = np.pi * lam * quad + 0.5 * np.pi * cs_a * lam ** 3 * k2 * k2 - np.radians(phase_deg) - amp
    return -np.sin(gamma)


def _kgrid(b: int):
    """(ky, kx) integer frequency grids of an rfft2 of a b x b image (ky: -b/2..b/2-1 in FFT order, kx: 0..b/2)."""
    ky = np.fft.fftfreq(b) * b
    kx = np.arange(b // 2 + 1, dtype=np.float64)
    return np.broadcast_to(ky[:, None], (b, b // 2 + 1)), np.broadcast_to(kx[None, :], (b, b // 2 + 1))


def _padded_ft(vol: np.ndarray, pad: int = 2) -> np.ndarray:
    """The volume zero-padded pad x about its centre, its full 3D FT with the zero frequency at index P // 2."""
    b = vol.shape[0]
    p = pad * b
    big = np.zeros((p, p, p))
    o = p // 2 - b // 2
    big[o:o + b, o:o + b, o:o + b] = vol
    return np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(big)))


def project_relion(vol: np.ndarray, A: np.ndarray, pad: int = 2) -> np.ndarray:
    """RELION projections of vol (z, y, x) at Euler matrices A (n, 3, 3): rfft2 spectra (n, b, b // 2 + 1) of images
    whose box centre is index 0 (np.fft convention; fftshift(irfft2(.)) puts it at b // 2)."""
    from scipy.ndimage import map_coordinates
    b = vol.shape[0]
    F = _padded_ft(vol, pad)
    p = F.shape[0]
    ky, kx = _kgrid(b)
    k = np.stack([kx.ravel(), ky.ravel(), np.zeros(kx.size)])          # (3, m): x, y, z
    out = np.empty((len(A), b, b // 2 + 1), np.complex128)
    for i, a in enumerate(A):
        q = a.T @ k * pad + p // 2                                        # F2D(k) = F3D(A^T k)
        co = q[::-1]                                                      # (z, y, x) index order
        out[i] = (map_coordinates(F.real, co, order=1, cval=0.0) +
                  1j * map_coordinates(F.imag, co, order=1, cval=0.0)).reshape(b, b // 2 + 1)
    return out


def simulate_relion(vol, A, origin_a, ctf_rows, apix, kv=300.0, cs_mm=2.7, q0=0.1, noise=0.0, seed=0):
    """RELION-convention particle images (n, b, b), white protein (RELION's CTF sign): projection, CTF, the particle
    moved by -origin (the image is centred by shifting it +origin), Gaussian noise of `noise` x the signal's std.
    ctf_rows: (n, 4) defocus U, V (A), angle (deg), phase shift (deg)."""
    b = vol.shape[0]
    F = project_relion(vol, A)
    ky, kx = _kgrid(b)
    ctf_rows = np.asarray(ctf_rows, np.float64)
    c = relion_ctf(kx / (b * apix), ky / (b * apix), ctf_rows[:, 0, None, None], ctf_rows[:, 1, None, None],
                   ctf_rows[:, 2, None, None], kv=kv, cs_mm=cs_mm, q0=q0, phase_deg=ctf_rows[:, 3, None, None])
    o = np.asarray(origin_a, np.float64) / apix
    sh = np.exp(2j * np.pi * (kx[None] * o[:, 0, None, None] + ky[None] * o[:, 1, None, None]) / b)
    img = np.fft.fftshift(np.fft.irfft2(F * c * sh, s=(b, b)), axes=(-2, -1))
    if noise > 0:
        img = img + noise * img.std() * np.random.default_rng(seed).normal(size=img.shape)
    return img.astype(np.float32)


def reconstruct_relion(images, A, origin_a, ctf_rows, apix, kv=300.0, cs_mm=2.7, q0=0.1, pad=2, wiener=0.05,
                       batch=256) -> np.ndarray:
    """A map (z, y, x) from images at RELION poses: each image shifted by +origin, multiplied by its CTF and inserted
    at A^T k (trilinear, with its Friedel mate) into a pad x grid, divided by the summed CTF^2 (+ wiener x its mean).
    kv / cs_mm / q0 may be per particle (arrays)."""
    images = np.asarray(images, np.float64)
    n, b = images.shape[0], images.shape[-1]
    p = pad * b
    num_r = np.zeros(p ** 3)
    num_i = np.zeros(p ** 3)
    den = np.zeros(p ** 3)
    ky, kx = _kgrid(b)
    k = np.stack([kx.ravel(), ky.ravel(), np.zeros(kx.size)])
    ctf_rows = np.asarray(ctf_rows, np.float64)
    per = lambda v, s: np.broadcast_to(np.asarray(v, np.float64), (n,))[s][:, None, None]  # noqa: E731
    o_all = np.asarray(origin_a, np.float64) / apix
    for s0 in range(0, n, batch):
        s = slice(s0, min(n, s0 + batch))
        F = np.fft.rfft2(np.fft.ifftshift(images[s], axes=(-2, -1)))
        o = o_all[s]
        F = F * np.exp(-2j * np.pi * (kx[None] * o[:, 0, None, None] + ky[None] * o[:, 1, None, None]) / b)
        r = ctf_rows[s]
        c = relion_ctf(kx / (b * apix), ky / (b * apix), r[:, 0, None, None], r[:, 1, None, None], r[:, 2, None, None],
                       kv=per(kv, s), cs_mm=per(cs_mm, s), q0=per(q0, s), phase_deg=r[:, 3, None, None])
        val, w = (F * c).reshape(len(c), -1), (c * c).reshape(len(c), -1)
        for sign in (1.0, -1.0):                                          # the point and its Friedel mate
            q = np.einsum("nji,jm->nim", A[s], k) * pad * sign + p // 2   # (n, 3, m) x, y, z
            q0_ = np.floor(q).astype(np.int64)
            f = q - q0_
            v = val if sign > 0 else val.conj()
            for dz in (0, 1):
                for dy in (0, 1):
                    for dx in (0, 1):
                        ix, iy, iz = q0_[:, 0] + dx, q0_[:, 1] + dy, q0_[:, 2] + dz
                        wt = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) *
                              (f[:, 2] if dz else 1 - f[:, 2]))
                        ok = (ix >= 0) & (ix < p) & (iy >= 0) & (iy < p) & (iz >= 0) & (iz < p)
                        idx = ((iz * p + iy) * p + ix)[ok]
                        num_r += np.bincount(idx, (wt * v.real)[ok], p ** 3)
                        num_i += np.bincount(idx, (wt * v.imag)[ok], p ** 3)
                        den += np.bincount(idx, (wt * w)[ok], p ** 3)
    num = (num_r + 1j * num_i).reshape(p, p, p)
    den = den.reshape(p, p, p)
    V = num / (den + wiener * den[den > 0].mean())
    big = np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(V))).real
    o = p // 2 - b // 2
    return big[o:o + b, o:o + b, o:o + b].astype(np.float32)


def rotate_2d(img: np.ndarray, psi_relion: float) -> np.ndarray:
    """A 2D reference as RELION's 2D projector shows it at rlnAnglePsi = psi: image(r) = ref(A^T r), A the Euler matrix
    of (0, 0, psi) restricted to x, y (cubic spline; the box centre b // 2 fixed)."""
    from scipy.ndimage import map_coordinates
    b = img.shape[-1]
    A = relion_matrix(0.0, 0.0, psi_relion)[0, :2, :2]
    c = np.arange(b) - b // 2
    yy, xx = np.meshgrid(c, c, indexing="ij")
    r = A.T @ np.stack([xx.ravel(), yy.ravel()])
    return map_coordinates(img, [r[1] + b // 2, r[0] + b // 2], order=3, cval=0.0).reshape(b, b)


def simulate_relion_2d(refs, cls, psi_relion, origin_a, ctf_rows, apix, kv=300.0, cs_mm=2.7, q0=0.1, noise=0.0,
                       seed=0):
    """RELION-convention 2D particles: ref[cls] at rlnAnglePsi, the CTF, moved by -origin, noise (x the signal's std)."""
    refs = np.asarray(refs, np.float64)
    b = refs.shape[-1]
    rot = np.stack([rotate_2d(refs[k], p) for k, p in zip(cls, psi_relion)])
    F = np.fft.rfft2(np.fft.ifftshift(rot, axes=(-2, -1)))
    ky, kx = _kgrid(b)
    ctf_rows = np.asarray(ctf_rows, np.float64)
    c = relion_ctf(kx / (b * apix), ky / (b * apix), ctf_rows[:, 0, None, None], ctf_rows[:, 1, None, None],
                   ctf_rows[:, 2, None, None], kv=kv, cs_mm=cs_mm, q0=q0, phase_deg=ctf_rows[:, 3, None, None])
    o = np.asarray(origin_a, np.float64) / apix
    sh = np.exp(2j * np.pi * (kx[None] * o[:, 0, None, None] + ky[None] * o[:, 1, None, None]) / b)
    img = np.fft.fftshift(np.fft.irfft2(F * c * sh, s=(b, b)), axes=(-2, -1))
    if noise > 0:
        img = img + noise * img.std() * np.random.default_rng(seed).normal(size=img.shape)
    return img.astype(np.float32)


# cryoSPARC alignments3D <-> RELION poses (the mapping documented in celeris/export.py)
def cs_pose_to_relion(pose_rotvec, shift_px, psize):
    """(A (n, 3, 3), rlnOrigin (n, 2) A) of cryoSPARC alignments3D pose / shift."""
    from scipy.spatial.transform import Rotation
    A = Rotation.from_rotvec(np.asarray(pose_rotvec, np.float64)).as_matrix().transpose(0, 2, 1)
    return A, np.asarray(shift_px, np.float64) * np.asarray(psize, np.float64).reshape(-1, 1)


def relion_to_cs_pose(A, origin_a, psize):
    from scipy.spatial.transform import Rotation
    return (Rotation.from_matrix(np.asarray(A, np.float64).transpose(0, 2, 1)).as_rotvec(),
            np.asarray(origin_a, np.float64) / np.asarray(psize, np.float64).reshape(-1, 1))


# ---------------------------------------------------------------------------------------------------------------------
# Comparisons

def soft_sphere(b: int, radius: float, edge: float = 3.0) -> np.ndarray:
    c = np.arange(b) - b // 2
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    return np.clip((radius + edge - r) / edge, 0, 1) if edge > 0 else (r <= radius).astype(float)


def masked_cc(a, b, mask=None) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.ones_like(a) if mask is None else np.asarray(mask, np.float64)
    a = (a - (a * m).sum() / m.sum()) * m
    b = (b - (b * m).sum() / m.sum()) * m
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def fsc(a, b, mask=None) -> np.ndarray:
    """Per-shell correlation of two maps (z, y, x), shells 0 .. n // 2 (denominator sqrt(p1) sqrt(p2))."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if mask is not None:
        a, b = a * mask, b * mask
    n = a.shape[0]
    A, B = np.fft.rfftn(a), np.fft.rfftn(b)
    f = np.fft.fftfreq(n) * n
    fz, fy, fx = np.meshgrid(f, f, np.arange(n // 2 + 1), indexing="ij")
    sh = np.round(np.sqrt(fx * fx + fy * fy + fz * fz)).astype(np.int64).ravel()
    keep = sh <= n // 2
    sh = sh[keep]
    cr = np.bincount(sh, (A * B.conj()).real.ravel()[keep], n // 2 + 1)
    pa = np.bincount(sh, (np.abs(A) ** 2).ravel()[keep], n // 2 + 1)
    pb = np.bincount(sh, (np.abs(B) ** 2).ravel()[keep], n // 2 + 1)
    return cr / np.maximum(np.sqrt(pa) * np.sqrt(pb), 1e-30)


def crossing_a(curve, box_a: float, thr: float) -> float | None:
    """Resolution (A) where a curve first falls below thr (from shell 1); None when it never does."""
    below = np.nonzero(np.asarray(curve)[1:] < thr)[0]
    return None if not len(below) else float(box_a / (below[0] + 1))


def compare_maps(a, b, apix: float, radius_px: float | None = None) -> dict:
    """FSC 0.5 / 0.143 crossings (None: above to Nyquist), the mean FSC in the outer half of the shells, and the
    correlation in a soft sphere (radius default 0.4 box)."""
    n = np.asarray(a).shape[0]
    m = soft_sphere(n, radius_px or 0.4 * n, 0.05 * n)
    c = fsc(a, b, m)
    return dict(cc=round(masked_cc(a, b, m), 5), fsc05_a=crossing_a(c, n * apix, 0.5),
                fsc0143_a=crossing_a(c, n * apix, 0.143), fsc_outer=round(float(c[n // 4:n // 2 + 1].mean()), 4),
                fsc_min=round(float(c[1:].min()), 4))


# ---------------------------------------------------------------------------------------------------------------------
# Reading files with RELION's / cryoSPARC's meaning (no Celeris code)

def _read_image(name: str, root: str) -> tuple:
    """(0-based slice, real path of the stack) of a RELION image name, relative names under root."""
    idx, _, path = name.partition("@")
    path = path[:-5] if path.endswith(":mrcs") else path               # (RELION's n@file.mrc:mrcs: a stack)
    return int(idx) - 1, os.path.realpath(path if os.path.isabs(path) else os.path.join(root, path))


def read_relion_set(star: str, root: str | None = None, rows=None) -> dict:
    """Images, poses and CTF of a RELION particles .star as RELION reads them (relion_reconstruct's columns)."""
    import mrcfile
    from celeris.star import read_star          # (the STAR text format only)
    b = read_star(star)
    df = b["particles"]
    if rows is not None:
        df = df.iloc[rows]
    opt = b.get("optics")
    root = root or os.path.dirname(os.path.abspath(star))
    g = df["rlnOpticsGroup"].astype(int).to_numpy() if "rlnOpticsGroup" in df else np.ones(len(df), int)
    og = {} if opt is None else {int(r.rlnOpticsGroup): r for r in opt.itertuples()}
    col = lambda name, dflt: np.array([float(getattr(og[k], name)) if k in og and hasattr(og[k], name) else  # noqa
                                       float(df[name].iloc[i]) if name in df else dflt for i, k in enumerate(g)])
    apix = col("rlnImagePixelSize", np.nan)
    files: dict = {}
    imgs, names = [], []
    for nm in df["rlnImageName"]:
        i, p = _read_image(nm, root)
        names.append(f"{i + 1:06d}@{p}")
        if p not in files:
            files[p] = mrcfile.mmap(p, permissive=True, mode="r")
        d = files[p].data
        imgs.append(np.asarray(d[i] if d.ndim == 3 else d, np.float32))
    for f in files.values():
        f.close()
    gcol = lambda c: df[c].to_numpy(float) if c in df else np.zeros(len(df))  # noqa: E731
    A = relion_matrix(gcol("rlnAngleRot"), gcol("rlnAngleTilt"), gcol("rlnAnglePsi"))
    return dict(images=np.stack(imgs), A=A, origin_a=np.stack([gcol("rlnOriginXAngst"), gcol("rlnOriginYAngst")], 1),
                ctf=np.stack([gcol("rlnDefocusU"), gcol("rlnDefocusV"), gcol("rlnDefocusAngle"),
                              gcol("rlnPhaseShift")], 1),
                apix=apix, kv=col("rlnVoltage", 300.0), cs_mm=col("rlnSphericalAberration", 2.7),
                q0=col("rlnAmplitudeContrast", 0.1),
                half=(df["rlnRandomSubset"].astype(int).to_numpy() - 1) if "rlnRandomSubset" in df else None,
                cls=(df["rlnClassNumber"].astype(int).to_numpy() - 1) if "rlnClassNumber" in df else None,
                names=names)


def read_cs_set(cs_path: str, project_dir: str | None = None, rows=None, images=True) -> dict:
    """The same of a cryoSPARC .cs (alignments3D poses, CTF fields, blob/sign applied: white protein)."""
    import mrcfile
    cs = np.load(cs_path)
    if rows is not None:
        cs = cs[rows]
    root = project_dir or os.path.dirname(os.path.abspath(cs_path))
    psize = cs["blob/psize_A"].astype(np.float64)
    # shifts are in pixels of alignments3D/psize_A (the sampling the alignment ran at), not necessarily the blob's
    apsize = cs["alignments3D/psize_A"].astype(np.float64) if "alignments3D/psize_A" in cs.dtype.names else psize
    A, o = cs_pose_to_relion(cs["alignments3D/pose"], cs["alignments3D/shift"], apsize) \
        if "alignments3D/pose" in cs.dtype.names else (None, None)
    out = dict(A=A, origin_a=o, apix=psize,
               ctf=np.stack([cs["ctf/df1_A"], cs["ctf/df2_A"], np.degrees(cs["ctf/df_angle_rad"]),
                             np.degrees(cs["ctf/phase_shift_rad"])], 1).astype(np.float64),
               kv=cs["ctf/accel_kv"].astype(np.float64), cs_mm=cs["ctf/cs_mm"].astype(np.float64),
               q0=cs["ctf/amp_contrast"].astype(np.float64),
               half=cs["alignments3D/split"].astype(int) if "alignments3D/split" in cs.dtype.names else None,
               uid=cs["uid"].astype(np.int64),
               names=[f"{int(i) + 1:06d}@{os.path.realpath(_abs(p.decode().lstrip('>'), root))}"
                      for i, p in zip(cs["blob/idx"], cs["blob/path"])])
    if images:
        files: dict = {}
        imgs = []
        sign = cs["blob/sign"].astype(np.float32) if "blob/sign" in cs.dtype.names else -np.ones(len(cs), np.float32)
        for i, p, s in zip(cs["blob/idx"], cs["blob/path"], sign):
            p = p.decode().lstrip(">")
            p = p if os.path.isabs(p) else os.path.join(root, p)
            if p not in files:
                files[p] = mrcfile.mmap(p, permissive=True, mode="r")
            d = files[p].data
            # cryoSPARC's blob/sign: -1 = the images as stored have white protein (celeris/export.py's documented
            # rule: "white protein: cryoSPARC -1"); +1 = dark, negated here
            imgs.append(np.asarray(d[int(i)] if d.ndim == 3 else d, np.float32) * (1.0 if s < 0 else -1.0))
        for f in files.values():
            f.close()
        out["images"] = np.stack(imgs)
    return out


def write_relion_star(path: str, s: dict, apix: float, kv: float, cs_mm: float, q0: float, box: int) -> str:
    """A RELION 3.1+ particles .star from a set dict (names, A, origin_a, ctf, half)."""
    import pandas as pd
    from celeris.star import write_star
    rot, tilt, psi = relion_angles(s["A"])
    df = pd.DataFrame(dict(rlnImageName=s["names"], rlnDefocusU=s["ctf"][:, 0], rlnDefocusV=s["ctf"][:, 1],
                           rlnDefocusAngle=s["ctf"][:, 2], rlnPhaseShift=s["ctf"][:, 3], rlnOpticsGroup=1,
                           rlnAngleRot=rot, rlnAngleTilt=tilt, rlnAnglePsi=psi, rlnOriginXAngst=s["origin_a"][:, 0],
                           rlnOriginYAngst=s["origin_a"][:, 1],
                           rlnRandomSubset=(np.asarray(s["half"]) + 1) if s.get("half") is not None else
                           (np.arange(len(s["names"])) % 2 + 1)))
    opt = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1], rlnVoltage=[kv],
                            rlnSphericalAberration=[cs_mm], rlnAmplitudeContrast=[q0], rlnImagePixelSize=[apix],
                            rlnImageSize=[box], rlnImageDimensionality=[2]))
    write_star(path, dict(optics=opt, particles=df))
    return path


def reconstruct_set(s: dict, half: int | None = None) -> np.ndarray:
    """reconstruct_relion of a set dict (one half: 0 / 1). One pixel size for all particles (refused otherwise); the
    CTF's scale, B-factor and higher-order optics are not modelled (the sets checked have none / zero)."""
    ap = np.atleast_1d(s["apix"]).astype(float)
    if np.ptp(ap) > 1e-4 * ap[0]:
        raise ValueError(f"particles at several pixel sizes ({ap.min():.4f}-{ap.max():.4f} A)")
    sel = np.arange(len(s["A"])) if half is None else np.flatnonzero(np.asarray(s["half"]) == half)
    pick = lambda v: v[sel] if np.ndim(v) else v  # noqa: E731
    return reconstruct_relion(s["images"][sel], s["A"][sel], s["origin_a"][sel], s["ctf"][sel],
                              float(np.atleast_1d(s["apix"])[0]), kv=pick(s["kv"]), cs_mm=pick(s["cs_mm"]),
                              q0=pick(s["q0"]))


# ---------------------------------------------------------------------------------------------------------------------
# Real-data arms

def _rows_by_name(names_a, names_b) -> np.ndarray:
    """Index into b of each name of a (slice + the stack's real path, as the readers write them), -1 when missing;
    a name twice in either list is refused (an ambiguous pairing)."""
    key = lambda nm: (int(nm.partition("@")[0]), nm.partition("@")[2])  # noqa: E731
    pos = {key(n): i for i, n in enumerate(names_b)}
    if len(pos) != len(names_b) or len({key(n) for n in names_a}) != len(names_a):
        raise ValueError("an image appears twice: no one-to-one pairing")
    return np.array([pos.get(key(n), -1) for n in names_a])


def metadata_diff(orig: dict, exp: dict) -> dict:
    """Largest differences, per particle matched by image, between an original set and its export."""
    k = _rows_by_name(orig["names"], exp["names"])
    ok = k >= 0
    o = {kk: (v[ok] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(ok) else v) for kk, v in orig.items()}
    e = {kk: (v[k[ok]] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(k) or
              isinstance(v, np.ndarray) and v.ndim and len(v) >= k.max() + 1 else v) for kk, v in exp.items()}
    du = np.abs(o["ctf"][:, 0] - e["ctf"][:, 0])
    dv = np.abs(o["ctf"][:, 1] - e["ctf"][:, 1])
    da = np.abs(((o["ctf"][:, 2] - e["ctf"][:, 2]) + 90) % 180 - 90)
    astig = np.abs(o["ctf"][:, 0] - o["ctf"][:, 1]) > 50             # (the angle of a round CTF has no meaning)
    out = dict(matched=int(ok.sum()), missing=int((~ok).sum()), defocus_u_a=float(du.max()), defocus_v_a=float(dv.max()),
               defocus_angle_deg=float(da[astig].max()) if astig.any() else 0.0,
               phase_deg=float(np.abs(o["ctf"][:, 3] - e["ctf"][:, 3]).max()),
               apix=float(np.abs(np.atleast_1d(o["apix"]) - np.atleast_1d(e["apix"])).max()),
               voltage_kv=float(np.abs(np.atleast_1d(o["kv"]) - np.atleast_1d(e["kv"])).max()),
               cs_mm=float(np.abs(np.atleast_1d(o["cs_mm"]) - np.atleast_1d(e["cs_mm"])).max()),
               q0=float(np.abs(np.atleast_1d(o["q0"]) - np.atleast_1d(e["q0"])).max()))
    if o.get("A") is not None and e.get("A") is not None:
        ang = rotation_angle_deg(o["A"], e["A"])
        out.update(rotation_deg_max=float(ang.max()), rotation_deg_median=float(np.median(ang)),
                   shift_a_max=float(np.abs(o["origin_a"] - e["origin_a"]).max()))
    if o.get("half") is not None:       # (an export that lost the halves: 0)
        out["half_same"] = 0.0 if e.get("half") is None else float(np.mean(np.asarray(o["half"]) ==
                                                                          np.asarray(e["half"])))
    if "images" in o and "images" in e:
        out["image_max_abs_diff"] = float(np.abs(o["images"] - e["images"]).max())
        out["image_sign_cc"] = masked_cc(o["images"][:50], e["images"][:50])
    return out


def _relion_reconstruct(rbin: str, star: str, out: str, half: int, root: str, log, maxres: float = 0.0) -> np.ndarray:
    """relion_reconstruct --ctf of one half set (--subset), padding 1 and --maxres (memory: the full box at padding 2
    in double precision is several GB at 288 px); the map as written."""
    import mrcfile
    cmd = [os.path.join(rbin, "relion_reconstruct"), "--i", star, "--o", out, "--ctf", "--subset", str(half),
           "--j", "8", "--pad", "1"] + (["--maxres", f"{maxres:.3f}"] if maxres else [])
    t0 = time.time()
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    log(f"relion_reconstruct half {half}: rc {r.returncode} ({time.time() - t0:.0f} s)")
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:] or r.stdout[-2000:])
    with mrcfile.open(out, permissive=True) as f:
        return np.asarray(f.data, np.float32)


def map_header(path: str) -> dict:
    """What Celeris reads of a map header and what a write by Celeris keeps (pixel size, origin, axes)."""
    import mrcfile
    import tempfile
    from celeris.maputil import mrc_axes_of, mrc_origin, read_mrc, write_mrc
    v, ap = read_mrc(path)
    with mrcfile.open(path, permissive=True, header_only=True) as f:
        h = f.header
        hv = (float(f.voxel_size.x), float(f.voxel_size.y), float(f.voxel_size.z))
        nstart = (int(h.nxstart), int(h.nystart), int(h.nzstart))
    o = mrc_origin(path, ap)
    with tempfile.TemporaryDirectory() as d:
        w = write_mrc(os.path.join(d, "w.mrc"), v, ap, origin_a=o)
        v2, ap2 = read_mrc(w)
        o2 = mrc_origin(w, ap2)
    return dict(shape=list(v.shape), header_voxel=hv, celeris_apix=ap, axes=list(mrc_axes_of(path)), nstart=nstart,
                origin_a=list(o), rewritten_apix_same=abs(ap2 - ap) < 1e-4,
                rewritten_origin_same=bool(np.allclose(o2, o, atol=1e-3)),
                rewritten_data_same=bool(np.array_equal(v2, v)))


def _import(work: str, path: str, log, sym: str = "C1"):
    """A new Celeris project in work/celeris with the file imported (ImportParticles, images read in place)."""
    from celeris.importparticles import ImportParticlesSettings, import_job, run_import
    from celeris.project import Project
    prj = Project(os.path.join(work, "celeris"))
    j = import_job(prj, ImportParticlesSettings(path=path, particle_a=0.0, sym=sym))
    run_import(prj, j, log=log)
    return prj, prj.job(j.id)


def fourier_crop_2d(images, m: int, batch: int = 128) -> np.ndarray:
    """Images (n, b, b), box centre b // 2, Fourier-cropped to m (exact down-sampling; the centre stays at m // 2), in
    batches (a whole set's complex spectra at once is several GB at 288 px)."""
    b = images.shape[-1]
    if m >= b:
        return np.asarray(images, np.float32)
    o = b // 2 - m // 2
    out = np.empty((len(images), m, m), np.float32)
    for i in range(0, len(images), batch):
        x = np.asarray(images[i:i + batch], np.float64)
        F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1))), axes=(-2, -1))[..., o:o + m, o:o + m]
        out[i:i + batch] = (np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F, axes=(-2, -1))), axes=(-2, -1)).real
                            * (m / b) ** 2)
    return out


def fourier_crop_3d(vol, m: int) -> np.ndarray:
    vol = np.asarray(vol, np.float64)
    b = vol.shape[0]
    if m >= b:
        return vol.astype(np.float32)
    F = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(vol)))
    o = b // 2 - m // 2
    F = F[o:o + m, o:o + m, o:o + m]
    return (np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(F))).real * (m / b) ** 3).astype(np.float32)


def cropped(s: dict, m: int) -> dict:
    """A set dict with its images Fourier-cropped to m and its pixel size scaled to match (poses, origins in A and
    the CTF are unchanged: the same physical frequencies)."""
    b = s["images"].shape[-1]
    if m >= b:
        return s
    return dict(s, images=fourier_crop_2d(s["images"], m), apix=np.atleast_1d(s["apix"]).astype(float) * b / m)


def _subset_file(a, rows, work) -> str:
    """The rows of the original file as a file of the same kind with absolute image paths (RELION: relative to
    --project-dir, default the star's folder; cryoSPARC: to --project-dir)."""
    is_cs = a.cmd == "cs3d"
    out = os.path.join(work, "original" + (".cs" if is_cs else ".star"))
    root = a.project_dir or os.path.dirname(os.path.abspath(a.cs if is_cs else a.star))
    if is_cs:
        cs = np.load(a.cs)[rows]
        cs = _with_path_len(cs, np.array([_abs(x.decode().lstrip(">"), root).encode() for x in cs["blob/path"]]))
        with open(out, "wb") as f:
            np.save(f, cs)
    else:
        from celeris.star import read_star, write_star
        b = read_star(a.star)
        df = b["particles"].iloc[rows].reset_index(drop=True)
        df["rlnImageName"] = [f"{nm.partition('@')[0]}@{_abs(nm.partition('@')[2], root)}" for nm in df["rlnImageName"]]
        b["particles"] = df
        write_star(out, b)
    return out


def run_3d(a, log) -> dict:
    """relion3d / cs3d (module docstring)."""
    import mrcfile
    from celeris import export as ex_
    os.makedirs(a.work, exist_ok=True)
    is_cs = a.cmd == "cs3d"
    rec = dict(case=a.case, arm=a.cmd, t=time.strftime("%Y-%m-%dT%H:%M:%S"))
    from celeris.maputil import read_mrc            # (MAPC / MAPR / MAPS applied: (z, y, x))
    halves, hap = zip(*(read_mrc(h) for h in (a.half1, a.half2)))
    rec["original_maps"] = [map_header(a.half1), map_header(a.half2)]
    if is_cs:
        n_all = len(np.load(a.cs, mmap_mode="r"))
    else:
        from celeris.star import read_star
        n_all = len(read_star(a.star)["particles"])
    rows = np.arange(n_all) if not a.subset or a.subset >= n_all else np.linspace(0, n_all - 1, a.subset).astype(int)
    sub = _subset_file(a, rows, a.work)
    rec["particles"], rec["particles_in_file"] = int(len(rows)), int(n_all)
    orig = read_cs_set(sub) if is_cs else read_relion_set(sub)
    box = orig["images"].shape[-1]
    apix = float(np.atleast_1d(orig["apix"])[0])
    m = min(box, a.crop)
    apix_c = apix * box / m
    rec.update(box=int(box), apix=apix, compared_box=int(m), compared_apix=round(apix_c, 4),
               compared_nyquist_a=round(2 * apix_c, 2))
    for h, ah in zip(halves, hap):
        if h.shape != (box,) * 3 or abs(ah - apix) > 1e-3 * apix:
            raise ValueError(f"an original half map is {h.shape} at {ah:.4f} A/px, the particles {box} px at "
                             f"{apix:.4f} A/px")
    halves = [fourier_crop_3d(h, m) for h in halves]
    ref = halves[0] + halves[1]
    oc = cropped(orig, m)
    maps = {}
    t0 = time.time()
    maps["independent_original"] = [reconstruct_set(oc, h) for h in (0, 1)]
    log(f"independent reconstruction of the original ({time.time() - t0:.0f} s)")
    t0 = time.time()
    prj, imp = _import(a.work, sub, log)
    rec["import_s"] = round(time.time() - t0, 1)
    star_out = ex_.export(prj, imp, "relion")
    cs_out = ex_.export(prj, imp, "cryosparc")
    exp_r = read_relion_set(star_out, prj.root)
    exp_c = read_cs_set(cs_out, prj.root)
    rec["metadata_relion_export"] = metadata_diff(orig, exp_r)
    rec["metadata_cryosparc_export"] = metadata_diff(orig, exp_c)
    del orig
    for nm, s in (("independent_relion_export", exp_r), ("independent_cryosparc_export", exp_c)):
        t0 = time.time()
        sc = cropped(s, m)
        maps[nm] = [reconstruct_set(sc, h) for h in (0, 1)]
        log(f"{nm} ({time.time() - t0:.0f} s)")
    del exp_r, exp_c
    try:
        from celeris import jobs
        from celeris.maputil import read_mrc
        from celeris.reconstruct import run_reconstruct
        rj = jobs.new_job(prj, "Reconstruct", {"particles": imp.params["particles"], "poses": imp.id},
                          dict(sharpen=False))
        t0 = time.time()
        run_reconstruct(prj, rj, log=lambda *x: None)
        rj = prj.job(rj.id)
        rec["celeris_reconstruct_s"] = round(time.time() - t0, 1)
        rec["celeris_map_header"] = map_header(rj.find("map_nomask.mrc"))
        maps["celeris_reconstruct"] = [fourier_crop_3d(read_mrc(rj.find(f"half{h}_unfil.mrc"))[0], m) for h in (1, 2)]
    except Exception as e:                                  # (recorded; the other arms are still compared)
        rec["celeris_reconstruct_error"] = repr(e)[:500]
    if a.relion_bin:
        rdir = os.path.join(a.work, "relion")
        os.makedirs(rdir, exist_ok=True)
        orig_star = sub
        if is_cs:                       # relion_reconstruct reads the images as stored: the original's as read here
            orig_star = _white_stacks(oc, rdir, apix_c, m)
        for nm, st in (("relion_reconstruct_original", orig_star), ("relion_reconstruct_relion_export", star_out)):
            try:
                maps[nm] = [fourier_crop_3d(_relion_reconstruct(a.relion_bin, os.path.abspath(st),
                                                                os.path.join(rdir, f"{nm}_h{h}.mrc"), h,
                                                                os.path.dirname(os.path.abspath(st)), log,
                                                                maxres=2 * apix_c), m) for h in (1, 2)]
            except RuntimeError as e:               # (RELION refused the file: recorded, a failed round trip)
                rec[f"{nm}_error"] = str(e).strip().splitlines()[-1][:300] if str(e).strip() else repr(e)
    rec["maps"] = {}
    for nm, (h1, h2) in maps.items():
        r = dict(vs_original_half1=compare_maps(h1, halves[0], apix_c),
                 vs_original_half2=compare_maps(h2, halves[1], apix_c),
                 sum_vs_original_sum=compare_maps(h1 + h2, ref, apix_c), own_halves=compare_maps(h1, h2, apix_c))
        for other in ("independent_original", "relion_reconstruct_original"):
            if other in maps and other != nm:
                r[f"vs_{other}"] = compare_maps(h1 + h2, maps[other][0] + maps[other][1], apix_c)
        rec["maps"][nm] = r
    io = maps["independent_original"]
    rec["hand_control"] = compare_maps(io[0][::-1] + io[1][::-1], ref, apix_c)
    return rec


def _abs(p: str, root: str) -> str:
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(root, p))


def _with_path_len(cs: np.ndarray, paths: np.ndarray) -> np.ndarray:
    dt = [(n, f"S{max(len(x) for x in paths) + 1}") if n == "blob/path" else (n, cs.dtype.fields[n][0])
          for n in cs.dtype.names]
    out = np.zeros(len(cs), dt)
    for n in cs.dtype.names:
        out[n] = paths if n == "blob/path" else cs[n]
    return out


def _white_stacks(s: dict, d: str, apix: float, box: int) -> str:
    """The set's images (white protein, as read) in one stack + a RELION star of its poses for relion_reconstruct."""
    import mrcfile
    stack = os.path.join(d, "original_white.mrcs")
    with mrcfile.new(stack, overwrite=True) as f:
        f.set_data(np.asarray(s["images"], np.float32))
        f.voxel_size = apix
    t = dict(s, names=[f"{i + 1:06d}@original_white.mrcs" for i in range(len(s["images"]))])
    return write_relion_star(os.path.join(d, "original_white.star"), t, apix, float(s["kv"][0]), float(s["cs_mm"][0]),
                             float(s["q0"][0]), box)


def run_cs2d(a, log) -> dict:
    """cs2d (module docstring)."""
    import mrcfile
    import torch
    sys.path.insert(0, HERE)
    import evaluate_cs
    import evaluate_frc
    from celeris import gpu
    from celeris.cli import write_outputs
    from celeris.engine import Classifier2D, Params
    from celeris.sources import CryosparcSource
    os.makedirs(a.work, exist_ok=True)
    rec = dict(case=a.case, arm="cs2d", t=time.strftime("%Y-%m-%dT%H:%M:%S"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with mrcfile.open(a.classes, permissive=True) as f:
        cs_classes, cs_apix = np.asarray(f.data, np.float32), float(f.voxel_size.x)
    e = evaluate_cs.evaluate(a.cs, a.per_class, a.diameter, 0, a.project_dir, dev=dev, averages=True)
    src0 = CryosparcSource(a.cs, a.project_dir)
    rows = []
    for k, img in e["averages"].items():
        rows.append(dict(cls=k, cc=round(_cc_resampled(img, cs_classes[k], src0.apix, cs_apix, a.diameter), 4),
                         cc_mirror=round(_cc_resampled(img[:, ::-1], cs_classes[k], src0.apix, cs_apix, a.diameter),
                                         4)))
    rec["cryosparc_classes_vs_evaluate_cs"] = _summ(rows)
    # Celeris 2D on the same particles, its outputs rebuilt from what it exported
    src = CryosparcSource(a.cs, a.project_dir)
    if a.subset and a.subset < src.N:
        src.subset(np.linspace(0, src.N - 1, a.subset).astype(int))
    p = Params(n_classes=a.k, diameter_a=a.diameter, seed=0)
    t0 = time.time()
    clf = Classifier2D(src, p, devices=[gpu.default()], log=lambda *x: None)
    clf.run()
    rec["celeris_class2d_s"] = round(time.time() - t0, 1)
    out = os.path.join(a.work, "class2d")
    write_outputs(out, clf, src, a.cs, particles="full")
    with mrcfile.open(os.path.join(out, "classes.mrcs"), permissive=True) as f:
        cel = np.asarray(f.data, np.float32)
        cel_apix = float(f.voxel_size.x)
    e2 = evaluate_cs.evaluate(os.path.join(out, "particles.cs"), a.per_class, a.diameter, 0, a.project_dir, dev=dev,
                              averages=True)
    rows = [dict(cls=k, cc=round(_cc_resampled(img, cel[k], src.apix, cel_apix, a.diameter), 4),
                 cc_mirror=round(_cc_resampled(img[:, ::-1], cel[k], src.apix, cel_apix, a.diameter), 4))
            for k, img in e2["averages"].items()]
    rec["celeris_classes_vs_its_cs_export"] = _summ(rows)
    rec["celeris_cs_export_frc"] = dict(weighted_a=round(e2["frc_weighted_a"], 2), median_a=round(e2["frc_median_a"], 2))
    res, pops, ks, avg = evaluate_frc.rebuild(os.path.join(out, "particles.star"), a.project_dir, a.diameter, 20,
                                              device=dev, averages=True)
    rows = [dict(cls=k - 1, cc=round(_cc_resampled(img, cel[k - 1], src.apix, cel_apix, a.diameter), 4))
            for k, img in avg.items()]
    rec["celeris_classes_vs_its_star_export"] = _summ(rows)
    rec["celeris_star_export_frc"] = dict(weighted_a=round(float(np.average(res, weights=pops)), 2))
    return rec


def _summ(rows: list) -> dict:
    cc = np.array([r["cc"] for r in rows])
    return dict(classes=len(rows), cc_min=round(float(cc.min()), 4), cc_median=round(float(np.median(cc)), 4),
                rows=rows)


def _cc2(a, b, diameter, e=None) -> float:
    n = a.shape[-1]
    c = np.arange(n) - n // 2
    yy, xx = np.meshgrid(c, c, indexing="ij")
    return masked_cc(a, b, (np.sqrt(xx * xx + yy * yy) <= 0.45 * n).astype(float))


def _cc_resampled(img, cls_img, apix, cls_apix, diameter) -> float:
    """Correlation of a rebuilt average (input box, apix) with a class image (cls_apix): the rebuilt one Fourier-cropped
    to the class image's box; the two must span the same field of view (refused otherwise)."""
    n, m = img.shape[-1], cls_img.shape[-1]
    if abs(n * apix - m * cls_apix) > 0.01 * n * apix or m > n:
        raise ValueError(f"fields of view differ: {n} x {apix:.4f} A vs {m} x {cls_apix:.4f} A")
    if n != m:
        F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))
        o = n // 2 - m // 2
        img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F[o:o + m, o:o + m]))).real
    return _cc2(img, cls_img, diameter)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("relion3d", "cs3d", "cs2d"):
        p = sp.add_parser(nm)
        p.add_argument("--case", required=True)
        p.add_argument("--work", required=True)
        p.add_argument("--out", default="")
        if nm == "relion3d":
            p.add_argument("--star", required=True)
        else:
            p.add_argument("--cs", required=True)
        p.add_argument("--project-dir", default=None, help="RELION: the folder image names are relative to "
                                                           "(default the star's); cryoSPARC: the project folder")
        if nm in ("relion3d", "cs3d"):
            p.add_argument("--half1", required=True)
            p.add_argument("--half2", required=True)
            p.add_argument("--relion-bin", default="")
            p.add_argument("--crop", type=int, default=96, help="maps compared at this box (Fourier crop)")
        else:
            p.add_argument("--classes", required=True)
            p.add_argument("--per-class", type=int, default=500)
            p.add_argument("--diameter", type=float, default=160.0)
            p.add_argument("--k", type=int, default=20)
        p.add_argument("--subset", type=int, default=0)
    a = ap.parse_args(argv)
    log = lambda m: print(f"[interop] {m}", flush=True)  # noqa: E731
    sys.path.insert(0, HERE)
    from public_record import public_arguments
    t0 = time.time()
    rec = run_cs2d(a, log) if a.cmd == "cs2d" else run_3d(a, log)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["arguments"] = public_arguments(a, case=a.case)
    txt = json.dumps(rec, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

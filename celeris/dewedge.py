# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoDewedge job ("Fill the missing wedge"): self-supervised missing-wedge correction and denoising of tomograms from
their two half tomograms, after DeepDeWedge (Wiedemann & Heckel 2024), which joins IsoNet's wedge filling (Liu et al.
2022) with Noise2Noise on half tomograms (Lehtinen et al. 2018; cryoCARE: Buchholz et al. 2019). Written from the
papers' text, not their code.

The problem. A tilt series covers only the tilt range (about +-60 deg): in Fourier space every tilt image gives one
central plane perpendicular to its beam direction n_t, and the components between the planes of the extreme tilts -
the missing wedge, around the beam axis z when the tilt axis is y - are never measured. Weighted back-projection
leaves them at zero: objects are elongated in z and surfaces perpendicular to the tilt axis's normal fade.

Data. Two half tomograms v0, v1 of the same specimen with independent noise (TomoReconstruct's from the even / odd
frame sums, or from the even / odd tilts: `half_split` tilts), in units of one half's noise (denoise.normalise_pair).
Each has its measured region M (the wedge mask, `measured_mask`: a frequency k is measured when a tilt plane
passes through its direction - min_t k.n_t <= 0 <= max_t k.n_t over the tilts' beam directions, which lie on an arc
of < 180 deg, so a sign change means a plane sweeps through k - or lies within half a Fourier voxel of one plane).
The beam directions are the tilt matrices' third rows (tomo_pick.TiltTransfer.of), so a per-tilt axis and x tilt
are in it (tests: a reconstruction from tilts -30 .. +60 with a 12 deg x tilt). Halves of the even / odd frames share
M and the signal at every frequency. Halves of the even / odd tilts each have their own M (the second half lacks the
extreme tilts: `Tomograms.half_normals`) and share signal only below the frequency where neighbouring tilts' planes
overlap: `shared_band` measures that band (kcut, their shell correlation), the loss is limited to it and the filled
tomogram takes the raw one's components above it (`band_join`).

Model fitting (DeepDeWedge's steps, each written as the paper states it):
  1. Sub-tomogram pairs (v0_i, v1_i) at the same places in both halves: cubes of patch_px voxels on a grid of half a
     cube, the content_fraction with the largest covariance between the two halves kept (that covariance is the
     signal power, free of noise: our choice of the "enough sample" mask).
  2. Each time a pair is used: a rotation R drawn uniformly from SO(3), applied to both cubes (cut with the margin a
     turned cube needs, `cut_size`: of the cube's parity, so that R = I samples whole voxels, trilinear); the input gets the missing wedge once more, in the fixed frame:
     x = F^-1(M F(R v0_i)) - it then lacks M^C and R M^C - and the target is y = R v1_i, measured on M_R = R M.
     Loss (the paper's eq. 2), on the Fourier components the target has:
         l = || (M M_R + 2 M^C M_R) F(f(x) - y) ||^2
     M M_R: both measured, Noise2Noise denoising; M^C M_R: removed from the input but measured in the target - the
     network learns to fill a missing wedge from data that has it (wedge_factor = the 2, squared in the norm). The
     target's own wedge never enters. Which half is the input is drawn at random (our choice: the halves are
     exchangeable).
  3. Missing-wedge update (the paper's eq. 3), `n_updates` times during the training: the inputs' missing wedge is
     replaced by the network's prediction, v0 <- F^-1(M F(v0) + M^C F(f(.))), so that the turned training inputs come
     closer to what the network sees at the end (one wedge). Targets are never updated (their wedge is outside the
     loss). We apply it to the whole input tomograms (one FFT each), not cube by cube, and the network gets the RAW
     half, f(v0_raw): the input the training gives it at R = I (M F(v0) never changes). With f(v0) of the updated input,
     as the equation reads, our residual network passed the previous fill through and added its own: the fill grew
     with every update (a fixed network: wedge power 0.09 -> 4.6 x the truth's over 9 updates) and the written output
     was worse than without updates.
Inference: each half tomogram (unchanged) through the network, tiled with overlap (denoise.apply_net), the two
averaged (the paper's step 3; `inference` full: the full tomogram as f / 2 in half-noise units instead).

What it measures (summary `heldout`, `isotropy`; figures dewedge_<series>.png, dewedge_training.png):
  held out   a strip of each training tomogram (the last eighth in y, at least one turned cube wide) is never trained
             on; its cubes (all of them, unranked) are split in two: one part chooses the checkpoint, the other is
             scored - at fixed rotations, the same task as the training: the prediction from the input half with the
             extra wedge, against the other half (independent noise): shell correlation in M^C M_R (wedge_cc - the
             raw input is zero there: what the network filled agrees with data it never saw) and in M M_R against the
             raw input's (measured_cc: the denoising); per band one correlation from the band's summed powers.
  isotropy   per tomogram, the power in the missing wedge against the measured region at 1/100 - 1/(4 voxels) (raw
             ~0), and the correlation of the two halves' dewedged outputs in the wedge (a sanity check only: both
             came from one network, so it is no resolution and no evidence on its own).

Units and use: the output is in half-noise units (mean 0), for looking, picking by eye and segmentation (the tomogram
page's Raw / Denoised / Dewedged switch, MembraneSegment). What the network puts in the missing wedge is a prediction,
not data: no particle, extraction, refinement or reconstruction job takes it (holds nothing). MembraneSegment on it
labels its areas, meshes and wedge shares as including predicted density (`wedge_filled`, its wedge_note). TomoPick
`tomogram` wedge_filled searches it for positions, with the cut-off from a phase-randomised copy (its noise is
correlated over many voxels: the search-size cut-off does not hold).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu
from .jobspec import params_of, settings_of
from .project import Job, Project, logged, on_job_gpu

NET_FILE = "dewedge_net.pt"
NET_VERSION = 1
LR = 3e-4                   # Adam (denoise.LR: 1e-3 diverged on 3D Noise2Noise; DeepDeWedge uses 4e-4)
WARM_STEPS = 200            # learning-rate warm-up
GRAD_CLIP = 1.0
MIN_STEPS, MAX_STEPS = 100, 50000
VAL_CUBES = 32              # held-out cubes (fixed rotations) for the loss curve and the scores
TURN_MARGIN = math.sqrt(3.0)    # a turned cube of p samples a ball of p sqrt(3) / 2: cut that much
PROGRESS_S = 30.0
UPDATE_SHARE = 0.3          # the wedge updates take at most this share of the training time (each passes every
                            # training tomogram's halves through the network: 4 tomograms of 874 x 844 x 300 took 319 s
                            # an update on an RTX PRO 4000 Blackwell); fewer updates when they would take more


# --------------------------------------------------------------------------------------------- wedge geometry
def _kvec(shape, dev) -> torch.Tensor:
    """Frequencies (cycles / voxel) of an rfftn grid of a (nz, ny, nx) array as (nz, ny, nx // 2 + 1, 3) (x, y, z)."""
    kz = torch.fft.fftfreq(shape[0], device=dev)
    ky = torch.fft.fftfreq(shape[1], device=dev)
    kx = torch.fft.rfftfreq(shape[2], device=dev)
    Z, Y, X = torch.meshgrid(kz, ky, kx, indexing="ij")
    return torch.stack([X, Y, Z], -1)


def measured_from_dots(d: torch.Tensor, tol: float) -> torch.Tensor:
    """d (..., T) = k . n_t: measured where a tilt plane passes through k's direction (the dots change sign over the
    tilts, whose normals lie on one arc) or lies within tol of k; k = 0 is measured."""
    lo, hi = d.min(-1).values, d.max(-1).values
    return ((lo <= 0) & (hi >= 0)) | (d.abs().min(-1).values <= tol)


def measured_mask(shape, normals, dev="cpu", tol: float | None = None) -> torch.Tensor:
    """The Fourier components (rfftn grid of shape, bool) a tilt series measured, from the beam directions `normals`
    (T, 3: x, y, z in the tomogram's frame). tol (cycles / voxel): half a Fourier voxel of the longest axis."""
    n = torch.as_tensor(np.asarray(normals, np.float32), device=dev)
    tol = 0.5 / max(shape) if tol is None else tol
    out = torch.empty((shape[0], shape[1], shape[2] // 2 + 1), dtype=torch.bool, device=dev)
    ky = torch.fft.fftfreq(shape[1], device=dev)
    kx = torch.fft.rfftfreq(shape[2], device=dev)
    kz = torch.fft.fftfreq(shape[0], device=dev)
    Y, X = torch.meshgrid(ky, kx, indexing="ij")
    base = X[..., None] * n[:, 0] + Y[..., None] * n[:, 1]                 # (ny, nxh, T)
    for z in range(shape[0]):                                            # plane by plane: (ny, nxh, T) at a time
        out[z] = measured_from_dots(base + kz[z] * n[:, 2], tol)
    return out


def turned_masks(kv: torch.Tensor, normals: torch.Tensor, R: torch.Tensor, tol: float) -> torch.Tensor:
    """M_R for a batch of rotations: k measured in R v (F[R v](k) = F[v](R^T k), so k . (R n_t)); kv (..., 3) of the
    cube's grid, R (B, 3, 3) -> (B, ...) bool."""
    rn = torch.einsum("bij,tj->bti", R, normals)                          # (B, T, 3)
    d = torch.einsum("...c,btc->b...t", kv, rn)
    return measured_from_dots(d, tol)


def series_normals(ts_set, i: int) -> np.ndarray:
    """Beam directions (T, 3; x, y, z) of series i's enabled tilts in its tomogram's frame (tomo_pick.TiltTransfer)."""
    _, A, _ = ts_set.geometry(i)
    return np.asarray(A[:, 2, :], np.float64)


def random_rotations(n: int, rng: np.random.Generator) -> np.ndarray:
    """n rotation matrices uniform on SO(3) (unit quaternions from 4 Gaussians)."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1).astype(np.float32)


def turn_cubes(big: torch.Tensor, R: torch.Tensor, p: int) -> torch.Tensor:
    """out(o) = big(R^T o) about the cubes' centres: big (B, 1, L, L, L) -> (B, 1, p, p, p), trilinear."""
    B, L = big.shape[0], big.shape[-1]
    o = (torch.arange(p, device=big.device, dtype=torch.float32) - (p - 1) / 2)
    Z, Y, X = torch.meshgrid(o, o, o, indexing="ij")
    d = torch.stack([X, Y, Z], -1).reshape(-1, 3)                           # (p^3, 3) x, y, z
    src = torch.einsum("nj,bjk->bnk", d, R.to(big.device, torch.float32))   # (R^T d)^T = d^T R
    grid = (src * (2.0 / L)).reshape(B, p, p, p, 3)
    return F.grid_sample(big, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def _cut(vol: torch.Tensor, centres: np.ndarray, L: int) -> torch.Tensor:
    """Cubes of L voxels about integer centres (B, 3: z, y, x) from vol (nz, ny, nx), edges repeated -> (B, 1, L, L, L)
    float32 on vol's device."""
    out = []
    h = L // 2
    for c in centres:
        v, edge = vol, []
        for ax, (ci, n) in enumerate(zip(c, vol.shape)):   # axes inside: a view (no copy of whole planes)
            lo = int(ci) - h
            if 0 <= lo and lo + L <= n:
                v = v.narrow(ax, lo, L)
            else:
                edge.append((ax, lo, n))
        for ax, lo, n in edge:                               # axes at an edge: repeated, on the small block
            v = v.index_select(ax, torch.arange(lo, lo + L, device=vol.device).clamp(0, n - 1))
        out.append(v)
    return torch.stack(out)[:, None].float()


def _herm(shape_r, dev) -> torch.Tensor:
    """Weights of an rfftn grid's last axis so a sum over it is the full spectrum's (2 except kx = 0 and Nyquist)."""
    n = shape_r
    w = torch.full((n // 2 + 1,), 2.0, device=dev)
    w[0] = 1.0
    if n % 2 == 0:
        w[-1] = 1.0
    return w


# --------------------------------------------------------------------------------------------- the data
class Volumes:
    """The training tomograms: per tomogram the two raw halves (half-noise units, float16), the inputs (updated by the
    missing-wedge update), each half's beam directions (`normals`: one array for both, or a pair - halves from the
    even / odd tilts each have their own tilts) and the band the halves share (`kcut`, cycles / voxel; None: all);
    cube centres for training and the held-out strip's cubes, split into a selection part (the checkpoint) and a
    report part (the scores)."""

    def __init__(self, halves: list, normals: list, dev, patch: int, content_fraction: float = 0.5,
                 seed: int = 0, hold_out: bool = True, log=print, kcut: list | None = None):
        from .engine import gpu_free
        self.dev, self.p = dev, int(patch)
        self.L = cut_size(self.p)
        nbytes = sum(4 * h[0].numel() * 2 for h in halves)
        self.where = dev if (not gpu.is_gpu(dev)) or nbytes < 0.4 * gpu_free(dev) else torch.device("cpu")
        self.raw = [(a.to(self.where, torch.float16), b.to(self.where, torch.float16)) for a, b in halves]
        self.inp = [(a.clone(), b.clone()) for a, b in self.raw]
        self.normals = [tuple(torch.as_tensor(np.asarray(x, np.float32), device=dev) for x in half_pair(n))
                        for n in normals]
        self.kcut = list(kcut) if kcut is not None else [None] * len(self.raw)
        self.rng = np.random.default_rng(seed)
        self.train, val, self.strips = [], [], []
        for k, (a, b) in enumerate(self.raw):
            tr, va, strip = self._centres(k, a, b, content_fraction, hold_out)
            self.train += [(k, c) for c in tr]
            val += [(k, c) for c in va]
            self.strips.append(strip)
        self.internal = not val
        if self.internal:                            # nothing held out (a small tomogram): the curve in-sample
            val = list(self.train[:2 * VAL_CUBES])
        sel, rep = self._split(val)
        self.shared_cubes = not (sel and rep)        # no room for two parts apart: the report part is the selection
        if self.shared_cubes:
            sel = rep = val
        spread = lambda v: v[::max(1, len(v) // VAL_CUBES)][:VAL_CUBES]    # evenly over the tomograms' strips
        self.val_select, self.val_report = spread(sel), spread(rep)
        self.val = val
        log(f"[dewedge] {len(self.train)} training cubes of {self.p} voxels (cut at {self.L}) in {len(self.raw)} "
            f"tomograms, {len(val)} held out" + (" (in-sample: no strip fits)" if self.internal else "")
            + ("" if self.where == dev else "; tomograms on the host"))

    def _split(self, val):
        """The held-out cubes in two parts that share no voxel of their cut blocks: in each tomogram the cubes left of
        its strip's middle in x by at least half a block, and those right of it by as much."""
        sel, rep = [], []
        for k in sorted({k for k, _ in val}):
            xs = np.array([c[2] for kk, c in val if kk == k])
            mid = 0.5 * (xs.min() + xs.max())
            for kk, c in val:
                if kk == k and c[2] <= mid - self.L / 2:
                    sel.append((kk, c))
                elif kk == k and c[2] >= mid + self.L / 2:
                    rep.append((kk, c))
        return sel, rep

    def _centres(self, k, a, b, frac, hold_out):
        p, L = self.p, self.L
        shp = a.shape
        cut = shp[1]                                 # y below cut trains, the strip above it is held out
        strip = 0
        if hold_out:
            strip = max(shp[1] // 8, L + 4)
            if strip <= shp[1] // 3 and shp[1] - strip - L // 2 > p // 2:
                cut = shp[1] - strip
            else:
                strip = 0

        def axis(n, lo, hi):                         # centres p / 2 apart, the cube inside [lo, hi)
            if hi - lo <= p:
                return [max(lo, min(hi - 1, (lo + hi) // 2))]
            return list(range(lo + p // 2, hi - p // 2 + 1, max(1, p // 2)))
        zs = axis(shp[0], 0, shp[0])
        xs = axis(shp[2], 0, shp[2])
        ys = [y for y in axis(shp[1], 0, cut) if y + L // 2 <= cut or not strip]
        cand = np.array([(z, y, x) for z in zs for y in ys for x in xs], np.int64)
        score = self._covariance(a, b, cand)
        keep = max(1, int(round(frac * len(cand))))
        order = np.argsort(-score)
        tr = cand[order[:keep]]
        va = np.zeros((0, 3), np.int64)
        if strip:                                    # every cube of the strip, unranked: no choice made on the data
            yv = cut + strip // 2
            va = np.array([(z, yv, x) for z in zs for x in xs], np.int64)
        return tr, va, strip

    def _covariance(self, a, b, cand) -> np.ndarray:
        """Covariance of the two halves in each p-cube: the signal's power there (the noise is independent)."""
        out = np.empty(len(cand))
        for i in range(0, len(cand), 64):
            ca = _cut(a, cand[i:i + 64], self.p).to(self.dev)
            cb = _cut(b, cand[i:i + 64], self.p).to(self.dev)
            ca = ca - ca.mean((2, 3, 4), keepdim=True)
            cb = cb - cb.mean((2, 3, 4), keepdim=True)
            out[i:i + 64] = (ca * cb).mean((1, 2, 3, 4)).cpu().numpy()
        return out

    def cubes(self, items, R: np.ndarray, which: str = "inp", swap=None) -> tuple:
        """(input, target, R, tomogram per item, input half per item) of the items (k, centre): input from `which`
        ('inp' updated / 'raw'), target the other raw half, both turned by R; swap[i] = 1: half 2 is the input."""
        xs, ys, ks, ss = [], [], [], []
        for i, (k, c) in enumerate(items):
            s = int(swap[i]) if swap is not None else 0
            src = (self.inp if which == "inp" else self.raw)[k][s]
            tgt = self.raw[k][1 - s]
            xs.append(_cut(src, c[None], self.L))
            ys.append(_cut(tgt, c[None], self.L))
            ks.append(k)
            ss.append(s)
        Rt = torch.as_tensor(R, device=self.dev)
        x = turn_cubes(torch.cat(xs).to(self.dev), Rt, self.p)
        y = turn_cubes(torch.cat(ys).to(self.dev), Rt, self.p)
        return x, y, Rt, ks, ss


def half_pair(n) -> tuple:
    """(half 1's, half 2's) from one array / mask (both halves from the same tilts) or a tuple of two."""
    return tuple(n) if isinstance(n, tuple) else (n, n)


def cut_size(p: int) -> int:
    """The side of the block a turned cube of p is cut from: p sqrt(3) + 2, of p's parity, so that the unturned cube
    lands on whole voxels (an odd block for an even cube sampled every voxel half-way: a 2 x 2 x 2 average)."""
    L = int(math.ceil(p * TURN_MARGIN)) + 2
    return L + ((L - p) % 2)


class Task:
    """The cube's Fourier grid, its fixed-frame wedges M (per half's normals) and the loss weights."""

    def __init__(self, p: int, dev, wedge_factor: float = 2.0):
        self.p, self.dev = p, dev
        self.kv = _kvec((p, p, p), dev)
        self.k = torch.sqrt((self.kv ** 2).sum(-1))
        self.tol = 0.5 / p
        self.herm = _herm(p, dev)
        self.f2 = float(wedge_factor) ** 2
        self._M = {}

    def M(self, normals: torch.Tensor) -> torch.Tensor:
        key = id(normals)
        if key not in self._M:
            d = torch.einsum("...c,tc->...t", self.kv, normals)
            self._M[key] = measured_from_dots(d, self.tol)
        return self._M[key]

    def with_wedge(self, x: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        """x (B, 1, p, p, p) with the components outside M (a (p, p, p//2+1) or (B, 1, ...) mask) set to zero."""
        X = torch.fft.rfftn(x, dim=(-3, -2, -1))
        return torch.fft.irfftn(X * M.to(X.dtype), s=(self.p,) * 3, dim=(-3, -2, -1))

    def masks(self, vols: Volumes, ks, ss, R) -> tuple[torch.Tensor, torch.Tensor]:
        """(M of the input half per item, M_R of the target half per item - limited to the band the two halves share
        when the tomogram has one, `kcut`) as (B, 1, p, p, p//2+1) bool."""
        Ms, MRs = [], []
        for i, (k, s) in enumerate(zip(ks, ss)):
            n_in, n_tg = vols.normals[k][s], vols.normals[k][1 - s]
            Ms.append(self.M(n_in))
            mr = turned_masks(self.kv, n_tg, R[i:i + 1], self.tol)[0]
            if vols.kcut[k] is not None:
                mr = mr & (self.k <= vols.kcut[k])
            MRs.append(mr)
        return torch.stack(Ms)[:, None], torch.stack(MRs)[:, None]

    def loss(self, pred: torch.Tensor, y: torch.Tensor, M: torch.Tensor, MR: torch.Tensor) -> torch.Tensor:
        """|| (M M_R + 2 M^C M_R) F(pred - y) ||^2 per voxel (unitary FFT; the full spectrum's sum)."""
        E = torch.fft.rfftn(pred.float() - y.float(), dim=(-3, -2, -1), norm="ortho")
        w = MR.float() * (M.float() + self.f2 * (~M).float()) * self.herm
        return (w * (E.real ** 2 + E.imag ** 2)).sum() / (pred.shape[0] * self.p ** 3)


# --------------------------------------------------------------------------------------------- training
def _autocast(dev):
    return torch.autocast(dev.type if gpu.is_gpu(dev) else "cpu", dtype=torch.float16, enabled=gpu.is_gpu(dev))


def _val_set(vols: Volumes, task: Task, seed: int, part: str = "select"):
    """Fixed batches of held-out cubes (raw halves, fixed rotations and directions): `part` select (the checkpoint's
    choice) or report (the scores) - disjoint cubes."""
    rng = np.random.default_rng(seed + (1000 if part == "select" else 2000))
    items = vols.val_select if part == "select" else vols.val_report
    R = random_rotations(len(items), rng)
    swap = rng.integers(0, 2, len(items))
    out = []
    for i in range(0, len(items), 4):
        x, y, Rt, ks, ss = vols.cubes(items[i:i + 4], R[i:i + 4], "raw", swap[i:i + 4])
        M, MR = task.masks(vols, ks, ss, Rt)
        out.append((task.with_wedge(x, M), y, M, MR))
    return out


def fill_wedge(raw: torch.Tensor, pred: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """The paper's eq. 3: the measured components of raw, the network's elsewhere (whole tomograms; float32)."""
    s = tuple(raw.shape)
    A = torch.fft.rfftn(raw.float())
    Bp = torch.fft.rfftn(pred.float().to(A.device))
    m = M.to(A.device)
    out = torch.fft.irfftn(torch.where(m, A, Bp), s=s)
    del A, Bp
    return out


def update_wedges(net, vols: Volumes, masks: list, dev, log=print) -> float:
    """Every training input tomogram's missing wedge from the network (eq. 3); returns the seconds it took.

    The network sees the RAW half, not the current input: an input the training gives it at R = I is M F(input) =
    M F(raw) (the measured part never changes), and a residual network applied to an input that already holds a fill
    passes it through and adds its own - the fill grew with every update (a fixed network on the test phantom: wedge
    power 0.09 -> 4.6 x the truth's over 9 updates) and the written output got worse than with no update at all."""
    from .denoise import apply_net
    t0 = time.time()
    for k in range(len(vols.inp)):
        new = []
        for s in (0, 1):
            m = half_pair(masks[k])[s]
            pred = apply_net(net, vols.raw[k][s], dev)
            f = None
            try:
                f = fill_wedge(vols.raw[k][s].to(dev), pred.to(dev), m.to(dev))
            except Exception as e:               # noqa: BLE001 - out of GPU memory only (gpu.device_oom)
                if not gpu.device_oom(e):
                    raise
            if f is None:                        # (out of the except block: the failed attempt's tensors freed)
                gpu.release_after_oom()
                f = fill_wedge(vols.raw[k][s].cpu(), pred, m.cpu())
            new.append(f.to(vols.where, torch.float16))
            del pred, f
        vols.inp[k] = tuple(new)
    return time.time() - t0


def train(net, vols: Volumes, masks: list, dev, batch: int, time_s: float, steps: int = 0, n_updates: int = 0,
          wedge_factor: float = 2.0, seed: int = 0, log=print, progress=None) -> dict:
    """DeepDeWedge's fitting (module docstring) of net in place: Adam with warm-up and a cosine decay, the gradient
    clipped, mixed precision on a GPU; `n_updates` missing-wedge updates spread over the run; the held-out loss every
    50 steps, its best weights kept. steps 0: as many as time_s allows (the updates' time counted)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    task = Task(vols.p, dev, wedge_factor)
    val = _val_set(vols, task, seed, "select")
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    scaler = torch.amp.GradScaler(dev.type if gpu.is_gpu(dev) else "cpu", enabled=gpu.is_gpu(dev))
    total = int(steps) if steps else None
    hist = dict(step=[], train=[], val=[], t=[], val_identity=None, updates=[], skipped=0, best_step=None)
    with torch.no_grad():
        hist["val_identity"] = float(np.mean([float(task.loss(x, y, M, MR)) for x, y, M, MR in val]))
    t0 = time.time()
    it, run, n_run = 0, 0.0, 0
    best = dict(val=math.inf, state=None, step=None)
    upd_s = 0.0
    done_upd = 0
    est_at = 20

    def lr_at(i):
        tot = total or 10 * WARM_STEPS
        w = min(1.0, (i + 1) / min(WARM_STEPS, max(1, tot // 5)))
        return LR * w * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, i / tot))))

    def train_budget():
        """Seconds of training steps in the budget: time_s less the updates (their measured time once one ran, else
        UPDATE_SHARE of the budget)."""
        if not n_updates:
            return time_s
        return max(1.0, time_s - (upd_s / done_upd * n_updates if done_upd else UPDATE_SHARE * time_s))

    def update_due():
        """The next wedge update: at the (k + 1) / (n_updates + 1) point of the steps (steps given) or of the training
        time (a time budget; a step count from a shared GPU's changing pace put several updates in a row)."""
        frac = (done_upd + 1) / (n_updates + 1)
        if steps:
            return it >= steps * frac
        return total is not None and time.time() - t0 - upd_s >= train_budget() * frac

    def val_loss():
        net.eval()
        with torch.no_grad(), _autocast(dev):
            v = float(np.mean([float(task.loss(net(x).float(), y, M, MR)) for x, y, M, MR in val]))
        net.train()
        return v
    while True:
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        idx = rng.integers(0, len(vols.train), batch)
        items = [vols.train[i] for i in idx]
        R = random_rotations(batch, rng)
        with torch.no_grad():
            x, y, Rt, ks, ss = vols.cubes(items, R, "inp", rng.integers(0, 2, batch))
            M, MR = task.masks(vols, ks, ss, Rt)
            x = task.with_wedge(x, M)
        with _autocast(dev):
            pred = net(x)
        loss = task.loss(pred, y, M, MR)
        opt.zero_grad(set_to_none=True)
        it += 1
        if bool(torch.isfinite(loss)):
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
            if scaler.is_enabled() or bool(torch.isfinite(gn)):
                scaler.step(opt)                     # (the scaler skips a step whose gradient is not finite)
            scaler.update()
            if bool(torch.isfinite(gn)):
                run += float(loss.detach())
                n_run += 1
            else:
                hist["skipped"] += 1
        else:
            hist["skipped"] += 1
        if total is None and it == est_at:
            gpu.synchronize(dev)
            dt = (time.time() - t0) / it
            total = int(min(MAX_STEPS, max(MIN_STEPS, (1 - UPDATE_SHARE * bool(n_updates)) * time_s / max(dt, 1e-6))))
            log(f"[dewedge] {dt * 1000:.0f} ms a step (batch {batch}, cube {vols.p}): about {total} steps")
        if n_updates and done_upd < n_updates and update_due():
            net.eval()
            u = update_wedges(net, vols, masks, dev, log)
            net.train()
            done_upd += 1
            upd_s += u
            hist["updates"].append(dict(step=it, seconds=round(u, 1)))
            log(f"[dewedge] step {it}: missing wedges of the inputs filled by the network ({u:.0f} s; "
                f"{done_upd} of {n_updates})")
            if not steps and done_upd < n_updates:   # the updates' share of the time budget
                fit = done_upd + max(0, int((UPDATE_SHARE * time_s - upd_s) / max(upd_s / done_upd, 1e-6)))
                if fit < n_updates:
                    log(f"[dewedge] {fit} wedge updates in all, not {n_updates}: each takes {upd_s / done_upd:.0f} s "
                        f"(at most {UPDATE_SHARE:.0%} of the training time)")
                    n_updates = fit
        if not steps and total is not None and it % 50 == 0:       # the step estimate again from the pace so far
            dt = (time.time() - t0 - upd_s) / it     # (a shared GPU's pace changes): the learning-rate schedule's end
            total = int(min(MAX_STEPS, max(it + 1, it + (train_budget() - (time.time() - t0 - upd_s)) / max(dt, 1e-6))))
        ending = (steps and it >= total) or (not steps and total is not None
                                             and (time.time() - t0 >= time_s or it >= MAX_STEPS))
        if it % 50 == 0 or ending:
            v = val_loss()
            if math.isfinite(v) and v < best["val"]:
                best.update(val=v, step=it, state={k: t.detach().clone() for k, t in net.state_dict().items()})
            hist["step"].append(it)
            hist["train"].append(run / n_run if n_run else None)
            hist["val"].append(v if math.isfinite(v) else None)
            hist["t"].append(round(time.time() - t0, 1))
            run, n_run = 0.0, 0
            if progress is not None and total:
                progress(min(it, total), total)
        if ending:
            break
    if best["state"] is not None:
        net.load_state_dict(best["state"])
        hist["best_step"] = best["step"]
    net.eval()
    hist["finite"] = all(bool(torch.isfinite(p).all()) for p in net.parameters())
    hist["steps"] = it
    hist["seconds"] = round(time.time() - t0, 1)
    hist["update_seconds"] = round(upd_s, 1)
    return hist


# --------------------------------------------------------------------------------------------- scores
def _shells(p: int, dev, n_shell: int):
    k = torch.sqrt((_kvec((p, p, p), dev) ** 2).sum(-1)) * 2          # x Nyquist
    return (k * n_shell).long().clamp(max=n_shell)


@torch.no_grad()
def heldout_scores(net, vols: Volumes, dev, apix: float, seed: int = 0, n_shell: int = 24,
                   wedge_factor: float = 2.0) -> dict:
    """The held-out report cubes (not those the checkpoint was chosen on) at fixed rotations (raw halves): shell
    correlations of the prediction with the other half in M^C M_R (wedge_cc) and M M_R (measured_cc; raw input:
    measured_cc_raw), as 1/Å; per band one correlation from the band's summed cross and auto powers (not a mean of
    shells: shells hold different numbers of voxels, and empty ones are left out)."""
    task = Task(vols.p, dev, wedge_factor)
    sh = _shells(vols.p, dev, n_shell)
    herm = task.herm
    wide = gpu.wide(dev)                                # float64; float32 on MPS (no float64 there)
    acc = {k: torch.zeros(n_shell + 1, dtype=wide, device=dev) for k in
           ("w_num", "w_p", "w_y", "m_num", "m_p", "m_y", "r_num", "r_x")}

    def add(key, v, m):
        acc[key].index_add_(0, sh[m], (v * herm.expand_as(v))[m].to(wide))
    for x, y, M, MR in _val_set(vols, task, seed, "report"):
        with _autocast(dev):
            pr = net(x).float()
        P, Y, X = (torch.fft.rfftn(a, dim=(-3, -2, -1)) for a in (pr, y, x))
        for b in range(x.shape[0]):
            w = (MR[b, 0] & ~M[b, 0])
            m = (MR[b, 0] & M[b, 0])
            Pb, Yb, Xb = P[b, 0], Y[b, 0], X[b, 0]
            add("w_num", (Pb * Yb.conj()).real, w)
            add("w_p", Pb.abs() ** 2, w)
            add("w_y", Yb.abs() ** 2, w)
            add("m_num", (Pb * Yb.conj()).real, m)
            add("m_p", Pb.abs() ** 2, m)
            add("m_y", Yb.abs() ** 2, m)
            add("r_num", (Xb * Yb.conj()).real, m)
            add("r_x", Xb.abs() ** 2, m)
    a = {k: v[:n_shell].cpu().numpy() for k, v in acc.items()}
    def cc(n, p_, q):                                # shells with nothing in the region: None, not 0
        d = np.sqrt(p_) * np.sqrt(q)
        return [round(float(x / y), 4) if y > 0 else None for x, y in zip(n, d)]
    k_a = (np.arange(n_shell) + 0.5) / n_shell * 0.5 / apix
    out = dict(k=np.round(k_a, 5).tolist(), wedge_cc=cc(a["w_num"], a["w_p"], a["w_y"]),
               measured_cc=cc(a["m_num"], a["m_p"], a["m_y"]), measured_cc_raw=cc(a["r_num"], a["r_x"], a["m_y"]),
               cubes=len(vols.val_report), internal=bool(vols.internal or vols.shared_cubes),
               report_is_selection=bool(vols.shared_cubes), in_sample=bool(vols.internal))
    p = vols.p                                       # bands in the cube's own Fourier voxels: low 2 - 5, mid 5 - p / 3
    lo_band = (round(p * apix / 2, 1), round(p * apix / 5, 1))
    mid_band = (round(p * apix / 5, 1), round(3 * apix, 1))

    def band(num, p1, p2, lo, hi):
        m = (k_a >= 1 / lo) & (k_a <= 1 / hi)
        den = float(np.sqrt(a[p1][m].sum()) * np.sqrt(a[p2][m].sum())) if m.any() else 0.0
        return round(float(a[num][m].sum()) / den, 4) if den > 0 else None
    out["bands"] = dict(low=list(lo_band), mid=list(mid_band))
    for nm, bd in (("low", lo_band), ("mid", mid_band)):
        out[nm] = dict(wedge=band("w_num", "w_p", "w_y", *bd), measured=band("m_num", "m_p", "m_y", *bd),
                       measured_raw=band("r_num", "r_x", "m_y", *bd))
    return out


def _centre(v: torch.Tensor, side: int = 256) -> torch.Tensor:
    sl = tuple(slice(max(0, (n - side) // 2), max(0, (n - side) // 2) + min(n, side)) for n in v.shape)
    return v[sl]


@torch.no_grad()
def isotropy(raw: torch.Tensor, den: torch.Tensor, normals, apix: float, d1=None, d2=None, side: int = 256,
             band_a: tuple = (100.0, 0.0), h1=None, h2=None) -> dict:
    """Central crops (<= side^3): power in the missing wedge / power in the measured region, in a shell band (from
    band_a[0] Å to 4 voxels, or band_a[1] when given), for the raw (half average) and the dewedged tomogram; with the
    two halves' dewedged outputs d1, d2 their correlation in the wedge (a sanity check, not a resolution); with the raw
    halves h1, h2 their correlation in the measured region (what signal the halves share there: near 0 for halves of
    the even / odd tilts beyond the frequency where their planes stop overlapping)."""
    r = _centre(raw.float())
    d = _centre(den.float())
    r, d = r - r.mean(), d - d.mean()
    M = measured_mask(tuple(r.shape), normals, r.device)
    kv = _kvec(tuple(r.shape), r.device)
    k = torch.sqrt((kv ** 2).sum(-1)) / apix
    hi = 1 / band_a[1] if band_a[1] else 1 / (4 * apix)
    sh = (k >= 1 / band_a[0]) & (k <= hi)
    w, m = sh & ~M, sh & M
    hw = _herm(r.shape[-1], r.device).expand(M.shape)      # the half grid's weights (each k and its mate)

    def mean(P, msk):
        return (P * hw)[msk].sum() / hw[msk].sum().clamp_min(1e-30)

    def ratio(v):
        P = torch.fft.rfftn(v).abs() ** 2
        return float(mean(P, w) / mean(P, m).clamp_min(1e-30)) if w.any() and m.any() else None
    out = dict(band_a=[band_a[0], round(1 / hi, 1)], wedge_share=round(float(w.float().sum() / sh.float().sum()), 3)
               if sh.any() else None, power_ratio_raw=ratio(r), power_ratio_dewedged=ratio(d))
    def pair_cc(x1, x2, msk):
        a, b = (torch.fft.rfftn(_centre(x.float()) - _centre(x.float()).mean()) for x in (x1, x2))
        s = lambda v: (v * hw)[msk].sum()
        return round(float(s((a * b.conj()).real) / (torch.sqrt(s(a.abs() ** 2)) * torch.sqrt(s(b.abs() ** 2))).clamp_min(1e-30)), 4)
    if d1 is not None and d2 is not None:
        out["halves_cc_wedge"] = pair_cc(d1, d2, w) if w.any() else None
        out["halves_cc_measured"] = pair_cc(d1, d2, m) if m.any() else None
    if h1 is not None and h2 is not None and m.any():
        out["raw_halves_cc_measured"] = pair_cc(h1, h2, m)
    for kk in ("power_ratio_raw", "power_ratio_dewedged"):
        if out[kk] is not None:
            out[kk] = round(out[kk], 4)
    return out


# --------------------------------------------------------------------------------------------- settings
@dataclass
class TomoDewedgeSettings:
    apix_a: float = 0.0                 # working voxel (Å): tomograms Fourier-binned to it when coarser than theirs;
                                        # 0: the tomogram's own voxel
    train_items: int = 4                # train on the first this many tomograms (one network for all)
    time_s: float = 1200.0              # training time (s), the missing-wedge updates included (0: 1200);
                                        # DeepDeWedge's fits are far longer (1000-3000 epochs)
    steps: int = 0                      # training steps; 0: as many as time_s allows
    patch_px: int = 64                  # sub-tomogram cube (voxels per side; DeepDeWedge 80-96)
    batch: int = 4                      # cubes per step
    content_fraction: float = 0.5       # of the cubes on a grid of half a cube, this share with the largest covariance
                                        # between the halves (= signal power) is trained on
    n_updates: int = 0                  # missing-wedge updates of the inputs during the training (eq. 3); 0: none.
                                        # Measured with the updates from the raw halves, 0 vs 8 at the
                                        # same steps: phantom wedge cc with the truth within +-0.013 (2 seeds), HIV
                                        # held-out wedge cc 0.80 / 0.80, TS_026 template matching best F1 0.485 vs
                                        # 0.461: no gain, so off
    wedge_factor: float = 2.0           # weight (inside the norm) of the components removed from the input but
                                        # measured in the target, against 1 for those both have (DeepDeWedge's 2)
    width: int = 32                     # network: channels of its first level (x 2, x 4 below; DeepDeWedge 64)
    levels: int = 3                     # poolings of the U-Net
    hold_out: bool = True               # keep a strip of each training tomogram (the last eighth in y) out of the
                                        # training, for the held-out scores
    network: int = 0                    # an earlier TomoDewedge job whose network is used here: nothing is trained
    apply: str = "all"                  # all: every tomogram; training: only the training ones (a quick look)
    inference: str = "halves"           # halves: each half tomogram through the network, the two averaged (the paper);
                                        # full: the full tomogram (f / 2 in half-noise units), one pass
    seed: int = 0                       # random seed of the training
    gpus: str = "auto"                  # the GPU (nvidia-smi number) the queue runs it on; "auto": a free one


UI = dict(
    name="Fill the missing wedge (tomograms)",
    blurb="Trains a 3D network on the two half tomograms to fill the missing wedge and denoise at the same time "
          "(the DeepDeWedge method: sub-tomograms turned at random, given the missing wedge once more, and compared "
          "with the other half only where that half has data). The result shows objects closer to their real shape "
          "in z. For looking, picking and segmentation (Pick in tomograms can search the filled tomograms for "
          "positions); particles are always cut from the tilt images: the filled wedge is a prediction, never data.",
    needs="A Reconstruct tomograms job with half tomograms (even / odd frames, or even / odd tilts).",
    typical="After Reconstruct tomograms: about 20 minutes of training on up to 4 tomograms, then a minute or two per "
            "tomogram. The tomogram pages get a Raw / Denoised / Dewedged switch.",
    inputs={"tomograms": dict(label="Tomograms", help="A Reconstruct tomograms job with half tomograms: the network "
                                                      "learns from the two halves.")},
    fields={
        "apix_a": dict(label="Voxel size (Å)", help="Tomograms are binned to this voxel (Fourier cropping) when it is "
                       "coarser than theirs. 0: the tomogram's own voxel.", level="basic", section=""),
        "train_items": dict(label="Train on", help="The first this many tomograms are the training set (one network "
                            "for all of them).", level="basic", section=""),
        "time_s": dict(label="Training time (s)", help="How long the network trains, the wedge updates included. "
                       "Longer training fills the wedge better.", level="basic", section=""),
        "network": dict(label="Trained network from", help="A finished job of this type whose network is used as it "
                        "is: nothing is trained (same voxel size). 0: train here.", level="basic", section="",
                        job_types=("TomoDewedge",)),
        "apply": dict(label="Fill", help="all: every tomogram. training: only the training tomograms (a quick look).",
                      level="basic", section="", choices=[["all", "all"], ["training", "training set"]]),
        "steps": dict(label="Training steps", help="How many training steps the network takes; "
                                                       "0 = as many as the training time allows.", level="advanced",
                      section="Training"),
        "patch_px": dict(label="Sub-tomogram size (voxels)", help="Side of the training cubes (a multiple of 8).",
                         level="advanced", section="Training"),
        "batch": dict(label="Sub-tomograms per step", help="Cubes per training step.", level="advanced",
                      section="Training"),
        "content_fraction": dict(label="Share of sub-tomograms", help="Of the cubes on a grid over the tomogram, this "
                                 "share with the most signal (the covariance of the two halves) is trained on.",
                                 level="advanced", section="Training"),
        # n_updates > 0 gave no measurable gain in tests
        "n_updates": dict(label="Wedge updates", help="How many times during the training the inputs' missing wedge "
                          "is filled with the network's prediction (so that they come closer to what it sees at the "
                          "end), as DeepDeWedge does. 0 (default): none.",
                          level="advanced", section="Training"),
        "wedge_factor": dict(label="Wedge weight", help="Weight of the frequencies the input lacks but the other half "
                             "has, against 1 for those both have.", level="advanced", section="Training"),
        "hold_out": dict(label="Hold out a strip", help="The last eighth of each training tomogram in y is not "
                         "trained on: the held-out scores come from there.", level="advanced", section="Training"),
        "width": dict(label="Network size", help="Channels of the network's first level (twice and four times that "
                      "below).", level="advanced", section="Network"),
        "levels": dict(label="Network depth", help="Poolings of the U-Net.", level="advanced", section="Network"),
        "inference": dict(label="Fill from", help="halves: each half tomogram, the two results averaged. full: the "
                          "full tomogram (one pass).", level="advanced", section="Network",
                          choices=[["halves", "halves"], ["full", "full"]]),
        "seed": dict(label="Random seed", help="Seed of the training's random choices.", level="advanced",
                     section="Other"),
        "gpus": dict(label="GPU", help="auto: one free GPU, or its number.", level="advanced", section="Other",
                     free=True, choices=[["auto", "One free GPU"]]),
    })


# --------------------------------------------------------------------------------------------- the tomograms
def _read_mrc(path: str) -> tuple[np.ndarray, float]:
    import mrcfile
    with mrcfile.open(path, permissive=True) as f:
        return np.asarray(f.data), float(f.voxel_size.x) or 1.0


class Tomograms:
    """The tomograms, halves and beam directions of a TomoReconstruct job."""

    def __init__(self, project: Project, tj: Job):
        from .tomo_io import TiltSeriesSet
        self.project, self.tj = project, tj
        self.ts = TiltSeriesSet.load(project, tj)
        self.names = [ser["name"] for ser in self.ts.series]

    def files(self, name) -> tuple:
        i = self.names.index(name)
        t = self.ts.series[i].get("tomogram") or {}
        d = os.path.join(self.tj.data_path, "Tomograms")
        own = tuple(os.path.join(d, f"{name}{suf}.mrc") for suf in ("", "_half1", "_half2"))
        return tuple(self.project.abs(t[k]) if t.get(k) else f for k, f in zip(("path", "half1", "half2"), own))

    def keys(self, halves: bool = True) -> list:
        """Series with their tomogram (and both half tomograms, when they are needed)."""
        return [n for n in self.names if all(os.path.exists(f) for f in self.files(n)[:3 if halves else 1])]

    def tilt_halves(self) -> bool:
        return self.tj.params.get("half_split") == "tilts"

    def normals(self, name) -> np.ndarray:
        """Beam directions of all the series' tilts (the full tomogram's wedge)."""
        return series_normals(self.ts, self.names.index(name))

    def half_normals(self, name):
        """Each half tomogram's beam directions: the same as the tomogram's for halves of the even / odd frames; for
        halves of the even / odd tilts (TomoReconstruct half_split tilts: every other tilt in angle order) each half's
        own - with an odd number of tilts the second half lacks both extreme tilts, with an even number each half lacks
        one."""
        n = self.normals(name)
        if not self.tilt_halves() or len(n) < 4:
            return n
        i = self.names.index(name)
        rows, _, _ = self.ts.geometry(i)
        order = np.argsort(np.asarray(self.ts.tilts["tilt_deg"])[rows], kind="stable")
        return n[np.sort(order[0::2])], n[np.sort(order[1::2])]

    def shape(self, name) -> tuple:
        import mrcfile
        with mrcfile.open(self.files(name)[0], header_only=True, permissive=True) as f:
            return int(f.header.nz), int(f.header.ny), int(f.header.nx)

    def apix(self, name) -> float:
        import mrcfile
        with mrcfile.open(self.files(name)[0], header_only=True, permissive=True) as f:
            return float(f.voxel_size.x) or 1.0

    def read(self, name, which: int, apix_w: float) -> tuple[torch.Tensor, float]:
        """The tomogram (0) or a half (1, 2), Fourier-binned to about apix_w: (array, its voxel size)."""
        from .denoise import fourier_bin
        d, a = _read_mrc(self.files(name)[which])
        return fourier_bin(torch.from_numpy(np.array(d, np.float32)), a, apix_w)


DEFAULT_TIME_S = 1200.0         # time_s 0: this (as Denoise's 0 = its default)
HOST_BYTES = 10                 # host bytes per training voxel: raw + input halves in float16 (8) + masks and slack
SHARED_CC = 0.1                 # halves of the even / odd tilts: trained and filled up to the last shell before two in
                                # a row where they correlate below this


def host_fit(src, names: list, apix_w: float, share: float = 0.5) -> int:
    """How many of the training tomograms fit in `share` of the free host memory at HOST_BYTES a voxel (on the
    working grid); at least one."""
    from .gpu import _ram
    free = _ram()[0] * share
    used, n = 0.0, 0
    for k in names:
        nz, ny, nx = src.shape(k)
        f = src.apix(k) / apix_w
        used += HOST_BYTES * nz * ny * nx * f ** 3
        if used > free and n:
            break
        n += 1
    return max(1, n)


@torch.no_grad()
def shared_band(e: torch.Tensor, o: torch.Tensor, normals, side: int = 256, n_shell: int = 40) -> float | None:
    """The band (cycles / voxel) where two halves hold the same signal: their shell correlation in the region both
    measured (central crop), up to the last shell before two in a row below SHARED_CC; None when they agree to
    Nyquist."""
    a, b = (_centre(x.float()) for x in (e, o))
    a, b = a - a.mean(), b - b.mean()
    n0, n1 = half_pair(normals)
    shp = tuple(a.shape)
    M = measured_mask(shp, n0, a.device) & measured_mask(shp, n1, a.device)
    k = torch.sqrt((_kvec(shp, a.device) ** 2).sum(-1))
    hw = _herm(shp[-1], a.device).expand(M.shape)
    A, B = torch.fft.rfftn(a), torch.fft.rfftn(b)
    sh = (k * 2 * n_shell).long().clamp(max=n_shell)
    acc = lambda v: torch.zeros(n_shell + 1, dtype=torch.float64).index_add_(0, sh[M].cpu(), (v * hw)[M].cpu().double())
    num, pa, pb = acc((A * B.conj()).real), acc(A.abs() ** 2), acc(B.abs() ** 2)
    cc = (num / (torch.sqrt(pa) * torch.sqrt(pb)).clamp_min(1e-15))[:n_shell].numpy()
    for i in range(1, n_shell - 1):
        if cc[i] < SHARED_CC and cc[i + 1] < SHARED_CC:
            return max(i, 1) / (2 * n_shell)
    return None


def band_join(den: torch.Tensor, raw: torch.Tensor, kcut: float | None) -> torch.Tensor:
    """den up to kcut (cycles / voxel), raw above it."""
    if kcut is None:
        return den
    k = torch.sqrt((_kvec(tuple(den.shape), "cpu") ** 2).sum(-1))
    D, R = torch.fft.rfftn(den.float()), torch.fft.rfftn(raw.float())
    return torch.fft.irfftn(torch.where(k <= kcut, D, R), s=tuple(den.shape))


def same_wedge(net_normals, normals, size: int = 32, tol: float = 0.03) -> bool:
    """Whether a network trained on one tilt geometry (its saved beam directions) applies to another: their measured
    masks differ in at most `tol` of the directions (a 32^3 grid beyond 0.1 cycles / voxel). Networks saved before
    the directions were kept: True."""
    if net_normals is None:
        return True
    shp = (size,) * 3
    a = measured_mask(shp, np.asarray(net_normals, np.float32))
    b = measured_mask(shp, np.asarray(normals, np.float32))
    k = torch.sqrt((_kvec(shp, "cpu") ** 2).sum(-1))
    m = k > 0.1
    return float((a[m] != b[m]).float().mean()) <= tol


def out_path(job: Job, name: str) -> str:
    p = os.path.join(job.data_path, "Tomograms", f"{name}.mrc")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def latest_for(project: Project, tomo_job) -> Job | None:
    """The newest TomoDewedge job of this TomoReconstruct job that has filled something (finished first)."""
    jobs = project.jobs()
    if not len(jobs):
        return None
    rows = jobs[(jobs["type"] == "TomoDewedge") & jobs["status"].isin(("finished", "running", "cancelled", "failed"))]
    tid = project.job(tomo_job).id
    best = None
    for r in rows.sort_values("id").itertuples():
        j = project.job(int(r.id))
        if int(j.params.get("tomograms") or 0) != tid:
            continue
        if not int((project.summary_of(j) or {}).get("dewedged") or 0) and j.status != "running":
            continue
        if best is None or (j.status == "finished") >= (best.status == "finished"):
            best = j
    return best


# --------------------------------------------------------------------------------------------- the job
def dewedge_job(project: Project, tomograms, s: TomoDewedgeSettings | None = None, label: str = "") -> Job:
    from .tomojobs import ensure_types
    ensure_types()
    s = s or TomoDewedgeSettings()
    src = project.job(tomograms)
    if src.type != "TomoReconstruct":
        raise ValueError(f"TomoDewedge: {src.name} is a {src.type} job, not a Reconstruct tomograms job")
    if not src.params.get("halves", True) and not s.network:
        raise ValueError(f"{src.name} made no half tomograms (setting halves off): the missing wedge is learned from the two halves. Run Reconstruct "
                         "tomograms again with halves on (Copy {src.name}, tick halves; half_split frames needs "
                         "tilt movies with frames), then choose that job here - or give a network trained by another "
                         "job (network)")
    if s.apply not in ("all", "training"):
        raise ValueError("apply: all or training")
    if s.network and s.apply == "training":
        raise ValueError("apply training fills the tomograms a network was trained on: with a network from another "
                         "job use all")
    if s.inference not in ("halves", "full"):
        raise ValueError("inference: halves or full")
    if s.patch_px < 16 or s.patch_px % 8:
        raise ValueError("patch_px: a multiple of 8, at least 16")
    if not 0 < s.content_fraction <= 1:
        raise ValueError("content_fraction: above 0, at most 1")
    ins = [src]
    if s.network:
        nj = project.job(int(s.network))
        if nj.type != "TomoDewedge":
            raise ValueError(f"Trained network from: {nj.name} is a {nj.type} job, not a TomoDewedge job")
        ins.append(nj)
    return project.new_job("TomoDewedge", dict(params_of(s), tomograms=src.id), ins,
                           label or (f"net{int(s.network):03d}" if s.network else f"{int(s.time_s)}s"))


def key(s: dict) -> str:
    if not s:
        return ""
    n = s.get("dewedged")
    h = s.get("heldout") or {}
    w = (h.get("low") or {}).get("wedge")
    ins = h.get("in_sample", h.get("internal"))      # (internal: also cubes that chose the network, older jobs: in-sample)
    how = "in-sample" if ins else "held-out (also chose the network)" if h.get("report_is_selection") else "held-out"
    return (f"{n:,} filled" if n else "") + (f" · {how} wedge cc {w:.2f}"
                                              if w is not None else "")


@logged
@on_job_gpu
def run_dewedge(project: Project, job, log=print) -> dict:
    """Train on the halves of the first train_items tomograms (or load `network`'s), then fill every tomogram's missing
    wedge; tomograms an earlier run of this job filled are kept, as is its network."""
    from .denoise import UNet, apply_net, load_network, normalise_full, normalise_pair, save_network
    from .engine import cap_memory
    from .progress import Steps, stage, stages
    job = project.job(job)
    s = settings_of(job, TomoDewedgeSettings)
    src = Tomograms(project, project.job(int(job.params["tomograms"])))
    dev = torch.device(gpu.one_device(s.gpus))
    cap_memory(dev)
    if gpu.is_gpu(dev):
        gpu.reset_peak_memory_stats(dev)
    t0 = time.time()
    stages([("data", "training data"), ("train", "training"), ("apply", "filling")])
    need_halves = not (s.network and s.inference == "full")
    keys = src.keys(halves=need_halves)
    if not keys:
        raise ValueError(f"{src.tj.name} has no tomogram" + (" with both half tomograms" if need_halves else ""))
    warns = []
    left = [n for n in src.keys(halves=False) if n not in keys]
    if left:
        warns.append(f"{len(left)} tomogram{'s' if len(left) > 1 else ''} without both half tomograms not filled: "
                     + ", ".join(left[:10]) + ("…" if len(left) > 10 else ""))
        log(f"[dewedge] {warns[-1]}")
    if s.network and s.apply == "training":           # (also refused at make; settings can change in place)
        raise ValueError("apply training fills the tomograms a network was trained on: with a network from another "
                         "job use all")
    own = os.path.join(job.path, NET_FILE)
    tr, held, kind = {}, {}, "trained"
    if s.network:
        nsrc = project.job(int(s.network))
        p = os.path.join(nsrc.path, NET_FILE)
        if not os.path.exists(p):
            raise ValueError(f"{nsrc.name} has no trained network (it has not finished?)")
        net, info = load_network(p, dev)
        apix_w = float(info["apix"])
        if info.get("kind") != "dewedge" or int(info.get("dim", 3)) != 3:
            raise ValueError(f"{nsrc.name}'s network is not a TomoDewedge network")
        coarse = [k for k in keys if src.apix(k) > apix_w * 1.01]
        if coarse:
            raise ValueError(f"{nsrc.name}'s network works at {apix_w:.2f} Å; {', '.join(coarse[:3])} "
                             f"{'is' if len(coarse) == 1 else 'are'} coarser ({src.apix(coarse[0]):.2f} Å): it needs "
                             "tomograms at that voxel or finer")
        other = [k for k in keys if not same_wedge(info.get("normals"), src.normals(k))]
        if other:
            raise ValueError(f"{nsrc.name}'s network learned another missing wedge (tilt range, tilt axis or x tilt) "
                             f"than {', '.join(other[:3])} {'has' if len(other) == 1 else 'have'}: train here instead")
        kind = f"from {nsrc.name}"
        log(f"[dewedge] network of {nsrc.name} ({apix_w:g} Å): nothing trained")
    elif os.path.exists(own):
        net, info = load_network(own, dev)
        apix_w = float(info["apix"])
        old = project.summary_of(job)
        tr, held = old.get("training") or info.get("training") or {}, old.get("heldout") or info.get("heldout") or {}
        log("[dewedge] the network this job trained before: not trained again")
    else:
        stage("data")
        tk = keys[:max(1, int(s.train_items))]
        apix_w = max(src.apix(tk[0]), float(s.apix_a or 0))
        fit = host_fit(src, tk, apix_w)
        if fit < len(tk):
            warns.append(f"trained on {fit} of {len(tk)} tomograms: more do not fit in half the free host memory "
                         f"({HOST_BYTES} bytes per voxel)")
            log(f"[dewedge] {warns[-1]}")
            tk = tk[:fit]
        halves, normals, kcut = [], [], []
        t_load = time.time()
        for k in tk:
            e, o, _ = normalise_pair(src.read(k, 1, apix_w)[0], src.read(k, 2, apix_w)[0], max_side=256)
            nh = src.half_normals(k)
            kcut.append(shared_band(e, o, nh) if src.tilt_halves() else None)
            halves.append((e.half(), o.half()))            # (float16 at once: the host holds less)
            normals.append(nh)
            del e, o
        if any(c is not None for c in kcut):
            log("[dewedge] halves of the even / odd tilts: trained where they agree, up to "
                + ", ".join(f"{k} {apix_w / c:.0f} Å" if c else f"{k} -" for k, c in zip(tk, kcut)))
        log(f"[dewedge] {len(tk)} training tomograms at {apix_w:.2f} Å ({time.time() - t_load:.0f} s to load): "
            + ", ".join(f"{k} {tuple(h[0].shape)}" for k, h in zip(tk, halves)))
        mult = 2 ** int(s.levels)
        thin = min(min(h[0].shape) for h in halves)
        patch = max(2 * mult, (int(s.patch_px) // mult) * mult)
        while patch > 2 * mult and cut_size(patch) > thin:          # a turned cube inside the slab: no repeated
            patch -= mult                                            # edge planes turned into every direction
        if patch < max(2 * mult, (int(s.patch_px) // mult) * mult):
            log(f"[dewedge] sub-tomograms of {patch} voxels: a turned cube of {int(s.patch_px)} needs "
                f"{cut_size(int(s.patch_px))}, the thinnest tomogram has {thin}")
        if cut_size(patch) > thin:
            warns.append(f"tomograms {thin} voxels thin: turned sub-tomograms of {patch} repeat their edge planes")
        vols = Volumes(halves, normals, dev, patch, s.content_fraction, int(s.seed), bool(s.hold_out), log, kcut)
        known = [c for c in kcut if c is not None]
        kcut_train = min(known) if known else None    # the network learned nothing above this (cycles / voxel)
        if kcut_train is not None and kcut_train < 2.0 / patch:
            warns.append(f"the halves agree only below {apix_w / kcut_train:.0f} Å, under two Fourier voxels of a "
                         f"{patch}-voxel cube: the network can learn next to nothing; the output is close to the raw "
                         "tomogram")
            log(f"[dewedge] {warns[-1]}")
        del halves
        masks = [tuple(measured_mask(tuple(v[0].shape), n, dev).to(vols.where) for n in half_pair(nn))
                 if isinstance(nn, tuple) else measured_mask(tuple(v[0].shape), nn, dev).to(vols.where)
                 for v, nn in zip(vols.raw, normals)]
        stage("train")
        prog = {}

        def progress(i, n):
            if "s" not in prog:
                prog["s"] = Steps(n, "training steps", log=log, tag="[dewedge]", every=60.0)
            prog["s"](i)
        batch = max(1, int(s.batch))
        while True:
            net = UNet(3, int(s.width), int(s.levels)).to(dev)
            try:
                hist = train(net, vols, masks, dev, batch, float(s.time_s or DEFAULT_TIME_S), int(s.steps),
                             int(s.n_updates),
                             float(s.wedge_factor), int(s.seed), log, progress)
                break
            except Exception as e:                   # noqa: BLE001 - out of GPU memory only (gpu.device_oom)
                if batch <= 1 or not gpu.device_oom(e):
                    raise
            # out of memory (a success breaks above): out of the except block, so the failed attempt's tensors are freed
            batch = max(1, batch // 2)
            del net
            vols.inp = None                                                    # (the discarded network's updates)
            gpu.release_after_oom()
            vols.inp = [(a.clone(), b.clone()) for a, b in vols.raw]
            prog.clear()
            log(f"[dewedge] out of GPU memory: batch {batch}")
        if not hist["finite"]:
            raise RuntimeError("TomoDewedge training diverged (the network is not finite); nothing was written. Try "
                               "another seed or a smaller batch.")
        held = heldout_scores(net, vols, dev, apix_w, int(s.seed), wedge_factor=float(s.wedge_factor))
        held["names"] = list(tk)
        lo, mid = held["low"], held["mid"]
        log(f"[dewedge] held out ({held['cubes']} cubes{', in-sample' if held['in_sample'] else ', also chose the network' if held['report_is_selection'] else ''}): correlation with "
            f"the other half in the removed wedge {lo['wedge']} ({held['bands']['low'][0]:g}-{held['bands']['low'][1]:g} "
            f"Å) / {mid['wedge']} ({held['bands']['mid'][0]:g}-{held['bands']['mid'][1]:g} Å; raw input: 0); in the "
            f"measured region {lo['measured']} / {mid['measured']} (raw {lo['measured_raw']} / {mid['measured_raw']})")
        tr = dict(items=len(tk), cubes=len(vols.train), steps=hist["steps"], seconds=hist["seconds"],
                  update_seconds=hist["update_seconds"], updates=hist["updates"], patch=patch, batch=batch,
                  width=net.width, levels=net.levels, seed=int(s.seed), best_step=hist.get("best_step"),
                  skipped=hist["skipped"], wedge_factor=float(s.wedge_factor),
                  history={k: hist[k] for k in ("step", "train", "val", "t", "val_identity")})
        info = dict(dim=3, apix=apix_w, trained_on=list(tk), units="half-noise", version=NET_VERSION, kind="dewedge",
                    training=tr, heldout=held, normals=np.asarray(src.normals(tk[0]), float).round(5).tolist(),
                    kcut=kcut_train, tilt_halves=src.tilt_halves())
        save_network(own, net, info)
        try:
            from .plots_dewedge import training_figure
            training_figure(job.out("dewedge_training.png"), hist, held, apix_w, title=f"{job.name} · training")
        except Exception as e:                       # noqa: BLE001 - a figure never fails a job
            log(f"[dewedge] figure: {e!r}")
        del vols, masks
        gpu.empty_cache()
        old_s = project.summary_of(job)
        project.write_summary(job, dict(old_s, training=tr, heldout=held, apix=apix_w))
    t_train = time.time() - t0
    # ----------------------------------------------------------------- filling
    stage("apply")
    names_tr = set(info.get("trained_on") or [])
    kcut_net = info.get("kcut")                       # (cycles / voxel at the network's voxel: the band it learned)
    if kcut_net is not None or src.tilt_halves():
        warns.append("half tomograms from the even / odd tilts (here or where the network learned): they share signal "
                     "only below the frequency where neighbouring tilts' planes overlap; the network learned that band "
                     "only, and each output keeps the raw tomogram's components above it (summary kcut_a)")
    todo = [k for k in keys if s.apply == "all" or k in names_tr]
    if not todo:
        raise ValueError("nothing to fill: apply training, and none of the input's tomograms is one the network "
                         "trained on (" + ", ".join(sorted(names_tr)[:5]) + ")")
    done = {k for k in todo if os.path.exists(out_path(job, k))}
    old = project.summary_of(job)
    iso = dict(old.get("isotropy") or {})
    kcuts = dict(old.get("kcut_a") or {})
    times = []
    st = Steps(len(todo), "tomograms filled", log=log, tag="[dewedge]", every=60.0, last=True)
    for i, k in enumerate(todo):
        if k in done:
            continue
        t1 = time.time()
        if s.inference == "halves":
            (h1r, ak), (h2r, _) = src.read(k, 1, apix_w), src.read(k, 2, apix_w)
            e, o, _ = normalise_pair(h1r, h2r, max_side=256)
            del h1r, h2r
            d1, d2 = apply_net(net, e, dev), apply_net(net, o, dev)
            den = 0.5 * (d1 + d2)
            raw = 0.5 * (e + o)
            h1, h2 = e, o
            kc = shared_band(e, o, src.half_normals(k)) if src.tilt_halves() else None
        else:
            x, ak = src.read(k, 0, apix_w)
            raw, _ = normalise_full(x, max_side=256)
            den = apply_net(net, raw, dev)
            d1 = d2 = h1 = h2 = None
            kc = None
            del x
        kc = min([c for c in (kc, kcut_net) if c is not None], default=None)   # this tomogram's band and the network's
        if kc is not None:                           # above it: the raw tomogram's components, not untrained output
            den = band_join(den, raw, kc)
            kcuts[k] = round(ak / kc, 1)
        if not bool(torch.isfinite(den).all()):
            raise RuntimeError(f"the filled {k} is not finite (NaN / inf): nothing written for it")
        project.write_mrc(out_path(job, k), den.numpy().astype(np.float32), ak, "float16")   # (its binned voxel)
        from .tomoview import write_view             # the Tomogram view's 8-bit copy, made here (not by the page)
        write_view(project, out_path(job, k), den.numpy(), ak)
        times.append(time.time() - t1)
        try:
            iso[k] = isotropy(raw, den, src.normals(k), ak, d1, d2, h1=h1, h2=h2)
        except Exception as e:                       # noqa: BLE001 - the measure never fails the job
            log(f"[dewedge] {k}: isotropy not measured ({e!r})")
        try:
            from .plots_dewedge import tomogram_figure
            tomogram_figure(job.out(f"dewedge_{k}.png"), raw.numpy(), den.numpy(), ak, src.normals(k),
                            title=f"{job.name} · {k}", sub=_iso_line(iso.get(k)))
        except Exception as e:                       # noqa: BLE001
            log(f"[dewedge] figure: {e!r}")
        done.add(k)
        del raw, den, d1, d2, h1, h2
        st(i + 1)
        project.write_summary(job, dict(project.summary_of(job), dewedged=len(done), isotropy=iso,
                                        **({"kcut_a": kcuts} if kcuts else {})))
    peak = round(gpu.max_memory_allocated(dev) / 1e9, 2) if gpu.is_gpu(dev) else None
    summ = dict(project.summary_of(job))
    summ.update(dewedged=len(done), apix=apix_w, model=kind, inference=s.inference, isotropy=iso,
                seconds_per_item=round(float(np.median(times)), 1) if times else summ.get("seconds_per_item"),
                train_seconds=round(t_train, 1), seconds=round(time.time() - t0, 1), peak_gpu_gb=peak,
                note="for looking, picking and segmentation only: the filled wedge is the network's prediction, not "
                     "data (TomoPick tomogram wedge_filled: positions only)")
    if warns:
        summ["warnings"] = list(dict.fromkeys(list(summ.get("warnings") or []) + warns))
    if tr:
        summ["training"] = tr
    if held:
        summ["heldout"] = held
    log(f"[dewedge] {len(done)} tomograms filled at {apix_w:.2f} Å ({s.inference}); "
        f"{np.median(times) if times else float('nan'):.0f} s each; training {t_train:.0f} s"
        + (f"; peak GPU memory {peak} GB" if peak else ""))
    project.set_status(job, "finished", summ)
    return summ


def _iso_line(v: dict | None) -> str:
    if not v:
        return ""
    return (f"power in the missing wedge / measured region, {v['band_a'][0]:g}-{v['band_a'][1]:g} Å: raw "
            f"{v.get('power_ratio_raw')}, filled {v.get('power_ratio_dewedged')}")


def spec():
    """The TomoDewedge entry of tomojobs.tomo_registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("TomoDewedge", "missing-wedge correction and denoising of tomograms by a 3D network trained on "
                   "the half tomograms (DeepDeWedge); for viewing, picking and segmentation only - no particle "
                   "or reconstruction job reads it (TomoPick tomogram wedge_filled: positions)", TomoDewedgeSettings,
                   (Input("tomograms", ("TomoReconstruct",), doc="tomograms with their half tomograms"),),
                   dewedge_job, run_dewedge, key=key, figures=("dewedge_*.png",), holds=())

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Initial model of an amyloid filament from 2D class averages (AmyloidInitialModel), after Scheres (2020), "Amyloid
structure determination in RELION-3.1", Acta Cryst. D 76:94-101 - written from the paper's description, not from
RELION's code.

    r = initial_model(classes, pops, apix, AmyloidSettings(rise_a=4.75, crossover_a=0, diameter_a=200))
    r["section"]                 # the cross-section (n, n) at the classes' pixel size
    r["crossover_a"], r["twist_deg"]
    vol = helix_map(r["section"], apix, r["twist_deg"], 4.75, box, apix_out)   # the 3D start of a helical Refine3D

The model. An amyloid stacks one cross-section every rise (4.75 A) turned by the twist (about -1 deg): at the
resolution of 2D class averages (worse than the rise) the filament is a 2D cross-section S(x, y) turned continuously,
theta(z) = Omega z with Omega = twist / rise (deg per A), and its crossover (180 deg of twist) is 180 / |Omega| A,
700 - 1,000 A for tau. A side view (projection along y) of slice z is the 1D projection of S at angle theta(z):
row z of a class average with its axis vertical is P_{phi + Omega z}(u), phi the class's azimuth (or, the same
thing, its position along the crossover). The class averages are pieces of a sinogram of S.

The algorithm (the paper's steps; the objective is ours: it does not state one):
1. The class averages turned one way with their axis along z (orient2d.class_angles), low-passed, each row a 1D
   projection; rows outside the class's mask (variance across the axis under ROW_KEEP of the median row's) left out.
2. Every class starts at a random azimuth and either way round (a class may show the filament rotated by 180 deg).
3. Iterations: (a) S by weighted least squares from every used row at its angle (rows binned to `step_deg`, linear
   in angle; conjugate gradients on the normal equations, real-space projector = rotation + sum, its adjoint by
   autograd; Tikhonov term `reg` x the summed weights; support = a disc of `diameter_a`); (b) the projections of S at
   every bin; (c) each class aligned to them: every azimuth (bins), either way round, in-plane tilts within
   +-tilt_deg, shifts across the axis within +-shift_a (correlation over u by FFT), scored by the normalised
   correlation of the class with its predicted crossover image. Resolution from res_start_a to res_a over the first
   half of the iterations.
4. Several seeds; the one with the highest population-weighted mean score is kept.
5. Crossover: given (crossover_a, or twist_deg), else searched - at every crossover of a grid each half of the
   classes is fitted alone from search_seeds starts (the same at every crossover) and the other half scored against
   it (held_out_score; the in-sample score keeps rising past the true crossover), then a finer grid around the best. The width profile of
   long classes (its period along the axis) is reported as a check (crossover_from_width).
6. The 3D map: S turned by theta(z) slice by slice (helix_map; continuous, no 4.75 A layers), on the particles' grid.

Side views cannot tell the hand: (S, Omega) and (S mirrored, -Omega) give the same images. The twist's sign
(left-handed, < 0 in RELION's convention, for amyloids) is the user's (hand), so the map has that hand. The filament
turned upside down is (S mirrored, Omega): the cross-section may come back mirrored, and that is the same filament.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu
from .engine import rot_grid
from .jobspec import warn_mark
from .plotstyle import GRAY, T, image_axes, norm_img, note, plt, themed, title, top
from .project import logged

ROW_KEEP = 0.1          # rows of a class whose variance across the axis is under this x its median row's: outside
                        # the class mask, not used (0.3 of the row energy left out the narrow parts of PHF crossovers)
NULL_KIND = "phase"       # the null model of the crossover search (null_rows)
NULL_KINDS = ()           # more nulls scored besides it (the calibration script)
NULL_SD = 8.0             # the classes show the filament turning when the best crossover's score beats the null by this many
                          # sd of the two scores (hypot): 40 synthetic class sets (turning ribbons of two crossovers, straight
                          # ribbons, smooth noise, ribbons blurred along the axis; noise 0.3 / 1.0): turning 16 of 16 pass
                          # (lowest 4.3 x two sd), straight and noise 0 of 8 (highest 3.6 x two sd); at two sd 7 of 8 pass
NULL_REPS = 3             # the null is the mean over this many draws
EXTEND_MIN_A = 100.0     # the crossover search grows past its range down to this ... (A)
EXTEND_MAX_A = 2400.0    # ... and up to this, while its best lies at the edge
WIDTH_MIN = 0.2         # crossover_from_width: a peak under this x the zero lag of the width's autocorrelation: none
TUBE_FRACTION = 0.8      # the cross-section disc: this x the Class2D's tube width (its edge is a step in the classes)
REG_APIX = 3.7          # reconstruct: the Tikhonov weight reg is per this pixel size (A); scaled as 1 / apix
CG_ITERS = 40          # conjugate-gradient iterations per reconstruction (warm-started)
# the class images' axis: after orient2d.class_angles the filament runs along x (columns); a column is a slice z.
# Z_SIGN -1 reads z along decreasing columns (abinitio's projector at tilt 90 puts the map's +z there). Either sign
# gives the same filament: (S, Omega) turned upside down is (S mirrored, Omega), and a side view cannot tell the hand,
# so the cross-section may come back mirrored and the map is the filament up to a proper rotation
# (tests/test_amyloid2d.py: the map's side views through that projector reproduce the class averages). helix_map's
# twist has helical.py's sign (symmetry_cc 1.00 at the twist it was made with, 0.64 at the other sign).
Z_SIGN = -1


@dataclass
class AmyloidSettings:
    rise_a: float = 4.75             # rise per subunit (A): one cross-section per rise (4.75 A for cross-beta amyloids)
    crossover_a: float = 0.0         # crossover distance (A: 180 deg of twist), e.g. read off a long class average;
                                     # 0: searched (crossover_min_a .. crossover_max_a) unless twist_deg is given
    twist_deg: float = 0.0           # twist per rise (deg; < 0 left-handed, RELION's sign); 0: -/+ 180 x rise /
                                     # crossover by hand
    hand: str = "left"               # with crossover_a: left (twist < 0: amyloids) or right
    crossover_min_a: float = 150.0   # crossover search range (A) ...
    crossover_max_a: float = 1600.0  # ...
    crossover_step_a: float = 50.0   # ... coarse step (A); the best is refined in steps of a fifth of it
    diameter_a: float = 0.0          # cross-section support (A, a disc); 0: 0.8 x the Class2D's tube width, else 0.75
                                     # x the box
    res_a: float = 0.0               # final resolution of the cross-section (A); 0: 2.5 x the classes' pixel, at
                                     # least 8
    res_start_a: float = 20.0        # first iterations at this resolution (A)
    n_iter: int = 30                 # iterations per seed
    seeds: int = 8                   # random starts; the best (mean score) is kept
    step_deg: float = 1.0            # azimuth sampling (deg; 360 / step bins)
    tilt_deg: float = 3.0            # in-plane tilt of each class searched within +- this (deg, 1 deg steps; 0: none)
    shift_a: float = 15.0            # shift across the axis searched within +- this (A)
    reg: float = 0.02                # Tikhonov weight (x the summed row weights)
    weight: str = "particles"        # class weights: particles (each class by its particle count) or equal
    seed: int = 0                    # random seed of the starts
    search_seeds: int = 3            # crossover search: random starts per half of the classes at every crossover (the
                                     # same starts at each: common random numbers); their spread sets the warning


def _dev(dev=None):
    if dev is not None:
        return torch.device(dev)
    return gpu.default() if gpu.available() else torch.device("cpu")


# ------------------------------------------------------------------------------------------------- the 2D projector
def project_section(S: torch.Tensor, angles_deg: torch.Tensor, chunk: int = 90) -> torch.Tensor:
    """1D projections (A, n) of a cross-section S (n, n; rows y, columns x, centre n // 2) at angles (deg): S turned
    counter-clockwise by the angle (engine.rot_grid's convention) and summed over its rows (y)."""
    n = S.shape[-1]
    if len(angles_deg) == 0:
        return S.new_zeros(0, n)
    out = []
    for i in range(0, len(angles_deg), chunk):
        a = angles_deg[i:i + chunk]
        g = rot_grid(a, n, n)
        r = F.grid_sample(S[None, None].expand(len(a), 1, n, n), g, mode="bilinear", padding_mode="zeros",
                          align_corners=False)
        out.append(r[:, 0].sum(1))
    return torch.cat(out)


def _lowpass2(x: torch.Tensor, apix: float, res_a: float) -> torch.Tensor:
    """Images (..., h, w) low-passed at res_a (A): a raised-cosine edge from 0.9 to 1.1 x the cut frequency."""
    if not res_a or res_a <= 2 * apix:
        return x
    h, w = x.shape[-2:]
    ky = torch.fft.fftfreq(h, d=apix, device=x.device)[:, None]
    kx = torch.fft.rfftfreq(w, d=apix, device=x.device)[None]
    k = torch.sqrt(ky ** 2 + kx ** 2)
    k0 = 1.0 / res_a
    edge = 0.1 * k0
    f = torch.clamp((k0 + edge - k) / (2 * edge), 0, 1)
    f = 0.5 - 0.5 * torch.cos(math.pi * f)
    return torch.fft.irfft2(torch.fft.rfft2(x) * f, s=(h, w))


def _disc(n: int, radius_px: float, dev, soft: float = 2.0) -> torch.Tensor:
    r = torch.arange(n, device=dev, dtype=torch.float32) - n // 2
    rr = torch.sqrt(r[:, None] ** 2 + r[None] ** 2)
    return torch.clamp((radius_px + soft - rr) / soft, 0, 1)


def reconstruct(M: torch.Tensor, W: torch.Tensor, step_deg: float, support: torch.Tensor, reg: float,
                x0: torch.Tensor | None = None, iters: int = CG_ITERS, apix: float = REG_APIX) -> torch.Tensor:
    """The cross-section (n, n) whose projections at the bins' angles fit the binned rows best: M (B, n) the weighted
    sums of the rows in each bin, W (B,) their weights; min sum_b W_b |P_b S - M_b / W_b|^2 + lam |S|^2 over S
    inside support, by conjugate gradients on the normal equations (P^T by autograd: the exact adjoint).
    lam = reg sum(W) REG_APIX / apix: the normal operator at a given frequency in 1/A grows as 1 / pixel size (a
    projection sums the pixels along a line of fixed length in A), so reg means the same at every pixel size (it is
    the weight at REG_APIX A/px; 0.02 there is what the tau PHF classes were fitted with)."""
    B, n = M.shape
    used = W > 0
    if not bool(used.any()):                 # no row inside any class mask: nothing to fit
        return torch.zeros(n, n, device=M.device) if x0 is None else x0.clone()
    ang = torch.arange(B, device=M.device, dtype=torch.float32)[used] * step_deg
    Wu, Mu = W[used], M[used]
    lam = reg * float(Wu.sum()) * REG_APIX / float(apix)

    def P(x):                           # each projection without its mean: the rows' level (background, contrast
        p = project_section(x * support, ang)     # offset) is not data (with it, the disc filled up and rang at its edge)
        return p - p.mean(-1, keepdim=True)

    def PT(y):
        x = torch.zeros(n, n, device=M.device, requires_grad=True)
        with torch.enable_grad():
            (P(x) * y).sum().backward()
        return x.grad.detach()

    def op(x):
        return PT(Wu[:, None] * P(x)) + lam * x * support

    b = PT(Mu)
    x = torch.zeros(n, n, device=M.device) if x0 is None else x0.clone()
    r = b - op(x)
    p = r.clone()
    rs = float((r * r).sum())
    b2 = float((b * b).sum()) + 1e-30
    for _ in range(iters):
        Ap = op(p)
        a = rs / max(float((p * Ap).sum()), 1e-30)
        x = x + a * p
        r = r - a * Ap
        rs2 = float((r * r).sum())
        if rs2 < 1e-10 * b2:
            break
        p = r + (rs2 / rs) * p
        rs = rs2
    return x * support


# ------------------------------------------------------------------------------------------------- the classes
def straighten(images, pops=None, angles=None) -> tuple[np.ndarray, np.ndarray]:
    """Class averages (K, n, n) turned with their filament axis along x (orient2d.class_angles, or angles given):
    returns (turned images, angles deg)."""
    from .orient2d import class_angles, rotate
    imgs = np.asarray(images, np.float32)
    a = class_angles(imgs, pops) if angles is None else np.asarray(angles, np.float32)
    return rotate(imgs, a), a


def class_rows(turned: np.ndarray) -> np.ndarray:
    """(K, L, n): each turned class as rows z (along the axis) x u (across it)."""
    t = np.transpose(np.asarray(turned, np.float32), (0, 2, 1))
    return np.ascontiguousarray(t if Z_SIGN > 0 else t[:, ::-1])


class Classes:
    """The class rows on the device, with their variants (either way round x in-plane tilts) at one resolution."""

    def __init__(self, rows: np.ndarray, apix: float, weights, n_s: int, tilt_deg: float, dev):
        self.dev = dev
        self.x = torch.as_tensor(rows, dtype=torch.float32, device=dev)          # (K, L, n)
        self.K, self.L, self.n = self.x.shape
        self.apix = float(apix)
        self.w = torch.as_tensor(np.asarray(weights, np.float64), dtype=torch.float32, device=dev)
        self.n_s = int(n_s)
        nt = int(round(tilt_deg)) if tilt_deg and tilt_deg > 0 else 0
        self.tilts = torch.arange(-nt, nt + 1, dtype=torch.float32, device=dev)
        self.res = None

    def at(self, res_a: float):
        """Variants v (K, 2, T, L, n_s) at res_a: way round (0 as is, 1 turned by 180 deg) x tilt, cropped to n_s
        across the axis, each normalised (mean 0, sd 1 over its used rows); row weights rw (K, 2, T, L)."""
        if self.res == res_a:
            return
        K, L, n = self.K, self.L, self.n
        self.v = self.rw = None                                    # (the last resolution's variants: free before sizing)
        b = max(L, n)
        T = len(self.tilts)
        z0, u0 = (b - L) // 2, (b - n) // 2
        c, h = n // 2, self.n_s // 2
        # memory: the variants are kept on the device when they fit in a third of what may
        # be planned, else on the host (moved per class when used); the rotations run in class chunks sized from it
        free = _budget(self.dev)
        keep_dev = K * 2 * T * L * self.n_s * 4 <= free // 3
        store = self.dev if keep_dev else torch.device("cpu")
        per_class = 4 * T * b * b * 6 + 4 * 2 * T * L * self.n_s * 4      # input, grid (x2), output, variants
        chunk = max(1, int((free // (1 if not keep_dev else 2)) // max(per_class, 1)))
        g1 = rot_grid(self.tilts, b, b)                                       # (T, b, b, 2)
        vs, rws = [], []
        for k0 in range(0, K, chunk):
            x = _lowpass2(self.x[k0:k0 + chunk], self.apix, res_a)
            kc = len(x)
            img = torch.zeros(kc, b, b, device=self.dev)        # square frame for the in-plane tilts
            img[:, z0:z0 + L, u0:u0 + n] = x
            v = F.grid_sample(img[:, None].expand(kc, T, b, b).reshape(kc * T, 1, b, b), g1.repeat(kc, 1, 1, 1),
                              mode="bilinear", padding_mode="zeros", align_corners=False).view(kc, T, b, b)
            del img
            v = v[:, :, z0:z0 + L, u0:u0 + n]
            v = torch.stack([v, turn180(v)], 1)               # (kc, 2, T, L, n): way 1 = turned by 180 deg
            v = v[..., c - h:c - h + self.n_s].contiguous()
            e = v.var(-1)                                       # flat across the axis: outside the class mask
            med = e.median(-1, keepdim=True).values.clamp_min(1e-20)
            rw = (e > ROW_KEEP * med).float()
            v = (v - v.mean(-1, keepdim=True)) * rw[..., None]   # each row's own level out (as the projector's)
            sd = torch.sqrt(v.pow(2).sum((-1, -2), keepdim=True)
                            / (rw.sum(-1)[..., None, None] * self.n_s).clamp_min(1))
            vs.append((v / sd.clamp_min(1e-12)).to(store))
            rws.append(rw.to(store))
            del v
        self.v, self.rw, self.res = torch.cat(vs), torch.cat(rws), res_a

    def var(self, k: int):
        """Class k's variants (2, T, L, n_s) and row weights (2, T, L) on the device."""
        return self.v[k].to(self.dev, non_blocking=True), self.rw[k].to(self.dev, non_blocking=True)


def turn180(x: torch.Tensor) -> torch.Tensor:
    """x (..., L, n) turned by 180 deg about pixel (L // 2, n // 2): i -> 2 c - i along both axes (a plain flip moves an
    even axis's centre by one pixel)."""
    y = x.flip(-1, -2)
    if x.shape[-2] % 2 == 0:
        y = torch.roll(y, 1, -2)
    if x.shape[-1] % 2 == 0:
        y = torch.roll(y, 1, -1)
    return y


def _budget(dev) -> int:
    """Bytes this job may plan to use on dev (engine.gpu_free; 4 GB on the CPU)."""
    if gpu.is_gpu(dev):
        from .engine import gpu_free
        cached = max(0, gpu.memory_reserved(dev) - gpu.memory_allocated(dev))
        return max(int(gpu_free(dev)) + int(cached), 256 << 20)       # (blocks torch holds cached are ours to use)
    return 4 << 30


# ------------------------------------------------------------------------------------------------- one model
def _row_angles(L: int, apix: float, omega: float) -> torch.Tensor:
    """Angle offset (deg) of each row z from the class's centre row (L // 2)."""
    return (torch.arange(L, dtype=torch.float32) - L // 2) * apix * omega


def _insert(cl: Classes, st: dict, omega: float, step: float, B: int, ks=None):
    """Binned rows: M (B, n_s), W (B,) from every class at its pose (st: phase deg, way, tilt index, shift px)."""
    dev = cl.dev
    M = torch.zeros(B, cl.n_s, device=dev)
    W = torch.zeros(B, device=dev)
    da = _row_angles(cl.L, cl.apix, omega).to(dev)
    for k in (range(cl.K) if ks is None else ks):
        vk, rk = cl.var(k)
        rows = vk[st["way"][k], st["tilt"][k]]                      # (L, n_s)
        rw = rk[st["way"][k], st["tilt"][k]] * cl.w[k]
        s = int(st["shift"][k])
        if s:
            rows = torch.roll(rows, -s, -1)                          # the class moved by -shift: on the model's axis
        a = (st["phase"][k] + da) / step
        a0 = torch.floor(a)
        f = (a - a0)
        i0 = a0.long() % B
        i1 = (i0 + 1) % B
        M.index_add_(0, i0, rows * (rw * (1 - f))[:, None])
        M.index_add_(0, i1, rows * (rw * f)[:, None])
        W.index_add_(0, i0, rw * (1 - f))
        W.index_add_(0, i1, rw * f)
    return M, W


def _align(cl: Classes, Tab: torch.Tensor, omega: float, step: float, max_shift: int, ks=None) -> dict:
    """Every class against the projections Tab (B, n_s) of the current cross-section: the best phase (bin), way round,
    tilt and shift across the axis by normalised correlation with the predicted crossover image."""
    B, n = Tab.shape
    dev = cl.dev
    Tab = Tab - Tab.mean(1, keepdim=True)
    FT = torch.fft.rfft(Tab, dim=-1)                               # (B, nk)
    FT[:, 0] = 0
    da = _row_angles(cl.L, cl.apix, omega).to(dev) / step
    a0 = torch.floor(da)
    f = (da - a0)                                                  # (L,)
    phi = torch.arange(B, device=dev)
    i0 = (phi[:, None] + a0.long()[None]) % B                     # (B, L)
    i1 = (i0 + 1) % B
    nrm_row = (Tab ** 2).sum(1)                                    # (B,)
    max_shift = min(int(max_shift), n // 2 - 1)                    # (wider would wrap round the crop)
    signed = torch.arange(-max_shift, max_shift + 1, device=dev)
    shifts = signed % n
    T = len(cl.tilts)
    V, nk = 2 * T, FT.shape[-1]
    # the azimuths in blocks sized from the free memory: per azimuth the gathered projections F0 / F1 (L, nk complex
    # each) and a class's correlations (V, nk complex, V x n real); one block (computed once) when they all fit
    per_bin = 2 * cl.L * nk * 8 + V * (nk * 8 + 2 * n * 4)
    nb = int(min(B, max(1, _budget(dev) // 2 // max(per_bin, 1))))
    blocks = [(b0, min(B, b0 + nb)) for b0 in range(0, B, nb)]

    def gathered(b0, b1):                                          # predicted row z at phase phi: (1 - f_z) T[i0] +
        return FT[i0[b0:b1]].conj(), FT[i1[b0:b1]].conj()          # f_z T[i1]
    cache = gathered(*blocks[0]) if len(blocks) == 1 else None
    out = dict(phase=np.zeros(cl.K), way=np.zeros(cl.K, int), tilt=np.zeros(cl.K, int), shift=np.zeros(cl.K, int),
               score=np.zeros(cl.K))
    for k in (range(cl.K) if ks is None else ks):
        vk, rk = cl.var(k)
        v = vk.reshape(-1, cl.L, n)                                # (V, L, n): way x tilt
        rw = rk.reshape(-1, cl.L)
        Fv = torch.fft.rfft(v, dim=-1)                             # (V, L, nk)
        Fv[..., 0] = 0
        Fa, Fb = Fv * (1 - f)[None, :, None], Fv * f[None, :, None]
        vn = v.pow(2).sum((1, 2))                                  # (V,)
        best = (-2.0, 0, 0, max_shift)                             # (an all-NaN score decodes to shift 0)
        for b0, b1 in blocks:
            F0, F1 = cache if cache is not None else gathered(b0, b1)
            G = torch.einsum("vzk,bzk->vbk", Fa, F0) + torch.einsum("vzk,bzk->vbk", Fb, F1)
            cc = torch.fft.irfft(G, n=n, dim=-1)[..., shifts]      # (V, nb, S)
            # |prediction|^2 over the class's used rows (approximately: rows interpolated, norms mixed linearly)
            pn = (torch.einsum("vz,bz->vb", rw * (1 - f)[None], nrm_row[i0[b0:b1]])
                  + torch.einsum("vz,bz->vb", rw * f[None], nrm_row[i1[b0:b1]]))
            sc = cc / (torch.sqrt(pn[..., None].clamp_min(1e-20)) * torch.sqrt(vn[:, None, None].clamp_min(1e-20)))
            j = int(sc.argmax())
            val = float(sc.view(-1)[j])
            if val > best[0]:
                vi, rem = divmod(j, (b1 - b0) * len(shifts))
                bi, si = divmod(rem, len(shifts))
                best = (val, vi, b0 + bi, si)
        val, vi, bi, si = best
        out["way"][k], out["tilt"][k] = divmod(vi, T)
        out["phase"][k] = bi * step
        out["shift"][k] = int(signed[si])
        out["score"][k] = val
    return out


def _variation_scores(cl: Classes, section: torch.Tensor, al: dict, omega: float, step: float, ks) -> np.ndarray:
    """Per class of ks: how much of what changes along the axis is explained. The class's fitted crossover image (the
    section's projections at the angles of its rows) and the class itself, each with its mean row removed (the part
    every row shares - the filament's central ridge, which any twist fits - taken out), over the rows the class
    holds. A wrong crossover leaves this low where the whole-image score (_align's) hardly moves."""
    dev = cl.dev
    da = _row_angles(cl.L, cl.apix, omega).to(dev)
    out = np.zeros(cl.K)
    for k in ks:
        vk, rk = cl.var(k)
        way, tilt = int(al["way"][k]), int(al["tilt"][k])
        obs, rw = vk[way, tilt], rk[way, tilt]                                    # (L, n_s), (L,)
        sh = int(al["shift"][k])
        if sh:
            obs = torch.roll(obs, -sh, -1)                                        # (as _insert: onto the model's axis)
        pred = project_section(section, float(al["phase"][k]) + da)
        pred = pred - pred.mean(-1, keepdim=True)
        ws = rw.sum().clamp_min(1.0)
        o = (obs - (obs * rw[:, None]).sum(0, keepdim=True) / ws) * rw[:, None]
        q = (pred - (pred * rw[:, None]).sum(0, keepdim=True) / ws) * rw[:, None]
        # (the explained share of the class's variation at the scale of the fit, not a normalised correlation: a
        # crossover so long that the prediction hardly changes along the axis then explains little, where a
        # correlation divides its size out and rises with the crossover)
        out[k] = float(1.0 - ((o - q) ** 2).sum() / (o * o).sum().clamp_min(1e-20))
    return out


def _schedule(it: int, n_iter: int, r0: float, r1: float) -> float:
    half = max(1, n_iter // 2)
    if it >= half or r0 <= r1:
        return r1
    return float(r0 * (r1 / r0) ** (it / half))


def fit_model(cl: Classes, omega: float, s: AmyloidSettings, rng: np.random.Generator, res_a: float,
              n_iter: int | None = None, log=None, ks=None) -> dict:
    """One seed: random phases and ways round, then n_iter reconstruction / alignment rounds, on the classes ks (all:
    None). The starts are drawn for all K classes, so a class starts the same way in every subset and at every
    crossover given the same generator seed (common random numbers)."""
    step = float(s.step_deg)
    B = int(round(360.0 / step))
    n_iter = int(s.n_iter if n_iter is None else n_iter)
    ks = np.arange(cl.K) if ks is None else np.asarray(ks)
    support = _disc(cl.n_s, 0.5 * s.diameter_a / cl.apix, cl.dev)
    max_shift = max(0, int(round(s.shift_a / cl.apix)))
    st = dict(phase=rng.uniform(0, 360, cl.K), way=rng.integers(0, 2, cl.K), tilt=np.full(cl.K, len(cl.tilts) // 2),
              shift=np.zeros(cl.K, int), score=np.zeros(cl.K))
    w = cl.w.cpu().numpy()

    def mean_score(sc):
        return float((sc[ks] * w[ks]).sum() / max(float(w[ks].sum()), 1e-12))
    S, hist = None, []
    for it in range(n_iter):
        r = _schedule(it, n_iter, max(s.res_start_a, res_a), res_a)
        cl.at(r)
        M, W = _insert(cl, st, omega, step, B, ks)
        S = _lowpass2(reconstruct(M, W, step, support, s.reg, S, apix=cl.apix), cl.apix, r) * support
        Tab = project_section(S, torch.arange(B, device=cl.dev, dtype=torch.float32) * step)
        new = _align(cl, Tab, omega, step, max_shift, ks)
        moved = float(np.mean(np.abs(((new["phase"][ks] - st["phase"][ks] + 180) % 360) - 180) > 1.5 * step))
        for key in st:
            st[key][ks] = new[key][ks]
        sc = mean_score(st["score"])
        hist.append(dict(it=it + 1, res_a=round(r, 2), score=round(sc, 5), moved=round(moved, 3)))
        if log:
            log(f"[amyloid] it {it + 1} res {r:.1f} A score {sc:.4f} moved {moved:.2f}")
    cl.at(res_a)
    M, W = _insert(cl, st, omega, step, B, ks)
    S = _lowpass2(reconstruct(M, W, step, support, s.reg, S, apix=cl.apix), cl.apix, res_a) * support
    return dict(section=S, state=st, score=mean_score(st["score"]), history=hist)


def halves_of(w: np.ndarray) -> list[np.ndarray]:
    """The classes in two halves of about equal weight (alternating by weight)."""
    order = np.argsort(-np.asarray(w), kind="stable")
    return [np.sort(order[0::2]), np.sort(order[1::2])]


def held_out_score(cl: Classes, omega: float, s: AmyloidSettings, res_a: float, seeds: int = 2,
                   n_iter: int | None = None, seed: int = 0) -> dict:
    """Each class scored against a cross-section it took no part in: the classes in two halves, each half fitted alone
    (its own poses and cross-section, `seeds` random starts, the best by its own score), the other half aligned afresh
    to it (every azimuth, way, tilt, shift). The score: the weighted mean of the held-out classes' scores of the best
    starts; per start its held-out score too (spread: their sd). The starts are generator seeds (seed, i), the same at
    every crossover (common random numbers). In-sample scores rise with longer crossovers (a class then spans fewer
    angles and the cross-section bends to fit it; tau PHF: flat from 750 to 850 A); held out they do not."""
    step = float(s.step_deg)
    B = int(round(360.0 / step))
    max_shift = max(0, int(round(s.shift_a / cl.apix)))
    w = cl.w.cpu().numpy()
    halves = halves_of(w)
    if min(len(h) for h in halves) == 0:
        raise ValueError("held-out scoring needs at least 2 classes")
    per_seed = np.zeros((max(1, int(seeds)), cl.K))
    vper = np.zeros_like(per_seed)
    fit = np.full((max(1, int(seeds)), 2), -np.inf)
    for i in range(per_seed.shape[0]):
        for h in (0, 1):
            train, test = halves[1 - h], halves[h]
            r = fit_model(cl, omega, s, np.random.default_rng([int(seed), i]), res_a, n_iter, ks=train)
            fit[i, h] = r["score"]
            Tab = project_section(r["section"], torch.arange(B, device=cl.dev, dtype=torch.float32) * step)
            al = _align(cl, Tab, omega, step, max_shift, test)
            per_seed[i, test] = al["score"][test]
            vper[i, test] = _variation_scores(cl, r["section"], al, omega, step, test)[test]
    wsum = max(float(w.sum()), 1e-12)
    ho = (per_seed * w[None]).sum(1) / wsum                       # each start's held-out score
    vho = (vper * w[None]).sum(1) / wsum
    best, vbest = np.zeros(cl.K), np.zeros(cl.K)                  # per half: the start that fitted its training half best
    for h in (0, 1):
        i = int(np.argmax(fit[:, h]))
        best[halves[h]] = per_seed[i, halves[h]]
        vbest[halves[h]] = vper[i, halves[h]]
    return dict(score=float((best * w).sum() / wsum), per_seed=[round(float(x), 5) for x in ho],
                sd=float(np.std(ho, ddof=1)) if len(ho) > 1 else 0.0, fit=float(fit.max(0).mean()),
                vscore=float((vbest * w).sum() / wsum), vsd=float(np.std(vho, ddof=1)) if len(vho) > 1 else 0.0)


def run_seeds(cl: Classes, omega: float, s: AmyloidSettings, res_a: float, seeds: int, n_iter: int | None = None,
              seed: int = 0, log=None) -> dict:
    best, scores = None, []
    for i in range(max(1, int(seeds))):
        r = fit_model(cl, omega, s, np.random.default_rng([int(seed), i]), res_a, n_iter)
        scores.append(round(r["score"], 5))
        if best is None or r["score"] > best["score"]:
            best = dict(r, seed_index=i)
    best["seed_scores"] = scores
    if log:
        log(f"[amyloid] crossover {180.0 / abs(omega):.0f} A: seeds {scores} (best {best['score']:.4f})")
    return best


# ------------------------------------------------------------------------------------------------- crossover
def crossover_from_width(rows: np.ndarray, apix: float, min_a: float = 300.0) -> dict:
    """The crossover from the classes' width profiles: per class the width of each row (sd of its positive density
    across the axis), its autocorrelation along the axis summed over classes; the first maximum beyond min_a (A) is
    the crossover (the width repeats every 180 deg of turn). Long classes (> 1.2 crossovers) only give a clear peak."""
    x = np.asarray(rows, np.float64)
    K, L, n = x.shape
    u = np.arange(n) - n // 2
    p = np.clip(x - np.median(x, axis=(1, 2), keepdims=True), 0, None)
    tot = p.sum(-1)
    w = np.sqrt((p * u ** 2).sum(-1) / np.maximum(tot, 1e-12))         # (K, L)
    ok = tot > 0.3 * np.median(tot, axis=1, keepdims=True)
    ac = np.zeros(L)
    cnt = np.zeros(L)
    for k in range(K):
        z = np.flatnonzero(ok[k])
        if len(z) < 8:
            continue
        a, b = z[0], z[-1] + 1
        y = w[k, a:b] - w[k, a:b].mean()
        m = len(y)
        c = np.correlate(y, y, "full")[m - 1:]
        ac[:m] += c
        cnt[:m] += np.arange(m, 0, -1)
    ac = ac / np.maximum(cnt, 1)
    lag = np.arange(L) * apix
    good = (lag >= min_a) & (cnt > 0.25 * cnt.max())
    if not good.any() or ac[0] <= 0:
        return dict(crossover_a=None, why="the classes are shorter than the shortest crossover looked for")
    i = np.flatnonzero(good)
    loc = [j for j in i[1:-1] if ac[j] >= ac[j - 1] and ac[j] >= ac[j + 1] and ac[j] > 0]
    if not loc:
        return dict(crossover_a=None, why="no maximum of the width's autocorrelation within the classes' length",
                    profile=dict(lag_a=lag.tolist(), ac=(ac / ac[0]).tolist()))
    j = max(loc, key=lambda q: ac[q])
    prof = dict(lag_a=lag.round(2).tolist(), ac=(ac / ac[0]).round(4).tolist())
    if ac[j] / ac[0] < WIDTH_MIN:
        return dict(crossover_a=None, why=f"the width's autocorrelation peaks at {lag[j]:.0f} A with only "
                                          f"{ac[j] / ac[0]:.2f} of its zero-lag value", profile=prof)
    return dict(crossover_a=round(float(lag[j]), 1), strength=round(float(ac[j] / ac[0]), 3), profile=prof)


def omega_of(crossover_a: float, twist_sign: float) -> float:
    """deg per A along the axis."""
    return float(twist_sign) * 180.0 / float(crossover_a)


NULLS = ("shuffle", "shift", "phase")


def null_rows(rows: np.ndarray, rng: np.random.Generator, kind: str = "phase") -> np.ndarray:
    """Class rows (K, L, n) with the turning along the axis taken out and the rest of each class kept, for the null of
    the crossover search. shuffle: the rows in a random order (also destroys the smoothness along the axis, which any
    model partly explains); shift: each column across the axis shifted circularly along the axis by its own amount (the
    smoothness along the axis stays, the relation between the columns goes); phase: the Fourier phases of each
    class image randomised (approximately its power spectrum, so its smoothness in both directions, stays)."""
    x = np.asarray(rows, np.float64)
    K, L, n = x.shape
    if kind == "shuffle":
        return np.stack([c[rng.permutation(L)] for c in x]).astype(np.float32)
    if kind == "shift":
        out = np.empty_like(x)
        for k in range(K):
            for u in range(n):
                out[k, :, u] = np.roll(x[k, :, u], int(rng.integers(L)))
        return out.astype(np.float32)
    if kind == "phase":
        out = np.empty_like(x)
        for k in range(K):
            F = np.fft.rfft2(x[k])
            ph = np.exp(2j * np.pi * rng.random(F.shape))
            ph[0, 0] = 1.0
            out[k] = np.fft.irfft2(F * ph, s=(L, n))
        return out.astype(np.float32)
    raise ValueError(f"null {kind!r}: one of {NULLS}")


# ------------------------------------------------------------------------------------------------- the whole model
def resolve_twist(s: AmyloidSettings) -> tuple[float | None, float]:
    """(crossover A or None = search, twist sign) from the settings."""
    if s.twist_deg:
        return 180.0 * s.rise_a / abs(s.twist_deg), math.copysign(1.0, s.twist_deg)
    hand = str(s.hand).lower()
    if hand not in ("left", "right"):
        raise ValueError("hand: left or right")
    return (float(s.crossover_a) if s.crossover_a else None), (-1.0 if hand == "left" else 1.0)


def initial_model(turned, pops, apix: float, s: AmyloidSettings, dev=None, log=print) -> dict:
    """The cross-section, crossover and twist from class averages turned with their axis along x (straighten)."""
    t0 = time.perf_counter()
    dev = _dev(dev)
    log = log or (lambda *a: None)
    rows = class_rows(turned)
    K, L, n = rows.shape
    if s.diameter_a <= 0:
        s = replace(s, diameter_a=0.75 * n * apix)
    res = float(s.res_a) or max(8.0, 2.5 * apix)
    n_s = int(min(n - n % 2, 2 * math.ceil(0.5 * (s.diameter_a + 2 * s.shift_a) / apix) + 2))   # even, <= n
    w = np.ones(K) if str(s.weight).lower() == "equal" or pops is None else np.asarray(pops, np.float64)
    w = w / max(w.mean(), 1e-12)
    cl = Classes(rows, apix, w, n_s, s.tilt_deg, dev)
    width = crossover_from_width(rows, apix, min_a=0.6 * s.crossover_min_a)
    crossover, sign = resolve_twist(s)
    search, search_sd, null = [], None, None
    if crossover is None and K < 4:
        raise ValueError(f"the crossover search scores each half of the classes against the other half: it needs at "
                         f"least 4 classes ({K} here) - give crossover_a or twist_deg")
    if crossover is None:
        lo, hi, st = float(s.crossover_min_a), float(s.crossover_max_a), float(s.crossover_step_a)
        if not 0 < lo < hi or st <= 0:
            raise ValueError("crossover search: 0 < crossover_min_a < crossover_max_a, crossover_step_a > 0")
        n_quick = max(8, int(s.n_iter) // 2)
        ns = max(2, int(s.search_seeds))                          # (a spread needs at least 2 starts)

        def score(d):
            om = omega_of(d, sign)
            r = held_out_score(cl, om, s, res, ns, n_quick, seed=int(s.seed))
            search.append(dict(crossover_a=round(float(d), 1), score=round(r["vscore"], 5), sd=round(r["vsd"], 5),
                               whole=round(r["score"], 5), per_seed=r["per_seed"], fit=round(r["fit"], 5)))
            log(f"[amyloid] crossover {d:.0f} A: held-out score {r['vscore']:.4f} (whole image {r['score']:.4f}, "
                f"starts {r['per_seed']}, fit {r['fit']:.4f})")
            return r["vscore"]
        grid = np.arange(lo, hi + 0.5 * st, st)
        sc = [score(float(d)) for d in grid]
        # the best at the edge of the range: the range grows by one step at a time (down to EXTEND_MIN_A, up to
        # EXTEND_MAX_A) until the best lies inside, so a crossover outside the default range is still found
        while True:
            d0 = float(grid[int(np.nanargmax(sc))])
            if d0 <= grid[0] + 1e-6 and grid[0] - st >= EXTEND_MIN_A:
                grid = np.concatenate([[grid[0] - st], grid])
                sc = [score(float(grid[0]))] + sc
            elif d0 >= grid[-1] - 1e-6 and grid[-1] + st <= EXTEND_MAX_A:
                grid = np.concatenate([grid, [grid[-1] + st]])
                sc = sc + [score(float(grid[-1]))]
            else:
                break
        lo, hi = float(grid[0]), float(grid[-1])
        fine = np.arange(max(lo, d0 - st), min(hi, d0 + st) + 1e-6, st / 5.0)
        for d in fine:
            if not any(abs(d - x["crossover_a"]) < 1e-3 for x in search):
                score(float(d))
        allv = sorted(search, key=lambda q: -q["score"])
        crossover = float(allv[0]["crossover_a"])
        search_sd = float(np.sqrt(np.mean([q["sd"] ** 2 for q in search])))
        # the null: the same classes with their rows in a random order (the turning along the axis destroyed, the
        # rows kept) scored at the best crossover; a model with a twist fits some of the noise held out as well, so
        # the crossover is a measurement only where the classes beat this by more than the starts' spread
        kinds = {}
        for kn in dict.fromkeys((NULL_KIND,) + tuple(NULL_KINDS)):
            vals = []
            for rep in range(NULL_REPS):
                cl0 = Classes(null_rows(rows, np.random.default_rng(int(s.seed) + 17 + rep), kn), apix, w, n_s,
                              s.tilt_deg, dev)
                r0 = held_out_score(cl0, omega_of(crossover, sign), s, res, ns, n_quick, seed=int(s.seed))
                vals.append((float(r0["vscore"]), float(r0["vsd"])))
                del cl0
            kinds[kn] = dict(score=float(np.mean([v[0] for v in vals])),
                             sd=float(max(np.std([v[0] for v in vals]), np.mean([v[1] for v in vals]))))
        # the best is the largest of len(search) scores, each with the starts' spread, and the null is one score: the
        # best crossover is scored again from other starts, so the score compared is not the one chosen for its luck
        r1 = held_out_score(cl, omega_of(crossover, sign), s, res, ns, n_quick, seed=int(s.seed) + 29)
        null = dict(kinds[NULL_KIND], kind=NULL_KIND, kinds=kinds, best_again=float(r1["vscore"]),
                    best_again_sd=float(r1["vsd"]))
        log(f"[amyloid] the same classes with the turning along the axis taken out ({NULL_KIND}): held-out score "
            f"{null['score']:.4f}")
        log(f"[amyloid] crossover search {lo:g}-{hi:g} A ({len(search)} values, each half of the classes fitted from "
            f"{ns} starts of {n_quick} iterations): best {crossover:.0f} A (held-out score {allv[0]['score']:.4f}; "
            f"spread over starts {search_sd:.4f})")
    omega = omega_of(crossover, sign)
    best = run_seeds(cl, omega, s, res, s.seeds, None, int(s.seed) + 1, log)
    twist = sign * 180.0 * s.rise_a / crossover
    st = best["state"]
    return dict(null=(null if search else None), section=best["section"].detach().cpu().numpy(),
                crossover_a=round(crossover, 1),
                twist_deg=round(twist, 4), rise_a=s.rise_a, omega_deg_per_a=omega, score=round(best["score"], 5),
                seed_scores=best["seed_scores"], history=best["history"], res_a=res, diameter_a=s.diameter_a,
                n_s=n_s, apix=apix, search=sorted(search, key=lambda q: q["crossover_a"]), search_sd=search_sd, width=width,
                classes=[dict(phase_deg=round(float(st["phase"][k]), 1), way=int(st["way"][k]),
                              tilt_deg=float(cl.tilts[st["tilt"][k]]), shift_a=round(float(st["shift"][k]) * apix, 1),
                              score=round(float(st["score"][k]), 4)) for k in range(K)],
                rows=rows, seconds=round(time.perf_counter() - t0, 1))


def fitted_rows(rows: np.ndarray, tilts_deg) -> np.ndarray:
    """The class rows (K, L, n) each turned by its fitted in-plane tilt (deg) as the fit turned them (Classes.at: a
    square frame, rot_grid): the frame predicted_images' model images are in."""
    x = torch.as_tensor(np.asarray(rows, np.float32))
    K, L, n = x.shape
    b = max(L, n)
    z0, u0 = (b - L) // 2, (b - n) // 2
    img = torch.zeros(K, 1, b, b)
    img[:, 0, z0:z0 + L, u0:u0 + n] = x
    g = rot_grid(torch.as_tensor(np.asarray(tilts_deg, np.float32)), b, b)
    v = F.grid_sample(img, g, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
    return v[:, z0:z0 + L, u0:u0 + n].numpy()


def predicted_images(section: np.ndarray, r: dict, L: int) -> np.ndarray:
    """Each class's predicted crossover image (K, L, n_s) at its fitted pose (rows z x u, as class_rows), in the frame
    of the class turned by its fitted in-plane tilt (fitted_rows)."""
    S = torch.as_tensor(section, dtype=torch.float32)
    da = _row_angles(L, r["apix"], r["omega_deg_per_a"])
    out = []
    for c in r["classes"]:
        P = project_section(S, (c["phase_deg"] + da))
        P = torch.roll(P, int(round(c["shift_a"] / r["apix"])), -1)
        if c["way"]:
            P = turn180(P)
        out.append(P.numpy())
    return np.stack(out)


# ------------------------------------------------------------------------------------------------- the 3D map
def helix_map(section: np.ndarray, apix_s: float, twist_deg: float, rise_a: float, box: int, apix: float,
              dev=None) -> np.ndarray:
    """The 3D map (box^3, axis z, centre box // 2) at apix: slice z is the cross-section turned by
    theta(z) = (twist / rise) (z - box // 2) apix (deg; counter-clockwise for twist > 0, as the 2D model's)."""
    dev = _dev(dev)
    S = torch.as_tensor(np.asarray(section, np.float32), device=dev)
    n = S.shape[-1]
    if apix > apix_s * 1.01:                       # a coarser grid: low-pass first (no aliasing)
        S = _lowpass2(S, apix_s, 2.0 * apix)
    c = box // 2
    r = (torch.arange(box, device=dev, dtype=torch.float32) - c) * apix
    y, x = torch.meshgrid(r, r, indexing="ij")
    out = torch.empty(box, box, box, dtype=torch.float32)
    om = math.radians(twist_deg / rise_a)
    for z0 in range(0, box, 32):
        zz = torch.arange(z0, min(box, z0 + 32), device=dev, dtype=torch.float32)
        a = (zz - c) * apix * om
        ca, sa = torch.cos(a)[:, None, None], torch.sin(a)[:, None, None]
        xs = ca * x + sa * y                       # source = R(-theta) (x, y): content turned by +theta (rot_grid)
        ys = -sa * x + ca * y
        gx = (xs / apix_s + n // 2 + 0.5) / n * 2 - 1
        gy = (ys / apix_s + n // 2 + 0.5) / n * 2 - 1
        g = torch.stack([gx, gy], -1)
        v = F.grid_sample(S[None, None].expand(len(zz), 1, n, n), g, mode="bilinear", padding_mode="zeros",
                          align_corners=False)
        out[z0:z0 + len(zz)] = v[:, 0].cpu()
    return out.numpy()


def pseudo_21(rise_a: float, twist_deg: float) -> dict:
    """The same helix as a pseudo-2_1 screw (two protofilaments related by a near 2-fold screw: half the rise, 180 deg
    plus half the twist), the symmetry of e.g. tau PHFs (EMD-0259: 2.37 A, 179.45 deg)."""
    return dict(rise_a=round(0.5 * rise_a, 4), twist_deg=round(180.0 + 0.5 * twist_deg, 4))


# ================================================================================================= the job
@dataclass
class AmyloidInitialModelSettings(AmyloidSettings):
    use_classes: tuple = ()          # class numbers (1-based) of the 2D classification used; empty: a Select's classes,
                                     # else every class holding at least min_particles. (Not named "classes":
                                     # jobinputs.check_made treats that name as a class setting of a poses input)
    min_particles: int = 20          # classes with fewer particles are left out
    map_box: int = 0                 # the map's box (px); 0: the class averages' length at map_apix, an even box
    map_apix: float = 0.0            # the map's pixel size (A); 0: the class averages' (e.g. the segments' to refine)
    protofilaments: int = 1          # the user's statement: 1 - one protofilament, the screw is rise_a / twist_deg; 2 - two
                                     # protofilaments related by a near 2-fold screw (tau PHF, A-beta 40, alpha-synuclein
                                     # pairs): the screw refined is the pseudo-2_1 one (half the rise, 180 deg plus half
                                     # the twist; summary refine). Never detected
    then_refine: str = "off"         # off, or helical: once finished, queue the helical refinement(s) of the particles
                                     # input from this map with the measured rise and twist (pseudo-2_1 second when
                                     # protofilaments is 2) and a Sharpen of the last (needs particles)
    gpus: str = "auto"               # GPUs: "auto" (one free GPU) or a list like "0"


def _classes_of(project, ref, wanted=()):
    """(Class2D / ClassAverages job, class numbers chosen 1-based, images (K, n, n), particles per class (K,), apix,
    source note) of a 2D classification or a Select of one. A Select: its particles' classes in the classification
    (the populations counted over the Select's particles only), the classes it stores as chosen (a Select of classes);
    one that stores none (a selection by values, a MapScore keep) gives the classes its particles fall in."""
    from .jobinputs import selection_origin
    from .maputil import read_mrc
    cj = project.job(ref)
    chosen = [int(c) for c in wanted or ()]
    sel = None
    if cj.type == "Select":
        sel = cj
        src = selection_origin(project, cj)
        if src is None:
            raise ValueError(f"{cj.name}: the classification it selected from is gone")
        chosen = chosen or [int(c) for c in (cj.params.get("classes") or [])]
        cj = src
    if cj.type not in ("Class2D", "ClassAverages"):
        raise ValueError(f"{cj.name} is a {cj.type}: give a 2D classification of filament segments (or a Select of "
                         f"one)")
    path = cj.find("classes.mrcs")
    if not path:
        raise ValueError(f"{cj.name} has no class averages")
    imgs, apix = read_mrc(path)
    imgs = np.asarray(imgs, np.float32)
    imgs = imgs[None] if imgs.ndim == 2 else imgs
    K = len(imgs)
    note = f"classes of {cj.name}"
    if cj.type == "Class2D":
        t = project.table(cj, "particles").read(["uid", "cls"])
        lab = np.asarray(t["cls"]).astype(int)
        if sel is not None:
            keep = np.isin(np.asarray(t["uid"], np.int64), np.asarray(project.selected_uids(sel), np.int64))
            if not keep.any():
                raise ValueError(f"none of {sel.name}'s particles is in {cj.name}'s classes")
            lab = lab[keep]
            note = f"{sel.name}'s {int(keep.sum()):,} particles in {cj.name}'s classes" + (
                "" if chosen else " (it names no classes: the classes they fall in)")
        pops = np.bincount(lab[lab >= 0], minlength=K)[:K]
    else:
        if sel is not None and not chosen:
            raise ValueError(f"{sel.name} names no classes of {cj.name}: choose them (Classes)")
        tab = {int(r["cls"]): r for r in project.summary_of(cj).get("table", []) if isinstance(r, dict) and "cls" in r}
        pops = np.array([int(tab.get(k + 1, {}).get("particles", 0)) for k in range(K)])
    bad = [c for c in chosen if not 1 <= c <= K]
    if bad:
        raise ValueError(f"{cj.name} has classes 1 to {K}: {bad} not among them")
    return cj, chosen, imgs, pops, float(apix), note


def classes_used(chosen, pops, min_particles: int, counted: bool = True) -> list[int]:
    """0-based classes a job uses - the same at make and at run: classes chosen (use_classes, or a Select's) are all
    used unless they hold no particle (when counts exist); otherwise every class with at least min_particles."""
    pops = np.asarray(pops)
    if chosen:
        return [c - 1 for c in chosen if not counted or pops[c - 1] > 0]
    return [k for k in range(len(pops)) if pops[k] >= max(1, int(min_particles))]


THEN_REFINE = ("off", "helical")


def beats_null(r: dict, kind: str | None = None) -> tuple[float, float, float]:
    """(score, margin, null score) of an initial_model result with a crossover search: the best crossover's held-out score as
    scored again from other starts (null best_again; the search's own best is the largest of its scores, chosen partly
    for its luck: straight ribbons, 0.29 and 0.32 at the search's best, 0.01 and 0.05 scored again) and NULL_SD sd of the
    difference with the null's score (the spread over starts of both). The classes show the filament turning when
    score - null score > margin."""
    nu = r["null"]
    top = float(nu.get("best_again", max(q["score"] for q in r["search"])))
    k = nu["kinds"][kind] if kind else nu
    return top, NULL_SD * math.hypot(float(r["search_sd"] or 0.0), float(k.get("sd") or 0.0)), float(k["score"])


def amyloid_job(project, class2d, particles, s: AmyloidInitialModelSettings, label: str = ""):
    """An AmyloidInitialModel job on a 2D classification of filament segments (or a Select of one). particles: the
    segments to refine (an Extract of the same picks at the refinement's box), for then_refine."""
    from .jobspec import params_of
    if class2d in (None, "", 0):
        raise ValueError("an amyloid initial model needs the 2D classes (a Class2D of filament segments, or a Select)")
    from .jobspec import refuse
    if s.crossover_a > 0 and s.twist_deg:            # (twist_deg won silently: resolve_twist)
        refuse("crossover_a and twist_deg both give the twist: set one (the other 0)")
    cj = project.job(class2d)
    src, chosen, imgs, pops, _, note = _classes_of(project, cj.id, s.use_classes)
    resolve_twist(s)
    if s.rise_a <= 0:
        raise ValueError("rise_a > 0 (4.75 A for cross-beta amyloids)")
    if int(s.protofilaments) not in (1, 2):
        raise ValueError("protofilaments: 1 (one protofilament) or 2 (two related by a near 2-fold screw), as you state it")
    if str(s.then_refine).lower() not in THEN_REFINE:
        raise ValueError(f"then_refine: one of {', '.join(THEN_REFINE)}")
    if str(s.then_refine).lower() != "off" and particles in (None, "", 0):
        raise ValueError("then_refine needs the particles input: the segments to refine (an Extract of the same picks "
                         "at the refinement's box), or set then_refine off")
    nb = 360.0 / s.step_deg if s.step_deg > 0 else 0.0
    if s.crossover_a < 0 or s.n_iter < 1 or s.seeds < 1 or not 0 < s.step_deg <= 5 or abs(nb - round(nb)) > 1e-6:
        raise ValueError("crossover_a >= 0, n_iter >= 1, seeds >= 1, step_deg in (0, 5] dividing 360")
    use = classes_used(chosen, pops, s.min_particles, bool(pops.sum()))
    if not use:
        raise ValueError(f"{note}: no class to use (" + ("the chosen classes hold no particles" if chosen else
                         f"none holds min_particles {s.min_particles}") + ")")
    if not s.crossover_a and not s.twist_deg and len(use) < 4:
        raise ValueError(f"the crossover search scores each half of the classes against the other half: it needs at "
                         f"least 4 classes, {len(use)} here ({note}, min_particles {s.min_particles}) - give "
                         f"crossover_a or twist_deg")
    params = dict(params_of(s), class2d=cj.id)
    ins = [cj]
    if particles not in (None, "", 0):
        pj = project.job(particles)                  # (an Extract or a Select of it: the input's types, checked by new_job)
        params["particles"] = pj.id
        ins.append(pj)
    return project.new_job("AmyloidInitialModel", params, ins, label or f"amyloid_of{cj.id:03d}")


@logged
def run_amyloid(project, job, log=print) -> dict:
    from .jobspec import settings_of
    from .plots3d import map_views_figure
    job = project.job(job)
    s = settings_of(job, AmyloidInitialModelSettings)
    t0 = time.time()
    cj, chosen, imgs, pops, apix, note = _classes_of(project, job.params["class2d"], s.use_classes)
    use = classes_used(chosen, pops, s.min_particles, bool(pops.sum()))
    if not use:
        raise ValueError(f"{note}: no class to use (" + ("the chosen classes hold no particles" if chosen else
                         f"none holds min_particles {s.min_particles}") + ")")
    log(f"[amyloid] {note}: {len(use)} classes used ({'chosen' if chosen else f'>= {s.min_particles} particles'})")
    weights = pops[use] if pops[use].sum() > 0 else None            # (no counts: equal weights)
    warnings = []
    diam = float(s.diameter_a)
    if diam <= 0 and cj.type == "Class2D":
        diam = TUBE_FRACTION * float(cj.params.get("helical_tube_a") or 0)
    n = imgs.shape[-1]
    if diam <= 0:
        diam = 0.75 * n * apix
    s = replace(s, diameter_a=min(diam, 0.95 * n * apix))
    log(f"[amyloid] {job.name}: {len(use)} classes of {cj.name} ({int(pops[use].sum()):,} segments), box {n} at "
        f"{apix:.3f} A/px ({n * apix:.0f} A long), cross-section {s.diameter_a:.0f} A across, rise {s.rise_a:g} A")
    turned, ang = straighten(imgs[use], weights)
    dev = _dev()
    r = initial_model(turned, weights, apix, s, dev=dev, log=log)
    if r["search"]:
        xs = [q["crossover_a"] for q in r["search"]]
        lo, hi = min(xs), max(xs)
        if r["crossover_a"] <= lo + 0.2 * s.crossover_step_a or r["crossover_a"] >= hi - 0.2 * s.crossover_step_a:
            warnings.append(f"the best crossover ({r['crossover_a']:.0f} A) lies at the edge of the range searched "
                            f"({lo:g}-{hi:g} A, the most the search grows to): give the crossover if a class shows it")
        top = sorted(r["search"], key=lambda q: -q["score"])
        far = [q for q in top[1:] if abs(q["crossover_a"] - r["crossover_a"]) > 2 * s.crossover_step_a]
        tol = 2.0 * float(r["search_sd"] or 0.0)            # two sd of the held-out score over the random starts
        if far and top[0]["score"] - far[0]["score"] < tol:
            warnings.append(f"a crossover of {far[0]['crossover_a']:.0f} A scores nearly as well "
                            f"({far[0]['score']:.4f} vs {top[0]['score']:.4f}, within two sd {tol:.4f} of the score "
                            f"over random starts): give the crossover if it can be read off a long class average")
    unresolved = False
    if r["search"] and r.get("null"):
        top0, tol0, nul0 = beats_null(r)
        if top0 - nul0 <= tol0:
            unresolved = True
            warnings.append(f"the classes do not show the filament turning: the best crossover "
                            f"({r['crossover_a']:.0f} A) has a held-out score of {top0:.4f}, the same classes with the "
                            f"turning along the axis taken out score {nul0:.4f}, and the difference is within {NULL_SD:g} sd "
                            f"({tol0:.4f}) of the scores over random starts ({len(use)} classes used); give crossover_a "
                            f"if it can be read off a long class, or classify more segments in longer boxes")
    span = n * apix / r["crossover_a"]
    if span < 0.3:
        warnings.append(f"the class averages span {span:.2f} crossovers: short classes constrain the cross-section "
                        f"weakly (longer boxes, or more classes along the crossover)")
    w = r["width"]
    if w.get("crossover_a") and abs(w["crossover_a"] - r["crossover_a"]) > 0.15 * r["crossover_a"]:
        warnings.append(f"the classes' width profile repeats every {w['crossover_a']:.0f} A, the model's crossover is "
                        f"{r['crossover_a']:.0f} A")
    spread = np.ptp(r["seed_scores"]) if len(r["seed_scores"]) > 1 else 0.0
    apix_o = float(s.map_apix) or apix
    box = int(s.map_box) or int(2 * round(0.5 * n * apix / apix_o))     # (the classes' length, at the map's pixel)
    vol = helix_map(r["section"], apix, r["twist_deg"], s.rise_a, box, apix_o, dev=dev)
    sd = float(vol.std()) or 1.0
    vol = (vol - float(np.median(vol))) / sd
    project.write_mrc(job.out("map.mrc"), vol.astype(np.float32), apix_o)
    project.write_mrc(job.out("cross_section.mrc"), r["section"][None].astype(np.float32), apix)
    pred = predicted_images(r["section"], r, r["rows"].shape[1])
    obs = fitted_rows(r["rows"], [c["tilt_deg"] for c in r["classes"]])    # (the model images are in this frame)
    np.savez_compressed(job.out("classes_vs_model.npz"), rows=r["rows"], observed=obs, predicted=pred,
                        classes=np.asarray(use) + 1, pops=pops[use])
    order = np.argsort(-pops[use], kind="stable")
    crossover_figure(job.out("crossover.png"), dict(r, rows=obs), pred, [int(use[i]) + 1 for i in order[:8]],
                     order[:8], pops[use], f"{job.name} · {cj.name}")
    map_views_figure(job.out("map_views.png"), [vol], [f"crossover {r['crossover_a']:.0f} Å"],
                     f"{job.name} · cross-section turned {r['twist_deg']:.3f}° per {s.rise_a:g} Å")
    cls_rows = [dict(cls=int(use[i]) + 1, particles=int(pops[use][i]), **r["classes"][i]) for i in range(len(use))]
    summ = dict(crossover_a=r["crossover_a"], twist_deg=r["twist_deg"], rise_a=s.rise_a,
                handedness="left" if r["twist_deg"] < 0 else "right", pseudo_21=pseudo_21(s.rise_a, r["twist_deg"]),
                score=r["score"], seed_scores=r["seed_scores"], seed_spread=round(float(spread), 5),
                crossover_search=r["search"], crossover_width=({k: v for k, v in w.items() if k != "profile"}),
                classes_used=len(use), segments=int(pops[use].sum()), class_job=cj.name, class_fits=cls_rows,
                res_a=r["res_a"], diameter_a=round(s.diameter_a, 1), class_apix=round(apix, 4), class_box=n,
                span_crossovers=round(span, 3), box=box, apix=round(apix_o, 5),
                protofilaments=int(s.protofilaments), classes_show_turning=not unresolved,
                no_twist_score=(r["null"]["score"] if r.get("null") else None),
                null_kind=(r["null"]["kind"] if r.get("null") else None),
                refine=dict(helical_rise_a=s.rise_a, helical_twist_deg=r["twist_deg"],
                            helical_outer_a=round(s.diameter_a, 1)),
                seconds=round(time.time() - t0, 1), warnings=warnings)
    from .validation import not_assessed
    not_assessed(summ, "An initial model from 2D class averages: no half sets, no FSC; a start for helical refinement, "
                       "which measures its own resolution.")
    project.set_status(job, "finished", summ)
    if str(s.then_refine).lower() != "off":
        try:
            summ["then"] = queue_then(project, project.job(job.id), s, summ, log)
            jj = project.job(job.id)
            project.write_summary(jj, dict(project.summary_of(jj), then=summ["then"]))
        except Exception as e:                  # noqa: BLE001 - the model stands; the refinement can be made by hand
            summ["warnings"].append(f"the refinement was not queued: {e}")
            log(f"[amyloid] warning: the refinement was not queued: {e}")
            jj = project.job(job.id)
            project.write_summary(jj, dict(project.summary_of(jj), warnings=summ["warnings"]))
    log(f"[amyloid] {job.name}: crossover {r['crossover_a']:.0f} A, twist {r['twist_deg']:.4f} deg per "
        f"{s.rise_a:g} A (pseudo-2_1: {summ['pseudo_21']['rise_a']} A / {summ['pseudo_21']['twist_deg']} deg), score "
        f"{r['score']:.4f} (seeds {r['seed_scores']}), {time.time() - t0:.0f} s")
    for x in warnings:
        log(f"[amyloid] warning: {x}")
    return summ


def queue_then(project, job, s, summ: dict, log=print) -> dict:
    """then_refine helical: the helical Refine3D of the particles input from this job's map (poses none) with the
    measured rise and twist, a second one with the pseudo-2_1 screw when the user stated two protofilaments, then a
    Sharpen of the last - all queued now (the queue runs each when its input has finished). All or none: each is
    made first and queued only when all are made; one that cannot be made takes the ones before it to the Trash (as
    jobeach.queue_each), so the job run again queues the whole set - a refinement left without its Sharpen stopped
    that as "made by this job before"."""
    from .jobeach import _take_back
    from .scheduler import queue_job, queue_made
    for row in project.jobs().itertuples():     # a model run again (restart, resume) does not queue a second set
        try:
            p_ = json.loads(row.params or "{}")
        except (TypeError, ValueError):
            continue
        if p_.get("helical_from") == job.id and row.status not in ("failed", "cancelled", "deleted"):
            log(f"[amyloid] then: job {int(row.id):03d} made by this job before is still there: nothing queued")
            return dict(kind="already", refine=int(row.id))
    pj = job.params.get("particles")
    if pj in (None, "", 0):
        raise ValueError("no particles input")
    two = int(s.protofilaments) == 2
    sett = dict(summ["refine"], helical_sym="C1", helical_search=False)
    sett.pop("helical_outer_a", None)
    new: list = []                              # (the jobs as they are made: taken back together)
    try:
        r1 = queue_job(project, "Refine3D", {"particles": pj, "poses": "none", "reference": job.id}, sett,
                       f"helical_of{job.id:03d}", params=dict(helical_from=job.id), queue=False, made=new)
        last = r1
        if two:
            ps = summ["pseudo_21"]
            sett2 = dict(helical_rise_a=ps["rise_a"], helical_twist_deg=ps["twist_deg"], helical_sym="C1",
                         helical_search=False)
            last = queue_job(project, "Refine3D", {"particles": r1.id, "poses": r1.id}, sett2,
                             f"pseudo21_of{job.id:03d}", params=dict(helical_from=job.id), queue=False, made=new)
        queue_job(project, "Sharpen", {"refine": last.id}, {}, f"sharpen_of{job.id:03d}",
                  params=dict(helical_from=job.id), queue=False, made=new)
        for j in list(new):
            queue_made(project, project.job(j.id))
    except Exception as e:
        left = _take_back(project, new)
        raise ValueError(f"{e}" + (f" - {', '.join(left)} could not be taken back: stop or delete "
                                   f"{'it' if len(left) == 1 else 'them'} in the job list" if left else "")) from e
    made = [j.id for j in new]
    log(f"[amyloid] then: queued {', '.join(project.job(i).name for i in made)} (rise {summ['rise_a']:g} A, twist "
        f"{summ['twist_deg']:.4f} deg" + (f"; then the pseudo-2_1 screw {summ['pseudo_21']['rise_a']} A / "
                                          f"{summ['pseudo_21']['twist_deg']} deg" if two else "") + ")")
    return dict(kind="two" if two else "one", jobs=made)


@themed
def crossover_figure(path: str, r: dict, pred: np.ndarray, labels: list, idx, pops, title_: str):
    """The largest classes (axis vertical, each turned by its fitted in-plane tilt) beside the model's crossover image
    at their fitted poses, the cross-section, and the crossover search's scores."""
    rows = r["rows"]
    m = len(idx)
    n_s = r["n_s"]
    n = rows.shape[-1]
    c = n // 2
    fig = plt.figure(figsize=(11.0, 8.6))
    fig.subplots_adjust(left=0.06, right=0.98, top=top(fig, 0.75), bottom=0.07, wspace=0.08, hspace=0.35)
    nc = max(2 * m, 6)
    gs = fig.add_gridspec(2, nc, height_ratios=[1.5, 1])
    for j, k in enumerate(idx):
        cls = rows[k][:, c - n_s // 2:c - n_s // 2 + n_s]
        for q, (im, nm) in enumerate(((cls, f"{labels[j]}"), (pred[k], "model"))):
            ax = fig.add_subplot(gs[0, 2 * j + q])
            ax.imshow(norm_img(im), cmap=GRAY, aspect="auto")
            image_axes(ax)
            ax.set_title(nm, fontsize=8, color=T.ink2 if q == 0 else T.ink3, fontweight="normal")
            if q == 0:
                ax.set_xlabel(f"{int(pops[k]):,}\n{r['classes'][k]['score']:.2f}", fontsize=7, color=T.ink3)
    h = nc // 4
    ax = fig.add_subplot(gs[1, :h])
    ax.imshow(norm_img(r["section"]), cmap=GRAY)
    image_axes(ax)
    ax.set_title(f"cross-section ({r['n_s'] * r['apix']:.0f} Å across)", fontsize=9, color=T.ink2, fontweight="normal")
    ax = fig.add_subplot(gs[1, h + 1:])
    if r["search"]:
        x = [q["crossover_a"] for q in r["search"]]
        ax.plot(x, [q["score"] for q in r["search"]], color=T.series[0], lw=1.2, marker="o", ms=2.5, label="held out")
        if all("fit" in q for q in r["search"]):
            ax.plot(x, [q["fit"] for q in r["search"]], color=T.series[2], lw=1.0, ls="--", label="fit")
        ax.axvline(r["crossover_a"], color=T.series[1], lw=0.8, ls=":")
        ax.set_xlabel("crossover (Å)")
        ax.set_ylabel("mean score")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    else:
        ax.axis("off")
    note(ax, f"crossover {r['crossover_a']:.0f} Å\ntwist {r['twist_deg']:.3f}° / {r['rise_a']:g} Å\nscore "
             f"{r['score']:.3f}", loc="lower right")
    title(fig, title_, "class averages (axis vertical, at their fitted tilt; particles and score below) and the model's crossover image at "
                       "the pose each was fitted to")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def key(s: dict) -> str:
    if not s.get("crossover_a"):
        return ""
    return (f"{s['crossover_a']:.0f} Å crossover · {s['twist_deg']:.3f}° / {s['rise_a']:g} Å"
            + warn_mark(s))


def spec():
    """The AmyloidInitialModel entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("AmyloidInitialModel", "initial model of an amyloid filament from 2D class averages along its "
                   "crossover (Scheres 2020): the cross-section, crossover and twist, and the map turned by the twist",
                   AmyloidInitialModelSettings,
                   (Input("class2d", ("Class2D", "Select", "ClassAverages"), kind="job",
                          doc="2D classes of filament segments (long boxes: a good part of a crossover), or a Select "
                              "of the classes of one kind of filament"),
                    Input("particles", ("Extract", "Select"), optional=True, kind="particles", exact=True,
                          why="the segments to refine: an Extract of the same picks at the refinement's box, or a "
                              "Select of it",
                          doc="the segments to refine (an Extract of the same picks at the refinement's box): "
                              "refined from this map when then_refine is on")),
                   amyloid_job, run_amyloid, key=key, holds=("map",), figures=("crossover.png", "map_views.png"))



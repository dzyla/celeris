# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Elastic motion and the motion-compensated map (Manifold3D `model = "elastic"`).

Model. Particle i at its fixed consensus pose A_i, shift t_i and CTF (as Modes3D / Manifold3D) shows the canonical map
T deformed by a linear combination of K smooth displacement fields:

    x_i = a_i CTF_i e(t_i) P_{A_i} V_i + noise,   V_i(r) = T(r + u_i(r)),   u_i(r) = sum_k z_ik D_k(r),   z_i ~ N(0, diag s^2)

D_k is given on an n_ctrl^3 grid of control points over the box (trilinear between them; flex.py's convention, so a
model exports as a layer-free flex decoder and the volume explorer, its browser payload and StatePathway read it), in A
of displacement per A of amplitude, rms 1 A over the mask; z_ik is then the rms displacement in A (exported - table
z_k, model.pt - divided by the field's prior sd s_k, the fields times s_k: the latent readers assume N(0, I)). Composition (a
domain present or absent) is not modelled: it is Modes3D's / Class3D's.

Fit (`solve`), `rounds` times:
  1. Bins: k-means of the particles' coordinates (round 1: Modes3D's PPCA coordinates, K + 2 modes at filter_res_a;
     later: the amplitudes z) into n_bins, numbered along the first coordinate; each bin reconstructed at fixed poses
     (reconstruct.backproject, both half sets), W_b.
  2. Registration (`register`): for every bin the control field c_b maximising
         -1/2 n_eff / sigma_b^2 || W_b - s_b T(r + u_b(r)) ||^2_mask - 1/2 sum_neighbours |c_j - c_j'|^2 / (strain h)^2
     (sigma_b^2: the bin's noise per voxel from its two halves; n_eff: independent resolution elements at the low-pass;
     s_b a scale; h the control spacing), by L-BFGS through the warp (grid_sample, Fourier-upsampled 2x), coarse to
     fine (3 x, 2 x, 1 x filter_res_a). The first template is the bin in the middle of the motion - the mean map is
     blurred where parts move and registering sharp bins onto a blur leaves the average blurred (hinge test below:
     arm FSC to the truth 10-6 A 0.38 with the mean as template, 0.66 with this start) - later ones step 3's map.
  3. Gauge and template: the fields' particle-weighted mean is removed (the canonical frame = the population's mean
     shape) and T = sum_b n_b W_b(r + v_b(r)) / sum_b n_b, v_b the inverse field (fixed point v = -u(r + v)).
  4. Basis: the K principal fields of {c_b} weighted by n_b (`field_pca`).
  5. Amplitudes (`fit_amplitudes`): around anchor points z_c on a grid (spacing: a mode's largest displacement moves
     <= filter_res_a / 2 between anchors; <= max_anchors) the map is its first-order expansion
         V(z_c + dz) ~ T(r + u_c) + sum_k dz_k grad T(r + u_c) . D_k(r),
     so the log-likelihood is a quadratic form in (1, dz) from one projection pass (Manifold3D's statistics with C =
     K + 1 channels per anchor); per anchor the MAP dz within one anchor spacing and the Laplace evidence; the best
     anchor wins; the prior sd s by EM from the posterior moments.

The motion-compensated map (`compensated_map`): particles binned by z (map_bins), every bin's two half maps at the
full box; per half set the bins registered to a template (the model's T, then that half's own compensated map; three
coarse-to-fine levels to 0.6 x filter_res_a) with ONE field per amplitude term for all bins, u_b = sum_j
phi_j(zbar_b) P_j, phi = the bin's mean amplitudes and their products (`poly_terms`): a field per bin from ~600
particles was noisier (hinge: arm FSC to the truth 10-6 A 0.55 per bin vs 0.66 joint). The fields are carried by
pseudo-atoms on the template with an elastic-network prior (`AtomField`: stretching costs, a domain's rigid turn does
not; a control grid with a smoothness prior gave 0.66 vs 0.73). Each bin's half map is brought back by its inverse
field (Fourier-upsampled 2x, trilinear) and averaged with weights by particle count (weights from each bin's own
half-map FSC were dropped: they favour bins whose two halves correlate by chance - noise-only test, mean FSC over
shells 4-10 0.0002 with count weights, 0.07 with FSC weights); where the fields move less than 1-3 A the plain
reconstruction of all the half's particles is kept. Gold standard, independent halves (Scheres & Chen 2012): each half's
map comes from a model fitted on that half alone (`half_models`: its own Modes3D start, mask unless one was given,
groups, fields, template, amplitudes, pseudo-atoms, registration noise from its own solvent, per-particle scales in
its reconstructions) - nothing is shared, at ~2x the model's time (the job's half check uses the same fits). A first
design shared a full-set model with per-half registration: changing only half 2's images above the model band moved
half 1's map by 1.2 % of its peak (tests/test_elastic.py, now exactly 0); weights from each bin's own half-map FSC
(dropped) favoured bins whose halves correlate by chance (noise-only test, mean FSC over shells 4-10 0.0002 with
count weights, 0.07 with FSC weights).

Measured (scripts/elastic_eval.py, scene "hinge": a body and an arm of small blobs, the arm turning +-30 deg about a
hinge, 20,000 particles, box 128 at 2 A, SNR 0.05, true poses; one RTX PRO 6000; K 2, filter 10 A, 16 bins, 3 rounds,
n_ctrl 14, 24 map bins; FSC to the truth averaged over 20-10 / 10-6 / 6-4.5 A in a mask on the arm, and on the rest):
                                 motion R^2   arm 20-10  10-6   6-4.5    body 10-6  6-4.5   time
    consensus (all particles)        -          0.687   0.273  0.127       0.981   0.643     -
    elastic, compensated map       0.993        0.924   0.733  0.433       0.968   0.643    70 s
    flex.py deform (its 10 A map)  0.935        0.871     -      -           -       -     777 s
    1,265 particles within 1/16 of
      the motion of the canonical    -          0.980   0.809  0.183       0.851   0.230     -
The model's maps at five groups' mean amplitudes vs the truth at their mean angle (arm cc, band-limited to 10 A):
elastic 0.961, flex 0.890. Reference upper bounds on the same particles: bins by the true angle with exact rotation
fields 0.857 at 10-6 A; our bins with exact fields 0.779 (so the fields cost 0.05, the amplitudes' errors 0.08).
Null test (the same particles, no motion): fields 0.2-0.7 A rms, the compensated map = the plain one (arm FSC to the
truth 10-6 A 0.986 both, half-map FSC 6.74 A both). EMPIAR-10180, 139,520 particles at the deposited consensus poses,
K 3, independent halves: SF3b mask 7.06 -> 6.80 A, helicase 4.53 -> 4.42 A, core 4.46 A and whole 4.53 A unchanged (corrected FSC
in the deposited masks; docs/elastic-motion.md).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .clock import since
from . import gpu
from .engine import release_cache


# ------------------------------------------------------------------------------------------- grids and fields
_PTS: dict = {}


def points(b: int, dev) -> torch.Tensor:
    """(b, b, b, 3) voxel offsets (x, y, z) from the box centre b // 2, indexed (z, y, x)."""
    key = (int(b), str(dev))
    if key not in _PTS:
        r = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
        z, y, x = torch.meshgrid(r, r, r, indexing="ij")
        if len(_PTS) > 4:
            _PTS.clear()
        _PTS[key] = torch.stack([x, y, z], -1)
    return _PTS[key]


def field(c: torch.Tensor, b: int, apix: float) -> torch.Tensor:
    """Displacements on the voxels of box b (apix A / px): (m, b, b, b, 3) px, from control-point displacements c
    (m, 3, n, n, n) in A (channels x, y, z; the control grid indexed (z, y, x) spans p = -b / 2 .. b / 2 with its
    corners on the ends, trilinear between - flex.map_at's convention, so a model exports as its decoder)."""
    g = (points(b, c.device) / (b / 2))[None].expand(len(c), -1, -1, -1, -1)
    u = F.grid_sample(c.float(), g, mode="bilinear", padding_mode="border", align_corners=True)
    return u.permute(0, 2, 3, 4, 1) / apix


def upsample(v: torch.Tensor, b_out: int) -> torch.Tensor:
    from .modes import upsample as up
    return up(v, b_out)


def sample(vol: torch.Tensor, q: torch.Tensor, over: int = 1, vol_up: torch.Tensor | None = None) -> torch.Tensor:
    """vol (b, b, b) at the points q (..., 3) (px from b // 2, x y z), trilinear; over > 1: from vol Fourier-upsampled
    over times (exact interpolation of the band-limited map up to the trilinear blur at the finer grid; vol_up: that
    upsampled map, made once)."""
    b = vol.shape[-1]
    if over > 1:
        v = vol_up if vol_up is not None else upsample(vol, over * b)
        bb, q = over * b, q * over
    else:
        v, bb = vol, b
    g = (2 * (q + bb // 2) + 1) / bb - 1
    s = F.grid_sample(v[None, None].float(), g.reshape(1, -1, 1, 1, 3), mode="bilinear", padding_mode="zeros",
                      align_corners=False)
    return s.reshape(q.shape[:-1])


def sample_field(u: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """A displacement field u (b, b, b, 3) px at points q (..., 3) px (trilinear, border values outside)."""
    b = u.shape[0]
    g = (2 * (q + b // 2) + 1) / b - 1
    s = F.grid_sample(u.permute(3, 0, 1, 2)[None], g.reshape(1, -1, 1, 1, 3), mode="bilinear",
                      padding_mode="border", align_corners=False)
    return s.reshape(3, -1).T.reshape(q.shape)


def warp(vol: torch.Tensor, u: torch.Tensor, over: int = 2, vol_up=None) -> torch.Tensor:
    """The pull warp out(p) = vol(p + u(p)) (u (b, b, b, 3) px)."""
    return sample(vol, points(vol.shape[-1], vol.device) + u, over, vol_up)


def inverse(u: torch.Tensor, iters: int = 10) -> torch.Tensor:
    """v with p + u(p) undone: (id + u)(q + v(q)) = q, by the fixed point v = -u(q + v(q))."""
    p = points(u.shape[0], u.device)
    v = -u
    for _ in range(iters):
        v = -sample_field(u, p + v)
    return v


def lowpass(v: torch.Tensor, apix: float, res_a: float) -> torch.Tensor:
    """Cosine-edged low-pass (0.9 - 1.1 of 1 / res_a) of real maps (..., n, n, n)."""
    n = v.shape[-1]
    k = torch.fft.fftfreq(n, device=v.device) / apix
    kz = torch.fft.rfftfreq(n, device=v.device) / apix
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    k0 = 1.0 / res_a
    f = 0.5 * (1 + torch.cos(math.pi * torch.clamp((kk - 0.9 * k0) / (0.2 * k0), 0, 1)))
    return torch.fft.irfftn(torch.fft.rfftn(v.float(), dim=(-3, -2, -1)) * f, s=(n, n, n), dim=(-3, -2, -1))


def gradient(v: torch.Tensor) -> torch.Tensor:
    """Spectral gradient (b, b, b, 3) (d/dx, d/dy, d/dz per px) of a real map (b, b, b)."""
    n = v.shape[-1]
    k = torch.fft.fftfreq(n, device=v.device)
    kz = torch.fft.rfftfreq(n, device=v.device)
    if n % 2 == 0:                       # the Nyquist plane has no defined derivative
        k = torch.where(k.abs() >= 0.5 - 1e-9, torch.zeros_like(k), k)
    ft = torch.fft.rfftn(v.float())
    tp = 2j * math.pi
    gx = torch.fft.irfftn(ft * (tp * kz)[None, None, :], s=v.shape)
    gy = torch.fft.irfftn(ft * (tp * k)[None, :, None], s=v.shape)
    gz = torch.fft.irfftn(ft * (tp * k)[:, None, None], s=v.shape)
    return torch.stack([gx, gy, gz], -1)


def field_rms(c: torch.Tensor, b: int, apix: float, mask: torch.Tensor) -> torch.Tensor:
    """rms displacement (A) of control fields c (m, 3, n, n, n) over a mask (b^3, weights)."""
    u = field(c, b, 1.0)                                       # A (apix 1: c's units)
    w = mask.reshape(-1).to(u.device).float().clamp_min(0)
    return torch.sqrt((u.pow(2).sum(-1).reshape(len(c), -1) * w).sum(1) / w.sum().clamp_min(1e-12))


# ---------------------------------------------------------------------------------------------- k-means
def kmeans(X: torch.Tensor, k: int, seed: int = 0, iters: int = 60) -> torch.Tensor:
    """Labels (n,) of k-means (k-means++ start) of the rows of X (n, d) (scaled per column by its sd)."""
    X = torch.as_tensor(X).float()
    n = len(X)
    k = int(max(1, min(k, n)))
    Xs = X / X.std(0).clamp_min(1e-9)
    g = torch.Generator().manual_seed(seed)
    cen = [Xs[int(torch.randint(n, (1,), generator=g))]]
    d2 = ((Xs - cen[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum().clamp_min(1e-30)
        i = int(torch.multinomial(p, 1, generator=g))
        cen.append(Xs[i])
        d2 = torch.minimum(d2, ((Xs - Xs[i]) ** 2).sum(1))
    C = torch.stack(cen)
    lab = torch.zeros(n, dtype=torch.long)
    for _ in range(iters):
        new = torch.cdist(Xs, C).argmin(1)
        if bool((new == lab).all()) and _ > 0:
            break
        lab = new
        for j in range(k):
            m = lab == j
            if bool(m.any()):
                C[j] = Xs[m].mean(0)
    return lab


def order_bins(labels: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
    """Bins renumbered by their mean first coordinate (so a series of bins follows the main motion)."""
    labels = torch.as_tensor(labels).long()
    k = int(labels.max()) + 1
    m = torch.stack([Z[labels == j, 0].mean() if bool((labels == j).any()) else torch.tensor(float("inf"))
                     for j in range(k)])
    o = torch.argsort(m)
    inv = torch.empty_like(o)
    inv[o] = torch.arange(k)
    return inv[labels]


# ------------------------------------------------------------------------------------------ reconstructions
def bin_halves(clf, idx, A, t, labels, n_bins: int, half, b: int, sym: str = "C1", min_particles: int = 20,
               keep_on="gpu", scale=None, single: bool = False, log=print) -> tuple[list, np.ndarray]:
    """Each bin's two half maps at fixed poses (reconstruct.backproject + solve_halves, box b, gridding-corrected):
    [(h1, h2) or None] and the bins' particle counts. scale (n,): the particles' fitted contrast scales a, as the
    model x = a CTF P V has them (the CTF's scale column times a: numerator a CTF x, denominator a^2 CTF^2). single:
    one map per bin from all its particles ([map or None]; half ignored)."""
    from . import abinitio as ab
    from .reconstruct import backproject, solve_halves
    labels = np.asarray(labels)
    half = torch.zeros(len(labels), dtype=torch.long) if single else torch.as_tensor(np.asarray(half)).long()
    pad = ab.auto_pad(b, 2, clf.dev)
    cp = None
    if scale is not None:
        cp = clf.ctf_p[torch.as_tensor(np.asarray(idx)).long()].clone().float()
        cp[:, 5] = cp[:, 5] * torch.as_tensor(np.asarray(scale, np.float32))
    out, cnt = [], np.zeros(n_bins, int)
    for k in range(n_bins):
        sel = np.flatnonzero(labels == k)
        cnt[k] = len(sel)
        hk = half[sel]
        if len(sel) < min_particles or (not single and (int((hk == 0).sum()) < 2 or int((hk == 1).sum()) < 2)):
            out.append(None)
            continue
        s = torch.as_tensor(sel)
        vols = backproject(clf, idx[s], A[s], t[s], hk, sym=sym, b=b, pad=pad, grid_correct=True,
                           ctf_p=None if cp is None else cp[s])
        if single:
            vols = vols[:1]
        solve_halves(vols)
        hs = []
        for v in vols:
            r = v.real()
            v.free_acc()
            hs.append(r if keep_on == "gpu" else r.cpu())
        del vols
        out.append(hs[0] if single else tuple(hs))
    release_cache()
    return out, cnt


# ------------------------------------------------------------------------------------------------ registration
def smooth_penalty(c: torch.Tensor) -> torch.Tensor:
    """Sum of squared neighbour differences of control displacements (m, 3, n, n, n) -> (m,)."""
    return ((c[:, :, 1:] - c[:, :, :-1]).pow(2).sum((1, 2, 3, 4)) + (c[:, :, :, 1:] - c[:, :, :, :-1]).pow(2).sum((1, 2, 3, 4))
            + (c[:, :, :, :, 1:] - c[:, :, :, :, :-1]).pow(2).sum((1, 2, 3, 4)))


class GridField:
    """Displacements on an n^3 control grid (A; trilinear between, `field`), prior: neighbouring control points'
    difference ~ N(0, (strain x their spacing)^2) per component. Parameters (m, 3, n, n, n)."""

    def __init__(self, n: int, box_a: float, strain: float = 0.5):
        self.n, self.box_a = int(n), float(box_a)
        self.lam = 0.5 / max(strain * box_a / max(1, n - 1), 1e-3) ** 2

    def u(self, c: torch.Tensor, b: int, apix: float) -> torch.Tensor:
        return field(c, b, apix)

    def energy(self, c: torch.Tensor) -> torch.Tensor:
        return self.lam * 0.5 * smooth_penalty(c)

    def from_grid(self, c: torch.Tensor) -> torch.Tensor:
        return c


class AtomField:
    """Displacements of pseudo-atoms placed on the density (one per occupied cell of a `spacing_a` lattice, at the
    density-weighted centroid of the cell's voxels above 10 % of the low-passed map's peak in the mask), spread to the
    voxels by a Gaussian of sd spacing_a (u(p) = G*(sum_j d_j delta_j) / (G*(sum_j delta_j) + 1 % of its peak): zero
    far from the atoms), with an elastic-network prior on atom pairs closer than cutoff x spacing:
        E = 1/2 sum_ij [ (e_ij . (d_i - d_j))^2 / (strain_e |r_ij|)^2 + shear |d_i - d_j|^2 / (strain_e spacing)^2 ],
    e_ij the pair's unit vector - a domain that turns as a rigid body costs (almost) nothing, where a smoothness
    prior on a grid charges a rotation for its gradient (the anisotropic network model's energy, Atilgan et al.
    2001, used here as the prior of a registration). Parameters (m, N, 3) in A."""

    def __init__(self, T: torch.Tensor, mask: torch.Tensor, apix: float, spacing_a: float = 5.0,
                 strain_e: float = 0.05, cutoff: float = 2.6, shear: float = 0.01, max_atoms: int = 20000):
        dev = T.device
        b = T.shape[-1]
        self.box_a = b * apix
        sp = float(spacing_a)
        tl = lowpass(T.float(), apix, max(2 * sp, 2.5 * apix)) * mask.to(dev).float()
        keep = (tl > 0.1 * float(tl.max())) & (mask.to(dev) > 0.5)
        pts = points(b, dev)[keep] * apix                                   # A from the box centre
        w = tl[keep].clamp_min(0)
        while True:
            cell = torch.floor(pts / sp).long() + 4096
            key = (cell[:, 0] * 8192 + cell[:, 1]) * 8192 + cell[:, 2]
            uk, inv = torch.unique(key, return_inverse=True)
            if len(uk) <= max_atoms:
                break
            sp *= 1.15
        sw = torch.zeros(len(uk), device=dev).index_add_(0, inv, w)
        r = torch.zeros((len(uk), 3), device=dev).index_add_(0, inv, pts * w[:, None]) / sw.clamp_min(1e-30)[:, None]
        self.r, self.spacing, self.N = r, sp, len(r)
        I, J = [], []
        rc = cutoff * sp
        for i0 in range(0, len(r), 4096):
            d = torch.cdist(r[i0:i0 + 4096], r)
            ii, jj = torch.nonzero((d < rc) & (d > 1e-6), as_tuple=True)
            sel = (ii + i0) < jj
            I.append(ii[sel] + i0)
            J.append(jj[sel])
        self.I, self.J = torch.cat(I), torch.cat(J)
        dr = r[self.J] - r[self.I]
        ln = dr.norm(dim=1).clamp_min(1e-6)
        self.e = dr / ln[:, None]
        self.k_e = 1.0 / (strain_e * ln) ** 2
        self.k_s = shear / (strain_e * sp) ** 2
        self._ker = {}

    def _kernel(self, b: int, apix: float, dev):
        key = (b, round(apix, 6), str(dev))
        if key not in self._ker:
            s = self.spacing / apix
            k = torch.fft.fftfreq(b, device=dev)
            kz = torch.fft.rfftfreq(b, device=dev)
            k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
            self._ker = {key: torch.exp(-2 * math.pi ** 2 * s * s * k2)}
        return self._ker[key]

    def _splat(self, vals: torch.Tensor, b: int, apix: float) -> torch.Tensor:
        """Trilinear splat of per-atom values (N, C) on the voxels of box b -> (C, b, b, b)."""
        p = self.r / apix + b // 2
        p0 = torch.floor(p)
        f = p - p0
        p0 = p0.long()
        C = vals.shape[1]
        out = torch.zeros((b * b * b, C), device=vals.device, dtype=vals.dtype)
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    ix, iy, iz = p0[:, 0] + dx, p0[:, 1] + dy, p0[:, 2] + dz
                    wt = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                          * (f[:, 2] if dz else 1 - f[:, 2]))
                    ok = (ix >= 0) & (ix < b) & (iy >= 0) & (iy < b) & (iz >= 0) & (iz < b)
                    out = out.index_add(0, torch.where(ok, (iz * b + iy) * b + ix, 0),
                                        vals * torch.where(ok, wt, 0.0)[:, None])
        return out.T.reshape(C, b, b, b)

    def u(self, d: torch.Tensor, b: int, apix: float) -> torch.Tensor:
        ker = self._kernel(b, apix, d.device)
        ones = torch.ones((self.N, 1), device=d.device)
        den = torch.fft.irfftn(torch.fft.rfftn(self._splat(ones, b, apix)[0]) * ker, s=(b, b, b))
        eps = 0.01 * float(den.max())
        out = []
        for i in range(len(d)):
            num = torch.fft.irfftn(torch.fft.rfftn(self._splat(d[i], b, apix), dim=(-3, -2, -1)) * ker,
                                   s=(b, b, b), dim=(-3, -2, -1))
            out.append((num / (den + eps)).permute(1, 2, 3, 0) / apix)
        return torch.stack(out)

    def energy(self, d: torch.Tensor) -> torch.Tensor:
        dd = d[:, self.J] - d[:, self.I]                                     # (m, P, 3)
        st = (dd * self.e).sum(-1)
        return 0.5 * (self.k_e * st * st).sum(1) + 0.5 * self.k_s * dd.pow(2).sum((1, 2))

    def from_grid(self, c: torch.Tensor) -> torch.Tensor:
        """Control-grid fields c (m, 3, n, n, n) (A) at the atoms -> (m, N, 3) A."""
        g = (self.r / (self.box_a / 2)).view(1, -1, 1, 1, 3).expand(len(c), -1, -1, -1, -1)
        v = F.grid_sample(c.float(), g, mode="bilinear", padding_mode="border", align_corners=True)
        return v[:, :, :, 0, 0].transpose(1, 2)


def register(W: torch.Tensor, T: torch.Tensor, mask: torch.Tensor, apix: float, c0: torch.Tensor,
             noise: torch.Tensor | None = None, levels=None, strain: float = 0.5, iters: int = 40,
             phi: torch.Tensor | None = None, fld=None, log=None) -> tuple:
    """Fields such that W_b(p) ~ s_b T(p + u_b(p)) for maps W (m, b, b, b) and a template T (b^3 or m b^3): maximum a
    posteriori with the data as Gaussian noise of variance noise (m,) per voxel (None: 1 % of the masked map's
    variance), counted once per resolution element of the low-pass, and the field's prior (fld: a GridField - the
    default, control points c (m, 3, n, n, n) A with `strain` - or an AtomField); L-BFGS at each low-pass of levels (A,
    coarse to fine) from c0. phi (m, J): the maps' fields are not free but one smooth function of each map's
    amplitudes, c_b = sum_j phi_bj P_j (phi: polynomial terms of the bin's mean amplitudes), and the J coefficient
    fields P (c0 then holds P0) are fitted to all maps at once. Returns the parameters per map, the relative residual
    per map (and P with phi)."""
    m, b = W.shape[0], W.shape[-1]
    fld = fld or GridField(c0.shape[-1], b * apix, strain)
    mk = mask.to(W.device).float()
    par = c0.detach().clone().float().requires_grad_(True)
    ph = None if phi is None else phi.to(W.device).float()

    def cfield():
        return par if ph is None else torch.einsum("bj,j...->b...", ph, par)
    levels = levels or [8.0 * apix]
    stats = {}
    for lp in levels:
        Wl = lowpass(W, apix, lp) * mk
        Tl = lowpass(T, apix, lp)
        Tu = upsample(Tl, 2 * b) if Tl.dim() == 3 else None
        if noise is None:
            nz = 0.01 * Wl.reshape(m, -1).var(1)
        else:
            nz = noise.to(W.device).float()
        # independent resolution elements in the mask at this low-pass
        n_eff = float(mk.sum()) * min(1.0, (2.0 * apix / lp) ** 3)
        scale_d = n_eff / max(float(mk.sum()), 1.0)

        def resid(sel):
            u = fld.u(cfield()[sel], b, apix)
            if Tl.dim() == 3:
                P = torch.stack([warp(Tl, u[i], 2, Tu) for i in range(len(u))]) * mk
            else:
                P = torch.stack([warp(Tl[j], u[i], 2) for i, j in enumerate(sel)]) * mk
            s = ((P * Wl[sel]).sum((1, 2, 3)) / P.pow(2).sum((1, 2, 3)).clamp_min(1e-30)).detach().clamp(0.2, 5.0)
            return Wl[sel] - s[:, None, None, None] * P

        # maps per backward pass: the autograd graph holds ~40 b^3 floats a map (box 204 with 24 maps did not fit
        # 24 GB at once); gradients are summed over the chunks
        from .modes import _free
        per = 40 * 4 * b ** 3
        ch = int(max(1, min(m, 0.4 * _free(W.device) // per))) if gpu.is_gpu(W.device) else m
        chunks = [list(range(i, min(m, i + ch))) for i in range(0, m, ch)]
        opt = torch.optim.LBFGS([par], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            tot = fld.energy(cfield()).sum()
            tot.backward()
            tot = float(tot.detach())
            for sel in chunks:
                r = resid(sel)
                data = (0.5 * scale_d * (r.pow(2).sum((1, 2, 3)) / nz[sel])).sum()
                data.backward()
                tot += float(data.detach())
                del r, data
            return torch.tensor(tot, device=par.device)
        opt.step(closure)
        with torch.no_grad():
            rr = torch.cat([resid(sel).pow(2).sum((1, 2, 3)) for sel in chunks])
            stats[lp] = [round(float(x), 4) for x in (rr / Wl.pow(2).sum((1, 2, 3)).clamp_min(1e-30))]
        del Wl, Tl, Tu
    with torch.no_grad():
        c = cfield().detach()
    return (c, stats) if ph is None else (c, stats, par.detach())


# ------------------------------------------------------------------------------------- motion-compensated average
def back_warp(vol: torch.Tensor, c: torch.Tensor, apix: float, over: int = 2, fld=None) -> torch.Tensor:
    """A bin's map vol (b^3, in its own state: vol(p) = canonical(p + u(p))) brought to the canonical frame:
    canonical(q) = vol(q + v(q)), v the inverse of u (c: the field's parameters; fld: its kind, default the control
    grid)."""
    b = vol.shape[-1]
    u = (fld.u(c[None], b, apix) if fld is not None else field(c[None], b, apix))[0]
    return warp(vol, inverse(u), over)


def motion_rms(cs: torch.Tensor, weights, b: int, apix: float, fld=None) -> torch.Tensor:
    """Particle-weighted rms displacement (A) of the bins' fields at every voxel of box b."""
    w = np.asarray(weights, np.float64)
    w = w / w.sum()
    acc = None
    for k in range(len(cs)):
        u = (fld.u(cs[k][None], b, apix) if fld is not None else field(cs[k][None], b, apix))[0]
        e = u.pow(2).sum(-1) * (apix * apix) * float(w[k])
        acc = e if acc is None else acc + e
    return acc.sqrt()


def composite_maps(maps: list, cs: torch.Tensor, weights, apix: float, over: int = 2, dev=None, fld=None):
    """sum_b w_b back_warp(map_b) / sum_b w_b over the bins with a map; weights: per bin scalars or per-shell curves
    (nb, n_shells) applied in Fourier space."""
    tot, wsum = None, None
    for k, v in enumerate(maps):
        if v is None:
            continue
        vv = v.to(dev) if dev is not None else v
        bw = back_warp(vv, cs[k].to(vv.device), apix, over, fld)
        w = weights[k]
        if np.ndim(w) == 0:
            tot = bw * float(w) if tot is None else tot + bw * float(w)
            wsum = float(w) if wsum is None else wsum + float(w)
        else:
            ft = torch.fft.rfftn(bw)
            wk = _shell_weights(torch.as_tensor(w, device=ft.device).float(), bw.shape[-1])
            tot = ft * wk if tot is None else tot + ft * wk
            wsum = wk if wsum is None else wsum + wk
    if tot is None:
        return None
    if torch.is_tensor(wsum):
        n = maps[0].shape[-1] if maps[0] is not None else next(m for m in maps if m is not None).shape[-1]
        return torch.fft.irfftn(tot / wsum.clamp_min(1e-12), s=(n, n, n))
    return tot / max(wsum, 1e-12)


def _shell_weights(w: torch.Tensor, n: int) -> torch.Tensor:
    """Per-shell weights w (n_shells,) on an rfftn grid of n^3."""
    k = torch.fft.fftfreq(n, device=w.device) * n
    kz = torch.fft.rfftfreq(n, device=w.device) * n
    kk = torch.round(torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)).long()
    return w[kk.clamp(max=len(w) - 1)]


# ---------------------------------------------------------------------------------------------- the basis
def field_pca(cs: torch.Tensor, weights: np.ndarray, K: int, b: int, mask: torch.Tensor):
    """Principal displacement fields of bin fields cs (nb, 3, n, n, n) (A) weighted by particle counts: D (K, 3, n, n,
    n) with an rms displacement of 1 A over the mask, the bins' scores (nb, K) in A, and the share of the fields'
    weighted variance each mode explains."""
    nb = cs.shape[0]
    w = torch.as_tensor(np.asarray(weights, np.float64)).float().to(cs.device)
    w = w / w.sum().clamp_min(1e-12)
    X = cs.reshape(nb, -1)
    Xc = X - (w[:, None] * X).sum(0)
    U, S, Vt = torch.linalg.svd(Xc * w.sqrt()[:, None], full_matrices=False)
    K = int(min(K, nb - 1, len(S)))
    D = Vt[:K].reshape(K, *cs.shape[1:])
    rms = field_rms(D, b, 1.0, mask)
    D = D / rms.clamp_min(1e-12)[:, None, None, None, None]
    scores = Xc @ D.reshape(K, -1).T / (D.reshape(K, -1).pow(2).sum(1))[None]
    share = (S[:K] ** 2 / (S ** 2).sum().clamp_min(1e-30)).cpu().numpy()
    # sign: the mode's scores rise with the bin order (first bin coordinates are ordered by order_bins)
    for k in range(K):
        if float((scores[:, k] * torch.arange(nb, device=cs.device, dtype=torch.float32)).sum()) < 0:
            D[k], scores[:, k] = -D[k], -scores[:, k]
    return D, scores, share


# ----------------------------------------------------------------------------------- amplitudes from the images
def anchor_grid(sd: np.ndarray, umax: np.ndarray, step_a: float, max_anchors: int, span: float = 3.0):
    """Anchor points (nA, K) on a grid over +-span sd per mode, spacing so that the largest displacement of a mode
    changes by at most step_a between neighbouring anchors (fewer levels where a mode moves little), at most
    max_anchors in all (the step grows until it fits). Returns anchors and the spacing per mode."""
    sd, umax = np.asarray(sd, float), np.asarray(umax, float)
    step = float(step_a)
    while True:
        lev = [max(1, int(2 * math.ceil(span * s * u / step / 2)) + 1) if s * u > 0.25 * step else 1
               for s, u in zip(sd, umax)]
        if int(np.prod(lev)) <= max_anchors:
            break
        step *= 1.15
    axes, spacing = [], []
    for L_, s in zip(lev, sd):
        if L_ == 1:
            axes.append(np.zeros(1))
            spacing.append(2 * span * s)               # one anchor: the Taylor term covers the mode alone
        else:
            ax = np.linspace(-span * s, span * s, L_)
            axes.append(ax)
            spacing.append(ax[1] - ax[0])
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(sd))
    # the corners of the box hold almost no prior mass (|z / sd| = 3 in every mode at once): anchors outside the
    # sphere of radius 1.42 span (in sd units) are left out - 51 of 75 kept for a 5 x 5 x 3 grid
    r = np.sqrt(((grid / np.maximum(sd, 1e-9)) ** 2).sum(1))
    grid = grid[r <= 1.42 * span]
    return grid.astype(np.float32), np.asarray(spacing, np.float32), lev


def anchor_maps(T: torch.Tensor, D: torch.Tensor, anchors: torch.Tensor, apix: float, over: int = 2,
                T_up=None, G_up=None) -> torch.Tensor:
    """For each anchor z_c: [T(p + u_c(p)), dV/dz_1, ..., dV/dz_K] (nA, K + 1, b, b, b), u_c = sum_k z_ck D_k,
    dV/dz_k = grad T(p + u_c) . D_k(p) (D in A per unit z, fields in px)."""
    b = T.shape[-1]
    K = D.shape[0]
    Dk = field(D, b, apix)                                                # (K, b, b, b, 3) px per unit z
    p = points(b, T.device)
    T_up = T_up if T_up is not None else upsample(T, over * b)
    if G_up is None:
        g = gradient(T)
        G_up = torch.stack([upsample(g[..., i], over * b) for i in range(3)], -1)
    out = torch.empty((len(anchors), K + 1, b, b, b), device=T.device)
    for a, zc in enumerate(anchors):
        u = torch.einsum("k,kzyxc->zyxc", zc.to(T.device).float(), Dk)
        q = p + u
        out[a, 0] = sample(T, q, over, T_up)
        gr = torch.stack([_sample_up(G_up[..., i], q, over) for i in range(3)], -1)
        for k in range(K):
            out[a, k + 1] = (gr * Dk[k]).sum(-1)
    return out


def _sample_up(v_up: torch.Tensor, q: torch.Tensor, over: int) -> torch.Tensor:
    bb = v_up.shape[-1]
    qq = q * over
    g = (2 * (qq + bb // 2) + 1) / bb - 1
    return F.grid_sample(v_up[None, None].float(), g.reshape(1, -1, 1, 1, 3), mode="bilinear", padding_mode="zeros",
                         align_corners=False).reshape(q.shape[:-1])


def fit_amplitudes(bd, sig2b, T, D, idx, A, t, scale, sd, step_a: float, max_anchors: int = 96,
                   anchor_chunk: int = 0, log=print, tag: str = "") -> dict:
    """Every particle's amplitudes z (n, K) under the model x = a CTF P_A [T(p + sum_k z_k D_k(p))] + noise with the
    prior z ~ N(0, diag sd^2): around each anchor z_c the map is its first-order Taylor expansion in z - z_c, so
    the log-likelihood is a quadratic form in (1, dz) from one projection pass (Manifold3D's statistics, with the anchor
    map and its K derivative maps as the C = K + 1 channels); per anchor the MAP dz within a trust region of one anchor
    spacing and the Laplace log evidence; the best anchor wins. Returns z, cov (n, K, K), logev (n,), anchors."""
    from .modes import _free, _project
    dev = bd.dev
    K = D.shape[0]
    n = len(idx)
    b = bd.b
    apix = bd.apix
    Dk = field(D, b, 1.0)                                                  # A per unit z
    umax = Dk.norm(dim=-1).reshape(K, -1).amax(1).cpu().numpy()
    anchors, spacing, lev = anchor_grid(np.asarray(sd), umax, step_a, max_anchors)
    nA = len(anchors)
    log(f"[elastic]{tag} amplitudes: {nA} anchors (levels {lev}, prior sd " + ", ".join(f"{s:.2f}" for s in sd)
        + " A)")
    lam = torch.as_tensor(1.0 / np.maximum(np.asarray(sd, np.float64), 1e-6) ** 2, dtype=torch.float32, device=dev)
    Lam = torch.diag(lam)
    sp = torch.as_tensor(spacing, device=dev)
    w = bd.hw * (2.0 / sig2b)
    C = K + 1
    T_up = upsample(T, 2 * b)
    g = gradient(T)
    G_up = torch.stack([upsample(g[..., i], 2 * b) for i in range(3)], -1)
    del g
    best = torch.full((n,), -float("inf"), device=dev)
    zb = torch.zeros((n, K), device=dev)
    cov = torch.zeros((n, K, K), device=dev)
    anc = torch.as_tensor(anchors, device=dev)
    per_map = 2 * bd.G ** 3 * 4
    ch = anchor_chunk or int(max(1, min(nA, 0.25 * _free(dev) // max(1, C * per_map))))
    t0 = time.time()
    a_all = torch.as_tensor(scale).float()
    for a0 in range(0, nA, ch):
        za = anc[a0:a0 + ch]
        na = len(za)
        maps = anchor_maps(T, D, za, apix, 2, T_up, G_up)                   # (na, C, b, b, b)
        st = bd.stack(maps.reshape(na * C, b, b, b))
        del maps
        nb_ = int(max(8, min(4096, 0.2 * _free(dev) / max(1, bd.P * na * C * 8 * 3))))
        for i in range(0, n, nb_):
            j = idx[i:i + nb_]
            m = len(j)
            ctf, xs, _ = bd.batch(j, A[i:i + nb_], t[i:i + nb_])
            Pm = _project(bd.V0, st.view(-1, bd.G, bd.G, bd.G), A[i:i + nb_].to(dev).float(), bd.band)   # (m, na C, P)
            aa = a_all[i:i + nb_].to(dev)
            Q = (aa[:, None] * ctf)[:, None] * Pm
            del Pm
            Qr, Qi = Q.real, Q.imag
            del Q
            Gm = torch.einsum("mcp,mdp->mcd", Qr * w, Qr) + torch.einsum("mcp,mdp->mcd", Qi * w, Qi)   # (m, naC, naC)
            hm = torch.einsum("mcp,mp->mc", Qr * w, xs.real) + torch.einsum("mcp,mp->mc", Qi * w, xs.imag)
            del Qr, Qi
            # blocks of each anchor
            ii = torch.arange(na, device=dev)[:, None] * C + torch.arange(C, device=dev)[None]          # (na, C)
            Gb = Gm[:, ii[:, :, None], ii[:, None, :]]                                                 # (m, na, C, C)
            hb = hm[:, ii]                                                                             # (m, na, C)
            del Gm, hm
            alpha = -0.5 * Gb[..., 0, 0] + hb[..., 0]
            H = Gb[..., 1:, 1:] + Lam
            beta = hb[..., 1:] - Gb[..., 1:, 0] - (za @ Lam)[None]
            dz = torch.linalg.solve(H, beta[..., None])[..., 0]
            dz = torch.maximum(torch.minimum(dz, sp), -sp)
            f = (alpha - 0.5 * (za * (za @ Lam)).sum(-1)[None] + (beta * dz).sum(-1)
                 - 0.5 * (dz[..., None, :] @ H @ dz[..., :, None])[..., 0, 0])
            ev = f - 0.5 * torch.linalg.slogdet(H)[1]
            e_best, a_best = ev.max(1)
            rows = torch.arange(i, i + m, device=dev)
            better = e_best > best[rows]
            sel = torch.nonzero(better).squeeze(1)
            if len(sel):
                ab_ = a_best[sel]
                best[rows[sel]] = e_best[sel]
                zb[rows[sel]] = za[ab_] + dz[sel, ab_]
                cov[rows[sel]] = torch.linalg.inv(H[sel, ab_])
            del Gb, hb, H, beta, dz, f, ev, ctf, xs
        del st
        release_cache()
    log(f"[elastic]{tag} amplitudes of {n:,} particles in {time.time() - t0:.1f}s: sd " +
        ", ".join(f"{float(s):.2f}" for s in zb.std(0)) + " A")
    return dict(z=zb.cpu(), cov=cov.cpu(), logev=best.cpu(), anchors=anchors, levels=lev)


# ------------------------------------------------------------------------------------------------- the model fit
_CLF_STATE = ("envelope_a",)       # what modes.solve (and others) may set on clf while fitting


def solve(clf, *a, **kw) -> dict:
    """_solve (the model) with clf's mutable state as it was on entry, before and after: modes.solve raises
    clf.envelope_a from the mean it measures, so a fit of both halves (or of half 1) would change the next half's sphere,
    start, scales and automatic mask. Each fit starts from the job's state and leaves it unchanged."""
    saved = {k: getattr(clf, k) for k in _CLF_STATE if hasattr(clf, k)}
    try:
        return _solve(clf, *a, **kw)
    finally:
        for k in _CLF_STATE:
            if k in saved:
                setattr(clf, k, saved[k])
            elif hasattr(clf, k):
                delattr(clf, k)


def _solve(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, n_modes: int = 3, filter_res_a: float = 10.0,
          n_bins: int = 16, rounds: int = 3, n_ctrl: int = 10, strain: float = 0.5, ppca_modes: int = 0,
          ppca_iter: int = 8, max_anchors: int = 96, step_a: float = 0.0, half=None, mask=None, box=None,
          sym: str = "C1", lam: float = 0.01, highpass_a: float = 0.0, scale: bool = True, seed: int = 0, log=print,
          tag: str = "") -> dict:
    """The deformation model (module docstring) of particles idx at poses A (n, 3, 3) and shifts t (n, 2) A:
    template T (the population's mean shape at the band box), fields D (K, 3, n_ctrl^3) (A per A of amplitude, rms 1 A
    in the mask), amplitudes z (n, K) (A) with their covariance, the bins of the last round."""
    from . import manifold as mf
    from . import modes as md
    t0 = time.time()
    dev = clf.dev
    n = len(idx)
    b = int(box or mf.band_box(clf.box_a, filter_res_a, clf.bmax))
    A = A.float()
    t = t.float()
    Kp = int(ppca_modes or max(4, n_modes + 2))
    if n_bins < n_modes + 2:
        raise ValueError(f"elastic: {n_bins} groups cannot give {n_modes} principal fields (at least {n_modes + 2})")
    r = md.solve(clf, idx, A, t, n_comp=Kp, filter_res_a=filter_res_a, n_iter=ppca_iter, lam=lam, mask=mask, box=b,
                 sym=sym, seed=seed, log=log, quiet_iters=True, tag=tag, highpass_a=highpass_a, scale=scale)
    mk = r["mask"].to(dev).float()
    T = r["mean"].to(dev).float()
    apix = r["apix"]
    bd = mf.Band(clf, b, filter_res_a, highpass_a, n_ch=2 * (n_modes + 1), log=log)
    sig2b = r["sigma2"].to(dev).clamp_min(1e-30)[bd.shb]
    scale = r["scale"].cpu() if torch.is_tensor(r["scale"]) else torch.as_tensor(r["scale"])
    Z = torch.as_tensor(r["z"]).float()
    hh = torch.as_tensor(np.asarray(half)).long() if half is not None else \
        torch.as_tensor(np.random.default_rng(seed + 3).permutation(n) % 2)
    step_a = float(step_a or 0.5 * filter_res_a)
    levels = [max(3.0 * filter_res_a, 25.0), max(2.0 * filter_res_a, 16.0), filter_res_a]
    hist = []
    labels = order_bins(kmeans(Z, n_bins, seed=seed), Z)
    cs = torch.zeros((n_bins, 3, n_ctrl, n_ctrl, n_ctrl), device=dev)
    D, z, cov, sd = None, None, None, None
    for rd in range(max(1, rounds)):
        tr = time.time()
        hb, cnt = bin_halves(clf, idx, A, t, labels.numpy(), n_bins, hh.numpy(), b, sym=sym, scale=scale, log=log)
        ok = [k for k in range(n_bins) if hb[k] is not None]
        Wf = torch.stack([0.5 * (hb[k][0] + hb[k][1]) for k in ok])
        W = Wf             # (register low-passes, then masks: a mask applied first mixes frequencies into the band)
        noise = torch.stack([(lowpass(hb[k][0] - hb[k][1], apix, filter_res_a) * mk).pow(2).sum() / mk.sum() / 4
                             for k in ok])
        del hb
        wts = cnt[ok].astype(float)
        if D is not None:               # start: the model's fields at the bins' mean amplitudes
            zbar = torch.stack([z[labels == k].mean(0) for k in ok]).to(dev)
            c0 = torch.einsum("bk,kcxyz->bcxyz", zbar, D)
        else:
            # the first template is the bin in the middle of the motion (bins are ordered along the first
            # coordinate): a sharp map of one state. The mean map is blurred where the parts move, and fields that
            # bring sharp bins onto a blur leave the average blurred (hinge test: arm FSC to the truth 10-6 A 0.38;
            # with this start: see the module docstring)
            cum = np.cumsum(wts) / wts.sum()
            T = Wf[int(np.searchsorted(cum, 0.5))].clone()
            c0 = cs[ok]
        c, st = register(W, T, mk, apix, c0, noise=noise, levels=levels, strain=strain)
        cbar = (torch.as_tensor(wts / wts.sum(), dtype=torch.float32, device=dev)[:, None, None, None, None] * c).sum(0)
        c = c - cbar
        T = composite_maps([Wf[i] for i in range(len(ok))], c, wts, apix, 2, dev)
        del Wf, W
        T = lowpass(T, apix, filter_res_a)      # the model is band-limited: its template holds nothing finer
        if len(ok) < n_modes + 2:
            raise ValueError(f"elastic{tag}: only {len(ok)} of {n_bins} groups have enough particles in both halves "
                             f"for {n_modes} fields (at least {n_modes + 2}); use fewer fields or fewer groups")
        D, scores, share = field_pca(c, wts, n_modes, b, mk)
        Kc = D.shape[0]
        sd = np.sqrt(np.maximum((torch.as_tensor(wts / wts.sum()).float()[:, None] * scores.cpu() ** 2).sum(0).numpy(),
                                1e-4)) * 1.5
        fa = fit_amplitudes(bd, sig2b, T, D, idx, A, t, scale, sd[:Kc], step_a, max_anchors, log=log,
                            tag=f"{tag} round {rd + 1}")
        z, cov = fa["z"], fa["cov"]
        sd = np.sqrt(np.maximum((z ** 2).mean(0).numpy() + cov.diagonal(dim1=1, dim2=2).mean(0).numpy(), 1e-4))
        rms_b = field_rms(c, b, 1.0, mk).cpu().numpy()
        hist.append(dict(round=rd + 1, bins=len(ok), field_rms_a=[round(float(x), 2) for x in rms_b],
                         mode_share=[round(float(x), 4) for x in share], amplitude_sd_a=[round(float(x), 3) for x in sd],
                         residual=st, logev=round(float(fa["logev"].mean()), 3), seconds=round(time.time() - tr, 1)))
        log(f"[elastic]{tag} round {rd + 1}/{rounds}: {len(ok)} bins, bin fields rms " +
            f"{rms_b.min():.1f}-{rms_b.max():.1f} A, modes explain " + ", ".join(f"{x:.0%}" for x in share) +
            "; amplitude sd " + ", ".join(f"{x:.2f}" for x in sd) + f" A ({since(t0):.1f}s)")
        labels = order_bins(kmeans(z, n_bins, seed=seed + rd + 1), z)
    release_cache()
    return dict(kind="elastic", T=T, D=D, z=z, cov=cov, sd=sd, mask=mk, b=b, apix=apix, box_a=clf.box_a,
                band=bd, sig2b=sig2b, scale=scale, labels=labels, half=hh, history=hist, n_ctrl=n_ctrl,
                filter_res_a=filter_res_a, seconds=round(time.time() - t0, 1), ppca=dict(z=Z, mean=r["mean"]))


# --------------------------------------------------------------------------------- the motion-compensated map
def solvent_noise(v: torch.Tensor, mask: torch.Tensor, apix: float, res_a: float) -> torch.Tensor:
    """Noise variance per voxel of one map at the low-pass res_a, from its own solvent: voxels outside the (soft) mask
    and inside 0.45 x the box (the reconstruction's noise is about uniform; no second half needed)."""
    b = v.shape[-1]
    p = points(b, v.device)
    sol = (mask < 0.01) & (p.norm(dim=-1) < 0.45 * b)
    x = lowpass(v, apix, res_a)[sol]
    return (x - x.mean()).pow(2).mean().clamp_min(1e-30) if x.numel() > 100 else x.new_tensor(1e-30) + v.var()


def poly_terms(zb: torch.Tensor, sd, order: int = 2) -> torch.Tensor:
    """(m, J) polynomial terms of amplitudes zb (m, K) in sd units: z_k, then z_k z_l (k <= l) for order 2; no
    constant (amplitude 0 is the canonical frame)."""
    x = zb / torch.as_tensor(np.asarray(sd, np.float32), device=zb.device).clamp_min(1e-6)
    cols = [x[:, k] for k in range(x.shape[1])]
    if order >= 2:
        cols += [x[:, k] * x[:, l_] for k in range(x.shape[1]) for l_ in range(k, x.shape[1])]
    return torch.stack(cols, 1)


def compensated_half(clf, idx, A, t, res: dict, box: int, n_bins: int = 24, iters: int = 3, sym: str = "C1",
                     reg_res_a: float | None = None, strain: float = 0.5, seed: int = 0, field_model: str = "atoms2",
                     atom_spacing_a: float = 0.0, strain_e: float = 0.3, still_a: tuple = (1.0, 3.0),
                     cutoff_a: float = 0.0, log=print, tag: str = "") -> dict:
    """One half set's motion-compensated map at box `box`, from that half alone: res is the model fitted on these
    particles (idx, in res's order), so its template, fields, amplitudes, the bins made from them and the pseudo-atoms
    are this half's. Particles binned by their amplitudes, each bin reconstructed at fixed poses (with the particles'
    fitted contrast scales), registered to a template (the model's, low-passed to its filter resolution, then this
    half's compensated map) with one field per polynomial term of the bins' mean amplitudes carried by pseudo-atoms
    (AtomField), brought back by the inverse warp and averaged by particle count; where the fields move less than
    still_a A the plain reconstruction of the half's particles is kept. cutoff_a > 0: every map low-passed there.
    Returns map, plain, fields, rms motion map (A), labels, counts, bins."""
    t0 = time.time()
    dev = clf.dev
    z = res["z"]
    D = res["D"].to(dev)
    scale = res.get("scale")
    labels = order_bins(kmeans(z, n_bins, seed=seed + 101), z)
    hb, cnt = bin_halves(clf, idx, A, t, labels.numpy(), n_bins, None, box, sym=sym, keep_on="cpu", scale=scale,
                         single=True, log=log)
    plain, _ = bin_halves(clf, idx, A, t, np.zeros(len(idx), int), 1, None, box, sym=sym, scale=scale, single=True,
                          log=log)
    plain = plain[0]
    ok = [k for k in range(n_bins) if hb[k] is not None]
    if len(ok) < 2:
        raise ValueError(f"elastic{tag}: fewer than 2 of {n_bins} map groups have enough particles")
    apix = clf.box_a / box
    if cutoff_a > 0:
        hb = [None if m is None else lowpass(m.to(dev), apix, cutoff_a).cpu() for m in hb]
        plain = lowpass(plain, apix, cutoff_a)
    b_m = res["b"]
    mk = upsample(res["mask"].to(dev), box).clamp(0, 1) if box != b_m else res["mask"].to(dev)
    zbar = torch.stack([z[labels == k].mean(0) for k in ok]).to(dev)
    wts = cnt[ok].astype(float)
    K = D.shape[0]
    sd_z = np.maximum(z.std(0).numpy(), 1e-3)
    # registration to 0.6 x the model's resolution (hinge test: arm FSC to the truth 10-6 A 0.42 at 10 A, 0.45 at 7 A)
    reg_res_a = reg_res_a or 0.6 * res["filter_res_a"]
    from .manifold import band_box
    b_r = int(min(box, band_box(clf.box_a, reg_res_a, box)))
    a_r = clf.box_a / b_r
    mk_r = upsample(mk, b_r).clamp(0, 1) if b_r != box else mk
    T_m = lowpass(res["T"].to(dev), res["apix"], res["filter_res_a"])
    T0 = upsample(T_m, box) if box != b_m else T_m
    fld = None
    if field_model.startswith("atoms"):
        fld = AtomField(T_m, res["mask"].to(dev), res["apix"], spacing_a=atom_spacing_a or max(4.0, reg_res_a),
                        strain_e=strain_e)
        log(f"[elastic]{tag} {fld.N:,} pseudo-atoms {fld.spacing:.1f} A apart, {len(fld.I):,} springs")
    maps = [hb[k] for k in ok]
    Tpl, c, P = T0, None, None
    order = int(field_model.lstrip("polyatoms") or 2) if (field_model.startswith("poly") or fld is not None) else 0
    for it in range(max(1, iters)):
        Wr = torch.stack([upsample(m.to(dev), b_r) if b_r != box else m.to(dev) for m in maps])
        Tr = upsample(Tpl, b_r) if b_r != box else Tpl
        noise = torch.stack([solvent_noise(w, mk_r, a_r, reg_res_a) for w in Wr])
        lv = [max(2.0 * reg_res_a, 16.0), max(1.5 * reg_res_a, 12.0), reg_res_a]
        if order:
            phi = poly_terms(zbar, sd_z, order)
            if P is None:
                Dz = D * torch.as_tensor(np.asarray(sd_z, np.float32), device=dev)[:, None, None, None, None]
                lin = Dz if fld is None else fld.from_grid(Dz)
                P = torch.zeros((phi.shape[1],) + tuple(lin.shape[1:]), device=dev)
                P[:K] = lin
            c, _, P = register(Wr, Tr, mk_r, a_r, P, noise=noise, levels=lv, strain=strain, phi=phi, fld=fld)
        else:
            if c is None:
                c = torch.einsum("bk,kcxyz->bcxyz", zbar, D)
            c, _ = register(Wr, Tr, mk_r, a_r, c, noise=noise, levels=lv, strain=strain)
            c = c - (torch.as_tensor(wts / wts.sum(), device=dev).float()[:, None, None, None, None] * c).sum(0)
        del Wr, Tr
        Tpl = composite_maps(maps, c, list(wts), apix, 2, dev, fld)
        log(f"[elastic]{tag} pass {it + 1}/{iters}: {len(ok)} bins compensated ({since(t0):.1f}s)")
    rms = motion_rms(c, wts, box, apix, fld)
    if still_a:
        lo, hi = still_a
        wmix = ((rms - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
        wmix = wmix * wmix * (3 - 2 * wmix)
        Tpl = plain + wmix * (Tpl - plain)
    if cutoff_a > 0:
        Tpl = lowpass(Tpl, apix, cutoff_a)
    release_cache()
    return dict(map=Tpl, plain=plain, fields=c.cpu(), rms=rms, labels=labels, counts=cnt, bins=ok, fld=fld,
                seconds=round(time.time() - t0, 1))


def compensated_map(clf, idx, A, t, models, half, box: int, log=print, tag: str = "", **kw) -> dict:
    """Both half sets' motion-compensated maps (compensated_half), each from its own half alone: models = the two
    models fitted on the particles idx[half == 0] and idx[half == 1] (in that order), half (n,). Nothing is shared
    between the halves (independent halves, Scheres & Chen 2012): tests/test_elastic.py changes half 2's images above the
    model band, refits, and checks that half 1's map does not change. Returns h1, h2, consensus (the two plain
    reconstructions), fields, motion_rms_a, labels / counts / bins per half."""
    t0 = time.time()
    hh = np.asarray(half)
    out = []
    for h in (0, 1):
        sel = torch.as_tensor(np.flatnonzero(hh == h))
        out.append(compensated_half(clf, idx[sel], A[sel], t[sel], models[h], box, log=log,
                                    tag=f"{tag} half {h + 1}", **kw))
    return dict(h1=out[0]["map"], h2=out[1]["map"], consensus=[out[0]["plain"], out[1]["plain"]],
                fields=(out[0]["fields"], out[1]["fields"]), motion_rms_a=0.5 * (out[0]["rms"] + out[1]["rms"]),
                labels=[o["labels"] for o in out], counts=np.concatenate([o["counts"] for o in out]),
                bins=out[0]["bins"] + out[1]["bins"], box=box, apix=clf.box_a / box, fld=out[0]["fld"],
                seconds=round(time.time() - t0, 1))


# ----------------------------------------------------------------------- poses against each particle's own state
def _rotation_grid(step_deg: float, dev) -> torch.Tensor:
    """The 27 rotations of a +-step grid on the three axes of the rotation vector."""
    import itertools
    v = torch.tensor(list(itertools.product((-1.0, 0.0, 1.0), repeat=3)), device=dev) * math.radians(step_deg)
    ang = v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    ax = v / ang
    K = torch.zeros(len(v), 3, 3, device=dev)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    K = K - K.transpose(1, 2)
    s, c = torch.sin(ang)[:, :, None], torch.cos(ang)[:, :, None]
    return torch.eye(3, device=dev)[None] + s * K + (1 - c) * (K @ K)


def pose_step(clf, idx, A, t, ref: torch.Tensor, res_a: float, sigma2, steps=(2.0, 1.0, 0.5, 0.25), chunk: int = 512,
              scale=None):
    """Local pose search of particles idx against the map ref (real b^3, low-passed at res_a here): per step size
    (deg; shifts half as many pixels) a +-step grid of rotations x a 3 x 3 grid of shifts about the current pose, the
    best taken (abinitio.score_poses). Returns (A, t) on the host."""
    import itertools
    from . import abinitio as ab
    dev = clf.dev
    b = ref.shape[-1]
    apix = clf.box_a / b
    V = ab.Volume(b, dev, pad=ab.auto_pad(b, 1, dev))
    V.set_real(lowpass(ref.to(dev), apix, res_a))
    A, t = A.clone(), t.clone()
    idx = torch.as_tensor(np.asarray(idx)).long()
    for s in steps:
        R = _rotation_grid(s, dev)
        d = 0.5 * s * apix
        sh = torch.tensor(list(itertools.product((-d, 0.0, d), repeat=2)), device=dev)
        for i in range(0, len(idx), chunk):
            j = idx[i:i + chunk]
            Ac = R[None] @ A[i:i + chunk].to(dev)[:, None]
            ll, ts = ab.score_poses(clf, j, Ac, t[i:i + chunk].to(dev), [V, V], torch.zeros(len(j), dtype=torch.long),
                                    res_a, sigma2=sigma2, box=b, shifts=sh,
                                    particle_scales=None if scale is None else scale[i:i + chunk])
            best = ll.argmax(1)
            r = torch.arange(len(j), device=best.device)
            A[i:i + chunk] = Ac[r, best].cpu()
            t[i:i + chunk] = ts[r, best].cpu()
    del V
    release_cache()
    return A, t


def refine_poses(clf, idx, A, t, comp: dict, res_a: float, sigma2, log=print, tag: str = ""):
    """EXPERIMENTAL (Manifold3D flex_poses). One half set's poses refined against each particle's own state: comp =
    compensated_half's result for these particles (idx, A, t in its order); every amplitude group's particles are
    searched locally (pose_step) against that half's motion-compensated map warped forward by the group's field -
    the map in the group's shape, made from all the half's particles - instead of against one consensus map, which is
    a blur where parts move. Nothing of the other half enters. Returns (A, t, angles moved (deg))."""
    t0 = time.time()
    dev = clf.dev
    b = comp["map"].shape[-1]
    apix = clf.box_a / b
    lab = comp["labels"].numpy()
    A2, t2 = A.clone(), t.clone()
    done = np.zeros(len(lab), bool)
    refs = [(k, comp["fields"][q]) for q, k in enumerate(comp["bins"])] + [(None, None)]
    for k, f in refs:
        m = np.flatnonzero(lab == k) if k is not None else np.flatnonzero(~done)
        if not len(m):
            continue
        ref = comp["map"].to(dev)
        if f is not None:
            f = f.to(dev)
            u = (comp["fld"].u(f[None], b, apix) if comp["fld"] is not None else field(f[None], b, apix))[0]
            ref = warp(ref, u, 2)
        mm = torch.as_tensor(m)
        A2[mm], t2[mm] = pose_step(clf, torch.as_tensor(np.asarray(idx))[mm], A[mm], t[mm], ref, res_a, sigma2)
        done[m] = True
    tr = (A2 @ A.transpose(1, 2)).diagonal(dim1=1, dim2=2).sum(1)
    ang = torch.rad2deg(torch.acos(((tr - 1) / 2).clamp(-1, 1)))
    log(f"[elastic]{tag} poses refined against {len(comp['bins'])} states at {res_a:.1f} A: moved {float(ang.median()):.2f} "
        f"deg / {float((t2 - t).norm(dim=1).median()):.2f} A (median) ({since(t0):.0f}s)")
    return A2, t2, ang


# --------------------------------------------------------------------------------------------- maps along modes
def map_at(T: torch.Tensor, D: torch.Tensor, z, apix: float, over: int = 2) -> torch.Tensor:
    """The model's map at amplitudes z (K,): T(p + sum_k z_k D_k(p)) on T's box."""
    b = T.shape[-1]
    zt = torch.as_tensor(np.asarray(z, np.float32), device=T.device)
    c = torch.einsum("k,kcxyz->cxyz", zt, D.to(T.device))
    return warp(T, field(c[None], b, apix)[0], over)


def to_flex(T: torch.Tensor, D: torch.Tensor, apix: float, box_a: float, dev="cpu") -> dict:
    """The model as a flex.py deform model (one layer-free decoder: u = W z, c = 0; maps = [T, 0]), so the volume
    explorer, the browser's payload, StatePathway and Manifold3D's decode read it unchanged. T at its box b; the
    control fields D in A become px of that box."""
    from .flex import FlexDecoder
    b = T.shape[-1]
    K, _, n = D.shape[0], D.shape[1], D.shape[-1]
    dec = FlexDecoder(K, 1, n_ctrl=n, hidden=1, layers=0, u_scale=1.0)
    with torch.no_grad():
        for p in dec.parameters():
            p.zero_()
        dec.head_u.weight.copy_((D.float().cpu() / (box_a / b)).reshape(K, -1).T)
    maps = torch.stack([T.float(), torch.zeros_like(T.float())]).to(dev)
    return dict(decoder=dec.to(dev), decoder_config=dec.config(), maps=maps, L=b, deform=True, kind="deform", b=b,
                apix=box_a / b, box_a=box_a)


def as_result(r: dict) -> dict:
    """elastic.solve's result in Manifold3D's result layout (a deform model: decoder, maps, m, logs, scale, history,
    band_a, mask), the raw fit under "elastic"."""
    # exported in units of each field's prior sd (z / s, fields D x s): the latent readers (StatePathway's unshrink, the
    # explorer) assume a N(0, I) prior; in A the posterior sd of a 5 A field read as >= 1 and was clipped, inflating
    # the coordinates ~1000x
    s_ = torch.as_tensor(np.asarray(r["sd"], np.float32))
    out = to_flex(r["T"], r["D"] * s_.to(r["D"].device)[:, None, None, None, None], r["apix"], r["box_a"],
                  dev=r["T"].device)
    sdz = torch.sqrt(r["cov"].diagonal(dim1=1, dim2=2).clamp_min(1e-12)) / s_
    bd = r["band"]
    out.update(m=r["z"] / s_, logs=torch.log(sdz), scale=r["scale"], history=r["history"], mask=r["mask"],
               band_a=(bd.box_a / bd.k_lo, bd.box_a / bd.k_hi), elastic=r, seconds=r["seconds"])
    return out


def place(res: dict, idx, A, t, scale, log=print, tag: str = "") -> torch.Tensor:
    """Amplitudes of particles idx (not necessarily the model's) in a fitted model (as_result's), the model fixed."""
    r = res["elastic"]
    fa = fit_amplitudes(r["band"], r["sig2b"], r["T"], r["D"], idx, A, t, scale, r["sd"], 0.5 * r["filter_res_a"],
                        log=log, tag=tag)
    return fa["z"] / torch.as_tensor(np.asarray(r["sd"], np.float32))      # as_result's units


def half_models(clf, idx, A, t, half, seed: int = 0, log=print, tag: str = "", **kw) -> list:
    """The model (solve) fitted on each half set alone: [model of idx[half == 0], model of idx[half == 1]]."""
    hh = np.asarray(half)
    out = []
    for h in (0, 1):
        sel = torch.as_tensor(np.flatnonzero(hh == h))
        out.append(solve(clf, idx[sel], A[sel], t[sel], seed=seed + 1 + h, log=log, tag=f"{tag} half {h + 1}", **kw))
    return out


def elastic_outputs(project, job, clf, res: dict, A, t, half, s, src, log=print, halves=None, fit_kw=None) -> dict:
    """A Manifold3D elastic job's own outputs: the motion-compensated map (map.mrc, half1_unfil / half2_unfil.mrc,
    mask.mrc, FSC set fsc.json, directional FSC), consensus_map.mrc (the same bins unwarped: the plain reconstruction
    at these poses, for comparison), a series along each mode (modeK_fNN.mrc + modeK_series.cxc), and the model to
    save (the compensated map warped by the fields: model.pt for the explorer). halves: the two half sets' own models
(the job's half check fits them; else fitted here with fit_kw): each half's map comes from its own model and images.
Returns dict(export, summary)."""
    from . import abinitio as ab
    from . import fscset
    from .jobs import report_mask, write_model_maps
    from .modes import _map_box, surface_level, write_cxc
    r = res["elastic"]
    dev = clf.dev
    box_a = clf.box_a
    n = len(r["z"])
    up_ = 0
    if s.map_res_a > 0:                 # the map to map_res_a: the smallest box whose Nyquist holds it (the memory is
        from .manifold import band_box  # sized for that box, not the loaded one: working_box upto)
        up_ = int(band_box(box_a, s.map_res_a, clf.bmax))
    br = ab.working_box(clf, n_acc=2, n_ft=2, log=log, upto=up_)
    if halves is None:
        halves = half_models(clf, torch.arange(n), A, t, half, seed=s.seed, log=log, **(fit_kw or {}))
    ckw = dict(n_bins=s.map_bins, sym=s.sym, strain=s.strain, seed=s.seed, cutoff_a=s.map_res_a)
    ra = box_a / br
    flex_info = None
    if getattr(s, "flex_poses", False):
        # EXPERIMENTAL: each half's poses refined against its own compensated map in every amplitude group's shape,
        # then the compensated map made again at those poses (the model - fields, amplitudes, groups - kept)
        if not s.flex_pose_res_a > 0:
            raise ValueError("elastic model: flex_poses needs flex_pose_res_a (the alignment resolution, A)")
        from .sgd3d import _noise_model
        hh_ = np.asarray(half)
        A, t = A.clone(), t.clone()
        sig_ = _noise_model(clf, torch.arange(n), br, torch.Generator().manual_seed(s.seed + 7))
        moved = []
        for h in (0, 1):
            sel = torch.as_tensor(np.flatnonzero(hh_ == h))
            ch = compensated_half(clf, sel, A[sel], t[sel], halves[h], br, log=log, tag=f" fixed poses, half {h + 1}",
                                  **ckw)
            project.write_mrc(job.out(f"fixedpose_half{h + 1}_unfil.mrc"), ch["map"].cpu().numpy(), ra)
            A[sel], t[sel], ang = refine_poses(clf, sel, A[sel], t[sel], ch, s.flex_pose_res_a, sig_, log=log,
                                               tag=f" half {h + 1}")
            moved.append(float(ang.median()))
            del ch
            release_cache()
        flex_info = dict(res_a=float(s.flex_pose_res_a), moved_deg_median=[round(m, 3) for m in moved])
    cm = compensated_map(clf, torch.arange(n), A, t, halves, half, br, log=log, **ckw)
    h1, h2 = cm["h1"], cm["h2"]
    # the output's sphere holds the compensated map's density (the fits restore clf.envelope_a, so measure it here)
    diam = ab.envelope_diameter(0.5 * (h1 + h2), ra, ab.mask_diameter(clf))
    sph = ab.sphere_mask(br, diam / 2 / ra, 3.0, dev)
    r0 = ab.resolution_from_fsc(ab.fsc_maps(h1 * sph, h2 * sph), box_a)
    mask_rec = {}
    tight = report_mask(0.5 * (h1 + h2), ra, r0, h1, h2, diameter_a=diam, record=mask_rec, log=log)

    def weighted(a1, a2):
        # the corrected FSC cut after the last shell that holds data (fscset's rule, as fsc.json): a mask's leakage
        # past a low-pass reads as correlation (10 A low-pass: 8.53 A uncut vs 9.85 A cut)
        f0 = ab.corrected_masked_fsc(a1, a2, tight)
        f = ab.keep_fsc_info(f0.clone(), f0)
        f[fscset.content_shell(a1, a2) + 1:] = 0.0
        ft = torch.fft.rfftn(0.5 * (a1 + a2))
        w = torch.sqrt((2 * f / (1 + f)).clamp(0, 1).nan_to_num(0)).to(ft.device).float()
        return torch.fft.irfftn(ft * _shell_weights(w, br), s=(br, br, br)), f
    map_, f_c = weighted(h1, h2)
    res_c = float(ab.resolution_from_fsc(f_c, box_a))
    write_model_maps(job, map_, tight, h1, h2, ra)
    rep = fscset.report_halves(job.out, "", h1, h2, tight, ra, title=f"{job.name} motion-compensated",
                               diameter_a=diam, corrected=f_c, log=log)
    c1, c2 = cm["consensus"]
    cons, f_cons = weighted(c1.to(dev), c2.to(dev))
    res_cons = float(ab.resolution_from_fsc(f_cons, box_a))
    project.write_mrc(job.out("consensus_map.mrc"), (cons * tight).cpu().numpy(), ra)
    for k_, c_ in ((1, c1), (2, c2)):
        project.write_mrc(job.out(f"consensus_half{k_}_unfil.mrc"), c_.cpu().numpy(), ra)
    log(f"[elastic] motion-compensated map {res_c:.2f} A, the same particles without the motion {res_cons:.2f} A "
        "(corrected FSC 0.143 in one mask)")
    # a series along each mode (5th - 95th percentile of its amplitudes): the compensated map warped
    b_out = _map_box(src.box, r["b"], box_a, s.filter_res_a)
    m_o = upsample(map_, b_out) if b_out != br else map_
    mk_o = (upsample(tight, b_out) if b_out != br else tight).clamp(0, 1)
    z = r["z"].numpy()
    K = z.shape[1]
    lvl = surface_level((m_o * mk_o).cpu().numpy(), mk_o.cpu().numpy())
    for k in range(K):
        q = np.percentile(z[:, k], [5, 95])
        frames = []
        for f in range(s.n_frames):
            zz = np.zeros(K, np.float32)
            zz[k] = q[0] + (q[1] - q[0]) * f / max(1, s.n_frames - 1)
            fp = job.out(f"mode{k + 1}_f{f + 1:02d}.mrc")
            # the masked map is warped (a mask applied after the warp cut a domain moving out of it)
            project.write_mrc(fp, map_at(m_o * mk_o, r["D"], zz, box_a / b_out).cpu().numpy(), box_a / b_out)
            frames.append(fp)
        write_cxc(job.out(f"mode{k + 1}_series.cxc"), frames, lvl)
    b_e = int(min(b_out, 160))
    m_e = map_ * tight
    s_ = torch.as_tensor(np.asarray(r["sd"], np.float32)).to(r["D"].device)          # unit-prior coordinates
    export = to_flex(upsample(m_e, b_e) if b_e != br else m_e, r["D"] * s_[:, None, None, None, None], box_a / b_e,
                     box_a, dev=dev)
    export["band_a"] = res["band_a"]
    h = r["history"][-1] if r["history"] else {}
    summ = dict(resolution_a=round(res_c, 2), resolution_consensus_a=round(res_cons, 2),
                compensated=dict(box=br, apix=round(ra, 4), bins=len(cm["bins"]),
                                 counts=[int(x) for x in cm["counts"]], seconds=cm["seconds"]),
                elastic=dict(modes=K, mode_share=h.get("mode_share"), amplitude_sd_a=h.get("amplitude_sd_a"),
                             rounds=r["history"]),
                **{k: v for k, v in rep.items() if k != "warnings"})
    if rep.get("warnings"):
        summ["warnings"] = list(rep["warnings"])
    from .jobs import solvent_mask_summary
    solvent_mask_summary(summ, mask_rec)
    from .maputil import dip_entry, dip_note       # the consensus curve's own bridge decision, said as such
    cd_ = dip_entry(ab.fsc_info_of(f_cons), box_a, ab.resolution_from_fsc(ab.fsc_maps(c1.to(dev), c2.to(dev)), box_a))
    if cd_:
        summ["consensus_fsc_dip"] = cd_
        summ.setdefault("warnings", []).append(dip_note(cd_, label="the consensus (no motion) curve"))
    if flex_info:
        summ["flex_poses"] = flex_info
    del cm
    release_cache()
    return dict(export=export, summary=summ)

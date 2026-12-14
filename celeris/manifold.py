# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Non-linear heterogeneity at fixed poses (Manifold3D job): every particle gets a point z_i in a low-dimensional latent
space (d = 2-8), and a decoder maps any latent point to a 3D map. Discrete states (assembly intermediates, bound /
unbound) come out as clusters of z, continuous motions as paths through it - the class of cryoDRGN (Zhong et al. 2021),
with the speed of Modes3D.

Model (particles at their refined poses A_i, shifts t_i and CTF, as Modes3D):

    x_i = a_i CTF_i e(t_i) P_{A_i} V(z_i) + noise,   V(z) = mu + sum_m phi_m(z) W_m,   z_i ~ N(0, I)

phi: R^d -> R^M is a small neural network (an MLP with a linear skip) and W_1..W_M are M basis maps (M = 16-32): the
maps of the model lie on a d-dimensional curved manifold inside the (M + 1)-dimensional span of mu and the W's. The
speed comes from that split:

  * For fixed basis maps the likelihood of every particle is a quadratic form in the coefficient vector
    c = (1, phi(z)):   log p(x_i | z) = -1/2 c^T G_i c + h_i^T c + const,   G_i = Re(Q_i^H D Q_i), h_i = Re(Q_i^H D x_i),
    Q_i = a_i CTF_i P_{A_i} [mu, W_1..W_M] (the M + 1 central slices, band frequencies only), D = 2 / sigma^2 per shell.
    One pass over the images gives every particle's (G_i, h_i): (M + 1)(M + 2) / 2 + M + 1 numbers. Fitting the
    network and all latent points (a variational posterior q(z_i) = N(m_i, s_i^2) per particle, ELBO with the N(0, I)
    prior; no encoder) then never touches an image: thousands of steps over 100k particles in seconds, and a global
    search over latent points for every particle (each particle scored at 1024 latent points of other particles,
    moved where that fits better) so that discrete states are not left in a wrong basin.
  * For fixed latent points the basis maps are linear: E[c] and E[c c^T] of every particle (sampled from q) go into
    the same voxel-wise (M + 1) x (M + 1) normal equations as Modes3D's M-step (one back-projection pass).

Start: Modes3D's probabilistic PCA with M modes (W = sd_m x mode_m, so its coordinates are N(0, I)); the latent start
is the first d principal components of its posterior means and the network starts as the linear map back. Then
rounds of (statistics pass -> latent fit -> basis pass). Per round two passes over the band-limited spectra the 2D
engine holds; the latent fits are seconds.

Half-set check (as Modes3D's): the model is fitted again on each gold-standard half alone; every particle is then
placed in both half models (its statistics against each half's basis), and the map change each half model predicts
for it (V(z) minus the particles' mean map, in the mask) is correlated between the two: `agreement` (all particles
pooled) and the per-particle median. Noise does not reproduce (~0); real heterogeneity does.
"""
from __future__ import annotations

import json
import math
import struct
import time

import numpy as np
import torch
import torch.nn as nn

from .clock import since
from .engine import TWO_PI, ctf_2d, freqs, has_bfactor, release_cache
from .modes import _finish_half, _full_from_half, _project, _splat, _symmetrize_half, _triu, SYM_RESAMPLE
from . import gpu, progress
from .project import logged


# ---------------------------------------------------------------------------------------------------- the band
class Band:
    """The frequencies the model uses (one box b, high-pass to the filter resolution), the projector grid and the
    particle-side terms of a batch. Built once per solve."""

    def __init__(self, clf, b: int, filter_res_a: float, highpass_a: float = 0.0, pad: int | None = None,
                 n_ch: int = 20, log=print):
        from .abinitio import Volume, sphere_mask
        dev, box_a = clf.dev, clf.box_a
        self.clf, self.dev, self.box_a, self.b = clf, dev, box_a, int(b)
        b = self.b
        self.apix = box_a / b
        k_hi = box_a / filter_res_a
        if k_hi > b / 2 - 2:
            log(f"[manifold] filter resolution {filter_res_a:.1f} A is beyond the box's Nyquist: "
                f"{box_a / (b / 2 - 2):.1f} A")
            k_hi = b / 2 - 2
        self.k_hi = k_hi
        self.k_lo = max(1.0, box_a / highpass_a) if highpass_a and highpass_a > 0 else 1.0
        fy, fx = freqs(b, dev)
        self.fy, self.fx = fy, fx
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        self.kr = kr
        self.band = (kr >= self.k_lo) & (kr <= min(b / 2 - 1, 1.1 * k_hi))
        self.P = int(self.band.sum())
        from .modes import empty_band
        empty_band(self.P, box_a, b, filter_res_a, highpass_a)
        self.shb = torch.round(kr[self.band]).long()
        self.fxb = fx[None, :].expand(b, -1)[self.band]
        self.fyb = fy[:, None].expand(-1, len(fx))[self.band]
        self.hw = torch.where(self.fxb == 0, 0.5, 1.0)
        if pad is None:
            from .modes import _free
            pad = 2 if (8 * b ** 3) * (n_ch + 8) * 4 < 0.35 * _free(dev) else 1
        self.pad = pad
        self.V0 = Volume(b, dev, pad=pad, grid_correct=True)
        self.G = self.V0.G
        self.chk = self.V0.centre_phase[self.band].conj()     # (image -> volume frame)
        self.sph = sphere_mask(b, clf.p.diameter_a / 2 / self.apix, 3.0, dev)
        self.masked = bool(getattr(getattr(clf, "p", None), "image_mask_a", 0))

    def batch(self, j: torch.Tensor, A: torch.Tensor, t: torch.Tensor, raw: bool = False):
        """Particles j (host indices): CTF (m, P), the images in the volume frame (unshifted, centring phase) as
        alignment sees them, and (raw) as loaded."""
        clf, dev = self.clf, self.dev
        ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, self.fy, self.fx, self.box_a,
                     bfactor=has_bfactor(clf.ctf_p))[:, self.band]
        tt = t.to(dev).float()
        sh = torch.exp(1j * (TWO_PI / self.box_a) * (self.fxb * tt[:, 0, None] + self.fyb * tt[:, 1, None])) * self.chk
        xs = (clf._fetch_align if self.masked else clf._fetch)(j, dev, self.b)[:, self.band] * sh
        xr = clf._fetch(j, dev, self.b)[:, self.band] * sh if raw and self.masked else xs
        return ctf, xs, xr

    def ft_of(self, v: torch.Tensor) -> torch.Tensor:
        from .abinitio import Volume
        vol = Volume(self.b, self.dev, pad=self.pad, grid_correct=True)
        vol.set_real(v)
        return vol.ft

    def real_of(self, ft: torch.Tensor) -> torch.Tensor:
        from .abinitio import Volume
        return Volume(self.b, self.dev, pad=self.pad, ft=ft, pre=False, grid_correct=True).real()

    def stack(self, maps: torch.Tensor) -> torch.Tensor:
        """Real maps (C, b, b, b) -> their spectra (2C, G^3) for _project."""
        return torch.cat([self.ft_of(v) for v in maps]).reshape(2 * len(maps), -1)


def _batch_size(P: int, per_freq_bytes: float, free: float, frac: float = 0.25) -> int:
    return int(max(16, min(8192, frac * free / max(P * per_freq_bytes, 1))))


# ------------------------------------------------------------------------------------------- statistics pass
def stats_pass(bd: Band, maps: torch.Tensor, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor,
               sig2b: torch.Tensor, scale: bool = True, keep_on: str = "gpu") -> dict:
    """Every particle's quadratic form in the coefficients c = (1, c_1..c_M) of maps (C, b, b, b) = [mu, W_1..W_M]:
    G (n, T) upper triangle of Re(Q^H D Q), h (n, C) = Re(Q^H D x), with Q = a CTF P_A maps; a (n,) the scale fitted
    against mu's projection; plus the per-shell power of the residual against mu alone (noise start)."""
    from .modes import _free
    dev = bd.dev
    C = maps.shape[0]
    T = C * (C + 1) // 2
    st = bd.stack(maps)
    tri = torch.triu_indices(C, C, device=dev)
    n = len(idx)
    out_dev = dev if keep_on == "gpu" else torch.device("cpu")
    Gt = torch.empty((n, T), device=out_dev)
    h = torch.empty((n, C), device=out_dev)
    a_all = torch.ones(n)
    w = bd.hw * (2.0 / sig2b)
    nb = _batch_size(bd.P, C * 8 * 4 + 64, _free(dev))
    for i in range(0, n, nb):
        j = idx[i:i + nb]
        ctf, xs, _ = bd.batch(j, A[i:i + nb], t[i:i + nb])
        Pm = _project(bd.V0, st.view(-1, bd.G, bd.G, bd.G), A[i:i + nb].to(dev).float(), bd.band)   # (m, C, P)
        Q = ctf[:, None] * Pm
        del Pm
        if scale:
            a = ((w * (Q[:, 0].conj() * xs).real).sum(1) / (w * Q[:, 0].abs() ** 2).sum(1).clamp_min(1e-30)).clamp(0.2, 5)
        else:
            a = torch.ones(len(j), device=dev)
        Q = Q * a[:, None, None]
        Qr, Qi = Q.real, Q.imag
        del Q
        Gm = (Qr * w) @ Qr.transpose(1, 2) + (Qi * w) @ Qi.transpose(1, 2)              # (m, C, C)
        hm = ((Qr * w) @ xs.real[:, :, None] + (Qi * w) @ xs.imag[:, :, None])[:, :, 0]
        Gt[i:i + nb] = Gm[:, tri[0], tri[1]].to(out_dev)
        h[i:i + nb] = hm.to(out_dev)
        a_all[i:i + nb] = a.cpu()
        del Qr, Qi, Gm, hm, xs, ctf
    del st
    release_cache()
    return dict(G=Gt, h=h, a=a_all, C=C)


def unpack(Gt: torch.Tensor, C: int) -> torch.Tensor:
    """(m, T) upper triangles -> (m, C, C) symmetric."""
    tri = torch.triu_indices(C, C, device=Gt.device)
    G = torch.zeros((len(Gt), C, C), device=Gt.device, dtype=Gt.dtype)
    G[:, tri[0], tri[1]] = Gt
    G[:, tri[1], tri[0]] = Gt
    return G


# --------------------------------------------------------------------------------------------- basis M-step
def accumulate_pass(bd: Band, Ec: torch.Tensor, Ecc: torch.Tensor, a: torch.Tensor, idx: torch.Tensor,
                    A: torch.Tensor, t: torch.Tensor, sig2b: torch.Tensor, sym: str = "C1") -> torch.Tensor:
    """The voxel-wise normal equations of the maps [mu, W] given every particle's E[c] (n, C) and E[c c^T] (n, T,
    upper triangle): accumulators on the x >= 0 half grid (G G H, 2C + T)."""
    from .abinitio import symmetry_ops
    from .modes import _free
    dev, G = bd.dev, bd.G
    C = Ec.shape[1]
    T = C * (C + 1) // 2
    Ch = 2 * C + T
    acc = torch.zeros((G * G * (G // 2), Ch), device=dev)
    conj = torch.ones(Ch, device=dev)
    conj[1:2 * C:2] = -1
    ops = symmetry_ops(sym).to(dev)
    resample = len(ops) > 1 and bd.pad >= 2 and SYM_RESAMPLE
    ops_i = torch.eye(3, device=dev)[None] if resample else ops
    w = bd.hw * (2.0 / sig2b)
    nb = _batch_size(bd.P, Ch * 4 * 4 + 120, _free(dev))
    n = len(idx)
    for i in range(0, n, nb):
        j = idx[i:i + nb]
        m = len(j)
        ctf, _, xr = bd.batch(j, A[i:i + nb], t[i:i + nb], raw=True)
        aa = a[i:i + nb].to(dev)
        ec = Ec[i:i + nb].to(dev)
        ecc = Ecc[i:i + nb].to(dev)
        base_c = ctf * w * xr
        base_r = ctf * ctf * w
        cv = torch.view_as_real((aa[:, None] * ec)[:, None, :] * base_c[:, :, None]).reshape(m, bd.P, 2 * C)
        rv = (aa[:, None] ** 2 * ecc)[:, None, :] * base_r[:, :, None]
        vals = torch.cat([cv, rv], 2)
        del cv, rv, base_c, base_r, xr, ctf
        AA = A[i:i + nb].to(dev).float()
        for S_ in ops_i:
            _splat(acc, bd.V0, AA @ S_, vals, bd.band, conj)
        del vals
    _finish_half(acc, G, conj)
    if resample:
        _symmetrize_half(acc, G, ops, conj)
    return acc


def m_solve(bd: Band, acc: torch.Tensor, C: int, lam: float) -> torch.Tensor:
    """Per-voxel C x C solves (Modes3D's M-step: lambda x the shell's mean weight on the basis channels, 0.02 x on
    the mean's) -> spectra (C, 2, G^3) on the full grid."""
    dev, G = bd.dev, bd.G
    sh3 = bd.V0.shell_index().reshape(-1).long()
    nsh = int(sh3.max()) + 1
    cnt3 = torch.bincount(sh3, minlength=nsh).clamp_min(1).float()
    sh_h = sh3.view(G, G, G)[:, :, G // 2:].reshape(-1)
    del sh3
    w_h = torch.where(torch.arange(G // 2, device=dev) == 0, 1.0, 2.0).expand(G, G, -1).reshape(-1)
    pairs = _triu(C)
    num = acc[:, :2 * C].view(-1, C, 2)
    H00 = acc[:, 2 * C]
    m_sh = torch.zeros(nsh, device=dev).index_add_(0, sh_h, H00 * w_h) / cnt3
    reg = m_sh[sh_h]
    eps = 1e-6 * float(m_sh.max())
    nv = len(acc)
    out = torch.empty((C, 2, nv), device=dev)
    step = max(1, int(4e7 // (C * C)))
    for s0 in range(0, nv, step):
        sl = slice(s0, s0 + step)
        mm = min(step, nv - s0)
        H = torch.empty((mm, C, C), device=dev)
        for k, (c, d) in enumerate(pairs):
            H[:, c, d] = acc[sl, 2 * C + k]
            H[:, d, c] = acc[sl, 2 * C + k]
        H[:, 0, 0] += 0.02 * reg[sl] + eps
        for c in range(1, C):
            H[:, c, c] += lam * reg[sl] + eps
        out[:, :, sl] = torch.linalg.solve(H, num[sl]).permute(1, 2, 0)
        del H
    return _full_from_half(out, G)


# ------------------------------------------------------------------------------------------------- decoder
class Decoder(nn.Module):
    """phi: R^d -> R^M, a linear map plus an MLP (SiLU) whose last layer starts at zero (so it starts linear)."""

    def __init__(self, d: int, M: int, hidden: int = 256, layers: int = 3):
        super().__init__()
        self.d, self.M, self.hidden, self.layers = d, M, hidden, layers
        self.lin = nn.Linear(d, M)
        mods, k = [], d
        for _ in range(layers):
            mods += [nn.Linear(k, hidden), nn.SiLU()]
            k = hidden
        last = nn.Linear(k, M)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.mlp = nn.Sequential(*mods, last)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.lin(z) + self.mlp(z)

    def config(self) -> dict:
        return dict(d=self.d, M=self.M, hidden=self.hidden, layers=self.layers)


def loglik(G: torch.Tensor, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """-1/2 c^T G c + h^T c for c = (1, phi) (m, C) (or (m, S, C) against G (m, C, C))."""
    if c.dim() == 3:
        return -0.5 * torch.einsum("msc,mcd,msd->ms", c, G, c) + torch.einsum("mc,msc->ms", h, c)
    return -0.5 * torch.einsum("mc,mcd,md->m", c, G, c) + (h * c).sum(-1)


def _ct(phi: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.ones(phi.shape[:-1] + (1,), device=phi.device, dtype=phi.dtype), phi], -1)


def search_latent(dec: Decoder, Gt, h, C, mu: torch.Tensor, n_cand: int = 1024, seed: int = 0,
                  cand: torch.Tensor | None = None) -> tuple[torch.Tensor, int]:
    """Global move: every particle scored at n_cand latent points (other particles' current points, or cand), moved
    to the best one where it fits better than its own. Returns (new points, number moved)."""
    dev = mu.device
    n = len(mu)
    g = torch.Generator(device="cpu").manual_seed(seed)
    if cand is None:
        cand = mu[torch.randperm(n, generator=g)[:n_cand].to(dev)]
    with torch.no_grad():
        cc = _ct(dec(cand))                                          # (L, C)
        out = mu.clone()
        moved = 0
        bs = max(64, int(2e8 // (C * C * 4 + C * len(cand) * 8)))
        for i in range(0, n, bs):
            G = unpack(Gt[i:i + bs].to(dev), C)
            hh = h[i:i + bs].to(dev)
            GC = G @ cc.T                                            # (m, C, L)
            ll = -0.5 * (GC * cc.T[None]).sum(1) + hh @ cc.T         # (m, L)
            best, k = ll.max(1)
            own = loglik(G, hh, _ct(dec(mu[i:i + bs])))
            mv = best > own
            out[i:i + bs][mv] = cand[k[mv]]
            moved += int(mv.sum())
    return out, moved


def fit_latent(Gt: torch.Tensor, h: torch.Tensor, C: int, z0: torch.Tensor, dec: Decoder, epochs: int = 40,
               batch: int = 4096, lr_dec: float = 1e-3, lr_z: float = 0.03, searches: int = 3, seed: int = 0,
               logs0: torch.Tensor | None = None, log=print, tag: str = "", train_decoder: bool = True) -> dict:
    """Variational fit of the decoder and every particle's q(z) = N(m, diag s^2) to the quadratic forms (Gt, h): ELBO
    with a N(0, I) prior, minibatches of particles; a global latent search (search_latent) before the first and after
    each of `searches` stretches of epochs. Returns m (n, d), log s (n, d), history."""
    dev = z0.device
    n, d = z0.shape
    torch.manual_seed(seed)
    m = nn.Parameter(z0.clone())
    ls = nn.Parameter(torch.full((n, d), -1.5, device=dev) if logs0 is None else logs0.clone())
    opt_z = dict(lr=lr_z, state={})
    opt_d = torch.optim.Adam(dec.parameters(), lr=lr_dec) if train_decoder else None
    hist = []
    stretch = max(1, epochs // (searches + 1))
    t0 = time.time()
    g = torch.Generator(device="cpu").manual_seed(seed)
    gz = gpu.generator(seed + 1)                     # the q(z) samples: on the CPU, the same on every GPU model
    for ep in range(epochs):
        if searches and ep % stretch == 0 and ep // stretch <= searches:
            new, moved = search_latent(dec, Gt, h, C, m.detach(), seed=seed + ep)
            with torch.no_grad():
                m.copy_(new)
            hist.append(dict(epoch=ep, moved=moved))
        perm = torch.randperm(n, generator=g).to(dev)
        tot_ll = tot_kl = 0.0
        for i in range(0, n, batch):
            j = perm[i:i + batch]
            G = unpack(Gt[j].to(dev), C)
            hh = h[j].to(dev)
            mj, lj = m[j], ls[j]
            z = mj + torch.exp(lj) * gpu.randn(mj.shape, gz, dev)
            ll = loglik(G, hh, _ct(dec(z)))
            kl = 0.5 * (mj ** 2 + torch.exp(2 * lj) - 1 - 2 * lj).sum(1)
            loss = -(ll - kl).sum() / n
            m.grad = ls.grad = None
            if opt_d:
                opt_d.zero_grad(set_to_none=True)
            loss.backward()
            # Adam on the per-particle rows: only this batch's rows have gradients; the others must not move
            _sparse_adam_step(opt_z, [m, ls], j)
            if opt_d:
                opt_d.step()
            tot_ll += float(ll.detach().sum())
            tot_kl += float(kl.detach().sum())
        hist.append(dict(epoch=ep + 1, ll=tot_ll / n, kl=tot_kl / n, seconds=round(since(t0), 2)))
        if (ep + 1) % max(1, epochs // 4) == 0 or ep + 1 == epochs:
            log(f"[manifold]{tag} latent epoch {ep + 1}/{epochs}: log-lik {tot_ll / n:.3f}, KL {tot_kl / n:.3f} "
                f"per particle ({since(t0):.1f}s)")
    return dict(m=m.detach(), logs=ls.detach(), history=hist)


def _sparse_adam_step(opt, params, rows, b1=0.9, b2=0.999, eps=1e-8):
    """Adam on the given rows of per-particle parameters only (lazy, as SparseAdam): rows without a gradient keep
    their values and moments."""
    lr = opt["lr"]
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                continue
            st = opt["state"].setdefault(id(p), {})
            if "m" not in st:
                st["m"] = torch.zeros_like(p)
                st["v"] = torch.zeros_like(p)
                st["k"] = torch.zeros(len(p), device=p.device)
            g = p.grad[rows]
            st["k"][rows] += 1
            k = st["k"][rows][:, None]
            st["m"][rows] = b1 * st["m"][rows] + (1 - b1) * g
            st["v"][rows] = b2 * st["v"][rows] + (1 - b2) * g * g
            mh = st["m"][rows] / (1 - b1 ** k)
            vh = st["v"][rows] / (1 - b2 ** k)
            p[rows] -= lr * mh / (vh.sqrt() + eps)
            p.grad = None


def moments(dec: Decoder, m: torch.Tensor, logs: torch.Tensor, S: int = 16, seed: int = 0):
    """E[c] (n, C) and E[c c^T] (n, T upper triangle) of c = (1, phi(z)), z ~ q, by S samples."""
    dev = m.device
    n, d = m.shape
    g = gpu.generator(seed)                          # (on the CPU: a CUDA generator's numbers depend on the GPU model)
    C = dec.M + 1
    tri = torch.triu_indices(C, C, device=dev)
    Ec = torch.empty((n, C), device=dev)
    Ecc = torch.empty((n, len(tri[0])), device=dev)
    bs = max(64, int(5e7 // (S * C * C)))
    with torch.no_grad():
        for i in range(0, n, bs):
            mm, ll = m[i:i + bs], logs[i:i + bs]
            z = mm[:, None] + torch.exp(ll)[:, None] * gpu.randn((len(mm), S, d), g, dev)
            c = _ct(dec(z))                                        # (b, S, C)
            Ec[i:i + bs] = c.mean(1)
            Ecc[i:i + bs] = torch.einsum("bsc,bsd->bcd", c, c)[:, tri[0], tri[1]] / S
    return Ec, Ecc


# --------------------------------------------------------------------------------------------- the solve
def _init_latent(c0: torch.Tensor, d: int, gram: torch.Tensor | None = None, seed: int = 0):
    """Latent start from PPCA posterior means c0 (n, M): their first d principal components, unit sd; the linear map
    back (least squares). Returns z0 (n, d), W (M, d), bias (M,). gram (M, M): the basis maps' inner products - the
    components are then those of the map changes c W (the coordinates of sd-scaled modes all have variance ~1, so
    their own principal components are close to arbitrary: on a two-state test the first 4 of 6 lost the states)."""
    mu = c0.mean(0)
    X = c0 - mu
    Y = X
    if gram is not None:
        ev, Q = torch.linalg.eigh(gpu.exact(gram.to(X.device)))           # (float64; on the CPU for MPS)
        Y = (gpu.exact(X) @ Q * ev.clamp_min(0).sqrt()).float().to(X.device)
    U, S, Vh = torch.linalg.svd(Y, full_matrices=False)
    k = min(d, U.shape[1])                  # (fewer particles than d: the reduced SVD has only n columns)
    z = U[:, :k] * math.sqrt(max(len(X) - 1, 1))
    if k < d:
        z = torch.cat([z, 0.1 * gpu.randn((len(X), d - k), seed, z.device)], 1)
    B = torch.linalg.lstsq(z, X).solution                         # (d, M)
    return z, B.T.contiguous(), mu


def map_gram(maps: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Inner products (M, M) of the basis maps maps[1:] (in the mask)."""
    W = maps[1:].reshape(len(maps) - 1, -1)
    if mask is not None:
        W = W * mask.to(W.device).reshape(1, -1)
    return W @ W.T


def basis_maps(bd: Band, sol: torch.Tensor, mask: torch.Tensor, filter_res_a: float, scale: float = 1.0):
    """Spectra (C, 2, G^3) -> real maps: the mean in the particle sphere, the basis maps in the mask low-passed to the
    filter resolution."""
    from .masking import _lowpass
    G = bd.G
    C = sol.shape[0]
    mean = bd.real_of(sol[0].view(2, G, G, G)) * bd.sph * scale
    W = torch.stack([_lowpass(bd.real_of(sol[c].view(2, G, G, G)) * mask, bd.apix, filter_res_a) * scale
                     for c in range(1, C)])
    return torch.cat([mean[None], W])


def solve(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, latent_dim: int = 8, n_basis: int = 16,
          filter_res_a: float = 10.0, highpass_a: float = 0.0, rounds: int = 3, ppca_iter: int = 8,
          epochs: int = 40, lam: float = 0.01, sym: str = "C1", mask: torch.Tensor | None = None, hidden: int = 256,
          layers: int = 3, searches: int = 3, scale: bool = True, seed: int = 0, box: int | None = None,
          init: dict | None = None, ppca_particles: int = 0, log=print, tag: str = "") -> dict:
    """The fit (module docstring) of particles idx (host indices of clf's loaded spectra) at orientations A (n, 3, 3)
    and model shifts t (n, 2) A. init: a previous solve's result to start from (its maps, decoder; mask).
    ppca_particles: the PPCA start on a random subset of this many (0: all); the other particles start at the best of
    the subset's latent points (search_latent), and every round uses all of them. Returns
    maps (C, b, b, b) [mean, W_1..W_M] (real, working box), decoder, m / logs (n, d) latent posteriors, scale (n,),
    mask, sigma2, history, b, apix, box_a."""
    from . import modes as md
    t0 = time.time()
    dev = clf.dev
    b = int(box or clf.bmax)
    M, d = int(n_basis), int(latent_dim)
    C = M + 1
    n = len(idx)
    A, t = A.float(), t.float()
    torch.manual_seed(seed)
    hist = []
    if init is None:
        # ---- start: probabilistic PCA with M modes (Modes3D's solve)
        sub = None
        if ppca_particles and n > ppca_particles:
            gs = torch.Generator().manual_seed(seed + 11)
            sub = torch.randperm(n, generator=gs)[:int(ppca_particles)].sort().values
        ii, AA, tt = (idx, A, t) if sub is None else (idx[sub], A[sub], t[sub])
        r = md.solve(clf, ii, AA, tt, n_comp=M, filter_res_a=filter_res_a, n_iter=ppca_iter, lam=lam, sym=sym,
                     mask=mask, highpass_a=highpass_a, scale=scale, box=b, seed=seed,
                     log=log, quiet_iters=True, tag=tag)
        mask = r["mask"].to(dev)
        maps = torch.cat([r["mean"][None], (r["basis"] * r["sd"].to(dev)[:, None, None, None])]).to(dev)
        sigma2 = r["sigma2"].to(dev)
        c0 = r["z"].to(dev)
        z0, Bw, bias = _init_latent(c0, d, map_gram(maps, mask), seed=seed)
        if sub is not None:
            zs = z0
            z0 = torch.zeros((n, d), device=dev)
            z0[sub.to(dev)] = zs
        dec = Decoder(d, M, hidden, layers).to(dev)
        with torch.no_grad():
            dec.lin.weight.copy_(Bw)
            dec.lin.bias.copy_(bias)
        logs0 = None
        hist.append(dict(stage="ppca", seconds=round(since(t0), 1)))
        log(f"[manifold]{tag} start: PPCA with {M} modes ({since(t0):.1f}s)")
    else:
        mask = init["mask"].to(dev)
        maps = init["maps"].to(dev)
        sigma2 = init["sigma2"].to(dev)
        dec = Decoder(**init["decoder_config"]).to(dev)
        dec.load_state_dict(init["decoder"])
        z0, logs0 = init.get("m"), init.get("logs")
    bd = Band(clf, b, filter_res_a, highpass_a, n_ch=2 * C + C * (C + 1) // 2, log=log)
    sig2b = sigma2.clamp_min(1e-30)[bd.shb]
    fit = None
    steps = progress.Steps(max(1, rounds), f"rounds{tag}", tag="[manifold]", what="round", last=True)
    for rd in range(max(1, rounds)):
        st = stats_pass(bd, maps, idx, A, t, sig2b, scale=scale)
        if z0 is None:              # an init without latent points (a half model placing new particles): search first
            z0 = torch.zeros((n, d), device=dev)
        if rd == 0 and init is None and sub is not None:     # the rest start at the best of the subset's points
            rest = torch.ones(n, dtype=torch.bool)
            rest[sub] = False
            rr = rest.nonzero()[:, 0]
            cand = zs[torch.randperm(len(zs), generator=torch.Generator().manual_seed(seed + 12))[:2048].to(dev)]
            rr_d = rr.to(dev)
            got, _ = search_latent(dec, st["G"][rr_d] if st["G"].device == dev else st["G"][rr],
                                   st["h"][rr_d] if st["h"].device == dev else st["h"][rr], C, z0[rr_d], cand=cand)
            z0[rr_d] = got
        fit = fit_latent(st["G"], st["h"], C, z0, dec, epochs=epochs, searches=searches if rd == 0 else 1,
                         seed=seed + rd, logs0=logs0, log=log, tag=tag)
        z0, logs0 = fit["m"], fit["logs"]
        a = st["a"]
        hist.append(dict(stage=f"round {rd + 1}", ll=fit["history"][-1]["ll"], kl=fit["history"][-1]["kl"],
                         seconds=round(since(t0), 1)))
        if rd + 1 == rounds or rounds == 0:
            steps(rd + 1)
            break
        # ---- basis pass: the maps that best explain the particles at their latent points
        Ec, Ecc = moments(dec, z0, logs0, seed=seed + rd)
        acc = accumulate_pass(bd, Ec, Ecc, a, idx, A, t, sig2b, sym)
        del Ec, Ecc
        sol = m_solve(bd, acc, C, lam)
        del acc
        abar = float(a.mean())
        maps = basis_maps(bd, sol, mask, filter_res_a, abar)
        del sol, st
        release_cache()
        steps(rd + 1)
        log(f"[manifold]{tag} round {rd + 1}/{rounds}: log-lik {hist[-1]['ll']:.3f}, KL {hist[-1]['kl']:.3f} per "
            f"particle; basis re-solved ({since(t0):.1f}s{steps.tail()})")
    log(f"[manifold]{tag} {n:,} particles, latent {d}, basis {M}, band {bd.box_a / bd.k_lo:.0f}-"
        f"{bd.box_a / bd.k_hi:.1f} A ({bd.P} frequencies), box {b} (pad {bd.pad}) ({since(t0):.1f}s)")
    release_cache()
    return dict(maps=maps, decoder=dec, decoder_config=dec.config(), m=z0, logs=logs0, scale=a, mask=mask,
                scale_fitted=bool(scale), sigma2=sigma2, history=hist, fit_history=fit["history"] if fit else [], b=b, apix=bd.apix,
                box_a=bd.box_a, band_a=(bd.box_a / bd.k_lo, bd.box_a / bd.k_hi), highpass_a=highpass_a, seconds=round(time.time() - t0, 1))


def embed(res: dict, clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, epochs: int = 20, seed: int = 0,
          log=print, tag: str = "") -> dict:
    """Latent points of particles idx in a fitted model res (decoder and maps fixed): statistics against its maps,
    a global search over latent points (prior samples and the model's own points), then the variational fit of q(z)
    alone. Returns m, logs (n, d), scale (n,)."""
    dev = clf.dev
    maps, dec = res["maps"].to(dev), res["decoder"]
    C = maps.shape[0]
    bd = Band(clf, res["b"], res["band_a"][1], res.get("highpass_a", 0.0), log=log)
    sig2b = res["sigma2"].to(dev).clamp_min(1e-30)[bd.shb]
    # the model's own contrast-scale rule (per_particle_scale): the half check scores the likelihood the model was fitted
    # with (it refitted a scale for every particle of a model trained with unit scales)
    st = stats_pass(bd, maps, idx, A.float(), t.float(), sig2b, scale=bool(res.get("scale_fitted", True)))
    n, d = len(idx), dec.d
    own = res["m"]
    cand = own[torch.randperm(len(own), generator=torch.Generator().manual_seed(seed))[:1024].to(own.device)].to(dev)
    z0, _ = search_latent(dec, st["G"], st["h"], C, torch.zeros((n, d), device=dev), cand=cand)
    for p in dec.parameters():
        p.requires_grad_(False)
    fit = fit_latent(st["G"], st["h"], C, z0, dec, epochs=epochs, searches=0, seed=seed, log=log, tag=tag,
                     train_decoder=False)
    for p in dec.parameters():
        p.requires_grad_(True)
    return dict(m=fit["m"], logs=fit["logs"], scale=st["a"])


# --------------------------------------------------------------------------------------------- maps, checks
def coefficients(dec: Decoder, z: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return _ct(dec(z.to(next(dec.parameters()).device).float()))


def volume_at(maps: torch.Tensor, dec: Decoder, z) -> torch.Tensor:
    """V(z) = mu + sum_m phi_m(z) W_m (real, working box) for one latent point z (d,) or several (k, d)."""
    z = torch.as_tensor(np.asarray(z), dtype=torch.float32)
    one = z.dim() == 1
    c = coefficients(dec, z[None] if one else z).to(maps.device)          # (k, C)
    v = torch.einsum("kc,cxyz->kxyz", c, maps)
    return v[0] if one else v


def half_agreement(maps1, dec1, z1, maps2, dec2, z2, mask) -> dict:
    """The map change each half model predicts for the same particles (V(z) minus the particles' mean of V, in the
    mask), correlated between the half models: pooled over all particles (`agreement`) and per particle (median);
    `agreement_basis`: the same for the change each model can express at all (its basis, any coefficients)."""
    dev = maps1.device
    mk = mask.to(dev).reshape(-1)
    W1 = maps1[1:].reshape(len(maps1) - 1, -1) * mk
    W2 = maps2[1:].to(dev).reshape(len(maps2) - 1, -1) * mk
    c1 = coefficients(dec1, z1)[:, 1:].to(dev)
    c2 = coefficients(dec2, z2)[:, 1:].to(dev)
    c1 = c1 - c1.mean(0)
    c2 = c2 - c2.mean(0)
    G11, G22, G12 = W1 @ W1.T, W2 @ W2.T, W1 @ W2.T
    n11 = ((c1 @ G11) * c1).sum(1)
    n22 = ((c2 @ G22) * c2).sum(1)
    n12 = ((c1 @ G12) * c2).sum(1)
    pooled = float(n12.sum() / (torch.sqrt(n11.sum()) * torch.sqrt(n22.sum())).clamp_min(1e-30))
    per = (n12 / (torch.sqrt(n11) * torch.sqrt(n22)).clamp_min(1e-30)).cpu().numpy()
    return dict(agreement=round(pooled, 4), per_particle_median=round(float(np.median(per)), 4),
                per_particle=per)


def cluster_cap(s, load_res: float) -> float:
    """The resolution the clusters' reconstructions stop at (reconstruct_groups res_cap_a; 0: the loaded data's).
    The basis model loads to the finer of 0.9 x filter_res_a and cluster_res_a: a cluster_res_a coarser than its band
    was no limit before (the maps went to the band's Nyquist), now it is; where cluster_res_a set the load (the
    default: clusters 6 A, filter 10 A) nothing changes. The elastic model's clusters go to the resolution loaded for
    its motion-compensated map (map_res_a), as before: a cap there would change its default output, unmeasured."""
    if s.model == "elastic" or not s.cluster_res_a or s.cluster_res_a <= 0:
        return 0.0
    return float(s.cluster_res_a) if s.cluster_res_a > load_res else 0.0


def band_box(box_a: float, filter_res_a: float, bmax: int) -> int:
    """Smallest even box whose Nyquist holds 1.1 x the filter resolution's frequency with 2 shells to spare."""
    return int(min(bmax, 2 * math.ceil(1.1 * box_a / filter_res_a + 2)))


def latent_pcs(m: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Principal components of the latent points (display: scatter, series along PC1): (scores (n, k), axes (k, d),
    centre (d,)), scores in sd units of the points."""
    m = np.asarray(m, np.float64)
    c = m.mean(0)
    U, S, Vt = np.linalg.svd(m - c, full_matrices=False)
    k = min(k, m.shape[1])
    return (U[:, :k] * S[:k]).astype(np.float32), Vt[:k], c


def choose_clusters(Z: np.ndarray, n_clusters: int, seed: int = 0, max_k: int = 10):
    """Gaussian mixture on the latent points: n_clusters, or (0) the number with the lowest BIC in 2..max_k."""
    from .modes import gmm
    if n_clusters > 0:
        return gmm(Z, n_clusters, seed=seed)
    best = None
    for k in range(2, max_k + 1):
        g = gmm(Z, k, seed=seed, n_init=3)
        if best is None or g["bic"] < best["bic"]:
            best = g
    return best


# ========================================================================================================= jobs
from dataclasses import dataclass  # noqa: E402


@dataclass
class Manifold3DSettings:
    latent_dim: int = 8             # dimensions of the latent space (2-10): clusters and paths are read in it; elastic:
                                    # 3 when not given (uimeta.DEFAULT_BY: 8 is outside its 1-6)
    model: str = "basis"            # "basis": the decoder makes non-linear coefficients of basis maps; "elastic":
                                    # a linear basis of displacement fields found by registering reconstructions of bins
                                    # of particles, amplitudes by image likelihood, and the motion-compensated map
                                    # (elastic.py; latent_dim = the number of deformation modes, 1-6). "deform" (a
                                    # neural displacement field, flex.py) is refused for new jobs; its finished jobs
                                    # still open
    n_ctrl: int = 0                 # elastic: control points per axis of the displacement field (trilinear);
                                    # 0: 14 (hinge test, arm FSC to the truth 10-6 A of the
                                    # compensated map: 0.67 with 8, 0.74 with 14, 0.65 with 20)
    strain: float = 0.5             # elastic: smoothness prior - sd of the displacement difference of
                                    # neighbouring control points as a share of their spacing
    elastic_bins: int = 16          # elastic: bins of particles (k-means of the amplitudes) whose reconstructions are
                                    # registered to the template in each round
    map_bins: int = 24              # elastic: bins of the motion-compensated map (each reconstructed per half set)
    map_res_a: float = 0.0          # elastic: resolution of the motion-compensated map (A); 0: the particles' Nyquist
    flex_poses: bool = False        # EXPERIMENTAL, elastic: after the fit, each half set's poses are refined against
                                    # its own motion-compensated map in every amplitude group's shape (elastic.
                                    # refine_poses), and the map is made again at those poses; the half maps at the
                                    # input poses are kept as fixedpose_half1 / 2_unfil.mrc. Simulated hinge (20,000,
                                    # SNR 0.05, one run): arm FSC to the truth 10-6 A 0.708 -> 0.746, 6-4.5 A 0.416 ->
                                    # 0.436 (3 seeds: +0.036 to +0.038 at 10-6 A); the same step against the unwarped
                                    # map 0.720 / 0.396; a weaker scene ("arm", 2 seeds) -0.012 / -0.002. EMPIAR-10180
                                    # 139,520 at 5 A (one run): no gain - half-map FSC 8-6 A refined / fixed poses
                                    # whole 0.634 / 0.637, SF3b 0.172 / 0.178, helicase 0.636 / 0.640, core 0.849 /
                                    # 0.850; median rotation moved 0.00 deg. Off by default
    flex_pose_res_a: float = 0.0    # ... the resolution (A) the poses are refined at (required with flex_poses)
    n_basis: int = 16               # basis maps (M) the decoder combines; the maps it can make lie in their span (more:
                                    # larger motions, slower: memory ~ M^2 / 2 accumulators)
    filter_res_a: float = 10.0      # finest resolution of the heterogeneity model (A)
    highpass_a: float = 0.0         # frequencies coarser than this (A) are left out (0: none)
    rounds: int = 3                 # rounds of (latent fit, basis re-solved); each two passes over the particles
    epochs: int = 40                # passes of the latent fit per round (no images read: seconds)
    hidden: int = 256               # decoder: width of the hidden layers
    layers: int = 3                 # decoder: hidden layers
    ppca_iter: int = 8              # iterations of the PPCA start (Modes3D's solve with n_basis modes)
    ppca_particles: int = 0         # the PPCA start on a random subset of this many particles (0: all; the others start
                                    # at the best of the subset's latent points). EMPIAR-10076 with 30,000: 27 % faster
                                    # (1116 vs 1520 s) but worse (k-NN minor-class accuracy 0.646 vs 0.663)
    reg_lambda: float = 0.01        # regularisation of the basis maps (Modes3D's reg_lambda)
    sym: str = "C1"                 # symmetry of the mean and the basis maps, the user's choice (C1: changes that break the
                                    # consensus symmetry are allowed)
    classes: tuple = ()             # poses from a HeteroRefine / Class3D: only the particles of these 1-based classes
    per_particle_scale: bool = True  # a contrast scale per particle, fitted against the mean map
    n_clusters: int = 0             # clusters of the latent points (Gaussian mixture): 0 = the number with the lowest BIC
                                    # (2-10); each becomes a class (map at its centre, reconstruction, Select)
    cluster_res_a: float = 6.0      # the clusters' reconstructions from their particles at fixed poses, to this
                                    # resolution (A; 0: no reconstructions, only the decoder's maps); elastic: to the
                                    # resolution loaded for its motion-compensated map (map_res_a; 0 the particles'
                                    # Nyquist) - a cap there would change its default output (unmeasured)
    half_check: bool = True         # fit each gold-standard half alone and correlate the map changes the two half models
                                    # predict for the same particles (noise does not reproduce); ~2x the time
    half_particles: int = 20000     # particles placed in both half models for that check (0: all)
    max_particles: int = 0          # a random subset of this many particles (0: all)
    n_frames: int = 10              # frames of the series along the latent space's first principal component
    diameter_a: float = 0.0         # particle diameter (A) for the mean's sphere mask (0: from the extraction)
    seed: int = 0                   # random seed (starts, subsets)
    gpus: str = "auto"              # GPUs: "auto" (one free), "any:2", "all" or a list like "0,2" (the fit runs on the first)
    scratch: str = "auto"           # copy the particle stacks to the scratch disk: auto, on, off

    @classmethod
    def renamed(cls, values: dict) -> dict:
        v = dict(values)
        v.pop("deform_epochs", None)    # the retired deform model's setting
        return v


DEFORM_RETIRED = ('Manifold3D model "deform" (a neural displacement field) was retired; use model '
                  '"elastic" (a linear basis of displacement fields and a motion-compensated map, latent_dim 1-6)')


def check_elastic(s) -> None:
    """The elastic model's settings-only refusals (run_manifold3d and elastic.fit refused them after the particles had
    loaded, or after the whole fit for flex_poses): checked when the job is made too."""
    if s.model != "elastic":
        return
    from .jobspec import refuse
    if not 1 <= s.latent_dim <= 6:
        refuse("elastic model: latent_dim (the number of deformation modes) must be 1-6")
    if s.ppca_particles:
        refuse("elastic model: ppca_particles is not used (its start reads every particle); set it to 0")
    if s.elastic_bins < s.latent_dim + 2:
        refuse(f"elastic model: elastic_bins ({s.elastic_bins}) must be at least latent_dim + 2 "
               f"({s.latent_dim + 2}): the fields are the principal fields of the groups")
    if getattr(s, "flex_poses", False) and not s.flex_pose_res_a > 0:
        refuse("elastic model: flex_poses needs flex_pose_res_a (the alignment resolution, A)")


BASIS_ONLY = ("n_basis", "epochs", "hidden", "layers", "ppca_particles")     # read by solve (the decoder) only
ELASTIC_ONLY = ("n_ctrl", "strain", "elastic_bins", "map_bins", "map_res_a", "flex_poses", "flex_pose_res_a")


def job_label(s) -> str:
    """The default label: latent dimensions, basis maps (basis model) or "elastic", band, particle job."""
    return f"z{s.latent_dim}_elastic" if s.model == "elastic" else f"z{s.latent_dim}_M{s.n_basis}"


def unreconstructed_cluster(k: int, why: str | None) -> str:
    """The warning of a cluster without a reconstruction (cluster_res_a > 0): class map = the decoder's map at the
    cluster's latent centre. why: modes.group_skip's reason."""
    return (f"cluster {k + 1} has no reconstruction ({why or 'not reconstructed'}): its class map is the decoder's map "
            f"at its latent centre, with no half maps or FSC")


def check_model(model: str) -> None:
    if model == "deform":
        raise ValueError(DEFORM_RETIRED)
    if model not in ("basis", "elastic"):
        raise ValueError(f"model must be basis or elastic, not {model!r}")


def manifold3d_job(project, particles, poses, mask, s: Manifold3DSettings, label: str = ""):
    """particles: Extract / Polish / CtfRefine / Select job; poses: the consensus refinement (orientations, shifts,
    halves; matched by uid); mask: optional MaskCreate job (default: the refinement's solvent mask, else automatic)."""
    from .jobspec import params_of
    p, q = project.job(particles), project.job(poses)
    m = project.job(mask) if mask not in (None, "", 0) else None
    from .modes import shared_image_copies
    if q.status == "finished" and shared_image_copies(project, q):
        raise ValueError(f"{q.name}'s poses are symmetry copies sharing each particle's image: {EXPANDED_REFUSAL}")
    check_model(s.model)
    if not 1 <= s.latent_dim <= 32:
        raise ValueError("latent_dim must be 1-32")
    check_elastic(s)
    if s.n_basis < 2:
        raise ValueError("n_basis must be at least 2")
    return project.new_job("Manifold3D", dict(params_of(s), particles=p.id, poses=q.id, mask=m.id if m else None),
                           [p, q] + ([m] if m else []),
                           label or f"{job_label(s)}_{s.filter_res_a:g}A_on{p.id:03d}")


MODEL_OVERHEAD = 64 << 20               # model.pt beyond its maps: decoder state, configuration, zip records


def model_bytes(n_maps: int, shape, decoder_bytes: int = 0) -> int:
    """The size of save_model's file: n_maps float16 maps of `shape` (an int b = b^3) + decoder + MODEL_OVERHEAD."""
    shape = (shape,) * 3 if isinstance(shape, int) else tuple(shape)
    return int(n_maps) * math.prod(int(x) for x in shape) * 2 + int(decoder_bytes) + MODEL_OVERHEAD


def check_model_size(n_maps: int, shape, decoder_bytes: int = 0) -> None:
    """Refuse a model larger than Celeris reads back as a checkpoint (safeload.CKPT_MAX): at the start of a run from its
    settings and working box (n_basis + the mean), and again when it is written."""
    from .safeload import CKPT_MAX
    need = model_bytes(n_maps, shape, decoder_bytes)
    if need > CKPT_MAX:
        shape = (shape,) * 3 if isinstance(shape, int) else tuple(shape)
        raise ValueError(f"the model would be {need / 2**30:.1f} GB ({n_maps} maps of {shape} voxels), over the "
                         f"{CKPT_MAX >> 30} GB that Celeris reads back as a checkpoint: use fewer basis maps (n_basis) "
                         "or a coarser working box (filter_res_a)")


def save_model(path: str, res: dict, b_out: int | None = None):
    """The model as one file: maps [mean, W_1..W_M] (float16, working box), decoder state and configuration (kind
    "deform": flex.py's decoder format and its cube L - elastic's export and the retired deform model's jobs)."""
    extra = dict(kind="deform", L=res["L"]) if res.get("kind") == "deform" else {}
    maps = res["maps"]
    dec_bytes = sum(t.numel() * t.element_size() for t in res["decoder"].state_dict().values())
    check_model_size(maps.shape[0], tuple(maps.shape[1:]), dec_bytes)                # (backstop: run_manifold3d checks first)
    torch.save(dict(maps=maps.detach().cpu().half(), decoder=res["decoder"].state_dict(),
                    decoder_config=res["decoder_config"], apix=res["apix"], box_a=res["box_a"], b=res["b"],
                    band_a=list(res["band_a"]), b_out=b_out or res["b"], **extra), path)


_MODELS: dict = {}


def load_model(path: str, dev="cpu") -> dict:
    """save_model's file -> dict(maps (C, b, b, b) float32 on dev, decoder (eval), ...); cached by path and mtime."""
    import os
    key_ = (path, os.path.getmtime(path), str(dev))
    if key_ in _MODELS:
        return _MODELS[key_]
    from .safeload import torch_load
    d = torch_load(path)
    if d.get("kind") == "deform":
        from .flex import FlexDecoder
        dec = FlexDecoder(**d["decoder_config"])
    else:
        dec = Decoder(**d["decoder_config"])
    dec.load_state_dict(d["decoder"])
    dec.eval().to(dev)
    d.update(maps=d["maps"].float().to(dev), decoder=dec)
    _MODELS.clear()
    _MODELS[key_] = d
    return d


def map_at(model: dict, z, b_out: int | None = None) -> np.ndarray:
    """The model's map at latent point z (d,), real, on b_out^3 (default: the job's map box) - the explorer's volume."""
    from .modes import upsample
    v = decode(model, np.asarray(z, np.float32))
    return upsample(v, int(b_out or model.get("b_out") or model["b"])).cpu().numpy()


def decode(res: dict, z) -> torch.Tensor:
    """The map at latent point z (d,) on the working box, for either model kind."""
    if res.get("kind") == "deform":
        from .flex import map_at as flex_map_at
        return flex_map_at(res, z)
    return volume_at(res["maps"], res["decoder"], z)


BROWSER_CHANNELS = 28      # the browser's bake pass reads 7 RGBA textures: the base map + up to 27 basis directions


def browser_payload(model: dict, size: int = 160) -> bytes:
    """The model for the explorer's browser (web/latent.js -> volume.js loadNonlinear / setNonlinear): the page runs
    the decoder itself (its weights are here) and one GPU pass bakes map(z) into the viewer's map, so a pointer move
    costs milliseconds instead of a server round trip (~0.5 s with the payload and the volume upload).

    map(z) = maps_0 + sum_m c_m(z) maps_m, warped for kind "deform" by the decoder's control-point displacements as
    flex.map_at: out(p) = V(p + u(p)), p in working-box voxels about b // 2. The basis maps_1..M go as orthonormal
    directions (SVD: sum_m c_m W_m = sum_j (R c)_j Q_j, R = (U S)^T, header `R`), so 8 bits per channel do not add
    up to a visible error however the coefficients cancel; channel k's value = lo_k + byte / 255 (hi_k - lo_k).
    Binary: JSON header length, header, ceil(C / 4) blocks of uint8 RGBA (z, y, x, 4), then the decoder's tensors as
    float32 (header `tensors`: name, shape, offset in floats from the start of that block)."""
    from scipy import ndimage

    from .gallery import _clean_level, _coarse_look, _downsample
    maps = model["maps"].float().cpu().numpy()
    b = maps.shape[-1]
    W = maps[1:].reshape(len(maps) - 1, -1).astype(np.float64)
    U, sv, Vt = np.linalg.svd(W, full_matrices=False)
    keep = int(min(len(sv), BROWSER_CHANNELS - 1, max(1, (sv > sv[0] * 1e-6).sum()) if len(sv) else 0))
    R = (U[:, :keep] * sv[:keep]).T                           # (keep, M): directions' coefficients = R c
    S = b if b <= size else int(size)
    chans = [maps[0]] + [Vt[j].reshape(b, b, b).astype(np.float32) for j in range(keep)]
    if S != b:
        chans = [_downsample(c, S) for c in chans]
    lo = [float(c.min()) for c in chans]
    hi = [float(c.max()) if c.max() > c.min() else float(c.min()) + 1e-12 for c in chans]
    blocks = []
    for g in range((len(chans) + 3) // 4):
        rgba = np.zeros(chans[0].shape + (4,), np.uint8)
        for k in range(4):
            if 4 * g + k < len(chans):
                c = chans[4 * g + k]
                rgba[..., k] = np.round(np.clip((c - lo[4 * g + k]) / (hi[4 * g + k] - lo[4 * g + k]), 0, 1) * 255)
        blocks.append(rgba.tobytes(order="C"))
    v0 = decode(model, np.zeros(int(model["decoder_config"]["d"]), np.float32)).cpu().numpy()   # the map at z = 0
    if S != b:
        v0 = _downsample(v0, S)
    look = _coarse_look(v0, False)
    lvl, _ = _clean_level(v0, look["level"], 0.5 * look["level"], float(np.percentile(v0, 99.9)))
    top = float(np.percentile(v0, 99.995))
    olo, ohi = float(min(np.percentile(v0, 0.5), 0.0)), top + 0.5 * (top - float(min(np.percentile(v0, 0.5), 0.0)))
    tensors, flat, off = [], [], 0
    for name, t in model["decoder"].state_dict().items():
        a = t.detach().float().cpu().numpy().astype("<f4")
        tensors.append(dict(name=name, shape=list(a.shape), offset=off))
        flat.append(a.ravel())
        off += a.size
    cfg = dict(model["decoder_config"])
    deform = model.get("kind") == "deform"
    head = dict(kind="nonlinear", model="deform" if deform else "linear_decoder", shape=[S, S, S], bb=b,
                apix=float(model["box_a"]) / S, apix_file=float(model["box_a"]) / S, box=S, n=len(chans), lo=lo, hi=hi,
                R=R.tolist(), config=cfg, L=float(model.get("L") or b), warp=bool(deform and model.get("deform", True)),
                min=olo, max=ohi, level=float(lvl), levels={"clean": float(lvl)}, tensors=tensors, name="map(z)",
                sv=[float(x) for x in sv[:keep]])
    on = np.argwhere(ndimage.binary_opening(v0 >= lvl))
    if len(on):
        c = (np.array(v0.shape) - 1) / 2
        head["extent"] = round(float(np.sqrt((((on - c) / (max(v0.shape) / 2)) ** 2).sum(1)).max()), 3)
    h = json.dumps(head).encode()
    h += b" " * (-(4 + len(h)) % 4)                         # the float32 block starts on a multiple of 4 bytes
    return struct.pack("<I", len(h)) + h + b"".join(blocks) + np.concatenate(flat).astype("<f4").tobytes()


# Experimental: on EMPIAR-10076 it separated the assembly states better than Modes3D (ARI 0.652 vs
# 0.525, ~6x faster than cryoDRGN), on EMPIAR-10180 no variant beat Modes3D (docs/guide-spa.md); every run says so
EXPERIMENTAL_WARNING = ("Experimental job: check its clusters with Modes3D or Class3D before relying on them.")

EXPANDED_REFUSAL = ("Manifold3D fits one image per particle (its decoder, fits and clusters index the loaded images), "
                    "not symmetry copies sharing an image: take Modes3D for the expanded copies, or a Subtract job "
                    "with sym_expand (one image per copy) as the particles")
AGREE = 0.3     # half-model map-change correlation under which the job warns (noise-only synthetic: ~0)


def gpu_is(dev) -> bool:
    from . import gpu
    return gpu.is_gpu(dev)


def half_fit_mask(model: str, user_given: bool, mask):
    """The mask the half-set fits get: for model elastic only a mask the user chose (the refinement's mask.mrc fallback
    was made from both halves' average: each half makes its own automatic mask instead); basis as before."""
    return mask if (user_given or model != "elastic") else None


def manifold3d(project, job, s: Manifold3DSettings, log=print) -> dict:
    """The work of a Manifold3D job (files through job.out, the per-particle table, summary returned)."""
    from . import abinitio as ab
    from .jobs import _write_results, session_3d, write_model_maps
    from .modes import (_map_box, posed_rows, groups_figure, group_halves, group_skip, latent_figure,
                        reconstruct_groups, surface_level, upsample, write_cxc)
    t0 = time.time()
    # the run strip's stages; each half set's fit costs about half the full fit (PPCA and epochs scale with the
    # particles), placing the check's particles and the clusters' maps a tenth
    progress.stages([("load", "Loading"), ("fit", "Fit"),
                     *([("half1", "Half set 1", ("fit", 0.5)), ("half2", "Half set 2", ("fit", 0.5))]
                       if (s.half_check or s.model == "elastic") else []),
                     *([("place", "Half check", ("fit", 0.1))] if s.half_check else []),
                     *([("compensate", "Motion-compensated map", ("fit", 0.5))] if s.model == "elastic" else []),
                     ("clusters", "Clusters and maps", ("fit", 0.1))])
    progress.stage("load")
    P = posed_rows(project, job, job.params["particles"], job.params["poses"], s.classes, log, s.max_particles, s.seed)
    if P.expanded:
        raise ValueError(f"{P.qj.name} holds {P.n:,} symmetry copies of {len(np.unique(P.img)):,} particles: "
                         f"{EXPANDED_REFUSAL}")
    pj, qj, src, poses, half, n_dup, dist = P.pj, P.qj, P.src, P.poses, P.half, P.n_dup, P.dist
    vh = P.history
    load_res = min(0.9 * s.filter_res_a, s.cluster_res_a) if s.cluster_res_a > 0 else 0.9 * s.filter_res_a
    if s.model == "elastic":                    # the motion-compensated map: to map_res_a (0: the particles' Nyquist)
        load_res = min(load_res, s.map_res_a) if s.map_res_a > 0 else 0.0
    ses, clf, info = session_3d(project, job, src, s.diameter_a, max(load_res, 2.0 * src.apix), s.gpus, log)
    n, box_a = clf.N, clf.box_a
    b = band_box(box_a, s.filter_res_a, clf.bmax)
    if s.model != "elastic":                   # (elastic writes two maps of at most 160^3: always small)
        check_model_size(s.n_basis + 1, b)       # (before fitting: save_model would refuse it at the end)
    apix = box_a / b
    A, t = P.tensors(apix, b)          # (the region's frame: a re-centring Subtract's images; else the consensus)
    sub_info = P.subtract(clf, log)    # (a LocalRefine that subtracted in memory: the same here)
    mref = job.params.get("mask")
    mask, mask_src = P.mask(mref, b, apix)
    if P.describe():
        log(f"[manifold] {P.describe()}")
    log(f"[manifold] {n:,} particles of {pj.name} at the poses of {qj.name}; mask: {mask_src}; band box {b} "
        f"({apix:.2f} A/px)")
    kw = dict(latent_dim=s.latent_dim, n_basis=s.n_basis, filter_res_a=s.filter_res_a, highpass_a=s.highpass_a,
              rounds=s.rounds, ppca_iter=s.ppca_iter, ppca_particles=s.ppca_particles, epochs=s.epochs, lam=s.reg_lambda, sym=s.sym, hidden=s.hidden,
              layers=s.layers, scale=s.per_particle_scale, box=b, log=log)
    check_model(s.model)
    elastic_ = s.model == "elastic"
    hh = np.asarray(half) if half is not None else (np.random.default_rng(1).permutation(n) % 2)
    if elastic_:
        from . import elastic as el
        from . import flex
        if not 1 <= s.latent_dim <= 6:
            raise ValueError("elastic model: latent_dim (the number of deformation modes) must be 1-6")
        if s.ppca_particles:
            raise ValueError("elastic model: ppca_particles is not used (its start reads every particle); set it to 0")
        if s.elastic_bins < s.latent_dim + 2:
            raise ValueError(f"elastic model: elastic_bins ({s.elastic_bins}) must be at least latent_dim + 2 "
                             f"({s.latent_dim + 2}): the fields are the principal fields of the groups")
        ekw = dict(n_modes=s.latent_dim, filter_res_a=s.filter_res_a, highpass_a=s.highpass_a,
                   scale=s.per_particle_scale, n_bins=s.elastic_bins, rounds=s.rounds, n_ctrl=s.n_ctrl or 14,
                   strain=s.strain, ppca_iter=s.ppca_iter, lam=s.reg_lambda, sym=s.sym, box=b, log=log)

        def fit_(clf_, sel, A_, t_, mask=None, seed=0, tag="", **_):
            sub_h = hh[sel.numpy()] if len(sel) == n else None      # the full fit's bins keep the gold-standard halves
            return el.as_result(el.solve(clf_, sel, A_, t_, mask=mask, seed=seed, tag=tag, half=sub_h, **ekw))
        kw = {}
    else:
        fit_ = solve
    if gpu_is(clf.dev):
        from . import gpu
        gpu.reset_peak_memory_stats(clf.dev)
    progress.stage("fit")
    # the elastic map's half fits get only a mask the user chose: the refinement's mask.mrc (the fallback above) was made
    # from both halves' average, so each half makes its own automatic mask instead (basis as before)
    mask_in = half_fit_mask(s.model, bool(mref), mask)
    res = fit_(clf, torch.arange(n), A, t, mask=mask, seed=s.seed, **kw)
    t_fit = time.time() - t0
    mask = res["mask"]
    Z = res["m"].cpu().numpy()
    # ---- half-set check
    rep = None
    halves = None
    if elastic_:
        # the motion-compensated map's two halves each come from a model of that half alone (fields, template,
        # amplitudes, bins, pseudo-atoms, its own automatic mask unless one was given): nothing shared - the same
        # fits serve the half check
        hs = []
        for k in (0, 1):
            progress.stage(f"half{k + 1}")
            sel = torch.as_tensor(np.flatnonzero(hh == k))
            hs.append(fit_(clf, sel, A[sel], t[sel], mask=mask_in, seed=s.seed + 1 + k, tag=f" half {k + 1}", **kw))
        halves = [hs[0]["elastic"], hs[1]["elastic"]]
    if s.half_check:
        th = time.time()
        if not elastic_:
            hs = []
            for k in (0, 1):
                progress.stage(f"half{k + 1}")
                sel = torch.as_tensor(np.flatnonzero(hh == k))
                hs.append(fit_(clf, sel, A[sel], t[sel], mask=mask, seed=s.seed + 1 + k, tag=f" half {k + 1}", **kw))
        progress.stage("place")
        m_ = n if not s.half_particles else min(n, int(s.half_particles))
        sub = torch.as_tensor(np.sort(np.random.default_rng(s.seed).choice(n, m_, replace=False)))
        if elastic_:
            # every particle of sub placed in both half models (their template and fields fixed): the map changes the
            # two predict for it (each at its own amplitudes) correlated, as for the other models
            e = [el.place(hs[k], sub, A[sub], t[sub], res["scale"][sub], log=log, tag=f" half {k + 1} placing")
                 for k in (0, 1)]
            ag = flex.half_agreement(hs[0], e[0], hs[1], e[1], mask)
        else:
            e = [embed(hs[k], clf, sub, A[sub], t[sub], seed=s.seed, log=log, tag=f" half {k + 1} placing")
                 for k in (0, 1)]
            ag = half_agreement(hs[0]["maps"], hs[0]["decoder"], e[0]["m"], hs[1]["maps"], hs[1]["decoder"],
                                e[1]["m"], mask)
        rep = dict(agreement=ag["agreement"], per_particle_median=ag["per_particle_median"], particles=int(m_),
                   seconds=round(time.time() - th, 1))
        log(f"[manifold] halves: the map changes the two half models predict for the same {m_:,} particles correlate "
            f"{ag['agreement']:.3f} (per particle median {ag['per_particle_median']:.3f}) ({rep['seconds']:.0f}s)")
        del hs, e
        release_cache()
    comp = None
    if elastic_:
        progress.stage("compensate")
        comp = el.elastic_outputs(project, job, clf, res, A, t, hh, s, src, log, halves=halves)
        del halves
    # ---- clusters, their maps (decoder at the centre; reconstructions at fixed poses)
    progress.stage("clusters")
    pcs, axes, centre = latent_pcs(Z, 3)
    g = choose_clusters(Z, s.n_clusters, seed=s.seed)
    labels = g["labels"]
    ng = len(g["weights"])
    names = [f"cluster {k + 1}" for k in range(ng)]
    log(f"[manifold] {ng} clusters (BIC {g['bic']:.0f}): " + ", ".join(f"{int((labels == k).sum()):,}" for k in range(ng)))
    b_out = _map_box(src.box, b, box_a, s.filter_res_a)
    a_out = box_a / b_out
    maps_c = res["maps"]
    dec = res["decoder"]
    centres = np.array([Z[labels == k].mean(0) if (labels == k).any() else Z.mean(0) for k in range(ng)])
    dmaps = [upsample(decode(res, c_), b_out).cpu().numpy() for c_ in centres]
    mean_o = upsample(maps_c[0], b_out).cpu().numpy()
    mask_o = upsample(mask, b_out).clamp(0, 1).cpu().numpy()
    org = P.origin_a(b_out, a_out)      # (the region's frame: where the maps sit on the consensus map)
    project.write_mrc(job.out("mean.mrc"), mean_o, a_out, origin_a=org)
    # (elastic: mask.mrc is the motion-compensated map's, written with it; the model's region is model_mask.mrc)
    project.write_mrc(job.out("model_mask.mrc" if comp else "mask.mrc"), mask_o, a_out, origin_a=org)
    for k in range(ng):
        project.write_mrc(job.out(f"cluster{k + 1:02d}_decoded.mrc"), dmaps[k], a_out, origin_a=org)
    # a series along the first principal component of the latent points (5th - 95th percentile)
    q = np.percentile(pcs[:, 0], [5, 95])
    frames = []
    for f in range(s.n_frames):
        zf = centre + axes[0] * (q[0] + (q[1] - q[0]) * f / max(1, s.n_frames - 1))
        fp = job.out(f"pc1_f{f + 1:02d}.mrc")
        project.write_mrc(fp, upsample(decode(res, zf), b_out).cpu().numpy(), a_out, origin_a=org)
        frames.append(fp)
    write_cxc(job.out("pc1_series.cxc"), frames, surface_level(mean_o, mask_o))
    save_model(job.out("model.pt"), comp["export"] if comp else res, b_out)
    table, res_g, warn = [], [], []
    rec = [None] * ng
    ra = a_out
    if s.cluster_res_a > 0:
        br = ab.working_box(clf, n_acc=2, n_ft=2, log=log)
        cap = cluster_cap(s, load_res)
        if s.model == "elastic" and s.cluster_res_a > max(load_res, 2.0 * src.apix):
            log(f"[manifold] the clusters' reconstructions go to the data's resolution "
                f"({max(load_res, 2.0 * src.apix):.1f} A: map_res_a), not cluster_res_a {s.cluster_res_a:g} A (elastic)")
        rec = reconstruct_groups(clf, torch.arange(n), A, t, labels, ng, hh, sym=s.sym, box=br, log=log, res_cap_a=cap)
        ra = box_a / br
    for k in range(ng):
        nk = int((labels == k).sum())
        row = dict(cls=k + 1, particles=nk, share=round(nk / n, 4), resolution_a=None,
                   latent_centre=[round(float(x), 3) for x in centres[k]])
        r = rec[k]
        if r is not None:
            write_model_maps(job, r["map"], r["mask"], r["h1"], r["h2"], ra, pre=f"class{k + 1:02d}_",
                             origin_a=P.origin_a(br, ra))
            row.update(resolution_a=round(r["resolution_a"], 2), resolution_solvent_mask_a=round(r["resolution_a"], 2))
            res_g.append(r["resolution_a"])
        else:
            project.write_mrc(job.out(f"class{k + 1:02d}_map.mrc"), dmaps[k], a_out, origin_a=org)
            res_g.append(float("nan"))
            if s.cluster_res_a > 0:                # (a reconstruction was asked for: say why there is none)
                warn.append(unreconstructed_cluster(k, group_skip(group_halves(labels, hh, k))))
                log(f"[manifold] {warn[-1]}")
        table.append(row)
    del rec
    fit = poses["fit"] if "fit" in poses else (poses["maxprob"] if "maxprob" in poses else np.ones(n, np.float32))
    ts = t.numpy()                      # (the poses in this job's frame, with its maps: as Class3D's)
    d = int(Z.shape[1])                 # (elastic: the fields the groups supported, <= latent_dim; it says so)
    _write_results(project, job, src, np.arange(n), dict(
        rot=poses["rot"].astype(np.float32), tilt=poses["tilt"].astype(np.float32), psi=poses["psi"].astype(np.float32),
        shift_x_a=ts[:, 0].astype(np.float32), shift_y_a=ts[:, 1].astype(np.float32), half=hh.astype(np.uint8),
        # 0-based, as every class job's table (HeteroRefine / Class3D / ModeMaps): select_classes and
        # refinement_poses read class k as cls == k - 1 (1-based here picked cluster k - 1; latent.py shows them 1-based)
        fit=np.asarray(fit).astype(np.float32), cls=labels.astype(np.int16),
        **{f"z_{k + 1}": Z[:, k].astype(np.float32) for k in range(d)},
        **{f"pc_{k + 1}": pcs[:, k] for k in range(pcs.shape[1])},
        z_sd=np.exp(res["logs"].cpu().numpy()).mean(1).astype(np.float32),
        scale=res["scale"].numpy().astype(np.float32)))
    tag = f"{job.name} · {n:,} particles · latent {d} · basis {s.n_basis} · {s.filter_res_a:g} Å"
    latent_figure(job.out("latent.png"), pcs, tag, labels=labels,
                  centres=np.array([pcs[labels == k].mean(0) if (labels == k).any() else pcs.mean(0) for k in range(ng)]),
                  names=names)
    groups_figure(job.out("map_views.png"), dmaps, names, [r_["particles"] for r_ in table], res_g, tag, mask_o)
    warn.insert(0, EXPERIMENTAL_WARNING)
    if rep is not None and rep["agreement"] < AGREE:
        warn.append(f"the two half models agree poorly on how the particles differ (map-change correlation "
                    f"{rep['agreement']:.2f} < {AGREE}): the latent space may hold mostly noise")
    from . import gpu
    peak = round(gpu.max_memory_allocated(clf.dev) / 1e9, 2) if gpu_is(clf.dev) else None
    summ = dict(particles=int(n), latent_dim=d, model_kind=s.model, n_basis=None if elastic_ else s.n_basis, filter_res_a=s.filter_res_a,
                band_a=[round(x, 2) for x in res["band_a"]], box=b, apix=round(apix, 4), map_box=b_out,
                map_apix=round(a_out, 4), sym=s.sym, mask=mask_src, classes=ng, class_table=table, cls_base=0,
                bic=round(g["bic"], 1), confident=int((g["probs"].max(1) > 0.9).sum()), half_check=rep,
                agreement=None if rep is None else rep["agreement"], history=res["history"],
                duplicates_removed=n_dup, duplicate_distance_a=round(dist, 1), seconds_fit=round(t_fit, 1),
                peak_gpu_gb=peak, model=project.rel(job.find("model.pt")), seconds=round(since(t0), 1),
                latent_space=True, **P.summary(apix, b, org), subtracted=sub_info,
                **(comp["summary"] if comp else {}))
    if comp:
        warn += comp["summary"].get("warnings", [])
    if warn:
        summ["warnings"] = warn
    from .refinecore import reduced_box_note, reduced_box_summary
    reduced_box_summary(summ, reduced_box_note(clf))     # maps below the loaded box (GPU memory): a summary warning
    from . import validation as vl
    best_ = [r_["resolution_a"] for r_ in table if r_.get("resolution_a")]
    if comp:
        best_ = [comp["summary"]["resolution_a"]]
    vl.attach(project, job, summ, log=log, resolution_a=min(best_) if best_ else None, box_a=box_a, qj=qj, pj=pj,
              src=src, half=hh, history=vh, fixed=True, start=vl.start_info(project, kind="no reference"),
              selection="FSC is selection-dependent: the clusters come from latent points fitted on both half sets "
                        f"together; {vl.CLASS_ADVICE}.")
    log(f"[manifold] done: {ng} clusters, " + (f"half agreement {rep['agreement']:.3f}, " if rep else "")
        + f"{summ['seconds']:.0f}s")
    ses.clf = clf = None             # (the local name too: release_cache below frees
    release_cache()                  # nothing while it holds the spectra)
    return summ


@logged
def run_manifold3d(project, job, log=print) -> dict:
    from .jobspec import settings_of
    job = project.job(job)
    summ = manifold3d(project, job, settings_of(job, Manifold3DSettings), log=log)
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    """Manifold3D key numbers: latent dimensions, clusters, half-model agreement."""
    from .jobspec import _n, warn_mark
    if not s.get("latent_dim"):
        return ""
    ag = s.get("agreement")
    return (f"z{s['latent_dim']} · {s.get('classes', 0)} clusters"
            + (f" · halves {_n(ag, 2)}" if ag is not None else "") + warn_mark(s))


# ------------------------------------------------------------------------------------------ the volume explorer
class LatentProvider:
    """The volume explorer's provider (latent.py): nonlinear, the page asks
    /api/project/latent/volume for map(z) = mean + sum_m phi_m(z) W_m (decoder on the CPU: ~0.05-0.3 s at the job's
    map box). Axes = the latent dimensions z_1..z_d; half-set reproducibility is one number for the whole model
    (summary `agreement`), not per axis, so every axis carries it."""

    def wants(self, project, job) -> bool:
        return bool(job.find("model.pt"))

    def particles_job(self, project, job):
        return project.job(job.params["particles"])

    def poses_job(self, project, job):
        p = job.params.get("poses")
        return project.job(p) if p not in (None, "", 0) else None

    def values_source(self, project, job):
        return job

    def info(self, project, job) -> dict:
        s = project.summary_of(job)
        d = int(s.get("latent_dim") or 0)
        ag = s.get("agreement")
        axes = [dict(key=f"z_{k}", label=f"z{k}", sd=None, sd_rel=None, half_cc=ag, status=None,
                     reproducible=None if ag is None else bool(ag >= AGREE)) for k in range(1, d + 1)]
        cols = [dict(key=a["key"], label=a["label"], kind="latent") for a in axes]
        cols += [dict(key="cls", label="cluster", kind="category"), dict(key="half", label="half set", kind="category"),
                 dict(key="z_sd", label="latent uncertainty", kind="value"),
                 dict(key="scale", label="contrast scale", kind="value")]
        cols += [dict(key=f"pc_{k}", label=f"latent PC {k}", kind="value") for k in (1, 2, 3)]
        poses = self.poses_job(project, job)
        classes = [dict(cls=r["cls"], particles=r.get("particles"), share=r.get("share"),
                        resolution_a=r.get("resolution_a"), centre=r.get("latent_centre"),
                        map=project.rel(job.find(f"class{r['cls']:02d}_map.mrc"))
                        if job.find(f"class{r['cls']:02d}_map.mrc") else None) for r in s.get("class_table") or []]
        return dict(provider="manifold3d", kind="nonlinear", browser=True, dims=d, axes=axes, columns=cols,
                    particles=self.particles_job(project, job).name, poses=poses.name if poses else None,
                    model=("map(z) = T(r + Σ_k z_k · D_k(r))  (T: the motion-compensated map; D_k: displacement "
                           "fields; z: amplitudes in units of each field's sd, prior N(0, I))" if s.get("model_kind") == "elastic" else
                           "map(z) = mean + Σ_m φ_m(z) · W_m  (φ: the decoder network; z: latent point, prior N(0, I))"),
                    filter_res_a=s.get("filter_res_a"), classes=classes)

    def points(self, project, job) -> dict:
        t = project.table(job, "particles").read()
        out = dict(uid=np.asarray(t["uid"], np.int64))
        for k, v in t.items():
            if k not in ("uid", "movie", "half", "copy") and np.asarray(v).dtype.kind in "fiub":
                out[k] = np.asarray(v, np.float32)
        if "half" in t:
            out["half"] = np.asarray(t["half"], np.float32) + 1
        if "cls" in out:                # 1-based on the page, as its class rows; older jobs as they are
            from .latent import page_classes
            out["cls"] = page_classes(out["cls"], project.summary_of(job), legacy=lambda c: c)
        return out

    def basis_files(self, project, job) -> list:
        return [job.find("model.pt")]

    def basis(self, project, job, size: int = 160) -> bytes:
        return browser_payload(load_model(job.find("model.pt")), size)

    def volume(self, project, job, z):
        s = project.summary_of(job)
        m = load_model(job.find("model.pt"))
        d = int(m["decoder_config"]["d"])
        z = list(z)[:d] + [0.0] * max(0, d - len(z))
        b_out = int(s.get("map_box") or m.get("b_out") or m["b"])
        return map_at(m, z, b_out).astype(np.float32), float(m["box_a"]) / b_out

    def path_job(self, project, job, pts, n_frames, label):
        """Frames along the path written by this process (decoder on the CPU, ~0.1 s a frame) into the job's data
        folder; no job is queued: {job: None, files}."""
        import os

        from .maputil import write_mrc
        from .latent import resample_path
        m = load_model(job.find("model.pt"))
        s = project.summary_of(job)
        b_out = int(s.get("map_box") or m.get("b_out") or m["b"])
        dd = os.path.join(project.root, "data", f"{job.id:03d}", "latent_path")
        os.makedirs(dd, exist_ok=True)
        P = resample_path(np.asarray(pts, np.float64), max(2, min(int(n_frames), 200)))
        files = []
        for k, z in enumerate(P):
            f = os.path.join(dd, f"path_f{k + 1:02d}.mrc")
            write_mrc(f, self.volume(project, job, z)[0], float(m["box_a"]) / b_out)
            files.append(project.rel(f))
        return dict(job=None, status="finished", files=files)


try:                                       # the explorer (latent.py) may not be in this tree
    from . import latent as _latent
    _latent.register("Manifold3D")(LatentProvider)
except ImportError:
    pass

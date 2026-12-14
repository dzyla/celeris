# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""EXPERIMENTAL research prototype (nothing in Celeris imports it; no job or setting uses it): calibrating the 3D
alignment score by predicting an independent exposure of the same particle, and the posterior-averaged
("conditional-operator") reconstruction. Driver: scripts/dose_calib_eval.py (synthetic: scripts/dose_calib_sim.py's dose-split
pairs; real: odd / even frame sums cut by scripts/dose_calib_cut.py).

Stage 1. Each particle i has two exposures y^A, y^B (odd / even frames) with independent shot noise (what they share
beyond the particle model is measured by dose_calib_eval.py audit: on beta-gal, a lot). A pose theta of the
local grid around the particle's current pose gets the score
    s_phi(i, theta) = s_dm(i, theta) + sum_c phi_c z_ic(theta),
s_dm the full log-likelihood (nats; 2 x refine_particles' l0) of y^A against the density-modified half reference
(Refine3D ref_denmod, "RefineX"), z_ic physical log-likelihood differences between the raw (FSC-weighted) and the
density-modified reference: per frequency band b, z_b = LL_b(raw) - LL_b(dm) (the bands' likelihoods add exactly), per
region r (a partition of the mask), z_r = LL(P_dm + D_r) - LL(P_dm) with D_r the projection of (raw - dm) x m_r
(projection-energy terms included). q_phi^A(theta) = softmax_theta(beta s_phi). The calibration loss is the predictive
log-likelihood of the other exposure,
    L(beta, phi) = - sum_i log sum_theta q^A(theta | i) p(y_i^B | theta, M^A) + lam |phi|^2,
M^A a fixed reference made from A exposures only (the judge). Arms share the candidate poses exactly (score_candidates
returns every term on one grid; fit / evaluate work on those arrays).

Stage 2 (oracle check). x = argmin sum_i ||y_i^B - Pbar_i x||^2_W + sum_k |x_k|^2 / tau2_k (+ the A equations with
q^B), Pbar_i = sum_theta q_i^A(theta) P_i^B(theta): DataTerm holds one exposure's equations (mode "pa" = Pbar, "soft"
= the expected loss of soft insertion), LSQReconstruction applies them and their adjoints matrix-free (the adjoint by
autograd through the same projection) and solves by preconditioned conjugate gradients.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import abinitio as ab
from . import gpu
from .engine import ctf_2d, freqs, soft_circle


# --------------------------------------------------------------------------- particle spectra of several exposures
class Exposures:
    """Spectra (N, b, b//2+1) complex64 of named exposures (e.g. "A", "B"; "full" = their sum when not given), the
    CTF parameters (N, 6) on the host, the optics and the box in A. Each exposure may carry a transfer curve T(k) on
    the (b, b//2+1) grid (its dose-weighted signal relative to the reference's units; synthetic data only)."""

    def __init__(self, spectra: dict, ctf_p: torch.Tensor, optics, box_a: float, transfer: dict | None = None,
                 align_radius_px: float = 0.0):
        self.X = spectra
        self.ctf_p, self.optics, self.box_a = ctf_p, optics, box_a
        first = next(iter(spectra.values()))
        self.N, self.b = first.shape[0], first.shape[1]
        self.dev = first.device
        self.T = transfer or {}
        self.align_radius_px = align_radius_px

    def spectra(self, name: str, idx: torch.Tensor) -> torch.Tensor:
        ii = idx.to(self.dev)
        if name in self.X:
            return self.X[name][ii]
        if name == "full":
            return self.X["A"][ii] + self.X["B"][ii]
        raise KeyError(name)

    def view(self, name: str) -> "ExposureView":
        return ExposureView(self, name)


class ExposureView:
    """One exposure as the duck-typed classifier scripts/uncert_align_eval.Loop reads (dev, bmax, box_a, ctf_p,
    optics, N, _fetch, _fetch_align)."""

    def __init__(self, ex: Exposures, name: str):
        self.ex, self.name = ex, name
        self.dev, self.bmax, self.box_a = ex.dev, ex.b, ex.box_a
        self.ctf_p, self.optics, self.N = ex.ctf_p, ex.optics, ex.N
        self._mask = None

    def _fetch(self, idx, dev, b, kmax=None):
        x = self.ex.spectra(self.name, torch.as_tensor(idx))
        if b != x.shape[1]:
            h = b // 2
            x = torch.cat((x[:, :h, :h + 1], x[:, -h:, :h + 1]), 1)
        return x.to(dev)

    def _fetch_align(self, idx, dev, b, kmax=None):
        x = self._fetch(idx, dev, b, kmax)
        if not self.ex.align_radius_px:
            return x
        if self._mask is None or self._mask.shape[0] != b:
            r = self.ex.align_radius_px * b / self.ex.b
            self._mask = soft_circle(b, r, 0.05 * b, x.device)
        return torch.fft.rfft2(torch.fft.irfft2(x, s=(b, b), norm="forward") * self._mask, norm="forward")


# --------------------------------------------------------------------------- candidates
def candidate_grid(step_deg: float, n_out: int, n_in: int, shift_a: float, n_shift: int = 1, dev=None):
    """Local rotations (J, 3, 3): (2 n_out + 1)^2 out-of-plane tilts x (2 n_in + 1) in-plane turns of step_deg (the
    perturbation R multiplies the pose from the left, as refine_particles' local search), and shift offsets (S, 2) A
    on a (2 n_shift + 1)^2 grid of spacing shift_a."""
    Rl = ab.local_rotations(step_deg, n_out)
    dpsi = torch.arange(-n_in, n_in + 1, dtype=torch.float32) * step_deg
    Rc = (ab.rotz(dpsi)[:, None] @ Rl[None]).reshape(-1, 3, 3)
    ts = torch.arange(-n_shift, n_shift + 1, dtype=torch.float32) * shift_a
    sx, sy = torch.meshgrid(ts, ts, indexing="xy")
    sg = torch.stack([sx.reshape(-1), sy.reshape(-1)], 1)
    return (Rc.to(dev), sg.to(dev)) if dev is not None else (Rc, sg)


def angle_deg(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    tr = (A * B).sum((-1, -2))
    return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))


def region_deltas(raw: ab.Volume, dm: ab.Volume, regions, pad: int = 2) -> list:
    """Volumes (projection layout) of (raw - dm) x m_r for the soft region masks m_r (real b^3 tensors)."""
    d = raw.real() - dm.real()
    out = []
    for m in regions:
        v = ab.Volume(raw.b, raw.dev, pad=pad, grid_correct=raw.grid_correct)
        v.set_real(d * m)
        out.append(v.projection_layout())
    return out


def band_masks(b: int, k_al: float, edges, dev):
    """Boolean (b, b//2+1) masks of the frequency bands [edges[i], edges[i+1]) (cycles / box; the last band closed at
    k_al), within 1 <= |k| <= k_al."""
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    out = []
    e = list(edges)
    for i in range(len(e) - 1):
        lo, hi = e[i], e[i + 1]
        m = (kr >= max(1.0, lo)) & ((kr < hi) if i < len(e) - 2 else (kr <= min(hi, k_al)))
        out.append(m)
    return out, kr


def shell_noise(view, idx, A, t, ref: ab.Volume, k_al: float, ratio=None, scale=None, batch: int = 256):
    """Per-shell residual power E|x - r a c e P|^2 (per complex coefficient, forward-normalised spectra) of view's
    particles idx at poses (A, t) against ref, within the alignment band; ratio (b, b//2+1) a transfer factor on the
    model (the judged exposure's relative to the reference's), scale (n,) per-particle contrast scales."""
    b, dev, box_a = view.bmax, view.dev, view.box_a
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= k_al)
    bix = torch.nonzero(band.reshape(-1)).squeeze(1)
    fyb = fy[:, None].expand(b, b // 2 + 1)[band]
    fxb = fx[None, :].expand(b, b // 2 + 1)[band]
    shb = torch.round(kr[band]).long()
    hwb = torch.where(fxb == 0, 0.5, 1.0)
    rb = None if ratio is None else ratio.reshape(-1)[bix]
    ph = 2 * math.pi / box_a
    n = int(kr.max()) + 2
    rp = torch.zeros(n, device=dev, dtype=torch.float64)
    rc = torch.zeros(n, device=dev, dtype=torch.float64)
    for p0 in range(0, len(idx), batch):
        s_ = torch.arange(p0, min(len(idx), p0 + batch))
        j = idx[s_]
        x = view._fetch_align(j, dev, b, kmax=k_al).flatten(1)[:, bix]
        c = ctf_2d(view.ctf_p[j].to(dev), view.optics, fy, fx, box_a).flatten(1)[:, bix]
        if rb is not None:
            c = c * rb
        if scale is not None:
            c = c * scale[s_].to(dev)[:, None]
        tt = t[s_].to(dev)
        e = torch.exp(-1j * ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
        P = ref.project(A[s_].to(dev), band)
        r = x - c * e * P
        rp.index_add_(0, shb, (hwb * (r.real ** 2 + r.imag ** 2)).sum(0).double())
        rc.index_add_(0, shb, (hwb * len(s_)).double())
    out = (rp / rc.clamp_min(1e-30)).float()
    out[rc == 0] = 1.0
    return out


def fit_scales(view, idx, A, t, ref: ab.Volume, k_al: float, noise: torch.Tensor, batch: int = 256):
    """Per-particle contrast scale a = Re<x, c e P>_W / |c P|^2_W (noise-weighted) at the given poses."""
    b, dev, box_a = view.bmax, view.dev, view.box_a
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= k_al)
    bix = torch.nonzero(band.reshape(-1)).squeeze(1)
    fyb = fy[:, None].expand(b, b // 2 + 1)[band]
    fxb = fx[None, :].expand(b, b // 2 + 1)[band]
    iv = (torch.where(fxb == 0, 0.5, 1.0) / noise[torch.round(kr[band]).long()])
    ph = 2 * math.pi / box_a
    out = torch.zeros(len(idx))
    for p0 in range(0, len(idx), batch):
        s_ = torch.arange(p0, min(len(idx), p0 + batch))
        j = idx[s_]
        x = view._fetch_align(j, dev, b, kmax=k_al).flatten(1)[:, bix]
        c = ctf_2d(view.ctf_p[j].to(dev), view.optics, fy, fx, box_a).flatten(1)[:, bix]
        tt = t[s_].to(dev)
        e = torch.exp(-1j * ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
        m = c * e * ref.project(A[s_].to(dev), band)
        out[s_] = ((x.conj() * m).real * iv).sum(1).cpu() / ((m.abs() ** 2) * iv).sum(1).clamp_min(1e-30).cpu()
    return out


# --------------------------------------------------------------------------- stage 1: every term on one grid
def shell_gain(view, idx, A, t, ref: ab.Volume, k_al: float, batch: int = 256):
    """Per-shell least-squares gain g(k) = sum Re(x* c e P) / sum |c P|^2 of view's particles idx on ref's
    projections at poses (A, t) (the judged exposure's transfer relative to the reference's units, the reference's
    shrinkage included), on the (b, b//2+1) grid (1 outside the band)."""
    b, dev, box_a = view.bmax, view.dev, view.box_a
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= k_al)
    bix = torch.nonzero(band.reshape(-1)).squeeze(1)
    fyb = fy[:, None].expand(b, b // 2 + 1)[band]
    fxb = fx[None, :].expand(b, b // 2 + 1)[band]
    shb = torch.round(kr[band]).long()
    hwb = torch.where(fxb == 0, 0.5, 1.0)
    ph = 2 * math.pi / box_a
    n = int(kr.max()) + 2
    num = torch.zeros(n, device=dev, dtype=torch.float64)
    den = torch.zeros(n, device=dev, dtype=torch.float64)
    for p0 in range(0, len(idx), batch):
        s_ = torch.arange(p0, min(len(idx), p0 + batch))
        j = idx[s_]
        x = view._fetch_align(j, dev, b, kmax=k_al).flatten(1)[:, bix]
        c = ctf_2d(view.ctf_p[j].to(dev), view.optics, fy, fx, box_a).flatten(1)[:, bix]
        tt = t[s_].to(dev)
        e = torch.exp(-1j * ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
        m = c * e * ref.project(A[s_].to(dev), band)
        num.index_add_(0, shb, (hwb * (x.conj() * m).real).sum(0).double())
        den.index_add_(0, shb, (hwb * (m.real ** 2 + m.imag ** 2)).sum(0).double())
    g = (num / den.clamp_min(1e-30)).float()
    g[den == 0] = 1.0
    return g[torch.round(kr).long().clamp_max(n - 1)], g


def score_candidates(view_s, idx, A_c, t_c, refs: dict, band_ms, Rc, sg, noise_s, judges: dict | None = None,
                     A_true=None, t_true=None, batch: int = 8):
    """For particles idx of exposure view_s at candidates Rc (J) x sg (S) around (A_c, t_c): every term the arms
    need, on the same K = J S candidates (index j S + s), on the host (float32):
      sb (n, nb, K)  LL of view_s against refs["dm"] per band (nats: -|x - c e P|^2 / sigma^2 + const; RefineX's score is
                     their sum at temperature 1, refine_particles' half log-likelihood at 2)
      zb (n, nb, K)  LL_b(raw) - LL_b(dm)
      zr (n, R, K)   LL(P_dm + D_r) - LL(P_dm), refs["regions"][r] = (raw - dm) x m_r (projection-energy terms in)
      <judge> (n, K) for each judges[name] = (view_j, ref key or Volume, ratio (b, bh), noise per shell): the LL of
                     that exposure against the reference with the model multiplied by ratio (its gain)
      ang (n, J), terr (n, S)  candidate errors against A_true / t_true (synthetic).
    refs: Volumes in projection layout (dm, raw, regions list). band_ms: boolean masks of the frequency bands.
    noise_s: per-shell noise power of view_s (forward-normalised spectra)."""
    b, dev, box_a = view_s.bmax, view_s.dev, view_s.box_a
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    ph = 2 * math.pi / box_a
    judges = judges or {}
    nb, R = len(band_ms), len(refs.get("regions") or [])
    J, S = len(Rc), len(sg)
    K = J * S
    n = len(idx)
    out = dict(sb=torch.zeros(n, nb, K), zb=torch.zeros(n, nb, K), zr=torch.zeros(n, R, K))
    for name in judges:
        out[name] = torch.zeros(n, K)
    if A_true is not None:
        out["ang"] = torch.zeros(n, J)
        out["terr"] = torch.zeros(n, S)
    bands = []
    for m in band_ms:
        fl = torch.nonzero(m.reshape(-1)).squeeze(1)
        fyb = fy[:, None].expand(b, b // 2 + 1).reshape(-1)[fl]
        fxb = fx[None, :].expand(b, b // 2 + 1).reshape(-1)[fl]
        shb = torch.round(kr.reshape(-1)[fl]).long()
        E = torch.exp(-1j * ph * (sg[:, 0, None] * fxb[None] + sg[:, 1, None] * fyb[None]))    # (S, F)
        jd = {nm: (None if r_ is None else r_.reshape(-1)[fl], 1.0 / nz[shb]) for nm, (_, _, r_, nz) in judges.items()}
        bands.append(dict(m=m, fl=fl, fyb=fyb, fxb=fxb, hw=torch.where(fxb == 0, 0.5, 1.0), iv=1.0 / noise_s[shb],
                          ET=E.T.contiguous(), jd=jd))
    views_j = {id(v): v for (v, _, _, _) in judges.values()}
    for p0 in range(0, n, batch):
        s_ = torch.arange(p0, min(n, p0 + batch))
        j = idx[s_]
        nb_ = len(s_)
        xs = view_s._fetch_align(j, dev, b).flatten(1)
        xj = {k_: v._fetch_align(j, dev, b).flatten(1) for k_, v in views_j.items()}
        cfull = ctf_2d(view_s.ctf_p[j].to(dev), view_s.optics, fy, fx, box_a).flatten(1)
        Ai = A_c[s_].to(dev)
        Ac = (Rc[None] @ Ai[:, None]).reshape(-1, 3, 3)                      # (nb J, 3, 3)
        tt = t_c[s_].to(dev)
        sb = torch.zeros(nb_, nb, J, S, device=dev)
        zb = torch.zeros_like(sb)
        zr = torch.zeros(nb_, R, J, S, device=dev)
        ll = {nm: torch.zeros(nb_, J, S, device=dev) for nm in judges}
        for bi, B in enumerate(bands):
            fl = B["fl"]
            c = cfull[:, fl]
            e_t = torch.exp(-1j * ph * (B["fxb"] * tt[:, 0, None] + B["fyb"] * tt[:, 1, None]))
            q = B["hw"] * xs[:, fl].conj() * c * e_t * B["iv"]                  # (nb, F)
            qE = q[:, :, None] * B["ET"][None]                                  # (nb, F, S)
            w2 = (B["hw"] * c * c * B["iv"])[..., None]                         # (nb, F, 1)
            proj = {"dm": refs["dm"].project(Ac, B["m"]).reshape(nb_, J, -1),
                    "raw": refs["raw"].project(Ac, B["m"]).reshape(nb_, J, -1)}
            Pd, Pr = proj["dm"], proj["raw"]
            ld = 2 * (Pd @ qE).real - (Pd.real ** 2 + Pd.imag ** 2) @ w2
            lr = 2 * (Pr @ qE).real - (Pr.real ** 2 + Pr.imag ** 2) @ w2
            sb[:, bi] = ld
            zb[:, bi] = lr - ld
            for ri, Vr in enumerate(refs.get("regions") or []):
                D = Vr.project(Ac, B["m"]).reshape(nb_, J, -1)
                zr[:, ri] += 2 * (D @ qE).real - (2 * (Pd.conj() * D).real + D.real ** 2 + D.imag ** 2) @ w2
                del D
            del qE
            for nm, (vj, ref, _, _) in judges.items():
                rj, ivj = B["jd"][nm]
                cj = c if rj is None else c * rj
                qj = B["hw"] * xj[id(vj)][:, fl].conj() * cj * e_t * ivj
                if isinstance(ref, str):
                    Pj = proj[ref]
                else:
                    Pj = ref.project(Ac, B["m"]).reshape(nb_, J, -1)
                ll[nm] += 2 * (Pj @ (qj[:, :, None] * B["ET"][None])).real - \
                    (Pj.real ** 2 + Pj.imag ** 2) @ (B["hw"] * cj * cj * ivj)[..., None]
                del Pj
            del Pd, Pr, proj
        out["sb"][s_] = sb.reshape(nb_, nb, K).cpu()
        out["zb"][s_] = zb.reshape(nb_, nb, K).cpu()
        out["zr"][s_] = zr.reshape(nb_, R, K).cpu()
        for nm in judges:
            out[nm][s_] = ll[nm].reshape(nb_, K).cpu()
        if A_true is not None:
            At = A_true[j.cpu()].to(dev)
            out["ang"][s_] = angle_deg(Ac.reshape(nb_, J, 3, 3), At[:, None]).cpu()
            out["terr"][s_] = ((tt[:, None] + sg[None]) - t_true[j.cpu()].to(dev)[:, None]).norm(dim=-1).cpu()
    return out


# --------------------------------------------------------------------------- stage 1: arms, fit, evaluation
ARMS = ("refx_T1", "refx_T2", "temp", "chan", "chan_T1", "bandtemp", "bandchan", "raw_T1", "raw_temp")


def _score(arm: str, sb, zb, zr, theta: dict):
    """The arm's log q (unnormalised; (n, K)) from the terms (GPU tensors) and its parameters."""
    s_dm = sb.sum(1)
    if arm == "refx_T1":
        return s_dm
    if arm == "refx_T2":
        return 0.5 * s_dm
    if arm == "temp":
        return theta["beta"] * s_dm
    if arm in ("chan", "chan_T1"):
        z = torch.cat([zb, zr], 1)
        s = s_dm + (theta["phi"][None, :, None] * z).sum(1)
        return s if arm == "chan_T1" else theta["beta"] * s
    if arm == "bandtemp":
        return (theta["beta_b"][None, :, None] * sb).sum(1)
    if arm == "bandchan":
        z = torch.cat([zb, zr], 1)
        return (theta["beta_b"][None, :, None] * sb).sum(1) + (theta["phi"][None, :, None] * z).sum(1)
    if arm == "raw_T1":
        return s_dm + zb.sum(1)
    if arm == "raw_temp":
        return theta["beta"] * (s_dm + zb.sum(1))
    raise ValueError(arm)


def _params(arm: str, u: torch.Tensor, nb: int, nc: int, bound: float):
    """Parameters of an arm from its free vector u: beta = exp(u0), phi = bound tanh(u_c), band betas exp(u_b)."""
    th = {}
    if arm in ("temp", "raw_temp"):
        th["beta"] = torch.exp(u[0])
    elif arm == "chan":
        th["beta"] = torch.exp(u[0])
        th["phi"] = bound * torch.tanh(u[1:1 + nc])
    elif arm == "chan_T1":
        th["phi"] = bound * torch.tanh(u[:nc])
    elif arm == "bandtemp":
        th["beta_b"] = torch.exp(u[:nb])
    elif arm == "bandchan":
        th["beta_b"] = torch.exp(u[:nb])
        th["phi"] = bound * torch.tanh(u[nb:nb + nc])
    return th


def _n_free(arm: str, nb: int, nc: int) -> int:
    return dict(temp=1, raw_temp=1, chan=1 + nc, chan_T1=nc, bandtemp=nb, bandchan=nb + nc).get(arm, 0)


def predictive(arm: str, T: dict, sel, theta: dict, judge: str = "llj", dev=None, chunk: int = 512):
    """Per particle (sel) log sum_theta q(theta) p(y^B | theta) (nats) and the posterior summaries: argmax index,
    posterior-expected angle and shift errors (if the terms carry them), the largest posterior."""
    out = dict(pll=[], amax=[], e_ang=[], e_terr=[], pmax=[], lq_true=[])
    for p0 in range(0, len(sel), chunk):
        s_ = sel[p0:p0 + chunk]
        sb, zb, zr = (T[k][s_].to(dev) for k in ("sb", "zb", "zr"))
        lq = _score(arm, sb, zb, zr, theta)
        lq = lq - torch.logsumexp(lq, 1, keepdim=True)
        ll = T[judge][s_].to(dev)
        out["pll"].append(torch.logsumexp(lq + ll, 1).cpu())
        out["amax"].append(lq.argmax(1).cpu())
        q = lq.exp()
        out["pmax"].append(q.max(1).values.cpu())
        if "ang" in T:
            J, S = T["ang"].shape[1], T["terr"].shape[1]
            qj = q.reshape(len(s_), J, S)
            ang, terr = T["ang"][s_].to(dev), T["terr"][s_].to(dev)
            out["e_ang"].append((qj.sum(2) * ang).sum(1).cpu())
            out["e_terr"].append((qj.sum(1) * terr).sum(1).cpu())
            # the log score of the posterior at the candidate nearest the true pose (nearest rotation, nearest shift)
            kt = ang.argmin(1) * S + terr.argmin(1)
            out["lq_true"].append(lq.gather(1, kt[:, None])[:, 0].cpu())
        del sb, zb, zr, lq, ll, q
    return {k: torch.cat(v) for k, v in out.items() if v}


def top_candidates(arm: str, T: dict, sel, theta: dict, m: int, dev=None, chunk: int = 512):
    """The arm's m most probable candidates per particle (indices, renormalised weights), the argmax first."""
    ks, ws = [], []
    for p0 in range(0, len(sel), chunk):
        s_ = sel[p0:p0 + chunk]
        sb, zb, zr = (T[k][s_].to(dev) for k in ("sb", "zb", "zr"))
        lq = _score(arm, sb, zb, zr, theta)
        v, k = torch.topk(lq, m, dim=1)
        ws.append(torch.softmax(v, 1).cpu())
        ks.append(k.cpu())
    return torch.cat(ws), torch.cat(ks)


def fit_arm(arm: str, T: dict, sel, lam: float = 0.01, bound: float = 3.0, judge: str = "llj", dev=None,
            iters: int = 60):
    """Parameters minimising -sum_i log sum q p(y^B) + lam n_fit |phi|^2 over particles sel (L-BFGS); returns
    (theta as floats, final mean loss per particle)."""
    nb, R = T["sb"].shape[1], T["zr"].shape[1]
    nc = nb + R
    nf = _n_free(arm, nb, nc)
    if nf == 0:
        return {}, None
    sb, zb, zr, ll = (T[k][sel].to(dev) for k in ("sb", "zb", "zr", judge))
    u = torch.zeros(nf, device=dev, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([u], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-9,
                            tolerance_change=1e-12)
    n = len(sel)

    def objective():
        th = {k: v.float() for k, v in _params(arm, u, nb, nc, bound).items()}
        lq = _score(arm, sb, zb, zr, th)
        lq = lq - torch.logsumexp(lq, 1, keepdim=True)
        loss = -torch.logsumexp(lq + ll, 1).double().sum()
        if "phi" in th:
            loss = loss + lam * n * (th["phi"].double() ** 2).sum()
        return loss

    def closure():
        opt.zero_grad()
        loss = objective()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        th = _params(arm, u, nb, nc, bound)
        loss = float(objective()) / n
    del sb, zb, zr, ll
    return {k: (v.detach().cpu().tolist() if v.dim() else float(v)) for k, v in th.items()}, loss


def theta_tensors(theta: dict, dev):
    return {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in theta.items()}


# --------------------------------------------------------------------------- stage 2: posterior-averaged operator
class DataTerm:
    """One exposure's particles in the stage-2 least squares: spectra x (n, F) on the frequencies `keep`, the model
    g c e(t0) P(R) x per candidate rotation R_ik (n, M, 3, 3) with shift weights Q_iks (n, M, S) on the shifts' phase
    ramps e_s (S, F): complex per-frequency candidate weights E_ik(f) = sum_s q_iks e_s(f) (made per batch on the GPU:
    for all particles at once they are tens of GB) and rotation weights w_ik = sum_s q_iks.
      mode "pa":   || y_i - sum_k E_ik M_ik x ||^2_W          (the posterior-averaged operator Pbar)
      mode "soft": sum_ks q_iks || y_i - e_s M_ik x ||^2_W  (soft insertion: the expected loss; quadratic term
                   sum_k w_ik ||M_ik x||^2_W)
    Both have the linear term 2 Re <y, sum_k E_ik M_ik x>_W; hard poses are M = 1, E = e_shift. W = 2 hw / sigma2."""

    def __init__(self, view, idx, A_k, Q_k, e_s, gain, noise, keep, mode: str, t0=None):
        self.view, self.idx, self.A_k, self.Q_k, self.e_s = view, idx, A_k, Q_k, e_s
        self.gain, self.noise, self.keep, self.mode = gain, noise, keep, mode
        self.t0 = t0
        self._e = {}

    def weights(self, s_, dev):
        """E (nb, M, F) and w (nb, M) of the batch s_."""
        if dev not in self._e:
            self._e[dev] = self.e_s.to(dev)
        Q = self.Q_k[s_].to(dev)
        return torch.einsum("nms,sf->nmf", Q.to(torch.complex64), self._e[dev]), Q.sum(2)


class LSQReconstruction:
    """x = argmin sum_terms Q_term(x) - 2 L_term(x) + sum_k |X_k|^2 / tau2_k (X = rfftn(x, forward), full-grid sums), by
    conjugate gradients on the real map; the adjoints by autograd through Volume.project's torch path on a spectrum made
    differentiably from x (set_real's transform, grid-corrected as set_real(grid_correct=True))."""

    def __init__(self, b: int, box_a: float, dev, tau2: torch.Tensor, batch: int = 64):
        self.b, self.box_a, self.dev, self.batch = b, box_a, dev, batch
        self.vol = ab.Volume(b, dev, pad=2, grid_correct=True)
        self.G = self.vol.G
        k = self.vol._kernel()
        self.K3 = k[:, None, None] * k[None, :, None] * k[None, None, :]
        n = b
        kz = torch.fft.fftfreq(n, d=1.0 / n, device=dev)
        kx = torch.fft.rfftfreq(n, d=1.0 / n, device=dev)
        s3 = torch.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2)
        sh = torch.round(s3).long().clamp_max(len(tau2) - 1)
        w3 = torch.where(kx == 0, 1.0, 2.0)[None, None, :] * torch.ones_like(s3)
        self.prior_w = w3 / tau2.to(dev)[sh].clamp_min(1e-30)
        self.fy, self.fx = freqs(b, dev)
        self.ph = 2 * math.pi / box_a

    def spectrum(self, x: torch.Tensor) -> torch.Tensor:
        b, G = self.b, self.G
        pos = (torch.arange(b, device=self.dev) - b // 2) % G
        big = torch.zeros((G, G, G), device=self.dev, dtype=x.dtype)
        big = big.index_put((pos[:, None, None], pos[None, :, None], pos[None, None, :]), x / self.K3)
        F_ = torch.fft.fftshift(torch.fft.fftn(big, norm="forward")) * (b * self.vol.pad ** 3)
        return torch.stack([F_.real, F_.imag])

    def _model(self, term: DataTerm, s_, ft):
        """M_ik (nb, M, F) on term.keep and the data (nb, F)."""
        v = self.vol
        v.ft = ft
        j = term.idx[s_]
        nb = len(s_)
        M = term.A_k.shape[1]
        fl = torch.nonzero(term.keep.reshape(-1)).squeeze(1)
        P = v.project(term.A_k[s_].to(self.dev).reshape(-1, 3, 3), term.keep).reshape(nb, M, -1)
        c = ctf_2d(term.view.ctf_p[j].to(self.dev), term.view.optics, self.fy, self.fx, self.box_a).flatten(1)[:, fl]
        g = term.gain.reshape(-1)[fl]
        fyb = self.fy[:, None].expand(self.b, self.b // 2 + 1).reshape(-1)[fl]
        fxb = self.fx[None, :].expand(self.b, self.b // 2 + 1).reshape(-1)[fl]
        e0 = 1.0
        if term.t0 is not None:
            tt = term.t0[s_].to(self.dev)
            e0 = torch.exp(-1j * self.ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
        Mik = P * (g * c * e0)[:, None]
        y = term.view._fetch_align(j, self.dev, self.b).flatten(1)[:, fl]     # as scored (noise measured on these)
        kr = torch.sqrt(fyb ** 2 + fxb ** 2)
        W = torch.where(fxb == 0, 1.0, 2.0) / term.noise[torch.round(kr).long()]
        return Mik, y, W

    def _sum(self, terms, ft, what: str):
        """sum over terms of Q (what = "Q") or L ("L") at spectrum ft (a scalar, differentiable in ft)."""
        tot = 0.0
        for term in terms:
            for p0 in range(0, len(term.idx), self.batch):
                s_ = torch.arange(p0, min(len(term.idx), p0 + self.batch))
                Mik, y, W = self._model(term, s_, ft)
                E, w = term.weights(s_, self.dev)
                if what == "L" or term.mode == "pa":
                    m = (E * Mik).sum(1)
                if what == "L":
                    val = (W * (y.conj() * m).real).sum()
                elif term.mode == "pa":
                    val = (W * (m.real ** 2 + m.imag ** 2)).sum()
                else:
                    val = (w[..., None] * W * (Mik.real ** 2 + Mik.imag ** 2)).sum()
                val.backward()
                tot += float(val.detach())
                del Mik, y, W, E
        return tot

    def _grad(self, terms, x, what: str):
        """d/dx of sum Q (or L): through the spectrum by one vector-Jacobian product."""
        xr = x.detach().requires_grad_(True)
        ft = self.spectrum(xr)
        leaf = ft.detach().requires_grad_(True)
        self._sum(terms, leaf, what)
        g, = torch.autograd.grad(ft, xr, grad_outputs=leaf.grad)
        return g

    def prior_grad(self, x):
        X = torch.fft.rfftn(x, norm="forward")
        xr = x.detach().requires_grad_(True)
        Xr = torch.fft.rfftn(xr, norm="forward")
        R = (self.prior_w * (Xr.real ** 2 + Xr.imag ** 2)).sum()
        g, = torch.autograd.grad(R, xr)
        del X
        return g

    def _shell3(self):
        b = self.b
        kz = torch.fft.fftfreq(b, d=1.0 / b, device=self.dev)
        kx = torch.fft.rfftfreq(b, d=1.0 / b, device=self.dev)
        return torch.round(torch.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2)).long()

    def preconditioner(self, H, probes: int = 2, seed: int = 0):
        """A Fourier-diagonal preconditioner: per shell s the Rayleigh quotient sum_s Re(conj Z (H z)^) / sum_s |Z|^2 of
        random real probes z (H is close to diagonal in Fourier space; the off-diagonal terms average out over a
        shell). Returns v -> irfftn(rfftn(v) / d(s)) (symmetric positive definite)."""
        b, dev = self.b, self.dev
        sh = self._shell3()
        ns = int(sh.max()) + 1
        num = torch.zeros(ns, device=dev, dtype=torch.float64)
        den = torch.zeros(ns, device=dev, dtype=torch.float64)
        g = gpu.generator(seed)                    # (on the CPU: the same probes on every GPU model)
        for _ in range(probes):
            z = gpu.randn((b, b, b), g, dev)
            Z = torch.fft.rfftn(z)
            HZ = torch.fft.rfftn(H(z))
            num.index_add_(0, sh.reshape(-1), (Z.conj() * HZ).real.reshape(-1).double())
            den.index_add_(0, sh.reshape(-1), (Z.abs() ** 2).reshape(-1).double())
        d = (num / den.clamp_min(1e-30)).float()
        d = torch.where(d > 0, d, d[d > 0].min())
        dg = d[sh]

        def apply(v):
            return torch.fft.irfftn(torch.fft.rfftn(v) / dg, s=(b, b, b))
        return apply, d

    def solve(self, terms, iters: int = 80, x0=None, log=None, tol: float = 1e-4, precondition: bool = True):
        """Preconditioned CG on (H_data + H_prior) x = rhs, H v = 1/2 d/dv [Q(v) + R(v)], rhs = d/dv L. Returns x and
        the history of relative residuals ||r|| / ||rhs||."""
        b = self.b
        rhs = self._grad(terms, torch.zeros((b, b, b), device=self.dev), "L")

        def H(v):
            return 0.5 * (self._grad(terms, v, "Q") + self.prior_grad(v))
        Minv = self.preconditioner(H)[0] if precondition else (lambda v: v)
        x = torch.zeros_like(rhs) if x0 is None else x0.clone()
        r = rhs - H(x) if x0 is not None else rhs.clone()
        z = Minv(r)
        p = z.clone()
        rz = float((r.double() * z.double()).sum())
        r0 = float(rhs.double().norm())
        hist = []
        for it in range(iters):
            Hp = H(p)
            alpha = rz / float((p.double() * Hp.double()).sum())
            x = x + alpha * p
            r = r - alpha * Hp
            hist.append(float(r.double().norm()) / r0)
            if log and (it % 10 == 9 or it == iters - 1):
                log(f"    CG {it + 1}: relative residual {hist[-1]:.2e}")
            if hist[-1] < tol:
                break
            z = Minv(r)
            rz_new = float((r.double() * z.double()).sum())
            p = z + (rz_new / rz) * p
            rz = rz_new
        return x.detach(), hist

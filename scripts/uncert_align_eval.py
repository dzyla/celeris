# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refinement loop for the uncertainty-aware alignment study: every
arm runs the same local refinement - the reference preparation, local grid, shift grid, noise model, reconstruction
and FSC of abinitio.refine_particles' uniform path - and differs only in how a pose is scored (H1, celeris/
uncertalign.py predictive_scores) and which reference a particle is scored against (H2: its half's reference without
its group's own images), with or without density-modified references (denmod.reference_prior, Refine3D ref_denmod).

    python scripts/uncert_align_eval.py run SIM_DIR --out OUT.jsonl --arm base --arm h1:h1=noise --arm h2:groups=8 \
        [--n-train 20000] [--iters 10] [--seed 0]
    python scripts/uncert_align_eval.py truth SIM_DIR            # halves at the true poses: the data's resolution
    python scripts/uncert_align_eval.py selfbias SIM_DIR --groups 8 [--denmod]   # H2's bias at fixed references

    python scripts/uncert_align_eval.py real PROJECT --job N --groups 8 [--denmod]   # the same at a refinement's poses
    python scripts/uncert_align_eval.py realrun PROJECT --job N --model docked.cif --arm base:start_err=1.5,seed=0 ...

An arm: label:key=value,... with h1 (off | noise | full), groups (0: off; K groups per half for H2), group_shift (1:
the control - each group scored without the next group of its half), denmod (0 / 1), start_err (deg of the start
poses' error), seed. run / truth / selfbias take a simulated set: the truth (poses, maps) comes from
scripts/uncert_align_sim.py's truth.npz / maps.npz; real / realrun take a project's refinement job and score against
its own poses and a docked model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celeris import abinitio as ab, gpu  # noqa: E402
from celeris import uncertalign as ua  # noqa: E402
from celeris.engine import ctf_2d, freqs, has_bfactor  # noqa: E402
from celeris.maputil import resolution_from_fsc  # noqa: E402
from celeris.validation import align_shell  # noqa: E402

STEPS = [2.0, 2.0, 1.5, 1.5, 1.0, 1.0, 0.75, 0.75, 0.5, 0.5, 0.5, 0.5]


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- data
def load(sim, n_use: int, work: str, diameter: float = 110.0):
    from celeris.session import Session
    s = Session(work, log=lambda *a: None)
    s.load(os.path.join(sim, "particles.star"), diameter=diameter, max_res=2 * json.load(
        open(os.path.join(sim, "info.json")))["apix"], gpus="0", image_mask_a=-1.0, nyquist_margin=1.0)
    clf = s.clf
    clf._wait_loaded(clf.N)
    clf.flip, clf._polarity_done = False, True
    tr = dict(np.load(os.path.join(sim, "truth.npz")))
    mp = dict(np.load(os.path.join(sim, "maps.npz")))
    return s, clf, tr, mp


def start_poses(tr, idx, err_deg: float, shift_err: float, seed: int):
    """The true poses moved by a random rotation of |N(0, err_deg)| about a random axis and shifts by N(0, shift_err)."""
    g = torch.Generator().manual_seed(1000 + seed)
    A = torch.as_tensor(tr["A"][idx]).float()
    n = len(idx)
    ax = torch.randn(n, 3, generator=g)
    ax = ax / ax.norm(dim=1, keepdim=True)
    ang = torch.deg2rad(torch.randn(n, generator=g).abs() * err_deg)
    K = torch.zeros(n, 3, 3)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    K = K - K.transpose(1, 2)
    R = torch.eye(3)[None] + torch.sin(ang)[:, None, None] * K + (1 - torch.cos(ang))[:, None, None] * K @ K
    t = torch.as_tensor(tr["t"][idx]).float() + torch.randn(n, 2, generator=g) * shift_err
    return R @ A, t


def envelope_mask(mp, dev, lowpass_a=12.0, thr=0.08, soft_px=3):
    """A soft solvent mask from the true map (the same for every arm): low-passed, thresholded at thr x its max,
    dilated by soft_px with a cosine edge."""
    v = torch.as_tensor(mp["truth"], device=dev)
    apix = float(mp["apix"])
    n = v.shape[0]
    k = torch.fft.fftfreq(n, d=apix, device=dev)
    kx = torch.fft.rfftfreq(n, d=apix, device=dev)
    s2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kx[None, None, :] ** 2
    lp = torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-s2 * lowpass_a ** 2), s=v.shape)
    m = (lp > thr * lp.max()).float()
    from scipy import ndimage
    d = ndimage.distance_transform_edt(1 - m.cpu().numpy())
    soft = np.where(d <= 1, 1.0, np.where(d <= 1 + soft_px, 0.5 * (1 + np.cos(np.pi * (d - 1) / soft_px)), 0.0))
    return torch.as_tensor(soft, dtype=torch.float32, device=dev)


# --------------------------------------------------------------------------- one refinement
class Loop:
    def __init__(self, clf, idx, half, A, t, start_map, mask, arm: dict, n_iter: int, res_start: float = 15.0):
        self.clf, self.idx = clf, idx
        self.dev = clf.dev
        self.b, self.box_a = clf.bmax, clf.box_a
        self.n = len(idx)
        self.half = half.long().cpu()
        self.A, self.t = A.clone().to(self.dev), t.clone().to(self.dev)
        self.mask = mask
        self.arm = arm
        self.n_iter = n_iter
        self.h1 = arm.get("h1", "off")
        self.K = int(arm.get("groups", 0))
        self.group_shift = int(arm.get("group_shift", 0))
        self.dm = bool(int(arm.get("denmod", 0)))
        self.pad = int(arm.get("pad", 2))
        sym = str(arm.get("sym", "C1")).upper()
        self.ops = None if sym == "C1" else ab.symmetry_ops(sym)
        self.gc = True
        self.res = res_start
        self.fsc = None
        self.sigma2 = None
        self.start = start_map
        g = torch.Generator().manual_seed(77)
        # groups (H2): within each half, a random split into K groups
        self.group = torch.zeros(self.n, dtype=torch.long)
        if self.K:
            for h in (0, 1):
                sel = torch.nonzero(self.half == h).squeeze(1)
                self.group[sel] = torch.randperm(len(sel), generator=g) % self.K
        self.fy, self.fx = freqs(self.b, self.dev)
        self.kr = torch.sqrt(self.fy[:, None] ** 2 + self.fx[None, :] ** 2)
        self.ph = 2 * math.pi / self.box_a
        self.history = []
        self.hook = None
        if self.dm:
            from celeris.denmod import reference_prior
            self.hook = reference_prior(log=lambda *a: None)

    # ---- references
    def _ref(self, v_ft: ab.Volume, w, k_al):
        r = ab.Volume(self.b, self.dev, pad=self.pad, ft=v_ft.ft.clone(), pre=v_ft.pre, grid_correct=self.gc)
        if w is not None:
            r.filter_shells(torch.sqrt((2 * w / (1 + w)).clamp(0, 1).nan_to_num(0)))
        ab.lowpass(r, self.box_a / k_al, self.box_a)
        ab._real_space_constraints(r, self.mask, positive=False, center=False)
        return r.projection_layout()

    def _refs_from(self, solved, k_al, it):
        """The two half references (and the per-shell weights they used) from two solved Volumes; with denmod, the
        density-modified maps (the hook sees both halves' maps for per-shell statistics only)."""
        w = [self.fsc, self.fsc]
        src = solved
        if self.hook is not None and self.fsc is not None:
            maps = [v.real() for v in solved]
            ctx = dict(mask=self.mask, fsc=self.fsc, res=self.res, apix=self.box_a / self.b, box_a=self.box_a,
                       k_al=k_al, stage="half", diameter_a=float(self.clf.p.diameter_a))   # (the one-half estimator's
            #                                                       fixed geometry: without it each half is left as it is)
            if isinstance(it, tuple):       # (a leave-one-group-out reference: (iteration, half, group) - the hook
                it, ctx["round"] = it[0], 1000 * (1 + int(it[1])) + int(it[2])   # takes the iteration, the rest seeds)
            out, wts, _ = ab._apply_ref_prior(self.hook, maps, it, ctx)
            src = []
            for h in (0, 1):
                v = ab.Volume(self.b, self.dev, pad=self.pad, grid_correct=self.gc)
                v.set_real(out[h])
                src.append(v)
                if wts[h] is not None:
                    w[h] = torch.as_tensor(wts[h], dtype=torch.float32, device=self.dev)
        return [self._ref(src[h], w[h], k_al) for h in (0, 1)], w

    # ---- search
    def search(self, refs_for, U_for, k_al, step, it, record=None):
        """Local search of every particle; refs_for(h, g) / U_for(h, g) give the reference / its variance Volume
        (None) a particle of half h, group g is scored against."""
        b, dev = self.b, self.dev
        band = (self.kr >= 1) & (self.kr <= k_al)
        bix = torch.nonzero(band.reshape(-1)).squeeze(1)
        fyb = self.fy[:, None].expand(b, b // 2 + 1)[band]
        fxb = self.fx[None, :].expand(b, b // 2 + 1)[band]
        shb = torch.round(self.kr[band]).long()
        hwb = torch.where(fxb == 0, 0.5, 1.0)
        Rl = ab.local_rotations(step, 1).to(dev)
        dpsi = torch.arange(-1, 2, dtype=torch.float32) * step
        Rc = (ab.rotz(dpsi).to(dev)[:, None] @ Rl[None]).reshape(-1, 3, 3)
        J = len(Rc)
        ts = torch.tensor([-1.0, 0.0, 1.0], device=dev) * (self.box_a / b) * max(ab.LOCAL_SHIFT_MIN_PX, step / 3)
        sx, sy = torch.meshgrid(ts, ts, indexing="xy")
        sg = torch.stack([sx.reshape(-1), sy.reshape(-1)], 1)
        E = torch.exp(-1j * self.ph * (sg[:, 0, None] * fxb[None] + sg[:, 1, None] * fyb[None]))
        sig = torch.ones(int(self.kr.max()) + 2, device=dev) if self.sigma2 is None else self.sigma2
        s2b = sig[shb]
        nsh = len(sig)
        rp = torch.zeros(nsh, device=dev)
        rc = torch.zeros(nsh, device=dev)
        moved = 0
        rs = torch.zeros(nsh, device=dev)
        h1_changed = 0
        newA, newt = self.A.clone(), self.t.clone()
        bt = 256
        for h in (0, 1):
            for g in range(max(1, self.K)):
                sel = torch.nonzero((self.half == h) & ((self.group == g) if self.K else True)).squeeze(1)
                if not len(sel):
                    continue
                ref, U = refs_for(h, g), U_for(h, g)
                for p0 in range(0, len(sel), bt):
                    s_ = sel[p0:p0 + bt]
                    j = self.idx[s_]
                    nb = len(s_)
                    x = self.clf._fetch_align(j, dev, b, kmax=k_al).flatten(1)[:, bix]
                    ctf = ctf_2d(self.clf.ctf_p[j].to(dev), self.clf.optics, self.fy, self.fx, self.box_a,
                                 bfactor=has_bfactor(self.clf.ctf_p)).flatten(1)[:, bix]
                    Ai = self.A[s_.to(dev)]
                    Ac = Rc[None] @ Ai[:, None]                                       # (nb, J, 3, 3)
                    tt = self.t[s_.to(dev)]
                    e_t = torch.exp(-1j * self.ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
                    P = ref.project(Ac.reshape(-1, 3, 3), band).reshape(nb, J, -1)
                    Uq = None if U is None else ua.project_u(U, Ac.reshape(-1, 3, 3), band).reshape(nb, J, -1)
                    ll = ua.predictive_scores(P, Uq, x, ctf, e_t, E, s2b, hwb)
                    best = ll.reshape(nb, -1).argmax(1)
                    jb, sb = best // len(sg), best % len(sg)
                    ar = torch.arange(nb, device=dev)
                    newA[s_.to(dev)] = Ac[ar, jb]
                    newt[s_.to(dev)] = tt + sg[sb]
                    moved += int(((jb != J // 2) | (sb != 4)).sum())
                    # residual noise at the best pose (the next iteration's sigma2, refine_particles' residual model)
                    Pb = P[ar, jb]
                    eb = e_t * E[sb]
                    res = x - ctf * eb * Pb
                    w2 = hwb * (res.real ** 2 + res.imag ** 2)
                    rp.index_add_(0, shb, w2.sum(0))
                    rc.index_add_(0, shb, hwb * nb)
                    if Uq is not None:     # H1 diagnostics: r = c^2 U / sigma2 at the best pose; argmax vs l0
                        r_ = (ctf * ctf) * Uq[ar, jb] / s2b
                        rs.index_add_(0, shb, (hwb * r_).sum(0))
                        l0 = ua.predictive_scores(P, None, x, ctf, e_t, E, s2b, hwb).reshape(nb, -1).argmax(1)
                        h1_changed += int((l0 != best).sum())
                    if record is not None:
                        record(h, g, s_, ll, Ac, tt, sg, P, x, ctf, e_t, E, s2b, hwb, band)
                    del P, Uq, ll, x, ctf
        self.A, self.t = newA, newt
        sig_new = sig.clone()
        ok = rc > 0
        sig_new[ok] = rp[ok] / rc[ok]
        self.sigma2 = sig_new
        self.diag = {}
        if h1_changed or float(rs.sum()) > 0:
            rr = (rs / rc.clamp_min(1e-9)).cpu()
            kk = [int(round(f * float(k_al))) for f in (0.25, 0.5, 0.75, 1.0)]
            self.diag = dict(h1_changed=round(h1_changed / self.n, 4),
                             r_at=[round(float(rr[min(k_, len(rr) - 1)]), 5) for k_ in kk])
            self.r_shell = rr[:int(k_al) + 1]
        return moved / self.n

    # ---- reconstruction
    def backproject(self, final: bool = False):
        b, dev = self.b, self.dev
        kmax = (b / 2 - 1) if final else min(b / 2 - 1, 1.3 * self.box_a / self.res + 6)
        G = max(1, self.K)
        vols = [[ab.Volume(b, dev, pad=self.pad, grid_correct=self.gc, spectrum=False) for _ in range(G)] for _ in (0, 1)]
        for v in (x for vh in vols for x in vh):
            v.clear()
        bt = 512
        for p0 in range(0, self.n, bt):
            s_ = torch.arange(p0, min(self.n, p0 + bt))
            j = self.idx[s_]
            x = self.clf._fetch(j, dev, b, kmax=kmax)
            ctf = ctf_2d(self.clf.ctf_p[j].to(dev), self.clf.optics, self.fy, self.fx, self.box_a,
                         bfactor=has_bfactor(self.clf.ctf_p))
            tt = self.t[s_.to(dev)]
            xs = x * torch.exp(1j * self.ph * (self.fx[None, None, :] * tt[:, 0, None, None]
                                               + self.fy[None, :, None] * tt[:, 1, None, None]))
            hh = self.half[s_]
            gg = self.group[s_]
            for h in (0, 1):
                for g in range(G):
                    m = (hh == h) & ((gg == g) if self.K else True)
                    if m.any():
                        md = m.to(dev)
                        vols[h][g].insert((xs * ctf)[md], (ctf * ctf)[md], self.A[s_.to(dev)][md], kmax=kmax)
        if self.ops is not None:     # symmetry: each accumulator resampled once (linear: group-out stays exact)
            for v in (x for vh in vols for x in vh):
                v.symmetrize(self.ops)
        halves = []
        for h in (0, 1):
            if G == 1:
                hv = vols[h][0]
            else:
                hv = ab.Volume(b, dev, pad=self.pad, grid_correct=self.gc, spectrum=False)
                hv._acc()
                for v in vols[h]:
                    v._finish()
                    hv.acc += v.acc
                hv._open = False
            halves.append(hv)
        return halves, vols

    def solve(self, halves):
        for v in halves:
            ab._regularise_solve(v, 0.02)

    def measure(self, halves):
        r1, r2 = halves[0].real(), halves[1].real()
        f = ab.corrected_masked_fsc(r1, r2, self.mask)
        self.fsc = torch.as_tensor(f, dtype=torch.float32, device=self.dev)
        self.res = max(resolution_from_fsc(self.fsc, self.box_a, rule="first_below"), 2.2 * self.box_a / self.b)
        return r1, r2

    def references(self, halves, groups, k_al, it):
        """refs_for / U_for closures for the search of this iteration."""
        refs, w = self._refs_from(halves, k_al, it)
        U = None
        if self.h1 != "off":
            raw = []
            for v in halves:
                rv = ab.Volume(self.b, self.dev, pad=self.pad, ft=v.ft.clone(), pre=v.pre, grid_correct=self.gc)
                ab._real_space_constraints(rv, self.mask, positive=False, center=False)
                raw.append(rv)
            wq = [torch.sqrt((2 * w_ / (1 + w_)).clamp(0, 1).nan_to_num(0)) for w_ in w]
            ru = ua.RefUncertainty.build(halves, raw, wq[0], mode=self.h1)
            if self.dm:     # the modified reference's own weight (half 2's) for its U
                ru2 = ua.RefUncertainty.build(halves, raw, wq[1], mode=self.h1)
                U = [ru.vols[0], ru2.vols[1]]
            else:
                U = ru.vols
            self.u_stats = {k: v.cpu() for k, v in ru.stats.items()}
            del raw
        if not self.K:
            return (lambda h, g: refs[h]), (lambda h, g: None if U is None else U[h])
        cache = {}

        def refs_for(h, g):
            if (h, g) not in cache:
                cache.clear()
                # control (group_shift > 0): a reference without ANOTHER group of the same size - the same loss of
                # data as H2, the particle's own image kept
                vo = ua.group_out(halves[h], groups[h][(g + self.group_shift) % self.K])
                pair = [vo, halves[1 - h]] if h == 0 else [halves[1 - h], vo]
                rr, _ = self._refs_from(pair, k_al, (it, h, g))
                cache[(h, g)] = rr[h]
                del vo
            return cache[(h, g)]
        return refs_for, (lambda h, g: None if U is None else U[h])

    def run(self, A_true=None):
        t0 = time.perf_counter()
        gpu.reset_peak_memory_stats(self.dev)
        steps = getattr(self, "steps", None) or STEPS
        halves = groups = refs0 = st = None
        if self.start is None:      # references from the start poses' own half reconstructions (real data)
            halves, groups = self.backproject(final=False)
            self.solve(halves)
            self.measure(halves)
            log(f"    start poses: FSC resolution {self.res:.3f} A")
        else:
            sv = ab.Volume(self.b, self.dev, pad=self.pad, grid_correct=self.gc)
            sv.set_real(self.start)
            st = [sv, sv]
            refs0 = [self._ref(sv, None, align_shell(self.box_a, self.res, self.b)) for _ in (0, 1)]
        for it in range(self.n_iter):
            ti = time.perf_counter()
            k_al = align_shell(self.box_a, self.res, self.b)
            step = steps[min(it, len(steps) - 1)]
            if it == 0 and refs0 is not None:
                rf, uf = (lambda h, g: refs0[h]), (lambda h, g: None)
            else:
                rf, uf = self.references(halves, groups, k_al, it)
            moved = self.search(rf, uf, k_al, step, it)
            del rf, uf
            final = it == self.n_iter - 1
            halves, groups = self.backproject(final=final)
            self.solve(halves)
            r1, r2 = self.measure(halves)
            rec = dict(it=it + 1, step=step, k_al=round(float(k_al), 1), res=round(self.res, 3), moved=round(moved, 3),
                       seconds=round(time.perf_counter() - ti, 1), **getattr(self, "diag", {}))
            if A_true is not None:
                e = ua.angle_deg(self.A.cpu(), A_true)
                rec["err_med"] = round(float(e.median()), 3)
                rec["err_mean"] = round(float(e.mean()), 3)
            self.history.append(rec)
            log("   ", json.dumps(rec))
        self.seconds = time.perf_counter() - t0
        self.peak_gb = gpu.max_memory_allocated(self.dev) / 2 ** 30
        self.maps = (r1, r2)
        self.halves = halves
        del st
        return self


# --------------------------------------------------------------------------- metrics
def fsc_bands(a, b_, mask, box_a, bands):
    f = ab.corrected_masked_fsc(a, b_, mask) if mask is not None else ab.fsc_maps(a, b_)
    f = torch.as_tensor(f).float().cpu().numpy()
    out = {}
    for lo, hi in bands:
        k0, k1 = int(math.ceil(box_a / lo)), int(math.floor(box_a / hi))
        out[f"{lo:g}-{hi:g}"] = round(float(np.mean(f[k0:k1 + 1])), 4)
    return out, f


def region_corr(m, truth, region, box_a, lo_a, hi_a):
    """Correlation of map m with the truth inside region (soft mask), both band-passed lo_a..hi_a."""
    def bp(v):
        n = v.shape[0]
        apix = box_a / n
        k = torch.fft.fftfreq(n, d=apix, device=v.device)
        kx = torch.fft.rfftfreq(n, d=apix, device=v.device)
        s = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kx[None, None, :] ** 2)
        w = ((s >= 1 / lo_a) & (s <= 1 / hi_a)).float()
        return torch.fft.irfftn(torch.fft.rfftn(v) * w, s=v.shape)
    a, t = bp(m) * region, bp(truth) * region
    return round(float((a * t).sum() / torch.sqrt((a * a).sum() * (t * t).sum())), 4)


def site_z(m, site, solvent, box_a, lp_a=8.0):
    """Mean density in a site (soft mask) of map m low-passed to lp_a, in units of the low-passed map's sd in the
    solvent region."""
    n = m.shape[0]
    apix = box_a / n
    k = torch.fft.fftfreq(n, d=apix, device=m.device)
    kx = torch.fft.rfftfreq(n, d=apix, device=m.device)
    s2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kx[None, None, :] ** 2
    v = torch.fft.irfftn(torch.fft.rfftn(m) * torch.exp(-s2 * (lp_a ** 2) / 2), s=m.shape)
    sv = v[solvent > 0.5]
    return round(float(((v * site).sum() / site.sum() - sv.mean()) / sv.std()), 3)


def heldout_ll(clf, idx_h, tr, ref_map, mask, fsc, box_a, k_max, sigma_truth):
    """Mean per held-out particle of -1/2 sum hw |x - c e P|^2 / sigma2 at its true pose and shift, P from ref_map
    (FSC-weighted as a reference, masked), sigma2 the truth model's residual per shell (the same for every arm)."""
    dev, b = clf.dev, clf.bmax
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= k_max)
    bix = torch.nonzero(band.reshape(-1)).squeeze(1)
    fyb = fy[:, None].expand(b, b // 2 + 1)[band]
    fxb = fx[None, :].expand(b, b // 2 + 1)[band]
    shb = torch.round(kr[band]).long()
    hwb = torch.where(fxb == 0, 0.5, 1.0)
    V = ab.Volume(b, dev, pad=2, grid_correct=True)
    V.set_real(ref_map * mask)
    if fsc is not None:
        V.filter_shells(torch.sqrt((2 * fsc / (1 + fsc)).clamp(0, 1).nan_to_num(0)))
    ph = 2 * math.pi / box_a
    tot = 0.0
    for p0 in range(0, len(idx_h), 512):
        j = idx_h[p0:p0 + 512]
        x = clf._fetch_align(torch.as_tensor(j), dev, b, kmax=k_max).flatten(1)[:, bix]
        ctf = ctf_2d(clf.ctf_p[torch.as_tensor(j)].to(dev), clf.optics, fy, fx, box_a).flatten(1)[:, bix]
        A = torch.as_tensor(tr["A"][j]).float().to(dev)
        t = torch.as_tensor(tr["t"][j]).float().to(dev)
        e = torch.exp(-1j * ph * (fxb * t[:, 0, None] + fyb * t[:, 1, None]))
        P = V.project(A, band)
        r = x - ctf * e * P
        tot += float(((r.real ** 2 + r.imag ** 2) * hwb / sigma_truth[shb]).sum())
    return -0.5 * tot / len(idx_h)


def truth_sigma(clf, idx_h, tr, truth_map, mask, box_a, k_max):
    """Per-shell residual power of held-out particles against the (scale-fitted) true map at the true poses, and the
    fitted scale."""
    dev, b = clf.dev, clf.bmax
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= k_max)
    bix = torch.nonzero(band.reshape(-1)).squeeze(1)
    fyb = fy[:, None].expand(b, b // 2 + 1)[band]
    fxb = fx[None, :].expand(b, b // 2 + 1)[band]
    shb = torch.round(kr[band]).long()
    hwb = torch.where(fxb == 0, 0.5, 1.0)
    V = ab.Volume(b, dev, pad=2, grid_correct=True)
    V.set_real(truth_map)
    ph = 2 * math.pi / box_a
    xs, ms = 0.0, 0.0
    rows = []
    for p0 in range(0, len(idx_h), 512):
        j = idx_h[p0:p0 + 512]
        x = clf._fetch_align(torch.as_tensor(j), dev, b, kmax=k_max).flatten(1)[:, bix]
        ctf = ctf_2d(clf.ctf_p[torch.as_tensor(j)].to(dev), clf.optics, fy, fx, box_a).flatten(1)[:, bix]
        A = torch.as_tensor(tr["A"][j]).float().to(dev)
        t = torch.as_tensor(tr["t"][j]).float().to(dev)
        e = torch.exp(-1j * ph * (fxb * t[:, 0, None] + fyb * t[:, 1, None]))
        m = ctf * e * V.project(A, band)
        xs += float((hwb * (x.conj() * m).real).sum())
        ms += float((hwb * (m.real ** 2 + m.imag ** 2)).sum())
        rows.append((x, m))
    scale = xs / ms
    n = int(kr.max()) + 2
    rp = torch.zeros(n, device=dev)
    rc = torch.zeros(n, device=dev)
    for x, m in rows:
        r = x - scale * m
        rp.index_add_(0, shb, (hwb * (r.real ** 2 + r.imag ** 2)).sum(0))
        rc.index_add_(0, shb, hwb * len(x))
    return rp / rc.clamp_min(1e-9), scale


# --------------------------------------------------------------------------- commands
def parse_arm(text):
    label, _, rest = text.partition(":")
    d = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        d[k.strip()] = v.strip()
    return label.strip(), d


def cmd_run(a):
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    s, clf, tr, mp = load(a.sim, 0, os.path.join(a.work, "session"))
    dev = clf.dev
    N = clf.N
    held = np.nonzero(tr["heldout"])[0]
    train = np.nonzero(~tr["heldout"])[0]
    if a.n_train and a.n_train < len(train):
        train = np.sort(np.random.default_rng(a.subset_seed).choice(train, a.n_train, replace=False))
    idx = torch.as_tensor(train)
    box_a = clf.box_a
    b = clf.bmax
    mask = envelope_mask(mp, dev)
    truth = torch.as_tensor(mp["truth"], device=dev)
    fake = torch.as_tensor(mp["fake"], device=dev)
    solvent = (1 - (mask > 0.01).float()) * ab.sphere_mask(b, 0.47 * b, 2.0, dev)
    sig_t, scale_t = truth_sigma(clf, held, tr, truth, mask, box_a, b / 2 - 1)
    log(f"[eval] {a.sim}: {N} particles, train {len(train)}, held out {len(held)}, box {b}, truth scale {scale_t:.4f}")
    bands = [(20, 8), (8, 5), (5, 4), (4, 3.4)]
    beyond_ref = None
    if a.lowpass_truth:     # the half maps' in-mask power beyond the data's content at the true poses (pure noise)
        half0 = torch.as_tensor(np.random.default_rng(0).permutation(len(train)) % 2)
        L0 = Loop(clf, idx, half0, torch.as_tensor(tr["A"][train]).float(), torch.as_tensor(tr["t"][train]).float(),
                  None, mask, {}, 1)
        L0.res = 2.2 * box_a / b
        hv0, _ = L0.backproject(final=True)
        L0.solve(hv0)
        beyond_ref = beyond_power([v.real() for v in hv0], mask, box_a, a.lowpass_truth)
        log(f"[eval] power beyond {a.lowpass_truth} A at the true poses: {beyond_ref:.4g}")
        del L0, hv0
    for spec in a.arm:
        label, arm = parse_arm(spec)
        seed = int(arm.get("seed", a.seed))
        A0, t0 = start_poses(tr, train, float(arm.get("start_err", a.start_err)), float(arm.get("shift_err", 1.0)), seed)
        half = torch.as_tensor(np.random.default_rng(seed).permutation(len(train)) % 2)
        # the start: the truth low-passed to start_res A plus a fake feature (not in the data) at the same level
        sres = float(arm.get("start_res", a.start_res))
        start = truth * scale_t + float(arm.get("fake", a.fake)) * fake * scale_t
        start = lowpass_real(start, box_a / b, sres) if sres > 0 else start
        log(f"[eval] arm {label}: {arm}")
        L = Loop(clf, idx, half, A0, t0, start, mask, arm, int(arm.get("iters", a.iters)),
                 res_start=float(arm.get("res_start", 15.0))).run(torch.as_tensor(tr["A"][train]).float())
        A_t = torch.as_tensor(tr["A"][train]).float()
        e = ua.angle_deg(L.A.cpu(), A_t)
        ea = []
        for h in (0, 1):
            sel = L.half == h
            D = ua.mean_rotation(L.A.cpu()[sel] @ A_t[sel].transpose(1, 2))
            ea.append(ua.angle_deg(D.T[None] @ L.A.cpu()[sel], A_t[sel]))
        ea = torch.cat(ea)
        te = (L.t.cpu() - torch.as_tensor(tr["t"][train])).norm(dim=1)
        merged = 0.5 * (L.maps[0] + L.maps[1])
        f_t, _ = fsc_bands(merged, truth, mask, box_a, bands)
        f_h, fh_curve = fsc_bands(L.maps[0], L.maps[1], mask, box_a, bands)
        m_flex = torch.as_tensor(mp["m_flex"], device=dev)
        m_weak = torch.as_tensor(mp["m_weak"], device=dev)
        m_fake = torch.as_tensor(mp["m_fake"], device=dev)
        core_m = mask * (1 - m_flex)
        # (every shell to Nyquist - 1 for every arm: a band set by each arm's own resolution made the sums differ in
        # the number of terms)
        ho = heldout_ll(clf, held, tr, merged, mask, L.fsc, box_a, b / 2 - 1, sig_t)
        top = torch.as_tensor(tr["top"][train])
        out = dict(sim=a.sim, arm=label, settings=arm, n_train=len(train), iters=L.n_iter,
                   res=round(L.res, 3), err_med=round(float(e.median()), 3), err_mean=round(float(e.mean()), 3),
                   err_aligned_med=round(float(ea.median()), 3), err_p90=round(float(e.quantile(0.9)), 3),
                   err_top_med=round(float(e[top].median()), 3), err_side_med=round(float(e[~top].median()), 3),
                   shift_err_med=round(float(te.median()), 3),
                   fsc_truth=f_t, fsc_halves=f_h,
                   core_corr_8_4=region_corr(merged, truth, core_m, box_a, 8, 4),
                   flex_corr_12_6=region_corr(merged, truth, m_flex, box_a, 12, 6),
                   weak_corr_10_5=region_corr(merged, truth, m_weak, box_a, 10, 5),
                   weak_z=site_z(merged, m_weak, solvent, box_a), fake_z=site_z(merged, m_fake, solvent, box_a),
                   heldout_ll=round(ho, 3), seconds=round(L.seconds, 1), peak_gb=round(L.peak_gb, 2),
                   history=L.history)
        if a.lowpass_truth:     # noise substitution: content beyond the truth's limit
            kc = box_a / a.lowpass_truth
            k1 = b / 2 - 1
            fh = fh_curve[int(math.ceil(kc * 1.1)):int(k1)]
            out["beyond_halves_fsc"] = round(float(np.mean(fh)), 4)
            st_full = truth * scale_t + float(arm.get("fake", a.fake)) * fake * scale_t
            _, fs_curve = fsc_bands(merged, st_full, mask, box_a, bands)
            out["beyond_start_fsc"] = round(float(np.mean(fs_curve[int(math.ceil(kc * 1.1)):int(k1)])), 4)
            out["beyond_power_ratio"] = round(beyond_power(list(L.maps), mask, box_a, a.lowpass_truth) / beyond_ref, 4)
        log(json.dumps({k: v for k, v in out.items() if k != "history"}))
        with open(a.out, "a") as f:
            f.write(json.dumps(out) + "\n")
        del L
        gpu.empty_cache()


def beyond_power(maps, mask, box_a, cut_a):
    """Mean in-mask Fourier power of the half maps beyond 1.1 x the frequency of cut_a, up to 0.95 Nyquist."""
    out = 0.0
    for m in maps:
        n = m.shape[0]
        F = torch.fft.rfftn(m * mask)
        k = torch.fft.fftfreq(n, device=m.device) * n
        kx = torch.fft.rfftfreq(n, device=m.device) * n
        s = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kx[None, None, :] ** 2)
        sel = (s >= 1.1 * box_a / cut_a) & (s <= 0.95 * n / 2)
        out += float((F[sel].abs() ** 2).mean()) / len(maps)
    return out


def lowpass_real(v, apix, res):
    n = v.shape[0]
    k = torch.fft.fftfreq(n, d=apix, device=v.device)
    kx = torch.fft.rfftfreq(n, d=apix, device=v.device)
    s = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kx[None, None, :] ** 2)
    w = 0.5 * (1 + torch.cos(math.pi * ((s * res - 0.9) / 0.2).clamp(0, 1)))
    return torch.fft.irfftn(torch.fft.rfftn(v) * w, s=v.shape)


def cmd_truth(a):
    """Halves reconstructed at the true poses (the given, erroneous defocus): the resolution the data allow."""
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    s, clf, tr, mp = load(a.sim, 0, os.path.join(a.work, "session"))
    dev = clf.dev
    train = np.nonzero(~tr["heldout"])[0]
    if a.n_train and a.n_train < len(train):
        train = np.sort(np.random.default_rng(a.subset_seed).choice(train, a.n_train, replace=False))
    idx = torch.as_tensor(train)
    mask = envelope_mask(mp, dev)
    half = torch.as_tensor(np.random.default_rng(0).permutation(len(train)) % 2)
    L = Loop(clf, idx, half, torch.as_tensor(tr["A"][train]).float(), torch.as_tensor(tr["t"][train]).float(),
             None, mask, {}, 1)
    L.res = 2.2 * clf.box_a / clf.bmax
    halves, _ = L.backproject(final=True)
    L.solve(halves)
    r1, r2 = L.measure(halves)
    truth = torch.as_tensor(mp["truth"], device=dev)
    ft, _ = fsc_bands(0.5 * (r1 + r2), truth, mask, clf.box_a, [(20, 8), (8, 5), (5, 4), (4, 3.4)])
    fh, _ = fsc_bands(r1, r2, mask, clf.box_a, [(20, 8), (8, 5), (5, 4), (4, 3.4)])
    out = dict(sim=a.sim, n_train=len(train), res=round(L.res, 3), fsc_truth=ft, fsc_halves=fh)
    log(json.dumps(out))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(dict(out, arm="truth_poses")) + "\n")


def cmd_table(a):
    """Markdown table of a run jsonl: per data set and arm (label without its _sN seed suffix), mean +- sd over seeds,
    and each arm's paired difference from the base arm of the same seed."""
    import re
    from collections import defaultdict
    rows = [json.loads(ln) for ln in open(a.sim) if ln.strip()]
    rows = [r for r in rows if "history" in r]
    keys = [("err_med", "pose err med (deg)"), ("err_p90", "p90"), ("shift_err_med", "shift err (A)"),
            ("fsc_truth:8-5", "FSC truth 8-5"), ("fsc_truth:5-4", "5-4"), ("fsc_truth:4-3.4", "4-3.4"),
            ("res", "res (A)"), ("core_corr_8_4", "core cc"), ("flex_corr_12_6", "flex cc"),
            ("weak_z", "weak z"), ("fake_z", "fake z"), ("heldout_ll", "held-out LL"),
            ("beyond_power_ratio", "noise power >cut"), ("seconds", "s")]

    def val(r, k):
        if ":" in k:
            a_, b_ = k.split(":")
            return r.get(a_, {}).get(b_)
        return r.get(k)
    by = defaultdict(dict)
    for r in rows:
        m = re.match(r"(.*)_s(\d+)$", r["arm"])
        arm, seed = (m.group(1), int(m.group(2))) if m else (r["arm"], 0)
        by[(r["sim"], arm)][seed] = r
    sims = sorted({k[0] for k in by})
    for sim in sims:
        arms = [k[1] for k in by if k[0] == sim]
        ks = [k for k in keys if any(val(r, k[0]) is not None for arm in arms for r in by[(sim, arm)].values())]
        print(f"\n{sim} (n_train {next(iter(by[(sim, arms[0])].values()))['n_train']}, seeds "
              f"{sorted(by[(sim, arms[0])])})\n")
        print("| arm | " + " | ".join(h for _, h in ks) + " |")
        print("|---" * (len(ks) + 1) + "|")
        base = by.get((sim, "base"), {})
        for arm in arms:
            cells = []
            for k, _ in ks:
                v = [val(r, k) for r in by[(sim, arm)].values() if val(r, k) is not None]
                if not v:
                    cells.append("")
                    continue
                fmt = ".7g" if abs(np.mean(v)) > 100 else ".4g"
                txt = f"{np.mean(v):{fmt}}" + (f" ± {np.std(v, ddof=1):.2g}" if len(v) > 1 else "")
                if arm != "base" and base:
                    d = [val(r, k) - val(base[sd], k) for sd, r in by[(sim, arm)].items()
                         if sd in base and val(r, k) is not None and val(base[sd], k) is not None]
                    if d:
                        txt += f" ({np.mean(d):+.3g})"
                cells.append(txt)
            print(f"| {arm} | " + " | ".join(cells) + " |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "truth", "selfbias", "table", "real", "realrun"])
    ap.add_argument("sim")
    ap.add_argument("--out", default="")
    ap.add_argument("--work", default="work/uncert_align")
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--n-train", type=int, default=0)
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-err", type=float, default=4.0)
    ap.add_argument("--start-res", type=float, default=15.0)
    ap.add_argument("--fake", type=float, default=1.0)
    ap.add_argument("--lowpass-truth", type=float, default=0.0)
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--denmod", action="store_true")
    ap.add_argument("--n-groups", type=int, default=2, help="selfbias: groups per half measured")
    ap.add_argument("--step", type=float, default=1.0, help="selfbias: the local grid's step (deg)")
    ap.add_argument("--no-h1", action="store_true", help="real: skip H1's measurement at the fixed poses")
    ap.add_argument("--job", default="", help="real: the refinement job (SIM is then a project root)")
    ap.add_argument("--diameter", type=float, default=0.0, help="real: particle diameter (A)")
    ap.add_argument("--res", type=float, default=4.0, help="real: resolution if the job's summary has none")
    ap.add_argument("--pad", type=int, default=1, help="real: padding of the volumes")
    ap.add_argument("--model", default="", help="realrun: docked atomic model (mmCIF / PDB) in the job's map frame")
    ap.add_argument("--band", type=float, nargs=2, default=[4.0, 3.2], help="realrun: map-model FSC band (A)")
    ap.add_argument("--steps", default="1/1/0.75/0.75/0.5/0.5", help="realrun: local steps (deg), '/'-separated")
    a = ap.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    if a.cmd == "table":
        return cmd_table(a)
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "truth":
        cmd_truth(a)
    elif a.cmd == "real":
        from uncert_align_selfbias import cmd_real
        cmd_real(a)
    elif a.cmd == "realrun":
        from uncert_align_selfbias import cmd_realrun
        cmd_realrun(a)
    else:
        from uncert_align_selfbias import cmd_selfbias
        cmd_selfbias(a)


if __name__ == "__main__":
    main()

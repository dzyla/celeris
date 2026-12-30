# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram 3D classification on tilt stacks at fixed poses, or with a local pose search (TomoClass3D): K maps and each particle's class.

The particles keep the poses of the job they come from (a TomoRefine3D or TomoReconstructParticle; the same images,
weights and model shifts as tomo_refine). Expectation maximisation over the classes, as RELION's Class3D with
--skip_align on pseudo-subtomograms (Scheres 2012; Bharat et al. 2015 for subtomograms):

    E-step   ll_pk = sum over the particle's tilt images t and the frequencies k inside the band of
                     [Re(conj(x) e_t P_k) - w^2 |P_k|^2 / 2] / sigma2(k)          (tomo_refine's score: half the
                     log-likelihood, so the posteriors are tempered as abinitio.posterior_scale says)
             g_pk  = softmax_k(ll_pk + ln pi_k) (pi_k the class's share)
    M-step   V_k   = sum_p g_pk sum_t x_t at C_t (shifted back) / sum_p g_pk sum_t w_t^2 (abinitio.Volume, regularised),
                     both half sets together (classes are not gold-standard; their resolution is measured afterwards
                     from half maps of the particles assigned to them)
             sigma2(k) = residual power at each particle's most likely class / sum w^2, per shell
    references: V_k low-passed to res_a (cosine edge), in the solvent mask (the input refinement's mask.mrc when it
                has one, else the soft sphere), symmetrised.

Local search (local_step_deg > 0, off by default): from iteration LOCAL_FROM on, each particle's pose is also searched
under every class - TomoRefine3D's local grid (rotations of that step about the class's current pose x 3^3 origins,
origins within local_offset_a of the input's) - and ll_pk is that of the class's best candidate; each class keeps its
own pose of each particle, the maps are reconstructed at those poses, and the poses written are those of each
particle's most likely class. Each half set's particles are searched against class references made from that half
set's particles alone (the poses go into the class half maps and their FSC: references pooled from both halves would
leak one half's noise into the other's alignment); the class scores at fixed poses use references of both. Two
simulated states, poses off by 4 deg / 4 Å: classes as at fixed poses, angle error 4.0 -> 1.6 deg (1.4 deg with
pooled references), position 4.0 -> 2.1 Å (tests/test_tomo_sta_fixes.py).

Start (init): "random" - every particle in a random class (seed); RELION's random-subset start. "variability" - the
main directions of variability first, as class3d's variability start for single particles: min(K - 1, 4) components
from a power iteration on the debiased second-moment operator of the whitened residuals against the consensus (no
diagonal; Katsevich et al. 2015, Anden & Singer 2018), each particle's tilt images grouped so that they share one
coordinate (tomo_modes.solve_tilts: covmodes with the moment fit's steps set to 0), the coordinates' posterior means
turned into least-squares estimates with their noise (z / (1 - s^2), s^2 / (1 - s^2)) and cut into K classes by
class3d's Gaussian mixture with per-row noise (mixture_starts), small classes refilled (reseed_small). A class falling below max(20, 0.5 %) of
the particles is refilled from a random half of the largest (as Class3D's reseed_small) when another iteration follows to
score it: the classes returned are always those of the last E-step.

Output: classNN_map.mrc / classNN_half1_unfil.mrc / classNN_half2_unfil.mrc / classNN_fsc.json per class (half maps of
the particles whose most likely class it is, at the stacks' full box), map.mrc = the largest class, poses/ = the input's
poses with cls (0-based) and max_post, figure classes.png (central sections, sizes, resolution). Later jobs take some
classes by their `classes` setting (TomoRefine3D, TomoReconstructParticle: "2" or "1,3", 1-based).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import abinitio as ab
from . import gpu
from .clock import since
from .engine import TWO_PI, freqs, gpu_free, release_cache
from .jobspec import params_of, settings_of
from .project import logged
from . import tomo_refine as tf


@dataclass
class TomoClass3DSettings:
    # a job stored without `init` was made before the setting existed and started from random classes: it reads as
    # "random" (jobspec.settings_as_stored; its run too, run_tomo_class3d)
    STORED_ONLY = {"init": "random"}

    n_classes: int = 3                  # number of classes
    n_iter: int = 25                    # EM iterations at the fixed poses
    res_a: float = 0.0                  # finest resolution compared (Å; 0: twice the input refinement's, at least 3
                                        # pixels): classes differ at low resolution; noise beyond it only blurs them
    sym: str = "C1"                     # point-group symmetry imposed on every class (the user's choice)
    diameter_a: float = 0.0             # particle diameter for the soft sphere (Å; 0: 0.8 x the box)
    mask: str = "auto"                  # where the classes are compared: "auto" (the input refinement's mask.mrc, else
                                        # the sphere), "none" (the sphere), or a MaskCreate job / .mrc (a focus mask)
    seed: int = 0                       # random start (each particle in a random class)
    init: str = "random"                # "random" (default) assigns each particle to a random class using seed.
                                        # "variability" fits a mixture to the particles' covariance coordinates.
                                        # It helped on simulations, but on EMPIAR-10164 only random reproduced the
                                        # third class in both half sets (80-83 s vs 136-161 s, wiki tomoclass3d).
    local_step_deg: float = 0.0         # > 0: a local search of each particle's pose under every class from the third
                                        # iteration on (TomoRefine3D's grid: in-plane and out-of-plane turns of this
                                        # step about the class's current pose x 3 x 3 x 3 origins), the class score its
                                        # best candidate; each class keeps its own pose per particle, and the poses
                                        # written are those of the particle's class. 0: fixed poses (RELION's
                                        # --skip_align)
    local_offset_a: float = 0.0         # with local_step_deg: origins at most this far from the input's (Å; 0: two
                                        # origin steps)
    check_halves: bool = True           # classify each half set alone too and correlate the class differences between
                                        # them (the run's time x 2): classes of noise do not come back; summary
                                        # "reproducibility", a warning below 2 reproduced
    scratch: str = "auto"               # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                        # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting
    gpus: str = "auto"                  # the GPU (nvidia-smi number) the queue runs it on; "auto": a free one


def tomo_class3d_job(project, stacks, s: TomoClass3DSettings, label: str = ""):
    from .tomojobs import ensure_types
    ensure_types()
    pj = project.job(stacks)
    if pj.type not in tf.POSE_JOBS:
        raise ValueError(f"{pj.name}: TomoClass3D keeps the poses of a subtomogram refinement (TomoRefine3D, "
                         "TomoReconstructParticle): refine the particles first")
    if s.n_classes < 2:
        raise ValueError("n_classes: at least 2")
    ab.symmetry_ops(s.sym)
    check_local(s)
    check_init(s)
    ej = tf.extraction_of(project, pj)
    from .tomo_refine import mask_input             # (a mask job named by number: an input, waited for)
    ins = [pj] + [m for m in mask_input(project, s.mask) if m.id != pj.id]
    return project.new_job("TomoClass3D", dict(params_of(s), stacks=pj.id, extract=ej.id), ins,
                           label or f"K{s.n_classes}_on{pj.id:03d}")


def _insert_classes(S, vols, g, b: int, kmax: float, dev, sym_ops=None, p0: int = 0, p1: int | None = None,
                    poses=None):
    """Every image of particles p0..p1 into each class's Volume with its particle's posterior (g: (p1 - p0, K)):
    num += g x (shifted back), den += g w^2. poses: per class (Mp (n, 3, 3), off (n, 3)) of all S.n particles (a
    local search's), else S's poses for every class."""
    fy, fx = freqs(b, dev)
    ph = TWO_PI / S.box_a
    step = tf._image_batch(S, b, n_mats=len(vols))
    for v in vols:
        v._acc()
    p1 = S.n if p1 is None else p1
    i0, i1 = int(S.start[p0]), int(S.start[p1])
    for a in range(i0, i1, step):
        e = min(i1, a + step)
        x0 = S.spectra(a, e, dev, b)
        w = S.weights(a, e, dev, b)
        gi = g[S.pid[a:e] - p0].to(dev)                                     # (m, K)
        for k, v in enumerate(vols):
            if k == 0 or poses is not None:
                Mp_k, off_k = (None, None) if poses is None else poses[k]
                C = S.composite(a, e, dev, Mp=Mp_k)
                t = S.shifts(a, e, dev, off=off_k)
                x = x0 * torch.exp(1j * ph * (fx[None, None, :] * t[:, 0, None, None]
                                              + fy[None, :, None] * t[:, 1, None, None]))
            sel = torch.nonzero(gi[:, k] > 1e-3).squeeze(1)
            if len(sel):
                gk = gi[sel, k, None, None]
                v.insert(x[sel] * gk, w[sel] ** 2 * gk, C[sel], kmax=kmax, ops=sym_ops)
        del x, x0, w, C


LOCAL_FROM = 2          # the local search starts at this iteration's E-step (0-based): the first references of a
                        # random start are mixtures, and poses searched against them only follow the mixture


INITS = ("random", "variability")


def check_init(s) -> None:
    if str(getattr(s, "init", "random") or "random") not in INITS:
        raise ValueError(f"init {s.init!r}: one of {', '.join(INITS)}")


def variability_start(S, q0: int, q1: int, K: int, res_a: float, b: int, cmask, diameter_a: float, sym: str,
                      seed: int, dev, log=print) -> tuple:
    """Starting labels (q1 - q0,) of particles q0..q1 from their coordinates on min(K - 1, 4) directions of
    variability (module docstring), and a summary."""
    from .class3d import mixture_starts, reseed_small
    from .tomo_modes import solve_tilts
    n_comp = max(1, min(K - 1, 4))
    r = solve_tilts(S, np.arange(q0, q1), b, diameter_a or 0.8 * S.box_a, 0, dev, n_comp=n_comp, filter_res_a=res_a,
                    n_iter=0, sym=sym, mask=cmask, seed=seed, log=lambda *a: None, holdout=0.0, refit=False)
    # least-squares coordinates and their noise variance per component, z / (1 - s^2) and s^2 / (1 - s^2) (statepath's
    # unshrink): exact for one component; with several, the particle's projected components need not be orthogonal
    # (its missing wedge) and the joint estimate (I - S)^-1 z uses the off-diagonal posterior covariance the solve
    # does not keep - a per-component approximation, used here only to seed the mixture (s^2 capped at 0.95)
    s2 = r["z_var"].double().clamp(1e-6, 0.95)
    zc = r["z"].double() / (1 - s2)
    nv = s2 / (1 - s2)
    sd = zc.std(0).clamp_min(1e-12)
    Z, nvar = (zc / sd).float(), (nv / sd ** 2).float()
    lab, cen, info = mixture_starts(Z, nvar, K, seed + 17, log=lambda m: log(m.replace("[class3d]", "[tomo class3d]")))
    lab = reseed_small(Z, lab, cen, S.half[q0:q1], min_n=max(20, int(math.ceil(0.01 * len(lab)))),   # (its own floor)
                       log=lambda m: log(m.replace("[class3d]", "[tomo class3d]")))
    info.update(components=n_comp, sd_rel=[round(float(x) / max(float(r["mean_norm"]), 1e-30), 5) for x in r["sd"]],
                seconds=r["seconds"])
    return lab.cpu(), info


def classify(S, n_classes: int, n_iter: int, res_a: float, sym: str = "C1", diameter_a: float = 0.0,
             mask: torch.Tensor | None = None, seed: int = 0, dev=None, log=print, half: int | None = None,
             local_step_deg: float = 0.0, local_offset_a: float = 0.0, init: str = "random") -> dict:
    """EM over n_classes maps at the particles' fixed poses (module docstring). mask: (c, c, c) at the stacks' box
    (None: the sphere). half 0 / 1: that half set's particles alone. local_step_deg > 0: from iteration LOCAL_FROM
    on, each particle's pose under each class searched on TomoRefine3D's local grid about that class's current pose
    (in-plane and out-of-plane turns of the step x 3 x 3 x 3 origins of apix x max(0.5, step / 3), origins within
    local_offset_a of the input's - 0: two origin steps), the class's score its best candidate; S is not changed.
    Returns dict(post (n, K), cls (n,), maps (the last references, K x (b, b, b) real, in the mask), mask (b^3), b,
    history; with the local search Mp (n, 3, 3), off (n, 3): every particle of S at its class's pose (the other half
    set's, half given, as S has them), moved (n,) deg / shift (n,) Å of those from S's)."""
    from .progress import Steps
    dev = dev or gpu.default()
    K = int(n_classes)
    b = S.box_for(0.8 * res_a)                                  # Nyquist a little finer than the band
    box_a = S.box_a
    apix = box_a / b
    diam = diameter_a or 0.8 * box_a
    ops = ab.symmetry_ops(sym).to(dev)
    sphere = tf.sphere_for(S, b, diam, dev)
    if mask is not None:
        from .jobs import map_to_box
        cm = torch.as_tensor(map_to_box(mask.cpu().numpy(), S.box_a / mask.shape[-1], b, apix)).to(dev).float()
        cmask = cm.clamp(0, 1) if float(cm.max()) > 0.5 else sphere
    else:
        cmask = sphere
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    k_al = min(b / 2 - 1, box_a / res_a)
    band = (kr >= 1) & (kr <= k_al)
    bix = torch.nonzero(band.reshape(-1)).squeeze(1)
    fxb = fx[None, :].expand(b, b // 2 + 1)[band]
    fyb = fy[:, None].expand(b, b // 2 + 1)[band]
    shb = torch.round(kr[band]).long()
    hw = ab.half_plane_weight(fx, band)
    ph = TWO_PI / box_a
    sigma2 = tf._noise_start(S, b, dev)
    q0, q1 = (0, S.n) if half is None else S.half_range(half)
    n = q1 - q0
    rng = np.random.default_rng(seed)
    g = torch.zeros((n, K))
    start_info = None
    if init == "variability":
        lab0, start_info = variability_start(S, q0, q1, K, res_a, b, cmask, diam, sym, seed, dev, log=log)
        g[torch.arange(n), lab0.long()] = 1.0
    else:
        g[torch.arange(n), torch.as_tensor(rng.integers(K, size=n))] = 1.0
    kmax = min(b / 2 - 1, box_a / res_a + 4)
    sym_after = len(ops) > 1
    beta = ab.posterior_scale()
    F = len(fxb)
    # per image: the band's products (K projections + 4 more) and the full-box load before the crop (float16 copy,
    # float32 image, its rfft2) and the cropped spectrum + weights at the working box - the full-box part was missing:
    # at 2 x the refinement's resolution (b ~ c / 3) it is ~4x the band's, and a K 4 run on 12,703 bin-1 particles
    # (box 256) asked for 2.8 GB over a 7 GB share of the card (EMPIAR-11983)
    per_img = F * 8 * (K + 4) + S.c * S.c * 6 + S.c * (S.c // 2 + 1) * 8 + b * (b // 2 + 1) * 16
    history = []
    cls_prev = g.argmax(1)
    t0 = time.time()
    n_iter = max(1, int(n_iter))                # at least one E-step: the classes returned are always scored ones
    local = local_step_deg > 0
    poses = None
    if local:                                   # per class a pose of every particle, from the input's
        Rc = ((ab.rotz(torch.arange(-1, 2, dtype=torch.float32) * local_step_deg)[:, None]
               @ ab.local_rotations(local_step_deg, 1)[None]).reshape(-1, 3, 3)).to(dev)     # (J, 3, 3)
        J = len(Rc)
        ds = apix * max(0.5, local_step_deg / 3)
        g1 = torch.tensor([-1.0, 0.0, 1.0], device=dev) * ds
        sg = torch.stack(torch.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
        Sn = len(sg)
        lim = local_offset_a if local_offset_a > 0 else 2 * ds
        off_in = S.off.clone()
        poses = [(S.Mp.clone(), S.off.clone()) for _ in range(K)]
        per_img = max(per_img, F * 8 * (3 * J + 3 * Sn + 4) + S.c * S.c * 6 + S.c * (S.c // 2 + 1) * 8)
        log(f"[tomo class3d] local search from iteration {LOCAL_FROM + 1}: {J} rotations of {local_step_deg:g}° x "
            f"{Sn} origins {ds:.2f} Å apart, origins within {lim:.1f} Å of the input's")
    log(f"[tomo class3d] {n:,} particles, {K} classes at fixed poses, compared to {res_a:.1f} Å (box {b} at "
        f"{apix:.2f} Å), " + (f"variability start: classes {' / '.join(f'{int(v):,}' for v in g.sum(0))}"
                              if init == "variability" else f"random start (seed {seed})"))
    for it in range(n_iter):
        # ---- M-step: the class maps from the posteriors (both half sets), references in the mask
        def class_refs(a0, a1):
            vs = [ab.Volume(b, dev, pad=2, grid_correct=True, spectrum=False) for _ in range(K)]
            _insert_classes(S, vs, g[a0 - q0:a1 - q0], b, kmax, dev, p0=a0, p1=a1, poses=poses)
            for v in vs:
                if sym_after:
                    v.symmetrize(ops)
                ab._regularise_solve(v, 0.02)
                v.free_acc()
                ab.lowpass(v, res_a, box_a)
                ab._real_space_constraints(v, cmask, positive=False, center=False)
            return vs
        refs = class_refs(q0, q1)
        vols = refs
        searching = local and it >= LOCAL_FROM
        # the local search moves poses that go into the class half maps: each half set's particles are searched
        # against references of that half set's particles alone (gold standard); the classes' scores at fixed
        # poses keep the references of both
        segs = [(q0, q1, None)]
        if searching:
            segs = [(max(q0, a0), min(q1, a1), h) for h, (a0, a1) in ((h, S.half_range(h)) for h in (0, 1))
                    if min(q1, a1) > max(q0, a0)]
            own = {h: (refs if (a0, a1) == (q0, q1) else class_refs(a0, a1)) for a0, a1, h in segs}
        pi = g.mean(0).clamp_min(1e-6)
        # ---- E-step: each particle's log-likelihood under each class at its fixed pose
        ll = torch.zeros((n, K))
        rp = torch.zeros(len(sigma2), device=dev)
        rc = torch.zeros(len(sigma2), device=dev)
        isig = (1.0 / sigma2[shb.clamp(max=len(sigma2) - 1)]) * hw
        free = gpu_free(dev) if gpu.is_gpu(dev) else 4e9
        bt = max(1, int(min(20000, 0.3 * free / per_img) / max(1.0, S.m / max(n, 1))))
        steps = Steps(n, f"classification {it + 1}/{n_iter}", log=log, tag="[tomo class3d]", what="particle")
        done = 0
        for p0, p1, h_ in ((p0, min(s1, p0 + bt), h_) for s0, s1, h_ in segs for p0 in range(s0, s1, bt)):
            refs_s = own[h_] if searching else refs
            i0, i1 = int(S.start[p0]), int(S.start[p1])
            lp = (S.pid[i0:i1] - p0).to(dev)
            x = S.spectra(i0, i1, dev, b).flatten(1)[:, bix]
            w = S.weights(i0, i1, dev, b).flatten(1)[:, bix]
            w2i = w * w * isig
            llb = torch.zeros((p1 - p0, K), device=dev)
            if searching:
                mdls = []
                for k in range(K):
                    ll_k, Mb, ob, mdl_k = _local_best(S, refs_s[k], poses[k], p0, p1, i0, i1, lp, x, w, w2i, isig, Rc,
                                                      sg, off_in, lim, band, fxb, fyb, ph, dev)
                    llb[:, k] = ll_k
                    poses[k][0][p0:p1], poses[k][1][p0:p1] = Mb.cpu(), ob.cpu()
                    mdls.append(mdl_k)
                best = llb.argmax(1)
                mdl = torch.stack(mdls, 1)[torch.arange(i1 - i0, device=dev), best[lp]] * (w * w)
                del mdls
            else:
                Mp_0, off_0 = (None, None) if poses is None else poses[0]
                C = S.composite(i0, i1, dev, Mp=Mp_0)
                t = S.shifts(i0, i1, dev, off=off_0)
                e = torch.exp(-1j * ph * (fxb[None] * t[:, 0, None] + fyb[None] * t[:, 1, None]))
                xe = (x.conj() * e) * isig
                P = [r.project(C, band) for r in refs]                       # K x (m, F)
                for k in range(K):
                    s_k = (xe * P[k]).real.sum(1) - 0.5 * (torch.view_as_real(P[k]).pow(2).sum(-1) * w2i).sum(1)
                    llb[:, k].index_add_(0, lp, s_k)
                best = llb.argmax(1)
                mdl = torch.stack(P, 1)[torch.arange(i1 - i0, device=dev), best[lp]] * (w * w) * e
                del C, e, xe, P
            r2 = (x - mdl).abs() ** 2
            rp.index_add_(0, shb, r2.sum(0))
            rc.index_add_(0, shb, (w * w).sum(0))
            ll[p0 - q0:p1 - q0] = llb.cpu()
            del x, w, w2i, mdl, r2, llb
            done += p1 - p0
            steps(done)
        sigma2 = torch.where(rc > 0, rp / rc.clamp_min(1e-30), sigma2)
        g = torch.softmax(beta * ll + torch.log(pi)[None], dim=1)
        cls = g.argmax(1)
        sizes = torch.bincount(cls, minlength=K)
        changed = float((cls != cls_prev).float().mean())
        mp = float(g.max(1).values.median())
        history.append(dict(it=it + 1, pops=[int(v) for v in sizes], changed=round(changed, 4),   # (classstats.js)
                            max_posterior=round(mp, 4), seconds=round(since(t0), 1)))
        log(f"[tomo class3d] it {it + 1}/{n_iter}: classes {' / '.join(f'{int(v):,}' for v in sizes)}, "
            f"{changed:.1%} changed class, median largest posterior {mp:.3f} ({since(t0):.0f} s)")
        last = it + 1 == n_iter or (it >= 4 and changed < 0.002)
        if last:                                   # the scored posteriors are returned: no refill after them
            maps = [r.real() for r in refs]
            del refs, vols
            own = None
            if it + 1 < n_iter:
                log(f"[tomo class3d] fewer than 0.2 % changed class: stopped after {it + 1} iterations")
            break
        del refs, vols
        own = None
        small = max(20, int(0.005 * n))
        for k in range(K):                         # an empty class: refilled from a random half of the largest, then
            if int((g[:, k] > 0.5).sum()) < small:   # scored by the next iteration
                big = int(torch.argmax(sizes))
                idx = torch.nonzero(cls == big).squeeze(1).numpy()
                take = rng.choice(idx, len(idx) // 2, replace=False) if len(idx) > 1 else idx
                g[take] = 0.0
                g[take, k] = 1.0
                log(f"[tomo class3d] it {it + 1}: class {k + 1} had {int(sizes[k])} particles: refilled from class "
                    f"{big + 1} ({len(take):,})")
                cls = g.argmax(1)
                sizes = torch.bincount(cls, minlength=K)
        cls_prev = cls
    out = dict(post=g, cls=g.argmax(1).numpy(), b=b, history=history, maps=maps, mask=cmask, start=start_info)
    if local:                                  # every particle at its class's pose (outside the half: S's own)
        cl = torch.as_tensor(out["cls"])
        Mp, off = S.Mp.clone(), S.off.clone()
        idx = torch.arange(q0, q1)
        for k in range(K):
            sel = idx[cl == k]
            Mp[sel], off[sel] = poses[k][0][sel], poses[k][1][sel]
        Q_ = S.Mp.transpose(1, 2) @ Mp
        out.update(Mp=Mp, off=off, moved_deg=torch.rad2deg(torch.arccos(
            ((Q_.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))), moved_a=(off - S.off).norm(dim=1))
        log(f"[tomo class3d] local search: poses moved median {float(out['moved_deg'][q0:q1].median()):.2f}° "
            f"(90 %: {float(out['moved_deg'][q0:q1].quantile(0.9)):.2f}°), origins {float(out['moved_a'][q0:q1].median()):.2f} Å")
    return out


def _local_best(S, ref, pose, p0, p1, i0, i1, lp, x, w, w2i, isig, Rc, sg, off_in, lim, band, fxb, fyb, ph, dev):
    """One class's local search (TomoRefine3D's grid, its score) for particles p0..p1: the best candidate's summed
    log-likelihood (nb,), its pose (Mp (nb, 3, 3), off (nb, 3)) and each image's projection at it times its shift
    phase (m, F), the model before w^2."""
    Mp0, off0 = pose
    nb = p1 - p0
    J, Sn = len(Rc), len(sg)
    Ms_b = S.Ms[p0:p1].to(dev)
    Mp_b = Mp0[p0:p1].to(dev)
    o_b = off0[p0:p1].to(dev)
    B = Ms_b[:, None] @ Rc[None] @ Mp_b[:, None]                               # (nb, J, 3, 3)
    At = S.At[i0:i1].to(dev)
    C = At[:, None] @ B[lp]                                                    # (m, J, 3, 3)
    P = ref.project(C.reshape(-1, 3, 3), band).reshape(i1 - i0, J, -1)
    del C
    t = S.shifts(i0, i1, dev, off=off0)
    e = torch.exp(-1j * ph * (fxb[None] * t[:, 0, None] + fyb[None] * t[:, 1, None]))
    D = -(At @ Ms_b[lp])[:, :2, :]                                             # origin -> image shift
    d = D @ sg.T                                                               # (m, 2, Sn)
    E = torch.exp(-1j * ph * (fxb[None, :, None] * d[:, 0, None, :] + fyb[None, :, None] * d[:, 1, None, :]))
    Q = (x.conj() * e * isig)[:, :, None] * E                                  # (m, F, Sn)
    cross = torch.matmul(P, Q).real                                            # (m, J, Sn)
    del Q
    pw = (torch.view_as_real(P).pow(2).sum(-1) @ w2i[:, :, None])[..., 0]      # (m, J)
    ll = torch.zeros((nb, J, Sn), device=dev).index_add_(0, lp, cross - 0.5 * pw[..., None])
    del cross, pw
    far = (o_b[:, None] + sg[None] - off_in[p0:p1].to(dev)[:, None]).norm(dim=-1) > lim + 1e-3
    ll = ll.masked_fill(far[:, None, :], -float("inf"))    # (the current origin is never far: it was a candidate)
    best = ll.reshape(nb, -1).argmax(1)
    bj, bs = best // Sn, best % Sn
    ai = torch.arange(i1 - i0, device=dev)
    mdl = P[ai, bj[lp]] * e * E[ai, :, bs[lp]]
    return ll.reshape(nb, -1).max(1).values, Rc[bj] @ Mp_b, o_b + sg[bs], mdl


REPRO_MIN = 0.3        # a class difference that correlates less than this between the half sets' own classifications is
                       # not counted as reproduced (class3d.REPRO_MIN; measured in test_tomo_refine: two states / one)


def tie_classes(half_cls, full_cls, n_classes: int) -> dict:
    """{half class: full class} for the same particles classified twice (0-based): Hungarian assignment on the
    contingency table, a pair kept only when more than half of each class's particles are in the other (a large half
    class matched to a small full class by the assignment alone is no tie: on EMPIAR-13735 a 179-particle class was
    handed a half class of ~2,400)."""
    from scipy.optimize import linear_sum_assignment
    ct = np.zeros((n_classes, n_classes), np.int64)                 # (half class, full class)
    np.add.at(ct, (np.asarray(half_cls, np.int64), np.asarray(full_cls, np.int64)), 1)
    rows, cols = ct.sum(1), ct.sum(0)
    a_, b_ = linear_sum_assignment(-ct)
    return {int(x): int(y) for x, y in zip(a_, b_) if 2 * ct[x, y] > rows[x] and 2 * ct[x, y] > cols[y]}


def half_reproducibility(S, n_classes: int, n_iter: int, res_a: float, sym: str, diameter_a: float, mask, seed: int,
                         dev, log=print, full_cls=None, **local) -> dict:
    """Do the classes come back from independent particles? Each half set classified alone (no particle of one half
    in the other's references); each half's class maps minus that half's weighted mean correlated with the other
    half's in the mask, classes matched by Hungarian assignment (class3d.half_reproducibility for tilt stacks). A split
    of one population by noise freezes into equal classes with sharp posteriors (each particle sits in the reference
    it is compared with): only this check tells it from real states. Returns dict(pairs [{r, share_half1,
    share_half2, cls}], reproduced). full_cls (S.n,): the classification of all particles (0-based, S's order); each
    half's classes are then tied to its classes by their particles (tie_classes: Hungarian on the half's contingency
    table, majority overlap both ways), and a pair whose two half classes both go to the same class carries its
    number (cls, 1-based; None when they go to different classes, either has no tie, or full_cls is not given)."""
    from scipy.optimize import linear_sum_assignment
    quiet = lambda *a: None                                         # noqa: E731
    runs = []
    for h in (0, 1):
        r = classify(S, n_classes, n_iter, res_a, sym, diameter_a, mask, seed + 1000 + h, dev, log=quiet, half=h,
                     **local)
        cnt = np.bincount(r["cls"], minlength=n_classes).astype(float)
        live = [k for k in range(n_classes) if cnt[k] >= max(10, 0.005 * len(r["cls"]))]
        runs.append((r, cnt / max(cnt.sum(), 1), live))
        log(f"[tomo class3d] half set {h + 1} on its own: " + " / ".join(f"{int(c):,}" for c in cnt) +
            f" particles in {len(r['history'])} iterations")
    diffs = []
    for r, w, live in runs:
        ms = {k: r["maps"][k] * r["mask"] for k in live}
        mean = sum(float(w[k]) * ms[k] for k in live) / max(sum(float(w[k]) for k in live), 1e-12)
        diffs.append({k: (ms[k] - mean).flatten() for k in live})
    (_, w0, l0), (_, w1, l1) = runs
    out = dict(pairs=[], reproduced=0)
    if len(l0) < 2 or len(l1) < 2:
        return out
    Cm = np.zeros((len(l0), len(l1)))
    for i, k in enumerate(l0):
        for j, l in enumerate(l1):
            a, b = diffs[0][k], diffs[1][l]
            Cm[i, j] = float((a * b).sum() / ((a * a).sum().sqrt() * (b * b).sum().sqrt()).clamp_min(1e-30))
    ii, jj = linear_sum_assignment(-Cm)
    to_full = [None, None]                         # each half's class -> the full classification's class
    if full_cls is not None:
        fc = np.asarray(full_cls, np.int64)
        for h, (r, _, _) in enumerate(runs):
            q0, q1 = S.half_range(h)
            to_full[h] = tie_classes(r["cls"], fc[q0:q1], n_classes)
    def full_of(i, j):
        if to_full[0] is None:
            return None
        k0, k1 = to_full[0].get(l0[i]), to_full[1].get(l1[j])
        return k0 + 1 if k0 is not None and k0 == k1 else None
    pairs = sorted((dict(r=round(float(Cm[i, j]), 3), share_half1=round(float(w0[l0[i]]), 4),
                         share_half2=round(float(w1[l1[j]]), 4), cls=full_of(i, j)) for i, j in zip(ii, jj)),
                   key=lambda d: -(d["share_half1"] + d["share_half2"]))
    out.update(pairs=pairs, reproduced=sum(d["r"] >= REPRO_MIN for d in pairs))
    log("[tomo class3d] class differences between the half sets' own classifications: " + ", ".join(
        (f"class {d['cls']} " if d["cls"] else "") +
        f"r {d['r']:.2f} ({d['share_half1'] * 100:.0f} / {d['share_half2'] * 100:.0f} %)" for d in pairs) +
        f" - {out['reproduced']} of {len(pairs)} reproduced (r >= {REPRO_MIN:g})")
    return out


def check_local(s: TomoClass3DSettings) -> None:
    """A local search starts at iteration LOCAL_FROM + 1: with fewer iterations it would never run."""
    if float(getattr(s, "local_step_deg", 0.0) or 0.0) > 0 and int(s.n_iter) <= LOCAL_FROM:
        raise ValueError(f"local_step_deg searches from iteration {LOCAL_FROM + 1} on: n_iter {s.n_iter} never gets "
                         f"there (set n_iter above {LOCAL_FROM}, or local_step_deg 0 for fixed poses)")


@logged
def run_tomo_class3d(project, job, log=print) -> dict:
    from .jobs import map_to_box, write_class_fsc
    from .maputil import read_mrc
    job = project.job(job)
    s = settings_of(job, TomoClass3DSettings)
    check_local(s)
    check_init(s)
    t0 = time.time()
    dev = gpu.default()
    pj = project.job(job.params["stacks"])
    S = tf.TomoSet.load(project, pj, dev, log=log, diameter_a=s.diameter_a)    # (duplicates out: tf.tomo_duplicate_distance)
    tf.scales_ignored(S, "TomoClass3D", log)          # (a refinement's particle_scale / particle_weight: not applied)
    box_a = S.box_a
    res_in = (tf.working_resolution(project.summary_of(pj.id) or {}, fallback=False) if pj.status == "finished"
              else 0)                                 # (the last iteration's mask's: as before the headline moved)
    res_a = s.res_a or max(2 * res_in, 3 * S.apix)
    mask = None
    m = str(s.mask or "").strip().lower()
    if m not in ("none", "sphere", "off", ""):
        p = pj.find("mask.mrc") if m == "auto" else (project.job(int(s.mask)).find("mask.mrc") if str(s.mask).isdigit()
                                                         else project.abs(s.mask))
        if p is None:
            log(f"[tomo class3d] {pj.name} has no mask.mrc: the soft sphere")
        else:
            v, ap = read_mrc(p)
            mask = torch.as_tensor(map_to_box(v, ap, S.c, S.apix)).float()
            log(f"[tomo class3d] comparison mask {project.rel(p)}")
    loc = dict(local_step_deg=float(getattr(s, "local_step_deg", 0.0) or 0.0),
               local_offset_a=float(getattr(s, "local_offset_a", 0.0) or 0.0),
               init=str(job.params.get("init") or "random"))      # (stored without init: made before it, random)
    out = classify(S, s.n_classes, s.n_iter, res_a, s.sym, s.diameter_a, mask, s.seed, dev, log=log, **loc)
    cls, post = out["cls"], out["post"]
    repro = None
    if s.check_halves:
        repro = half_reproducibility(S, s.n_classes, s.n_iter, res_a, s.sym, s.diameter_a, mask, s.seed, dev, log=log,
                                     full_cls=cls, **loc)
    local_rec = None
    if "Mp" in out:                            # the local search: every particle at its class's pose from here on
        local_rec = dict(step_deg=loc["local_step_deg"],
                         moved_median_deg=round(float(out["moved_deg"].median()), 3),
                         moved_p90_deg=round(float(out["moved_deg"].quantile(0.9)), 3),
                         origin_moved_median_a=round(float(out["moved_a"].median()), 3))
        S.Mp, S.off = out["Mp"], out["off"]
    # ---- per class: half maps of its particles at the full box, FSC, resolution
    c = S.c
    apix = S.apix
    diam = s.diameter_a or 0.8 * box_a
    sphere = tf.sphere_for(S, c, diam, dev)
    fmask = mask.to(dev).clamp(0, 1) if mask is not None else sphere
    table, maps, edge_warn = [], [], []
    for k in range(s.n_classes):
        use = cls == k
        nk = int(use.sum())
        row = dict(cls=k + 1, particles=nk, share=round(nk / max(S.n, 1), 4),
                   max_post_median=round(float(post[torch.as_tensor(use), k].median()) if nk else 0.0, 4))
        if nk < 2 or int((S.half[torch.as_tensor(use)] == 0).sum()) == 0 or int((S.half[torch.as_tensor(use)] == 1).sum()) == 0:
            row["resolution_a"] = None
            table.append(row)
            maps.append(None)
            continue
        h1v, h2v = tf.reconstruct_halves(S, c, s.sym, use=use, dev=dev)
        h1, h2 = h1v.real(), h2v.real()
        me = {}                                    # (the class's mask-edge check: its row and a warning)
        f_c, r_c = write_class_fsc(job, k + 1, h1, h2, fmask, box_a, f"{job.name} · class {k + 1} · {nk:,} particles",
                                   mask_edge=me, log=log)
        row.update(me.get("numbers") or {})
        if me.get("warning"):
            edge_warn.append(f"class {k + 1}: {me['warning']}")
        avg = 0.5 * (h1 + h2)
        for nm, v in ((f"class{k + 1:02d}_map_nomask.mrc", avg), (f"class{k + 1:02d}_map.mrc", avg * fmask),
                      (f"class{k + 1:02d}_half1_unfil.mrc", h1), (f"class{k + 1:02d}_half2_unfil.mrc", h2),
                      (f"class{k + 1:02d}_mask.mrc", fmask)):
            ab._save_mrc(job.out(nm), v, apix)
        row["resolution_a"] = round(float(r_c), 2)
        table.append(row)
        maps.append(avg.cpu().numpy())
        log(f"[tomo class3d] class {k + 1}: {nk:,} particles ({row['share']:.1%}), {r_c:.2f} Å (corrected, "
            f"{'mask' if mask is not None else 'sphere'})")
        del h1v, h2v, h1, h2, avg
    ab._save_mrc(job.out("mask.mrc"), fmask, apix)
    big = int(np.argmax([r["particles"] for r in table]))
    if maps[big] is not None:
        ab._save_mrc(job.out("map.mrc"), torch.as_tensor(maps[big]) * fmask.cpu(), apix)
        ab._save_mrc(job.out("map_nomask.mrc"), torch.as_tensor(maps[big]), apix)
    # ---- poses with the class, the figure
    tf.save_poses(project, job, S, None, extra=dict(cls=cls.astype(np.int16),
                                                    max_post=post.max(1).values.numpy().astype(np.float32)), log=log)
    try:
        from .plots_tomo_refine import tomo_classes_figure
        tomo_classes_figure(job.out("classes.png"), maps, table, apix, title=f"{job.name} · {S.n:,} particles")
    except Exception as e:                                       # noqa: BLE001 - the figure is a convenience
        log(f"[tomo class3d] classes.png not drawn: {e!r}")
    summ = dict(**S.duplicates, classes=s.n_classes, class_table=table, class_history=out["history"], particles=int(S.n),
                res_compared_a=round(res_a, 2), sym=s.sym, apix=round(apix, 4), box=c,
                iterations=len(out["history"]), seconds=round(time.time() - t0, 1),
                **({"local_search": local_rec} if local_rec else {}), init=loc["init"],
                **({"variability_start": out["start"]} if out.get("start") else {}),
                map=project.rel(job.find("map.mrc")) if job.find("map.mrc") else None)
    if edge_warn:
        summ.setdefault("warnings", []).extend(edge_warn)
    if repro is not None:
        for d in repro["pairs"]:                   # (the class table's "Halves r": classstats.js)
            if d.get("cls"):
                table[d["cls"] - 1]["reproducibility_r"] = d["r"]
        summ["reproducibility"] = repro
        if repro["reproduced"] < 2:
            w = (f"the class differences did not come back when each half set was classified alone ({repro['reproduced']} "
                 f"of {len(repro['pairs'])} with r >= {REPRO_MIN:g}): these classes may split one population by noise")
            summ.setdefault("warnings", []).append(w)
            log(f"[tomo class3d] warning: {w}")
    tf._angle_warning(project, job, S, summ, log)    # (an extraction cut with strip-frame astigmatism angles)
    tf._not_assessed(summ)
    project.set_status(job, "finished", summ)
    release_cache()
    return summ

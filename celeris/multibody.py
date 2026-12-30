# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Multi-body refinement (RELION's MultiBody; Nakane et al. 2018): a particle of B rigid bodies (B >= 2, one mask each)
that move relative to each other. Every body gets its own pose per particle, found by a local search around the
consensus pose against that body's map, on the particle with the other bodies' projections (at their current poses)
subtracted; the bodies' half maps are reconstructed from the particles with the other bodies subtracted; then the
principal motions of the relative poses (PCA) and maps along them.

    r = multibody_refine(clf, idx, A, t, half, masks, res_start=12, n_iter=6)
    r.Q (n, B, 3, 3)   each body's rotation relative to the consensus, about the body's centre, in the map frame
    r.d (n, B, 3)      each body centre's displacement (A, map frame; the part seen in the image: A^T (dx, dy, 0))
    r.maps             per body the two half maps in the consensus frame (body at rest); r.res per body
    p = principal_motions(r)       components, variance shares, per-particle scores

Frames: body b's map is held centred on its mask's centre c_b (the map moved by -c_b, on the voxel grid, as
LocalRefine), so its rotations turn about c_b. Its pose in particle i is (A_ib, t_ib): the projection of the centred
map at A_ib shifted by t_ib (image shift, A); at the start A_ib = A_i and t_ib = t_i + (A_i c_b)_xy. The relative
rotation is Q_ib = A_i^T A_ib (the body turned by Q in the map frame about c_b: the volume point p goes to
c_b + Q (p - c_b)), the image displacement of its centre Delta_ib = t_ib - t_i - (A_i c_b)_xy = (A_i d_ib)_xy.

Each iteration (gold-standard halves throughout: a particle is compared with and reconstructed into its half's maps):
  E-step, per body b: residual r = x - sum_{b' != b} CTF P[V_b'](A_ib') e^{-2 pi i k.t_ib'}, masked by a soft circle
    (1.5 x the particle radius); candidates (2 n_local + 1)^3 rotations around A_ib (step halving each iteration)
    x a 3 x 3 grid of shifts (the step a turn of the body's radius gives); the score is the Gaussian log-likelihood
    sum_k w_k (2 Re(conj r_k m_k) - |m_k|^2) / sigma2_k (w_k = 2 off the x = 0 column of the half spectrum; sigma2 per
    shell from the residual of the full model last iteration), times the share of the box inside the circle (the
    mask correlates the Fourier components), plus the prior -angle^2 / 2 sigma_ang^2 - |Delta|^2 / 2 sigma_shift^2
    on the move from the consensus (RELION's body priors). All bodies are updated together (each against the others'
    poses of the previous iteration).
  M-step, per body: insert the particle minus the other bodies at the new poses (CTF x residual, CTF^2) at A_ib
    after undoing t_ib; solve (Wiener with the last FSC); the reference = the half map times the body's mask, FSC-
    weighted (sqrt(2 FSC / (1 + FSC))) and low-passed at its resolution (masked FSC, 0.143).
Start: half maps of the whole particle reconstructed at the consensus poses, each body's part cut out by its mask.

Masks: soft masks that together cover the particle and overlap a little at the joints (as RELION asks); the share of
the particle where their sum is above 1 is reported. Where masks overlap (overlap "exclusive", the default;
Nakane et al. 2018) only the parts of the other bodies outside a body's own mask are subtracted for it, so
every body's map holds all the density in its mask and the composite takes each overlap voxel from the body whose mask
is strongest there. The first version ("shared") subtracted the other bodies' whole masked maps: an overlap's density
was then split between the bodies, a split the data do not fix and each half set made differently - on EMPIAR-10180's
deposited masks (17.5 % overlap) the bodies' half maps disagreed at low resolution and every body but the core ended
worse than the consensus. Simulated pair overlapping by ~4 A, shared / exclusive: hinge r 0.974 / 0.987, median error
1.65 / 1.41 deg, B's map vs the truth 0.942 / 0.954, the composite about the hinge 0.965 / 0.928.

What makes it work on real data (EMPIAR-10180, deposited masks CORE / FOOT / HELICASE / SF3b; numbers in
multibody_refine's docstring): the exclusive overlap; body priors that start narrow and are
learned (prior); the posterior-mean pose (pose); each half set's poses re-centred on the consensus every iteration
(regauge); the log-likelihood counted once per independent coefficient (ll_weight); references low-passed at the
finest body's resolution, not at each body's own unstable FSC crossing; and the held-out rule (accept): a body keeps
its own poses only if poses found from one half of the image frequencies explain the other half better than the
consensus pose.

Validated on simulated particles (tests/test_wph_multibody.py, 2,000 particles, box 64, CTF, noise): body B turned
about a hinge axis 30 A from its centre by a known angle per particle (uniform -20 .. 20 deg). Recovered angle about
the hinge vs the truth: r = 0.980, slope 0.98, median error 1.45 deg (1.95 deg off the axis); body A (given its true
poses) drifts by 1.3 deg (median, search noise); the first principal motion is the hinge (89 % of the variance, its
scores |r| = 0.98 with the angle); B's map vs the true B at 12-8 A: FSC 0.95, the consensus map's 0.48. Body A's
masked resolution is a little worse than the consensus's in the same mask (8.4 vs 7.7 A: the drift above); the masked
FSC of B in its own mask is not a fair measure here (the mask's edge reaches A's sharp density).
Memory: per body two pad-2 reference Volumes (64 b^3 bytes each) and, during the reconstruction, two more with their
accumulators (160 b^3 each): ~450 b^3 bytes per body (B bodies: ~450 B b^3), i.e. 3.6 GB per body at working box 200
and 7.5 GB at 256 (two bodies: 7.2 / 15 GB); a lower max_res_a gives a smaller working box.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import torch

from . import gpu
from .jobspec import params_of, settings_of
from .maputil import resolution_from_fsc
from .refinecore import RefineCore
from .project import Job, Project, logged, put_json


# --------------------------------------------------------------------------------------------- geometry
def rotvec(R: torch.Tensor) -> torch.Tensor:
    """Rotation vectors (axis x angle, rad) of rotations (n, 3, 3) (double precision; stable near 0 and 180 deg)."""
    R = gpu.exact(R)                                  # (on the CPU for MPS)
    tr = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    ang = torch.arccos(((tr - 1) / 2).clamp(-1, 1))
    w = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    s = torch.sin(ang)
    small = s.abs() < 1e-6
    v = torch.where(small[:, None], 0.5 * w, w * (ang / (2 * s.clamp_min(1e-12)))[:, None])
    near_pi = (ang > math.pi - 1e-3)
    if near_pi.any():                                  # axis from the symmetric part
        for i in torch.nonzero(near_pi).squeeze(1).tolist():
            M = 0.5 * (R[i] + torch.eye(3, dtype=R.dtype, device=R.device))
            k = int(torch.argmax(M.diagonal()))
            ax = M[:, k] / M[k, k].clamp_min(1e-12).sqrt()
            v[i] = ax / ax.norm() * ang[i]
    return v


def from_rotvec(v: torch.Tensor) -> torch.Tensor:
    """Rotations (n, 3, 3) from rotation vectors (n, 3) (rad)."""
    v = gpu.exact(v)                                  # (on the CPU for MPS)
    ang = v.norm(dim=1)
    ax = v / ang.clamp_min(1e-12)[:, None]
    K = torch.zeros(len(v), 3, 3, dtype=v.dtype, device=v.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    K = K - K.transpose(1, 2)
    s, c = ang.sin()[:, None, None], ang.cos()[:, None, None]
    return torch.eye(3, dtype=v.dtype, device=v.device)[None] + s * K + (1 - c) * (K @ K)


def mask_centre_vox(mask: torch.Tensor) -> tuple[int, int, int]:
    """The mask-weighted centre, rounded to a voxel: (z, y, x) offsets from the box centre."""
    m = mask.clamp(0, 1).float()
    b = m.shape[0]
    r = torch.arange(b, device=m.device, dtype=torch.float32) - b // 2
    w = m.sum().clamp_min(1e-12)
    return (int(round(float((m.sum((1, 2)) * r).sum() / w))), int(round(float((m.sum((0, 2)) * r).sum() / w))),
            int(round(float((m.sum((0, 1)) * r).sum() / w))))


def _roll(v: torch.Tensor, c_vox, sign: int = -1) -> torch.Tensor:
    return torch.roll(v, shifts=tuple(sign * int(x) for x in c_vox), dims=(0, 1, 2))


# --------------------------------------------------------------------------------------------- class-seeded start
def _turned(V: torch.Tensor, Q: torch.Tensor, piv_vox: torch.Tensor) -> torch.Tensor:
    """V (n, n, n) turned by each Q (J, 3, 3) about piv_vox (x y z, voxels from the box centre): out_j(x) =
    V(Q_j^T (x - p) + p), trilinear (voltools.transform_map's convention, batched)."""
    import torch.nn.functional as F
    n = V.shape[0]
    c = torch.arange(n, device=V.device, dtype=torch.float32) - n // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    X = torch.stack([x, y, z], -1).reshape(-1, 3) - piv_vox[None]
    g = (X[None] @ Q + piv_vox[None, None] + n // 2 + 0.5) / n * 2 - 1
    return F.grid_sample(V[None, None].expand(len(Q), -1, -1, -1, -1), g.reshape(len(Q), n, n, n, 3),
                         align_corners=False, padding_mode="zeros")[:, 0]


def seed_register(T: torch.Tensor, M: torch.Tensor, G: torch.Tensor, piv_vox: torch.Tensor, max_deg: float = 20.0,
                  max_shift_vox: float = 6.0, steps=((5.0, None), (2.0, 2), (1.0, 1))) -> dict:
    """Rigid fit of a body (template T with its soft mask M) into a map G on one grid: the turn Q about piv_vox and
    the shift d (voxels, x y z) for which the moved body, out(x) = T(Q^T (x - p - d) + p), correlates best with G
    inside the moved mask (mask-weighted, mean-free correlation; every shift of a turn at once by FFT). steps: (step
    deg, n) levels on a rotation-vector grid - the first over every vector up to max_deg, the next +-n steps around
    the best. Returns Q (3, 3), d (3,), score, score0 (the body where it is: Q = 1, d = 0)."""
    dev = T.device
    n = T.shape[0]
    Tm = T * M
    sm = float(M.sum())
    if not sm > 1e-6:                                   # an empty mask holds no body to fit
        return dict(Q=torch.eye(3, device=dev), d=torch.zeros(3, device=dev), score=0.0, score0=0.0)
    FG, FG2 = torch.fft.rfftn(G), torch.fft.rfftn(G * G)
    s = int(max(1, min(n // 2 - 1, round(max_shift_vox))))
    ix = torch.cat([torch.arange(0, s + 1), torch.arange(n - s, n)]).to(dev)
    off = torch.where(ix > n // 2, ix - n, ix).float()                     # the shift each kept index stands for

    def scores(Qs):
        best, arg = [], []
        per = max(1, int(6e7 // (n ** 3)))
        for j0 in range(0, len(Qs), per):
            Qj = Qs[j0:j0 + per]
            Tr, Mr = _turned(Tm, Qj, piv_vox), _turned(M, Qj, piv_vox)
            sT, sM = Tr.sum((1, 2, 3)), Mr.sum((1, 2, 3)).clamp_min(1e-6)
            vT = (_turned(Tm * T, Qj, piv_vox).sum((1, 2, 3)) - sT ** 2 / sM).clamp_min(1e-30)
            FT, FM = torch.conj(torch.fft.rfftn(Tr, dim=(1, 2, 3))), torch.conj(torch.fft.rfftn(Mr, dim=(1, 2, 3)))

            def cut(F_):
                c_ = torch.fft.irfftn(F_, s=(n, n, n), dim=(1, 2, 3))
                return c_[:, ix][:, :, ix][:, :, :, ix]
            c1, c2, c3 = cut(FT * FG[None]), cut(FM * FG[None]), cut(FM * FG2[None])
            cov = c1 - sT[:, None, None, None] * c2 / sM[:, None, None, None]
            vG = (c3 - c2 ** 2 / sM[:, None, None, None]).clamp_min(1e-30)
            # the square roots multiplied, not the variances (two at the floor made 1e-60 = 0 in float32); a window
            # or a turned template without measurable variance correlates with nothing: score 0
            sc = cov / (torch.sqrt(vT)[:, None, None, None] * torch.sqrt(vG))
            sc = torch.where((vG > 1e-30) & (vT > 1e-30)[:, None, None, None], sc, torch.zeros_like(sc))
            v, i = sc.reshape(len(Qj), -1).max(1)
            best.append(v)
            arg.append(i)
            del Tr, Mr, FT, FM, c1, c2, c3, cov, vG, sc
        return torch.cat(best), torch.cat(arg)

    eye = torch.eye(3, device=dev)[None]
    # the body where it is: the correlation at no turn and no shift
    c0 = float((Tm * G).sum() - Tm.sum() * (M * G).sum() / sm)
    vt0 = float(((Tm * T).sum() - Tm.sum() ** 2 / sm).clamp_min(1e-30))
    vg0 = float(((M * G * G).sum() - (M * G).sum() ** 2 / sm).clamp_min(1e-30))
    s0 = c0 / (math.sqrt(vt0) * math.sqrt(vg0)) if vt0 > 1e-30 and vg0 > 1e-30 else 0.0
    Qb, db, sb = eye[0], torch.zeros(3, device=dev), s0
    for li, (step, nl) in enumerate(steps):
        if li == 0:
            m_ = int(math.floor(max_deg / step))
            a = torch.arange(-m_, m_ + 1, dtype=torch.float32) * math.radians(step)
            rv = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
            rv = rv[rv.norm(dim=1) <= math.radians(max_deg) + 1e-6]
        else:
            a = torch.arange(-nl, nl + 1, dtype=torch.float32) * math.radians(step)
            rv = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
        Qs = from_rotvec(rv).float().to(dev) @ Qb[None]
        v, i = scores(Qs)
        j = int(v.argmax())
        if float(v[j]) > sb:
            m3 = len(ix)
            k = int(i[j])
            iz, iy, ixx = k // (m3 * m3), (k // m3) % m3, k % m3
            Qb, sb = Qs[j], float(v[j])
            db = torch.stack([off[ixx], off[iy], off[iz]])
    return dict(Q=Qb, d=db, score=sb, score0=s0)


def group_labels(z: np.ndarray, k: int) -> np.ndarray:
    """k groups of equal size (n,) from the rows of z (n, d), by recursive cuts: a set to be split into k groups is cut
    along the coordinate it is widest in (its 10-90 % range, in the coordinates' own units: a latent job's larger
    motions are cut first) at the quantile that leaves k // 2 groups' worth of particles on one side, and each side is
    cut the same way. One coordinate: k quantile bins (k 3 of a +-40 deg hinge: means -27, 0, 27 deg; halving the
    largest group instead gave 500 / 500 / 1,000 of 2,000, the last smeared over 40 deg and never fitted). k-means of
    such coordinates can make one group of half the particles and several small ones - a half set's map of a few dozen
    particles holds no body to fit; equal cuts keep every group's
    maps usable and still order the particles along the directions they vary in."""
    z = np.asarray(z, np.float64)
    lab = np.zeros(len(z), np.int64)
    todo, nxt = [(np.arange(len(z)), max(1, int(k)), 0)], 1
    while todo:
        m, kk, g = todo.pop()
        if kk < 2 or len(m) < 2:
            continue
        zz = z[m]
        a = int(np.argmax(np.percentile(zz, 90, axis=0) - np.percentile(zz, 10, axis=0)))
        order = np.argsort(zz[:, a], kind="stable")
        k1 = kk // 2
        cut = int(round(len(m) * k1 / kk))
        lo, hi = m[order[:cut]], m[order[cut:]]
        lab[hi] = nxt
        todo += [(lo, k1, g), (hi, kk - k1, nxt)]
        nxt += 1
    return lab


def seed_labels(project, latent, uids, groups: int, log=print) -> tuple[np.ndarray, dict]:
    """Conformational groups for a class-seeded start: equal groups (group_labels) of the particles' coordinates in a
    latent job (Modes3D or ModeMaps of the same particles), by uid. The reproducible coordinates where the job says which are
    (Modes3D: half-set |cc| >= modes.REPRODUCIBLE), else all of them. Returns labels (n,) (-1: a particle the latent
    job does not hold) and what was used. The grouping is made from both half sets together."""
    from . import latent as lt
    lj = project.job(latent)
    prov = lt.provider_of(lj)
    pts = lt.points(project, lj)
    if hasattr(prov, "axes"):
        axes = prov.axes(project, lj)
    else:                                   # (a provider without axes(): its axes are in the page's info)
        inf = prov.info(project, lj)
        axes = inf.get("axes") or [c for c in inf.get("columns", []) if c.get("kind") == "latent"]
    keys = [a["key"] for a in axes if a.get("key") in pts]
    rep = [a["key"] for a in axes if a.get("key") in pts and a.get("reproducible")]
    use = rep or keys
    if not use:
        raise ValueError(f"{lj.name}: no coordinates to group the particles by (class-seeded start)")
    z = np.stack([np.asarray(pts[k_], np.float64) for k_ in use], 1)
    luid = np.asarray(pts["uid"], np.int64)
    ok = np.isfinite(z).all(1)
    k = int(max(2, min(int(groups), ok.sum() // 600)))
    lab_l = np.full(len(luid), -1, np.int64)
    lab_l[ok] = group_labels(z[ok], k)
    order = np.argsort(luid)
    uids = np.asarray(uids, np.int64)
    pos = np.clip(np.searchsorted(luid[order], uids), 0, len(luid) - 1)
    hit = luid[order][pos] == uids
    lab = np.where(hit, lab_l[order][pos], -1)
    info = dict(job=lj.name, coordinates=use, reproducible_only=bool(rep), groups=k,
                sizes=[int((lab == j).sum()) for j in range(k)], without_group=int((lab < 0).sum()))
    log(f"[multibody] class-seeded start: {k} equal groups by quantile cuts of {len(use)} coordinate(s) of {lj.name} "
        f"({', '.join(use)}{'' if rep else '; none marked reproducible: all used'}): "
        + ", ".join(str(v) for v in info["sizes"]) + f" particles; {info['without_group']} without a group")
    return lab, info


# --------------------------------------------------------------------------------------------- refinement
@dataclass
class MultiBodyResult:
    A: torch.Tensor                 # (n, B, 3, 3) body poses (projection of the body-centred map)
    t: torch.Tensor                 # (n, B, 2) body image shifts (A)
    Q: torch.Tensor                 # (n, B, 3, 3) relative rotations (map frame, about each body's centre)
    d: torch.Tensor                 # (n, B, 3) body centre displacements (A, map frame, the part seen in the image)
    maps: list                      # per body [half1, half2] real maps (consensus frame, body at rest), masked
    maps_unmasked: list             # the same without the body mask
    masks: list                     # per body the mask (consensus frame)
    centres_a: np.ndarray           # (B, 3) body centres (x, y, z, A from the box centre)
    fsc: list                       # per body the masked FSC of the final half maps
    res: list                       # per body resolution (A, masked FSC 0.143)
    consensus: list                 # [half1, half2] of the whole particle at the consensus poses
    history: list = field(default_factory=list)
    box: int = 0
    box_a: float = 0.0
    score: torch.Tensor | None = None   # (n, B) log-likelihood of each body at its final pose
    split: list | None = None       # [(Q, d), (Q, d)]: the poses found again on two disjoint halves of the image
                                    # frequencies (motion_check), for motion_reliability
    scale: torch.Tensor | None = None   # (n,) per-particle contrast scale (particle_scale; None: off)
    reverted: list = field(default_factory=list)    # bodies (0-based) put back at the consensus poses (accept "held_out")
    held_out: dict | None = None    # per body the held-out gain of its own poses over the consensus pose and its z
    seed: dict | None = None        # the class-seeded start (seed_groups): groups, rounds, fits kept, turns


PRIOR_START_DEG = 1.5       # multibody_refine prior "learned": each body's first prior width on its turn (deg) and on its
PRIOR_START_A = 1.5         # centre's shift (A) from the consensus, and the least width the update may reach
PRIOR_MIN_DEG = 0.3
HELD_OUT_Z = 3.0            # accept "held_out": the least z of a body's held-out gain for it to keep its own poses


def multibody_refine(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, half: torch.Tensor, masks: list,
                     n_iter: int = 6, res_start: float = 12.0, step_start: float = 0.0, step_min: float = 1.0,
                     n_local: int = 2, sigma_ang: float = 10.0, sigma_shift_a: float = 0.0, max_res_a: float = 0.0,
                     batch: int = 0, motion_check: bool = True, ref_prior=None, local_reg: bool = False,
                     local_reg_opts: dict | None = None, particle_scale: bool = False, pose: str = "mean",
                     shift_step_res: float = 0.25, marginalize: int = 8, ll_weight: str = "true",
                     prior: str = "learned", accept: str = "held_out", overlap: str = "exclusive",
                     pivot: str = "centre", boot_iters: int = 0, boot_res_a: float = 15.0, boot_step: float = 4.0,
                     boot_local: int = 4, boot_pose: str = "mean", seed_groups=None, seed_res_a: float = 15.0,
                     seed_rounds: int = 2, seed_max_deg: float = 20.0, seed_max_shift_a: float = 30.0,
                     seed_gain: float = 0.01, log=print) -> MultiBodyResult:
    """Multi-body refinement of the particles idx (host indices of clf, loaded with image_mask_a=-1: unmasked images)
    from consensus poses A (n, 3, 3), t (n, 2) (A), gold-standard halves half (n,) 0/1, and body masks (B tensors on
    clf's working box, consensus frame). Returns a MultiBodyResult.
    The refinement core's reference options act on every body's references (each half's own, from the second
    iteration on; the references are also what is subtracted for the other bodies): ref_prior (refine_particles' hook:
    density modification with the body's mask as the envelope), local_reg (localreg.local_regularise, noise from the
    FSC inside the body); particle_scale: one contrast scale per particle for all its bodies, fitted every iteration
    from the particle against the sum of its bodies' models (median 1 per half set).
    pose "mean" (default): each body's new pose is the posterior mean over the searched grid (likelihood x prior:
    rotation vectors and shifts averaged with the candidates' probabilities), not the best candidate ("max", the first
    version). Where the images do not determine a body's pose the mean stays at the grid's centre, so the pose does
    not walk off by a random grid step each iteration; where they do, it lies between grid points. shift_step_res:
    the shift grid's step is at most this share of the alignment resolution (the step a turn of the body's radius
    gives was 4.3 A for the spliceosome's bodies at 6.8 A - one noisy step blurred the body; 0: the step from the body's radius alone).
    marginalize K > 0: each body's half maps are made from every particle at its K most probable rotations of the
    search, weighted by their probability (each with its own mean shift), as the marginalised update of Nakane et al.
    2018 (their Eq. 6); 0: at the one pose. A body the images hardly fix (a blurred, mobile one) then keeps its
    consensus-like map and sharpens as its poses become determined; inserted at one noisy pose per particle it blurred
    further every iteration (EMPIAR-10180 SF3b: 8.8 -> 14.7 A in two iterations at 139k particles, 8.9 -> 19 A at 20k).
    prior "learned" (default): each body's prior widths start narrow (PRIOR_START_DEG / PRIOR_START_A: about the
    consensus poses' own accuracy) and are re-estimated every iteration from the particles' posteriors (the EM update
    of a Gaussian's variance: the mean posterior second moment of the turn and of the shift from the consensus), never
    above sigma_ang / sigma_shift_a. A body whose pose the images do not determine then stays at the consensus (its
    posterior is its prior); one that moves widens its own prior. "fixed": sigma_ang / sigma_shift_a as given, for all
    bodies and iterations (the first version; RELION's): with 10 deg and a body the images hardly fix, the search
    spread its poses over the whole grid and its map collapsed (EMPIAR-10180 SF3b, above).
    accept "held_out" (default, needs motion_check): a body keeps its own poses only if the poses found again from
    one half of the image frequencies explain the other half better than the consensus pose (z >= HELD_OUT_Z over the
    particles); a body that fails is put back at the consensus poses and every body rebuilt once - it ends where the
    consensus left it instead of worse (EMPIAR-10180, 20k particles at 6.8 A: helicase 6.97 -> 8.6 A and SF3b 8.9 ->
    20 A without the rule). "always": every body keeps its poses (the first version).
    overlap "exclusive" (default; Nakane et al. 2018: "only non-overlapping parts of other bodies are subtracted"):
    for body k the other bodies' models are made from their maps outside k's mask, so the density where masks overlap
    stays in the image and belongs wholly to the body being scored and rebuilt; every body's map then holds all the
    density in its mask. "shared" (the first version): the other bodies' whole masked maps are subtracted and an
    overlap's density is split between the bodies - a split the data do not fix, different in each half set: with
    masks overlapping 17.5 % (EMPIAR-10180's deposited ones) the bodies' half maps disagreed at low resolution (SF3b
    FSC 20-10 A -0.06 to 0.06 where the consensus has 0.41).
    pivot "interface": the search's rotations turn a body about its interface with the other bodies (the centroid
    of its mask's overlap with theirs; a body without overlap: its centre), not about its own centre - a body hinged
    on its neighbour then needs no centre shift of lever x angle, which the 5 x 5 shift grid cannot follow (a 100 A
    lever turned 10 deg moves the centre 17 A); the shift prior is on the pivot's displacement. "centre": about the
    body's centre (before).
    boot_iters > 0: that many first iterations at boot_res_a (A) with the step fixed at boot_step (deg) and
    (2 boot_local + 1)^3 rotations (+- boot_local x boot_step), the priors starting at sigma_ang / sigma_shift_a
    (learned from there): a body that moves by more than the fine search's reach is found before the fine
    iterations (EMPIAR-10180 SF3b: its posterior at the fine steps was flat over ~1,000 poses of a +-4.5 deg grid
    against its smeared consensus density, and it stayed at the consensus). boot_pose: the pose taken in them.
    seed_groups (n,) int labels (-1: none), the class-seeded start: a body the consensus map hardly holds (a mobile
    one: its density is smeared over its range) gives a per-particle search nothing to align to, however wide. The
    particles are grouped by conformation beforehand (the caller's labels: seed_labels, from a latent job's coordinates);
    each group's half maps are reconstructed at the consensus poses to seed_res_a; each body (its consensus density
    in its mask, of the same half set) is fitted rigidly into each group's map (seed_register: turns up to
    seed_max_deg about the body's pivot, shifts up to seed_max_shift_a), a fit kept only where its correlation
    exceeds the unmoved body's by seed_gain; every particle starts each body at its group's fit, the bodies are
    rebuilt from those poses, and (seed_rounds 2) the rebuilt bodies are fitted into the group maps once more. The
    priors are centred on the seeded poses and the searches go on from them (the motion check's too). Each half
    set's fits use its own maps; the grouping itself comes from both half sets (the caller records that).
    ll_weight "true": the log-likelihood counts every independent Fourier coefficient once (the x = 0 column of the
    half spectrum holds each coefficient and its mate: half); "double" = the first version, which counted them twice -
    posteriors twice too sharp and the priors half as strong as stated."""
    from .abinitio import (Volume, _apply_ref_prior, _regularise_solve, corrected_masked_fsc, fsc_maps, keep_fsc_info,
                           local_rotations,
                           mask_diameter, rotz)
    from .engine import TWO_PI, ctf_2d, freqs, gpu_free, soft_circle
    t_start = time.perf_counter()
    dev, box_a, b = clf.dev, clf.box_a, clf.bmax
    apix = box_a / b
    n, B = len(idx), len(masks)
    if B < 2:
        raise ValueError("multi-body refinement needs at least two bodies (masks)")
    A, t, half = A.float().to(dev), t.float().to(dev), half.long().to(dev)
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    sh_idx = torch.round(kr).long().clamp(max=b // 2)
    nsh = b // 2 + 1
    ph = TWO_PI / box_a
    wcol = torch.where(fx == 0, 1.0, 2.0).to(dev)[None, :].expand(b, -1)       # half-spectrum multiplicity
    if ll_weight == "true":             # the log-likelihood of independent coefficients: |r - m|^2 / sigma2 each, once
        wcol = wcol * 0.5
    circ = soft_circle(b, min(b / 2 - 1, 1.5 * clf.radius_a / apix), 0.05 * b, dev)
    ll_scale = float(circ.mean())
    masks = [torch.as_tensor(m).float().to(dev).clamp(0, 1) for m in masks]
    over = float((torch.stack(masks).sum(0) > 1.05).float().mean() / torch.stack(masks).amax(0).gt(0.5).float().mean())
    cvox = [mask_centre_vox(m) for m in masks]
    # the start references are cut from one consensus map: where masks overlap (sum > 1) the shared density would be
    # in two references and subtracted twice, so they are cut with partition-of-unity weights M_k / max(1, sum M)
    # (later references come from the residuals, which hold only each body's share: plain masks)
    msum = torch.stack(masks).sum(0)
    w_start = [m / msum.clamp_min(1.0) for m in masks]
    del msum
    cen = torch.tensor([[c[2], c[1], c[0]] for c in cvox], dtype=torch.float32, device=dev) * apix   # (B, 3) x y z A
    radius = []
    for m, c in zip(masks, cen):
        r_ = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
        z_, y_, x_ = torch.meshgrid(r_, r_, r_, indexing="ij")
        dd = torch.sqrt((x_ * apix - c[0]) ** 2 + (y_ * apix - c[1]) ** 2 + (z_ * apix - c[2]) ** 2)
        radius.append(float(dd[m > 0.5].max()) if bool((m > 0.5).any()) else 20.0)
    sigma_shift = sigma_shift_a or 3.0 * apix
    learn = str(prior) == "learned"
    wide = boot_iters > 0               # (the start stage begins at the widths given, the fine one at the learned ones)
    sig_a = torch.full((B,), min(PRIOR_START_DEG, sigma_ang) if (learn and not wide) else float(sigma_ang), device=dev)
    sig_s = torch.full((B,), min(PRIOR_START_A, sigma_shift) if (learn and not wide) else float(sigma_shift), device=dev)
    # the pivot each body's search rotations turn about (x y z, A from the box centre): its interface with the others
    piv = cen.clone()
    if str(pivot) == "interface":
        r_ = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
        for k in range(B):
            w_ = masks[k] * torch.stack([m for j_, m in enumerate(masks) if j_ != k]).sum(0).clamp(0, 1)
            tot_ = float(w_.sum())
            if tot_ >= max(64.0, 0.002 * float(masks[k].sum())):
                piv[k] = torch.stack([(w_.sum((0, 1)) * r_).sum(), (w_.sum((0, 2)) * r_).sum(),
                                      (w_.sum((1, 2)) * r_).sum()]) / tot_ * apix
        del r_
    lever = cen - piv                                   # (B, 3) each body's centre from its pivot
    log(f"[multibody] {n:,} particles, {B} bodies: centres (A) " + "; ".join(
        f"{i + 1}: ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f}) r {radius[i]:.0f}" for i, c in enumerate(cen.tolist()))
        + f"; box {b} at {apix:.2f} A; masks overlap {over * 100:.1f}% of the particle"
        + ("; pivots " + ", ".join(f"{float(v.norm()):.0f}" for v in lever) + " A from the centres"
           if str(pivot) == "interface" else ""))

    def fetch(sel):
        j = idx[sel.cpu()]
        x = clf._fetch(j, dev, b)
        ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a)
        return x, ctf

    def shift_ph(tt):
        return torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))

    # images times the soft circle. The E-step's B + 1 windows per chunk (x - all, x - the others per body) are ~1 % of
    # its time (box 128-256, 2-3 bodies); windowing x and each model once instead is as many transforms
    def masked(xs):
        return torch.fft.rfft2(torch.fft.irfft2(xs, s=(b, b), norm="forward") * circ, norm="forward")

    per = batch or int(max(16, min(512, 0.05 * gpu_free(dev) / (b * (b // 2 + 1) * 8 * (B + 6)))))

    def reconstruct(Ab, tb, refs, prev_fsc, whole=False, marg=None):
        """Half maps per body (body frame), from the particles minus the other bodies (refs: their references; None
        with whole=True: the whole particle at the consensus pose, one 'body')."""
        nb = 1 if whole else B
        vols = [[Volume(b, dev, spectrum=False), Volume(b, dev, spectrum=False)] for _ in range(nb)]
        for p0 in range(0, n, per):
            sel = torch.arange(p0, min(n, p0 + per), device=dev)
            x, ctf = fetch(sel)
            hh = half[sel]
            if whole:
                xs = x * torch.conj(shift_ph(t[sel])) * ctf
                for h in (0, 1):
                    s_ = torch.nonzero(hh == h).squeeze(1)
                    if len(s_):
                        vols[0][h].insert(xs[s_], (ctf * ctf)[s_], A[sel][s_], kmax=b / 2 - 1)
                continue
            cs = ctf * pscale[sel][:, None, None]                 # the particle's CTF times its contrast scale
            mods = _models(refs, Ab[sel], tb[sel], hh, cs)
            hs_ = [torch.nonzero(hh == h).squeeze(1) for h in (0, 1)]
            for k in range(B):
                rk0 = (x - _others(mods, k, Ab[sel], tb[sel], hh, cs)) * cs
                if marg is None:
                    rk = rk0 * torch.conj(shift_ph(tb[sel, k]))
                    for h in (0, 1):
                        if len(hs_[h]):
                            vols[k][h].insert(rk[hs_[h]], (cs * cs)[hs_[h]], Ab[sel][hs_[h], k], kmax=b / 2 - 1)
                    continue
                mR, mW, mT = marg
                for q in range(mW.shape[2]):            # the particle at each of its kept rotations, by probability
                    wq = mW[sel, k, q]
                    if float(wq.max()) < 1e-4:
                        continue
                    rk = rk0 * torch.conj(shift_ph(mT[sel, k, q])) * wq[:, None, None]
                    c2 = cs * cs * wq[:, None, None]
                    for h in (0, 1):
                        if len(hs_[h]):
                            vols[k][h].insert(rk[hs_[h]], c2[hs_[h]], mR[sel, k, q][hs_[h]], kmax=b / 2 - 1)
            del mods
        out = []
        for k in range(nb):
            for h in (0, 1):
                _regularise_solve(vols[k][h], 0.02, fsc=None if prev_fsc is None else prev_fsc[k])
                vols[k][h].free_acc()
            out.append([vols[k][0].real(), vols[k][1].real()])
            vols[k] = None
        return out

    def _others(mods, k, Ab_, tb_, hh, ctf):
        """The other bodies' models as body k sees them: their plain models (overlap "shared", or no overlap with k),
        else the ones of their maps outside k's mask (subrefs)."""
        out = 0
        for bp in range(B):
            if bp == k:
                continue
            V = None if subrefs is None else subrefs[k][bp]
            if V is None:
                out = out + mods[bp]
                continue
            P = torch.empty((len(hh), b, b // 2 + 1), dtype=torch.complex64, device=dev)
            for h in (0, 1):
                s_ = torch.nonzero(hh == h).squeeze(1)
                if len(s_):
                    P[s_] = V[h].project(Ab_[s_, bp])
            out = out + P * ctf * shift_ph(tb_[:, bp])
        return out

    def _full(mods, Ab_, tb_, hh, ctf):
        """The whole particle's model (the noise spectrum, the particle scale): body 1 and the others as it sees them."""
        return mods[0] + _others(mods, 0, Ab_, tb_, hh, ctf)

    def make_sub(src, res_, f_, start=False):
        """subrefs[k][b']: body b''s references outside body k's mask (None: no overlap, or overlap "shared")."""
        if str(overlap) != "exclusive":
            return None
        pairs = [(k, bp) for k in range(B) for bp in range(B) if bp != k and float((masks[bp] * masks[k]).sum()) >= 1.0]
        vpad = 2 if 64.0 * (2 * b) ** 3 / 8 * 2 * len(pairs) < 0.3 * gpu_free(dev) else 1
        out = [[None] * B for _ in range(B)]
        for k, bp in pairs:
            out[k][bp] = make_refs(src[bp], bp, res_[bp], f_[bp], start=start, mask=masks[bp] * (1 - masks[k]), vpad=vpad)
        return out

    def _models(refs, Ab_, tb_, hh, ctf):
        """CTF-modulated, shifted projections of every body at its pose, each particle with its half's references."""
        out = []
        for k in range(B):
            P = torch.empty((len(hh), b, b // 2 + 1), dtype=torch.complex64, device=dev)
            for h in (0, 1):
                s_ = torch.nonzero(hh == h).squeeze(1)
                if len(s_):
                    P[s_] = refs[k][h].project(Ab_[s_, k])
            out.append(P * ctf * shift_ph(tb_[:, k]))
        return out

    def make_refs(maps_k, k, res_k, f_k, start=False, it=0, improve=False, mask=None, vpad=2, rnd=None):
        """Body-frame references [half0, half1]: masked (start: partition-of-unity weights), FSC-weighted, low-passed
        at res_k. improve (the references a body's own poses are scored against; never the ones subtracted for the
        other bodies, which stay the plain maps - density-modified maps there broke the subtraction: simulated hinge
        r 0.98 -> 0.61): with ref_prior / local_reg each half's map through the hook (its returned per-shell curve
        then weights it) and / or regularised region by region instead of by the FSC weight."""
        if mask is None:            # (overlap "exclusive": the plain mask from the start - nothing is split)
            mask = w_start[k] if (start and str(overlap) != "exclusive") else masks[k]
        mk = _roll(mask, cvox[k])
        # low-passed at the finest body's resolution, each body weighted by its own FSC below it: not at the body's own
        # FSC crossing - a mobile body's FSC lies along the threshold for many shells, its crossing jumped between
        # iterations (EMPIAR-10180 SF3b: 15, 22, 6.6 A in three iterations) and a reference cut at 22 A lost the body
        kc = box_a / (res_k if start else min(res_k, res_low[0]))
        kk = torch.arange(nsh, device=dev, dtype=torch.float32)
        low = 0.5 + 0.5 * torch.cos(math.pi * ((kk - kc) / 3).clamp(0, 1))

        def weight(curve):
            flt = torch.ones(nsh, device=dev)
            if curve is not None:
                ff = torch.as_tensor(curve, dtype=torch.float32, device=dev)[:nsh].clamp(0, 1).nan_to_num(0)
                flt = torch.zeros(nsh, device=dev)
                flt[:len(ff)] = torch.sqrt(2 * ff / (1 + ff))
            return flt * low

        hr, hp, hw = list(maps_k), list(maps_k), [None, None]
        improve = improve and not start and f_k is not None
        if improve and ref_prior is not None:
            # (body / round: the application's labels - each call is computed afresh from this body's maps; the
            # body's mask is fixed geometry, the particle diameter the configured one)
            hp, hw, _ = _apply_ref_prior(ref_prior, hr, it, dict(stage="half", mask=masks[k], fsc=f_k, res=res_k,
                                                                 apix=apix, box_a=box_a, k_al=kc, body=k + 1,
                                                                 round=rnd, fixed_mask=masks[k],
                                                                 diameter_a=float(mask_diameter(clf))))
        refs = []
        for h in (0, 1):
            x, flt = hp[h], weight(hw[h] if hw[h] is not None else f_k)
            if improve and local_reg:
                from . import localreg as lreg
                lro = {k_: v_ for k_, v_ in (local_reg_opts or {}).items() if k_ not in ("noise_region", "stats", "mask_floor")}
                x = lreg.local_regularise(hp[h], apix, res_k, h=hr[h], mask=None, fsc=f_k,
                                          weights=None if hw[h] is f_k else hw[h],
                                          k_top=min(b / 2, 1.25 * kc), diameter_a=mask_diameter(clf), **lro)
                flt = low                                   # (its gains replace the FSC weight)
            V = Volume(b, dev, pad=vpad, grid_correct=vpad == 1)
            V.set_real(_roll(x, cvox[k]) * mk)
            V.filter_shells(flt)
            refs.append(V)
        return refs

    # ---- start: the whole particle at the consensus poses, cut into bodies
    cons = reconstruct(None, None, None, None, whole=True)[0]
    f_cons = fsc_maps(cons[0], cons[1])
    pscale = torch.ones(n, device=dev)                  # per-particle contrast scale (particle_scale), all bodies
    res = [max(res_start, resolution_from_fsc(f_cons, box_a, rule="first_below"))] * B    # (alignment control)
    maps = [[cons[0] * masks[k], cons[1] * masks[k]] for k in range(B)]       # consensus frame
    fscs = [None] * B
    subrefs = None
    refs = [make_refs([cons[0], cons[1]], k, res[k], f_cons, start=True) for k in range(B)]
    subrefs = make_sub([[cons[0], cons[1]]] * B, res, [f_cons] * B, start=True)
    import os
    if os.environ.get("CELERIS_MB_START_REFS"):
        # diagnostic (not a setting; the half sets then share their start): each body's first reference from a given
        # map (one .mrc per body, comma-separated, consensus frame, body at rest) instead of the consensus map's part
        # in its mask - does the search recover a body when its reference is good?
        from .jobs import map_to_box
        from .maputil import read_mrc
        given = []
        for k, f_ in enumerate(os.environ["CELERIS_MB_START_REFS"].replace(":", ",").split(",")):
            v_ = torch.as_tensor(map_to_box(*read_mrc(f_.strip()), b, apix)).float().to(dev)
            c_ = 0.5 * (cons[0] + cons[1])
            sc_ = float((v_ * c_ * masks[k]).sum() / (v_ * v_ * masks[k]).sum().clamp_min(1e-30))
            given.append([v_ * sc_, v_ * sc_])
            log(f"[multibody] diagnostic: body {k + 1} starts from {os.path.basename(f_.strip())} (scale {sc_:.3g})")
        subrefs = None
        refs = [make_refs(given[k], k, res[k], f_cons, start=True) for k in range(B)]
        subrefs = make_sub(given, res, [f_cons] * B, start=True)
        del given
    Ab = A[:, None].repeat(1, B, 1, 1)
    tb = t[:, None] + (A[:, None] @ cen[None, :, :, None])[..., :2, 0]
    # the priors' centres: the pose each body's prior is about (the consensus; with a class-seeded start the seeded
    # pose) and its pivot's image displacement there
    PA, P2 = Ab.clone(), torch.zeros(n, B, 2, device=dev)
    Ab0, tb0 = Ab, tb
    # noise per shell for the first scores: the residual of the start model on a share of the particles
    pw0, cnt0 = torch.zeros(nsh, device=dev), torch.zeros(nsh, device=dev)
    for p0 in range(0, min(n, 4 * per), per):
        sel = torch.arange(p0, min(n, p0 + per), device=dev)
        x, ctf = fetch(sel)
        rr = masked(x - _full(_models(refs, Ab[sel], tb[sel], half[sel], ctf), Ab[sel], tb[sel], half[sel], ctf))
        pw0.index_add_(0, sh_idx.reshape(-1), (rr.abs() ** 2).sum(0).reshape(-1))
        cnt0.index_add_(0, sh_idx.reshape(-1), torch.full((b * (b // 2 + 1),), float(len(sel)), device=dev))
    sigma2 = (pw0 / cnt0.clamp_min(1)).clamp_min(1e-30)
    step = step_start or max(1.0, min(5.0, math.degrees(res_start / (2 * max(radius)))))

    def estep(Ab, tb, refs, sigma2, step, kal, keep=None, arefs=None, nl=None, how=None):
        """One local search of every body around (Ab, tb) at this step, alignment limit kal (shells): new poses,
        their scores, moved counts and the residual power per shell. keep: only these frequencies of the band
        (motion_check's split estimates)."""
        band = (kr >= 1) & (kr <= kal)
        if keep is not None:
            band = band & keep
        F_ = int(band.sum())
        fxb, fyb = fx[None, :].expand(b, -1)[band], fy[:, None].expand(-1, b // 2 + 1)[band]
        isig = 1.0 / sigma2[sh_idx[band]].clamp_min(1e-30)
        wk = wcol[band] * isig * ll_scale
        nl = n_local if nl is None else int(nl)
        how = pose if how is None else how
        inplane = torch.arange(-nl, nl + 1, dtype=torch.float32) * step
        Rl = (rotz(inplane)[:, None] @ local_rotations(step, nl)[None]).reshape(-1, 3, 3).to(dev)
        J = len(Rl)
        # shifts: a turn by one step about the body's centre moves its edge by sstep; a turn about a hinge away from the
        # centre also moves the centre, so +-2 steps are searched
        sstep = max(0.5 * apix, step * math.pi / 180 * float(np.median(radius)))
        if shift_step_res > 0:
            sstep = max(0.25 * apix, min(sstep, shift_step_res * box_a / kal))
        so = torch.tensor([(i, j) for i in range(-2, 3) for j in range(-2, 3)], dtype=torch.float32, device=dev) * sstep
        S = len(so)
        Es = torch.exp(-1j * ph * (so[:, 0, None] * fxb[None] + so[:, 1, None] * fyb[None]))     # (S, F)
        rvl = rotvec(Rl).float().to(dev)                                                       # (J, 3) the grid's rotation vectors (rad)
        post_sd = torch.zeros(B, device=dev)
        m2a, m2s = torch.zeros(B, device=dev), torch.zeros(B, device=dev)
        Km = min(int(marginalize), J) if (marginalize and keep is None) else 0
        if Km:
            mR = torch.zeros(n, B, Km, 3, 3, device=dev)
            mW = torch.zeros(n, B, Km, device=dev)
            mT = torch.zeros(n, B, Km, 2, device=dev)
        neff = torch.zeros(B, device=dev)
        newA, newt = Ab.clone(), tb.clone()
        new_scale = pscale.clone()
        score = torch.zeros(n, B, device=dev)
        pw_res = torch.zeros(nsh, device=dev)
        cnt_res = torch.zeros(nsh, device=dev)
        moved = torch.zeros(B, device=dev)
        chunk = int(max(4, min(per, 0.04 * gpu_free(dev) / (J * F_ * 8 * 3 + 1))))
        for p0 in range(0, n, chunk):
            sel = torch.arange(p0, min(n, p0 + chunk), device=dev)
            m_ = len(sel)
            x, ctf = fetch(sel)
            ctf = ctf * pscale[sel][:, None, None]              # (the models' amplitude: CTF x the particle's scale)
            hh = half[sel]
            mods = _models(refs, Ab[sel], tb[sel], hh, ctf)
            tot = _full(mods, Ab[sel], tb[sel], hh, ctf)
            if particle_scale and keep is None:
                # the scale that fits the whole model to the particle, on the band with the noise weights
                xm, tm = masked(x)[:, band], masked(tot)[:, band]
                num = (torch.conj(tm) * xm).real @ wk
                den = (tm.abs() ** 2) @ wk
                new_scale[sel] = pscale[sel] * (num / den.clamp_min(1e-30)).clamp(0.25, 4.0)
                del xm, tm
            res_full = masked(x - tot)
            pw_res.index_add_(0, sh_idx.reshape(-1), (res_full.abs() ** 2).sum(0).reshape(-1))
            cnt_res.index_add_(0, sh_idx.reshape(-1), torch.full((b * (b // 2 + 1),), float(m_), device=dev))
            for k in range(B):
                r = masked(x - _others(mods, k, Ab[sel], tb[sel], hh, ctf))[:, band]     # (m, F)
                cb = ctf[:, band]
                Ac = Rl[None] @ Ab[sel, k][:, None]                               # (m, J, 3, 3)
                P = torch.empty((m_, J, F_), dtype=torch.complex64, device=dev)
                for h in (0, 1):
                    s_ = torch.nonzero(hh == h).squeeze(1)
                    if len(s_):
                        P[s_] = (arefs or refs)[k][h].project(Ac[s_].reshape(-1, 3, 3), band).reshape(len(s_), J, F_)
                e_t = torch.exp(-1j * ph * (fxb[None] * tb[sel, k, 0, None] + fyb[None] * tb[sel, k, 1, None]))
                M = P * (cb * e_t)[:, None]                                       # (m, J, F) model before offsets
                # a turn about the pivot moves the body's centre: (Rl - 1) u, u = the centre from the pivot in the
                # particle's frame; its image part is each candidate rotation's own shift
                u = (Ab[sel, k] @ lever[k][:, None])[..., 0]                      # (m, 3)
                has_lever = float(lever[k].norm()) > 0.25 * apix
                dtj = None
                if has_lever:
                    dtj = ((Rl[None] @ u[:, None, :, None])[..., 0] - u[:, None])[..., :2]      # (m, J, 2)
                    M = M * torch.exp(-1j * ph * (fxb[None, None] * dtj[..., 0, None] + fyb[None, None] * dtj[..., 1, None]))
                X = torch.conj(r) * wk[None]                                       # (m, F)
                pw = torch.einsum("mjf,f->mj", (M.abs() ** 2), wk)                 # |m|^2 term (offsets: unit modulus)
                ll = torch.einsum("mf,sf,mjf->msj", X, Es, M).real * 2 - pw[:, None]   # (m, S, J)
                # prior on the move from the consensus
                Q = PA[sel, k].transpose(1, 2)[:, None] @ Ac                     # (m, J, 3, 3) from the prior's centre
                tr = Q.diagonal(dim1=-2, dim2=-1).sum(-1)
                ang = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))     # (m, J)
                # (the shift prior: on the pivot's displacement - the centre's less the lever's turn, the same for
                # every candidate rotation; pivot = centre: the centre's, as before)
                c_img = (A[sel] @ piv[k][:, None])[:, :2, 0] + u[:, :2]           # (m, 2)
                dl = tb[sel, k][:, None] + so[None] - t[sel][:, None] - c_img[:, None] - P2[sel, k][:, None]  # (m, S, 2)
                # (the motion check's two estimates - keep - use the learned widths too: the held-out rule then judges
                # the poses as the run makes them. With the widths as given, 10 deg, poses from half the frequencies
                # were noisier than the consensus pose and every body but the most mobile failed the rule, also one
                # whose map had improved: EMPIAR-10180 helicase, 20k particles)
                lp = -0.5 * (ang / sig_a[k]) ** 2
                ls = -0.5 * (dl ** 2).sum(-1) / sig_s[k] ** 2
                tot_ll = ll + lp[:, None] + ls[:, :, None]
                v, i = tot_ll.reshape(m_, -1).max(1)
                si, ji = i // J, i % J
                w = torch.softmax(tot_ll.reshape(m_, -1).to(gpu.wide(tot_ll)), 1).reshape(m_, S, J)
                wj, ws = w.sum(1).float(), w.sum(2).float()                       # (m, J), (m, S)
                mrv = wj @ rvl                                                    # (m, 3) posterior-mean turn
                m2a[k] += (wj * ang ** 2).sum()                                   # posterior second moments from the
                m2s[k] += (ws * (dl ** 2).sum(-1)).sum()                          # consensus: the prior's EM update
                post_sd[k] += torch.rad2deg(torch.sqrt((wj * ((rvl[None] - mrv[:, None]) ** 2).sum(-1)).sum(1))).sum()
                neff[k] += torch.exp(-(w * torch.log(w.clamp_min(1e-300))).sum((1, 2))).float().sum()
                if how == "mean":
                    newA[sel, k] = from_rotvec(mrv).float().to(dev) @ Ab[sel, k]
                    newt[sel, k] = tb[sel, k] + ws @ so
                    if dtj is not None:
                        newt[sel, k] += (wj[..., None] * dtj).sum(1)
                else:
                    newA[sel, k] = Ac[torch.arange(m_, device=dev), ji]
                    newt[sel, k] = tb[sel, k] + so[si]
                    if dtj is not None:
                        newt[sel, k] += dtj[torch.arange(m_, device=dev), ji]
                if Km:          # the K most probable rotations, each with its probability and its mean shift
                    wq, jq = wj.topk(Km, dim=1)                                   # (m, K)
                    wsj = w.float().permute(0, 2, 1).gather(1, jq[..., None].expand(-1, -1, S))     # (m, K, S)
                    mT[sel, k] = tb[sel, k][:, None] + (wsj @ so) / wq.clamp_min(1e-30)[..., None]
                    if dtj is not None:
                        mT[sel, k] += dtj.gather(1, jq[..., None].expand(-1, -1, 2))
                    mW[sel, k] = wq / wq.sum(1, keepdim=True).clamp_min(1e-30)
                    mR[sel, k] = Ac[torch.arange(m_, device=dev)[:, None], jq]
                    del wq, jq, wsj
                del w, wj, ws
                score[sel, k] = ll.reshape(m_, -1).gather(1, i[:, None])[:, 0]
                moved[k] += ((ji != J // 2) | (si != S // 2)).float().sum()
                del P, M, X, ll, tot_ll
            del mods, tot, x, ctf
        if particle_scale and keep is None:
            for h in (0, 1):                                    # median 1 per half set: the maps keep their scale
                hs = half == h
                new_scale[hs] = new_scale[hs] / new_scale[hs].median().clamp_min(1e-6)
            estep.scale = new_scale
        estep.post_sd, estep.neff = (post_sd / n).tolist(), (neff / n).tolist()
        estep.marg = (mR, mW, mT) if Km else None
        estep.m2 = (m2a / n, m2s / n)
        return newA, newt, score, moved, pw_res, cnt_res

    def regauge(Ab_, tb_):
        """Each half set's poses of every body re-centred on the consensus: the mean turn and the mean displacement of
        a body over a half set's particles are taken out. A common move of a body in all particles is no motion - it
        moves the body's map instead - and each half set is free to make its own: left in, the two half maps of a
        mobile body drifted apart (EMPIAR-10180 SF3b: FSC 0.20 at 20-10 A, -0.03 at 10-8 A, 0.22 at 8-6.8 A - the
        oscillation of two maps a few A apart)."""
        eye = torch.eye(3, device=dev)
        for k in range(B):
            for h in (0, 1):
                s_ = torch.nonzero(half == h).squeeze(1)
                if len(s_) < 2:
                    continue
                At = A[s_].transpose(1, 2)
                Q = At @ Ab_[s_, k]
                m = rotvec(Q).float().to(dev).mean(0)
                Ab_[s_, k] = A[s_] @ (Q @ from_rotvec(-m[None]).float().to(dev)[0])
                delta = tb_[s_, k] - t[s_] - (A[s_] @ cen[k][:, None])[:, :2, 0]
                d3_ = (At[:, :, :2] @ delta[..., None])[..., 0]                    # (m, 3) the seen displacement
                D = torch.linalg.solve((At[:, :, :2] @ A[s_][:, :2, :]).sum(0) + 1e-6 * eye, d3_.sum(0))
                tb_[s_, k] = tb_[s_, k] - (A[s_] @ D)[:, :2]
        return Ab_, tb_

    history, kals, steps, nls, hows = [], [], [], [], []
    arefs = None

    def quality(f):
        """A body's score for the accept rule: the mean of its corrected masked FSC over the shells to Nyquist."""
        return float(f[2:b // 2 - 1].clamp(-1, 1).nan_to_num(0).mean())

    gate = str(accept) == "held_out"
    qual = [float("-inf")] * B
    qual0 = [float("-inf")] * B
    cap_a = torch.full((B,), float(sigma_ang), device=dev)        # the widest prior each body may still take
    cap_s = torch.full((B,), float(sigma_shift), device=dev)
    res_low = [min(res)]                # the finest body's resolution (the references' low-pass, make_refs)
    def mstep(marg, it, rnd=None):
        """Each body rebuilt from the particles minus the others (at the poses Ab, tb, last references), then its FSC,
        resolution and the new references (rnd: the class-seeded start's round, a label of the scoring references)."""
        nonlocal fscs, res, refs, subrefs, arefs
        bodies = reconstruct(Ab, tb, refs, fscs, marg=marg)
        fscs, res, kept = [], [], []
        for k in range(B):
            mk = _roll(masks[k], cvox[k])
            h0, h1 = bodies[k]
            f = corrected_masked_fsc(h0, h1, mk)
            kept.append(True)
            qual[k] = quality(f)
            fscs.append(f)
            res.append(resolution_from_fsc(f, box_a, rule="first_below"))      # (alignment control)
            maps[k] = [_roll(h0, cvox[k], +1), _roll(h1, cvox[k], +1)]
        del bodies
        res_low[0] = min(res)
        subrefs = None
        refs = [make_refs(maps[k], k, res[k], fscs[k], it=it) for k in range(B)]
        subrefs = make_sub(maps, res, fscs)
        arefs = None                    # the references each body is scored against, when they differ from refs
        if ref_prior is not None or local_reg:
            arefs = [make_refs(maps[k], k, res[k], fscs[k], it=it, improve=True, rnd=rnd) for k in range(B)]
        return kept

    # ---- class-seeded start: each body fitted into the maps of conformational groups
    seed_info = None
    if seed_groups is not None:
        from .voltools import fourier_resize
        t_seed = time.perf_counter()
        lab = torch.as_tensor(np.asarray(seed_groups), dtype=torch.long, device=dev)
        gids = [int(g) for g in torch.unique(lab).tolist() if g >= 0]
        nb = int(min(b, 2 * math.ceil(box_a / (float(seed_res_a) / 3.0) / 2)))     # voxel = seed_res_a / 3
        vox = box_a / nb
        kseed = min(b / 2 - 1, box_a / float(seed_res_a) + 2)

        def binned(v):
            return fourier_resize(v, nb) if nb != b else v

        # each group's half maps at the consensus poses, to the start band (one pass over the particles in all)
        gmaps = {}
        for g in gids:
            vv = [Volume(b, dev, spectrum=False), Volume(b, dev, spectrum=False)]
            pg = torch.nonzero(lab == g).squeeze(1)
            for p0 in range(0, len(pg), per):
                sel = pg[p0:p0 + per]
                x, ctf = fetch(sel)
                xs = x * torch.conj(shift_ph(t[sel])) * ctf
                for h in (0, 1):
                    s_ = torch.nonzero(half[sel] == h).squeeze(1)
                    if len(s_):
                        vv[h].insert(xs[s_], (ctf * ctf)[s_], A[sel][s_], kmax=kseed)
            out_ = []
            for h in (0, 1):
                _regularise_solve(vv[h], 0.02, fsc=None)
                vv[h].free_acc()
                out_.append(binned(vv[h].real()))
                vv[h] = None
            gmaps[g] = out_
        mb_ = [binned(m).clamp(0, 1) for m in masks]
        piv_v = piv / vox
        Qg = torch.eye(3, device=dev).repeat(len(gids), 2, B, 1, 1)
        dg = torch.zeros(len(gids), 2, B, 3, device=dev)
        rounds = []
        for rnd in range(max(1, int(seed_rounds))):
            kept_n, turns = [0] * B, [[] for _ in range(B)]
            for k in range(B):
                for h in (0, 1):
                    # the body where the consensus has it: the consensus half map (first round), the body rebuilt
                    # from the seeded poses (later rounds)
                    Tk = binned(cons[h] if rnd == 0 else maps[k][h])
                    for gi, g in enumerate(gids):
                        if int(((lab == g) & (half == h)).sum()) < 50:
                            continue
                        f_ = seed_register(Tk, mb_[k], gmaps[g][h], piv_v[k], max_deg=float(seed_max_deg),
                                           max_shift_vox=float(seed_max_shift_a) / vox)
                        if f_["score"] - f_["score0"] >= float(seed_gain):
                            Qg[gi, h, k], dg[gi, h, k] = f_["Q"], f_["d"] * vox
                            kept_n[k] += 1
                        else:
                            Qg[gi, h, k], dg[gi, h, k] = torch.eye(3, device=dev), 0.0
                        turns[k].append(round(float(torch.rad2deg(rotvec(Qg[gi, h, k][None]).norm())), 1))
                    del Tk
            # every particle at its group's fit: the body turned by Q about its pivot and moved by d,
            # centre c' = p + Q (c - p) + d
            gi_of = torch.full((int(lab.max()) + 2,), -1, dtype=torch.long, device=dev)
            gi_of[torch.as_tensor(gids, device=dev)] = torch.arange(len(gids), device=dev)
            gi_p = gi_of[lab.clamp_min(0)]
            has = (lab >= 0) & (gi_p >= 0)
            Qp = torch.eye(3, device=dev).repeat(n, B, 1, 1)
            dp = torch.zeros(n, B, 3, device=dev)
            Qp[has] = Qg[gi_p[has], half[has]]
            dp[has] = dg[gi_p[has], half[has]]
            cnew = piv[None] + (Qp @ (cen - piv)[None, :, :, None])[..., 0] + dp        # (n, B, 3)
            Ab = A[:, None] @ Qp
            tb = t[:, None] + (A[:, None] @ cnew[..., None])[..., :2, 0]
            Ab, tb = regauge(Ab, tb)
            mstep(None, 0, rnd=rnd + 1)
            rounds.append(dict(round=rnd + 1, fits_kept=kept_n, group_turns_deg=turns,
                               res_a=[round(r_, 2) for r_ in res]))
            log(f"[multibody] class-seeded start, round {rnd + 1}: {len(gids)} groups x 2 half sets fitted at "
                f"{float(seed_res_a):.0f} A (voxel {vox:.1f} A); fits kept per body " + ", ".join(str(v) for v in kept_n)
                + "; group turns (deg) " + " | ".join(
                    ", ".join(f"{v:.0f}" for v in tk_) for tk_ in turns) + "; body resolutions "
                + ", ".join(f"{r_:.1f}" for r_ in res) + " A")
        del gmaps, mb_
        PA = Ab.clone()
        P2 = tb - t[:, None] - (A[:, None] @ piv[None, :, :, None])[..., :2, 0] - (Ab @ lever[None, :, :, None])[..., :2, 0]
        Ab0, tb0 = Ab.clone(), tb.clone()
        Qs_ = A.transpose(1, 2)[:, None] @ Ab
        seed_info = dict(groups=len(gids), res_a=float(seed_res_a), rounds=rounds,
                         turn_median_deg=[round(float(torch.rad2deg(rotvec(Qs_[:, k].reshape(-1, 3, 3)).norm(dim=1)).median()), 2)
                                          for k in range(B)],
                         seconds=round(time.perf_counter() - t_seed, 1))
        del Qs_
        log(f"[multibody] class-seeded start done in {time.perf_counter() - t_seed:.0f} s: median turn from the "
            "consensus " + ", ".join(f"{v:.1f}" for v in seed_info["turn_median_deg"]) + " deg")

    _freeze = int(os.environ.get("CELERIS_MB_FREEZE", "0") or 0)
    score = torch.zeros(n, B, device=dev)
    last_marg = None
    step_fine = step
    n_total = int(boot_iters) + int(n_iter)
    for it in range(1, n_total + 1):
        t0 = time.perf_counter()
        boot = it <= boot_iters         # the start stage: coarse, wide, the step held
        kal = min(box_a / max(min(res), max_res_a or 0, 2 * apix), b / 2 - 1)
        if boot:
            kal, step = min(kal, box_a / float(boot_res_a)), float(boot_step)
        elif it == boot_iters + 1:
            step = step_fine
        nl_, how_ = (int(boot_local), str(boot_pose)) if boot else (n_local, pose)
        kals.append(kal)
        steps.append(step)
        nls.append(nl_)
        hows.append(how_)
        newA, newt, score, moved, pw_res, cnt_res = estep(Ab, tb, refs, sigma2, step, kal, arefs=arefs, nl=nl_, how=how_)
        sigma2 = (pw_res / cnt_res.clamp_min(1)).clamp_min(1e-30)
        prevA, prevt = Ab, tb
        if it > _freeze:
            Ab, tb = regauge(newA, newt)
        else:                           # (diagnostic, CELERIS_MB_FREEZE=n: the first n iterations keep the poses and
            estep.marg = None           # rebuild the bodies at them - the reconstruction and subtraction alone)
        psd_, neff_ = estep.post_sd, estep.neff
        if learn:                       # a Gaussian of 3 turn / 2 shift components: variance = second moment / 3, / 2
            # (+ step^2 / 12: a turn found on a grid of that step lies anywhere within half a step of its grid
            # point. Without it a motion smaller than the first step left every particle on the centre point, the
            # width fell to PRIOR_MIN_DEG at once and the finer steps that could have resolved the motion cost ~5 nats
            # each: a +-4 deg hinge at a 5 deg first step came back 30 times too small.)
            sig_a = torch.minimum(learned_width_deg(estep.m2[0], step), cap_a)
            sig_s = torch.minimum(torch.sqrt(estep.m2[1] / 2).clamp_min(0.25 * apix), cap_s)
        if particle_scale:
            pscale = estep.scale
        last_marg = estep.marg          # (kept for the rebuild after the accept rule)
        kept = mstep(estep.marg, it)
        estep.marg = None
        if learn or gate:
            sig_a, sig_s = torch.minimum(sig_a, cap_a), torch.minimum(sig_s, cap_s)
        Qall = A.transpose(1, 2)[:, None] @ Ab
        angs = [float(torch.rad2deg(rotvec(Qall[:, k].reshape(-1, 3, 3)).norm(dim=1)).median()) for k in range(B)]
        history.append(dict(iteration=it, step_deg=round(step, 3), res_a=[round(r_, 2) for r_ in res],
                            moved=[round(float(m) / n, 3) for m in moved], angle_median_deg=[round(a, 2) for a in angs],
                            posterior_sd_deg=[round(v, 2) for v in psd_], poses_in_posterior=[round(v, 1) for v in neff_],
                            prior_deg=[round(float(v), 2) for v in sig_a], prior_shift_a=[round(float(v), 2) for v in sig_s],
                            accepted=kept, mean_fsc=[round(q, 4) for q in qual],
                            seconds=round(time.perf_counter() - t0, 1)))
        log(f"[multibody] iteration {it}/{n_total}{' (start stage)' if boot else ''}: step {step:.2f} deg x +-{nl_}, "
            f"to {box_a / kal:.1f} A, resolution " + ", ".join(
            f"{r_:.1f}" for r_ in res) + " A; moved " + ", ".join(f"{float(m) / n * 100:.0f}%" for m in moved)
            + "; median turn from the consensus " + ", ".join(f"{a:.1f}" for a in angs)
            + " deg; posterior sd " + ", ".join(f"{v:.1f}" for v in psd_)
            + " deg over " + ", ".join(f"{v:.0f}" for v in neff_) + " poses"
            + (("; prior " + ", ".join(f"{float(v):.1f}" for v in sig_a) + " deg / "
                + ", ".join(f"{float(v):.1f}" for v in sig_s) + " A") if learn else "")

            + f" ({time.perf_counter() - t0:.1f} s)")
        step = step if boot else (max(step_min, step / 2) if it - boot_iters >= 2 else step)

    def ll_at(Ab_, tb_, keep):
        """(n, B) log-likelihood of every body at the poses (Ab_, tb_) on the frequencies keep of the last band, the
        other bodies subtracted at their final poses (Ab, tb); no prior."""
        band = (kr >= 1) & (kr <= kals[-1]) & keep
        fxb, fyb = fx[None, :].expand(b, -1)[band], fy[:, None].expand(-1, b // 2 + 1)[band]
        wk = wcol[band] / sigma2[sh_idx[band]].clamp_min(1e-30) * ll_scale
        out = torch.zeros(n, B, device=dev)
        for p0 in range(0, n, per):
            sel = torch.arange(p0, min(n, p0 + per), device=dev)
            x, ctf = fetch(sel)
            ctf = ctf * pscale[sel][:, None, None]
            hh = half[sel]
            mods = _models(refs, Ab[sel], tb[sel], hh, ctf)
            for k in range(B):
                r = masked(x - _others(mods, k, Ab[sel], tb[sel], hh, ctf))[:, band]
                P = torch.empty((len(sel), int(band.sum())), dtype=torch.complex64, device=dev)
                for h in (0, 1):
                    s_ = torch.nonzero(hh == h).squeeze(1)
                    if len(s_):
                        P[s_] = (arefs or refs)[k][h].project(Ab_[sel][s_, k], band)
                M = P * ctf[:, band] * torch.exp(-1j * ph * (fxb[None] * tb_[sel, k, 0, None] + fyb[None] * tb_[sel, k, 1, None]))
                out[sel, k] = ((2 * (torch.conj(r) * M).real - M.abs() ** 2) * wk[None]).sum(1)
            del mods
        return out

    def relative(Ab_, tb_):
        """Each body's rotation relative to the consensus (map frame) and its centre's displacement (A)."""
        Q_ = A.transpose(1, 2)[:, None] @ Ab_
        delta = tb_ - t[:, None] - (A[:, None] @ cen[None, :, :, None])[..., :2, 0]
        return Q_, (A.transpose(1, 2)[:, None] @ torch.cat([delta, torch.zeros_like(delta[..., :1])], -1)[..., None])[..., 0]

    Q, d3 = relative(Ab, tb)
    split = None
    held = None
    if motion_check and kals:           # (no iterations - a seeded start alone - : nothing to find again)
        # two independent estimates of every body's pose: the same searches from the consensus (same steps and bands,
        # the final references and noise) on two disjoint sets of image frequencies - alternate 22.5 deg sectors of the
        # half spectrum, so the soft circle's coupling of neighbouring coefficients stays inside a sector. Their image
        # noise is independent; a real motion is the same in both (motion_reliability)
        t1 = time.perf_counter()
        sector = torch.floor((torch.atan2(fy[:, None].expand(-1, b // 2 + 1), fx[None, :].expand(b, -1)) + math.pi / 2)
                             / (math.pi / 8)).long() % 2
        split = []
        for part in (0, 1):
            Ab_s, tb_s = Ab0.clone(), tb0.clone()         # (from the consensus; a class-seeded start: from the seeds)
            for kal_, step_, nl_, how_ in zip(kals, steps, nls, hows):
                Ab_s, tb_s = regauge(*estep(Ab_s, tb_s, refs, sigma2, step_, kal_, keep=sector == part, arefs=arefs,
                                            nl=nl_, how=how_)[:2])
            Q_s, d_s = relative(Ab_s, tb_s)
            split.append((Q_s.cpu(), d_s.cpu()))
            if gate:        # these poses, found on one half of the frequencies, scored on the other half
                A0b = A[:, None].repeat(1, B, 1, 1)
                t0b = t[:, None] + (A[:, None] @ cen[None, :, :, None])[..., :2, 0]
                g_ = ll_at(Ab_s, tb_s, sector != part) - ll_at(A0b, t0b, sector != part)
                held = g_ if held is None else held + g_
                del A0b, t0b, g_
        log(f"[multibody] motion check: every body's pose found again on each half of the image frequencies "
            f"(alternate sectors) in {time.perf_counter() - t1:.0f} s")
    reverted, held_out = [], None
    if gate and motion_check and held is not None:
        # the accept rule: a body keeps its own poses only if poses found from one half of the image frequencies
        # explain the other half better than the consensus pose (summed log-likelihood gain per particle, z over the
        # particles >= HELD_OUT_Z). The half-map FSC cannot judge this: a motion-blurred body agrees between its halves
        # (the simulated hinge's moving body would have been sent back). A body that fails is put back at the
        # consensus poses and every body rebuilt once
        mean_g = held.mean(0)
        z_g = mean_g / (held.std(0) / math.sqrt(n)).clamp_min(1e-30)
        held_out = dict(gain_per_particle=[round(float(v), 3) for v in mean_g], z=[round(float(v), 1) for v in z_g])
        reverted = [k for k in range(B) if float(z_g[k]) < HELD_OUT_Z]
        log("[multibody] held out (poses from one half of the frequencies scored on the other, against the consensus "
            "pose): gain per particle " + ", ".join(f"{float(v):+.2f}" for v in mean_g) + " nats, z "
            + ", ".join(f"{float(v):+.1f}" for v in z_g))
        if reverted:
            A0b = A[:, None].repeat(1, B, 1, 1)
            t0b = t[:, None] + (A[:, None] @ cen[None, :, :, None])[..., :2, 0]
            for k in reverted:
                Ab[:, k], tb[:, k] = A0b[:, k], t0b[:, k]
                if last_marg is not None:           # (the body that goes back: one pose, the consensus one)
                    last_marg[1][:, k] = 0
                    last_marg[1][:, k, 0] = 1
                    last_marg[0][:, k, 0], last_marg[2][:, k, 0] = A0b[:, k], t0b[:, k]
            del A0b, t0b
            # the other bodies as the last iteration made them: from every particle at its most probable rotations
            # (marginalize). Rebuilt at the one pose a mobile body lost what the iterations had gained (EMPIAR-10180
            # 20k, class-seeded start with tight priors: SF3b 9.2 A at the last iteration, 16.0 A after this rebuild)
            bodies = reconstruct(Ab, tb, refs, fscs, marg=last_marg)
            fscs = []
            for k in range(B):
                fscs.append(corrected_masked_fsc(bodies[k][0], bodies[k][1], _roll(masks[k], cvox[k])))
                maps[k] = [_roll(bodies[k][0], cvox[k], +1), _roll(bodies[k][1], cvox[k], +1)]
            del bodies
            Q, d3 = relative(Ab, tb)
            log("[multibody] left at the consensus poses (their own poses did not explain held-out frequencies "
                "better): bod" + ("y " if len(reverted) == 1 else "ies ") + ", ".join(str(k + 1) for k in reverted)
                + "; every body rebuilt with them there")
    masked_maps = [[m_[0] * masks[k], m_[1] * masks[k]] for k, m_ in enumerate(maps)]
    res = [resolution_from_fsc(f, box_a) for f in fscs]     # reported (maputil.FSC_RULE), not the control's rule
    log(f"[multibody] done in {time.perf_counter() - t_start:.0f} s: body resolutions " + ", ".join(f"{r_:.1f}" for r_ in res)
        + " A")
    return MultiBodyResult(A=Ab.cpu(), t=tb.cpu(), Q=Q.cpu(), d=d3.cpu(),
                           maps=[[m.cpu() for m in mm] for mm in masked_maps],
                           maps_unmasked=[[m.cpu() for m in mm] for mm in maps], masks=[m.cpu() for m in masks],
                           centres_a=cen.cpu().numpy(), fsc=[keep_fsc_info(f.cpu(), f) for f in fscs], res=res,
                           consensus=[c.cpu() for c in cons], history=history, box=b, box_a=box_a, score=score.cpu(),
                           split=split, scale=pscale.cpu() if particle_scale else None, reverted=reverted,
                           held_out=held_out, seed=seed_info)


# --------------------------------------------------------------------------------------------- motions
def _features(Q, d, bodies):
    feats, names = [], []
    for k in bodies:
        feats.append(torch.rad2deg(rotvec(Q[:, k])).float())
        feats.append(d[:, k].float())
        names += [f"body{k + 1}_rot_{a}" for a in "xyz"] + [f"body{k + 1}_shift_{a}" for a in "xyz"]
    return gpu.exact(torch.cat(feats, 1)), names


UNSEEN_RANK = 3             # principal_motions: the rank of the model that fills each displacement's unseen part
UNSEEN_ITERS = 50


def view_axes(r: MultiBodyResult) -> torch.Tensor | None:
    """Each particle's viewing direction in the map frame (n, 3): the third row of its consensus orientation A_i =
    A_ib Q_ib^T. A body centre's displacement is measured in the image plane only (r.d = A_i^T (dx, dy, 0)): its part
    along this direction is not measured - stored as 0. None for a result without poses."""
    if r.A is None or r.Q is None:
        return None
    A = gpu.exact(r.A[:, 0]).cpu() @ gpu.exact(r.Q[:, 0]).cpu().transpose(1, 2)
    v = A[:, 2]
    return v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _fill_unseen(X: torch.Tensor, v: torch.Tensor, n_bodies: int, rank: int = UNSEEN_RANK,
                 n_iter: int = UNSEEN_ITERS) -> torch.Tensor:
    """X (n, 6 B: rotation vector and displacement per body) with every displacement's unmeasured part - along the
    particle's viewing direction v (n, 3), 0 in X - replaced by what a rank-`rank` model of the features (mean + rank
    components) predicts there, fitted to the measured parts by alternating the model and the fill (iterative SVD
    imputation). With the 0 left in, a displacement d of a motion reads d - (d . v) v: the same motion gives every
    view another feature vector, and the PCA splits it into the motion and view-dependent rest components that
    reproduce between any two estimates of the poses (they are functions of the true pose and the view): the hinge of
    tests/test_wph_multibody.py, one motion, had a second one of 1.9 % of the variance at split-frequency r 0.84."""
    Xf = X.clone()
    r_ = max(1, min(int(rank), X.shape[1] - 1, X.shape[0] - 1))
    for _ in range(n_iter):
        mu = Xf.mean(0)
        U, S, Vt = torch.linalg.svd(Xf - mu, full_matrices=False)
        M = mu + (U[:, :r_] * S[:r_]) @ Vt[:r_]
        new = X.clone()
        for j in range(n_bodies):
            blk = slice(6 * j + 3, 6 * j + 6)
            new[:, blk] = X[:, blk] + (M[:, blk] * v).sum(1, keepdim=True) * v
        step = float((new - Xf).abs().max())
        Xf = new
        if step < 1e-6 * max(float(X.abs().max()), 1e-12):
            break
    return Xf


def principal_motions(r: MultiBodyResult, bodies: list | None = None, rank: int = UNSEEN_RANK) -> dict:
    """PCA of the relative poses: per particle the rotation vector (deg) and centre displacement (A) of every body
    (bodies: which, default all), 6 per body, centred; each displacement's part along the particle's viewing
    direction, which the images do not measure, filled from a rank-`rank` model of the features (_fill_unseen; a
    result without poses, or rank 0: as stored). Returns components (K, 6B), variance share per component, scores (n, K), the
    feature names, mean and the standard deviation of the scores."""
    bodies = list(range(len(r.maps))) if bodies is None else list(bodies)
    X, names = _features(r.Q, r.d, bodies)
    v = view_axes(r)
    filled = v is not None and int(rank) > 0 and len(X) > 6 * len(bodies)
    if filled:
        X = _fill_unseen(X, v.to(X), len(bodies), rank)
    mu = X.mean(0)
    Xc = X - mu
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    var = S ** 2 / max(len(X) - 1, 1)
    return dict(components=Vt.float(), variance=var.float(), share=(var / var.sum().clamp_min(1e-30)).float(),
                scores=(Xc @ Vt.T).float(), names=names, mean=mu.float(), sd=torch.sqrt(var).float(), bodies=bodies,
                filled=bool(filled))


MOTION_RELIABLE = 0.3       # split-frequency score correlation of a motion that is more than pose noise (and at least
                            # 5 standard errors, 5 / sqrt(n): reliable_cut). Pose noise reads 0 +- 1 / sqrt(n); but the
                            # two estimates also share any bias of the search (the same references, grid and path from
                            # the consensus): in tests/test_wph_multibody.py, a hinge about one axis, motion 2 (body B
                            # rolling about the line between the bodies, 3 % of the variance) read 0.24 though the
                            # simulated motion has no second component (motion 1: 0.97). A hinge at SNR
                            # 0.05 read 0.34 (one state <= 0.03): a real motion's per-particle scores are then mostly
                            # noise, and its maps still show the right direction


def reliable_cut(n: int) -> float:
    return max(MOTION_RELIABLE, 5.0 / math.sqrt(max(n, 1)))


def motion_reliability(r: MultiBodyResult, pca: dict, K: int) -> list | None:
    """Per principal motion, the correlation over particles of its scores in the two independent pose estimates
    (r.split: the same searches on disjoint halves of each image's frequencies). Image noise moves the two estimates
    independently, so pose noise reads ~0 however its covariance is shaped; a motion the particles really have reads
    high. Not the half sets' PCA: pose noise has a covariance set by the bodies' shapes, the same in both half sets -
    on simulated one-state particles (8,000, two bodies) the half sets' components agreed |cc| 0.72 / 0.68
    / 0.95 / 0.52 while nothing moved. Here (relion_project particles, box 64, 3 A/px, SNR 0.05, two sphere bodies):
    one state 8,000 -0.004 / 0.030 / 0.015 (shares 22 / 21 / 19 %), a hinge (body B turned -12 .. 12 deg, 8,800)
    0.344 / 0.024 / 0.008 (34 / 17 / 16 %). Caveat: an error of the consensus pose is common to both estimates and
    shows as all bodies turning together. None without r.split."""
    if not r.split:
        return None
    Xa, _ = _features(*r.split[0], pca["bodies"])
    Xb, _ = _features(*r.split[1], pca["bodies"])
    Xa, Xb = Xa - Xa.mean(0), Xb - Xb.mean(0)
    out = []
    for k in range(K):
        v = gpu.exact(pca["components"][k])
        sa, sb = Xa @ v, Xb @ v
        den = float(torch.sqrt((sa * sa).sum()) * torch.sqrt((sb * sb).sum()))
        out.append(float((sa * sb).sum()) / den if den > 0 else 0.0)
    return out


def body_map(vol_body_frame: torch.Tensor, centre_a, Q, d_a, apix: float) -> torch.Tensor:
    """A body's map (held centred on its centre) placed in the consensus frame turned by Q about its centre and moved
    by d (A): out(x) = V'(Q^T (x - c - d))."""
    from .voltools import transform_map
    tt = (torch.as_tensor(centre_a, dtype=torch.float32) + torch.as_tensor(d_a, dtype=torch.float32)) / apix
    return transform_map(vol_body_frame, torch.as_tensor(Q, dtype=torch.float32).T, tt, upsample=1)


SEEN_FLOOR = 0.05           # seen_share: a direction seen in less than this share of the views is left as stored


def seen_share(r: MultiBodyResult) -> torch.Tensor:
    """M (3, 3) = the mean over the particles of I - n n^T, n the particle's viewing direction in the map frame (the
    third row of its consensus pose). r.d holds of each displacement only the part seen in the image, (I - n n^T) d,
    so its mean and its regression on a motion's score are M times the displacement's (views independent of the
    state): 2 / 3 of it for uniform views. The identity without poses (r.A None)."""
    if r.A is None or r.Q is None or not len(r.A):
        return torch.eye(3, dtype=torch.float64)
    A0 = gpu.exact(r.A[:, 0]).cpu().double() @ gpu.exact(r.Q[:, 0]).cpu().double().transpose(1, 2)   # the consensus
    nv = A0[:, 2, :]
    return torch.eye(3, dtype=torch.float64) - (nv[:, :, None] * nv[:, None, :]).mean(0)


def full_displacement(M: torch.Tensor, d_seen: torch.Tensor) -> torch.Tensor:
    """The displacement whose seen part averages to d_seen: M^-1 d_seen, along the directions the views show in at
    least SEEN_FLOOR of the particles (one view only: its in-plane part, as stored)."""
    w, V = torch.linalg.eigh(M.double())
    c = V.T @ d_seen.double()
    return V @ torch.where(w >= SEEN_FLOOR, c / w.clamp_min(SEEN_FLOOR), c)


def motion_series(r: MultiBodyResult, pca: dict, comp: int, n_frames: int = 7, span_sd: float = 2.0) -> list:
    """Maps along principal motion comp: frames from -span_sd to +span_sd standard deviations of its scores, every body
    at the mean pose plus the motion, summed (each body masked). Each body's displacement is the full one: the
    features' own when principal_motions filled their unseen part (pca "filled"), else full_displacement - the
    features then hold only the part of it seen in each image, whose mean over the views is
    seen_share x the displacement - with it as stored a body 30 A from its hinge moved 6.1 A where it had moved 9.0
    (uniform views), so the maps turned it about a point a third of the way to its centre."""
    apix = r.box_a / r.box
    M = seen_share(r)
    c = gpu.exact(pca["components"][comp])
    out = []
    bodies = pca["bodies"]
    vols = []
    for k in range(len(r.maps)):
        cv = mask_centre_vox(r.masks[k])
        avg = 0.5 * (r.maps[k][0] + r.maps[k][1])
        vols.append(_roll(avg, cv))                                  # body-centred
    for z in np.linspace(-span_sd, span_sd, n_frames):
        f = gpu.exact(pca["mean"]) + float(z) * float(pca["sd"][comp]) * c
        tot = 0
        for k in range(len(r.maps)):
            if k in bodies:
                j = bodies.index(k)
                rv, dd = f[6 * j:6 * j + 3], f[6 * j + 3:6 * j + 6]
                Q = from_rotvec(torch.deg2rad(rv)[None])[0].float()
                # (features with the unseen part filled - principal_motions - hold the full displacement already)
                dd = dd.cpu() if pca.get("filled") else full_displacement(M, dd.cpu())
            else:
                Q, dd = torch.eye(3), torch.zeros(3)
            tot = tot + body_map(vols[k], r.centres_a[k], Q, dd.float(), apix).cpu()
        out.append(tot)
    return out


# --------------------------------------------------------------------------------------------- the job
# the refinement core's settings (refinecore.py) MultiBody's own joint search does not have; the reference options
# (ref_denmod, local_reg and its details) and particle_scale it has
_NOT_HERE = ("sym", "drop_frac", "limit_tilt_deg", "limit_tilt_min_deg", "limit_tilt_max_deg", "mask", "mask_tighten",
             "grid_correct", "local_reg_stats", "local_reg_mask_floor", "align_res_factor", "noise_groups",
             "noise_model", "noise_start", "wiener", "regulariser", "pad", "pose_fine", "pose_window", "soft_mass",
             "soft_max", "pose_temperature", "soft_final", "insertion", "sharpen", "local_res", "mtf", "mtf_apix",
             "ewald", "subpixel", "save_iterations", "keep_duplicates", "particle_weights", "particle_weights_from_a",
             "prior_deg", "prior_a", "relax_sym")


@dataclass
class MultiBodySettings(RefineCore):
    VERSION: ClassVar[int] = 2      # 2: the within-half ref_denmod (refdenmod.old_job_note: older jobs say so in their
                                    # summary)
    UNSUPPORTED: ClassVar[dict] = {k: "not in MultiBody's joint search of the bodies" for k in _NOT_HERE}
    particle_scale: bool = False    # one contrast scale per particle for all its bodies, fitted every iteration against
                                    # the sum of the bodies' models. Off by default: not yet validated on real
                                    # multi-body data
    ref_denmod: bool = False        # EXPERIMENTAL here: each body's scoring references density-modified (its mask the
                                    # envelope; each half from its own map, its noise from outside the particle -
                                    # refdenmod.refine_half; every application computed afresh, labelled by body and
                                    # seed round), below ref_denmod_from_a; the maps subtracted for the other bodies stay
                                    # plain. Not yet measured on a real multi-body set
    subpixel: bool = False          # (UNSUPPORTED here: the bodies' shifts are searched on a 5 x 5 grid)
    marginalize: int = 8            # each body's half maps from every particle at its this many most probable
                                    # rotations of the search, weighted (Nakane et al. 2018's marginalised update);
                                    # 0: at the one pose (a mobile body then blurs further each iteration)
    overlap: str = "exclusive"      # where body masks overlap: "exclusive" = for each body only the other bodies' parts
                                    # outside its mask are subtracted (the overlap's density belongs to the body being
                                    # refined; Nakane et al. 2018), "shared" = their whole masked maps. Measurement:
                                    # multibody_refine
    accept: str = "held_out"        # "held_out" (needs motion_check): a body keeps its own poses only if poses found
                                    # from one half of the image frequencies explain the other half better than the
                                    # consensus pose; else it is put back at the consensus poses. "always": every body
                                    # keeps its poses. Measurement: multibody_refine
    prior: str = "learned"          # "learned": each body's prior widths start narrow and are re-estimated every iteration
                                    # from the particles' posteriors, at most sigma_ang_deg / sigma_shift_a; "fixed":
                                    # those two as given
    pose: str = "mean"              # each body's new pose: "mean" = the posterior mean over the searched grid (where the
                                    # images do not fix a body's pose it stays put; between grid points where they do),
                                    # "max" = the best grid candidate. Measurement: multibody_refine
    body_masks: tuple = ()          # the bodies: MaskCreate jobs (numbers) or .mrc masks, at least two, made on the
                                    # consensus map; together they should cover the particle, overlapping a little
    n_iter: int = 6                 # iterations (local searches of every body, then its reconstruction)
    pivot: str = "centre"           # EXPERIMENTAL "interface": the search turns each body about its interface with the
                                    # other bodies (where it is hinged), not about its own centre
    boot_iters: int = 0             # EXPERIMENTAL start stage: this many first iterations at boot_res_a with a wide
                                    # search (boot_step_deg x +- boot_local) and the priors starting at sigma_ang_deg:
                                    # for bodies that move further than the fine search reaches
    boot_res_a: float = 15.0        # the start stage's alignment resolution (A)
    boot_step_deg: float = 4.0      # its angular step (deg), held
    boot_local: int = 4             # its search: (2 n + 1) steps per rotation axis
    boot_pose: str = "mean"         # the pose taken in the start stage: "mean" or "max"
    seed: str = "off"               # EXPERIMENTAL class-seeded start: "latent" = the particles are grouped by their
                                    # coordinates in the latent job given as input (Modes3D / ModeMaps of
                                    # the same particles), each group's maps reconstructed at the consensus poses, and
                                    # every body fitted rigidly into each group's map: the bodies start at their
                                    # group's fit. For a body the consensus map hardly holds (multibody_refine)
    seed_groups: int = 8            # its groups (equal in size; fewer when a group would have under ~600 particles): enough
                                    # to cut a motion of +-20 deg into steps the fine search bridges, few enough that
                                    # a half set's group map holds the body at seed_res_a
    seed_res_a: float = 15.0        # the resolution (A) of the group maps and of the fits
    res_start_a: float = 0.0        # first alignment resolution (0: the consensus resolution, at least 10 A)
    step_deg: float = 0.0           # first angular step (deg; 0: from the resolution and the bodies' size); halves each
                                    # iteration from the second on
    min_step_deg: float = 1.0       # finest angular step (deg)
    n_local: int = 2                # local search: (2 n + 1) steps per rotation axis, per iteration
    sigma_ang_deg: float = 10.0     # prior on each body's turn from the consensus pose (deg)
    sigma_shift_a: float = 0.0      # prior on each body's centre shift in the image (A; 0: 3 pixels); a body turning
                                    # about a hinge away from its centre moves its centre too (lever x angle)
    max_res_a: float = 0.0          # finest resolution loaded (0: Nyquist)
    diameter_a: float = 0.0         # mask diameter of the particle images (0: from the particles)
    n_modes: int = 3                # principal motions written (maps along each)
    n_frames: int = 7               # maps per principal motion (-2 .. +2 standard deviations)
    motion_check: bool = True       # find every body's pose again on two disjoint halves of the image frequencies
                                    # and correlate each motion's scores between them: pose noise reads ~0, a real
                                    # motion high (one-state vs hinge numbers: motion_reliability); about doubles
                                    # the run time (8,800 particles, box 64: 6 -> 14 s)
    gpus: str = "auto"              # GPUs: "auto" (one free), "any:2" (two free), "all" (every free one) or a list like "0,2"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                    # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting


SEED_TYPES = ("Modes3D", "ModeMaps")


def multibody_job(project: Project, particles, poses, latent=None, s: MultiBodySettings = None, label: str = "") -> Job:
    """particles: a particle job; poses: the consensus refinement (Refine3D / LocalRefine ...); latent: optional
    Modes3D / ModeMaps job of the same particles (the class-seeded start, s.seed "latent");
    s.body_masks: >= 2 MaskCreate jobs (or .mrc masks)."""
    if isinstance(latent, MultiBodySettings):       # (called as before the latent input: particles, poses, settings)
        latent, s, label = None, latent, (s if isinstance(s, str) else label)
    s = s or MultiBodySettings()
    if len(s.body_masks) < 2:
        raise ValueError("MultiBody: give at least two body masks (MaskCreate jobs)")
    if str(s.seed) not in ("off", "latent"):
        raise ValueError(f"MultiBody seed {s.seed!r}: off or latent")
    from .jobspec import refuse
    if str(s.accept) == "held_out" and not s.motion_check:   # (the gate was skipped: held_out ran as always, unsaid)
        refuse("accept held_out needs motion_check: the held-out test is made from its two halves of the "
               "frequencies - turn motion_check on, or set accept always")
    p, q = project.job(particles), project.job(poses)
    ins = [p, q]
    lj = None
    if latent not in (None, "", 0):
        lj = project.job(latent)
        if lj.type not in SEED_TYPES:
            raise ValueError(f"{lj.name}: the class-seeded start takes a Modes3D or ModeMaps job")
        ins.append(lj)
    if str(s.seed) == "latent" and lj is None:
        raise ValueError("MultiBody seed latent: give the latent job (a Modes3D or ModeMaps job of these "
                         "particles) as the latent input")
    for m in s.body_masks:
        if not str(m).endswith(".mrc"):
            from .jobinputs import need
            ins.append(need(project, m, ("mask",), who="MultiBody"))     # a MaskCreate job (or any job with a mask)
    seen, uniq = set(), []
    for j in ins:
        if j.id not in seen:
            seen.add(j.id)
            uniq.append(j)
    return project.new_job("MultiBody", dict(params_of(s), particles=p.id, poses=q.id,
                                             **({"latent": lj.id} if lj is not None else {})), uniq,
                           label or f"{len(s.body_masks)}bodies_on{q.id:03d}")


def learned_width_deg(m2: torch.Tensor, step: float) -> torch.Tensor:
    """The learned prior width (deg) on a body's turn from the posterior second moment m2 of its three components
    found on a search grid of this step: sqrt(m2 / 3 + step^2 / 12), at least PRIOR_MIN_DEG. The second term is the
    variance of a turn anywhere within half a step of its grid point."""
    return torch.sqrt(m2 / 3 + float(step) ** 2 / 12).clamp_min(PRIOR_MIN_DEG)


def prior_floor_warnings(history: list, reverted, prior: str) -> list:
    """One sentence per body that kept its own poses while its learned prior on the turn ended at its least width
    after a first search step several times wider: a motion smaller than that step shows as a correlated but too
    small turn (a +-4 deg hinge at a 5 deg first step), which the held-out rule accepts and the split-frequency
    check calls reproducible."""
    if prior != "learned" or not history or not history[-1].get("prior_deg"):
        return []
    step0 = float(history[0].get("step_deg") or 0.0)
    out = []
    for k, w in enumerate(history[-1]["prior_deg"]):
        if k not in (reverted or []) and float(w) <= PRIOR_MIN_DEG + 0.01 and step0 >= 2.0:
            out.append(f"body {k + 1}: the learned prior on its turn ended at its least width ({PRIOR_MIN_DEG:g} deg) "
                       f"after a first search step of {step0:g} deg, so a motion smaller than that step may not be "
                       f"resolved - set step_deg to about the motion expected, or prior to fixed")
    return out


@logged
def run_multibody(project: Project, job, log=print) -> dict:
    from . import abinitio as ab
    from .jobs import _ref_denmod_prior, _write_results, load_mask, local_reg_opts
    job = project.job(job)
    s = settings_of(job, MultiBodySettings)
    pj, qj = project.job(job.params["particles"]), project.job(job.params["poses"])
    t_wall = time.perf_counter()
    from .refinecore import load
    L = load(project, job, s, pj, qj, log=log)                      # the common loading stage (refinecore.py)
    src, poses, t_start, half, n_dup, dist, vh = L.src, L.poses, L.t_start, L.half, L.n_dup, L.dist, L.history
    if half is None:
        half = (np.random.default_rng(1).permutation(len(t_start)) % 2).astype(np.int64)
    ses, clf, info = L.ses, L.clf, L.info
    b, box_a = clf.bmax, clf.box_a
    apix = box_a / b
    from .frames import frame_of
    from .subtract import frame_note, images_frame
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]), torch.as_tensor(poses["psi"]))
    # a re-centring Subtract's images at consensus-frame poses (its own, a LocalRefine's of them, the consensus
    # refinement's): the region's frame, as Reconstruct - the body masks moved to its centre before they are cut to the
    # smaller box, the shifts with them. In the consensus frame the bodies' masks lay c off the box centre, at the
    # edge of the cut box or outside it (consensus map against the region 0.12; 0.99 in the region's frame)
    rf = images_frame(project, pj, qj, apix, b)
    if rf is not None:
        masks = [rf.mask(project, m).float() for m in s.body_masks]
        t_start = rf.shifts(A.float(), torch.as_tensor(np.asarray(t_start)).float()).numpy()
        log(f"[multibody] {frame_note(rf, qj)}")
    else:
        masks = [torch.as_tensor(load_mask(project, m, b, apix, frame=frame_of(project, qj), like=qj))
                 for m in s.body_masks]
    r_cons = project.summary_of(qj).get("resolution_a") or 10.0
    res0 = s.res_start_a or max(10.0, float(r_cons))
    seed_lab, seed_src = None, None
    if str(getattr(s, "seed", "off")) == "latent" and job.params.get("latent") not in (None, "", 0):
        seed_lab, seed_src = seed_labels(project, job.params["latent"], src.parts["celUid"].to_numpy(np.int64),
                                         int(s.seed_groups), log=log)
        if int((seed_lab >= 0).sum()) < 0.5 * len(seed_lab):
            raise ValueError(f"MultiBody seed latent: {seed_src['job']} holds only {int((seed_lab >= 0).sum()):,} of "
                             f"these {len(seed_lab):,} particles - give a latent job of the same particles")
    ref_prior = _ref_denmod_prior(s, log)      # (one hook: its history - per application, body - in the summary)
    r = multibody_refine(clf, torch.arange(clf.N), A.float(), torch.as_tensor(t_start).float(), torch.as_tensor(half),
                         masks, n_iter=s.n_iter, res_start=res0, step_start=s.step_deg, step_min=s.min_step_deg,
                         n_local=s.n_local, sigma_ang=s.sigma_ang_deg, sigma_shift_a=s.sigma_shift_a,
                         motion_check=s.motion_check, ref_prior=ref_prior, local_reg=bool(s.local_reg),
                         local_reg_opts=local_reg_opts(s), particle_scale=bool(s.particle_scale),
                         pose=str(s.pose), marginalize=int(s.marginalize), prior=str(s.prior), accept=str(s.accept), overlap=str(s.overlap),
                         pivot=str(s.pivot), boot_iters=int(s.boot_iters), boot_res_a=float(s.boot_res_a),
                         boot_step=float(s.boot_step_deg), boot_local=int(s.boot_local), boot_pose=str(s.boot_pose),
                         seed_groups=seed_lab, seed_res_a=float(s.seed_res_a), log=log)
    B = len(masks)
    for k in range(B):
        for h in (0, 1):
            ab._save_mrc(job.out(f"body{k + 1:02d}_half{h + 1}_unfil.mrc"), r.maps_unmasked[k][h], apix)
        ab._save_mrc(job.out(f"body{k + 1:02d}_map.mrc"), 0.5 * (r.maps[k][0] + r.maps[k][1]), apix)
        ab._save_mrc(job.out(f"body{k + 1:02d}_mask.mrc"), r.masks[k], apix)
    from .fscset import class_numbers, report_halves       # per body: the FSC set + directional FSC (cFAR)
    body_fsc, set_warn = [], []
    for k in range(B):
        rep = report_halves(job.out, f"body{k + 1:02d}_", r.maps_unmasked[k][0], r.maps_unmasked[k][1], r.masks[k],
                            apix, f"{job.name} body {k + 1}", corrected=r.fsc[k], resolution_a=r.res[k],
                            device=clf.dev, log=log)
        body_fsc.append(dict(body=k + 1, **class_numbers(rep)))
        set_warn += [f"body {k + 1}: {w}" for w in rep.get("warnings", [])]
    set_warn += prior_floor_warnings(r.history, r.reverted, s.prior)
    cons = 0.5 * (r.consensus[0] + r.consensus[1])
    ab._save_mrc(job.out("consensus_map.mrc"), cons, apix)            # the start: whole particle at the consensus poses
    # composite: the bodies' masked maps added, the consensus where the masks leave room (1 - sum M). Not
    # voltools.composite_map's average over overlaps: in an overlap each body's map (reconstructed from the particle
    # minus the others) holds only its share of the density, and the shares add up
    msum_ = torch.stack(r.masks).sum(0)
    w0 = (1 - msum_).clamp(0, 1)
    # (overlap "exclusive": every body's map holds all the density in its mask - averaged over the overlaps)
    if str(s.overlap) == "exclusive":
        # each voxel of an overlap mostly from the body whose mask is strongest there (weights ~ mask^4, summing to
        # min(1, sum of the masks)): a plain average mixed a body's sharp density with its blurred copy in the
        # neighbour's map (simulated overlapping masks, composite at the hinge vs the truth 0.922)
        p4 = torch.stack(r.masks) ** 4
        wk_ = p4 / p4.sum(0).clamp_min(1e-12) * msum_.clamp(max=1.0)
        comp = {f"half{h + 1}": w0 * r.consensus[h] + sum(
            wk_[k] * r.maps_unmasked[k][h] for k in range(len(r.maps))) for h in (0, 1)}
        del p4, wk_
    else:
        comp = {f"half{h + 1}": w0 * r.consensus[h] + sum(m_[h] for m_ in r.maps) for h in (0, 1)}
    comp["map"] = 0.5 * (comp["half1"] + comp["half2"])
    del w0
    ab._save_mrc(job.out("composite_map.mrc"), comp["map"].cpu(), apix)
    ab._save_mrc(job.out("map.mrc"), comp["map"].cpu(), apix)
    ab._save_mrc(job.out("map_nomask.mrc"), comp["map"].cpu(), apix)
    for h in (1, 2):
        ab._save_mrc(job.out(f"half{h}_unfil.mrc"), comp[f"half{h}"].cpu(), apix)
    from .maputil import dip_entry, dip_note
    c0_, c1_ = r.consensus[0].to(clf.dev), r.consensus[1].to(clf.dev)
    cons_fsc = [ab.corrected_masked_fsc(c0_, c1_, m.to(clf.dev)) for m in r.masks]
    cons_res = [round(ab.resolution_from_fsc(f_, box_a), 2) for f_ in cons_fsc]
    cons_unm = ab.resolution_from_fsc(ab.fsc_maps(c0_, c1_), box_a)
    # each consensus curve's own bridge decision (a flagged comparator is said as such, with its unmasked value)
    cons_dip = [dip_entry(ab.fsc_info_of(f_), box_a, cons_unm) for f_ in cons_fsc]
    del c0_, c1_, cons_fsc
    pca = principal_motions(r, rank=max(1, int(s.n_modes)))
    K = min(s.n_modes, len(pca["share"]))
    rel = motion_reliability(r, pca, K)
    cut = reliable_cut(clf.N)
    pca["reliability"], pca["cut"] = rel, cut
    if rel is not None:
        log("[multibody] motions, split-frequency score correlation (pose noise ~0, a real motion high): " + ", ".join(
            f"{c + 1}: {x:.2f}" + ("" if x >= cut else " (noise)") for c, x in enumerate(rel)) + f"; threshold {cut:.2f}")
        noise = [c + 1 for c, x in enumerate(rel) if x < cut]
        if noise:
            set_warn.append(f"motion{'s' if len(noise) > 1 else ''} {', '.join(map(str, noise))}: the two independent "
                            f"estimates of each particle's body poses do not agree on {'them' if len(noise) > 1 else 'it'} "
                            f"(score correlation < {cut:.2f}): pose noise rather than motion")
    for c in range(K):
        for i, v in enumerate(motion_series(r, pca, c, s.n_frames)):
            ab._save_mrc(job.out(f"motion{c + 1:02d}_frame{i + 1:02d}.mrc"), v, apix)
    # per-particle table: consensus pose, every body's relative rotation (rot vector, deg) and shift
    rv = torch.rad2deg(torch.stack([rotvec(r.Q[:, k]) for k in range(B)], 1)).numpy().astype(np.float32)
    cols = dict(rot=np.asarray(poses["rot"], np.float32), tilt=np.asarray(poses["tilt"], np.float32),
                psi=np.asarray(poses["psi"], np.float32), shift_x_a=t_start[:, 0].astype(np.float32),
                shift_y_a=t_start[:, 1].astype(np.float32), half=np.asarray(half, np.uint8))
    for k in range(B):
        rk, tk, pk = ab.matrix_to_euler(r.A[:, k])
        cols.update({f"body{k + 1}_rot": rk.numpy(), f"body{k + 1}_tilt": tk.numpy(), f"body{k + 1}_psi": pk.numpy(),
                     f"body{k + 1}_shift_x_a": r.t[:, k, 0].numpy(), f"body{k + 1}_shift_y_a": r.t[:, k, 1].numpy(),
                     f"body{k + 1}_turn_deg": np.linalg.norm(rv[:, k], axis=1),
                     **{f"body{k + 1}_rotvec_{a}": rv[:, k, i] for i, a in enumerate("xyz")},
                     **{f"body{k + 1}_d{a}_a": r.d[:, k, i].numpy() for i, a in enumerate("xyz")}})
    for c in range(K):
        cols[f"motion{c + 1}"] = pca["scores"][:, c].numpy()
    _write_results(project, job, src, np.arange(clf.N), cols)
    figure(job.out("multibody.png"), r, pca, f"{job.name} · {clf.N:,} particles · {B} bodies")
    from .plots3d import fsc_figure
    fsc_figure(job.out("fsc.png"), [(f"body {k + 1}", r.fsc[k].numpy()) for k in range(B)], box_a, apix, job.name,
               heading="Body half-map FSC (corrected, body masks)")
    summ = dict(particles=int(clf.N), bodies=B, duplicates_removed=n_dup, apix=round(apix, 4), box=b,
                body_resolution_a=[round(x, 2) for x in r.res], consensus_body_resolution_a=cons_res,
                bodies_left_at_consensus=[k + 1 for k in (r.reverted or [])], held_out=r.held_out,
                centres_a=np.round(r.centres_a, 1).tolist(),
                turn_median_deg=[round(float(np.median(np.linalg.norm(rv[:, k], axis=1))), 2) for k in range(B)],
                motion_share=[round(float(x), 4) for x in pca["share"][:K]],
                motion_features=pca["names"], motion_components=np.round(pca["components"][:K].numpy(), 4).tolist(),
                motion_split_r=None if rel is None else [round(x, 3) for x in rel],
                motion_status=None if rel is None else ["reproducible" if x >= cut else "noise" for x in rel],
                motion_split_threshold=round(cut, 3),
                history=r.history, wall_seconds=round(time.perf_counter() - t_wall, 1), body_fsc=body_fsc,
                warnings=set_warn + [dip_note(e_, label=f"consensus in body {k + 1}'s mask")
                                     for k, e_ in enumerate(cons_dip) if e_],
                **({"consensus_body_fsc_dip": cons_dip} if any(cons_dip) else {}))
    from .frames import stamp
    fr_ = rf.record(project) if rf is not None else frame_of(project, qj)
    if fr_:                 # a region's frame (its own, or the poses job's maps'): recorded, the maps' header origin set
        summ["frame"] = fr_
        log(f"[multibody] maps in the region's frame (centre {fr_['centre_a']} A from the consensus box centre): "
            f"header origin set on {stamp(job, fr_)} files, so they open on the consensus map")
    from . import validation as vl
    extra = []
    if r.seed is not None:
        summ["seed"] = dict(seed_src or {}, **r.seed)
        extra.append(vl._reason("seed_groups_pooled", "unknown",
                                f"The bodies' start poses come from groups of particles made with both half sets "
                                f"together ({(seed_src or {}).get('job', 'a latent job')}: the class-seeded start); each "
                                f"half set's fits used its own maps at {float(s.seed_res_a):.0f} A."))
    vl.attach(project, job, summ, log=log, resolution_a=min(r.res) if len(r.res) else None, box_a=box_a, qj=qj, pj=pj,
              src=src, half=half, history=vh, own_half_start=True,
              start=vl.start_info(project, kind="own_half_maps"), extra=extra)
    put_json(job.out("motions.json"),
             dict(features=pca["names"], share=summ["motion_share"], components=summ["motion_components"],
                  sd=[round(float(x), 4) for x in pca["sd"][:K]], split_r=summ["motion_split_r"],
                  status=summ["motion_status"]))
    if ref_prior is not None:
        summ["ref_denmod"] = ref_prior.history
        from .refdenmod import old_job_note
        if old_job_note(job):
            summ["ref_denmod_note"] = old_job_note(job)
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    if not s.get("bodies"):
        return ""
    st = s.get("motion_status") or []
    return (f"{s['bodies']} bodies · " + " / ".join(f"{x:.1f}" for x in s.get("body_resolution_a", [])) + " Å"
            + (f" · PC1 {s['motion_share'][0] * 100:.0f}%" + (" (noise)" if st and st[0] == "noise" else "")
               if s.get("motion_share") else ""))


def _draw(path, r: MultiBodyResult, pca: dict, title_: str):
    from .plotstyle import T, grid_y, plt, title, top
    B = len(r.maps)
    rv = torch.rad2deg(torch.stack([rotvec(r.Q[:, k]) for k in range(B)], 1)).numpy()
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6))
    fig.subplots_adjust(left=0.06, right=0.98, top=top(fig, 0.75), bottom=0.16, wspace=0.3)
    ax = axs[0]
    for k in range(B):
        ax.hist(np.linalg.norm(rv[:, k], axis=1), bins=40, histtype="step", lw=1.8, color=T.series[k % len(T.series)],
                label=f"body {k + 1} ({r.res[k]:.1f} Å)")
    ax.set_xlabel("turn from the consensus pose (deg)")
    ax.set_ylabel("particles")
    ax.legend(frameon=False, fontsize=8)
    grid_y(ax)
    ax = axs[1]
    K = min(8, len(pca["share"]))
    rel = pca.get("reliability")
    cut = pca.get("cut", MOTION_RELIABLE)
    cols = [T.series[0] if rel is None or k >= len(rel) or rel[k] >= cut else T.ink3 for k in range(K)]
    sh_ = pca["share"][:K].numpy() * 100
    ax.bar(np.arange(1, K + 1), sh_, color=cols)
    if rel is not None:                               # each checked motion's split-frequency score correlation
        for k, x in enumerate(rel[:K]):
            ax.text(k + 1, sh_[k], f"r {x:.2f}" + ("" if x >= cut else "\nnoise"), ha="center",
                    va="bottom", fontsize=7, color=T.ink2)
    ax.set_xlabel("principal motion" + ("" if rel is None else " (grey: pose noise)"))
    ax.set_ylabel("variance (%)")
    grid_y(ax)
    ax = axs[2]
    sc = pca["scores"].numpy()
    if sc.shape[1] >= 2:
        ax.hist2d(sc[:, 0], sc[:, 1], bins=50, cmap=T.density)
        ax.set_xlabel("motion 1")
        ax.set_ylabel("motion 2")
    title(fig, "Multi-body refinement", title_)
    fig.savefig(path)
    plt.close(fig)


def figure(path, r, pca, title_):
    from .plotstyle import themed
    return themed(_draw)(path, r, pca, title_)


def spec():
    """The MultiBody entry of jobs.registry()."""
    from .jobs import _PARTICLES
    from .jobspec import Input, JobSpec
    return JobSpec("MultiBody", "multi-body refinement: rigid bodies (one mask each) refined per particle with the "
                   "others subtracted, the principal motions between them", MultiBodySettings,
                   (Input("particles", tuple(x for x in _PARTICLES if x != "SymExpand"), doc="particles"),
                    Input("poses", ("Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "InitialModel",
                                    "Reconstruct", "Sieve"),
                          doc="the consensus refinement (poses, half sets)"),
                    Input("latent", SEED_TYPES, optional=True,
                          doc="optional: a Modes3D or ModeMaps job of the same particles, whose "
                              "coordinates group the particles for the class-seeded start (seed latent)")),
                   multibody_job, run_multibody, key=key, figures=("multibody.png", "fsc.png"))

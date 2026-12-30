# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A global first stage for a model far from its map's state (RefineModel `global_fit`): the model's domains pulled into
the map as rigid bodies by entropic optimal transport, coarse to fine, from several starts.

RefineModel's morph stage (morphfit.py) moves rigid bodies by a translation search within 16 A and a local rotation by
L-BFGS on the density at the atoms: a domain turned about a hinge so that it lies partly over another domain's density
or over empty space can stay where it is. This stage compares the model and the map as two clouds of mass instead (the
global guidance of Raghu et al. 2025, there on a diffusion model's sample; here on the model's rigid domains, without a
network):

1. The map as a point cloud (`Grid`, `map_cloud`): the map cut to the model's box + PAD_A, averaged in blocks of about
   a quarter of the level's resolution (coarser when the cloud would hold over MAX_PER_RES points per residue), low-passed
   to the level's resolution, the densest blocks holding VOLUME x the model's volume kept; each a point weighted by its
   density, the model's mass in total.
2. The model as a point cloud: one point per polymer residue (C-alpha / P), weighted by its atoms' scattering (zs).
3. Unbalanced entropic optimal transport between them (`sinkhorn`: log-domain Sinkhorn iterations, cost |x - y|^2 / 2,
   entropy eps = blur^2, marginals relaxed by KL of reach REACH_A as in Chizat et al. 2018 / Sejourne et al. 2019, so
   density the model lacks - a micelle, a missing partner - and residues the map lacks need not be matched): per
   residue the barycentre of the density it sends its mass to, minus the barycentre of the model's transport onto
   itself (the debiasing of Feydy et al. 2019: the blur's pull towards the cloud's centre removed) = its displacement.
4. Rigid bodies (`rigid_step`): per domain the rotation + translation that best follows its residues' displacements
   (each weighted by the mass it sends), with soft links - the residues on both sides of a domain boundary in a chain
   held to move together (LINK_W) - by L-BFGS. A new transport after each step until the domains stop moving (STOP_A),
   at each level of LEVELS (map resolution, blur) from coarse to fine.
5. Several starts: the model as given and starts - 1 others with every domain turned by a random rotation of up to
   PERTURB_DEG about its centre and shifted by up to PERTURB_A, each run through 3 - 4. The result whose model map
   correlates best with the map in a fixed mask (the map's own densest region at the last level; `score`) is taken; a
   domain whose local correlation fell goes back (`domain_check`); the result is kept when it beats the model as given
   by MIN_GAIN, otherwise nothing moves.
6. The joins between domains relaxed with every atom held (morphfit.pull); RefineModel's own stages follow (the morph,
   the blur levels, rotamers, B factors).
7. `two_paths`: refine_model is run with the stage and, when the stage moved the model, again from the model as given;
   the refined model with the higher local correlation (`compare_fits`) is returned. Every choice uses the map only.

Measured (scripts/globalfit_eval.py): 10 public EMDB maps of four
proteins in 2 - 4 states, other state's deposited model as the start: C-alpha RMSD to the map's model median -0.05 A
against the job without it (95 % -0.86 .. +0.01; 3 maps 0.7 - 2.9 A better, none worse by > 0.03 A), FSC 0.5 worse by
more than a shell on 1 map, 3x the time: the pre-stated rule failed, the option stays off by default.

Domains: modelprior.domains (a prediction's PAE domains when the model is one, else each chain's structural domains,
fragments.structural_split). Reported (`global_stage`'s record, RefineModel summary `global_fit`): domains, per start the
score and the move, the start kept, the residues moved (rms, largest) and the time.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

LEVELS = ((12.0, 6.0), (8.0, 4.0), (6.0, 3.0))   # (map resolution A, blur A) coarse to fine; a level finer than the map's
                                                 # resolution runs at the map's (blur scaled with it)
REACH_A = 10.0          # the unbalanced transport's reach (A): mass further than ~this from any partner may stay unmatched
                        # (dev, the stage alone: 5 the same, 20 worse on 5 of 6 - the model forced into extra density)
VOLUME = 0.8            # the map cloud: the densest blocks holding this x the model's volume (dev maps: 1.2 sent the transmembrane
                        # domains of two transporters into the micelle, 7.6 -> 11 - 13 A after the stage; 0.8: 3.6 - 4.6 A)
ATOM_VOLUME_A3 = 18.0   # ... the model's volume: this per heavy atom (protein: ~1.21 A^3 / Da)
MAX_PER_RES = 6         # ... at most about this many points per residue (coarser blocks otherwise)
PAD_A = 20.0            # the map cut to the model's box + this
SINK_ITERS = 40         # Sinkhorn iterations per transport (warm-started from the last one)
SELF_ITERS = 15         # ... for the model's transport onto itself
STEPS = 12              # transport + rigid step cycles per level at most
STOP_A = 0.1            # ... until no domain moved more than this (rms over its residues)
LINK_W = 5.0            # a link's weight (x the mean residue weight) holding the two residues of a domain boundary together
                        # (dev, full job: 5 vs 50 - C-alpha RMSD after both paths median -0.11 vs -0.03 A against the
                        # job without the stage, none worse by more than 0.06 A either way; 200 lost the transporter gains)
RIGID_ITERS = 40        # L-BFGS iterations of a rigid step
STARTS = 8              # starts: the model as given + random domain perturbations
PERTURB_DEG = 12.0      # a start's random turn of each domain (degrees, uniform up to this)
PERTURB_A = 3.0         # ... and shift (A, uniform up to this)
MIN_GAIN = 0.005        # the best start replaces the model when its score beats the model's by this
DOMAIN_CHECK = True     # a domain keeps its move only when its local correlation (morphfit's contrast) at max(8 A, 2 r)
                        # and at 1.4 r does not fall in sum; the others go back to where they were
DOMAIN_RULE = "sum"     # ... "sum": reverted when the two gains sum to < 0; "either": when either is < 0
HIERARCHY = False       # at each level the whole model (and each chain) as one body before the domains (dev: neutral)
SCORE_RES_A = 0.0       # the score's resolution (A, not finer than the map's); 0: the last level's (dev: 4.5 A neutral)
CHUNK = 1 << 24         # cost-matrix elements per chunk
MODES = ("off", "on")


def mode_of(v) -> str:
    s = str(getattr(v, "global_fit", v) or "off").strip().lower()
    s = {"false": "off", "0": "off", "no": "off", "true": "on", "1": "on", "yes": "on"}.get(s, s)
    if s not in MODES:
        raise ValueError(f"global_fit {s!r}: off or on")
    return s


# ============================================================================================ grids and clouds
class Grid:
    """The map cut to a box (lo .. hi A, x y z), averaged in cubic blocks of k voxels: data (z, y, x), the block size
    `step` (A) and the origin of block (0, 0, 0)'s centre (x y z A)."""

    def __init__(self, v, apix: float, origin, lo, hi, step_a: float, dev):
        import torch.nn.functional as F
        V = (v.detach() if torch.is_tensor(v) else torch.as_tensor(np.asarray(v, np.float32))).to(dev, torch.float32)
        o = np.asarray(origin, np.float64)
        n = np.array([V.shape[2], V.shape[1], V.shape[0]])
        i0 = np.clip(np.floor((np.asarray(lo) - o) / apix).astype(int), 0, n - 1)
        i1 = np.clip(np.ceil((np.asarray(hi) - o) / apix).astype(int) + 1, i0 + 1, n)
        c = V[i0[2]:i1[2], i0[1]:i1[1], i0[0]:i1[0]]
        del V
        k = max(1, int(round(step_a / apix)))
        self.k, self.step = k, k * float(apix)
        self.data = F.avg_pool3d(c[None, None], k, stride=k, ceil_mode=True)[0, 0] if k > 1 else c.clone()
        self.o = torch.as_tensor(o + i0 * apix + (k - 1) / 2.0 * apix, device=dev, dtype=torch.float32)
        self.dev = dev

    @property
    def shape(self):
        return tuple(self.data.shape)

    def blurred(self, res_a: float) -> torch.Tensor:
        return blur(self.data, self.step, 0.225 * res_a)

    def centres(self, flat: torch.Tensor) -> torch.Tensor:
        """Block centres (x y z A) of flat (z, y, x) indices."""
        nz, ny, nx = self.shape
        iz, iy, ix = flat // (ny * nx), (flat // nx) % ny, flat % nx
        return torch.stack([ix, iy, iz], 1).float() * self.step + self.o

    def splat(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Weights w at points x spread trilinearly over the blocks: (z, y, x)."""
        nz, ny, nx = self.shape
        p = (x - self.o) / self.step
        i0 = torch.floor(p).long()
        f = p - i0
        out = torch.zeros(nz * ny * nx, device=x.device)
        size = torch.tensor([nx, ny, nz], device=x.device)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    idx = i0 + torch.tensor([dx, dy, dz], device=x.device)
                    ww = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                    ok = ((idx >= 0) & (idx < size)).all(1)
                    lin = (idx[:, 2] * ny + idx[:, 1]) * nx + idx[:, 0]
                    out.index_add_(0, lin[ok], (ww * w)[ok])
        return out.view(nz, ny, nx)


def blur(t: torch.Tensor, step: float, sigma_a: float) -> torch.Tensor:
    """A Gaussian of sd sigma_a (A) over a (z, y, x) grid of spacing step."""
    dev = t.device
    kz = torch.fft.fftfreq(t.shape[0], step, device=dev)
    ky = torch.fft.fftfreq(t.shape[1], step, device=dev)
    kx = torch.fft.rfftfreq(t.shape[2], step, device=dev)
    k2 = kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2
    return torch.fft.irfftn(torch.fft.rfftn(t) * torch.exp(-2 * math.pi ** 2 * sigma_a ** 2 * k2), s=t.shape)


def top_volume(dens: torch.Tensor, n_keep: int) -> torch.Tensor:
    """Flat indices of the n_keep densest blocks (positive density only)."""
    flat = dens.reshape(-1)
    n_keep = int(min(max(1, n_keep), int((flat > 0).sum()) or 1))
    return torch.topk(flat, n_keep).indices


def map_cloud(grid: Grid, res_a: float, volume_a3: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The level's map cloud: (points (m, 3), weights (m,) summing to 1, flat indices)."""
    d = grid.blurred(res_a)
    idx = top_volume(d, int(round(VOLUME * volume_a3 / grid.step ** 3)))
    w = d.reshape(-1)[idx].clamp_min(0)
    w = w / w.sum().clamp_min(1e-12)
    return grid.centres(idx), w, idx


# ============================================================================================ transport
def _softmin(eps: float, x: torch.Tensor, y: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """-eps log sum_j exp(h_j - |x_i - y_j|^2 / (2 eps)) per i (chunked over i)."""
    out = torch.empty(len(x), device=x.device, dtype=x.dtype)
    cs = max(1, CHUNK // max(1, len(y)))
    for i in range(0, len(x), cs):
        C = torch.cdist(x[i:i + cs], y).pow(2) * 0.5
        out[i:i + cs] = -eps * torch.logsumexp(h[None, :] - C / eps, dim=1)
    return out


def _barycentre(eps: float, x: torch.Tensor, y: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per i: sum_j p_ij y_j with p_ij = softmax_j(h_j - |x_i - y_j|^2 / (2 eps)), and the log of the row's sum."""
    out = torch.empty_like(x)
    lse = torch.empty(len(x), device=x.device, dtype=x.dtype)
    cs = max(1, CHUNK // max(1, len(y)))
    for i in range(0, len(x), cs):
        L = h[None, :] - torch.cdist(x[i:i + cs], y).pow(2) * (0.5 / eps)
        lse[i:i + cs] = torch.logsumexp(L, dim=1)
        out[i:i + cs] = torch.softmax(L, dim=1) @ y
    return out, lse


def sinkhorn(x, a, y, b, blur_a: float, reach_a: float | None = -1.0, iters: int | None = None, init=None) -> dict:
    """Entropic transport of mass a at x onto mass b at y (cost |x - y|^2 / 2, eps = blur^2; reach: KL-relaxed marginals,
    None: balanced; default REACH_A). Returns {f, g (dual potentials), target (per x the barycentre of what it is sent
    to), mass (per x the share of its mass sent)}."""
    reach_a = REACH_A if reach_a is not None and reach_a < 0 else reach_a
    iters = SINK_ITERS if iters is None else int(iters)
    eps = float(blur_a) ** 2
    lam = 1.0 if reach_a is None else 1.0 / (1.0 + eps / float(reach_a) ** 2)
    la, lb = a.clamp_min(1e-30).log(), b.clamp_min(1e-30).log()
    f, g = (torch.zeros(len(x), device=x.device), torch.zeros(len(y), device=x.device)) if init is None else init
    for _ in range(iters):
        g = lam * _softmin(eps, y, x, la + f / eps)
        f = lam * _softmin(eps, x, y, lb + g / eps)
    tgt, lse = _barycentre(eps, x, y, lb + g / eps)
    mass = torch.exp(f / eps + lse).clamp_max(1e6)        # sum_j P_ij / a_i
    return dict(f=f, g=g, target=tgt, mass=mass)


def self_barycentre(x, a, blur_a: float, iters: int | None = None) -> torch.Tensor:
    """The barycentre each point of a cloud is sent to in its balanced transport onto itself (symmetric Sinkhorn)."""
    iters = SELF_ITERS if iters is None else int(iters)
    eps = float(blur_a) ** 2
    la = a.clamp_min(1e-30).log()
    f = torch.zeros(len(x), device=x.device)
    for _ in range(iters):
        f = 0.5 * (f + _softmin(eps, x, x, la + f / eps))
    return _barycentre(eps, x, x, la + f / eps)[0]


# ============================================================================================ rigid bodies
def rotation(w: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) of rotation vectors w (..., 3) (Rodrigues)."""
    th = torch.sqrt((w * w).sum(-1, keepdim=True) + 1e-12)
    k = w / th
    K = torch.zeros(w.shape[:-1] + (3, 3), device=w.device, dtype=w.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = k[..., 2], -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    return eye + s * K + (1 - c) * (K @ K)


def rigid_step(P: torch.Tensor, D: torch.Tensor, w: torch.Tensor, lab: torch.Tensor, nb: int, links: torch.Tensor,
               link_w: float | None = None, iters: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per body (labels lab of the points P) the rotation R about its weighted centre c and shift t minimising
    sum_i w_i |R (P_i - c) + c + t - D_i|^2 + link_w mean(w) sum_links |move_a - move_b|^2. Returns (R (nb, 3, 3),
    T (nb, 3)) with P -> P R^T + T per body. Defaults: LINK_W, RIGID_ITERS."""
    link_w = LINK_W if link_w is None else float(link_w)
    iters = RIGID_ITERS if iters is None else int(iters)
    wsum = torch.zeros(nb, device=P.device).index_add_(0, lab, w).clamp_min(1e-12)
    c = torch.zeros(nb, 3, device=P.device).index_add_(0, lab, w[:, None] * P) / wsum[:, None]
    q = torch.zeros(nb, 6, device=P.device, requires_grad=True)
    kl = float(link_w) * float(w.mean())
    W = float(w.sum().clamp_min(1e-12))
    opt = torch.optim.LBFGS([q], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-12)

    def moved(q_):
        R = rotation(q_[:, :3])
        return torch.einsum("nij,nj->ni", R[lab], P - c[lab]) + c[lab] + q_[lab, 3:]

    def closure():
        opt.zero_grad()
        Q = moved(q)
        e = (w * ((Q - D) ** 2).sum(1)).sum()
        if len(links):
            m = Q - P
            e = e + kl * ((m[links[:, 0]] - m[links[:, 1]]) ** 2).sum()
        e = e / W
        e.backward()
        return e
    try:
        opt.step(closure)
    except (RuntimeError, ValueError):
        pass
    q = q.detach()
    if not bool(torch.isfinite(q).all()):
        q = torch.zeros_like(q)
    R = rotation(q[:, :3])
    T = c - torch.einsum("nij,nj->ni", R, c) + q[:, 3:]
    return R, T


def boundary_links(chain: np.ndarray, lab: np.ndarray, pts: np.ndarray, rep_name: np.ndarray) -> np.ndarray:
    """Pairs (i, i + 1) of consecutive residues of a chain (C-alphas within 4.5 A, else P / other points within 8 A)
    in different domains; all arrays per polymer residue in chain order."""
    d = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    lim = np.where((rep_name[1:] == "CA") & (rep_name[:-1] == "CA"), 4.5, 8.0)
    k = np.flatnonzero((chain[1:] == chain[:-1]) & (d < lim) & (lab[1:] != lab[:-1]))
    return np.stack([k, k + 1], 1) if len(k) else np.zeros((0, 2), int)


# ============================================================================================ score
def score(grid: Grid, dens: torch.Tensor, mask: torch.Tensor, x: torch.Tensor, zs: torch.Tensor, res_a: float) -> float:
    """Correlation of the model's map (atoms zs, Gaussians of the level's resolution) with the map (dens) over the
    mask's blocks (sqrt(p1) sqrt(p2) denominator)."""
    with torch.no_grad():
        m = blur(grid.splat(x, zs), grid.step, 0.225 * res_a).reshape(-1)[mask]
        d = dens.reshape(-1)[mask]
        m, d = m - m.mean(), d - d.mean()
        den = (m * m).sum().clamp_min(1e-30).sqrt() * (d * d).sum().clamp_min(1e-30).sqrt()
        return float((m * d).sum() / den)


# ============================================================================================ the stage
def _levels(res_a: float) -> list:
    out = []
    for r, b in LEVELS:
        rr = max(float(r), float(res_a))
        bb = b * rr / r
        if not out or rr < out[-1][0] - 0.25:
            out.append((rr, bb))
    return out


def _perturb(P: torch.Tensor, lab: np.ndarray, nb: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """A random turn (<= PERTURB_DEG about the body's centre) and shift (<= PERTURB_A) per body: (R, T)."""
    dev = P.device
    labt = torch.as_tensor(lab, device=dev)
    cnt = torch.bincount(labt, minlength=nb).clamp_min(1)[:, None].float()
    c = torch.zeros(nb, 3, device=dev).index_add_(0, labt, P) / cnt
    ax = rng.normal(size=(nb, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True) + 1e-12
    ang = np.radians(rng.uniform(0, PERTURB_DEG, nb))
    sh = rng.normal(size=(nb, 3))
    sh *= (rng.uniform(0, PERTURB_A, nb) / (np.linalg.norm(sh, axis=1) + 1e-12))[:, None]
    R = rotation(torch.as_tensor(ax * ang[:, None], device=dev, dtype=torch.float32))
    T = c - torch.einsum("nij,nj->ni", R, c) + torch.as_tensor(sh, device=dev, dtype=torch.float32)
    return R, T


def _compose(R1, T1, R2, T2):
    """(R2, T2) after (R1, T1)."""
    return R2 @ R1, torch.einsum("nij,nj->ni", R2, T1) + T2


def run_start(P0, a, lab_t, nb, links, levels, clouds, R, T, coarse=(), log=None, tag="") -> tuple:
    """One start: the bodies (R, T on P0) moved through the levels; coarse: coarser body sets (a body label per domain:
    the whole model, the chains) moved first at each level. Returns (R, T, record)."""
    hist = []
    sets = [(c, int(c.max()) + 1) for c in coarse] + [(torch.arange(nb, device=P0.device), nb)]
    for (res_l, blur_l), (Y, b) in zip(levels, clouds):
        init = None
        n_steps = 0
        for of, nbody in sets:
            lab_b = of[lab_t]
            lk = links if nbody == nb else links[lab_b[links[:, 0]] != lab_b[links[:, 1]]] if len(links) else links
            for _ in range(STEPS):
                P = torch.einsum("nij,nj->ni", R[lab_t], P0) + T[lab_t]
                ot = sinkhorn(P, a, Y, b, blur_l, init=init)
                init = (ot["f"], ot["g"])
                D = P + (ot["target"] - self_barycentre(P, a, blur_l))
                w = a * ot["mass"].clamp(0, 2)
                Rs, Ts = rigid_step(P, D, w, lab_b, nbody, lk)
                R, T = _compose(R, T, Rs[of], Ts[of])
                n_steps += 1
                d = (torch.einsum("nij,nj->ni", Rs[lab_b], P) + Ts[lab_b] - P).pow(2).sum(1)
                per = torch.zeros(nbody, device=P.device).index_add_(0, lab_b, d) / torch.bincount(lab_b, minlength=nbody).clamp_min(1)
                if float(per.max().sqrt()) < STOP_A:
                    break
        hist.append(dict(res=round(res_l, 2), blur=round(blur_l, 2), steps=n_steps))
    return R, T, hist


def global_stage(energy, x: torch.Tensor, v, apix: float, origin, res_a: float, labels: np.ndarray,
                 starts: int | None = None, seed: int = 0, log=print) -> tuple[torch.Tensor, dict]:
    """The stage (module docstring) on the model x (the topology's heavy atoms) in map v; labels: a domain per residue
    of modelprior.residues(T). Returns (x, record) - x unchanged when no start beats the model as given."""
    from . import morphfit as mf
    from . import modelprior as mp
    t0 = time.perf_counter()
    dev = x.device
    T_ = energy.T
    res = mp.residues(T_)
    use = np.flatnonzero(res["poly"])
    starts = STARTS if starts is None else int(starts)
    rec = dict(starts=int(starts), seed=int(seed))
    if len(use) < 10:
        rec.update(ran=False, reason="under 10 polymer residues", seconds=round(time.perf_counter() - t0, 1))
        return x, rec
    lab = np.asarray(labels, int)
    _, lab = np.unique(lab, return_inverse=True)
    nb = int(lab.max()) + 1
    atom_lab = torch.as_tensor(lab[np.asarray(res["atom_res"])], device=dev)
    rep = torch.as_tensor(res["idx"][use], device=dev)
    zs = energy.zs.detach()
    atom_res = torch.as_tensor(np.asarray(res["atom_res"]), device=dev)
    a = torch.zeros(len(res["idx"]), device=dev).index_add_(0, atom_res, zs)[torch.as_tensor(use, device=dev)]
    a = a.clamp_min(1e-6)
    a = a / a.sum()
    lab_u = torch.as_tensor(lab[use], device=dev)
    P0 = x[rep].detach().float()
    pts = P0.cpu().numpy().astype(np.float64)
    rn = np.asarray(T_.model.name).astype(str)[res["idx"][use]]
    links = torch.as_tensor(boundary_links(res["chain"][use], lab[use], pts, rn), device=dev, dtype=torch.long)
    volume = ATOM_VOLUME_A3 * float(len(x))
    levels = _levels(res_a)
    lo = x.detach().min(0).values.cpu().numpy() - PAD_A
    hi = x.detach().max(0).values.cpu().numpy() + PAD_A
    grids, clouds = [], []
    for r_l, _b in levels:
        step = max(r_l / 4.0, (VOLUME * volume / (MAX_PER_RES * len(use))) ** (1 / 3), float(apix))
        g = Grid(v, apix, origin, lo, hi, step, dev)
        Y, b, _ = map_cloud(g, r_l, volume)
        grids.append(g)
        clouds.append((Y, b))
    gs, rs_ = grids[-1], levels[-1][0]
    if SCORE_RES_A > 0:
        rs_ = max(float(SCORE_RES_A), float(res_a))
        gs = Grid(v, apix, origin, lo, hi, max(float(apix), rs_ / 4.0), dev)
    dens = gs.blurred(rs_)
    mask = top_volume(dens, int(round(VOLUME * volume / gs.step ** 3)))
    xa = x.detach()
    s_in = score(gs, dens, mask, xa, zs, rs_)
    rec.update(domains=nb, links=int(len(links)), residues=int(len(use)), levels=[[round(r, 2), round(b, 2)] for r, b in levels],
               cloud_points=[int(len(c[0])) for c in clouds], score_input=round(s_in, 4))
    log(f"[global] {len(use)} residues in {nb} domains ({len(links)} links); map clouds of "
        f"{', '.join(str(len(c[0])) for c in clouds)} points at {', '.join(f'{r:.1f}' for r, _ in levels)} A; "
        f"score as given {s_in:.3f}")
    coarse = []
    if HIERARCHY:
        coarse.append(torch.zeros(nb, dtype=torch.long, device=dev))
        dom_chain = {}
        for k in range(nb):
            cs = res["chain"][use][lab[use] == k]
            dom_chain[k] = cs[0] if len(cs) else ""
        names = list(dict.fromkeys(dom_chain.values()))
        if 1 < len(names) < nb:
            coarse.append(torch.as_tensor([names.index(dom_chain[k]) for k in range(nb)], device=dev))
    rng = np.random.default_rng(seed)
    eye = torch.eye(3, device=dev).expand(nb, 3, 3).clone()
    zero = torch.zeros(nb, 3, device=dev)
    best = None
    runs = []
    for s in range(max(1, int(starts))):
        t1 = time.perf_counter()
        R, T = (eye.clone(), zero.clone()) if s == 0 else _perturb(P0, lab[use], nb, rng)
        R, T, hist = run_start(P0, a, lab_u, nb, links, levels, clouds, R, T, coarse=coarse)
        xs = torch.einsum("nij,nj->ni", R[atom_lab], xa) + T[atom_lab]
        sc = score(gs, dens, mask, xs, zs, rs_)
        mv_ = (xs[rep] - P0).norm(dim=1)
        r = dict(start=s, score=round(sc, 4), rms_a=round(float(mv_.pow(2).mean().sqrt()), 2), max_a=round(float(mv_.max()), 2),
                 steps=[h["steps"] for h in hist], seconds=round(time.perf_counter() - t1, 1))
        runs.append(r)
        log(f"[global] start {s + 1}: score {sc:.3f}, residues moved rms {r['rms_a']:.2f} A (at most {r['max_a']:.1f} A), "
            f"steps {'/'.join(str(q) for q in r['steps'])} ({r['seconds']} s)")
        if best is None or sc > best[0]:
            best = (sc, s, xs)
    rec["runs"] = runs
    sc, s, xs = best
    rec.update(best_start=s, score=round(sc, 4))
    if DOMAIN_CHECK:
        xs, chk = domain_check(energy, xa, xs, atom_lab, nb, v, apix, origin, res_a)
        rec["domain_check"] = chk
        if chk["reverted"]:
            sc = score(gs, dens, mask, xs, zs, rs_)
            rec["score_checked"] = round(sc, 4)
            log(f"[global] {len(chk['reverted'])} of {nb} domains back where they were (their local correlation fell); "
                f"score {sc:.3f}")
    if sc < s_in + MIN_GAIN:
        rec.update(kept=False, rms_a=0.0, max_a=0.0, seconds=round(time.perf_counter() - t0, 1))
        log(f"[global] no start beats the model as given by {MIN_GAIN:g} ({sc:.3f} vs {s_in:.3f}): left as it was")
        return x, rec
    if not bool((xs - xa).abs().max() > 1e-4):
        rec.update(kept=False, rms_a=0.0, max_a=0.0, seconds=round(time.perf_counter() - t0, 1))
        log("[global] every domain back where it was: left as it was")
        return x, rec
    b0 = mf._bond_rms(energy, xs)
    x1 = mf.pull(energy, xs, torch.arange(len(xs), device=dev), xs.detach().clone(), k=mf.HOLD_K, iters=mf.JOIN_ITERS)
    d = (x1[rep] - P0).norm(dim=1)
    rec.update(kept=True, joins=dict(bond_rms_before=round(b0, 4), bond_rms_after=round(mf._bond_rms(energy, x1), 4)),
               rms_a=round(float(d.pow(2).mean().sqrt()), 2), max_a=round(float(d.max()), 2),
               moved_over_3a=int((d > 3.0).sum()), score_after_joins=round(score(gs, dens, mask, x1.detach(), zs, rs_), 4),
               seconds=round(time.perf_counter() - t0, 1))
    log(f"[global] start {s + 1} kept: score {s_in:.3f} -> {sc:.3f}; residues moved rms {rec['rms_a']:.2f} A, "
        f"{rec['moved_over_3a']} over 3 A; joins: bond rmsd {b0:.3f} -> {rec['joins']['bond_rms_after']:.3f} A "
        f"({rec['seconds']} s)")
    del grids, clouds, dens
    return x1, rec


def domain_check(energy, x0: torch.Tensor, x1: torch.Tensor, atom_lab: torch.Tensor, nb: int, v, apix: float, origin,
                 res_a: float) -> tuple[torch.Tensor, dict]:
    """Each domain's local correlation (morphfit.local_cc: the contrast of its atoms' density) at max(8 A, 2 r) and at
    1.4 r, as given (x0) and moved (x1); a domain whose two gains sum to less than 0 goes back to x0. Returns (x,
    record)."""
    from . import modelrefine as mr
    from . import morphfit as mf
    dev = x1.device
    both = torch.cat([x0, x1])
    gains = []
    for rr in (mf.morph_resolution(res_a), 1.4 * float(res_a)):
        mo = mf.moments(mr.MapLevel(v, apix, origin, rr, both, dev, pad_a=14.0), rr)
        gains.append((mf.local_cc(mo, x1, energy.zs, atom_lab, nb) - mf.local_cc(mo, x0, energy.zs, atom_lab, nb)).cpu().numpy())
        del mo
    g0, g1 = np.nan_to_num(gains[0]), np.nan_to_num(gains[1])
    back = ((g0 < 0) | (g1 < 0)) if DOMAIN_RULE == "either" else ((g0 + g1) < 0)
    x = torch.where(torch.as_tensor(back, device=dev)[atom_lab][:, None], x0, x1)
    return x, dict(reverted=[int(k) for k in np.flatnonzero(back)], gain_coarse=[round(float(q), 3) for q in g0],
                   gain_fine=[round(float(q), 3) for q in g1])


def compare_fits(energy, xa: torch.Tensor, xb: torch.Tensor, v, apix: float, origin, res_a: float) -> tuple[float, float]:
    """Two placements of one model compared by their local correlation (morphfit.local_cc over all atoms) summed at
    max(8 A, 2 r) and 1.4 r: (score a, score b)."""
    from . import modelrefine as mr
    from . import morphfit as mf
    both = torch.cat([xa.detach(), xb.detach()])
    sa = sb = 0.0
    for rr in (mf.morph_resolution(res_a), 1.4 * float(res_a)):
        mo = mf.moments(mr.MapLevel(v, apix, origin, rr, both, xa.device, pad_a=14.0), rr)
        sa += float(mf.local_cc(mo, xa.detach(), energy.zs))
        sb += float(mf.local_cc(mo, xb.detach(), energy.zs))
        del mo
    return sa, sb


def two_paths(refine, model, v, apix: float, res_a: float, opts: dict, kw: dict, log=print) -> dict:
    """refine_model with the global stage, and - when the stage moved the model - again from the model as given; the
    refined model that fits the map better (compare_fits) is returned. A domain the stage leaves a little off can trap
    the morph and the refinement that would have brought it in from where it was; on the development maps the map's
    local correlation of the two refined models ranked them as their RMSD to the deposited model did, 6 of 6. The
    summary's global_fit has both scores (`paths`), `chosen`, `used` (the stage's path won; `kept` is the stage's own
    decision to move the model) and both times."""
    import time as _t
    t0 = _t.perf_counter()
    log("[global] path 1 of 2: with the global stage")
    ra = refine(model, v, apix, res_a, global_fit=dict(opts, _path=True), log=log, **kw)
    g = ra["summary"].get("global_fit") or {}
    ta = round(_t.perf_counter() - t0, 1)
    if not g.get("kept"):
        g.update(chosen="as_given", used=False, seconds_paths=[ta])
        return ra
    log("[global] path 2 of 2: from the model as given")
    rb = refine(model, v, apix, res_a, global_fit=None, log=log, **kw)
    tb = round(_t.perf_counter() - t0 - ta, 1)
    from . import modelrefine as mr
    from . import modelval as mv
    T = ra["topology"]
    dev = kw.get("device") or mv._dev()
    xa = torch.as_tensor(np.asarray(ra["model"].xyz, np.float32)[: T.n], device=dev)
    xb = torch.as_tensor(np.asarray(rb["model"].xyz, np.float32)[: T.n], device=dev)
    sa, sb = compare_fits(mr.Energy(T, dev), xa, xb, v, apix, kw.get("origin_a", (0.0, 0.0, 0.0)), res_a)
    take_a = sa >= sb
    log(f"[global] refined with the global stage: local correlation {sa:.3f}; from the model as given: {sb:.3f} - "
        f"{'the global stage' if take_a else 'the model as given'} kept")
    r = ra if take_a else rb
    g = dict(g, paths=dict(global_fit=round(sa, 4), as_given=round(sb, 4)), chosen="global_fit" if take_a else "as_given",
             used=bool(take_a), seconds_paths=[ta, tb])        # kept: the stage moved the model; used: its path won
    r["summary"]["global_fit"] = g
    return r


def domain_labels(T, x, prior: dict | None = None) -> tuple[np.ndarray, str]:
    """The bodies: modelprior.domains (a prediction's PAE domains, else each chain's structural domains)."""
    from . import modelprior as mp
    p = prior or {}
    conf = p.get("confidence") or mp.prior_confidence(T, p, log=lambda *_: None)   # (its log line: the prior's setup)
    return mp.domains(conf, np.asarray(x, np.float64))


def setup(energy, T, x: torch.Tensor, opts: dict, v, apix: float, origin, res_a: float, prior: dict | None = None,
          log=print) -> tuple[torch.Tensor, dict]:
    """refine_model's global stage on the geometry-relaxed x: opts {mode, starts, seed, labels (optional: a domain per
    residue of modelprior.residues(T))}. Returns (x, record)."""
    if opts.get("labels") is not None:
        lab, method = np.asarray(opts["labels"], int), "given"
    else:
        lab, method = domain_labels(T, x.detach().cpu().numpy(), prior)
    x, rec = global_stage(energy, x, v, apix, origin, res_a, lab, starts=int(opts.get("starts", STARTS) or STARTS),
                          seed=int(opts.get("seed", 0) or 0), log=log)
    rec["domain_method"] = method
    return x, rec


__all__ = ["MODES", "mode_of", "Grid", "map_cloud", "sinkhorn", "self_barycentre", "rigid_step", "score", "global_stage",
           "domain_labels", "setup"]

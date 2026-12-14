# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Pulling a model into its density before real-space refinement: RefineModel's `morph` stage.

A model docked from another state (a deposited structure of another functional state, a prediction) sits in its map
with some parts several to tens of A from their density. RefineModel's refinement is local - blur levels 2r, 1.4r, r,
atoms move ~1-2 A - so such parts never reach their density (Terwilliger et al. 2012 call it the radius of
convergence; Phenix morphs, ISOLDE / Namdinator fit flexibly). This stage runs before it, at the morph resolution
r_m (default max(8 A, 2 r)), on the map blurred to r_m (modelrefine.MapLevel):

A  rigid bodies, coarse to fine: the model's structural domains (modelmorph.structural_domains: spectral clustering
   of the residue contact graph, across chains) at 2, 4 and 8 bodies, then, for a model of several chains, each chain
   (a chain over CHAIN_SPLIT residues cut into its own domains). Per body set: an exhaustive translation search per
   body within RIGID_SEARCH_A (the score table below on the residues' C-alpha / P atoms), then rotation + shift of every
   body by L-BFGS (modelmorph.rigid_pieces: covalent links between bodies as soft springs, a weak elastic network across
   their contacts); a body keeps its move only when its mean density gains at r_m (>= BODY_GAIN) and does not lose at
   1.4 r.
B  a smooth shift field (Terwilliger et al. 2012's density-guided deformation), per residue i and trial shift t on a
   cubic grid of step SHIFT_STEP_A within +-s:
       s_j(t) = sum_{a in j} z_a rho(x_a + t)                          (rho: the blurred map, z-scored at the atoms)
       S_i(t) = sum_j w_ij s_j(t) / sum_j w_ij n_j,   w_ij = exp(-d_ij^2 / 2 sigma_w^2)   (a window of residues)
       t_i = argmax_t S_i(t) - lambda |t|^2  (parabolic per axis between grid points)
       g_i = S_i(t_i) - S_i(0),   c_i = clip((g_i - G0) / (G1 - G0), 0, 1)                 (confidence)
       u_i = sum_j v_ij c_j t_j / sum_j v_ij                            (smoothing: an unsure neighbour votes for 0)
   every atom moved by its residue's u, the geometry relaxed (restraints + the blurred map, RELAX_ITERS of L-BFGS),
   repeated until the rms shift is under STOP_A, at r_m and then at max(1.4 r, r_m / 1.5).
The whole stage is undone when the model's density at r_m and at 1.4 r both fell. auto runs it only when the shift
field's first pass finds AUTO_SHARE of the residues displaced by more than DISPLACED_A (`displacement_test`).

Reported (`morph_model`'s dict, RefineModel summary `morph`): the test, per stage the bodies moved and residues
shifted, per chain the CC at r_m (model map vs map in the voxels nearest the chain: `region_cc`) before, after the
morph and after the refinement, the rms shift and the residues moved > 3 A. Measured: scripts/morphfit_eval.py.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import gpu

MORPH_RES_MIN = 8.0             # r_m = max(this, 2 r)
SHIFT_STEP_A = 1.0              # the shift field's grid
RIGID_STEP_A = 2.0              # the bodies' translation search grid
RIGID_SEARCH_A = 16.0           # ... within this
SEARCH_FRAC = 0.75              # the shift field's search radius: this x the level's resolution
WINDOW_FRAC = 0.6               # sigma_w = this x the level's resolution (its window: residues within 2 sigma_w)
SMOOTH_FRAC = 0.6               # sigma_v of the smoothing, x the level's resolution
LAMBDA = 0.002                  # the shift's prior: lambda |t|^2 (z units per A^2): 6 A costs 0.07
MOMENT_FRAC = 0.5               # Moments' sigma: this x the level's resolution (at least 2.5 A)
G0, G1 = 0.03, 0.2              # confidence: a window's gain in local correlation (contrast); 0 below G0, 1 above G1
BODY_GAIN = 0.02                # a rigid body's move is kept above this gain (contrast at r_m) ...
CHAIN_SPLIT = 300               # chains over this many residues are cut into their own domains at the chain level
CHAIN_PER_DOMAIN = 150          # ... about this many residues each (2 - 8 domains)
OVERLAP_A = 3.0                 # a body's residue point this close to another body's overlaps it ...
OVERLAP_MORE = 0.05             # ... and a move may raise the body's overlapping share by at most this: a body never moves
                                # into density another body holds (two copies of one subunit side by side: each searched
                                # alone jumped into its neighbour's density, 19 A rms, and the morph was undone)
SEARCH_TOP = 32                 # translations tried per body, best first, until one does not overlap
MIN_PIECE = 10                  # a body's piece of fewer residues follows its body (no test of its own)
RIGID_ITERS = 100
RIGID_W_MAP = 30.0              # the map's weight in the rigid stage (RefineModel picks 10 - 30)
PULL_K = 10.0                   # the shift field's pull on the residues' points (per A^2; a bond's sd 0.02 A is 2500)
RELAX_ITERS = 50
HOLD_K = 100.0                  # ... with springs this stiff (per A^2; bonds' own are ~2500), as the joins after the rigid stage
HOLD_A = 0.25                   # a pull holds every atom of the residues the field moves less than this
JOIN_ITERS = 100                # L-BFGS iterations relaxing the joins after the rigid stage
PULL_SKIN = 3.0                 # the contact list's skin during a pull (A; the refinement's 1)
CYCLES = 4                      # shift-field cycles per level at most
STALL = 0.9                     # the field's rms must fall below this share of the last cycle's, else the level stops
STOP_A = 0.5                    # ... until no residue's shift is over this (or none over 1 A and the rms under it)
DISPLACED_A = 2.0               # auto: a residue is displaced when its smoothed shift is over this
AUTO_SHARE = 0.01               # ... and the morph runs when at least this share of the residues is (and AUTO_MIN): the
AUTO_MIN = 10                   # deposited 6CVM / 6KFH in their maps: no residue over 0.25 A; 6CVM with a domain turned 6 %
MOVED_A = 3.0                   # reported: residues moved more than this


def morph_resolution(res: float, given: float = 0.0) -> float:
    return float(given) if given and given > 0 else max(MORPH_RES_MIN, 2.0 * float(res))


# ============================================================================================ residues and bodies
def residues_of(T) -> dict:
    """modelmorph.residue_atoms of the topology's heavy atoms (one point per residue: CA, P / C4', else its first atom)."""
    from . import modelmorph as mm
    from . import modelval as mv
    return mm.residue_atoms(mv.subset(T.model, np.arange(T.n)))


def _attach(lab_poly: np.ndarray, pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Labels of every residue: polymer residues their own, the others (ions, ligands, waters) the nearest polymer's."""
    from scipy.spatial import cKDTree
    out = np.zeros(len(pts), int)
    ip = np.flatnonzero(poly)
    out[ip] = lab_poly
    other = np.flatnonzero(~poly)
    if len(other) and len(ip):
        out[other] = lab_poly[cKDTree(pts[ip]).query(pts[other])[1]]
    return out


def units_of(res: dict, pts: np.ndarray) -> np.ndarray:
    """The finest rigid pieces (residue labels): each chain, a chain over CHAIN_SPLIT residues cut into its own
    structural domains of ~CHAIN_PER_DOMAIN residues."""
    from . import modelmorph as mm
    poly = res["poly"]
    chain = res["chain"][poly]
    P = pts[poly]
    lab = np.zeros(int(poly.sum()), int)
    n = 0
    for c in dict.fromkeys(chain.tolist()):
        m = chain == c
        sub = None
        if m.sum() > CHAIN_SPLIT:
            k = int(np.clip(round(m.sum() / CHAIN_PER_DOMAIN), 2, 8))
            d = mm.structural_domains(P[m], chain[m], (k,))
            sub = d[0] if d else None
        if sub is None:
            lab[m] = n
            n += 1
        else:
            lab[m] = n + sub
            n += int(sub.max()) + 1
    return _attach(lab, pts, poly)


def body_sets(res: dict, pts: np.ndarray, mode: str = "auto") -> tuple[list, np.ndarray | None]:
    """The rigid stage's body sets, coarse to fine: [(name, residue labels)], and the units (units_of) a body's move
    is judged by, piece by piece. mode auto: structural domains of the whole model at 2, 4, 8 bodies (spectral
    clustering of the contact graph across chains: a ribosome's subunits, a tetramer's dimers), then the units
    (chains, large ones cut into domains); chains: the units alone; domains: the structural domains alone; none: no
    rigid stage."""
    from . import modelmorph as mm
    mode = (mode or "auto").strip().lower()
    if mode in ("none", "off", "") or res["poly"].sum() < 2:
        return [], None
    poly = res["poly"]
    units = units_of(res, pts)
    out = []
    if mode in ("auto", "domains"):
        for lab in mm.structural_domains(pts[poly], res["chain"][poly], (2, 4, 8)):
            out.append((f"{int(lab.max()) + 1} domains", _attach(lab, pts, poly)))
    nu = int(units.max()) + 1
    if mode == "chains" or (mode == "auto" and nu > 1 and not any(np.array_equal(units, o[1]) for o in out)):
        nc = len(set(res["chain"][poly].tolist()))
        out.append((f"{nc} chains" + (f" ({nu} bodies)" if nu != nc else ""), units))
    return out, units


# ============================================================================================ scores
class Moments:
    """The level's map and its local moments on the same grid: L1 = rho * K, L2 = rho^2 * K, K a Gaussian of sd
    sigma_a. At a set of atoms, mean rho - mean L1 is the density at the atoms against the density around them, and
    sqrt(mean L2 - (mean L1)^2) the local spread: their ratio is a local correlation of the atoms' model density with
    the map (the model map's own spread is the same for every shift of a group of atoms), so a group at a surface
    gains nothing by sinking into the density beside it - the plain mean density at the atoms does (the first version
    of the shift field: 6CVM's surface residues moved inward 1 - 9 A every cycle)."""

    def __init__(self, level, sigma_a: float):
        self.level = level
        V = level.V[0, 0]
        dev = V.device
        ap = level.ap
        kz = torch.fft.fftfreq(V.shape[0], float(ap[2]), device=dev)
        ky = torch.fft.fftfreq(V.shape[1], float(ap[1]), device=dev)
        kx = torch.fft.rfftfreq(V.shape[2], float(ap[0]), device=dev)
        G = torch.exp(-2 * math.pi ** 2 * sigma_a ** 2 * (kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2))
        self.L = torch.stack([torch.fft.irfftn(torch.fft.rfftn(V) * G, s=V.shape),
                              torch.fft.irfftn(torch.fft.rfftn(V * V) * G, s=V.shape)])[None]      # (1, 2, z, y, x)
        del G

    def sample(self, x: torch.Tensor) -> torch.Tensor:
        """(n, 3): rho, L1, L2 at x."""
        import torch.nn.functional as F
        lv = self.level
        g = ((x - lv.o) / lv.ap / (lv.size - 1) * 2 - 1).reshape(1, 1, 1, -1, 3)
        a = F.grid_sample(lv.V, g, align_corners=True, padding_mode="border").reshape(1, -1)
        b = F.grid_sample(self.L, g, align_corners=True, padding_mode="border").reshape(2, -1)
        return torch.cat([a, b]).T


def contrast(A: torch.Tensor) -> torch.Tensor:
    """(..., 3) weighted means of rho, L1, L2 -> (mean rho - mean L1) / local sd."""
    return (A[..., 0] - A[..., 1]) / (A[..., 2] - A[..., 1] ** 2).clamp_min(1e-3).sqrt()


def score_table(mom: Moments, x: torch.Tensor, w: torch.Tensor, owner: torch.Tensor, n_own: int, shifts: torch.Tensor,
                max_points: float = 1e7) -> torch.Tensor:
    """s[j, t, :] = sum over the atoms a of owner j of w_a (rho, L1, L2)(x_a + shifts_t): (n_own, T, 3)."""
    n = len(x)
    out = torch.zeros(n_own, len(shifts), 3, device=x.device)
    cs = max(1, int(max_points // max(n, 1)))
    with torch.no_grad():
        for i in range(0, len(shifts), cs):
            sh = shifts[i:i + cs]
            r = mom.sample((x[None] + sh[:, None]).reshape(-1, 3)).view(len(sh), n, 3) * w[None, :, None]
            out[:, i:i + len(sh)] = torch.zeros(n_own, len(sh), 3, device=x.device).index_add_(0, owner, r.transpose(0, 1))
    return out


def shift_grid(radius: float, step: float, dev) -> tuple[torch.Tensor, int]:
    """The cube of trial shifts (m = radius // step points each side): ((2m+1)^3, 3) in x-fastest order, m."""
    m = max(1, int(radius // step))
    o = torch.arange(-m, m + 1, device=dev, dtype=torch.float32) * step
    gz, gy, gx = torch.meshgrid(o, o, o, indexing="ij")
    return torch.stack([gx, gy, gz], -1).reshape(-1, 3), m


def _gaussian_matrix(pts: np.ndarray, sigma: float, cut: float, dev) -> torch.Tensor:
    """Sparse (n, n) exp(-d^2 / 2 sigma^2) for d <= cut, the diagonal included."""
    from scipy.spatial import cKDTree
    n = len(pts)
    pr = cKDTree(pts).query_pairs(cut, output_type="ndarray")
    d = np.linalg.norm(pts[pr[:, 0]] - pts[pr[:, 1]], axis=1) if len(pr) else np.zeros(0)
    w = np.exp(-0.5 * (d / sigma) ** 2)
    i = np.concatenate([pr[:, 0], pr[:, 1], np.arange(n)])
    j = np.concatenate([pr[:, 1], pr[:, 0], np.arange(n)])
    v = np.concatenate([w, w, np.ones(n)])
    return torch.sparse_coo_tensor(torch.as_tensor(np.stack([i, j])), torch.as_tensor(v, dtype=torch.float32), (n, n),
                                   check_invariants=False).coalesce().to(dev)


def _parabola(idx: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, n: int, m: int, step: float) -> torch.Tensor:
    """Parabolic refinement along one axis of the best grid shift (index idx of n, scores a, b, c at idx - 1, idx,
    idx + 1); grid edges stay on the grid."""
    inside = (idx > 0) & (idx < n - 1)
    den = a - 2 * b + c
    d = torch.where(inside & (den < -1e-9), 0.5 * (a - c) / den.clamp_max(-1e-9), torch.zeros_like(den)).clamp(-0.5, 0.5)
    return (idx.float() - m + d) * step


# bytes per residue and trial shift while a chunk of the shift field's scores is held: the score table and the windowed
# sums (3 floats each), contrast's temporaries and the penalised scores
FIELD_BYTES = 48
FIELD_FIXED = int(1.5e9)        # ... besides the chunk: score_table's sampled points (max_points x 3), the window matrix
FIELD_CPU_BYTES = 4e9           # the chunk's budget on the CPU when the host's free memory is unknown


def _field_planes(dev, nres: int, plane: int, n: int) -> int:
    """z-planes of the shift grid per chunk of the shift field: half the free GPU memory (engine.gpu_free), on the CPU
    half the host memory available (engine._host_available; FIELD_CPU_BYTES when unknown), less FIELD_FIXED."""
    from .engine import _host_available, gpu_free
    if gpu.is_gpu(dev):
        budget = 0.5 * gpu_free(dev) - FIELD_FIXED
    else:
        avail = _host_available()
        budget = (0.5 * avail if math.isfinite(avail) else FIELD_CPU_BYTES) - FIELD_FIXED
    return int(max(1, min(n, budget // max(1, FIELD_BYTES * nres * plane))))


def shift_field(mom: Moments, x: torch.Tensor, zs: torch.Tensor, atom_res: torch.Tensor, pts: np.ndarray, res_a: float,
                search_a: float | None = None, step: float = SHIFT_STEP_A, planes: int = 0, log=print) -> dict:
    """One pass of the shift field at a level of resolution res_a: per residue the smoothed shift u (n, 3), the raw
    best shift t, the window's gain g and confidence c (module docstring).
    The scores are made a chunk of z-planes of the shift grid at a time (planes; 0: sized from free memory,
    _field_planes; halved when a chunk runs out of GPU memory): every (residue, shift) score of the whole grid at once
    was 3 floats x residues x shifts (32,000 residues x 31^3 shifts at 20 A: 10.7 GiB, twice). Kept per residue: the
    best penalised score so far, its shift and the scores at its 6 grid neighbours (a +z neighbour on the next chunk's
    first plane is read there); the result is the one-pass argmax."""
    dev = x.device
    nres = len(pts)
    search = search_a if search_a is not None else max(2.0 * step, SEARCH_FRAC * res_a)
    shifts, m = shift_grid(search, step, dev)
    n = 2 * m + 1
    plane = n * n
    cnt = torch.zeros(nres, device=dev).index_add_(0, atom_res, zs)
    sw = WINDOW_FRAC * res_a
    W = _gaussian_matrix(pts, sw, 2 * sw, dev)
    den = torch.sparse.mm(W, cnt[:, None]).clamp_min(1e-6)[:, :, None]
    prior = LAMBDA * (shifts ** 2).sum(1)
    zero = (len(shifts) - 1) // 2
    rows = torch.arange(nres, device=dev)
    best = torch.zeros(nres, dtype=torch.long, device=dev)
    best_v = torch.full((nres,), -math.inf, device=dev)
    nb = torch.zeros(nres, 7, device=dev)          # S at the best shift, at -x, +x, -y, +y, -z, +z of it
    s0 = torch.zeros(nres, device=dev)
    last = [None]                                  # the previous chunk's last plane of S

    def scores(z0, k):                             # S on planes z0 .. z0 + k - 1: (nres, k plane)
        s = score_table(mom, x, zs, atom_res, nres, shifts[z0 * plane:(z0 + k) * plane])
        S = torch.sparse.mm(W, s.reshape(nres, -1)).view(nres, -1, 3)
        del s
        return contrast(S.div_(den))

    def keep(z0, k, S):
        k0, w = z0 * plane, S.shape[1]
        if z0:                                     # a best on the plane before: its +z neighbour is this chunk's first plane
            on = torch.nonzero(best // plane == z0 - 1).flatten()
            nb[on, 6] = S[on, best[on] % plane]
        i = (S - prior[k0:k0 + w][None]).argmax(1)
        v = S[rows, i] - prior[k0 + i]
        r = torch.nonzero(v > best_v).flatten()    # (strictly: the first maximum along the grid, as one argmax)
        if len(r):
            li = i[r]
            best[r], best_v[r] = k0 + li, v[r]
            nb[r, 0] = S[r, li]
            nb[r, 1], nb[r, 2] = S[r, (li - 1).clamp_min(0)], S[r, (li + 1).clamp_max(w - 1)]
            nb[r, 3], nb[r, 4] = S[r, (li - n).clamp_min(0)], S[r, (li + n).clamp_max(w - 1)]
            low = li >= plane                      # -z within the chunk, else on the previous chunk's last plane
            prev = S[r, (li - plane).clamp_min(0)]
            if last[0] is not None:
                prev = torch.where(low, prev, last[0][r, li % plane])
            nb[r, 5] = prev
            nb[r, 6] = S[r, (li + plane).clamp_max(w - 1)]
        if k0 <= zero < k0 + w:
            s0.copy_(S[:, zero - k0])
        last[0] = S[:, w - plane:].clone()

    per = planes or _field_planes(dev, nres, plane, n)
    done = gpu.in_batches(scores, keep, n, per)
    if done < per:
        log(f"[morph] shift field: out of GPU memory with {per} of {n} planes of trial shifts per pass, continued with {done}")
    last[0] = None
    ix, iy, iz = best % n, (best // n) % n, best // plane
    t = torch.stack([_parabola(ix, nb[:, 1], nb[:, 0], nb[:, 2], n, m, step),
                     _parabola(iy, nb[:, 3], nb[:, 0], nb[:, 4], n, m, step),
                     _parabola(iz, nb[:, 5], nb[:, 0], nb[:, 6], n, m, step)], 1)
    g = best_v - s0
    c = ((g - G0) / (G1 - G0)).clamp(0, 1)
    sv = SMOOTH_FRAC * res_a
    V = _gaussian_matrix(pts, sv, 2 * sv, dev)
    u = torch.sparse.mm(V, c[:, None] * t) / torch.sparse.mm(V, torch.ones(nres, 1, device=dev))
    return dict(u=u, t=t, gain=g, conf=c, search_a=search)


def displacement_test(mom, x, zs, atom_res, pts, res_a, log=print) -> dict:
    """auto's test: one pass of the shift field at r_m, not applied: the share of residues it would move > DISPLACED_A."""
    f = shift_field(mom, x, zs, atom_res, pts, res_a, log=log)
    d = f["u"].norm(dim=1).cpu().numpy()
    share = float((d > DISPLACED_A).mean()) if len(d) else 0.0
    return dict(displaced=int((d > DISPLACED_A).sum()), residues=int(len(d)), share=round(share, 4),
                median_shift_a=round(float(np.median(d)) if len(d) else 0.0, 3),
                p95_shift_a=round(float(np.percentile(d, 95)) if len(d) else 0.0, 3),
                run=share >= AUTO_SHARE and int((d > DISPLACED_A).sum()) >= AUTO_MIN)


# ============================================================================================ CC per region
def region_cc(x, zs, labels: np.ndarray, n_lab: int, v, apix: float, origin, res_a: float, dev) -> np.ndarray:
    """Per label the correlation, at res_a, of the model's map (atoms as Gaussians of sd 0.225 res_a, weighted zs) with
    the map, over the voxels within res_a / 2 of an atom that are nearest that label's atoms: CC per chain or body,
    CC_mask-like (the neighbours' density included). NaN for a label with no voxels."""
    from scipy.ndimage import distance_transform_edt
    from .modelrefine import fourier_resize
    x = (x.detach() if torch.is_tensor(x) else torch.as_tensor(np.asarray(x))).to(dev, torch.float32)
    zs = torch.as_tensor(zs, device=dev, dtype=torch.float32)
    o = torch.as_tensor(np.asarray(origin, np.float32), device=dev)
    V0 = (v.detach() if torch.is_tensor(v) else torch.as_tensor(np.asarray(v))).to(dev, torch.float32)
    pad = res_a + 4.0
    lo = torch.floor((x.min(0).values - pad - o) / apix).long().clamp_min(0)
    hi = torch.min(torch.ceil((x.max(0).values + pad - o) / apix).long(),
                   torch.tensor([V0.shape[2], V0.shape[1], V0.shape[0]], device=dev))
    c = V0[int(lo[2]):int(hi[2]), int(lo[1]):int(hi[1]), int(lo[0]):int(hi[0])]
    del V0
    g = max(float(apix), res_a / 3.0)
    shp = c.shape
    out = tuple(max(4, int(round(n * apix / g))) for n in shp)
    ap = torch.tensor([apix * shp[2] / out[2], apix * shp[1] / out[1], apix * shp[0] / out[0]], device=dev)
    oc = o + lo.float() * apix

    def blur(t, a):
        kz = torch.fft.fftfreq(t.shape[0], float(a[2]), device=dev)
        ky = torch.fft.fftfreq(t.shape[1], float(a[1]), device=dev)
        kx = torch.fft.rfftfreq(t.shape[2], float(a[0]), device=dev)
        k2 = kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2
        return torch.fft.irfftn(torch.fft.rfftn(t) * torch.exp(-2 * math.pi ** 2 * (0.225 * res_a) ** 2 * k2), s=t.shape)
    Y = fourier_resize(blur(c, torch.tensor([apix] * 3)), out) if out != shp else blur(c, torch.tensor([apix] * 3))
    del c
    p = (x - oc) / ap
    i0 = torch.floor(p).long()
    f = p - i0
    M = torch.zeros(out[0] * out[1] * out[2], device=dev)
    size = torch.tensor([out[2], out[1], out[0]], device=dev)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx = i0 + torch.tensor([dx, dy, dz], device=dev)
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                ok = ((idx >= 0) & (idx < size)).all(1)
                lin = (idx[:, 2] * out[1] + idx[:, 1]) * out[2] + idx[:, 0]
                M.index_add_(0, lin[ok], (w * zs)[ok])
    M = blur(M.view(out), ap)
    # the voxel of each atom, its label; every voxel's nearest such voxel
    ij = torch.round(p).long().clamp_min(0)
    ij = torch.minimum(ij, size - 1).cpu().numpy()
    seed = np.zeros(out, bool)
    lab = np.full(out, -1, np.int64)
    seed[ij[:, 2], ij[:, 1], ij[:, 0]] = True
    lab[ij[:, 2], ij[:, 1], ij[:, 0]] = np.asarray(labels)
    sampling = (float(ap[2]), float(ap[1]), float(ap[0]))
    dist, ind = distance_transform_edt(~seed, sampling=sampling, return_indices=True)
    owner = lab[ind[0], ind[1], ind[2]]
    keep = dist <= res_a / 2.0
    o_ = torch.as_tensor(owner[keep], device=dev)
    kt = torch.as_tensor(keep, device=dev)
    a, b = M[kt], Y[kt]

    def bc(w):
        return torch.zeros(n_lab, device=dev, dtype=gpu.wide(dev)).index_add_(0, o_, w.to(gpu.wide(dev)))   # (f32 on MPS)
    n = bc(torch.ones_like(a))
    sa, sb = bc(a), bc(b)
    saa, sbb, sab = bc(a * a), bc(b * b), bc(a * b)
    cov = sab - sa * sb / n.clamp_min(1)
    va, vb = saa - sa ** 2 / n.clamp_min(1), sbb - sb ** 2 / n.clamp_min(1)
    cc = cov / (va.clamp_min(0).sqrt() * vb.clamp_min(0).sqrt()).clamp_min(1e-15)
    cc = torch.where(n >= 4, cc, torch.full_like(cc, float("nan")))
    return cc.cpu().numpy()


def local_cc(mom: Moments, x, zs, owner=None, n_own=1) -> torch.Tensor:
    """The contrast (Moments) of the atoms per owner (or of all), weights zs."""
    with torch.no_grad():
        r = mom.sample(x) * zs[:, None]
        if owner is None:
            return contrast(r.sum(0) / zs.sum())
        num = torch.zeros(n_own, 3, device=x.device).index_add_(0, owner, r)
        den = torch.zeros(n_own, device=x.device).index_add_(0, owner, zs).clamp_min(1e-6)
        return contrast(num / den[:, None])


def moments(level, res_a: float) -> Moments:
    return Moments(level, max(2.5, MOMENT_FRAC * res_a))


# ============================================================================================ the stages
def pull(energy, x: torch.Tensor, idx: torch.Tensor, target: torch.Tensor, k=PULL_K, iters: int = RELAX_ITERS) -> torch.Tensor:
    """The geometry (restraints) + k sum |x_idx - target|^2 by L-BFGS: the residues' points pulled to their shifted
    places while bonds, angles, planes, Ramachandran and contacts hold - moving every atom by the shift field instead
    broke the geometry between neighbours of different shifts (6CVM: Rama outliers 0 -> 5 %, rotamer 0 -> 14 %).
    k: one spring constant, or one per index."""
    from .modelrefine import REFRESH
    kk = torch.as_tensor(k, device=x.device, dtype=x.dtype)
    kk = kk[:, None] if kk.ndim == 1 else kk
    y = x.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([y], lr=1.0, max_iter=REFRESH, max_eval=2 * REFRESH, history_size=30, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-3, tolerance_change=1e-6)
    # a wider contact skin while atoms travel: the list is rebuilt whenever an atom moved half the skin, and on 6YWE (219k
    # atoms + 164k riding H) every evaluation of a pull of several A rebuilt it with the usual 1 A (minutes per cycle)
    skin0, cut0 = energy.contact_skin, energy.contact_cutoff
    energy.contact_skin, energy.contact_cutoff = PULL_SKIN, cut0 + PULL_SKIN - skin0
    energy.contact_xh = None

    def closure():
        opt.zero_grad()
        e = energy.geom(y) + (kk * ((y[idx] - target) ** 2)).sum()
        e.backward()
        return e
    best = x.detach().clone()
    done = 0
    while done < iters:
        try:
            opt.step(closure)
        except (RuntimeError, ValueError):
            break
        if not bool(torch.isfinite(y).all()):
            break
        best = y.detach().clone()
        done += REFRESH
    energy.contact_skin, energy.contact_cutoff = skin0, cut0
    energy.contact_xh = None
    return best


def _bond_rms(energy, x: torch.Tensor) -> float:
    t = energy.tt
    with torch.no_grad():
        d = (x[t.bonds[:, 0]] - x[t.bonds[:, 1]]).norm(dim=1) - t.bond_d
    return float(d.pow(2).mean().sqrt()) if len(d) else 0.0


def overlap_share(pts: np.ndarray, lab: np.ndarray, body: int, moved: np.ndarray | None = None) -> float:
    """Share of body's residue points (moved: its points elsewhere) within OVERLAP_A of another body's points."""
    from scipy.spatial import cKDTree
    other = pts[lab != body]
    mine = pts[lab == body] if moved is None else moved
    if not len(other) or not len(mine):
        return 0.0
    d, _ = cKDTree(other).query(mine, k=1, distance_upper_bound=OVERLAP_A)
    return float(np.isfinite(d).mean())


def _no_overlap_shifts(Sb: torch.Tensor, shifts: torch.Tensor, zero: int, pts: np.ndarray, lab: np.ndarray) -> torch.Tensor:
    """Each body's translation: bodies in order of their best gain, each the best of its SEARCH_TOP shifts that gains
    BODY_GAIN and leaves it overlapping the others (at their positions so far) no more than at rest + OVERLAP_MORE; else 0."""
    from scipy.spatial import cKDTree
    nb = Sb.shape[0]
    gain = Sb - Sb[:, zero:zero + 1]
    top = torch.topk(gain, min(SEARCH_TOP, gain.shape[1]), dim=1)
    vals, idx = top.values.cpu().numpy(), top.indices.cpu().numpy()
    sh = shifts.cpu().numpy()
    cur = pts.copy()
    out = np.zeros((nb, 3), np.float32)
    for b in np.argsort(-vals[:, 0]):
        if vals[b, 0] <= BODY_GAIN:
            continue
        m = lab == b
        other = cur[~m]
        if not len(other):
            out[b] = sh[idx[b, 0]]
            cur[m] += sh[idx[b, 0]]
            continue
        tree = cKDTree(other)                        # the others stay put while this body's shifts are tried

        def share(p):
            return float(np.isfinite(tree.query(p, k=1, distance_upper_bound=OVERLAP_A)[0]).mean())
        base = share(cur[m])
        for g, k in zip(vals[b], idx[b]):
            if g <= BODY_GAIN:
                break
            if share(cur[m] + sh[k]) <= base + OVERLAP_MORE:
                out[b] = sh[k]
                cur[m] += sh[k]
                break
    return torch.as_tensor(out, device=shifts.device)


def rigid_stage(energy, x: torch.Tensor, level, mom: Moments, check: Moments, res: dict, sets: list, units: np.ndarray,
                log=print) -> tuple[torch.Tensor, list]:
    """Stage A: every body set in turn - translation search per body, then rigid_pieces, then each body kept only when
    it gains at the morph level (>= BODY_GAIN) and does not lose at the check level. Returns (x, per-set records)."""
    from . import modelmorph as mm
    dev = x.device
    zs = energy.zs
    rep = torch.as_tensor(res["idx"], device=dev)
    atom_res = np.asarray(res["atom_res"])
    shifts, _ = shift_grid(RIGID_SEARCH_A, RIGID_STEP_A, dev)
    zero = (len(shifts) - 1) // 2
    saved = (energy.ref, energy.w_ref)
    hist = []
    poly_idx = res["idx"][res["poly"]]
    for name, lab in sets:
        t0 = time.perf_counter()
        nb = int(lab.max()) + 1
        lab_r = torch.as_tensor(lab, device=dev)
        lab_a_np = lab[atom_res]
        lab_a = torch.as_tensor(lab_a_np, device=dev)
        x_in = x.clone()
        # translation search per body on its residues' points
        # (summed per body as they are sampled: a table per residue was residues x 17^3 x 3 floats)
        Sb = score_table(mom, x[rep], zs[rep], lab_r, nb, shifts)
        nb_cnt = torch.zeros(nb, device=dev).index_add_(0, lab_r, zs[rep]).clamp_min(1e-6)
        Sb = contrast(Sb / nb_cnt[:, None, None])
        pts_in = x[rep].detach().cpu().numpy().astype(np.float64)
        tb = _no_overlap_shifts(Sb, shifts, zero, pts_in, lab)
        x = x + tb[lab_a]
        # rotation + shift of every body; the elastic network across their contacts (weak), soft links
        mm._elastic(energy, x, poly_idx, mm.ELASTIC_CUTOFF_A, mm.RIGID_ENM)
        x = mm.rigid_pieces(energy, x, level, RIGID_W_MAP, lab_a_np, RIGID_ITERS, clashes=False)
        energy.ref, energy.w_ref = saved
        g_m = local_cc(mom, x, zs, lab_a, nb) - local_cc(mom, x_in, zs, lab_a, nb)
        g_c = local_cc(check, x, zs, lab_a, nb) - local_cc(check, x_in, zs, lab_a, nb)
        keep = (g_m >= BODY_GAIN) & (g_c >= 0)
        # and not into another body: the rotations (no clash term) can turn a body into its neighbour too
        pts_out = x[rep].detach().cpu().numpy().astype(np.float64)
        keep &= torch.as_tensor([overlap_share(pts_out, lab, b) <= overlap_share(pts_in, lab, b) + OVERLAP_MORE
                                 for b in range(nb)], device=dev)
        # piece by piece (body x unit): a body found on a displaced model can hold a piece of a neighbour it now touches
        # (6CVM: chain A's turned domain 5 with 70 residues of chain C, dragged 10 A); such a piece loses where it goes
        nu = int(units.max()) + 1
        pc_r = lab * nu + units
        _, pc_r = np.unique(pc_r, return_inverse=True)
        npc = int(pc_r.max()) + 1
        pc_a = torch.as_tensor(pc_r[atom_res], device=dev)
        body_of = torch.zeros(npc, dtype=torch.long, device=dev).index_put_((torch.as_tensor(pc_r, device=dev),), lab_r)
        size = torch.bincount(torch.as_tensor(pc_r, device=dev), minlength=npc)
        unit_of = torch.zeros(npc, dtype=torch.long, device=dev).index_put_((torch.as_tensor(pc_r, device=dev),),
                                                                            torch.as_tensor(units, device=dev))
        whole = size == torch.bincount(torch.as_tensor(units, device=dev))[unit_of]
        p_m = local_cc(mom, x, zs, pc_a, npc) - local_cc(mom, x_in, zs, pc_a, npc)
        p_c = local_cc(check, x, zs, pc_a, npc) - local_cc(check, x_in, zs, pc_a, npc)
        # a piece under MIN_PIECE residues reads a noisy CC: moved only when it is a whole unit (a short chain); a few
        # residues of a neighbour's chain stay (6KFH: 6 of chain B's in chain A's body tore its loop 17 A out)
        ok = keep[body_of] & torch.where(size < MIN_PIECE, whole, (p_m >= 0) & (p_c >= 0))
        x = torch.where(ok[pc_a][:, None], x, x_in)
        d = (x - x_in)[rep].norm(dim=1)
        moved_b = torch.zeros(nb, device=dev).index_add_(0, lab_r, d ** 2) / torch.bincount(lab_r, minlength=nb).clamp_min(1)
        rec = dict(set=name, bodies=nb, kept=int(keep.sum()), pieces_undone=int((keep[body_of] & ~ok).sum()), translated=int((tb.norm(dim=1) > 0).sum()),
                   rms_a=round(float(d.pow(2).mean().sqrt()), 3), max_a=round(float(d.max()) if len(d) else 0.0, 2),
                   moved_rms_a=[round(float(v), 2) for v in moved_b.sqrt().tolist()],
                   gain=[round(float(v), 3) for v in g_m.tolist()], gain_check=[round(float(v), 3) for v in g_c.tolist()],
                   seconds=round(time.perf_counter() - t0, 1))
        hist.append(rec)
        log(f"[morph] rigid bodies, {name}: {rec['kept']} of {nb} moved"
            + (f" ({rec['pieces_undone']} pieces of them undone)" if rec["pieces_undone"] else "")
            + f" (rms {rec['rms_a']:.2f} A over all residues, at most {rec['max_a']:.1f} A; {rec['seconds']} s)")
    return x, hist


def field_stage(energy, x: torch.Tensor, level, mom: Moments, res_a: float, res: dict, log=print) -> tuple[torch.Tensor, list]:
    """Stage B at one level: shift-field cycles (apply, relax geometry) until the rms shift is under STOP_A."""
    from . import modelrefine as mr
    dev = x.device
    atom_res = torch.as_tensor(res["atom_res"], device=dev)
    hist = []
    for cyc in range(CYCLES):
        t0 = time.perf_counter()
        pts = x[torch.as_tensor(res["idx"], device=dev)].detach().cpu().numpy().astype(np.float64)
        f = shift_field(mom, x, energy.zs, atom_res, pts, res_a, log=log)
        if gpu.is_gpu(dev):
            gpu.synchronize(dev)
        t_score = time.perf_counter() - t0
        u = f["u"]
        n_u = u.norm(dim=1)
        rms = float(n_u.pow(2).mean().sqrt())
        rec = dict(res=round(res_a, 2), cycle=cyc + 1, rms_a=round(rms, 3), max_a=round(float(n_u.max()), 2),
                   over_1a=int((n_u > 1.0).sum()), confident=int((f["conf"] > 0.5).sum()), search_a=round(f["search_a"], 1))
        # converged, or stalled: the geometry holds what the field still asks for (6YWE: rms 1.00 / 1.05 / 1.06 / 1.07 A)
        stalled = bool(hist) and rms > STALL * hist[-1]["rms_a"]
        if float(n_u.max()) < STOP_A or (cyc and rec["over_1a"] == 0 and rms < STOP_A) or stalled:
            rec["seconds"] = round(time.perf_counter() - t0, 1)
            rec["stalled"] = stalled
            hist.append(rec)
            log(f"[morph] shift field at {res_a:.1f} A, cycle {cyc + 1}: rms {rms:.2f} A, at most {rec['max_a']:.1f} A - "
                + ("no longer falling" if stalled else "converged"))
            break
        rep = torch.as_tensor(res["idx"], device=dev)
        # residues the field leaves (|u| < HOLD_A) held atom by atom: with only C-alpha springs the geometry term moved
        # the well-fitted rest too (6KFH chain tier: rest 0.14 -> 0.21 A in one cycle at 5.3 A)
        still = torch.nonzero((n_u < HOLD_A)[atom_res]).flatten()
        k = torch.cat([torch.full((len(rep),), PULL_K, device=dev), torch.full((len(still),), HOLD_K, device=dev)])
        x = pull(energy, x, torch.cat([rep, still]), torch.cat([x[rep] + u, x[still]]).detach(), k=k)
        rec.update(seconds=round(time.perf_counter() - t0, 1), seconds_score=round(t_score, 1))
        hist.append(rec)
        log(f"[morph] shift field at {res_a:.1f} A, cycle {cyc + 1}: rms {rms:.2f} A, at most {rec['max_a']:.1f} A, "
            f"{rec['over_1a']} residues over 1 A ({rec['seconds']} s, scores {rec['seconds_score']} s)")
    return x, hist


def morph_model(energy, x: torch.Tensor, v, apix: float, origin, res: float, morph_res: float = 0.0,
                domains: str = "auto", mode: str = "auto", T=None, log=print) -> tuple[torch.Tensor, dict]:
    """Stages A and B on the model x (the Topology's heavy atoms) against map v at resolution res. mode auto: only when
    displacement_test finds parts displaced; on: always. Returns (x, record) - x unchanged when skipped or undone."""
    from . import modelrefine as mr
    t0 = time.perf_counter()
    dev = x.device
    T = T or energy.T
    rm = morph_resolution(res, morph_res)
    res_info = residues_of(T)
    nres = len(res_info["idx"])
    atom_res = torch.as_tensor(res_info["atom_res"], device=dev)
    rep = torch.as_tensor(res_info["idx"], device=dev)
    rec = dict(mode=mode, resolution_a=round(rm, 2), domains=domains)
    level = mr.MapLevel(v, apix, origin, rm, x, dev, pad_a=14.0 + RIGID_SEARCH_A)
    pts = x[rep].detach().cpu().numpy().astype(np.float64)
    mom = moments(level, rm)
    test = displacement_test(mom, x, energy.zs, atom_res, pts, rm, log=log)
    rec["test"] = test
    log(f"[morph] test at {rm:.1f} A: {test['displaced']} of {test['residues']} residues ({100 * test['share']:.1f} %) displaced "
        f"by > {DISPLACED_A:g} A (median {test['median_shift_a']:.2f}, 95th percentile {test['p95_shift_a']:.2f} A)")
    if mode == "auto" and not test["run"]:
        rec.update(ran=False, reason=f"under {100 * AUTO_SHARE:g} % (or {AUTO_MIN}) of the residues displaced", seconds=round(time.perf_counter() - t0, 1))
        log(f"[morph] skipped: {rec['reason']}")
        return x, rec
    rec["ran"] = True
    check_res = 1.4 * res
    check = moments(mr.MapLevel(v, apix, origin, check_res, x, dev, pad_a=14.0 + RIGID_SEARCH_A), check_res)
    x0 = x.clone()
    before = (float(local_cc(mom, x, energy.zs)), float(local_cc(check, x, energy.zs)))
    sets, units = body_sets(res_info, pts, domains)
    if sets:
        x, rec["rigid"] = rigid_stage(energy, x, level, mom, check, res_info, sets, units, log=log)
        if any(r["kept"] for r in rec["rigid"]):
            # the moved bodies in place, their joins and contacts relaxed: where a kept body meets one left behind the
            # chain is torn and bodies moved without clashes may overlap (6YWE after the rigid stage: 405 bonds off by
            # > 0.1 A, up to 16 A, clash score 108); the field's first pull dragged such joins along with it
            t1 = time.perf_counter()
            b0 = _bond_rms(energy, x)
            # every atom held (not only the C-alpha): with C-alpha springs alone 100 iterations of the geometry term
            # also moved the well-fitted rest (6KFH chain tier: rest 0.17 -> 0.28 A, Rama outliers 0.36 -> 0.73 %)
            x = pull(energy, x, torch.arange(len(x), device=dev), x.detach().clone(), k=HOLD_K, iters=JOIN_ITERS)
            rec["joins"] = dict(bond_rms_before=round(b0, 4), bond_rms_after=round(_bond_rms(energy, x), 4),
                                seconds=round(time.perf_counter() - t1, 1))
            log(f"[morph] joins relaxed with the bodies held: bond rmsd {b0:.3f} -> {rec['joins']['bond_rms_after']:.3f} A "
                f"({rec['joins']['seconds']} s)")
    hist = []
    levels = [rm]
    if max(check_res, rm / 1.5) < rm - 0.5:
        levels.append(max(check_res, rm / 1.5))
    for k, lr in enumerate(levels):
        lv = level if k == 0 else mr.MapLevel(v, apix, origin, lr, x, dev, pad_a=14.0 + RIGID_SEARCH_A)
        x, h = field_stage(energy, x, lv, mom if k == 0 else moments(lv, lr), lr, res_info, log=log)
        hist += h
        if k:
            del lv
    rec["field"] = hist
    after = (float(local_cc(mom, x, energy.zs)), float(local_cc(check, x, energy.zs)))
    rec.update(fit_before=[round(b, 3) for b in before], fit_after=[round(a, 3) for a in after])
    if after[0] < before[0] and after[1] < before[1]:
        x = x0
        rec["undone"] = True
        log(f"[morph] undone: the local correlation fell at {rm:.1f} and {check_res:.1f} A")
    d = (x - x0)[rep].norm(dim=1).cpu().numpy()
    rec.update(residue_shift=d, moved_over_3a=int((d > MOVED_A).sum()), rms_a=round(float(np.sqrt((d ** 2).mean())) if len(d) else 0.0, 3),
               max_a=round(float(d.max()) if len(d) else 0.0, 2), residues=nres, seconds=round(time.perf_counter() - t0, 1))
    log(f"[morph] done ({rec['seconds']} s): {rec['moved_over_3a']} of {nres} residues moved > {MOVED_A:g} A, rms {rec['rms_a']:.2f} A, "
        f"at most {rec['max_a']:.1f} A; local correlation {before[0]:.3f} -> {after[0]:.3f} ({rm:.1f} A), "
        f"{before[1]:.3f} -> {after[1]:.3f} ({check_res:.1f} A)")
    del level, check, mom
    return x, rec


def chain_table(T, res_info: dict, xs: list, names: list, v, apix, origin, rm: float, dev, shift=None) -> list:
    """Per chain: CC at rm for each coordinate set of xs (names), residues, rms shift and residues moved > MOVED_A."""
    import torch as _t
    from .modelrefine import Z
    chain = res_info["chain"]
    chains = list(dict.fromkeys(chain.tolist()))
    ci = np.array([chains.index(c) for c in chain])
    lab_atoms = ci[res_info["atom_res"]]
    zs = np.asarray([Z.get(e, 6) for e in T.el], np.float32) * np.clip(np.asarray(T.model.occ, np.float32), 0, None)
    ccs = {}
    for nm, xx in zip(names, xs):
        ccs[nm] = region_cc(xx, zs, lab_atoms, len(chains), v, apix, origin, rm, dev)
    out = []
    for k, c in enumerate(chains):
        m = ci == k
        row = dict(chain=c, residues=int(m.sum()))
        for nm in names:
            val = ccs[nm][k]
            row["cc_" + nm] = None if not np.isfinite(val) else round(float(val), 3)
        if shift is not None:
            d = shift[m]
            row.update(rms_shift_a=round(float(np.sqrt((d ** 2).mean())), 2), moved_over_3a=int((d > MOVED_A).sum()))
        out.append(row)
    del _t
    return out

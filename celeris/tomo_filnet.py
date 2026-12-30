# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Learned filament picking in tomograms (TomoPick mode "filament_net"): a 3D U-Net trained on filaments you trust
gives P(filament axis) per voxel, and the 3D filament tracer (tomo_filament) follows its ridges - the tomogram
counterpart of filamentnet.py (FilamentNet on micrographs), with its labelling lessons.

Labels (`label_volume`). The positives are axes of filaments you trust, as polylines: the kept segments of a filament
TomoPick job (classical or learned), of a TomoRefine3D / TomoReconstructParticle / TomoExtract made from one (the
filaments that refined well), or the filaments drawn in a TomoHandPick job (its filament models; reviewed candidates
of a filament job by their filament). Segments are grouped by their filament (the picks' object column `sphere`),
ordered along the filament's principal axis and split at gaps over GAP_WIDTHS widths. Around a trusted axis, in the
working grid: within POS_FRAC x width positive, up to IGNORE_FRAC x width left out, the filament's body out to NEG_FRAC
x width negative (the axis is known to be elsewhere). Filaments the classical tracer found that are not trusted (its
candidates up the positives' chain: every trace, kept or not, except the parts within half a width of a trusted
axis; trusted filaments dropped by `filament_label_score` / too few segments; held-back filaments) are LEFT OUT within
NEG_FRAC x width - unlabelled, the 2D FilamentNet's first network learnt that filaments nobody marked are background.
Rejected candidates of a TomoHandPick job (`negatives`) are background within NEG_FRAC x width, also on a
left-out axis (they lie on the tracer's candidates). Every other voxel is
unlabelled (it may hold a filament nobody traced): the non-negative PU risk (deeppick.pu_loss, Kiryo et al. 2017) with
the class prior pi = PRIOR_FACTOR x the trusted share (0.15 with the tracer's candidates left out, PRIOR_FACTOR_HAND
1.5 without: the unmarked filaments are then unlabelled), + the logistic loss of the known negatives. Tried and
dropped: a second training round with the voxels where the first network sees a possible axis (P >= 0.1) left out of
the background, for packed arrays of unmarked tubes - on 20 tomograms of tubes it was no better (precision proxy at
the automatic threshold 0.405 vs 0.482, at 0.5 0.407 vs 0.451; 2 tube slots of the packed array followed either way);
and positives added from the tomogram (parallel neighbours of trusted filaments by a narrow line filter, 0.6 width):
on simulated arrays its traces lay 0.4-1.9 widths off the tube axes (walls, between tubes), none accepted. In a
packed array of hollow tubes (outer diameter ~455 A, width set to 330 A; stripes ~230 A apart = the two walls of
tubes ~460 A apart) the network's P was 0.01-0.08 on all but two stripes: P, not the tracer, is what loses it.

Input and network: tomonet.prepare at width / NPX_W per voxel (the filament NPX_W voxels across, band-passed, dense =
bright, robust z), tomonet.TomoUNet (3 poolings, receptive field ~7 widths). Crops of CROP^3 voxels at random 3D
orientations (any angle about z, tilts within +-10 deg, flips, scale +-5 %: tomonet.random_map - the missing wedge
stays about z), labels resampled with them (nearest), P_ON of them centred on a trusted axis.

Picking: P on every tomogram (tomonet.heatmap); the tracer's Field on P (`prob_field`: L = P, the direction A from the
oriented line filter on P, bar scores as plain means of P (A . c)^2 - no noise units, no sheet or wedge-cover test:
the network has learnt what a filament is) traced by `trace_prob` (tomo_filament's follower, end trimming, side
lobes, smoothing, elevation limit); seeds down to CAND_SEED_P, followed while >= LOW_P. Packed arrays
(`filament_arrays`, settings version 6; off for older jobs; `tracing_rules`): the direction filter at DIR_FRAC 0.4 x
width (at the full width it averages over the neighbouring tubes and reads an array as a sheet: inner tubes get no
direction), and a weaker parallel trace >= LOBE_SEP 0.75 widths from a stronger one is not a side lobe when it is in a
regular array (LOBE_ARRAY, tomo_filament.ARRAY_TOL): a third parallel trace beyond the weaker one, away from the
stronger, at a gap within 25 % of the pair's, of which the weaker one is no side lobe either. Two unequal walls of ONE
hollow tube (0.8 - 1 widths apart) stay one filament when the weaker wall's median P is under 0.6 of the stronger's
and nothing parallel lies beyond it at the walls' spacing (strong-weak-strong walls of hollow tubes in one orientation
are not an array). Simulated P (tests/test_tomo_filnet_arrays.py helpers, 10 ridges, peaks uniform 0.5-0.9, noise sd
0.03, 8 maps, threshold 0.15): 0.84 widths apart 6-8 followed before, 9-10 now; 1.0 - 1.1 widths 5-8 before, 10 now;
1.4 widths 9-10, 10; peaks 0.3-0.9: 4-8 before, 6-9 now (the missed ridges peak under the seed level; 7-10 without the
array test); equal peaks at >= 1.0 widths: 10 either way. Hollow-tube walls +-0.4 / 0.5 widths, peaks 0.8 / 0.45: 1
trace before and now, 2 with the lobe exemption alone (no array test); walls at >= 0.6 of the stronger one's P are two
traces either way (SHADOW_RATIO). Hollow tubes beside a solid tube 1-2 widths away (either side), beside a hollow tube
1-1.2 widths away, crossed at 30-60 deg: the ideal count; two hollow tubes 1.6 widths apart in one orientation 2-3
(the outer weak wall at 0.603 of its neighbour: SHADOW_RATIO); numbers at tomo_filament.ARRAY_TOL. Real data, tracing
only on ONE network's saved P (25 tomograms of hollow tubes, outer diameter ~455 A, width 330 A, 21 hand-marked tubes;
precision proxy = picks on segments a score pass against the reference map kept / on kept or rejected ones): threshold
0.15 marks 20 / 20, proxy 0.360 -> 0.397; 0.5: 20 / 19, 0.427 -> 0.456; 0.7: 19 / 19, 0.568 -> 0.590; in the packed
array no tube gained (old rules 2 parallel traces, the new 1: a weak outer trace, score 0.45, is lost). A retrained
network's extra trace 114 A (0.35 widths) from the followed one belongs to the same tube: the followed trace (+115 A
across the array) lies between that tube's two dense wall stripes (~-40 and ~+195 A), the extra one (+234 A) ~40 A
outside the +195 A wall, nowhere near a second tube (~460 A on); re-tracing that network's saved P does not keep it.
Width 455 A (the outer diameter) found fewer marks (19 at 0.15 vs 21) and fewer trusted segments (0.82 vs 0.98, a
retrained network).
A filament's score is the
median of its short-bar P; the threshold keeps or drops whole filaments. Automatic threshold (`threshold_rule`): fdr =
the lowest filament score whose false discovery rate against the same network and tracer on a phase-randomised copy
of each tomogram is <= fdr_q (tomonet.fdr_threshold, filaments instead of peaks); heldout = keep RECALL of the
held-back trusted filaments (each scored by the whole-trace score of the traces covering half of it, those that also
cover a trained filament left out: `line_scores`; whole filaments held back, `hold_back`). Segments every filament_step_a as
the classical mode's (tomo_filament.filament_picks: filament ids, priors tilt 90 / psi 0, one half set per group of
touching filaments), so TomoExtract, TomoRefine3D and the RELION export read them unchanged. P is saved per tomogram
as data/NNN/prob/<series>.mrc (int8, P x 127, at the network's voxel size).

    lines = {"TS_01": [np.array of (x, y, z) Å, ...]}
    lab = label_volume(t.shape, pos_vox, ign_vox, np.zeros((0, 3)), width_px=10)
    net, info = train([FilTomo(t.data, lab)], width_px=10, steps=1500)
    P = tomonet.heatmap(net, t.data)
    fil = trace_prob(prob_field(P, 10))
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from . import pathmap
from . import gpu
from . import tomonet as tn

NPX_W = 10                  # working voxels per filament width (receptive field of the 3-pooling U-Net ~7 widths)
POS_FRAC, IGNORE_FRAC, NEG_FRAC = 0.15, 0.3, 0.6    # x width from a trusted axis: positive, left out, negative (the
                            # filament's body: the axis is elsewhere) - filamentnet.py's bands (TMV, 2D)
CROP = 64                   # training crop (voxels): 6.4 widths at NPX_W
BATCH = 8                   # crops per step
P_ON = 0.6                  # crops centred near a trusted axis (the rest anywhere)
PRIOR_FACTOR = 0.15         # PU prior: this x the trusted share, with the tracer's candidates left out (filamentnet.py)
PRIOR_FACTOR_HAND = 1.5     # ... without them: the filaments nobody marked are unlabelled. In the 2D FilamentNet 1.5
                            # marked the background (there now 0.05 with a prior ladder); measured here on simulated
                            # tomograms (tests/filament_sim: six 100 A tubes in 480 x 1600 x 1600 A at 10 A, tilt
                            # series + WBP, noise 3; trained on 3, picked on 2 others at threshold 0.5, 1,500 steps,
                            # RTX 4500 Ada, 6 seeds unless given; recall / precision of the picks): every tube
                            # trusted 1.5 -> 0.944 / 0.896 (one seed 0.74; 0.16 - 0.68 % of the background at P >=
                            # 0.5), 0.15 -> 0.933 / 0.938 (0.02 - 0.17 %), 0.05 -> 0.936 / 0.952 (3 seeds); half of
                            # the tubes trusted, the others unlabelled 1.5 -> 0.858 / 0.997, 0.15 -> 0.838 / 0.994,
                            # 0.05 -> 0.871 / 0.998 (3). Within the seeds' spread: 1.5 stays. P on the trusted axes
                            # was 1.0 and on the unmarked tubes' axes 0.98 - 1.0 in all 39 runs (left-out
                            # candidates too): with the positive term class-balanced (POS_WEIGHT) neither of the 2D
                            # network's failures (background marked; every filament low when some are unmarked)
                            # occurs, so no prior ladder here. Real tomograms' trusted share (~3e-5) is under
                            # PRIOR_MIN at either factor
PRIOR_MIN = 1e-4            # ... and at least this. Below ~1e-3 pi is inert: pi x E_p[l(-f)] (~3e-4) stays under the
                            # negative risk (~3e-2), so the non-negative correction never engages and training is
                            # positives vs unlabelled-as-background (20 tomograms of tubes: computed 3.1e-5, clipped
                            # here, on-tube axis share >= 4.2e-4). 1e-3 measured within noise of it (precision
                            # proxy at 0.5: 0.460 vs 0.451, at 0.7: 0.565 vs 0.567): unmarked filaments are taught
                            # as background whatever the prior; draw a few of them by hand as positives
HOLD_BACK = 0.15            # trusted filaments kept out of training (the held-out threshold), at least 1 of >= 5
RECALL = 0.95               # held-back filaments the held-out threshold keeps
MIN_COVERED = 3             # held-back filaments a clean trace covers, at least, for a held-out threshold
POS_WEIGHT = 1.0            # the PU loss's positive term (balanced_pu_loss): class-balanced, not pi
GAP_WIDTHS = 3.0            # a trusted filament's polyline is split where its segments are further apart than this
SAME_WIDTHS = 0.5           # a candidate's points within this x width of a trusted axis are that filament
CAND_SEED_P = 0.3           # seeds: both half bars along the seed's axis score >= this mean P (the threshold can then
                            # move down to it without tracing again)
LOW_P = 0.15                # a trace goes on while its short bar's mean P is >= this (gaps up to 1.5 widths)
DEFAULT_THRESHOLD = 0.5     # when no automatic rule gives one (no held-back filament, nothing passes the FDR)
DIR_FRAC = 0.4              # filament_arrays: the direction filter on P at this x width (P's ridge is ~0.3 widths
                            # wide). At the full width the filter averages over neighbours ~0.85 widths apart in a
                            # packed array - a sheet, whose best direction is any in its plane - and the inner tubes'
                            # directions were lost (10 ridges of P 0.84 w apart, peaks 0.5-0.9: 6-8 of 10 followed
                            # over 8 maps; at 0.4 w 9-10)
LOBE_SEP = 0.75             # filament_arrays: a parallel trace is a side lobe only within this x width of the
                            # stronger one (the median distance): array neighbours ~0.85 widths apart are kept and
                            # judged by their own score at the threshold
LOBE_ARRAY = True           # filament_arrays: ... and only in a regular array (a third parallel trace beyond the weaker
                            # one at the pair's gap +-25 %: tomo_filament.ARRAY_TOL): two unequal walls of one hollow
                            # tube stay one filament


def tracing_rules(arrays: bool) -> tuple:
    """(dir_frac, lobe_sep, lobe_array) for prob_field / trace_prob: filament_arrays' rules, or the ones before it."""
    return (DIR_FRAC, LOBE_SEP, LOBE_ARRAY) if arrays else (1.0, 0.0, False)


# ------------------------------------------------------------------------------------------------ polylines
def dense(path: np.ndarray, spacing: float = 0.25) -> np.ndarray:
    """A polyline (n, k) resampled every `spacing` along its length (a single point stays one)."""
    path = np.asarray(path, np.float64).reshape(len(path), -1)
    if len(path) < 2:
        return path
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if d[-1] <= 0:
        return path[:1]
    s = np.arange(0, d[-1] + 1e-9, spacing)
    return np.stack([np.interp(s, d, path[:, i]) for i in range(path.shape[1])], 1)


def order_along(P: np.ndarray) -> np.ndarray:
    """Points of one filament (n, 3) sorted along their principal axis."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    if len(P) < 3:
        return P
    v = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
    return P[np.argsort((P - P.mean(0)) @ v, kind="stable")]


def split_gaps(P: np.ndarray, gap: float) -> list:
    """An ordered polyline cut where consecutive points are more than `gap` apart (pieces of >= 1 point)."""
    if len(P) < 2:
        return [P] if len(P) else []
    cut = np.flatnonzero(np.linalg.norm(np.diff(P, axis=0), axis=1) > gap) + 1
    return [q for q in np.split(P, cut) if len(q)]


def lines_from_objects(X: np.ndarray, obj: np.ndarray, score: np.ndarray, gap: float) -> list:
    """Polylines of segments grouped by object id: [dict(pts (m, 3), score = the object's median, n = its segments)]
    (a filament split at a gap gives several lines with the filament's score)."""
    X = np.asarray(X, np.float64).reshape(-1, 3)
    obj = np.asarray(obj).ravel()
    score = np.asarray(score, np.float64).ravel()
    out = []
    for o in np.unique(obj):
        k = obj == o
        s = float(np.median(score[k])) if k.any() else 0.0
        for q in split_gaps(order_along(X[k]), gap):
            out.append(dict(pts=q, score=s, n=int(k.sum()), obj=int(o)))
    return out


# ------------------------------------------------------------------------------------------------ labels
UNL, POS, IGN, NEG = 0, 1, 2, 3


def _near(shape, pts: np.ndarray, radius: float) -> tuple:
    """(voxel indices (m, 3) z, y, x within `radius` of the points, their distances) - exact distances from a k-d tree
    on the voxels a distance transform of the rounded points puts within radius + 1."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    if not len(pts):
        return np.zeros((0, 3), np.int64), np.zeros(0)
    nz, ny, nx = shape
    ij = np.round(pts).astype(np.int64)
    ok = ((ij >= 0) & (ij < np.array(shape))).all(1)
    seed = np.zeros(shape, bool)
    seed[ij[ok, 0], ij[ok, 1], ij[ok, 2]] = True
    if not seed.any():
        return np.zeros((0, 3), np.int64), np.zeros(0)
    cand = ndimage.distance_transform_edt(~seed) <= radius + 1.0
    V = np.argwhere(cand)
    d, _ = cKDTree(pts).query(V.astype(np.float64), distance_upper_bound=radius + 1e-6)
    k = np.isfinite(d)
    return V[k], d[k]


def _dist_map(shape, lines: list, radius: float) -> np.ndarray:
    """Distance (voxels) of each voxel to the nearest line (polylines (m, 3) z, y, x), inf beyond radius."""
    out = np.full(shape, np.inf, np.float32)
    pts = [dense(q, 0.25) for q in lines if len(q)]
    if not pts:
        return out
    V, d = _near(shape, np.concatenate(pts), radius)
    out[V[:, 0], V[:, 1], V[:, 2]] = d
    return out


def label_volume(shape, pos: list, ign: list, neg_pts: np.ndarray, width_px: float) -> np.ndarray:
    """Labels (uint8 (nz, ny, nx): UNL 0, POS 1, IGN 2, NEG 3) of a working grid from trusted axes `pos` and left-out
    axes `ign` (polylines, voxels z, y, x) and rejected points `neg_pts` (n, 3): positive within POS_FRAC x width of a
    trusted axis; left out from there to IGNORE_FRAC x width, and within NEG_FRAC x width of a left-out axis; negative
    the trusted filaments' bodies (IGNORE_FRAC - NEG_FRAC x width) where no left-out axis is near, and within NEG_FRAC
    x width of a rejected point (also on a left-out axis: rejected candidates of a filament job are on its traces;
    never within IGNORE_FRAC x width of a trusted axis); the rest unlabelled."""
    r_pos, r_ign, r_neg = POS_FRAC * width_px, IGNORE_FRAC * width_px, NEG_FRAC * width_px
    dp = _dist_map(shape, pos, r_neg)
    di = _dist_map(shape, ign, r_neg)
    lab = np.zeros(shape, np.uint8)
    lab[(dp > r_ign) & (dp <= r_neg) & ~np.isfinite(di)] = NEG
    lab[np.isfinite(di)] = IGN
    neg_pts = np.asarray(neg_pts, np.float64).reshape(-1, 3)
    if len(neg_pts):                    # after the left-out axes: a candidate rejected by hand lies on one of them
        V, _ = _near(shape, neg_pts, r_neg)
        lab[V[:, 0], V[:, 1], V[:, 2]] = NEG
    lab[(dp > r_pos) & (dp <= r_ign)] = IGN
    lab[dp <= r_pos] = POS
    return lab


def drop_near(lines: list, ref: list, dist: float) -> list:
    """The parts of polylines (m, 3) farther than `dist` from every reference polyline (pieces of >= 2 points; a
    candidate's stretch along a trusted filament is that filament)."""
    from scipy.spatial import cKDTree
    refs = [dense(q, 0.25) for q in ref if len(q)]
    if not refs:
        return [q for q in lines if len(q)]
    tree = cKDTree(np.concatenate(refs))
    out = []
    for q in lines:
        q = dense(q, 0.5)
        if not len(q):
            continue
        far = tree.query(q, distance_upper_bound=dist)[0] > dist
        edges = np.flatnonzero(np.diff(np.r_[0, far.astype(np.int8), 0]))
        out += [q[a:b] for a, b in zip(edges[::2], edges[1::2]) if b - a >= 2]
    return out


# ------------------------------------------------------------------------------------------------ training
@dataclass
class FilTomo:
    """A training tomogram: prepared data (nz, ny, nx) and labels (uint8, same shape) on the training device, the
    trusted axes' dense points (n, 3) z, y, x (crop centres), a sampling weight."""
    data: torch.Tensor
    lab: torch.Tensor
    pts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    weight: float = 1.0
    _labf: torch.Tensor | None = field(default=None, repr=False)

    def labf(self) -> torch.Tensor:
        """The labels as float32 (grid_sample's input; float32 also for the grid: float16 coordinates are off by up to
        half a voxel at 400 voxels), made once."""
        if self._labf is None:
            self._labf = self.lab[None, None].float()
        return self._labf


def sample_batch(vols: list, g: np.random.Generator, batch: int, crop: int, dev, aug: bool = True):
    """Augmented crops (tomonet.random_map: any rotation about z, tilts within +-10 deg, flips, scale): images
    (b, 1, crop^3), labels (b, crop^3) uint8, valid (b, crop^3) bool."""
    w = np.array([v.weight for v in vols], np.float64)
    which = g.choice(len(vols), batch, p=w / w.sum())
    u = torch.arange(crop, device=dev, dtype=torch.float32) - (crop - 1) / 2
    U = torch.stack(torch.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3)
    ims, labs, vals = [], [], []
    for vi in which:
        V = vols[vi]
        shape = np.array(V.data.shape)
        if len(V.pts) and g.random() < P_ON:
            c = V.pts[g.integers(len(V.pts))] + g.uniform(-crop / 4, crop / 4, 3)
        else:
            c = np.array([g.uniform(0, n - 1) for n in shape])
        L = tn.random_map(g, aug)
        src = U @ torch.as_tensor(L, dtype=torch.float32, device=dev).T + torch.as_tensor(c, dtype=torch.float32,
                                                                                            device=dev)
        valid = ((src >= 0) & (src <= torch.as_tensor(shape - 1, dtype=torch.float32, device=dev))).all(1)
        grid = (src / torch.as_tensor(np.maximum(shape - 1, 1), dtype=torch.float32, device=dev) * 2 - 1).flip(-1)
        grid = grid.view(1, crop, crop, crop, 3)
        im = F.grid_sample(V.data[None, None].float(), grid, mode="bilinear", padding_mode="zeros",
                           align_corners=True)[0]
        lf = V.labf()
        lb = F.grid_sample(lf, grid, mode="nearest", padding_mode="zeros",
                           align_corners=True)[0, 0]
        if aug:
            im = im * g.uniform(0.8, 1.2) + g.uniform(-0.2, 0.2)
            nz = g.uniform(0, 0.3)
            if nz > 0:
                im = im + nz * gpu.randn(im.shape, int(g.integers(1 << 62)), im.device)     # (seeded from g, any GPU)
        ims.append(im)
        labs.append(lb.round().to(torch.uint8))
        vals.append(valid.view(crop, crop, crop))
    return torch.stack(ims), torch.stack(labs), torch.stack(vals)


def _mean(v, m):
    """The mean of v over the mask m (0 when m is empty), without a host sync."""
    return (v * m).sum() / m.sum().clamp_min(1)


def balanced_pu_loss(logit, pos, unl, pi: float, pos_weight: float = POS_WEIGHT):
    """The non-negative PU risk (deeppick.pu_loss, Kiryo et al. 2017) with the positive term weighted pos_weight
    instead of pi: pos_weight E_p[l(f)] + max(0, E_u[l(-f)] - pi E_p[l(-f)]). An axis core is ~1e-3 of a tomogram's
    voxels, so pi ~1e-4 and at that weight the network called every voxel background (P < 0.02 on the trusted axes
    after 1,500 steps); weighted as a class-balanced loss the odds are scaled by pos_weight / pi, which the
    thresholds (held out / FDR, on P) absorb. When the unlabelled risk E_u[l(-f)] - pi E_p[l(-f)] is negative the
    value returned is pos_weight E_p[l(f)] + |that risk|: not the risk but Kiryo's gradient surrogate (the step then
    descends on minus the negative risk). Masked means, so no host sync. Returns (loss, negative risk)."""
    rp = _mean(F.softplus(-logit), pos)
    rpn = _mean(F.softplus(logit), pos)
    neg = _mean(F.softplus(logit), unl) - pi * rpn
    return pos_weight * rp + neg.abs(), neg.detach()


def class_prior(vols: list, factor: float) -> float:
    """pi = factor x the trusted share of the voxels that are not left out or negative (filamentnet.class_prior)."""
    n_pos = n_all = 0
    for v in vols:
        lab = v.lab
        n_pos += int((lab == POS).sum())
        n_all += int(((lab == POS) | (lab == UNL)).sum())
    return float(np.clip(factor * n_pos / max(n_all, 1), PRIOR_MIN, 0.5))


def train(vols: list, steps: int = 1500, prior: float = 0.01, batch: int | None = None, crop: int | None = None,
          widths=None, lr: float = 1e-3, seed: int = 0, log=None, tick=None):
    """A TomoUNet trained on FilTomo volumes: the non-negative PU risk on positive and unlabelled voxels + the
    logistic loss of the negatives (AdamW, one-cycle, fp16 autocast on a GPU). tick(step): progress. Returns (network,
    info: steps, seconds, loss, prior, parameters)."""
    dev = vols[0].data.device
    batch, crop, widths = batch or BATCH, crop or CROP, tuple(widths or tn.WIDTHS)
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    crop = int(min(crop, *(min(v.data.shape) * 2 for v in vols)))
    crop -= crop % 8
    net = tn.TomoUNet(widths, 1).to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(steps, 20), pct_start=0.1)   # (>= 20: a
                                        # warm-up of >= 2 steps; OneCycleLR divides by zero on a shorter one)
    cuda = gpu.is_gpu(dev) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    t0 = time.perf_counter()
    hist = []
    for it in range(steps):
        x, lb, val = sample_batch(vols, g, batch, crop, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
            logit = net(x)
        logit = logit.float()
        pos, unl, neg = (lb == POS) & val, (lb == UNL) & val, (lb == NEG) & val
        L, nrisk = balanced_pu_loss(logit, pos, unl, prior)
        L = L + _mean(F.softplus(logit), neg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(L).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        hist.append(L.detach())
        if tick is not None:
            tick(it + 1)
        if log is not None and (it + 1) % max(1, steps // 10) == 0:
            log(f"[tomo filament net] step {it + 1}/{steps}: loss "
                f"{float(torch.stack(hist[-max(1, steps // 10):]).mean()):.4f}, "
                f"negative risk {float(nrisk):.2e} ({time.perf_counter() - t0:.0f} s)")
    info = dict(steps=steps, train_seconds=round(time.perf_counter() - t0, 1),
                loss=round(float(torch.stack(hist[-50:]).mean()), 5) if hist else None, prior=prior,
                parameters=tn.n_parameters(net), crop=crop, batch=batch, widths=list(widths))
    return net.eval(), info


# ------------------------------------------------------------------------------------------------ tracing on P
def prob_field(P, width_px: float, margin_px: float | None = None, dev=None, dir_frac: float = 1.0):
    """The tracer's Field on a probability map P (nz, ny, nx): L = P, the axis A = the best direction of the oriented
    line filter (tomo_filament.line_response on P as it is: no noise units) at dir_frac x the width (DIR_FRAC with
    filament_arrays; 1 before), bar scores plain means of P (A . c)^2."""
    from . import tomo_filament as tf
    Pt = P if torch.is_tensor(P) else torch.as_tensor(np.asarray(P, np.float32))
    dev = dev or Pt.device
    D = tf.directions(tf.DIR_STEP_DEG, 90.0)
    scales = np.c_[np.zeros(len(D)), np.ones(len(D))]
    _, A, _ = tf.line_response(Pt.float(), 1.0, float(dir_frac * width_px), "bright", clip=0.0, gold_sd=0.0,
                               max_elev_deg=90.0, dev=dev, norm=(0.0, 1.0), scales=scales)
    L = Pt.detach().float().cpu().numpy().astype(np.float32)
    return tf.Field(L, A, float(width_px), margin_px=0.5 * width_px if margin_px is None else margin_px,
                    stats={"bar": (0.0, 1.0), "short": (0.0, 1.0)})


def trace_prob(Fd, seed_p: float = CAND_SEED_P, low_p: float = LOW_P, max_bend_deg: float = 20.0,
               min_len_px: float | None = None, max_elev_deg: float = 90.0, log=None, lobe_sep: float = 0.0,
               lobe_array: bool = False):
    """Filaments traced on a probability Field (tomo_filament's seeds, follower, end trimming, side lobes and
    smoothing; no sheet or wedge-cover test): tomo_filament.Traced, scores = the traces' short-bar mean P. lobe_sep
    (LOBE_SEP with filament_arrays, 0 before): a weaker parallel trace at least this x width from a stronger one is
    not a side lobe (tomo_filament._drop_shadows min_sep)."""
    from . import tomo_filament as tf
    w = Fd.w
    occ = tf.Occupancy(tf.SAME_FRAC * w)
    S = tf.seeds(Fd, seed_p)
    raw, raw_sc, stops, steep = [], [], {}, 0
    sin_max = math.sin(math.radians(min(90.0, max_elev_deg)))
    min_len = tf.MIN_WIDTHS * w if min_len_px is None else float(min_len_px)
    for x, y, zv, _ in S:
        p0 = np.array([x, y, zv])
        d0 = Fd.axis(p0)[0]
        if max_elev_deg < 90 and abs(d0[2]) > sin_max:
            continue
        if occ.similar(p0, d0) or occ.near_any(p0):
            continue
        why = []
        P, sc = tf._follow(Fd, p0, d0, occ, max_bend_deg, why, low_p)
        for r in why:
            stops[r] = stops.get(r, 0) + 1
        P, sc = tf._trim_weak(P, sc, tf.STEP_FRAC * w, w)
        P, sc = tf._trim_near(P, sc, occ)
        if len(P) < 2 or float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) < min_len:
            continue
        if max_elev_deg < 90 and tf.elevation_deg(P) > max_elev_deg:
            steep += 1
            continue
        occ.add(P)
        raw.append(P)
        raw_sc.append(sc)
    kept = tf._drop_shadows(raw, raw_sc, w, lobe_sep, lobe_array) if raw else []
    out = tf.Traced(width_px=w)
    out.score = np.array([float(np.median(raw_sc[i])) for i in kept])
    for i in kept:                                 # (point scores carried onto the smoothed trace by arc length)
        q = tf.smooth(raw[i], w, tf.STEP_FRAC * w)
        out.traces.append(q)
        out.scores.append(np.interp(_arc(q), _arc(raw[i]), np.asarray(raw_sc[i], np.float64)))
    out.cover = np.full(len(kept), 180.0)
    out.stats = dict(seeds=int(len(S)), traced=len(raw), side_lobes=len(raw) - len(kept), steep=steep, stops=stops)
    if log is not None:
        log(f"  {len(S)} seeds, {len(raw)} filaments traced; dropped: {len(raw) - len(kept)} side lobes, {steep} "
            f"steeper than {max_elev_deg:g} deg")
    return out


def _arc(q) -> np.ndarray:
    """Arc length (0 - 1) of a polyline's points."""
    q = np.asarray(q, np.float64)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] if len(q) > 1 else np.zeros(len(q))
    return d / d[-1] if len(d) and d[-1] > 0 else np.linspace(0, 1, len(q))


def line_scores(fil, lines_xyz: list, width_px: float, cover: float = 0.5, trained_xyz=()) -> tuple:
    """Per line (polylines (m, 3) voxels x, y, z): (best, clean) - the highest whole-trace score fil.score (the score
    the threshold keeps filaments by) of the traces covering at least `cover` of it (its dense points within half a
    width of the trace), 0 if none; and the same over the traces that cover no trained line (`trained_xyz`, at the
    same `cover`), NaN where only traces that also cover a trained line cover it (a trace following a trained
    filament and the held one is scored by both). best >= th = the line is kept at th (the held-back recall); clean
    sets the held-out threshold (lines with NaN left out)."""
    from scipy.spatial import cKDTree
    best = np.zeros(len(lines_xyz))
    clean = np.zeros(len(lines_xyz))
    if not len(fil.traces):
        return best, clean
    trees = [cKDTree(dense(t, 0.5)) for t in fil.traces]

    def covers(tree, q):
        return len(q) > 0 and float(np.mean(tree.query(q)[0] <= 0.5 * width_px)) >= cover
    tq = [dense(q, 0.5) for q in trained_xyz]
    mixed = [any(covers(t, q) for q in tq) for t in trees]
    for i, q in enumerate(lines_xyz):
        q = dense(q, 0.5)
        on = [(mx, float(sc)) for t, mx, sc in zip(trees, mixed, fil.score) if covers(t, q)]
        best[i] = max([sc for _, sc in on], default=0.0)
        own = [sc for mx, sc in on if not mx]
        clean[i] = max(own) if own else (np.nan if on else 0.0)
    return best, clean


def heldout_threshold(scores: np.ndarray, recall: float = RECALL) -> float | None:
    """The score keeping `recall` of the held-back lines a trace covers (their clean scores; NaN ones left out), at
    least LOW_P; None with fewer than MIN_COVERED such lines (a quantile of one or two scores is that filament's
    score). Lines no trace covers (score 0) are left out too: no threshold keeps them, and counted they put the
    threshold at LOW_P whenever more than 1 - recall of the held-back lines were missed (tubes in tomograms, 20
    held back: 25 % covered by no trace, so the rule could only return the floor). The share kept of all of them
    is the summary's held-back recall."""
    s = np.asarray(scores, np.float64)
    s = s[np.isfinite(s) & (s > 0)]
    if len(s) < MIN_COVERED:
        return None
    return float(max(np.quantile(s, 1 - recall), LOW_P))


def heldout_missing(n_held: int, clean: np.ndarray, reused: bool = False) -> str:
    """Why there is no held-out threshold: a reused network without one, nothing held back, or too few held-back
    lines covered by a trace that covers no trained line (`clean` as line_scores returns it)."""
    if not n_held:
        if reused:
            return "this job holds no filaments back, and the network's own held-out threshold is not set"
        return "no trusted filaments were held back (fewer than 5 trusted filaments)"
    c = np.asarray(clean, np.float64)
    k = int(np.sum(np.isfinite(c) & (c > 0)))
    return (f"{k} of the {n_held} held-back filaments {'is' if k == 1 else 'are'} covered by a trace that follows no "
            f"trained filament (the held-out rule needs {MIN_COVERED})")


def choose_threshold(given, rule_name: str, th_fdr, th_held, why_held: str):
    """(threshold, warning or None): the given one; else the rule's; else under fdr the held-out one; else
    DEFAULT_THRESHOLD, with the reasons."""
    if given is not None:
        return float(given), None
    rule = th_fdr if rule_name == "fdr" else th_held
    if rule is not None:
        return float(rule), None
    if rule_name == "fdr":
        why = "no filament of the tomograms scored where the false discovery rate falls to fdr_q"
        if th_held is not None:
            return float(th_held), (f"threshold_rule fdr: {why}, so the threshold is the held-out one, "
                                    f"{th_held:.3g}; check the picks, or set threshold")
        why += f", and there is no held-out threshold: {why_held}"
    else:
        why = why_held
    return DEFAULT_THRESHOLD, (f"threshold_rule {rule_name}: {why}, so the threshold is the default "
                               f"{DEFAULT_THRESHOLD:g}; check the picks, or set threshold")


# ------------------------------------------------------------------------------------------------ label sources
def chain_root(project, ref):
    """The picking job a picks / particle job comes from (TomoExtract picks, TomoRefine3D / TomoReconstructParticle
    stacks, followed up to a TomoPick or TomoHandPick), or None."""
    from .pickjobs import PICK_JOB_TYPES
    try:
        j = project.job(ref)
        for _ in range(12):
            if j.type in PICK_JOB_TYPES:
                return j
            up = j.params.get("picks") or j.params.get("stacks")
            if not up:
                return None
            j = project.job(up)
    except (KeyError, ValueError):
        return None
    return None


def _hand_filaments(job) -> list:
    """The filament models of a TomoHandPick job (not rejected, >= 2 clicks)."""
    from .tomohandpick import load_state
    return [m for m in load_state(job).get("models", [])
            if m.get("kind") == "filament" and not m.get("rejected") and len(m.get("clicks") or []) >= 2]


def picks_job(project, ref):
    """The job whose picks table holds a job's picks: a TomoExtract's picks job (followed down), else the job."""
    return _picks_job(project, ref)[0]


def _picks_job(project, ref) -> tuple:
    """(picks_job, the uids a TomoExtract's `select` (a Select / Class2D of its tilt-stack particles) keeps, None:
    all) - the selections of every TomoExtract on the way intersected."""
    j = project.job(ref)
    keep = None
    for _ in range(12):
        if j.type != "TomoExtract" or not j.params.get("picks"):
            break
        if j.params.get("select"):
            from .tomo_class2d import selected_uids
            u = selected_uids(project, j.params["select"])
            if u is not None:
                u = np.asarray(u, np.int64)
                keep = u if keep is None else np.intersect1d(keep, u)
        j = project.job(j.params["picks"])
    return j, keep


def _hand_candidates(project, j):
    """A finished TomoHandPick's candidates job when it reviewed a filament job's candidates, else None."""
    from .tomo_pick import FILAMENT_MODES
    cj = j.params.get("candidates")
    if not cj or j.status != "finished":
        return None
    r = chain_root(project, cj)
    return project.job(cj) if r is not None and r.type != "TomoHandPick" and r.params.get("mode") in FILAMENT_MODES \
        else None


def filament_refusal(project, ref) -> str | None:
    """Why a job's picks / particles are not filaments by object (None: they are) - a filament TomoPick up its chain,
    a TomoHandPick with filament models (or that reviewed a filament job's candidates), or a job made from one
    (TomoExtract, TomoRefine3D, TomoReconstructParticle; downstream of a TomoHandPick only the filament models' rows
    count)."""
    from .tomo_pick import FILAMENT_MODES
    j = project.job(ref)
    pj = picks_job(project, j.id)
    r = chain_root(project, j.id)
    if r is None:
        return (f"{j.name} holds no filaments (a filament TomoPick, a TomoHandPick with filaments, or a particle / "
                "refinement job made from one)")
    if r.type == "TomoHandPick":
        cj = _hand_candidates(project, r)
        if _hand_filaments(r) or (r.id == pj.id and cj is not None):
            return None
        if cj is not None:                               # (a refinement of reviewed candidates: rows by candidate)
            return (f"{j.name}: made from {r.name}, whose filaments are reviewed candidates of {cj.name} and no drawn "
                    f"filaments; downstream of a TomoHandPick only drawn filament models count - give {r.name} "
                    f"itself (its kept candidates by filament) or {cj.name} as positives")
        from .tomohandpick import load_state
        kinds = sorted({m.get("kind") for m in load_state(r).get("models", []) if m.get("kind")})
        return (f"{j.name}: {r.name} has no filament models" + (f" (only {', '.join(kinds)})" if kinds else "")
                + ": draw filaments there, or give a filament TomoPick")
    if r.params.get("mode") == "star":
        if star_filaments(project, r):
            return None
        return (f"{j.name}: {r.name} imported a star file without filaments (no rlnHelicalTubeID): import the "
                "segments with their tube ids, or give a filament TomoPick")
    if r.params.get("mode") not in FILAMENT_MODES:
        return f"{j.name}: {r.name} picked in mode {r.params.get('mode')}, not filaments"
    return None


def star_filaments(project, job) -> bool:
    """Whether a star TomoPick imported filaments - segments by tube (rlnHelicalTubeID: one object per tube, as RELION
    and Dynamo / Amira routes write them): its summary's filament count once it has run, else the star file's
    columns."""
    if job.status == "finished":
        summ = project.summary_of(job.id)
        if "filaments" in summ:
            return int(summ.get("filaments") or 0) > 0
    try:
        from .star import read_star
        d = read_star(str(job.params.get("star") or ""))
    except (OSError, ValueError, KeyError):
        return False
    blk = next((b for b in d.values() if "rlnTomoParticlesFile" in b.columns), None)
    if blk is not None:                                  # (an optimisation set: its particles file)
        from .tomo_io_star import relion_file
        rel = str(blk["rlnTomoParticlesFile"].iloc[0])
        try:
            d = read_star(relion_file(job.params["star"], rel))
        except (OSError, ValueError, KeyError):
            return False
    p = d.get("particles", next(iter(d.values()), None))
    return p is not None and "rlnHelicalTubeID" in p.columns


def is_filament_job(project, ref) -> bool:
    """Whether a job's picks / particles are filament segments by object (filament_refusal is None)."""
    try:
        return filament_refusal(project, ref) is None
    except (KeyError, ValueError):
        return False


def _series_names(project, j) -> list:
    from .tomo_io import TiltSeriesSet
    return [ser["name"] for ser in TiltSeriesSet.load(project, j.id).series]


def _hand_n(m: dict, pts: np.ndarray, spacing_a: float) -> int:
    """A drawn filament's segment count: its length / the hand job's spacing + 1 (>= its clicks)."""
    ln = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) > 1 else 0.0
    return max(len(m["clicks"]), int(ln // max(spacing_a, 1.0)) + 1)


def job_lines(project, ref, gap_a: float, keep_only: bool = True) -> dict:
    """{series name: [dict(pts (m, 3) Å x, y, z, score, n, obj, key, hand)]} - the filaments of a job as polylines: a
    TomoHandPick job's filament models (its clicked paths, hand = True, n = length / its spacing_a + 1; candidates it
    reviewed from a filament job: kept ones by their filament), else the job's picks (a TomoExtract: its picks job's,
    only the particles of its `select`)
    grouped by object (filament id), ordered and split at gaps > gap_a; downstream of a TomoHandPick only the rows of
    its filament models. key = (the picking job, object): the same filament through a refinement and its TomoPick.
    keep_only=False: every candidate (a TomoPick's filaments under its threshold too)."""
    from .tomo_pick import load_picks
    j, sel = _picks_job(project, ref)

    def chosen(c):                                       # (a TomoExtract's select: its particles only)
        return np.ones(len(c["uid"]), bool) if sel is None else np.isin(np.asarray(c["uid"], np.int64), sel)
    why = filament_refusal(project, j.id)
    if why:
        raise ValueError(why)
    root = chain_root(project, j.id)
    out: dict = {}
    if j.type == "TomoHandPick":
        from . import tomogeom as tg
        sp = float(j.params.get("spacing_a") or 0) or 0.5 * gap_a / GAP_WIDTHS
        ms = _hand_filaments(j)
        if sel is not None and j.status == "finished":     # (drawn filaments with a selected particle)
            on = set()
            for c in load_picks(project, j.id).values():
                mm = np.asarray(c.get("model", np.full(len(c["uid"]), -1)), np.int64)
                on |= set(mm[chosen(c)].tolist())
            ms = [m for m in ms if int(m["id"]) in on]
        for m in ms:
            pts = tg.curve3d(m["clicks"], 10.0)
            out.setdefault(m["ts"], []).append(dict(pts=pts, score=np.inf, n=_hand_n(m, pts, sp), obj=int(m["id"]),
                                                    key=(j.id, int(m["id"])), hand=True))
        cj = _hand_candidates(project, j)
        if cj is not None:
            names = _series_names(project, j)                # (written when the review is confirmed)
            cand = load_picks(project, cj.id, keep_only=False)
            cnames = _series_names(project, cj)
            croot = chain_root(project, cj.id)
            fil_of = {}
            for t, c in cand.items():
                for u, f in zip(np.asarray(c["uid"]), np.asarray(c["sphere"])):
                    fil_of[(cnames[t], int(u))] = int(f)
            for t, c in load_picks(project, j.id, keep_only=keep_only).items():
                k = (np.asarray(c.get("model", np.zeros(len(c["uid"]))), np.int64) == -1) & chosen(c)
                if not k.any():
                    continue
                obj = np.array([fil_of.get((names[t], int(u)), -1) for u in np.asarray(c["uid"])[k]])
                X = np.c_[c["x_a"], c["y_a"], c["z_a"]][k]
                ok = obj >= 0
                for ln in lines_from_objects(X[ok], obj[ok], np.asarray(c["score"])[k][ok], gap_a):
                    out.setdefault(names[t], []).append(dict(ln, key=(croot.id, ln["obj"]), hand=False))
        return out
    names = _series_names(project, j)
    keep_obj = None
    if root.type == "TomoHandPick":                          # only its filament models' rows
        keep_obj = np.array([int(m["id"]) for m in _hand_filaments(root)], np.int64)
    for t, c in load_picks(project, j.id, keep_only=keep_only).items():
        if not len(c["x_a"]):
            continue
        sph = np.asarray(c["sphere"], np.int64)
        k = chosen(c) if keep_obj is None else np.isin(sph, keep_obj) & chosen(c)
        if not k.any():
            continue
        X = np.c_[c["x_a"], c["y_a"], c["z_a"]][k]
        for ln in lines_from_objects(X, sph[k], np.asarray(c["score"])[k], gap_a):
            out.setdefault(names[t], []).append(dict(ln, key=(root.id, ln["obj"]), hand=False))
    return out


def job_rejected(project, ref) -> dict:
    """{series name: (n, 3) Å} of the candidates a TomoHandPick job rejected by hand (tomo_pick.learned_negatives)."""
    from .tomo_io import TiltSeriesSet
    from .tomo_pick import learned_negatives
    j = project.job(ref)
    return learned_negatives(project, str(j.id), TiltSeriesSet.load(project, j.id))


def refs(text) -> list:
    """Job references of a comma / space separated setting ("57, 61")."""
    return [r for r in str(text or "").replace(",", " ").split() if r]


def width_of(project, positives) -> float:
    """The filament width (Å) of the first filament TomoPick up the positives' chains (else a TomoHandPick's
    diameter_a, its filaments' width), or 0."""
    hand = 0.0
    for r in refs(positives):
        root = chain_root(project, int(r) if r.isdigit() else r)
        if root is not None and float(root.params.get("filament_width_a") or 0) > 0:
            return float(root.params["filament_width_a"])
        if root is not None and root.type == "TomoHandPick" and not hand:
            hand = float(root.params.get("diameter_a") or 0)
    return hand


def step_of(project, positives) -> float:
    for r in refs(positives):
        root = chain_root(project, int(r) if r.isdigit() else r)
        if root is not None and float(root.params.get("filament_step_a") or 0) > 0:
            return float(root.params["filament_step_a"])
    return 0.0


def left_out_jobs(project, positives, setting: str) -> list:
    """The jobs whose filaments (every candidate) are left out of training: setting "auto" = the filament TomoPick
    up each positives job's chain (a TomoHandPick's: the filament job whose candidates it reviewed); "none" = none;
    else job numbers."""
    from .tomo_pick import FILAMENT_MODES
    s = str(setting or "auto").strip().lower()
    if s in ("none", "off", "0"):
        return []
    if s != "auto":
        return [project.job(int(r) if r.isdigit() else r) for r in refs(setting)]
    out = []
    for r in refs(positives):
        root = chain_root(project, int(r) if r.isdigit() else r)
        if root is not None and root.type == "TomoHandPick" and root.params.get("candidates"):
            root = chain_root(project, root.params["candidates"])      # (the filament job it reviewed)
        if root is not None and root.params.get("mode") in FILAMENT_MODES \
                and root.id not in [o.id for o in out]:
            out.append(root)
    return out


# ------------------------------------------------------------------------------------------------ the job
def _prob_mrc(job, name: str, P: torch.Tensor, apix: float):
    import mrcfile
    d = os.path.join(job.data_path, "prob")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".mrc")
    tmp = f"{p}.tmp{os.getpid()}"
    a = (P.clamp(0, 1) * 127 + 0.5).to(torch.int8).cpu().numpy()
    with mrcfile.new(tmp, overwrite=True) as m:
        m.set_data(a)
        m.voxel_size = apix
    pathmap.replace(tmp, p)


def run_filament_net(project, job, s, src, dev, log) -> dict:
    """TomoPick mode filament_net (see the module docstring): train on the positives' tomograms (or load an earlier
    job's network), P + tracing on every tomogram and on a phase-randomised copy of it, filament thresholds held-out /
    FDR, segments as the filament mode's."""
    from . import progress
    from .plots_tomo_sta import picks_figure
    from .tomo_filament import filament_picks
    from .tomo_pick import _extent, _inside, load_tomogram, relion_warn, save_picks
    t_all = time.time()
    names = [ser["name"] for ser in src.series]
    info, held, cache, warns, net_apix, saved, nj = {}, {}, {}, [], 0.0, {}, None
    progress.stages([("pick", "Pick")] if s.network else [("train", "Train"), ("pick", "Pick")])
    if s.network:
        nj = project.job(int(s.network) if str(s.network).isdigit() else s.network)
        path = nj.find("tomo_filnet.pt")
        if not path:
            raise ValueError(f"network: {nj.name} has no tomo_filnet.pt")
        net, saved = tn.load(path, dev)
        width_a = float(saved.get("width_a") or 0)
        npx = int(saved.get("npx") or NPX_W)
        invert = bool(saved.get("invert", s.invert))
        if invert != bool(s.invert):
            warns.append(f"invert: the network of {nj.name} was trained with invert {invert} (its input contrast), "
                         f"used here as trained, not with this job's {bool(s.invert)}")
        net_apix = float(saved.get("apix") or 0)
        info = {k: v for k, v in saved.items() if k in ("train_seconds", "steps", "prior", "parameters", "positives",
                                                       "left_out", "held_back", "train_series", "threshold_heldout",
                                                       "width_a", "npx", "apix", "w_px")}
        info["network_of"] = nj.id
        if s.filament_width_a and abs(s.filament_width_a - width_a) > 0.01 * width_a:
            raise ValueError(f"network: {nj.name} was trained for {width_a:g} Å filaments, not {s.filament_width_a:g}")
    else:
        width_a = float(s.filament_width_a or width_of(project, s.positives))
        npx, invert = NPX_W, bool(s.invert)
    if width_a <= 0:
        raise ValueError("filament_net needs the filament width (filament_width_a; or positives from a filament "
                         "TomoPick job)")
    step_a = float(s.filament_step_a or step_of(project, s.positives)
                   or (float(nj.params.get("filament_step_a") or 0) if nj is not None else 0)
                   or float(saved.get("step_a") or 0) or 0.5 * width_a)

    def prepared(ts):                    # (a network's own voxel size, never finer than the tomogram)
        return tn.prepare(load_tomogram(project, src, ts, dev), width_a, npx=npx, invert=invert, apix=net_apix)

    if not s.network:
        progress.stage("train")
        net, info, held, cache, trained = _train_job(project, job, s, src, names, prepared, width_a, npx, dev,
                                                     log)
        info["step_a"] = step_a
    progress.stage("pick")
    coarse = []
    held_scores, held_clean = [], []
    trained = trained if not s.network else {}
    tables, per, real, null, first = {}, [], [], [], 0
    fils = {}
    arrays = bool(getattr(s, "filament_arrays", False))
    dir_frac, lobe_sep, lobe_array = tracing_rules(arrays)
    steps = progress.Steps(len(src.series), "tomograms", log=log, tag=f"[{job.name}]", what="tomogram", last=True)
    min_len = None
    for ts, ser in enumerate(src.series):
        steps(ts)
        name = ser["name"]
        if not ser.get("tomogram"):
            continue
        t0 = time.time()
        t = cache.pop(ts, None) or prepared(ts)
        a = float(np.mean(t.apix))
        w = width_a / a
        if saved.get("w_px") and abs(w - float(saved["w_px"])) > 0.15 * float(saved["w_px"]):
            coarse.append(f"{name} {w:.1f}")
        min_len = (s.filament_min_length_a / a) if s.filament_min_length_a > 0 else None
        P = tn.heatmap(net, t.data, None, tn.WINDOW)
        try:
            _prob_mrc(job, name, P, a)
        except Exception as e:                                       # noqa: BLE001 - a picture, not the result
            log(f"[{job.name}] {name}: probability map not saved ({e!r})")
        fil = trace_prob(prob_field(P, w, margin_px=max(0.5 * w, s.margin_a / a), dir_frac=dir_frac), CAND_SEED_P,
                         LOW_P, s.filament_bend_deg, min_len, s.filament_max_elevation_deg, lobe_sep=lobe_sep,
                         lobe_array=lobe_array)
        Pn = tn.heatmap(net, tn.phase_randomise(t.data, s.seed + 1000 + ts), None, tn.WINDOW)
        nf = trace_prob(prob_field(Pn, w, dir_frac=dir_frac), CAND_SEED_P, LOW_P, s.filament_bend_deg, min_len,
                        s.filament_max_elevation_deg, lobe_sep=lobe_sep, lobe_array=lobe_array)
        del P, Pn
        if name in held and len(held[name]):
            b_, c_ = line_scores(fil, [q[:, ::-1] for q in held[name]], w,
                                 trained_xyz=[q[:, ::-1] for q in trained.get(name, [])])
            held_scores.append(b_)
            held_clean.append(c_)
        real.append(fil.score)
        null.append(nf.score)
        fils[ts] = (t.apix, t.z_offset_a, tuple(t.shape), fil, w)
        per.append(dict(name=name, filaments_traced=len(fil.traces), null_filaments=len(nf.traces),
                        seconds=round(time.time() - t0, 1)))
        log(f"[{job.name}] {name}: {len(fil.traces)} filaments traced on P ({len(nf.traces)} on the phase-randomised "
            f"copy; {time.time() - t0:.1f} s)")
        del t
        if gpu.is_gpu(dev):
            gpu.empty_cache()
    if coarse:
        warns.append(f"the network of {nj.name} saw these filaments {float(saved['w_px']):.1f} voxels across in "
                     f"training; here (tomograms coarser than its {net_apix:.3g} Å voxels) {', '.join(coarse[:5])}"
                     + (f" and {len(coarse) - 5} more" if len(coarse) > 5 else "") + ": its picks may be poorer")
    hs = np.concatenate(held_scores) if held_scores else np.zeros(0)        # (best covering trace: recall)
    hc = np.concatenate(held_clean) if held_clean else np.zeros(0)          # (covering no trained line: threshold)
    th_held = heldout_threshold(hc) if len(hs) else info.get("threshold_heldout")
    n_mixed = int(np.sum(np.isnan(hc)))
    th_fdr, curve = tn.fdr_threshold(np.concatenate(real) if real else np.zeros(0),
                                     np.concatenate(null) if null else np.zeros(0), s.fdr_q)
    th, twarn = choose_threshold(s.threshold, s.threshold_rule, th_fdr, th_held, heldout_missing(len(hs), hc, reused=bool(s.network)))
    if twarn:
        warns.append(twarn)
    n_fil = 0
    half_tot = [0.0, 0.0]            # the halves' sizes over the series so far (filament_halves start: the job's balance)
    for k, (ts, (apix, z0, shape, fil, w)) in enumerate(fils.items()):
        name = names[ts]
        cols, _, finfo = filament_picks(name, _Shape(shape, apix, z0), fil, step_a, first, th, s.seed + ts,
                                        half_start=half_tot)
        first += len(fil.traces)
        ext = _extent(src.series[ts])
        if ext and s.margin_a > 0 and len(cols["x_a"]):
            keep_in = _inside(ext, s.margin_a)(np.c_[cols["x_a"], cols["y_a"], cols["z_a"]])
            cols["keep"] = np.asarray(cols["keep"], bool) & keep_in
        tables[ts] = cols
        row = per[k]
        nk = int(np.sum(fil.score >= th))
        n_fil += nk
        row.update(candidates=int(len(cols["x_a"])), picks=int(np.sum(cols["keep"])), threshold=round(th, 4),
                   filaments=nk, filament_candidates=len(fil.traces))
        src.series[ts]["pick_stats"] = row
        log(f"[{job.name}] {name}: {len(fil.traces)} filaments traced ({row['candidates']} segments), {nk} at P >= "
            f"{th:.3g} -> {row['picks']} picks")
        try:
            picks_figure(job.out(f"picks_{name}.png"), load_tomogram(project, src, ts), cols,
                         title=f"{job.name} · {name}", scores=cols["score"], threshold=th)
        except Exception as e:                                       # noqa: BLE001 - a figure never fails a job
            log(f"[{job.name}] figure: {e!r}")
    from .tomo_filament import LINK, balance_tables
    half_cuts = balance_tables(tables, LINK * width_a, names={t: names[t] for t in tables},
                               log=lambda m: log(f"[{job.name}] {m}"))     # (whole filaments could not balance them)
    if not s.network:
        info["threshold_heldout"] = None if th_held is None else float(th_held)
        tn.save(net, job.out("tomo_filnet.pt"), **{k: v for k, v in info.items() if k not in ("widths",)})
    relion_notes = save_picks(project, job, src, tables, filaments=True)
    summ = dict(tilt_series=len(per), candidates=int(sum(p.get("candidates", 0) for p in per)),
                picks=int(sum(p.get("picks", 0) for p in per)), filaments=n_fil, mode=s.mode, series=per[:50],
                picks_per_tomogram={p["name"]: p.get("picks", 0) for p in per},
                threshold=round(th, 4), threshold_rule="given" if s.threshold is not None else s.threshold_rule,
                threshold_heldout=None if th_held is None else round(float(th_held), 4),
                threshold_fdr=None if th_fdr is None else round(float(th_fdr), 4), fdr_q=s.fdr_q,
                held_back_recall=round(float(np.mean(hs >= th)), 4) if len(hs) else None,
                held_back_on_trained_traces=n_mixed if len(hs) else None,
                fdr_curve=curve, width_a=width_a, step_a=step_a,
                training={k: v for k, v in info.items() if k != "threshold_heldout"},
                seconds=round(time.time() - t_all, 1))
    if half_cuts:
        summ["objects_cut_for_halves"] = half_cuts
    for wtxt in warns:
        log(f"[{job.name}] warning: {wtxt}")
        summ.setdefault("warnings", []).append(wtxt)
    relion_warn(job, relion_notes, summ, log)
    if len(hs) and s.threshold is None and float(np.mean(hs >= th)) < 0.5:
        summ.setdefault("warnings", []).append(
            f"only {np.mean(hs >= th):.0%} of the held-back trusted filaments are kept at the threshold: the network "
            "did not learn these filaments well; give more trusted filaments or lower the threshold")
    project.set_status(job, "finished", summ)
    return summ


class _Shape:
    """What filament_picks reads of a tomogram (its shape, voxel size and z offset) without its data."""

    def __init__(self, shape, apix, z0):
        self.shape, self.apix, self.z_offset_a = tuple(shape), tuple(apix), float(z0)

    def to_angstrom(self, idx):
        from .tomo_pick import Tomogram
        return Tomogram.to_angstrom(self, idx)


def _off_sheets(project, src, ts: int, root, lines_a: list, dev) -> tuple:
    """Left-out candidate filaments (Å) of a filament TomoPick that ran with filament_sheet_test off, less their
    stretches on sheets (membranes), on the classical line measure of the tomogram on the grid that job traced on
    (binned to its pick_apix, else width / 6, as tomo_pick._pick_inputs; never finer than the tomogram). Those
    stretches stay unlabelled, not left out - a membrane nobody marked is background. The test the TomoPick's "auto"
    would have run (tomo_filament._off_sheets: "full", or "plane" with filament_bundles), pieces of >= 1 width.
    Returns (lines, how many were cut)."""
    from . import tomo_filament as tf
    from .membranes import robust_scale
    from .tomo_pick import load_tomogram, rebin
    width_a = float(root.params.get("filament_width_a") or 0)
    if width_a <= 0 or not lines_a:
        return lines_a, 0
    tomo = load_tomogram(project, src, ts, dev)
    pa = float(root.params.get("pick_apix") or 0) or width_a / 6       # (the job's grid: tomo_pick._pick_inputs)
    if pa > float(np.mean(tomo.apix)):
        tomo = rebin(tomo, pa)
    a = float(np.mean(tomo.apix))
    w = width_a / a
    v = tomo.data.detach().float().cpu().numpy() if torch.is_tensor(tomo.data) else np.asarray(tomo.data)
    L, A, _ = tf.line_response(tomo.data, a, width_a, "dark" if root.params.get("invert", True) else "bright",
                               dev=dev, norm=robust_scale(v),
                               max_elev_deg=float(root.params.get("filament_max_elevation_deg") or tf.MAX_ELEV_DEG))
    Fd = tf.Field(L, A, w)
    elev = tf.BUNDLE_MOVE_ELEV if tf.sheet_test_for("auto", bool(root.params.get("filament_bundles"))) == "plane" \
        else 90.0
    out, cut = [], 0
    for ln in lines_a:
        P = dense(tomo.to_voxel(ln["pts"])[:, ::-1], tf.STEP_FRAC * w)     # (x, y, z at the tracer's step)
        if len(P) < 3:
            out.append(ln)
            continue
        pieces = tf._off_sheets(Fd, P, np.zeros(len(P)), w, tf.Occupancy(tf.SAME_FRAC * w), elev)
        if len(pieces) == 1 and len(pieces[0][0]) == len(P):
            out.append(ln)
            continue
        cut += 1
        out += [dict(ln, pts=tomo.to_angstrom(q[:, ::-1])) for q, _ in pieces]
    del L, A, Fd, tomo, v
    return out, cut


def _groups(lines: list, w: float) -> list:
    """Groups of line indices that are one filament: the same (picking job, object) key, or, across keys, lying along
    each other - at least half of the shorter line within SAME_WIDTHS x w of the other (the same filament through
    two positives jobs, a drawn filament on a traced one). A crossing (one point in common) does not join two lines:
    joined at single points, a 6 x 6 mesh of crossing filaments was one group."""
    from scipy.spatial import cKDTree
    n = len(lines)
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    by_key: dict = {}
    for i, ln in enumerate(lines):
        if ln["key"] is not None:
            by_key.setdefault(ln["key"], []).append(i)
    for idx in by_key.values():
        for i in idx[1:]:
            par[find(i)] = find(idx[0])
    pts = [dense(ln["vox"], 0.5) for ln in lines]
    trees = [cKDTree(q) if len(q) else None for q in pts]
    for i in range(n):
        for j in range(i + 1, n):
            if trees[i] is None or not len(pts[j]) or find(i) == find(j):
                continue
            a_, b_ = (i, j) if len(pts[i]) <= len(pts[j]) else (j, i)          # (the shorter line against the other)
            if trees[b_] is None:
                continue
            d = trees[b_].query(pts[a_], distance_upper_bound=SAME_WIDTHS * w)[0]
            if float(np.mean(d <= SAME_WIDTHS * w)) >= 0.5:
                par[find(j)] = find(i)
    out: dict = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def _pick_groups(groups: list, rng, n_lines: int) -> set:
    """Groups in random order, each added while the lines held stay within HOLD_BACK of n_lines (at least one line:
    else the smallest group). Returns the indices into `groups`."""
    cap = max(1, int(round(HOLD_BACK * n_lines)))
    got, n = set(), 0
    for gi in rng.permutation(len(groups)):
        if n + len(groups[gi]) <= cap:
            got.add(int(gi))
            n += len(groups[gi])
    if not got and groups:
        got.add(int(np.argmin([len(g) for g in groups])))
    return got


def hold_back(groups: dict, rng) -> tuple:
    """The trusted lines held back for the held-out threshold, whole filaments at a time: groups {tomogram: [[line
    indices of one filament], ...]} -> ({tomogram: set of line indices}, how). Up to HOLD_BACK of the lines (at least
    one group) of each tomogram with >= 5 groups; when no tomogram has 5, up to HOLD_BACK of all lines across the
    tomograms (>= 5 groups in all); else none."""
    out = {k: set() for k in groups}
    if any(len(g) >= 5 for g in groups.values()):
        for k, g in groups.items():
            if len(g) >= 5:
                out[k] = {i for gi in _pick_groups(g, rng, sum(len(x) for x in g)) for i in g[gi]}
        return out, "per tomogram"
    allg = [(k, gr) for k, g in groups.items() for gr in g]
    if len(allg) < 5:
        return out, "none (fewer than 5 trusted filaments)"
    for gi in _pick_groups([gr for _, gr in allg], rng, sum(len(gr) for _, gr in allg)):
        k, gr = allg[gi]
        out[k] |= set(gr)
    return out, "across the tomograms"


def _train_job(project, job, s, src, names, prepared, width_a: float, npx: int, dev, log):
    """The network of a filament_net job: labels on the positives' tomograms, held-back filaments, training. Returns
    (network, info, held: {series name: [held-back polylines, voxels z, y, x]}, the prepared training tomograms
    {series index: tomogram} - picking takes them, not preparing them again, trained: {series name: [the trained
    polylines]} - traces covering them do not set the held-out threshold)."""
    from . import progress
    gap = GAP_WIDTHS * width_a
    pos_all: dict = {}
    for r in refs(s.positives):
        for n, ls in job_lines(project, int(r) if r.isdigit() else r, gap).items():
            pos_all.setdefault(n, []).extend(ls)
    if not pos_all:
        raise ValueError("filament_net needs trusted filaments (positives: a filament TomoPick, TomoHandPick or a "
                         "refinement of filament segments) or a network")
    cand_all: dict = {}
    lo = left_out_jobs(project, s.positives, s.filament_left_out)
    for j in lo:
        for n, ls in job_lines(project, j.id, gap, keep_only=False).items():
            cand_all.setdefault(n, []).append((j, ls))
    rej: dict = {}
    for r in refs(s.negatives):
        for n, X in job_rejected(project, int(r) if r.isdigit() else r).items():
            rej[n] = np.r_[rej.get(n, np.zeros((0, 3))), X]
    train_names = [n for n in (s.train_series or tuple(pos_all)) if n in pos_all and n in names]
    if not train_names:
        raise ValueError(f"no trusted filaments on the tomograms of this job (they are on {sorted(pos_all)[:5]})")
    rng = np.random.default_rng(s.seed)
    min_seg = max(1, int(s.filament_label_min_segments))
    n_lines = sum(len(v) for v in pos_all.values())
    n_low = n_few = 0
    per: dict = {}                                   # series index -> dict(t, w, good, bad, groups)
    cache: dict = {}
    for n in train_names:
        ts = names.index(n)
        if not src.series[ts].get("tomogram"):
            continue
        t = prepared(ts)
        cache[ts] = t
        w = width_a / float(np.mean(t.apix))
        good, bad = [], []
        for ln in pos_all[n]:
            low = s.filament_label_score is not None and not ln.get("hand") and ln["score"] < s.filament_label_score
            few = not ln.get("hand") and ln["n"] < min_seg      # (a drawn filament is trusted however short)
            n_low += int(low)
            n_few += int(few and not low)
            v = t.to_voxel(ln["pts"])
            if low or few:
                bad.append(v)
            else:
                good.append(dict(vox=v, key=(n,) + tuple(ln["key"]) if ln.get("key") is not None else None))
        per[ts] = dict(name=n, t=t, w=w, good=good, bad=bad, groups=_groups(good, w), held=set())
    hd, hold_how = hold_back({ts: p["groups"] for ts, p in per.items()}, rng)
    for ts, h in hd.items():
        per[ts]["held"] = h
    vols, held, trained, n_pos, n_drop, n_lo, n_cut = [], {}, {}, 0, 0, 0, 0
    for ts, p in per.items():
        n, t, w = p["name"], p["t"], p["w"]
        tr = [g["vox"] for i, g in enumerate(p["good"]) if i not in p["held"]]
        hb = [g["vox"] for i, g in enumerate(p["good"]) if i in p["held"]]
        cand = []
        for j, ls in cand_all.get(n, []):
            if j.params.get("mode") == "filament" and str(j.params.get("filament_sheet_test") or "auto") == "off":
                ls, c = _off_sheets(project, src, ts, j, ls, dev)
                n_cut += c
            cand += [t.to_voxel(ln["pts"]) for ln in ls]
        cand = drop_near(cand, tr + hb, SAME_WIDTHS * w)
        ign = cand + p["bad"] + hb
        negp = t.to_voxel(rej[n]) if n in rej and len(rej[n]) else np.zeros((0, 3))
        lab = label_volume(tuple(t.shape), tr, ign, negp, w)
        pts = np.concatenate([dense(q, 1.0) for q in tr]) if tr else np.zeros((0, 3))
        vols.append(FilTomo(t.data, torch.as_tensor(lab, device=t.data.device), pts, weight=max(1.0, len(pts))))
        held[n] = hb
        trained[n] = tr
        n_pos += len(tr)
        n_drop += len(p["bad"])
        n_lo += len(cand)
        a = float(np.mean(t.apix))
        log(f"[{job.name}] {n}: {len(tr)} trusted filaments to train on, {len(hb)} held back, {len(p['bad'])} left "
            f"out (score / segments), {len(cand)} stretches of the tracer's other filaments left out"
            + (f", {len(negp)} rejected candidates as background" if len(negp) else "")
            + f" ({t.shape[0]} x {t.shape[1]} x {t.shape[2]} voxels at {a:.2f} Å)")
    if not vols:
        raise ValueError("no training tomogram (the trusted filaments' series have no tomogram here)")
    if n_pos == 0:
        n_held = sum(len(p["held"]) for p in per.values())
        n_else = n_lines - sum(len(p["good"]) + len(p["bad"]) for p in per.values())
        raise ValueError(
            f"no trusted filament left to train on: of {n_lines} filament lines in the positives, {n_low} score below "
            f"filament_label_score {s.filament_label_score}, {n_few} have fewer than {min_seg} segments "
            f"(filament_label_min_segments), {n_held} were held back for the threshold and {n_else} lie on series "
            f"not trained on here (train_series, or no tomogram; training on {', '.join(p['name'] for p in per.values())})")
    factor = float(s.filament_prior) if s.filament_prior > 0 else (PRIOR_FACTOR if lo else PRIOR_FACTOR_HAND)
    pi = class_prior(vols, factor)
    pr = progress.Steps(int(s.steps), "training steps", log=None, tag=f"[{job.name}]", what="step")
    net, info = train(vols, steps=int(s.steps), prior=pi, seed=s.seed, log=log, tick=pr)
    del vols
    info.update(positives=n_pos, held_back=int(sum(len(v) for v in held.values())), held_back_how=hold_how,
                left_out=n_lo, sheet_cut=n_cut, dropped=n_drop, train_series=train_names, width_a=width_a, npx=npx,
                invert=bool(s.invert), prior_factor=factor, left_out_jobs=[j.id for j in lo],
                apix=round(float(np.mean([np.mean(p["t"].apix) for p in per.values()])), 4),
                w_px=round(float(np.mean([p["w"] for p in per.values()])), 3))
    held = {n: v for n, v in held.items() if v}
    return net, info, held, cache, trained

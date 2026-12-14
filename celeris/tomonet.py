# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Learned 3D picking in tomograms (TomoPick mode "learned"): a small 3D residual U-Net trained on a few hundred hand
picks predicts a heatmap of particle centres; its local maxima are the candidates.

The approach the CZII cryo-ET object-identification challenge's leading entries converged on (a heatmap U-Net with
CenterNet's penalty-reduced focal loss and max-pool NMS, Zhou et al. 2019), with what a few hand picks need on top:
the voxels nobody labelled are unlabelled, not background (the non-negative PU risk of picknet / DeepPick, Kiryo et
al. 2017), and the threshold comes from held-out hand picks or from the same network on a phase-randomised copy of
each tomogram.

Input (`prepare`): the tomogram Fourier-binned so the particle is NPX voxels across (never finer than it is), band-passed
(Gaussian high-pass at 3 diameters, cosine low-pass at 2.5 voxels), dense = bright, robust z-score (median, 1.4826 MAD)
per tomogram, clipped +-CLIP. Optional second channel: the signed distance to the nearest membrane in diameters
(clipped +-2; spheres of a spheres TomoPick job or a membrane segmentation), for membrane proteins.

Network (`TomoUNet`): residual blocks (two 3^3 convolutions, instance norm, SiLU), 3 poolings, channels 16-32-64-128
(1.5 M parameters), trilinear upsampling with skip connections, one logit per voxel.

Target and loss (`labels`, `focal_pu_loss`, `mse_pu_loss`): Gaussian peaks of sigma = radius / 3 at the labelled picks
(1 at the voxel nearest each pick). Within NEAR_FRAC x diameter of a labelled pick: CenterNet's penalty-reduced focal
loss ((1 - p)^2 log p at the peak, (1 - y)^4 p^2 log(1 - p) around it), summed per labelled pick. Everything farther
away is unlabelled: the negative focal term there enters as the non-negative PU estimate of the negative-class risk,
R_u - pi R_p (R_p = the same negative term on the labelled peaks' cores, y >= 0.5; pi = the share of unlabelled voxels
inside an unlabelled particle's core, from the expected number of particles per training tomogram), flipped to -(R_u -
pi R_p) when negative (Kiryo's correction). The alternative "mse": (y + 0.1)(p - y)^2 near the labels, 0.1 p^2 PU-
corrected elsewhere. Held-back picks (HOLD_BACK) are left out of the loss within NEAR_FRAC x diameter.

Augmentation (`sample_batch`): crops of CROP^3 voxels sampled at c + L u with L = any rotation about z x tilts within
+-TILT_DEG about x and y x flips x scale 1 +- SCALE_JITTER; the labels are drawn at the transformed pick positions
(no interpolated labels); intensity x 0.8-1.2, offset +-0.2, Gaussian noise 0-0.3. Half the crops are centred near a
labelled pick, half anywhere.

Inference (`heatmap`, `candidates`): sliding windows of WINDOW^3 with 50 % overlap, each window's probabilities
weighted by a tent that falls linearly to its edges; local maxima by max pooling at min_distance / 2 then greedy
distance NMS at min_distance (tomo_pick.peaks), parabolic sub-voxel peaks (tomo_pick.subvoxel); every candidate keeps
its score, so the TomoPick threshold moves without picking again (rethreshold).

Thresholds: `heldout_threshold` keeps RECALL of the held-back hand picks (DeepPick's rule: the score of the best
candidate within half a radius of each); `fdr_threshold` runs the network on a phase-randomised copy of each tomogram
(same amplitudes, random phases: `phase_randomise`) and takes the lowest score whose estimated false discovery rate
(null candidates above it / real candidates above it, as a q-value) is at most q.

    net, info = train([TrainVolume(v, picks)], diameter_px=16, steps=1500)
    prob = heatmap(net, v)
    idx, score = candidates(prob, min_dist_px=8)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import gpu

NPX = 16                    # working voxels per particle diameter (the task's 10-20; CZII winners worked near it)
CLIP = 5.0                  # robust z-scores clipped to +- this
CROP = 64                   # training crop (voxels): 4 diameters at NPX
BATCH = 8                   # crops per training step
WINDOW = 96                 # inference window (voxels), 50 % overlap
WIDTHS = (16, 32, 64, 128)  # U-Net channels per level (3 poolings): 1.5 M parameters
SIGMA_FRAC = 1.0 / 6.0      # Gaussian sigma = this x diameter (= radius / 3)
NEAR_FRAC = 0.6             # x diameter about a labelled pick: the focal loss's labelled neighbourhood
HOLD_BACK = 0.15            # labelled picks kept out of training: where they score sets the held-out threshold
RECALL = 0.95               # of those held back the held-out threshold keeps
TILT_DEG = 10.0             # augmentation: tilts about x and y within +- this
SCALE_JITTER = 0.05         # augmentation: scale within 1 +- this
P_NEAR = 0.5                # training crops centred near a labelled pick
P_NEG = 0.25                # training crops centred near a rejected candidate (when there are any)
EXPECTED_FACTOR = 2.0       # default prior: particles per training tomogram = this x its labelled picks
FLOOR = 0.02                # candidates below this probability are not kept


# ---------------------------------------------------------------------------------------------- the input
def robust_z(v: torch.Tensor, clip: float = CLIP) -> torch.Tensor:
    """(v - median) / (1.4826 MAD), from a sample of at most 2 M voxels, clipped to +- clip."""
    s = v.flatten()[:: max(1, v.numel() // 2_000_000)].float()
    med = s.median()
    mad = (s - med).abs().median() * 1.4826 + 1e-9
    return ((v - med) / mad).clamp_(-clip, clip)


def prepare(tomo, diameter_a: float, npx: int = NPX, invert: bool = True, highpass_a: float = 0.0,
            lowpass_a: float = 0.0, apix: float = 0.0):
    """The network's input from a tomo_pick.Tomogram: binned to diameter / npx per voxel (or `apix` if given; never
    finer than the tomogram), band-passed (high-pass 3 diameters, low-pass 2.5 voxels unless given), dense = bright
    (invert: the tomogram has dense matter dark), robust z-score clipped. Returns a Tomogram (data float32)."""
    from .tomo_pick import Tomogram, bandpass, rebin
    a0 = float(np.mean(tomo.apix))
    wa = max(a0, apix if apix > 0 else diameter_a / npx)
    t = rebin(tomo, wa) if wa > 1.01 * a0 else tomo
    a = float(np.mean(t.apix))
    hp = highpass_a or 3.0 * diameter_a
    lp = lowpass_a or 2.5 * a
    v = t.data.float()
    v = torch.fft.irfftn(bandpass(torch.fft.rfftn(v), v.shape, t.apix, hp, lp), s=v.shape)
    if invert:
        v = -v
    return Tomogram(robust_z(v), t.apix, t.z_offset_a)


def phase_randomise(v: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """The volume with its Fourier amplitudes and random phases (the phases of white noise: Hermitian-consistent),
    robust-z normalised and clipped as the input is."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(tuple(v.shape), generator=g).to(v.device)
    fv = torch.fft.rfftn(v.float())
    fn = torch.fft.rfftn(noise)
    out = torch.fft.irfftn(fv.abs() * fn / fn.abs().clamp_min(1e-12), s=v.shape)
    return robust_z(out)


def membrane_distance(shape, apix, centres_vox: np.ndarray, radii_vox: np.ndarray, diameter_vox: float,
                      dev="cpu") -> torch.Tensor:
    """Signed distance (in particle diameters, clipped +-2; + outside) to the nearest sphere membrane, per voxel of a
    (nz, ny, nx) grid; centres (n, 3) voxel indices (z, y, x), radii in voxels."""
    nz, ny, nx = shape
    out = torch.full(shape, 2.0, device=dev)
    best = torch.full(shape, float("inf"), device=dev)
    zz = torch.arange(nz, device=dev, dtype=torch.float32)[:, None, None]
    yy = torch.arange(ny, device=dev, dtype=torch.float32)[None, :, None]
    xx = torch.arange(nx, device=dev, dtype=torch.float32)[None, None, :]
    for c, r in zip(np.asarray(centres_vox, np.float64).reshape(-1, 3), np.asarray(radii_vox, np.float64).ravel()):
        d = torch.sqrt((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) - float(r)
        take = d.abs() < best
        best = torch.where(take, d.abs(), best)
        out = torch.where(take, d, out)
    return (out / max(diameter_vox, 1e-6)).clamp_(-2.0, 2.0) if len(np.atleast_1d(radii_vox)) else out


def segmentation_distance(seg: np.ndarray, shape, diameter_vox: float, dev="cpu") -> torch.Tensor:
    """Signed distance (diameters, clipped +-2; + outside the membrane) from a membrane segmentation (> 0.5 =
    membrane) resampled to `shape` by nearest neighbour."""
    from scipy import ndimage
    seg = np.asarray(seg) > 0.5
    if seg.shape != tuple(shape):
        idx = [np.minimum((np.arange(n) * s / n).astype(int), s - 1) for n, s in zip(shape, seg.shape)]
        seg = seg[np.ix_(*idx)]
    if not seg.any():
        return torch.full(tuple(shape), 2.0, device=dev)
    d = ndimage.distance_transform_edt(~seg) - ndimage.distance_transform_edt(seg)
    return torch.as_tensor(np.clip(d / max(diameter_vox, 1e-6), -2, 2), dtype=torch.float32, device=dev)


# ---------------------------------------------------------------------------------------------- the network
class _Res3(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.a, self.b = nn.Conv3d(i, o, 3, padding=1), nn.Conv3d(o, o, 3, padding=1)
        self.na, self.nb = nn.InstanceNorm3d(o, affine=True), nn.InstanceNorm3d(o, affine=True)
        self.skip = nn.Conv3d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x):
        y = F.silu(self.na(self.a(x)))
        return F.silu(self.nb(self.b(y)) + self.skip(x))


class TomoUNet(nn.Module):
    """3D residual U-Net, len(widths) - 1 poolings, one logit per voxel (receptive field ~ 70 voxels with 4 levels)."""

    def __init__(self, widths=WIDTHS, n_in: int = 1):
        super().__init__()
        self.widths, self.n_in = tuple(widths), int(n_in)
        w = self.widths
        self.enc = nn.ModuleList([_Res3(n_in if i == 0 else w[i - 1], w[i]) for i in range(len(w))])
        self.dec = nn.ModuleList([_Res3(w[i + 1] + w[i], w[i]) for i in reversed(range(len(w) - 1))])
        self.head = nn.Conv3d(w[0], 1, 1)
        nn.init.constant_(self.head.bias, -4.0)

    @property
    def stride(self) -> int:
        return 2 ** (len(self.widths) - 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool3d(x, 2))
            skips.append(x)
        x = skips.pop()
        for d in self.dec:
            s = skips.pop()
            x = d(torch.cat([F.interpolate(x, size=s.shape[-3:], mode="trilinear", align_corners=False), s], 1))
        return self.head(x)[:, 0]


def n_parameters(net: nn.Module) -> int:
    return int(sum(p.numel() for p in net.parameters()))


# ---------------------------------------------------------------------------------------------- training data
@dataclass
class TrainVolume:
    """A prepared tomogram (data (nz, ny, nx) on the training device; optional extra channels (c, nz, ny, nx)) and its
    labelled picks (n, 3) voxel indices (z, y, x), the held-back ones apart."""
    data: torch.Tensor
    picks: np.ndarray
    held: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    extra: torch.Tensor | None = None
    weight: float = 1.0
    negatives: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))   # rejected candidates: certain background


def split_held(picks: np.ndarray, frac: float = HOLD_BACK, seed: int = 0):
    """(training picks, held-back picks): a random frac of them held back (at least 1 when there are >= 10)."""
    p = np.asarray(picks, np.float64).reshape(-1, 3)
    if frac <= 0 or len(p) < 10:
        return p, np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    k = rng.permutation(len(p))
    n = max(1, int(round(frac * len(p))))
    return p[k[n:]], p[k[:n]]


def _rot(axis: int, a: float) -> np.ndarray:
    """Rotation by a (rad) in the plane of the two (z, y, x) axes other than `axis`."""
    c, s = math.cos(a), math.sin(a)
    i, j = [k for k in range(3) if k != axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def random_map(g: np.random.Generator, aug: bool = True) -> np.ndarray:
    """The crop's linear map L (source offset = L u, (z, y, x)): any rotation about z, tilts about x / y within
    +-TILT_DEG, flips, scale 1 +- SCALE_JITTER."""
    if not aug:
        return np.eye(3)
    t = math.radians(TILT_DEG)
    R = _rot(0, g.uniform(0, 2 * math.pi)) @ _rot(1, g.uniform(-t, t)) @ _rot(2, g.uniform(-t, t))
    Fl = np.diag(np.where(g.random(3) < 0.5, -1.0, 1.0))
    return R @ Fl * g.uniform(1 - SCALE_JITTER, 1 + SCALE_JITTER)


def labels(picks_crop: np.ndarray, held_crop: np.ndarray, crop: int, diameter_px: float, dev, neg_crop=None):
    """Targets of one crop from pick positions in crop voxel coordinates (z, y, x): heatmap y (crop^3, Gaussian of
    sigma SIGMA_FRAC x diameter, 1 at each pick's nearest voxel), peaks (bool), near (within NEAR_FRAC x diameter of a
    labelled pick), ignore (near a held-back pick), neg (within NEAR_FRAC x diameter of a rejected candidate, not near a
    labelled pick: certain background; all False without negatives)."""
    r = torch.arange(crop, device=dev, dtype=torch.float32)
    G = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    n = crop ** 3
    y = torch.zeros(n, device=dev)
    near = torch.zeros(n, dtype=torch.bool, device=dev)
    peak = torch.zeros(n, dtype=torch.bool, device=dev)
    ign = torch.zeros(n, dtype=torch.bool, device=dev)
    neg = torch.zeros(n, dtype=torch.bool, device=dev)
    sig = SIGMA_FRAC * diameter_px
    rn = NEAR_FRAC * diameter_px
    if len(picks_crop):
        P = torch.as_tensor(np.asarray(picks_crop, np.float32), device=dev)
        d2 = torch.cdist(G, P).pow_(2).min(1).values
        y = torch.exp(-0.5 * d2 / (sig * sig))
        near = d2 <= rn * rn
        ij = np.round(np.asarray(picks_crop)).astype(int)
        ok = ((ij >= 0) & (ij < crop)).all(1)
        if ok.any():
            flat = torch.as_tensor((ij[ok, 0] * crop + ij[ok, 1]) * crop + ij[ok, 2], device=dev)
            peak[flat] = True
            y[flat] = 1.0
    if len(held_crop):
        H = torch.as_tensor(np.asarray(held_crop, np.float32), device=dev)
        ign = torch.cdist(G, H).min(1).values <= rn
    if neg_crop is not None and len(neg_crop):
        N = torch.as_tensor(np.asarray(neg_crop, np.float32), device=dev)
        neg = (torch.cdist(G, N).min(1).values <= rn) & ~near
        y = y.masked_fill(neg, 0.0)                     # their target is 0 exactly (a neighbouring pick's tail is not)
    sh = (crop, crop, crop)
    return y.view(sh), peak.view(sh), near.view(sh), ign.view(sh), neg.view(sh)


def sample_batch(vols: list, g: np.random.Generator, batch: int, crop: int, diameter_px: float, dev, aug: bool = True):
    """Augmented crops: images (b, c, crop^3), heatmaps, peaks, near, unlabelled (valid, not near nor ignored nor a
    rejected candidate's), negatives (valid, near a rejected candidate: certain background)."""
    w = np.array([v.weight for v in vols], np.float64)
    which = g.choice(len(vols), batch, p=w / w.sum())
    u = torch.arange(crop, device=dev, dtype=torch.float32) - (crop - 1) / 2
    U = torch.stack(torch.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3)     # (crop^3, 3) z, y, x offsets
    ims, ys, pks, nrs, uns, negs = [], [], [], [], [], []
    reach = crop * 0.5 * math.sqrt(3) * (1 + SCALE_JITTER) + diameter_px
    for vi in which:
        V = vols[vi]
        shape = np.array(V.data.shape)
        if len(V.negatives) and g.random() < P_NEG:
            c = V.negatives[g.integers(len(V.negatives))] + g.uniform(-crop / 4, crop / 4, 3)
        elif len(V.picks) and g.random() < P_NEAR:
            c = V.picks[g.integers(len(V.picks))] + g.uniform(-crop / 4, crop / 4, 3)
        else:
            c = np.array([g.uniform(0, n - 1) for n in shape])
        L = random_map(g, aug)
        Lt = torch.as_tensor(L, dtype=torch.float32, device=dev)
        src = U @ Lt.T + torch.as_tensor(c, dtype=torch.float32, device=dev)           # (crop^3, 3) z, y, x
        valid = ((src >= 0) & (src <= torch.as_tensor(shape - 1, dtype=torch.float32, device=dev))).all(1)
        grid = (src / torch.as_tensor(np.maximum(shape - 1, 1), dtype=torch.float32, device=dev) * 2 - 1).flip(-1)
        chans = V.data[None] if V.extra is None else torch.cat([V.data[None], V.extra], 0)
        im = F.grid_sample(chans[None].float(), grid.view(1, crop, crop, crop, 3), mode="bilinear",
                           padding_mode="zeros", align_corners=True)[0]
        if aug:
            im[0] = im[0] * g.uniform(0.8, 1.2) + g.uniform(-0.2, 0.2)
            nz = g.uniform(0, 0.3)
            if nz > 0:
                # (seeded from g, drawn on the CPU: the same on every GPU model; ~3.5 % of a step's time measured)
                im[0] = im[0] + nz * gpu.randn(im[0].shape, int(g.integers(1 << 62)), im.device)
        Li = np.linalg.inv(L)

        def local(P):
            P = np.asarray(P, np.float64).reshape(-1, 3)
            if not len(P):
                return P
            P = P[np.linalg.norm(P - c, axis=1) <= reach]
            return (P - c) @ Li.T + (crop - 1) / 2
        s = float(np.cbrt(abs(np.linalg.det(L))))
        y, pk, nr, ig, ng = labels(local(V.picks), local(V.held), crop, diameter_px / s, dev, local(V.negatives))
        vv = valid.view(crop, crop, crop)
        ims.append(im)
        ys.append(y)
        pks.append(pk & vv)
        nrs.append(nr & vv & ~ig)
        ng = ng & vv & ~ig
        negs.append(ng)
        uns.append(vv & ~nr & ~ig & ~ng)
    return (torch.stack(ims), torch.stack(ys), torch.stack(pks), torch.stack(nrs), torch.stack(uns),
            torch.stack(negs))


# ---------------------------------------------------------------------------------------------- the losses
def _nn(r: torch.Tensor) -> torch.Tensor:
    """Kiryo's non-negative correction: r when r >= 0, else -r (its gradient pushes the negative risk back up)."""
    return r if float(r.detach()) >= 0 else -r


def focal_pu_loss(logit, y, peak, near, unl, prior: float, alpha: float = 2.0, beta: float = 4.0, neg=None):
    """CenterNet's penalty-reduced focal loss on the labelled neighbourhoods (per labelled peak) + the non-negative
    PU estimate of the negative risk on the unlabelled voxels, R_u - prior R_p (scaled to the same per-peak sums).
    neg: rejected candidates' voxels, certain background: the negative term at full weight, per labelled peak, never in
    the unlabelled estimate. Returns (loss, the PU negative risk before the correction)."""
    logit = logit.float()
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    lneg = -(p ** alpha) * F.logsigmoid(-logit).clamp_min(math.log(1e-4))        # called positive where it is not
    lpos = -((1 - p) ** alpha) * F.logsigmoid(logit).clamp_min(math.log(1e-4))
    n = peak.sum().clamp_min(1).float()
    around = near & ~peak
    lab = ((lpos * peak).sum() + (lneg * (1 - y) ** beta * around).sum()) / n
    if neg is not None and neg.any():
        lab = lab + (lneg * neg).sum() / n
    core = near & (y >= 0.5)
    if not unl.any():
        return lab, 0.0
    ru = (lneg * unl).sum() / unl.sum()
    rp = (lneg * core).sum() / core.sum().clamp_min(1) if core.any() else torch.zeros((), device=logit.device)
    r = ru - prior * rp
    return lab + _nn(r) * (unl.sum().float() / n), float(r.detach())


def mse_pu_loss(logit, y, peak, near, unl, prior: float, floor: float = 0.1, neg=None):
    """(y + floor)(p - y)^2 on the labelled neighbourhoods, floor p^2 on the unlabelled voxels PU-corrected
    (R_u - prior R_p, non-negative), both per voxel and weighted alike. neg: rejected candidates' voxels, floor p^2 at
    full weight (certain background), not in the unlabelled estimate."""
    p = torch.sigmoid(logit.float())
    lab = ((y + floor) * (p - y) ** 2 * near).sum() / near.sum().clamp_min(1)
    if neg is not None and neg.any():
        lab = lab + (floor * p * p * neg).sum() / near.sum().clamp_min(1)
    if not unl.any():
        return lab, 0.0
    ln = floor * p * p
    core = near & (y >= 0.5)
    ru = (ln * unl).sum() / unl.sum()
    rp = (ln * core).sum() / core.sum().clamp_min(1) if core.any() else torch.zeros((), device=logit.device)
    r = ru - prior * rp
    w = unl.sum().float() / near.sum().clamp_min(1).float()
    return lab + _nn(r) * w, float(r.detach())


def class_prior(vols: list, diameter_px: float, expected: list | None = None,
                factor: float = EXPECTED_FACTOR) -> float:
    """pi: the share of unlabelled voxels inside the core (y >= 0.5) of a particle nobody labelled: (expected
    particles - labelled) x core volume / unlabelled volume, over the training tomograms. expected: particles per
    tomogram (None: factor x its labelled picks)."""
    core_r = SIGMA_FRAC * diameter_px * math.sqrt(2 * math.log(2))
    core = 4 / 3 * math.pi * core_r ** 3
    near = 4 / 3 * math.pi * (NEAR_FRAC * diameter_px) ** 3
    n_unl, vol = 0.0, 0.0
    for i, v in enumerate(vols):
        n_lab = len(v.picks) + len(v.held)
        e = (expected[i] if expected is not None else factor * n_lab)
        n_unl += max(0.0, e - n_lab)
        vol += max(1.0, float(v.data.numel()) - n_lab * near)
    return float(np.clip(n_unl * core / max(vol, 1.0), 0.0, 0.2))


# ---------------------------------------------------------------------------------------------- training
def train(vols: list, diameter_px: float, steps: int = 1500, batch: int = BATCH, crop: int = CROP, lr: float = 1e-3,
          prior: float | None = None, loss: str = "focal", widths=WIDTHS, seed: int = 0, log=None,
          net: TomoUNet | None = None):
    """A TomoUNet trained on TrainVolumes (AdamW, one-cycle schedule, fp16 autocast on a GPU). Returns (network,
    info: steps, seconds, final loss, prior, parameters)."""
    dev = vols[0].data.device
    torch.manual_seed(seed)
    n_in = 1 + (0 if vols[0].extra is None else int(vols[0].extra.shape[0]))
    net = (net or TomoUNet(widths, n_in)).to(dev).train()
    g = np.random.default_rng(seed)
    pi = class_prior(vols, diameter_px) if prior is None else float(prior)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(steps, 2), pct_start=0.1)
    cuda = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    lf = focal_pu_loss if loss == "focal" else mse_pu_loss
    t0 = time.perf_counter()
    hist = []
    for it in range(steps):
        x, y, pk, nr, un, ng = sample_batch(vols, g, batch, crop, diameter_px, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
            logit = net(x)
        L, rneg = lf(logit, y, pk, nr, un, pi, neg=ng)
        opt.zero_grad(set_to_none=True)
        scaler.scale(L).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        hist.append(float(L.detach()))
        if log is not None and (it + 1) % max(1, steps // 10) == 0:
            log(f"[tomonet] step {it + 1}/{steps} loss {np.mean(hist[-max(1, steps // 10):]):.4f} PU negative risk "
                f"{rneg:.2e} ({time.perf_counter() - t0:.0f} s)")
    info = dict(steps=steps, train_seconds=round(time.perf_counter() - t0, 1), loss=round(float(np.mean(hist[-50:])), 5),
                prior=pi, parameters=n_parameters(net), loss_kind=loss, crop=crop, batch=batch)
    return net.eval(), info


# ---------------------------------------------------------------------------------------------- inference
def _tent(n: int, dev) -> torch.Tensor:
    i = torch.arange(n, device=dev, dtype=torch.float32)
    return (1 - (2 * (i + 0.5) / n - 1).abs()).clamp_min(1e-3)


def _starts(n: int, w: int, step: int) -> list:
    if n <= w:
        return [0]
    s = list(range(0, n - w + 1, step))
    if s[-1] != n - w:
        s.append(n - w)
    return s


@torch.no_grad()
def heatmap(net: TomoUNet, data: torch.Tensor, extra: torch.Tensor | None = None, window: int = WINDOW,
            overlap: float = 0.5, batch: int = 4) -> torch.Tensor:
    """P(particle centre) per voxel of a prepared tomogram: sliding windows (overlap 50 %), each weighted by a tent
    falling linearly to its edges; the volume zero-padded to at least one window and a multiple of the network's
    stride."""
    dev = data.device
    net = net.eval()
    x = data[None].float() if extra is None else torch.cat([data[None].float(), extra.float()], 0)
    shape = tuple(data.shape)
    m = net.stride
    win = [min(window, int(math.ceil(n / m)) * m) for n in shape]
    pad = [max(0, w - n) for n, w in zip(shape, win)]
    x = F.pad(x, (0, pad[2], 0, pad[1], 0, pad[0]))
    full = tuple(x.shape[1:])
    acc = torch.zeros(full, device=dev)
    wsum = torch.zeros(full, device=dev)
    wt = _tent(win[0], dev)[:, None, None] * _tent(win[1], dev)[None, :, None] * _tent(win[2], dev)[None, None, :]
    steps = [max(1, int(round(w * (1 - overlap)))) for w in win]
    boxes = [(a, b, c) for a in _starts(full[0], win[0], steps[0]) for b in _starts(full[1], win[1], steps[1])
             for c in _starts(full[2], win[2], steps[2])]
    cuda = dev.type == "cuda"
    for i in range(0, len(boxes), batch):
        bb = boxes[i:i + batch]
        xb = torch.stack([x[:, a:a + win[0], b:b + win[1], c:c + win[2]] for a, b, c in bb])
        with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
            pr = torch.sigmoid(net(xb).float())
        for (a, b, c), p in zip(bb, pr):
            acc[a:a + win[0], b:b + win[1], c:c + win[2]] += p * wt
            wsum[a:a + win[0], b:b + win[1], c:c + win[2]] += wt
    return (acc / wsum.clamp_min(1e-6))[:shape[0], :shape[1], :shape[2]]


def candidates(prob: torch.Tensor, min_dist_px: float, max_n: int = 5000, floor: float = FLOOR):
    """Local maxima of the heatmap (max pooling, then greedy NMS at min_dist_px: tomo_pick.peaks), sub-voxel
    positions (n, 3) (z, y, x) and their scores."""
    from .tomo_pick import peaks, subvoxel
    idx = peaks(prob, min_dist_px, max_n, floor)
    if not len(idx):
        return np.zeros((0, 3)), np.zeros(0, np.float32)
    s = prob[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy().astype(np.float32)
    return subvoxel(prob, idx), s


# ---------------------------------------------------------------------------------------------- thresholds
def match_scores(cand: np.ndarray, score: np.ndarray, pts: np.ndarray, within: float) -> np.ndarray:
    """For each point, the best candidate score within `within` (0 if none)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    if not len(pts) or not len(cand):
        return np.zeros(len(pts))
    from scipy.spatial import cKDTree
    t = cKDTree(np.asarray(cand, np.float64))
    out = np.zeros(len(pts))
    for i, nb in enumerate(t.query_ball_point(pts, within)):
        if nb:
            out[i] = float(np.max(np.asarray(score)[nb]))
    return out


def heldout_threshold(cand, score, held, within: float, recall: float = RECALL) -> float | None:
    """The score that keeps `recall` of the held-back picks (each scored by its best candidate within `within`);
    None without held-back picks."""
    s = match_scores(cand, score, held, within)
    if not len(s):
        return None
    return float(max(np.quantile(s, 1 - recall), FLOOR))


def fdr_threshold(real: np.ndarray, null: np.ndarray, q: float = 0.1, ratio: float = 1.0):
    """The lowest score t whose q-value (min over t' <= t... of null(>= t') x ratio / real(>= t')) is <= q, from the
    candidate scores of the tomograms (real) and of their phase-randomised copies (null; ratio = real volume / null
    volume). Returns (t or None when no score qualifies, curve dict(score, fdr, q) for the summary)."""
    r = np.sort(np.asarray(real, np.float64))[::-1]
    nl = np.sort(np.asarray(null, np.float64))
    if not len(r):
        return None, dict(score=[], fdr=[], q=[])
    n_null = (len(nl) - np.searchsorted(nl, r, side="left")) * ratio
    fdr = n_null / np.arange(1, len(r) + 1)
    qv = np.minimum.accumulate(fdr[::-1])[::-1]
    ok = np.flatnonzero(qv <= q)
    t = float(r[ok[-1]]) if len(ok) else None
    k = np.unique(np.linspace(0, len(r) - 1, min(len(r), 60)).astype(int))
    return t, dict(score=[round(float(x), 4) for x in r[k]], fdr=[round(float(x), 4) for x in fdr[k]],
                   q=[round(float(x), 4) for x in qv[k]])


# ---------------------------------------------------------------------------------------------- save / load
def save(net: TomoUNet, path: str, **info):
    sd = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}
    torch.save(dict(model=sd, widths=net.widths, n_in=net.n_in, **info), path)


def load(path: str, device=None) -> tuple[TomoUNet, dict]:
    from .safeload import torch_load
    d = torch_load(path)
    net = TomoUNet(tuple(d["widths"]), int(d.get("n_in", 1)))
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in d["model"].items()})
    info = {k: v for k, v in d.items() if k not in ("model",)}
    return net.to(device or "cpu").eval(), info


# ---------------------------------------------------------------------------------------------- scoring
def precision_recall(truth: np.ndarray, got: np.ndarray, within: float):
    """Recall (truth with a pick within), precision (picks with a truth within), F1, with one-to-one matching
    (greedy by distance: a pick counts for one truth only)."""
    T = np.asarray(truth, np.float64).reshape(-1, 3)
    G = np.asarray(got, np.float64).reshape(-1, 3)
    if not len(T) or not len(G):
        return dict(recall=0.0, precision=0.0, f1=0.0, tp=0, picks=len(G), truth=len(T))
    from scipy.spatial import cKDTree
    pairs = cKDTree(G).sparse_distance_matrix(cKDTree(T), within, output_type="ndarray")
    used_g, used_t, tp = set(), set(), 0
    for k in np.argsort(pairs["v"]):
        i, j = int(pairs["i"][k]), int(pairs["j"][k])
        if i in used_g or j in used_t:
            continue
        used_g.add(i)
        used_t.add(j)
        tp += 1
    r, p = tp / len(T), tp / len(G)
    return dict(recall=round(r, 4), precision=round(p, 4), f1=round(2 * r * p / max(r + p, 1e-9), 4), tp=tp,
                picks=len(G), truth=len(T))

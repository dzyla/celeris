# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The learned particle picker's network, input and training (the DeepPick job: deeppick.py).

A U-Net on the micrograph scaled so the particle diameter is NPX pixels, one logit per pixel. Positive-unlabelled, with
explicit negatives where they are known. A pretrained general model ships with the package (picknet.pt); a job can
pick with it as it is, or fine-tune it on the user's particles in a minute. See docs/picking-benchmark.md.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import gpu
from . import picking as pk
from .preprocess import _grid, crop_half

NPX = 24                    # working pixels per particle diameter of the general model. Its original measurement (AP
                            # by npx 16 / 24 / 32) ran through a benchmark script that forced 16;
                            # measured again the best npx varies by set (14 - 20 on T20S / our tuning set, 28
                            # on CryoPPP 10017), and no label-free statistic of the score map chooses it
WEIGHTS = os.path.join(os.path.dirname(__file__), "picknet.pt")
POS_FRAC, RING_FRAC, NEG_FRAC = 0.2, 0.5, 0.25   # x diameter: positive disk, left out to, explicit negative disk
STRIDE = 16                 # the network's input size must be a multiple of this
TRAIN_CACHE_BYTES = 128 << 20  # excess training maps stay on the host; only their random crops go to the GPU


# ---------------------------------------------------------------------------------------------- the input
def prepare(mic: torch.Tensor, apix: float, diameter_a: float, ctf=None, optics=None, dark: bool = True,
            npx: int = NPX, whiten: bool = False) -> tuple[torch.Tensor, pk.WorkApix]:
    """Micrograph at diameter / npx per pixel, phase-flipped (when a CTF is given), particles white, band-passed
    above 4 diameters, normalised by its median and MAD and clipped: (image, its pixel size: a picking.WorkApix)."""
    ny, nx = mic.shape
    wa = max(apix, diameter_a / npx)
    my = min(int(round(ny * apix / wa / 2)) * 2, ny // 2 * 2)    # (never past the image: an odd 511 at its own
    mx = min(int(round(nx * apix / wa / 2)) * 2, nx // 2 * 2)    # sampling rounded to 512, which crop_half cannot make)
    wa = pk.WorkApix(apix * ny / my, apix * nx / mx)
    Fm = crop_half(torch.fft.rfft2(mic.float(), norm="forward"), my, mx)
    if ctf is not None and optics is not None and not getattr(optics, "no_ctf", False):
        Fm = Fm * pk.ctf_sign(my, mx, wa, ctf.defocus_u, ctf.defocus_v, ctf.angle, optics, mic.device,
                            getattr(ctf, "phase_shift", 0.0) or 0.0)
    ky, kx = _grid(my, mx, wa, mic.device)
    k2 = ky * ky + kx * kx
    Fm = Fm * (1 - torch.exp(-k2 * (4 * diameter_a) ** 2)) * (-1.0 if dark else 1.0)
    Fm[0, 0] = 0
    if whiten:
        r = torch.sqrt(k2) * wa * min(my, mx)
        b = r.round().long().clamp_max(min(my, mx) // 2)
        p = torch.zeros(b.max() + 1, device=mic.device).index_add_(0, b.flatten(), (Fm.abs() ** 2).flatten())
        n = torch.zeros(b.max() + 1, device=mic.device).index_add_(0, b.flatten(), torch.ones_like(k2).flatten())
        Fm = Fm / torch.sqrt((p / n.clamp_min(1)).clamp_min(1e-20))[b]
    img = torch.fft.irfft2(Fm, s=(my, mx), norm="forward")
    return normalise(img), wa


def normalise(img: torch.Tensor) -> torch.Tensor:
    s = img.flatten()[:: max(1, img.numel() // 200000)]
    med = s.median()
    mad = (s - med).abs().median() * 1.4826 + 1e-9
    return ((img - med) / mad).clamp(-8, 8)


# ---------------------------------------------------------------------------------------------- the network
class _Res(nn.Module):
    def __init__(self, i, o, groups=8):
        super().__init__()
        self.a, self.b = nn.Conv2d(i, o, 3, padding=1), nn.Conv2d(o, o, 3, padding=1)
        self.na, self.nb = nn.GroupNorm(min(groups, o), o), nn.GroupNorm(min(groups, o), o)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x):
        y = F.silu(self.na(self.a(x)), inplace=True)
        y = self.nb(self.b(y))
        y.add_(self.skip(x))
        return F.silu(y, inplace=True)


class PickNet(nn.Module):
    """U-Net, 4 poolings: receptive field ~180 px (~7.5 diameters at NPX 24), so a pick sees the carbon edge beside it."""

    def __init__(self, widths=(32, 48, 64, 96, 128), n_in: int = 1):
        super().__init__()
        self.widths = tuple(widths)
        w = widths
        self.enc = nn.ModuleList([_Res(n_in if i == 0 else w[i - 1], w[i]) for i in range(len(w))])
        self.dec = nn.ModuleList([_Res(w[i + 1] + w[i], w[i]) for i in reversed(range(len(w) - 1))])
        self.head = nn.Conv2d(w[0], 1, 1)
        nn.init.constant_(self.head.bias, -3.0)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for d in self.dec:
            s = skips.pop()
            x = torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1)
            del s                      # release the skip and old decoder input before the residual block runs
            x = d(x)
        return self.head(x)[:, 0]


def pad_to(img: torch.Tensor, m: int = STRIDE):
    h, w = img.shape[-2:]
    ph, pw = (m - h % m) % m, (m - w % m) % m
    return F.pad(img, (0, pw, 0, ph), mode="reflect" if max(ph, pw) < min(h, w) else "replicate"), (h, w)


@torch.no_grad()
def score_map(net: PickNet, img: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Probability per pixel of the prepared image, lightly smoothed (one speckle pixel makes no pick)."""
    x, (h, w) = pad_to(img[None, None].float())
    with torch.autocast(img.device.type, dtype=torch.float16, enabled=img.device.type == "cuda"):
        lg = net(x)[0, :h, :w].float()
    if smooth > 0:
        r = int(math.ceil(2.5 * smooth))
        g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=lg.device).float() / smooth) ** 2)
        g = g / g.sum()
        lg = F.conv2d(F.pad(lg[None, None], (r, r, 0, 0), mode="replicate"), g[None, None, None, :])
        lg = F.conv2d(F.pad(lg, (0, 0, r, r), mode="replicate"), g[None, None, :, None])[0, 0]
    return torch.sigmoid(lg)


SCALES = (16, 20, 24, 28)   # working pixels per diameter averaged by score_map_multi (DeepPick multiscale on, trained)
GENERAL_SCALES = (20, 24, 28, 34, 40)   # ... for the general model as it is: mean AP on the five development entries
                            # of the picker benchmark (3 seeds, spacing 0.35) .471 vs .455 at SCALES
                            # (16 - 40: .469)


def score_map_multi(net: PickNet, mic: torch.Tensor, apix: float, diameter_a: float, ctf, optics, dark: bool,
                    base: torch.Tensor, npxs=SCALES) -> torch.Tensor:
    """The probability averaged over working scales, each map resampled to `base`'s grid (the image prepared at NPX,
    which the candidates and their statistics use). The general model's best scale differs by data set (14 - 20 pixels
    per diameter on T20S and one of our data sets, 28 on CryoPPP 10017) and no label-free statistic chooses it; the average
    was never worse than NPX alone on six tuning pairs (mean +.11 AP) and held out +.035 bgal, +.029 / +.12 (shipped /
    leave-one-out) on our set, +.005 HCN1 10081, +.016 10345, at ~3 x the scoring time (docs/picking-benchmark.md)."""
    acc = None
    for n in npxs:
        if n == NPX:
            p = score_map(net, base)
        else:
            img, _ = prepare(mic, apix, diameter_a, ctf, optics, dark, npx=n)
            p = score_map(net, img)
            if p.shape != base.shape:
                p = F.interpolate(p[None, None], size=tuple(base.shape), mode="bilinear", align_corners=False)[0, 0]
        acc = p if acc is None else acc + p
    return acc / len(npxs)


def candidates(prob: torch.Tensor, img: torch.Tensor, wa: float, diameter_a: float, min_dist_frac: float = 0.5,
               keep_maps: bool = False) -> pk.Candidates:
    """Local maxima of the probability map with the blob picker's features (picking._candidates)."""
    dev, (h, w) = img.device, img.shape
    yy = (torch.arange(h, device=dev) - h // 2).float()[:, None] * wa
    xx = (torch.arange(w, device=dev) - w // 2).float()[None, :] * wa
    rr = torch.sqrt(yy * yy + xx * xx)
    win = (rr <= 0.7 * diameter_a).float()
    nwin = float(win.sum())
    Fi = torch.fft.rfft2(img)
    mu = pk._conv(Fi, win, (h, w)) / nwin
    var = (pk._conv(torch.fft.rfft2(img * img), win, (h, w)) / nwin - mu * mu).clamp_min(1e-6)
    return pk._candidates(img, Fi, prob, var, rr, wa, diameter_a, min_dist_frac, keep_maps)


# ---------------------------------------------------------------------------------------------- the labels
LAB_UNL, LAB_POS, LAB_IGN, LAB_NEG, LAB_OUT = 0, 1, 2, 3, 4


def _stamp(lab: np.ndarray, xy_px: np.ndarray, r: float, value: int, only_if=None):
    h, w = lab.shape
    R = int(math.ceil(r))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    m = yy * yy + xx * xx <= r * r + 1e-6
    oy, ox = yy[m], xx[m]
    c = np.round(xy_px).astype(int)
    chunk = max(1, (1 << 18) // max(1, len(oy)))
    for i in range(0, len(c), chunk):
        cc = c[i:i + chunk]
        Y, X = (cc[:, 1:2] + oy[None]).ravel(), (cc[:, 0:1] + ox[None]).ravel()
        ok = (Y >= 0) & (Y < h) & (X >= 0) & (X < w)
        Y, X = Y[ok], X[ok]
        if only_if is not None:
            k = lab[Y, X] == only_if
            Y, X = Y[k], X[k]
        lab[Y, X] = value


def label_map(shape, wa: float, diameter_a: float, pos_a: np.ndarray, neg_a: np.ndarray | None = None,
              bounds_a: tuple | None = None, ignore_a: np.ndarray | None = None) -> np.ndarray:
    """uint8 map on the prepared grid: unlabelled 0, positive 1 (disk POS_FRAC x diameter), left out 2 (the ring up to
    RING_FRAC x diameter around a positive: the particle's body - FilamentNet's lesson), explicit negative 3 (disk
    NEG_FRAC x diameter at a known non-particle), outside 4 (padded border, half a diameter from the edge)."""
    lab = np.zeros(shape, np.uint8)
    p = pk.xy_to_px(np.asarray(pos_a, np.float64).reshape(-1, 2), wa)
    if len(p):
        _stamp(lab, p, RING_FRAC * diameter_a / wa, LAB_IGN)
    if ignore_a is not None and len(ignore_a):
        _stamp(lab, pk.xy_to_px(np.asarray(ignore_a, np.float64).reshape(-1, 2), wa),
               RING_FRAC * diameter_a / wa, LAB_IGN)
    if neg_a is not None and len(neg_a):
        _stamp(lab, pk.xy_to_px(np.asarray(neg_a, np.float64).reshape(-1, 2), wa), NEG_FRAC * diameter_a / wa, LAB_NEG, only_if=LAB_UNL)
    if len(p):
        _stamp(lab, p, max(1.0, POS_FRAC * diameter_a / wa), LAB_POS)
    e = int(math.ceil(0.5 * diameter_a / wa))
    h, w = shape
    wx = getattr(wa, "x", wa)
    x0, x1, y0, y1 = (0.0, w * wx, 0.0, h * wa) if bounds_a is None else bounds_a
    # (clamped: an end below 0 counted from the far edge and marked rows / columns outside the bounds inside)
    ya, yb = min(max(int(y0 / wa) + e, 0), h), min(max(int(y1 / wa) - e, 0), h)
    xa, xb = min(max(int(x0 / wx) + e, 0), w), min(max(int(x1 / wx) - e, 0), w)
    out = np.ones(shape, bool)
    out[ya:yb, xa:xb] = False
    lab[out] = LAB_OUT
    return lab


@dataclass
class Sample:
    img: torch.Tensor           # prepared image, host or device
    lab: torch.Tensor           # label_map, on the same device as img
    prior: float                # true positive pixels / valid pixels of this micrograph's set
    weight: float = 1.0
    bounds: tuple | None = None  # the micrograph's real area (x0, x1, y0, y1) in img's pixels (raw_bounds)


def set_prior(samples_labels, expected_factor: float = 1.25) -> float:
    """Class prior of a set: positive pixels x expected_factor / all usable pixels (a curated set misses some)."""
    n_pos = sum(int((l == LAB_POS).sum()) for l in samples_labels)
    n_use = sum(int((l != LAB_OUT).sum()) for l in samples_labels)
    return float(np.clip(expected_factor * n_pos / max(n_use, 1), 1e-4, 0.5))


# ---------------------------------------------------------------------------------------------- the loss
def bce_risk(logit, lab, w_neg: float = 1.0):
    """Positives against everything unlabelled, half the weight each: unlabelled treated as background. The curated
    sets miss few particles at this class balance; the scale of the output is fixed afterwards by calibration."""
    pos, unl, neg = lab == LAB_POS, lab == LAB_UNL, lab == LAB_NEG
    lp, ln = F.softplus(-logit), F.softplus(logit)
    loss = 0.5 * (lp * pos).sum() / pos.sum().clamp_min(1) + 0.5 * (ln * unl).sum() / unl.sum().clamp_min(1)
    if w_neg > 0:
        loss = loss + w_neg * 0.5 * (ln * neg).sum() / neg.sum().clamp_min(1)
    return loss, 0.0


def pu_risk(logit, lab, prior, w_neg: float = 1.0, beta: float = 0.0):
    """Non-negative PU risk (Kiryo et al. 2017, logistic loss), crop by crop with its set's prior, + the explicit
    negatives' loss. prior: (n,) per crop."""
    pos = lab == LAB_POS
    unl = lab == LAB_UNL
    neg = lab == LAB_NEG
    lp = F.softplus(-logit)              # positives called positive
    ln = F.softplus(logit)               # anything called negative
    n = logit.shape[0]
    pi = prior.view(n, 1, 1)
    # pooled over the batch with per-pixel prior weight: a batch mean of the crop-wise risks is noisy on sparse sets
    np_ = pos.sum().clamp_min(1)
    nu = unl.sum().clamp_min(1)
    rp = (lp * pos * pi).sum() / np_
    rpn = (ln * pos * pi).sum() / np_
    run = (ln * unl).sum() / nu
    r_neg = run - rpn
    loss = torch.where(r_neg >= -beta, rp + r_neg, -r_neg)
    if w_neg > 0:
        loss = loss + w_neg * (ln * neg).sum() / neg.sum().clamp_min(1)
    return loss, r_neg.detach()


# ---------------------------------------------------------------------------------------------- training
def _batch(samples, weights, g, batch, crop, jitter, dev, aug=True, return_geometry=False):
    """Random crops, any rotation, a scale within jitter, mirrored: (images (b, 1, c, c), labels (b, c, c), prior (b))."""
    idx = torch.multinomial(weights, batch, replacement=True, generator=g).tolist()
    ims, labs, pri, geometry = [], [], [], []
    for i in idx:
        s = samples[i]
        h, w = s.img.shape
        scale = float(torch.empty(1).uniform_(1 - jitter, 1 + jitter, generator=g)) if aug and jitter else 1.0
        size = int(math.ceil(crop * scale * 1.45))   # room for any rotation
        size = min(size, h, w)
        y0 = int(torch.randint(h - size + 1, (1,), generator=g))
        x0 = int(torch.randint(w - size + 1, (1,), generator=g))
        im = s.img[y0:y0 + size, x0:x0 + size].to(device=dev, dtype=torch.float32)
        la = s.lab[y0:y0 + size, x0:x0 + size].to(device=dev, dtype=torch.float32)
        ang = float(torch.rand(1, generator=g)) * 2 * math.pi if aug else 0.0
        c, sn = math.cos(ang), math.sin(ang)
        k = crop * scale / size
        th = torch.tensor([[k * c, -k * sn, 0.0], [k * sn, k * c, 0.0]], device=dev)[None]
        grid = F.affine_grid(th, (1, 1, crop, crop), align_corners=False)
        a = F.grid_sample(im[None, None], grid, mode="bilinear", padding_mode="reflection", align_corners=False)[0, 0]
        # Padding is outside the usable micrograph, rather than unlabelled background.
        l = F.grid_sample((la - LAB_OUT)[None, None], grid, mode="nearest", padding_mode="zeros",
                          align_corners=False)[0, 0] + LAB_OUT
        flipped = bool(aug and torch.rand(1, generator=g) < 0.5)
        if flipped:
            a, l = a.flip(1), l.flip(1)
        if aug:                                      # contrast and noise: other doses, ice, detectors
            a = a * float(torch.empty(1).uniform_(0.7, 1.3, generator=g))
            nz = float(torch.empty(1).uniform_(0.0, 0.5, generator=g))
            a = a + nz * gpu.randn(a.shape, g, a.device)       # (g on the CPU: the same on every GPU model)
        ims.append(a)
        labs.append(l)
        pri.append(s.prior)
        if return_geometry:
            geometry.append((i, y0, x0, size, grid, ang, scale, flipped))
    result = torch.stack(ims)[:, None], torch.stack(labs).round().long(), torch.tensor(pri, device=dev, dtype=torch.float32)
    return (*result, geometry) if return_geometry else result


def train(samples: list, net: PickNet | None = None, steps: int = 2000, batch: int = 16, crop: int = 128, lr: float = 1e-3,
          w_neg: float = 1.0, jitter: float = 0.2, seed: int = 0, log=print, loss_kind: str = "pu", device=None) -> PickNet:
    """Trains (or fine-tunes) on Samples; each micrograph drawn by its weight (a set's weights sum to the same)."""
    dev = torch.device(device) if device is not None else samples[0].img.device
    torch.manual_seed(seed)
    net = (net or PickNet()).to(dev).train()
    g = torch.Generator().manual_seed(seed)
    weights = torch.tensor([s.weight for s in samples], dtype=torch.float64)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    t0 = time.perf_counter()
    for it in range(steps):
        x, lab, pri = _batch(samples, weights, g, batch, crop, jitter, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logit = net(x)
        loss, rneg = bce_risk(logit.float(), lab, w_neg) if loss_kind == "bce" else pu_risk(logit.float(), lab, pri, w_neg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if (it + 1) % max(1, steps // 10) == 0:
            pu = f" negative risk {float(rneg):.4f}" if loss_kind != "bce" else ""     # (a PU term: always 0 with BCE)
            el = time.perf_counter() - t0
            log(f"[picknet] {loss_kind.upper() if loss_kind == 'bce' else 'nnPU'} training: step {it + 1}/{steps} loss "
                f"{float(loss.detach()):.4f}{pu} ({el:.0f} s, ~{el / (it + 1) * (steps - it - 1) / 60:.1f} min left)")
    return net.eval()


HOLD_BACK = 0.1             # positives kept out of fine-tuning: where they score sets the job's threshold
RECALL = 0.95               # of those held back the threshold keeps (2D classes clean up after it)
GENERAL_THRESHOLD = 0.15    # the general model as it is. Trained with the GE-binomial criterion its probabilities
                            # sit near the class prior, so its best cut is lower than the BCE network's 0.3: kept F1 on
                            # the five development entries of the picker benchmark (GENERAL_SCALES,
                            # spacing 0.35; 3 seeds) .507 at 0.15 (.500 at 0.12 and 0.2, .458 at 0.3); the shipped seed
                            # .504 at 0.15; the earlier BCE network (before 0.4.4) .497 at 0.3
TRAINED_FALLBACK_THRESHOLD = 0.3   # a trained network (BCE / nnPU) with no held-back positive to set its threshold
                            # (one or two positives given, all trained on): the earlier BCE general model's threshold,
                            # as before 0.4.4 - GENERAL_THRESHOLD is the GE-trained general model's and lower
GENERAL_MIN_DIST = 0.35     # x diameter: the general model's candidates this far apart (DeepPick min_dist_frac auto).
                            # Mean AP on the development entries .455 vs .443 at 0.5 (3 seeds); Extract's duplicate rule
                            # (half a diameter) changes the kept F1 by <= .005

# The loss (DeepPick `loss`). Trained-picker experiments (docs/picking-benchmark.md; 5 sets, 2 draws): nnPU
# (pu_risk) with the class prior from the true particles per micrograph gained over BCE (bce_risk) at 200 positives on
# every set (+.014 - +.072 AP) and at 1000 on 4 of 5 (+.018 - +.048), was mixed at 50 (-.068 - +.050) and lost with
# every particle labelled (-.014 - -.094: the prior then counts particles already labelled). So auto takes nnPU only
# for PU_POSITIVES labels covering under PU_COVERAGE of the particles on their micrographs.
LOSSES = ("auto", "bce", "nnpu")
PU_POSITIVES = (100, 1000)  # labelled particles (all given, held-back ones too) for which auto may choose nnPU
PU_COVERAGE = 0.5           # labelled per training micrograph / expected particles per micrograph: below it nnPU


def choose_loss(loss: str, n_labelled: int, n_mics: int, expected: float = 0.0) -> tuple[str, str]:
    """The loss a training uses: ("bce" | "nnpu" | "estimate", why). "estimate": the expected particles per micrograph
    are needed first (auto in nnPU's range of labels, or nnpu asked for, without the user's number) - fine_tune trains
    with BCE, estimates them from that network (estimate_expected) and asks again with the estimate."""
    loss = (loss or "auto").lower()
    if loss not in LOSSES:
        raise ValueError(f"loss {loss!r}: one of {', '.join(LOSSES)}")
    if loss == "bce":
        return "bce", "set to bce"
    if loss == "auto" and not PU_POSITIVES[0] <= n_labelled <= PU_POSITIVES[1]:
        return "bce", (f"{n_labelled:,} good particles: nnPU is chosen only for {PU_POSITIVES[0]:,} - "
                       f"{PU_POSITIVES[1]:,} (fewer: no gain measured; more: the labels are near complete)")
    if not expected or expected <= 0:
        return "estimate", "the particles per micrograph are not known: estimated first"
    cover = n_labelled / max(n_mics, 1) / expected
    if loss == "nnpu":
        return "nnpu", f"set to nnpu ({cover:.0%} of the expected particles labelled on the training micrographs)"
    if cover < PU_COVERAGE:
        return "nnpu", (f"{n_labelled / max(n_mics, 1):.1f} labelled per training micrograph of ~{expected:.0f} expected "
                        f"({cover:.0%}): the labels are sparse, nnPU")
    return "bce", (f"{n_labelled / max(n_mics, 1):.1f} labelled per training micrograph of ~{expected:.0f} expected "
                   f"({cover:.0%}): the labels are near complete, BCE")


def disk_pixels(r: float) -> int:
    R = int(math.ceil(r))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    return int((yy * yy + xx * xx <= r * r + 1e-6).sum())


def set_priors(samples: list, expected: float, diam: float, was: list):
    """nnPU's class prior per training micrograph: expected particles x positive-disk pixels / its usable pixels (the
    share of usable pixels that lie in a particle's positive disk; trained_arms' "marginal" prior). was: each sample's
    pixel size."""
    for s, wa in zip(samples, was):
        dpx = disk_pixels(max(1.0, POS_FRAC * diam / wa))
        use = float((s.lab != LAB_OUT).sum())
        s.prior = float(np.clip(expected * dpx / max(use, 1.0), 1e-4, 0.5))


LOAD_LOG_S = 30.0           # seconds between progress lines while training_set reads the micrographs


def raw_bounds(mic, apix: float, wa) -> tuple:
    """The raw micrograph's real area (picking.valid_bounds: its padded border left out) in the pixels of its prepared
    image (pixel size wa), (x0, x1, y0, y1) floats. On the prepared image itself valid_bounds finds no border: the
    filters leave no constant rows (a micrograph padded by 40 - 200 px read (0, n, 0, n) after prepare)."""
    x0, x1, y0, y1 = pk.valid_bounds(mic)
    wx = float(getattr(wa, "x", wa))
    return x0 * apix / wx, x1 * apix / wx, y0 * apix / float(wa), y1 * apix / float(wa)


def training_set(get_mic, train_ids, pos: dict, neg: dict, diam: float, optics, dark: bool, seed: int, dev, log=None):
    """The prepared training micrographs with their labels (Sample, prior 0), the held-back positives (pixel size, xy A)
    per micrograph and the counts (positives trained on, negatives). log: a progress line every LOAD_LOG_S while the
    micrographs are read (thousands of them from a spinning disk took minutes with nothing in the log)."""
    dev = torch.device(dev)
    rng = np.random.default_rng(seed)
    samples, held, n_pos, n_neg = [], [], 0, 0
    resident = 0
    t0 = t_log = time.time()
    if log is not None and len(train_ids) > 20:
        log(f"[deeppick] reading the {len(train_ids):,} training micrographs (Training micrographs caps their number)")
    backs = {}                                       # held back per micrograph (the same draws, in the same order)
    for m in train_ids:
        backs[m] = rng.random(len(np.asarray(pos[m]).reshape(-1, 2))) < HOLD_BACK
    if backs and not any((~b).any() for b in backs.values()):   # every positive drawn back (one or two given): train
        backs = {m: np.zeros_like(b) for m, b in backs.items()}  # on them, none held (threshold: the general rule)
    for i, m in enumerate(train_ids):
        if log is not None and i and time.time() - t_log >= LOAD_LOG_S:
            t_log, el = time.time(), time.time() - t0
            log(f"[deeppick] training micrographs read: {i:,} of {len(train_ids):,}, "
                f"~{el / i * (len(train_ids) - i) / 60:.0f} min left")
        mic, apix, ctf = get_mic(m)
        mic = mic.to(dev)
        img, wa = prepare(mic, apix, diam, ctf, optics, dark)
        p = np.asarray(pos[m], np.float64).reshape(-1, 2)
        back = backs[m]
        bounds = tuple(v * apix for v in pk.valid_bounds(mic))
        lab = label_map(img.shape, wa, diam, p[~back], neg.get(m), bounds, ignore_a=p[back])
        nbytes = img.numel() * 2 + lab.nbytes
        storage = dev if resident + nbytes <= TRAIN_CACHE_BYTES else torch.device("cpu")
        resident += nbytes if storage == dev else 0
        samples.append(Sample(img.to(device=storage, dtype=torch.float16),
                              torch.as_tensor(lab, device=storage), 0.0, 1.0 / len(train_ids),
                              bounds=raw_bounds(mic, apix, wa)))
        held.append((wa, p[back]))
        del mic, img
        n_pos += int((~back).sum())
        n_neg += len(neg.get(m, ()))
    return samples, held, n_pos, n_neg


def held_back_threshold(net, samples, held, diam: float, dev, n_neg: int) -> float:
    """The automatic threshold: RECALL of the held-back positives' scores (max within the positive disk) lie above it;
    at most 0.5 without negatives (nothing labelled wrong: the held-back positives and the background both score high)."""
    sc = []
    for sample, (wa, xy) in zip(samples, held):
        if len(xy):
            img = sample.img.to(device=dev, dtype=torch.float32)
            prob = score_map(net, img)
            ij = np.round(pk.xy_to_px(xy, wa)).astype(int)
            r = max(1, int(round(POS_FRAC * diam / wa)))
            v = F.max_pool2d(prob[None, None], 2 * r + 1, 1, r)[0, 0]
            sc.append(v[ij[:, 1].clip(0, img.shape[0] - 1), ij[:, 0].clip(0, img.shape[1] - 1)].cpu().numpy())
    th = float(np.quantile(np.concatenate(sc), 1 - RECALL)) if sc else TRAINED_FALLBACK_THRESHOLD
    if not n_neg:
        th = min(th, 0.5)
    return float(np.clip(th, 0.02, 0.95))


ESTIMATE_MICS = 20          # micrographs estimate_expected counts on


def _logit(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-7, 1 - 1e-7)
    return torch.log(p / (1 - p))


@torch.no_grad()
def labelled_share(net, samples, held, diam: float, dev, boot: int = 2000) -> tuple[float, float, dict]:
    """Elkan & Noto (2008) on a network trained by bce_risk (labelled against unlabelled, half weight each): its logit
    less log(unlabelled / labelled pixels) is the logit of P(labelled | x); c = the mean of that at the held-back
    positives (true particles the training never saw) = the share of particles that are labelled. (shift, c, info):
    info n_held (held-back particles scored) and, from 2 of them, c_lo / c_hi = the 95 % bootstrap interval of c over
    the held-back particles (10 % of the positives: ~10 of 100, so c - and the count - can be uncertain by 2x)."""
    n_p = sum(int((s.lab == LAB_POS).sum()) for s in samples)
    n_u = sum(int((s.lab == LAB_UNL).sum()) for s in samples)
    shift = math.log(max(n_u, 1) / max(n_p, 1))
    f = []
    for s, (wa, xy) in zip(samples, held):
        if len(xy):
            lg = _logit(score_map(net, s.img.to(device=dev, dtype=torch.float32)))
            r = max(1, int(round(POS_FRAC * diam / wa)))
            v = F.max_pool2d(lg[None, None], 2 * r + 1, 1, r)[0, 0]
            ij = np.round(pk.xy_to_px(xy, wa)).astype(int)
            f.append(v[ij[:, 1].clip(0, v.shape[0] - 1), ij[:, 0].clip(0, v.shape[1] - 1)].cpu().double().numpy())
    f = np.concatenate(f) if f else np.zeros(0)
    pl = 1 / (1 + np.exp(-(f - shift)))
    c = float(np.mean(pl)) if len(f) else 0.0
    info = dict(n_held=int(len(f)))
    if len(f) >= 2:
        cs = pl[np.random.default_rng(0).integers(0, len(f), (boot, len(f)))].mean(1)
        info.update(c_lo=float(np.quantile(cs, 0.025)), c_hi=float(np.quantile(cs, 0.975)))
    return shift, c, info


@torch.no_grad()
def _peaks_labelled(net, images: list, shift: float, diam: float, dev) -> list:
    """P(labelled | peak) of each local maximum (at least half a diameter apart, inside the usable area) per image."""
    out = []
    for it in images[:ESTIMATE_MICS]:
        img, wa = it[0], it[1]
        img = img.to(device=dev, dtype=torch.float32)
        prob = score_map(net, img)
        cd = candidates(prob, img, wa, diam, 0.5)
        b = it[2] if len(it) > 2 and it[2] is not None else None
        x0, x1, y0, y1 = b if b is not None else pk.valid_bounds(img)   # (on a prepared image: no border found)
        e = 0.5 * diam / float(wa)
        px = pk.xy_to_px(cd.xy_a, wa)
        ok = (px[:, 0] >= x0 + e) & (px[:, 0] < x1 - e) & (px[:, 1] >= y0 + e) & (px[:, 1] < y1 - e)
        q = np.clip(cd.score[ok].astype(np.float64), 1e-7, 1 - 1e-7)
        out.append(1 / (1 + np.exp(-(np.log(q / (1 - q)) - shift))))
    return out


def _count(peaks: list, c: float) -> float:
    return float(np.mean([np.minimum(1.0, pl / c).sum() for pl in peaks])) if peaks and c > 0 else 0.0


def estimate_expected(net, images: list, shift: float, c: float, diam: float, dev) -> float:
    """Particles per micrograph by Elkan & Noto (2008) at the network's peaks: each local maximum (at least half a
    diameter apart, inside the usable area) counts min(1, P(labelled | peak) / c) (labelled_share); the mean over the
    prepared images [(image, pixel size)]. Measured on the benchmark sets against the truth: docs/picking-benchmark.md."""
    return _count(_peaks_labelled(net, images, shift, diam, dev), c) if c > 0 else 0.0


def estimate_interval(net, images: list, shift: float, c: float, share: dict, diam: float, dev) -> tuple:
    """estimate_expected and its 95 % interval from labelled_share's interval of c (the count falls as c rises):
    (count, low, high); low / high None without an interval (fewer than 2 held-back particles)."""
    if not c > 0:
        return 0.0, None, None
    peaks = _peaks_labelled(net, images, shift, diam, dev)
    if "c_lo" not in share:
        return _count(peaks, c), None, None
    return _count(peaks, c), _count(peaks, share["c_hi"]), _count(peaks, max(share["c_lo"], 1e-9))


WIDE_INTERVAL = 2.0          # an estimate whose 95 % interval spans more than this factor is said to be uncertain
FEW_HELD = 5                 # ... as is one resting on fewer held-back particles


def interval_note(n_held: int, lo, hi) -> str:
    """'' or why the estimated count is uncertain (loss_why, log)."""
    if lo is None or hi is None:
        return f"the count rests on {n_held} held-back particle{'s' * (n_held != 1)}, no interval"
    if n_held < FEW_HELD or hi > WIDE_INTERVAL * max(lo, 1e-9):
        return (f"uncertain: {n_held} held-back particles, 95 % interval {lo:.0f} - {hi:.0f} per micrograph; give "
                "Expected particles per micrograph if you know it")
    return ""


def fine_tune(net, get_mic, train_ids, pos: dict, neg: dict, diam: float, optics, dark: bool, steps: int, seed: int, dev,
              log=print, loss: str = "bce", expected: float = 0.0, estimate_ids=None, what: str = "",
              lr: float | None = None):
    """Trains on positives (dict movie -> xy A) and negatives on their micrographs. net None: new weights. loss: bce /
    nnpu / auto (choose_loss); expected: the user's particles per micrograph (0: estimated when needed, from the BCE
    network's picks on the micrographs `estimate_ids` - else the training ones). what: how the log names the start.
    lr: the learning rate (None: 3e-4 fine-tuning, 1e-3 a new network).
    Returns the network, the automatic threshold and numbers for the summary."""
    import copy
    dev = torch.device(dev)
    samples, held, n_pos, n_neg = training_set(get_mic, train_ids, pos, neg, diam, optics, dark, seed, dev, log=log)
    n_given = sum(len(np.asarray(pos[m]).reshape(-1, 2)) for m in train_ids)
    kind, why = choose_loss(loss, n_given, len(train_ids), expected)
    steps = steps or (1500 if net is not None else 3000)
    lr = float(lr) if lr else (3e-4 if net is not None else 1e-3)
    start = copy.deepcopy(net.state_dict()) if net is not None and kind != "bce" else None
    what = what or ("fine-tuning the general model" if net is not None else "a new network")
    log(f"[deeppick] {what}: {n_pos:,} positives, {n_neg:,} negatives on {len(train_ids)} micrographs, {steps} steps "
        f"at {lr:g}")
    info = dict(positives=n_pos, negatives=n_neg, training_micrographs=len(train_ids), train_steps=steps, train_lr=lr)
    was = [wa for wa, _ in held]

    def run(kind_, init):
        return train(samples, init.train() if init is not None else None, steps, lr=lr, seed=seed, log=log,
                     loss_kind="bce" if kind_ == "bce" else "pu", device=dev)

    if kind == "estimate":
        log(f"[deeppick] loss: {why} - a BCE network first")
        bce = run("bce", net)
        th_b = held_back_threshold(bce, samples, held, diam, dev, n_neg)
        shift, c, share = labelled_share(bce, samples, held, diam, dev)
        log(f"[deeppick] BCE network trained; its threshold from the held-back particles, then the particles per "
            f"micrograph on {min(len(estimate_ids or samples), ESTIMATE_MICS)} micrographs")
        if estimate_ids:
            imgs = []
            for m in list(estimate_ids)[:ESTIMATE_MICS]:
                mic, apix, ctf = get_mic(m)
                img_, wa_ = prepare(mic.to(dev), apix, diam, ctf, optics, dark)
                imgs.append((img_, wa_, raw_bounds(mic, apix, wa_)))
        else:
            imgs = [(s.img, wa, s.bounds) for s, wa in zip(samples, was)]
        expected, lo, hi = estimate_interval(bce, imgs, shift, c, share, diam, dev)
        note = interval_note(share["n_held"], lo, hi) if expected > 0 else ""
        info.update(expected_estimated=round(expected, 1), labelled_share=round(c, 4), held_back_scored=share["n_held"],
                    expected_interval=None if lo is None else [round(lo, 1), round(hi, 1)])
        log(f"[deeppick] estimated {expected:.1f} particles per micrograph on {min(len(imgs), ESTIMATE_MICS)} "
            f"micrographs (Elkan & Noto: {c:.1%} of the particles labelled, by {share['n_held']} held-back ones"
            + ("" if lo is None else f"; 95 % interval {lo:.1f} - {hi:.1f}") + ")" + (f" - {note}" if note else ""))
        if expected > 0:
            kind, why = choose_loss("nnpu" if (loss or "auto").lower() == "nnpu" else "auto", n_given, len(train_ids),
                                    expected)
        else:                                        # no held-back particle scored (a few labels: none held back) -
            kind, why = "bce", ("the particles per micrograph could not be estimated (no held-back good particle to "
                                "measure the labelled share on): BCE; give Expected particles per micrograph for "
                                "nnPU")              # nnPU ran at the prior's 1e-4 floor ("100000 % labelled")
        if note:
            why = f"{why} (estimated count {note})"
        if kind == "bce":
            log(f"[deeppick] loss: {why}")
            return bce, th_b, dict(info, loss="bce", loss_why=why)
        if start is None:
            net = None                               # a new network again, from the same seed
        else:
            net.load_state_dict(start)               # the start again (bce trained it in place: discarded)
    log(f"[deeppick] loss: {why}")
    if kind == "nnpu":
        set_priors(samples, expected, diam, was)
        info.update(prior=round(float(np.mean([s.prior for s in samples])), 5), expected_used=round(float(expected), 1))
    net = run(kind, net)
    log("[deeppick] network trained; threshold from the held-back particles")
    th = held_back_threshold(net, samples, held, diam, dev, n_neg)
    return net, th, dict(info, loss=kind, loss_why=why)


def save(net: PickNet, path: str, half: bool = True, **info):
    sd = {k: (v.half() if half and v.is_floating_point() else v).cpu() for k, v in net.state_dict().items()}
    torch.save(dict(dict(npx=NPX), model=sd, widths=net.widths, **info), path)


def load(path: str | None = None, device=None) -> PickNet:
    from .safeload import torch_load    # (safeload.check_checkpoint first: an allowlist of its own)
    d = torch_load(path or WEIGHTS, map_location="cpu")
    net = PickNet(tuple(d["widths"]))
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in d["model"].items()})
    return net.to(device or "cpu").eval()


_general: dict = {}


def general(device) -> PickNet:
    """The shipped general model on a device, loaded once per process and device."""
    key = str(device)
    if key not in _general:
        _general[key] = load(device=device)
    return _general[key]


CONFIRM_THRESHOLD = 0.2     # score of the general model's picks that confirm a blob candidate (Pick learned_confirm):
                            # as many development-entry candidates as the earlier BCE network kept at its 0.5 (median of
                            # the five entries 0.21 for the shipped seed, 0.21 - 0.26 over 3 seeds)


@torch.no_grad()
def confirm_positions(mic: torch.Tensor, apix: float, diameter_a: float, ctf=None, optics=None,
                      dark: bool = True, regions=None) -> np.ndarray:
    """Positions (A, (n, 2)) of the general model's picks on a micrograph (GENERAL_SCALES averaged, as DeepPick runs it
    untrained; peaks half a diameter apart - DeepPick's own candidates are GENERAL_MIN_DIST apart) that score at least
    CONFIRM_THRESHOLD and pass its filters: inside
    the micrograph's real area, the contamination filters (local standard deviation and mean) and, given the
    micrograph's region map (regions), P(ice) at least regions.MIN_ICE with picks on junk left out (the region
    column made over the picks at GENERAL_THRESHOLD, as the Pick and DeepPick jobs make it)."""
    from .pipeline_movie import inside_bounds
    net = general(mic.device)
    img, wa = prepare(mic, apix, diameter_a, ctf, optics, dark)
    prob = score_map_multi(net, mic, apix, diameter_a, ctf, optics, dark, img, npxs=GENERAL_SCALES)
    c = candidates(prob, img, wa, diameter_a, 0.5)
    xy = np.asarray(c.xy_a, np.float64).reshape(-1, 2)
    if not len(xy):
        return xy
    ok = np.asarray(inside_bounds(pk.valid_bounds(mic), apix, xy), bool)
    sel = np.zeros(len(xy), bool)
    sel[pk.select(c, CONFIRM_THRESHOLD)] = True
    if regions is not None:
        from . import regions as rg
        from .junkpicks import region_column
        picked = np.zeros(len(xy), bool)
        picked[pk.select(c, GENERAL_THRESHOLD)] = True
        reg = region_column(regions, mic, apix, xy, np.asarray(c.score), picked & ok, diameter_a, dark)
        ok &= reg >= rg.MIN_ICE
    return xy[ok & sel]

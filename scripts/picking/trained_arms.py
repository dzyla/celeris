# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Trained-picker experiments: DeepPick trained on a data set's own particles against variants that change one thing,
with the same positives, the same training budget and the same held-out scoring (docs/picking-benchmark.md,
"Trained-picker experiments"). Nothing here changes DeepPick: variants live in this script.

    trained_arms.py run SET [--arms pu,self,arch,ens,tta] [--seeds 0,1]    $ARMS_OUT/results/SET.jsonl (resumes)
    trained_arms.py table [--out FILE]                                     mean and spread per set / arm / level
    trained_arms.py report --results FILE                                  the markdown tables of the doc
    trained_arms.py denoise SET                                            denoised micrographs for the dn arm

Protocol. Training only on the even micrographs of a set, scoring on the odd ones (pb.score_arm: AP over all
candidates, recall at 1 x / 1.5 x the truth's count, recall / precision of the picks kept at the network's own
threshold). Positives: `n` particles drawn at random from the curated truth of the even micrographs (draw seed d; "all" =
every one); training micrographs = those holding a positive, as the job does.

Baseline = what DeepPick does with good particles (picknet.fine_tune(None, ...)): a new network, 3000 steps, batch 16,
crop 128, AdamW 1e-3 one-cycle, BCE with unlabelled = background, 10 % of the positives held back and the threshold at
95 % of their scores. `fit` below repeats that code with hooks (loss, network, input channels); with the hooks at their
defaults it is the same computation (the "official" rows call picknet.fine_tune itself as a check).

Arms:
  pu     the loss: bce (baseline) / nnpu (picknet.pu_risk, Kiryo et al. 2017) / ge_bin (Topaz's GE-binomial) / ge_kl
         (Topaz's GE-KL), at n = 50, 200, 1000, all; the class prior = expected particles per micrograph (the truth's
         mean count on the even micrographs: a user's estimate) x positive-disk pixels / usable pixels.
  self   self-training through 2D classes: round 0 = baseline on 200 random positives; each round picks the even
         micrographs at its own threshold -> Extract (the 4 A/px micrographs) -> Class2D -> classes judged by the truth
         (good: most particles on curated ones) -> good = positives, other classes = negatives -> a new network.
  arch   center (a centre heat map with CenterNet's focal loss, Zhou et al. 2019) and attn (self-attention block at the U-Net bottleneck), n = 1000 / all.
  ens    2- and 3-network ensembles (same positives and held-back split, other training seeds), n = 1000 / all.
  pu_u   bce_pu: the baseline's balanced BCE with an nnPU-corrected background whose prior counts only the particles
         not labelled ((expected - labelled) x disk / unlabelled pixels per micrograph): equal to bce when all are labelled.
  selfacc  self, with every earlier round's negatives kept (a later round's clean picks leave few rejected classes).
  tta    test-time augmentation: the 8 rotations / mirrors of the image, probabilities averaged, baseline networks.
  dn     the micrograph denoised by Celeris's general Noise2Noise network as a second input channel (needs
         $ARMS_OUT/denoised/SET/<stem>.npz, made by `denoise SET` from full-size micrographs).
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
import pb  # noqa: E402
from celeris import picking as pk  # noqa: E402
from celeris import picknet as pn  # noqa: E402

OUT = os.environ.get("ARMS_OUT", os.path.join(pb.ROOT, "trained_arms"))
LEVELS = (50, 200, 1000, 0)          # 0 = all
STEPS = int(os.environ.get("ARMS_STEPS", 3000))   # DeepPick's budget for a new network (fine_tune with net None); smoke tests lower it


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ---------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, name: str, dev):
        self.s = pb.BenchSet(name)
        self.name, self.dev, self.op, self.d = name, dev, self.s.optics(), self.s.diameter
        st = self.s.stems()
        self.even, self.odd = st[::2], st[1::2]
        self.expected = float(np.mean([len(self.s.truth.get(x, ())) for x in self.even]))
        self.cache, self.dn = {}, {}

    def get(self, st):
        """(prepared image fp16 on the device, its pixel size, valid bounds in A, mics.csv row)."""
        if st not in self.cache:
            mic, apix, ctf, r = self.s.load(st, self.dev)
            img, wa = pn.prepare(mic, apix, self.d, ctf, self.op, self.s.meta["dark"])
            vb = tuple(v * apix for v in pk.valid_bounds(mic))      # fine_tune's label bounds
            self.cache[st] = (img.half(), wa, vb, r)
        return self.cache[st]

    def two(self, st):
        """The image and the denoised micrograph on the same grid: (2, h, w)."""
        img, wa, b, r = self.get(st)
        if st not in self.dn:                         # prepared as the micrograph: binned, phase-flipped, band-passed
            z = np.load(os.path.join(OUT, "denoised", self.name, st + ".npz"))
            _, _, ctf, _ = self.s.load(st)
            t, _ = pn.prepare(torch.as_tensor(z["img"], device=self.dev, dtype=torch.float32), float(z["apix"]), self.d, ctf,
                              self.op, self.s.meta["dark"])
            if t.shape != img.shape:
                t = F.interpolate(t[None, None], size=tuple(img.shape), mode="bilinear", align_corners=False)[0, 0]
            self.dn[st] = t.half()
        return torch.stack([img, self.dn[st]]), wa, b, r

    def draw(self, n: int, seed: int) -> dict:
        rows = [(x, i) for x in self.even for i in range(len(self.s.truth.get(x, ())))]
        if n and n < len(rows):
            ch = np.random.default_rng(1000 + seed).choice(len(rows), n, replace=False)
        else:
            ch = np.arange(len(rows))
        pos = {}
        for k in ch:
            pos.setdefault(rows[k][0], []).append(rows[k][1])
        return {x: self.s.truth[x][sorted(v)] for x, v in pos.items()}


# ---------------------------------------------------------------------------------------------- networks
class AttnNet(pn.PickNet):
    """PickNet with one transformer block (conditional position encoding by a depthwise 3x3 conv, 4-head self-attention,
    MLP) on the deepest encoder level (1/16 of the working grid: a 128 px crop is 8 x 8 tokens, a micrograph ~1000)."""

    def __init__(self, widths=(32, 48, 64, 96, 128), n_in=1, heads=4):
        super().__init__(widths, n_in)
        c = widths[-1]
        self.pe = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.att = nn.MultiheadAttention(c, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        nn.init.zeros_(self.mlp[2].weight), nn.init.zeros_(self.mlp[2].bias)
        nn.init.zeros_(self.att.out_proj.weight), nn.init.zeros_(self.att.out_proj.bias)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        x = x + self.pe(x)
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        q = self.n1(t)
        t = t + self.att(q, q, q, need_weights=False)[0]
        t = t + self.mlp(self.n2(t))
        x = t.transpose(1, 2).reshape(b, c, h, w)
        for d in self.dec:
            s = skips.pop()
            x = torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1)
            x = d(x)
        return self.head(x)[:, 0]


def make_net(arch: str, n_in: int = 1):
    if arch == "attn":
        return AttnNet(n_in=n_in)
    return pn.PickNet(n_in=n_in)


# ---------------------------------------------------------------------------------------------- losses
def loss_bce(logit, lab, pri, w_neg=1.0):
    return pn.bce_risk(logit, lab, w_neg)[0]


def loss_nnpu(logit, lab, pri, w_neg=1.0):
    return pn.pu_risk(logit, lab, pri, w_neg)[0]


def loss_bce_pu(logit, lab, pri, w_neg=1.0):
    """DeepPick's balanced BCE with the background term corrected for the particles still unlabelled (nnPU's
    correction, Kiryo et al. 2017): E_n[l-] = (E_u[l-] - pi_u E_p[l-]) / (1 - pi_u), kept >= 0 (else its negative is
    descended, as picknet.pu_risk). pi_u = the per-micrograph share of unlabelled pixels that are particles (build's
    prior "unlabelled"); pi_u = 0 (every expected particle labelled) is exactly picknet.bce_risk."""
    pos, unl, neg = lab == pn.LAB_POS, lab == pn.LAB_UNL, lab == pn.LAB_NEG
    lp, ln = F.softplus(-logit), F.softplus(logit)
    pi = pri.view(-1, 1, 1)
    np_, nu = pos.sum().clamp_min(1), unl.sum().clamp_min(1)
    rp = (lp * pos).sum() / np_
    pi_u = (pi.expand_as(logit) * unl).sum() / nu                    # the batch's unlabelled pixels' mean prior
    rn = ((ln * unl).sum() / nu - (ln * pos * pi).sum() / np_) / (1 - pi_u)
    loss = 0.5 * rp + torch.where(rn >= 0, 0.5 * rn, -0.5 * rn)
    if w_neg > 0:
        loss = loss + w_neg * 0.5 * (ln * neg).sum() / neg.sum().clamp_min(1)
    return loss


def _pos_neg_terms(logit, lab, w_neg):
    pos, neg = lab == pn.LAB_POS, lab == pn.LAB_NEG
    lp = (F.softplus(-logit) * pos).sum() / pos.sum().clamp_min(1)
    ln = (F.softplus(logit) * neg).sum() / neg.sum().clamp_min(1) if w_neg > 0 else 0.0
    return lp, w_neg * ln


GE_N = 1024          # unlabelled pixels per batch in the GE-binomial count (Topaz: its unlabelled minibatch)
GE_SLACK = 1.0       # Topaz's default slack for GE-binomial
GEKL_SLACK = 10.0    # Topaz's default slack for GE-KL


def loss_ge_bin(logit, lab, pri, w_neg=1.0, g=None):
    """Topaz's GE-binomial (Bepler et al. 2019): positives' BCE + slack x KL(q || Binomial(N, pi)), q = the Gaussian
    (mean sum p, variance sum p(1 - p)) of the count of positives among N unlabelled pixels, discretised."""
    lp, ln = _pos_neg_terms(logit, lab, w_neg)
    unl = (lab == pn.LAB_UNL)
    pi_px = pri.view(-1, 1, 1).expand_as(logit)[unl]
    s = logit[unl]
    if s.numel() > GE_N:
        k = torch.randint(s.numel(), (GE_N,), device=s.device)
        s, pi_px = s[k], pi_px[k]
    p = torch.sigmoid(s)
    N = p.numel()
    pi = float(pi_px.mean())
    mu, var = p.sum(), (p * (1 - p)).sum()
    cnt = torch.arange(N + 1, device=p.device, dtype=torch.float32)
    q = F.softmax(-0.5 * (mu - cnt) ** 2 / (var + 1e-10), 0)
    lb = (torch.lgamma(torch.tensor(N + 1.0)) - torch.lgamma(cnt + 1) - torch.lgamma(N - cnt + 1)
          + cnt * math.log(pi) + (N - cnt) * math.log1p(-pi))
    kl = (q * (torch.log(q + 1e-10) - lb)).sum()
    return lp + ln + GE_SLACK * kl


def loss_ge_kl(logit, lab, pri, w_neg=1.0):
    """Topaz's GE-KL: positives' BCE + slack x KL(pi || mean p over the unlabelled pixels)."""
    lp, ln = _pos_neg_terms(logit, lab, w_neg)
    unl = (lab == pn.LAB_UNL)
    q = torch.sigmoid(logit[unl]).mean().clamp(1e-6, 1 - 1e-6)
    pi = float(pri.mean())
    ge = -pi * torch.log(q) - (1 - pi) * torch.log(1 - q) + pi * math.log(pi) + (1 - pi) * math.log(1 - pi)
    return lp + ln + GEKL_SLACK * ge


FOCAL_SIGMA = 0.1    # x diameter: the heat map's Gaussian (CenterNet: object-size adaptive; here one size)


def loss_center(logit, lab, pri, w_neg=1.0, sigma_px=2.4):
    """CenterNet's penalty-reduced focal loss (alpha 2, beta 4) on a Gaussian heat map made from the centre stamps
    (LAB_POS: radius 1 px); left-out (held-back rings) and outside pixels carry no loss."""
    c = (lab == pn.LAB_POS).float()[:, None]
    r = int(math.ceil(3 * sigma_px))
    ax = torch.arange(-r, r + 1, device=logit.device, dtype=torch.float32)
    g = torch.exp(-0.5 * (ax[:, None] ** 2 + ax[None] ** 2) / sigma_px ** 2)
    stamp = 1 + 4 * math.exp(-0.5 / sigma_px ** 2)          # a plus-shaped 5-px stamp under the kernel at its centre
    heat = (F.conv2d(c, g[None, None], padding=r)[:, 0] / stamp).clamp(0, 1)
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    use = (lab != pn.LAB_IGN) & (lab != pn.LAB_OUT)
    pos = (lab == pn.LAB_POS)
    lpos = ((1 - p) ** 2 * torch.log(p) * pos).sum()
    lneg = ((1 - heat) ** 4 * p ** 2 * torch.log(1 - p) * (use & ~pos)).sum()
    npos = (pos.sum() / 5.0).clamp_min(1)
    return -(lpos + lneg) / npos


LOSSES = dict(bce=loss_bce, nnpu=loss_nnpu, bce_pu=loss_bce_pu, ge_bin=loss_ge_bin, ge_kl=loss_ge_kl, center=loss_center)


# ---------------------------------------------------------------------------------------------- training (picknet.train / fine_tune with hooks)
def _batch(samples, weights, g, batch, crop, jitter, dev):
    """picknet._batch for one- or two-channel images (the same random draws for a one-channel image)."""
    if samples[0].img.dim() == 2:
        return pn._batch(samples, weights, g, batch, crop, jitter, dev)
    idx = torch.multinomial(weights, batch, replacement=True, generator=g).tolist()
    ims, labs, pri = [], [], []
    for i in idx:
        s = samples[i]
        h, w = s.img.shape[-2:]
        scale = float(torch.empty(1).uniform_(1 - jitter, 1 + jitter, generator=g)) if jitter else 1.0
        size = min(int(math.ceil(crop * scale * 1.45)), h, w)
        y0 = int(torch.randint(h - size + 1, (1,), generator=g))
        x0 = int(torch.randint(w - size + 1, (1,), generator=g))
        im = s.img[:, y0:y0 + size, x0:x0 + size].to(device=dev, dtype=torch.float32)
        la = s.lab[y0:y0 + size, x0:x0 + size].to(device=dev, dtype=torch.float32)
        ang = float(torch.rand(1, generator=g)) * 2 * math.pi
        c, sn = math.cos(ang), math.sin(ang)
        k = crop * scale / size
        th = torch.tensor([[k * c, -k * sn, 0.0], [k * sn, k * c, 0.0]], device=dev)[None]
        grid = F.affine_grid(th, (1, 1, crop, crop), align_corners=False)
        a = F.grid_sample(im[None], grid, mode="bilinear", padding_mode="reflection", align_corners=False)[0]
        l = F.grid_sample((la - pn.LAB_OUT)[None, None], grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0] + pn.LAB_OUT
        if torch.rand(1, generator=g) < 0.5:
            a, l = a.flip(-1), l.flip(-1)
        a = a * float(torch.empty(1).uniform_(0.7, 1.3, generator=g))
        a = a + float(torch.empty(1).uniform_(0.0, 0.5, generator=g)) * torch.randn_like(a)
        ims.append(a)
        labs.append(l)
        pri.append(s.prior)
    return torch.stack(ims), torch.stack(labs).round().long(), torch.tensor(pri, device=dev, dtype=torch.float32)


def train(samples, net, steps, loss, seed, dev, batch=16, crop=128, lr=1e-3, w_neg=1.0, jitter=0.2):
    """picknet.train with a loss function and a network of choice (same optimiser, schedule, crops)."""
    net = net.to(dev).train()
    g = torch.Generator().manual_seed(seed)
    weights = torch.tensor([s.weight for s in samples], dtype=torch.float64)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    fn = LOSSES[loss]
    for it in range(steps):
        x, lab, pri = _batch(samples, weights, g, batch, crop, jitter, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logit = net(x)
        L = fn(logit.float(), lab, pri, w_neg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(L).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
    return net.eval()


@torch.no_grad()
def score_map(net, img, smooth=1.0, tta=False):
    """picknet.score_map for one- or two-channel images; tta: the mean over the 8 rotations / mirrors."""
    if tta:
        acc = None
        for k in range(4):
            for fl in (False, True):
                x = torch.rot90(img, k, (-2, -1))
                x = x.flip(-1) if fl else x
                p = score_map(net, x, smooth)
                p = p.flip(-1) if fl else p
                p = torch.rot90(p, -k, (-2, -1))
                acc = p if acc is None else acc + p
        return acc / 8
    if img.dim() == 2:
        return pn.score_map(net, img, smooth)
    x, (h, w) = pn.pad_to(img[None].float())
    with torch.autocast(img.device.type, dtype=torch.float16, enabled=img.device.type == "cuda"):
        lg = net(x)[0, :h, :w].float()
    if smooth > 0:
        r = int(math.ceil(2.5 * smooth))
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=lg.device).float() / smooth) ** 2)
        k = k / k.sum()
        lg = F.conv2d(F.pad(lg[None, None], (r, r, 0, 0), mode="replicate"), k[None, None, None, :])
        lg = F.conv2d(F.pad(lg, (0, 0, r, r), mode="replicate"), k[None, None, :, None])[0, 0]
    return torch.sigmoid(lg)


def disk_pixels(r: float) -> int:
    R = int(math.ceil(r))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    return int((yy * yy + xx * xx <= r * r + 1e-6).sum())


def build(data: Data, pos: dict, neg: dict, arch="unet", split_seed=0, two=False, expected=None, prior="marginal"):
    """fine_tune's training samples and held-back positives (HOLD_BACK of them, drawn by split_seed). prior: the PU
    class prior per micrograph - "marginal" = expected particles x positive-disk pixels / usable pixels; "unlabelled" =
    the particles still unlabelled on it (expected - its positives) x disk pixels / its unlabelled pixels (0 once every
    expected particle is labelled: nnPU then reduces to unlabelled = background)."""
    dev, d = data.dev, data.d
    rng = np.random.default_rng(split_seed)
    samples, held = [], []
    ids = [m for m in sorted(pos) if len(pos[m])]
    exp = data.expected if expected is None else expected
    n_pos = n_neg = 0
    for m in ids:
        img, wa, bounds, _ = data.two(m) if two else data.get(m)
        shape = img.shape[-2:]
        p = np.asarray(pos[m], np.float64).reshape(-1, 2)
        back = rng.random(len(p)) < pn.HOLD_BACK
        if arch == "center":
            lab = pn.label_map(shape, wa, d, np.zeros((0, 2)), neg.get(m), bounds, ignore_a=p[back])
            pn._stamp(lab, pk.xy_to_px(p[~back], wa), 1.0, pn.LAB_POS)
        else:
            lab = pn.label_map(shape, wa, d, p[~back], neg.get(m), bounds, ignore_a=p[back])
        dpx = disk_pixels(max(1.0, pn.POS_FRAC * d / wa))
        if prior == "unlabelled":
            prior_m = float(np.clip(max(exp - len(p), 0.0) * dpx / max(float((lab == pn.LAB_UNL).sum()), 1.0), 1e-4, 0.5))
        else:
            prior_m = float(np.clip(exp * dpx / max(float((lab != pn.LAB_OUT).sum()), 1.0), 1e-4, 0.5))
        samples.append(pn.Sample(img, torch.as_tensor(lab, device=dev), prior_m, 1.0 / len(ids)))
        held.append((wa, p[back]))
        n_pos += int((~back).sum())
        n_neg += len(neg.get(m, ()))
    return samples, held, dict(positives=n_pos, negatives=n_neg, train_mics=len(ids))


def fit(data: Data, pos: dict, neg: dict, loss="bce", arch="unet", steps=STEPS, split_seed=0, train_seed=None,
        two=False, expected=None):
    """picknet.fine_tune(None, ...) with hooks: (network, threshold, info, (samples, held))."""
    dev, d = data.dev, data.d
    train_seed = split_seed if train_seed is None else train_seed
    samples, held, info = build(data, pos, neg, arch, split_seed, two, expected, "unlabelled" if loss == "bce_pu" else "marginal")
    sync(dev)
    t0 = time.perf_counter()
    torch.manual_seed(train_seed)
    net = make_net(arch, 2 if two else 1)
    net = train(samples, net, steps, "center" if arch == "center" else loss, train_seed, dev)
    sync(dev)
    sec = time.perf_counter() - t0
    th = threshold([net], samples, held, d)
    if not info["negatives"]:
        th = min(th, 0.5)
    th = float(np.clip(th, 0.02, 0.95))
    return net, th, dict(info, train_s=round(sec, 1)), (samples, held)


def threshold(nets, samples, held, d, tta=False):
    """fine_tune's rule: 95 % of the held-back positives' scores (max within the positive disk) lie above it."""
    sc = []
    for sample, (wa, xy) in zip(samples, held):
        if len(xy):
            img = sample.img.float()
            prob = sum(score_map(n, img, tta=tta) for n in nets) / len(nets)
            ij = np.round(pk.xy_to_px(xy, wa)).astype(int)
            r = max(1, int(round(pn.POS_FRAC * d / wa)))
            v = F.max_pool2d(prob[None, None], 2 * r + 1, 1, r)[0, 0]
            h, w = prob.shape
            sc.append(v[ij[:, 1].clip(0, h - 1), ij[:, 0].clip(0, w - 1)].cpu().numpy())
    return float(np.quantile(np.concatenate(sc), 1 - pn.RECALL)) if sc else pn.TRAINED_FALLBACK_THRESHOLD


def pick(data: Data, nets, th, stems, tta=False, two=False):
    """Candidates of every micrograph (all kept for AP; keep = inside and >= th), as train_net.pick_set."""
    rows, t = {}, 0.0
    for st in stems:
        img, wa, _, r = data.two(st) if two else data.get(st)
        sync(data.dev)
        t1 = time.perf_counter()
        x = img.float()
        prob = sum(score_map(n, x, tta=tta) for n in nets) / len(nets)
        c = pn.candidates(prob, x[0] if two else x, wa, data.d, 0.5)
        sync(data.dev)
        t += time.perf_counter() - t1
        ok = (c.xy_a[:, 0] / r.apix >= r.x0) & (c.xy_a[:, 0] / r.apix < r.x1) & (c.xy_a[:, 1] / r.apix >= r.y0) & (c.xy_a[:, 1] / r.apix < r.y1)
        rows[st] = dict(xy_a=c.xy_a, score=c.score, keep=ok & (c.score >= th), local_std=c.local_std, local_mean=c.local_mean)
    return rows, t / max(len(stems), 1)


def evaluate(data, nets, th, tta=False, two=False):
    rows, sec = pick(data, nets, th, data.odd, tta, two)
    res = pb.score_arm(rows, data.s.truth, data.odd, data.d, excluded=data.s.excluded or None)
    res.update(threshold=round(th, 3), pick_ms=round(sec * 1e3, 1))
    return res


# ---------------------------------------------------------------------------------------------- bookkeeping
class Log:
    def __init__(self, name):
        self.path = os.path.join(OUT, "results", name + ".jsonl")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.done = set()
        if os.path.exists(self.path):
            for ln in open(self.path):
                try:
                    self.done.add(json.loads(ln)["key"])
                except Exception:
                    pass

    def add(self, key, **rec):
        rec = dict(key=key, **rec)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        self.done.add(key)
        print(json.dumps(rec, default=float), flush=True)


def net_path(data, tag):
    p = os.path.join(OUT, "nets", data.name, tag + ".pt")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def lv(n):
    return "all" if not n else str(n)


def baseline_net(data, log, n, d):
    """The baseline network of draw d at level n (trained once, kept: TTA and ensembles reuse it)."""
    key = f"pu|bce|{lv(n)}|{d}"
    p = net_path(data, f"bce_{lv(n)}_{d}")
    pos = data.draw(n, d)
    if key in log.done and os.path.exists(p):
        z = torch.load(p, map_location="cpu", weights_only=False)
        net = pn.PickNet()
        net.load_state_dict(z["model"])
        return net.to(data.dev).eval(), z["th"], pos
    net, th, info, _ = fit(data, pos, {}, "bce", split_seed=d)
    torch.save(dict(model=net.state_dict(), th=th), p)
    log.add(key, set=data.name, arm="pu", variant="bce", level=lv(n), draw=d, **info, **evaluate(data, [net], th))
    return net, th, pos


# ---------------------------------------------------------------------------------------------- arms
def arm_pu(data, log, seeds, levels=LEVELS, losses=("bce", "nnpu", "ge_bin", "ge_kl")):
    for n in levels:
        for d in seeds:
            for loss in losses:
                key = f"pu|{loss}|{lv(n)}|{d}"
                if key in log.done:
                    continue
                if loss == "bce":
                    baseline_net(data, log, n, d)
                    continue
                net, th, info, _ = fit(data, data.draw(n, d), {}, loss, split_seed=d)
                log.add(key, set=data.name, arm="pu", variant=loss, level=lv(n), draw=d, **info, **evaluate(data, [net], th))
            if n == 1000 and d == seeds[0] and f"official|bce|{lv(n)}|{d}" not in log.done:
                # the job's own function on the same positives: the hooks at their defaults must agree with it
                pos = data.draw(n, d)

                def get_mic(st):
                    m, apix, ctf, _ = data.s.load(st, data.dev)
                    return m, apix, ctf
                t0 = time.perf_counter()
                net, th, info = pn.fine_tune(None, get_mic, sorted(pos), pos, {}, data.d, data.op, data.s.meta["dark"], STEPS, d, data.dev, log=lambda *_: None)
                info["train_s"] = round(time.perf_counter() - t0, 1)
                log.add(f"official|bce|{lv(n)}|{d}", set=data.name, arm="official", variant="fine_tune", level=lv(n), draw=d, **info,
                        **evaluate(data, [net], th))


def arm_arch(data, log, seeds, levels=(1000, 0)):
    for n in levels:
        for d in seeds:
            for arch in ("center", "attn"):
                key = f"arch|{arch}|{lv(n)}|{d}"
                if key in log.done:
                    continue
                net, th, info, _ = fit(data, data.draw(n, d), {}, "bce", arch=arch, split_seed=d)
                log.add(key, set=data.name, arm="arch", variant=arch, level=lv(n), draw=d, **info, **evaluate(data, [net], th))


def arm_ens_tta(data, log, seeds, levels=(1000, 0), do_ens=True, do_tta=True):
    for n in levels:
        for d in seeds:
            base, th0, pos = baseline_net(data, log, n, d)
            if do_tta and f"tta|tta8|{lv(n)}|{d}" not in log.done:
                samples, held, _ = build(data, pos, {}, split_seed=d)   # the same held-back split
                th = float(np.clip(threshold([base], samples, held, data.d, tta=True), 0.02, 0.5))
                log.add(f"tta|tta8|{lv(n)}|{d}", set=data.name, arm="tta", variant="tta8", level=lv(n), draw=d,
                        **evaluate(data, [base], th, tta=True))
            if not do_ens:
                continue
            nets, extra_s = [base], 0.0
            for k in (1, 2):
                p = net_path(data, f"bce_{lv(n)}_{d}_t{k}")
                if os.path.exists(p):
                    z = torch.load(p, map_location="cpu", weights_only=False)
                    net = pn.PickNet()
                    net.load_state_dict(z["model"])
                    net, s = net.to(data.dev).eval(), z["train_s"]
                else:
                    net, _, info, _ = fit(data, pos, {}, "bce", split_seed=d, train_seed=d + 100 * k)
                    s = info["train_s"]
                    torch.save(dict(model=net.state_dict(), train_s=s), p)
                nets.append(net)
                extra_s += s
                key = f"ens|ens{k + 1}|{lv(n)}|{d}"
                if key in log.done:
                    continue
                samples, held, _ = build(data, pos, {}, split_seed=d)
                th = float(np.clip(threshold(nets, samples, held, data.d), 0.02, 0.5))
                log.add(key, set=data.name, arm="ens", variant=f"ens{k + 1}", level=lv(n), draw=d, extra_train_s=round(extra_s, 1),
                        **evaluate(data, nets, th))


def arm_dn(data, log, seeds, levels=(200, 1000, 0)):
    for n in levels:
        for d in seeds:
            key = f"dn|dn2ch|{lv(n)}|{d}"
            if key in log.done:
                continue
            baseline_net(data, log, n, d)
            net, th, info, _ = fit(data, data.draw(n, d), {}, "bce", split_seed=d, two=True)
            log.add(key, set=data.name, arm="dn", variant="dn2ch", level=lv(n), draw=d, **info, **evaluate(data, [net], th, two=True))


# ---------------------------------------------------------------------------------------------- self-training through 2D
def b4_mrc(data, st):
    import mrcfile
    p = os.path.join(OUT, "mrc", data.name, st + ".mrc")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        mic, apix, _, _ = data.s.load(st)
        tmp = p + f".{os.getpid()}.tmp"
        with mrcfile.new(tmp, overwrite=True) as f:
            f.set_data(mic.numpy().astype(np.float32))
            f.voxel_size = apix
        os.replace(tmp, p)
    mic, apix, _, _ = data.s.load(st)
    return p, apix, tuple(mic.shape)


def project(data, tag):
    """A project of the even micrographs at <= 4 A/px (Import + MotionCtf rows with the set's CTF)."""
    from celeris import preprocess as pp
    from celeris.project import Project
    root = os.path.join(OUT, "projects", data.name, tag)
    os.makedirs(root, exist_ok=True)
    p = Project(root)
    jt = p.jobs()
    if len(jt) and (jt.type == "MotionCtf").any():
        return p, p.job(int(jt[jt.type == "MotionCtf"].id.iloc[0]))
    files = {st: b4_mrc(data, st) for st in data.even}
    imp = p.import_movies([files[st][0] for st in data.even], label="bench", fingerprint="path")
    p.set_status(imp, "finished", dict(movies=len(files)))
    apix0 = files[data.even[0]][1]
    mc = p.new_job("MotionCtf", dict(imported=True, kv=data.s.meta["kv"], cs_mm=data.s.meta["cs_mm"], amp_contrast=data.s.meta["q0"],
                                     apix=apix0, bin=1.0, figures="none", dose_total=0, ctf="fit"), [imp], "bench")
    with p._db() as c:
        ids = {os.path.abspath(path): i for i, path in c.execute("SELECT id, path FROM movies")}
    vals = []
    for st in data.even:
        path, apix, shape = files[st]
        r = data.s.mics[data.s.mics.stem == st].iloc[0]
        vals.append((ids[os.path.abspath(path)], path, apix, shape, pp.CTFFit(float(r.du), float(r.dv), float(r.ang), 5.0, 0.0, {}), {}))
    p.add_micrographs(mc, vals)
    p.set_status(mc, "finished", dict(micrographs=len(vals)))
    return p, mc


def classes_round(data, p, mc, net, th, label):
    """Pick the even micrographs with the network at its threshold -> Extract -> Class2D -> (positives, negatives, stats)."""
    from celeris import autoselect as au
    from celeris import jobs, pipeline as pl
    rows, _ = pick(data, [net], th, data.even)
    mics = p.micrographs(mc)
    by = dict(zip(mics.stem, mics.movie_id))
    pj = p.new_job("Pick", dict(diameter_a=data.d, micrographs=mc.id, figures="none", threshold=float(th), dark=data.s.meta["dark"],
                                min_dist_frac=0.5), [mc], f"{label}_pick")
    for st in data.even:
        mid = by.get(st)
        if mid is None:
            continue
        d = rows[st]
        cols = dict(xy_a=d["xy_a"], score=d["score"], local_std=d["local_std"], local_mean=d["local_mean"],
                    inside=np.ones(len(d["score"]), np.float32))
        p.add_picks(pj, int(mid), cols, d["keep"], float(th))
    p.table(pj, "picks").close()
    pl.finish(p, pj)
    apix = float(mics.apix.iloc[0])
    t0 = time.perf_counter()
    raw = pl.pk.suggest_box(max(1.5 * data.d * 1.3, data.d + 120), apix)
    es = pl.ExtractSettings(particle_a=1.3 * data.d, raw_box=raw, box_px=raw, dtype="float16")
    ej = pl.extract_job(p, pj, es, label=f"{label}_extract")
    pl.run(p, [ej], log=lambda *a: None)
    n_picks = int(p.summary_of(ej).get("particles", 0))
    K = int(np.clip(n_picks // 200, 10, 50))
    cj = jobs.class2d_job(p, ej, jobs.Class2DSettings(n_classes=K, gpus="auto"), label=f"{label}_class2d")
    jobs.run_class2d(p, cj, log=lambda *a: None)
    sec = time.perf_counter() - t0
    ext = p.table(ej, "particles").read(["uid", "x_a", "y_a"])
    c2 = p.table(cj, "particles").read(["uid", "cls"])
    stem_of = dict(zip(mics.movie_id, mics.stem))
    on = np.zeros(len(ext["uid"]), bool)
    n_truth = 0
    for m, st in stem_of.items():
        ref = data.s.truth.get(st, np.zeros((0, 2)))
        n_truth += len(ref)
        k = np.nonzero(ext["movie"] == int(m))[0]
        if len(k):
            on[k] = pb.match_ranked(np.stack([ext["x_a"][k], ext["y_a"][k]], 1), ref, 0.25 * data.d)
    byuid = {int(u): i for i, u in enumerate(ext["uid"].tolist())}
    rr = np.array([byuid[int(u)] for u in c2["uid"]])
    hit, cls = on[rr], np.asarray(c2["cls"])
    good = [int(c) for c in np.unique(cls) if hit[cls == c].mean() >= 0.5]
    gm = np.isin(cls, good)
    try:
        auto = au.auto_classes(p, cj)
        am = np.isin(cls, np.asarray(auto.get("classes") or [], int) - 1)
        auto_stats = dict(auto_classes=int(len(auto.get("classes") or [])), auto_precision=round(float(hit[am].mean()) if am.any() else 0.0, 3),
                          auto_recall=round(float(hit[am].sum()) / max(n_truth, 1), 3),
                          auto_vs_truth_classes=round(float((am == gm).mean()), 3))
    except Exception as e:                       # the automatic selection is a side number here
        auto_stats = dict(auto_error=str(e)[:200])
    xy = np.stack([ext["x_a"][rr], ext["y_a"][rr]], 1)
    stems = np.array([stem_of[int(m)] for m in ext["movie"][rr]])
    pos = {st: xy[(stems == st) & gm] for st in np.unique(stems[gm])}
    neg = {st: xy[(stems == st) & ~gm] for st in np.unique(stems)}
    stats = dict(picks=n_picks, classes=K, good_classes=len(good), positives_from_2d=int(gm.sum()),
                 positives_precision=round(float(hit[gm].mean()) if gm.any() else 0.0, 3),
                 positives_recall=round(float(hit[gm].sum()) / max(n_truth, 1), 3), negatives_from_2d=int((~gm).sum()),
                 extract_class2d_s=round(sec, 1), **auto_stats)
    return pos, neg, stats


def arm_self(data, log, seeds, n0=200, rounds=3, accumulate=False):
    """accumulate: the negatives of every round so far (the 2D-rejected picks of each round) train each new network,
    not only the last round's; arm name selfacc."""
    arm = "selfacc" if accumulate else "self"
    for d in seeds:
        net, th, _ = baseline_net(data, log, n0, d)
        if f"{arm}|r0|{lv(n0)}|{d}" not in log.done:
            r0 = [json.loads(x) for x in open(log.path) if json.loads(x)["key"] == f"pu|bce|{lv(n0)}|{d}"][0]
            log.add(f"{arm}|r0|{lv(n0)}|{d}", **{k: v for k, v in r0.items() if k != "key"} | dict(arm=arm, variant="r0"))
        p, mc = None, None
        negs = {}
        for k in range(1, rounds + 1):
            key = f"{arm}|r{k}|{lv(n0)}|{d}"
            pth = net_path(data, f"{arm}_{lv(n0)}_{d}_r{k}")
            if key in log.done and os.path.exists(pth):
                z = torch.load(pth, map_location="cpu", weights_only=False)
                net = pn.PickNet()
                net.load_state_dict(z["model"])
                net, th = net.to(data.dev).eval(), z["th"]
                negs = {k2: np.asarray(v).reshape(-1, 2) for k2, v in z.get("negs", {}).items()}
                continue
            if p is None:
                p, mc = project(data, f"{arm}_{lv(n0)}_{d}")
            pos, neg, stats = classes_round(data, p, mc, net, th, f"r{k}")
            if accumulate:
                for st, xy in neg.items():
                    negs[st] = np.concatenate([negs[st], xy]) if st in negs else xy
                neg = negs
            net, th, info, _ = fit(data, pos, neg, "bce", split_seed=d)
            torch.save(dict(model=net.state_dict(), th=th, negs={k2: v.tolist() for k2, v in negs.items()}), pth)
            log.add(key, set=data.name, arm=arm, variant=f"r{k}", level=lv(n0), draw=d, **stats, **info, **evaluate(data, [net], th))


# ---------------------------------------------------------------------------------------------- the denoised micrographs
def denoise_set(name, dev):
    """Every micrograph of a set through Celeris's general Noise2Noise network (its 3 A working pixel), from the
    full-size micrograph: $ARMS_OUT/denoised/SET/<stem>.npz (float16)."""
    from celeris import denoise as dn
    s = pb.BenchSet(name)
    if os.environ.get("ARMS_RAW_FROM"):          # the full-size micrographs copied elsewhere (a cluster)
        s.mics["path"] = s.mics.path.str.replace(os.environ["ARMS_RAW_FROM"], os.path.join(pb.ROOT, "raw") + "/", regex=False)
    net, info = dn.load_general(dev, dn.DEFAULT_APIX_2D)
    out = os.path.join(OUT, "denoised", name)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    for st in s.stems():
        p = os.path.join(out, st + ".npz")
        if os.path.exists(p):
            continue
        mic, apix, _, _ = s.full(st, dev)
        x, a = dn.fourier_bin(mic, apix, dn.DEFAULT_APIX_2D)
        x, _ = dn.normalise_full(x)
        y = dn.apply_net(net, x, dev, noise=0.5)
        np.savez(p, img=y.numpy().astype(np.float16), apix=a)
    print(name, "denoised", len(s.stems()), f"{time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------- table
def table(a):
    """Mean and spread over the draws per set / arm / variant / level, and the paired difference in AP from the
    baseline (bce) network of the same draw and level (self-training rounds: from round 0)."""
    import pandas as pd
    files = [a.results] if a.results else [os.path.join(OUT, "results", f) for f in sorted(os.listdir(os.path.join(OUT, "results")))]
    recs = [json.loads(x) for f in files for x in open(f) if x.strip()]
    df = pd.DataFrame(recs).drop_duplicates(["set", "key"], keep="first")   # a network trained twice by two jobs counts once
    base = df[(df.arm == "pu") & (df.variant == "bce")].set_index(["set", "level", "draw"])
    for c in ("ap", "r15", "kept_recall", "kept_precision"):
        df["d_" + c] = [r[c] - base[c].get((r["set"], r["level"], r["draw"]), np.nan) for _, r in df.iterrows()]
    cols = ["ap", "d_ap", "r1", "r15", "d_r15", "kept_recall", "kept_precision", "kept_per_truth", "train_s", "pick_ms"]
    out = df.groupby(["set", "arm", "variant", "level"])[cols].agg(["mean", "min", "max", "count"])
    with pd.option_context("display.max_rows", 1000, "display.width", 300, "display.max_columns", 100):
        print(out.round(3))
    if a.out:
        out.round(3).to_csv(a.out)


# our D2 set's folder name under pb.ROOT comes from the environment (ARMS_INHOUSE)
SET_NAMES = {os.environ.get("ARMS_INHOUSE", "inhouse_hold"): "our D2", **dict(cryoppp_10345="10345", cryoppp_10017="10017 (dense)", bgal="bgal", cryoppp_10081="10081 (HCN1)")}


def report(a):
    """Markdown tables for docs/picking-benchmark.md: per arm, one row per set and level; each variant's cell = AP
    (mean over the draws; min - max) / recall / precision of the picks kept at the network's own threshold."""
    import pandas as pd
    recs = [json.loads(x) for x in open(a.results) if x.strip()]
    df = pd.DataFrame(recs).drop_duplicates(["set", "key"], keep="first")
    order = [s for s in SET_NAMES if s in set(df.set)]

    def cell(g):
        if not len(g):
            return "-"
        ap = g.ap
        sp = f" ({ap.min():.2f}-{ap.max():.2f})" if len(ap) > 1 else ""
        return f"{ap.mean():.3f}{sp} / {g.kept_recall.mean():.2f} / {g.kept_precision.mean():.2f}"

    arms = [("pu", ["bce", "nnpu", "bce_pu", "ge_bin", "ge_kl"], ["50", "200", "1000", "all"]),
            ("arch", ["bce", "center", "attn"], ["1000", "all"]), ("ens", ["bce", "ens2", "ens3"], ["1000", "all"]),
            ("tta", ["bce", "tta8"], ["1000", "all"]), ("dn", ["bce", "dn2ch"], ["200", "1000", "all"]),
            ("self", ["r0", "r1", "r2", "r3"], ["200"]), ("selfacc", ["r0", "r1", "r2", "r3"], ["200"])]
    for arm, variants, levels in arms:
        if not (df.arm == arm).any():
            continue
        print(f"\n#### {arm}\n")
        print("| set | positives | " + " | ".join(variants) + " |")
        print("|---|---|" + "---|" * len(variants))
        for st in order:
            for lvl in levels:
                rows = {v: df[(df.set == st) & (df.level == lvl) & (df.variant == v) & (df.arm == ("pu" if v == "bce" else arm))]
                        for v in variants}
                if not any(len(r) for r in rows.values()):
                    continue
                print(f"| {SET_NAMES.get(st, st)} | {lvl} | " + " | ".join(cell(rows[v]) for v in variants) + " |")
        t = df[df.arm == arm]
        tr = [f"{v} {t[t.variant == v].train_s.mean():.0f}" for v in variants if (t.variant == v).any() and "train_s" in t and t[t.variant == v].train_s.notna().any()]
        if tr:
            print("\ntraining s (mean): " + ", ".join(tr))
        print("picking ms per micrograph (mean): " + ", ".join(f"{v} {t[t.variant == v].pick_ms.mean():.0f}" for v in variants if (t.variant == v).any()))
    # paired differences in AP from the baseline network of the same draw (self: from round 0), averaged over sets
    base = df[(df.arm == "pu") & (df.variant == "bce")].set_index(["set", "level", "draw"]).ap
    df["d_ap"] = [r.ap - base.get((r.set, r.level, r.draw), np.nan) for r in df.itertuples()]
    print("\n#### paired AP difference from the baseline (mean over draws; per set in the order " + ", ".join(SET_NAMES[s] for s in order) + ")\n")
    print("| arm | variant | positives | " + " | ".join(SET_NAMES[s] for s in order) + " | sets better / worse (> 0.01) |")
    print("|---|---|---|" + "---|" * (len(order) + 1))
    for (arm, var, lvl), g in df[~((df.arm == "pu") & (df.variant == "bce")) & (df.variant != "r0") & (df.arm != "official")].groupby(["arm", "variant", "level"]):
        m = g.groupby("set").d_ap.mean()
        vals = [m.get(s, np.nan) for s in order]
        up, dn_ = sum(v > 0.01 for v in vals if v == v), sum(v < -0.01 for v in vals if v == v)
        print(f"| {arm} | {var} | {lvl} | " + " | ".join("-" if v != v else f"{v:+.3f}" for v in vals) + f" | {up} / {dn_} |")


def run(a):
    dev = torch.device(a.device)
    data = Data(a.set, dev)
    log = Log(a.set)
    seeds = [int(x) for x in a.seeds.split(",")]
    for arm in a.arms.split(","):
        t0 = time.time()
        if arm == "pu":
            arm_pu(data, log, seeds)
        elif arm == "self":
            arm_self(data, log, seeds)
        elif arm == "selfacc":
            arm_self(data, log, seeds, accumulate=True)
        elif arm == "pu_u":
            arm_pu(data, log, seeds, losses=("bce_pu",))
        elif arm == "arch":
            arm_arch(data, log, seeds)
        elif arm == "ens":
            arm_ens_tta(data, log, seeds, do_tta=False)
        elif arm == "tta":
            arm_ens_tta(data, log, seeds, do_ens=False)
        elif arm == "dn":
            arm_dn(data, log, seeds)
        print(f"[{a.set}] arm {arm} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "table", "report", "denoise"])
    ap.add_argument("set", nargs="?", default="")
    ap.add_argument("--arms", default="pu,self,arch,ens,tta")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--results", default="", help="table: one jsonl file instead of $ARMS_OUT/results/*")
    a = ap.parse_args()
    if a.what == "table":
        table(a)
    elif a.what == "report":
        report(a)
    elif a.what == "denoise":
        for s in a.set.split(","):
            denoise_set(s, torch.device("cuda"))
    else:
        run(a)

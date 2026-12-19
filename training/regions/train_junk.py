# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Train the junk network (celeris/junknet.py).

    python training/regions/train_junk.py --masks MASKS --sets SETS --out junknet.pt

MASKS: junk_masks.py's folder (hand-drawn masks). SETS: regions_data.py's folders with the weak labels of
train_regions.py (`labels --auto`): there the curated particles say what is not junk.

Each batch is half of one and half of the other. What made the network general, measured on data sets left out whole
(mean average precision per pixel against the hand masks): brightness slopes over the crop (an ice wedge or the beam is
no junk) 0.78 -> 0.81; dropout and weight decay keep it there for longer. Hand-marked junk is cut out and pasted on
other micrographs in units of their noise, and carbon edges are drawn (a film outside a circular hole). Tried and not
better: more levels or channels, an output at the input's sampling, small objects weighted up, training on the
predictions of an average of four networks for the unlabelled micrographs.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, find_objects, gaussian_filter, label

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), HERE]
from celeris import junknet as jn  # noqa: E402
from celeris import regions as rg  # noqa: E402
from junk_masks import CHOOSE, TEST  # noqa: E402

PASTED = 9                              # label of pasted and drawn junk (0-4: regions.CLASSES, 255: unlabelled)
CLASS_WEIGHT = (0.5, 1.0, 1.0, 1.0, 1.5)


def load(a):
    """(hand, sets): name -> [(micrograph, label)]; hand labels 1 = junk, 0 = not."""
    skip = set(TEST) | (set(CHOOSE) if a.choose else set())
    hand, sets = {}, {}
    for d in sorted(os.listdir(a.masks)):
        if d not in skip:
            hand[d] = [(np.load(f), np.load(f.replace("/mics/", "/masks/"))) for f in sorted(glob.glob(f"{a.masks}/{d}/mics/*.npy"))]
    for d in sorted(os.listdir(a.sets)):
        fs = sorted(glob.glob(f"{a.sets}/{d}/labels/*.npy"))
        fs = [fs[i] for i in np.random.default_rng(0).permutation(len(fs))[:a.per_set]]
        v = [(np.load(f.replace("/labels/", "/mics/")), np.load(f)) for f in fs]
        sets[d] = [(g, lab) for g, lab in v if np.abs(g).max() < 1e6]         # (three of CryoPPP 10059's hold 1e32)
    return hand, {k: v for k, v in sets.items() if v}


def cutouts(hand, dev, max_px=120, min_area=8):
    """The marked objects that lie inside a micrograph: (image in units of its noise, soft outline, outline)."""
    out = []
    for v in hand.values():
        for g, m in v:
            lab, _ = label(m == 1)
            med = np.median(g)
            sd = np.median(np.abs(g - med)) * 1.4826 + 1e-9
            for i, o in enumerate(find_objects(lab)):
                if any(s.start == 0 or s.stop == n for s, n in zip(o, g.shape)):
                    continue
                box = tuple(slice(max(0, s.start - 5), min(n, s.stop + 5)) for s, n in zip(o, g.shape))
                one = lab[box] == i + 1
                if max(one.shape) > max_px or one.sum() < min_area:
                    continue
                ring = binary_dilation(one, iterations=4) & ~one
                level = np.median(g[box][ring]) if ring.any() else med
                soft = gaussian_filter(binary_dilation(one, iterations=2).astype(np.float32), 1.0).clip(0, 1)
                out.append(torch.as_tensor(np.stack([(g[box] - level) / sd, soft, one]).astype(np.float32), device=dev))
    return out


def blur(x, s):
    k = int(3 * s) + 1
    t = torch.arange(-k, k + 1, device=x.device).float()
    w = torch.exp(-0.5 * (t / s) ** 2)
    w = w / w.sum()
    y = F.conv2d(F.pad(x[None, None], (k,) * 4, mode="reflect"), w[None, None, None])
    return F.conv2d(y, w[None, None, :, None])[0, 0]


def noise_of(g):
    return (g - g.median()).abs().median() * 1.4826 + 1e-12


class Augment:
    def __init__(self, crop, cuts, seed, dev):
        self.n, self.cuts, self.dev = crop, cuts, dev
        self.rng = np.random.default_rng(seed)
        c = torch.arange(crop, device=dev).float()
        self.y, self.x = torch.meshgrid(c, c, indexing="ij")

    def u(self, a, b):
        return float(self.rng.uniform(a, b))

    def paste(self, g, lab, n):
        g, lab, sd = g.clone(), lab.clone(), noise_of(g)
        for _ in range(n):
            z = self.cuts[int(self.rng.integers(len(self.cuts)))]
            s = self.u(0.6, 1.5)
            size = [max(4, int(x * s)) for x in z.shape[1:]]
            if max(size) >= self.n:
                continue
            z = F.interpolate(z[None], size=size, mode="bilinear", align_corners=False)[0]
            z = torch.rot90(z, int(self.rng.integers(4)), (1, 2))
            z = z.flip(2) if self.rng.random() < 0.5 else z
            h, w = z.shape[1:]
            y, x = int(self.rng.integers(0, self.n - h + 1)), int(self.rng.integers(0, self.n - w + 1))
            at = (slice(y, y + h), slice(x, x + w))
            level = F.avg_pool2d(g[at][None, None], 5, 1, 2, count_include_pad=False).median()
            g[at] = g[at] * (1 - z[1]) + (level + z[0] * sd * self.u(0.6, 1.3)) * z[1]
            lab[at] = torch.where(z[2] > 0.5, torch.full_like(lab[at], PASTED), lab[at])
        return g, lab

    def carbon(self, g, lab):
        """A film outside a circular hole: darker, with a grain of its own and a fringe at the rim."""
        r, t, d, sd = self.u(250, 1400), self.u(0, 2 * np.pi), self.u(-100, 100), noise_of(g)
        cy, cx = (self.n / 2 + f(t) * (r + d) for f in (np.sin, np.cos))
        e = torch.sqrt((self.x - cx) ** 2 + (self.y - cy) ** 2) - r + blur(torch.randn_like(g), 4.0) * self.u(0, 12)
        grain = blur(torch.randn_like(g), self.u(0.6, 1.6))
        film = torch.sigmoid(e / self.u(0.6, 2.0)) * (grain / grain.std() * self.u(0.2, 1.4) - self.u(0.1, 3.0))
        g = g + sd * (film - self.u(0, 3.0) * torch.exp(-0.5 * (e / self.u(1.0, 3.0)) ** 2))
        return g, torch.where(e > 0, torch.full_like(lab, PASTED), lab)

    def __call__(self, g, lab, hand):
        n, u = self.n, self.u
        s = u(0.75, 1.35)
        size = [max(n, int(x * s)) for x in g.shape]
        g = F.interpolate(g[None, None], size=size, mode="bilinear", align_corners=False, antialias=s < 1)[0, 0]
        lab = F.interpolate(lab[None, None].float(), size=size, mode="nearest")[0, 0].to(torch.uint8)
        for _ in range(4 if hand else 1):                         # hand masks: rather a crop that holds some junk
            y, x = (int(self.rng.integers(0, k - n + 1)) for k in size)
            at = (slice(y, y + n), slice(x, x + n))
            if not hand or (lab[at] == 1).any():
                break
        g, lab = g[at], lab[at]
        if u(0, 1) < (0.25 if hand else 0.6):
            g, lab = self.paste(g, lab, int(self.rng.integers(1, 7)))
        if u(0, 1) < (0.05 if hand else 0.2):
            g, lab = self.carbon(g, lab)
        if u(0, 1) < 0.6:                                         # a brightness slope over the crop
            a = u(0, 2 * np.pi)
            t = (np.cos(a) * self.x + np.sin(a) * self.y) / n
            t = t - t.mean()
            g = g + noise_of(g) * (t * u(-4, 4) + u(-2.5, 2.5) * t * t)
        mean, sd = g.mean(), g.std()
        if abs(float(mean)) < rg.ZERO_MEAN * float(sd):           # mean subtracted: often given a plausible level (the
            if u(0, 1) < 0.6:                                     # masked micrographs are linear copies of the counts)
                g = 1 + g / (sd + 1e-9) * u(0.015, 0.08)
        elif u(0, 1) < 0.3:
            g = g - mean
        if u(0, 1) < 0.3:
            g = blur(g, u(0.5, 1.0))
        g = g + torch.randn_like(g) * u(0, 0.8) * g.std()
        if float(g.mean()) > 0.1 * float(g.std()):
            g = g * (1 + u(-0.03, 0.03) * (2 * self.y / n - 1) + u(-0.03, 0.03) * (2 * self.x / n - 1))
        k = int(self.rng.integers(4))
        g, lab = torch.rot90(g, k), torch.rot90(lab, k)
        return (g.flip(1), lab.flip(1)) if self.rng.random() < 0.5 else (g, lab)


def targets(lab, hand):
    """(region class or -1, P(junk), weight) at the output's sampling."""
    if hand:
        m = F.avg_pool2d(((lab == 1) | (lab == PASTED)).float()[None, None], 2)[0, 0]
        return torch.full(m.shape, -1, device=lab.device), (m > 0.5).float(), torch.ones_like(m)
    c = lab[::2, ::2].long()
    weak, made = ((c == 3) | (c == 4)).float(), (c == PASTED).float()
    return torch.where(c >= 5, -1, c), weak + made, 2.0 * (c == 0) + 0.3 * weak + 0.6 * made


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", default="junknet.pt")
    ap.add_argument("--choose", action="store_true", help="leave out junk_masks.CHOOSE too (to compare settings)")
    ap.add_argument("--widths", default="16,32,64,96")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--per-set", type=int, default=128, help="micrographs per picking set")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    hand, sets = load(a)
    cuts = cutouts(hand, dev)
    aug = Augment(a.crop, cuts, a.seed, dev)
    data = [({k: [(torch.as_tensor(g, device=dev).float(), torch.as_tensor(m, device=dev)) for g, m in v]
              for k, v in d.items()}, h) for d, h in ((hand, True), (sets, False))]
    print("micrographs with masks", sum(map(len, hand.values())), "in", len(hand), "sets; with particles",
          sum(map(len, sets.values())), "in", len(sets), "sets; cut-outs", len(cuts), flush=True)
    model = jn.JunkNet(tuple(int(w) for w in a.widths.split(",")), n_out=len(rg.CLASSES) + 1)
    model.dec[0].register_forward_pre_hook(lambda m, x: (F.dropout2d(x[0], 0.2, m.training),))
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    mean = {k: v.detach().clone() for k, v in model.state_dict().items()}
    cw = torch.tensor(CLASS_WEIGHT, device=dev)
    t0, total, h = time.perf_counter(), 0.0, a.batch // 2
    for step in range(a.steps):
        batch = []
        for d, is_hand in data:
            names = list(d)
            w = np.array([min(len(d[k]), 25) ** 0.5 for k in names])
            for k in aug.rng.choice(names, h, p=w / w.sum()):
                g, lab = aug(*d[k][aug.rng.integers(len(d[k]))], is_hand)
                batch.append((rg.net_input(g)[0].clamp(-jn.CLAMP, jn.CLAMP), *targets(lab, is_hand)))
        x, cls, junk, w = (torch.stack(v) for v in zip(*batch))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = model(x)
        o = o.float()
        bw = w * (1 + 2 * junk)
        p = torch.sigmoid(o[:h, -1])
        loss = ((F.binary_cross_entropy_with_logits(o[:, -1], junk, reduction="none") * bw).sum() / bw.sum()
                + 0.5 * (1 - (2 * (p * junk[:h]).sum() + 1) / (p.sum() + junk[:h].sum() + 1)))
        if (cls >= 0).any():                                      # the region classes: a second task, not shipped
            loss = loss + 0.3 * F.cross_entropy(o[:, :-1], cls, weight=cw, ignore_index=-1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        total += float(loss.detach())
        for k, v in model.state_dict().items():                   # the shipped weights: a running mean
            if v.is_floating_point():
                mean[k].lerp_(v, 0.005 if step > 200 else 0.1)
            else:
                mean[k].copy_(v)
        if (step + 1) % 100 == 0 or step + 1 == a.steps:
            print(f"step {step + 1}  loss {total / (step % 100 + 1):.3f}  {time.perf_counter() - t0:.0f} s", flush=True)
            total = 0.0
    sd = {k: v.cpu() for k, v in mean.items()}
    sd["head.weight"], sd["head.bias"] = sd["head.weight"][-1:].clone(), sd["head.bias"][-1:].clone()
    torch.save(dict(model={k: v.half() if v.is_floating_point() else v for k, v in sd.items()}, widths=model.widths,
                    work_apix=rg.WORK_APIX, seed=a.seed, steps=a.steps,
                    data=["MicrographCleaner masks: " + k for k in hand] + list(sets)), a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()

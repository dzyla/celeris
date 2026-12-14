# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Train the general particle picker (celeris/picknet.py, the shipped celeris/picknet.pt) on picking sets and score it.

$PICKBENCH is the work folder: sets/<name>/ as pb.py describes (made by fetch_cryoppp.py / export_sets.py), nets/ and
arms/ are written there.

    train_net.py pretrain NAME --train SET[,SET...] [--steps N] [--whiten] ...      nets/NAME.pt
    train_net.py pick NAME SET [--arm ARM] [--npx N]                                arms/SET/ARM.npz (network as it is; npx: the network's own)
    train_net.py tune NAME SET --picks 300 [--steps 300] [--arm ARM]                fine-tune on picks of the even micrographs
    train_net.py tune scratch SET --picks 1000 [--steps 2000]                       from random weights, one set

The shipped recipe (docs/training.md):
    train_net.py pretrain general --train <the sets of training/picknet/manifest.json> --steps 20000 --loss bce \
        --npx 24 --widths 32,48,64,96,128
    python training/picknet/ship.py $PICKBENCH/nets/general.pt picknet.pt     # float16 weights, as shipped
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pb  # noqa: E402
from celeris import picknet as pn  # noqa: E402
from celeris import picking as pk  # noqa: E402
from celeris import regions as rg  # noqa: E402

NETS = os.path.join(pb.ROOT, "nets")


def _device(a):
    if getattr(a, "device", ""):
        return torch.device(a.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _peak() -> float:
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def make_samples(names, dev, a, stems_of=None, pos_of=None, exc=True, weight=1.0):
    out = []
    for name in names:
        s = pb.BenchSet(name)
        op = s.optics()
        labs, cur = [], []
        stems = stems_of(s) if stems_of else s.stems()
        for st in stems:
            ref = (pos_of(s, st) if pos_of else s.truth.get(st, np.zeros((0, 2))))
            if not len(ref):
                continue
            mic, apix, ctf, r = s.load(st, dev)
            img, wa = pn.prepare(mic, apix, s.diameter, ctf if not a.noflip else None, op, s.meta["dark"], npx=a.npx, whiten=a.whiten)
            neg = s.excluded.get(st) if exc else None
            lab = pn.label_map(img.shape, wa, s.diameter, ref, neg, (r.x0 * r.apix, r.x1 * r.apix, r.y0 * r.apix, r.y1 * r.apix))
            if min(img.shape) < 64:
                continue
            labs.append(lab)
            cur.append((img.half(), torch.as_tensor(lab, device=dev)))
        if not cur:
            continue
        pi = pn.set_prior(labs, float(getattr(a, "prior_factors", {}).get(name, 1.25)))
        w = weight / len(cur)
        out += [pn.Sample(i, l, pi, w) for i, l in cur]
        print(f"{name}: {len(cur)} micrographs, prior {pi:.4f}", flush=True)
    return out


def pretrain(a):
    dev = _device(a)
    t0 = time.time()
    a.npx = a.npx or pn.NPX
    names = a.train.split(",")
    a.prior_factors = {k: float(v) for k, v in (x.split("=") for x in a.prior_factor.split(",") if x)}
    samples = make_samples(names, dev, a, stems_of=(lambda s: s.stems()) if not a.even else (lambda s: s.stems()[::2]))
    print(f"{len(samples)} micrographs loaded in {time.time() - t0:.0f} s, peak {_peak():.1f} GiB", flush=True)
    net = pn.train(samples, pn.PickNet(tuple(int(x) for x in a.widths.split(","))), a.steps, a.batch, a.crop, a.lr, a.w_neg, a.jitter, a.seed, loss_kind=a.loss)
    os.makedirs(NETS, exist_ok=True)
    pn.save(net, f"{NETS}/{a.name}.pt", half=False, trained_on=names, steps=a.steps, npx=a.npx or pn.NPX, whiten=a.whiten, noflip=a.noflip)
    print(f"{a.name}: {sum(p.numel() for p in net.parameters())} parameters, {time.time() - t0:.0f} s total, peak {_peak():.1f} GiB", flush=True)


def _net(name, dev):
    d = torch.load(f"{NETS}/{name}.pt", map_location="cpu", weights_only=True)
    net = pn.load(f"{NETS}/{name}.pt", dev)
    return net, d


def pick_set(net, sname, arm, npx, whiten, noflip, threshold=0.5, min_dist=0.5, **info):
    dev = next(net.parameters()).device
    s = pb.BenchSet(sname)
    op = s.optics()
    rows, tp = {}, 0.0
    for st in s.stems():
        mic, apix, ctf, r = s.load(st, dev)
        t1 = time.perf_counter()
        img, wa = pn.prepare(mic, apix, s.diameter, ctf if not noflip else None, op, s.meta["dark"], npx=npx, whiten=whiten)
        c = pn.candidates(pn.score_map(net, img), img, wa, s.diameter, min_dist)
        ok = (c.xy_a[:, 0] / r.apix >= r.x0) & (c.xy_a[:, 0] / r.apix < r.x1) & (c.xy_a[:, 1] / r.apix >= r.y0) & (c.xy_a[:, 1] / r.apix < r.y1)
        keep = ok & (c.score >= threshold)
        tp += time.perf_counter() - t1
        reg = rg.region_map(mic, apix).ice_margin(c.xy_a, 0.5 * s.diameter)
        rows[st] = dict(xy_a=c.xy_a, score=c.score, keep=keep, local_std=c.local_std, local_mean=c.local_mean, region=reg)
    pb.save_arm(sname, arm, rows, seconds=tp / max(len(rows), 1), **info)
    stems = s.stems()[1::2]
    res = pb.score_arm(rows, s.truth, stems, s.diameter, excluded=s.excluded or None)
    print(sname, arm, f"{tp / max(len(rows), 1) * 1e3:.0f} ms/mic", json.dumps(res), flush=True)
    return res


def pick(a):
    dev = _device(a)
    net, d = _net(a.name, dev)
    for sname in a.sets.split(","):
        pick_set(net, sname, a.arm or a.name, a.npx or int(d.get("npx", pn.NPX)), bool(d.get("whiten", False)), bool(d.get("noflip", False)), a.threshold)


def tune(a):
    dev = _device(a)
    s = pb.BenchSet(a.sets)
    if a.name == "scratch":
        net, d = pn.PickNet(), dict(npx=a.npx or pn.NPX, whiten=a.whiten, noflip=a.noflip)
    else:
        net, d = _net(a.name, dev)
    a.npx = int(d.get("npx", pn.NPX))
    a.whiten, a.noflip = bool(d.get("whiten", False)), bool(d.get("noflip", False))
    rng = np.random.default_rng(a.seed)
    train = s.stems()[::2]
    if a.npz:
        # the route as the job does it: Class2D's good classes as positives, its other classes as negatives, pn.fine_tune with
        # its own threshold
        z = np.load(a.npz, allow_pickle=False)
        stems, good, xy = z["stem"].astype(str), z["good"], z["xy"]
        ids = sorted(set(stems[good].tolist()))
        posd = {st: xy[(stems == st) & good] for st in ids}
        negd = {st: xy[(stems == st) & ~good] for st in ids} if not a.no_neg else {}
        t0 = time.time()
        def get_mic(st):
            m, apix, ctf, _ = s.load(st, dev)
            return m, apix, ctf
        net2, th, info = pn.fine_tune(net if a.name != "scratch" else None, get_mic, ids, posd, negd, s.diameter, s.optics(), s.meta["dark"], a.steps, a.seed, dev)
        sec = time.time() - t0
        print(f"fine-tune {sec:.0f} s", info, "threshold", round(th, 3), flush=True)
        pick_set(net2, a.sets, a.arm, pn.NPX, False, False, th, train_s=sec, **info)
        return
    rows = [(st, i) for st in train for i in range(len(s.truth.get(st, [])))]
    ch = rng.choice(len(rows), min(a.picks, len(rows)), replace=False)
    pos = {}
    for k in ch:
        pos.setdefault(rows[k][0], []).append(rows[k][1])
    full = {st: s.truth[st] for st in pos}
    sub = {st: full[st][pos[st]] for st in pos}
    t0 = time.time()
    samples = make_samples([a.sets], dev, a, stems_of=lambda _: sorted(sub), pos_of=lambda _, st: sub[st], exc=False)
    # the prior: the user knows roughly how many particles a micrograph holds; here the density of the set's truth
    per = np.mean([len(full[st]) for st in sub]) * 1.25
    for x in samples:
        area = float((x.lab != pn.LAB_OUT).sum())
        x.prior = float(np.clip(per * np.pi * (pn.POS_FRAC * a.npx) ** 2 / area, 1e-4, 0.5))
    net = pn.train(samples, net.train(), a.steps, a.batch, a.crop, a.lr, a.w_neg, a.jitter, a.seed, loss_kind=a.loss)
    sec = time.time() - t0
    arm = a.arm or f"{a.name}_t{a.picks}"
    print(f"fine-tune {sec:.0f} s on {sum(len(v) for v in sub.values())} picks of {len(sub)} micrographs", flush=True)
    pick_set(net, a.sets, arm, a.npx, a.whiten, a.noflip, a.threshold, train_s=sec, picks=a.picks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what"), ap.add_argument("name")
    ap.add_argument("sets", nargs="?", default="")
    ap.add_argument("--train", default="")
    ap.add_argument("--arm", default="")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w-neg", dest="w_neg", type=float, default=1.0)
    ap.add_argument("--jitter", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--npx", type=int, default=None,
                    help="working pixels per diameter; picking: the network's own (a default of 16 here would run the 24-px general model at 16 px and give the wrong AP for it)")
    ap.add_argument("--widths", default="16,32,48,64,96")
    ap.add_argument("--whiten", action="store_true")
    ap.add_argument("--noflip", action="store_true")
    ap.add_argument("--even", action="store_true", help="train on the even micrographs only (its odd ones stay a test)")
    ap.add_argument("--loss", default="pu")
    ap.add_argument("--prior-factor", dest="prior_factor", default="",
                    help="pretrain with --loss pu: SET=F,... the set's class prior = F x its labelled share (default 1.25)")
    ap.add_argument("--picks", type=int, default=300)
    ap.add_argument("--npz", default="", help="positives / negatives from downstream.py run --route")
    ap.add_argument("--no-neg", dest="no_neg", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="", help="torch device (default: cuda when available, else cpu)")
    a = ap.parse_args()
    dict(pretrain=pretrain, pick=pick, tune=tune)[a.what](a)

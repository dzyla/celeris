# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training: the learnt linker - a sparse, frame-relative attention network on cached detector candidates.

    python linker.py train CACHE_TRAIN CACHE_VAL OUT.pt [--epochs 30] [--thr 0.1] [--lr 1e-3]

CACHE_* are folders of cache.py output (one npz per map). The network, its graph and its features are the runtime's
(celeris.structor_nets: Linker, graph), so OUT.pt's state dict loads unchanged into the network Celeris runs.

Each candidate i (score >= thr) is a token; it attends to its K nearest candidates within R_NBR. Everything geometric
is expressed in i's own backbone frame (from its predicted N, C-alpha, C), so the network is rotation / translation
invariant. Edge features: the neighbour's C-alpha, its predicted next / previous C-alpha, N and C in i's frame;
|nxt_i - ca_j|, |prv_j - ca_i|, |C_i - N_j|, |C_j - N_i|, distance RBFs, the relative rotation. Node features: the
detector's score and residue probabilities, |nxt - ca|, |prv - ca|.
Heads: successor of i among its neighbours or none (softmax over K + 1), predecessor likewise, real (the candidate is
within MATCH_A of a deposited C-alpha), residue type (21). Labels from the cache's deposited model (evaluate.match).
Loss CE_succ + CE_pred + 0.5 BCE_real + 0.3 CE_type; one map (at most CROP candidates nearest a random one) per step,
AdamW (weight decay 0.01), one-cycle schedule (5 % warm-up), gradients clipped at 1. OUT.pt is written at the epoch
with the lowest validation CE_succ + CE_pred + 0.3 CE_type.
The runtime's link cost is -log p_succ(i -> j) - log p_pred(j <- i), an open end's -log p_none (structor_nets.edge_costs).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E      # noqa: E402
from net import sn        # noqa: E402

K_NBR, R_NBR = sn.K_NBR, sn.R_NBR
MATCH_A = 1.5
CROP = 6000                     # candidates per training crop
Linker = sn.Linker
graph = sn.graph


def labels(c, sel, nbr):
    """succ / pred targets in 0..K (K = none), real (0/1), aa (-1 = no label)."""
    N = len(sel)
    ti, pi = E.match(c["t_ca"], c["ca"][sel], MATCH_A)
    t_of = -np.ones(N, int)
    t_of[pi] = ti
    p_of = -np.ones(len(c["t_ca"]), int)
    p_of[ti] = pi
    tn = np.asarray(c["t_nxt"])
    tp = -np.ones(len(tn), int)
    tp[tn[tn >= 0]] = np.flatnonzero(tn >= 0)
    succ = np.full(N, K_NBR)
    pred = np.full(N, K_NBR)
    for i in np.flatnonzero(t_of >= 0):
        t = t_of[i]
        for arr, other in ((succ, tn[t]), (pred, tp[t])):
            if other >= 0 and p_of[other] >= 0:
                hit = np.flatnonzero(nbr[i] == p_of[other])
                if len(hit):
                    arr[i] = hit[0]
    real = (t_of >= 0).astype(np.float32)
    aa = np.where(t_of >= 0, np.asarray(c["t_aa"])[np.maximum(t_of, 0)], -1)
    aa = np.where(aa > 20, -1, aa)
    return succ, pred, real, aa


def load_maps(d, thr, min_candidates=50):
    """(name, cache dict, candidate indices with score >= thr) of every cache file with at least min_candidates of them
    and a deposited model."""
    out = []
    for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(p)
        c = {k: z[k] for k in z.files if not k.startswith("seq_")}
        sel = np.flatnonzero(c["score"] >= thr)
        if len(sel) < min_candidates or not len(c["t_ca"]):
            continue
        out.append((os.path.basename(p)[:-4], c, sel))
    return out


def crop(c, sel, rng):
    if len(sel) <= CROP:
        return sel
    ca = c["ca"][sel]
    centre = ca[rng.integers(len(ca))]
    return sel[np.argsort(np.linalg.norm(ca - centre, axis=1))[:CROP]]


def tensors(c, sel, dev):
    nbr, nf, ef = graph(c, sel)
    succ, pred, real, aa = labels(c, sel, nbr)
    T = lambda x, t: torch.as_tensor(x, dtype=t, device=dev)              # noqa: E731
    return (T(nf, torch.float32), T(ef, torch.float32), T(nbr, torch.long), T(succ, torch.long), T(pred, torch.long),
            T(real, torch.float32), T(aa, torch.long))


def losses(model, b):
    nf, ef, nbr, succ, pred, real, aa = b
    s, p, r, a = model(nf, ef, nbr)
    ls = F.cross_entropy(s, succ)
    lp = F.cross_entropy(p, pred)
    lr = F.binary_cross_entropy_with_logits(r, real)
    la = F.cross_entropy(a, aa, ignore_index=-1) if (aa >= 0).any() else s.sum() * 0
    m = real > 0
    acc = ((s.argmax(1) == succ)[m].float().mean().item() if m.any() else 0.0)
    return ls + lp + 0.5 * lr + 0.3 * la, dict(succ=ls.item(), pred=lp.item(), real=lr.item(), aa=la.item(), acc=acc)


def train(a):
    """Train and write a.out at the best validation epoch; returns the per-epoch history."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    mc = getattr(a, "min_candidates", 50)
    tr, va = load_maps(a.train, a.thr, mc), load_maps(a.val, a.thr, mc)
    print(f"{len(tr)} train maps, {len(va)} val maps", flush=True)
    if not tr or not va:
        raise SystemExit(f"no usable cache files (>= {mc} candidates scoring >= {a.thr} and a deposited model) in "
                         f"{a.train if not tr else a.val}")
    b0 = tensors(tr[0][1], crop(tr[0][1], tr[0][2], rng), "cpu")
    model = Linker(b0[0].shape[1], b0[1].shape[2]).to(dev)
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    vb = [tensors(c, sel, "cpu") for _, c, sel in va]
    best = 1e9
    hist = []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        agg = []
        for k in rng.permutation(len(tr)):
            _, c, sel = tr[k]
            b = [x.to(dev) for x in tensors(c, crop(c, sel, rng), "cpu")]
            loss, st = losses(model, b)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            agg.append(st)
        model.eval()
        with torch.no_grad():
            vs = [losses(model, [x.to(dev) for x in b])[1] for b in vb]
        vl = float(np.mean([v["succ"] + v["pred"] + 0.3 * v["aa"] for v in vs]))     # as the training loss
        hist.append(dict(epoch=ep, val=vl, train=float(np.mean([s["succ"] + s["pred"] + 0.3 * s["aa"] for s in agg]))))
        print(f"ep {ep} {time.time() - t0:.0f}s train " +
              " ".join(f"{k} {np.mean([s[k] for s in agg]):.3f}" for k in agg[0]) +
              " | val " + " ".join(f"{k} {np.mean([s[k] for s in vs]):.3f}" for k in vs[0]), flush=True)
        if vl < best:
            best = vl
            tmp = f"{a.out}.tmp{os.getpid()}"
            torch.save(dict(state=model.state_dict(), cfg=model.cfg, thr=a.thr, epoch=ep, val=vl), tmp)
            os.replace(tmp, a.out)
    return hist


def load(path, dev="cpu"):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = Linker(**ck["cfg"]).to(dev)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("train")
    ap.add_argument("val")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_candidates", type=int, default=50, help="maps with fewer candidates are left out")
    a = ap.parse_args(argv)
    return train(a)


if __name__ == "__main__":
    main()

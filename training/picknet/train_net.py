# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Train the general particle picker (celeris/picknet.py, the shipped celeris/picknet.pt) on picking sets and score it.

$PICKBENCH is the work folder: sets/<name>/ as pb.py describes (made by fetch_cryoppp.py / export_sets.py), nets/ and
arms/ are written there.

    train_net.py pretrain NAME --train SET[,SET...] [--steps N] [--whiten] ...      nets/NAME.pt
    train_net.py pick NAME SET[,SET...] [--arm ARM] [--npx N] [--multiscale [--scales 16,20,24,28]] [--summary F]
                                                                                    arms/SET/ARM.npz (network as it is; npx: the network's own)
    train_net.py choose NAME,NAME,... SET,SET,... --summary 'DIR/dev_{name}.json'   the network with the best mean AP
                                                                                    over the sets (ties: the first listed)
    train_net.py tune NAME SET --picks 300 [--steps 300] [--arm ARM]                fine-tune on picks of the even micrographs
    train_net.py tune scratch SET --picks 1000 [--steps 2000]                       from random weights, one set

The shipped recipe (docs/training.md):
    train_net.py pretrain general --train <the training sets of training/picknet/manifest.json> --steps 20000 \
        --loss ge_bin --junk-neg --npx 24 --widths 32,48,64,96,128 --seed 2
    python training/picknet/ship.py "$PICKBENCH/nets/general.pt" picknet.pt   # float16 weights, as shipped

celeris/picknet.pt is one run of this recipe (seed 2, the best of seeds 0 - 2 on the development sets: run.sh
SELECT_SEEDS=1), made by our development copy of this training path; the checks of the two against each other are in
README.md. --seed sets the crops drawn and the GE-binomial count's pixels, not the initial weights: those come from
PyTorch's default generator, which PyTorch seeds at random in every new process, so no run of the recipe, the shipped
one included, repeats another weight for weight; a rerun is compared with the shipped network by average precision.
pretrain stores the default generator's seed of its run (init_seed in nets/NAME.pt); --init-seed N with the same
inputs, options and environment repeats a run from it.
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
import torch.nn.functional as F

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


def make_samples(names, dev, a, stems_of=None, pos_of=None, exc=True, weight=1.0, junk=None):
    """pn.Samples of every micrograph holding a particle; CryoPPP's excluded particles are negatives (exc). junk: the
    junk network (celeris/junknet.py) - what it calls junk (P > junkpicks.JUNK) becomes negative pixels where they are
    unlabelled, unless it calls more than regions.JUNK_TRUST of the micrograph junk (then it is not trusted there)."""
    if junk is not None:
        from celeris import junknet, junkpicks
    out, n_jneg = [], 0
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
            if junk is not None:
                jm = junknet.junk_prob(mic, apix, s.meta["dark"], model=junk)
                on = (jm.prob > junkpicks.JUNK).cpu().numpy()
                if on.mean() <= junkpicks.JUNK_TRUST:
                    h, w = lab.shape
                    ry = np.clip((np.arange(h) * float(wa) / jm.apix_y).astype(int), 0, on.shape[0] - 1)
                    rx = np.clip((np.arange(w) * float(getattr(wa, "x", wa)) / jm.apix_x).astype(int), 0, on.shape[1] - 1)
                    jj = on[ry][:, rx] & (lab == pn.LAB_UNL)
                    lab[jj] = pn.LAB_NEG
                    n_jneg += int(jj.sum())
            labs.append(lab)
            cur.append((img.half(), torch.as_tensor(lab, device=dev)))
        if not cur:
            continue
        pi = pn.set_prior(labs, float(getattr(a, "prior_factors", {}).get(name, 1.25)))
        w = weight / len(cur)
        out += [pn.Sample(i, l, pi, w) for i, l in cur]
        print(f"{name}: {len(cur)} micrographs, prior {pi:.4f}", flush=True)
    if junk is not None:
        print(f"junk negatives: {n_jneg} pixels", flush=True)
    return out


GE_N = 1024         # unlabelled pixels of a batch drawn for the GE-binomial count
GE_SLACK = 1.0      # weight of its KL term


def ge_binomial_risk(logit, lab, pri, w_neg=1.0):
    """A GE-binomial criterion after Bepler et al. 2019 (Nat. Methods 16:1153): the positives' cross-entropy, the
    negatives' (w_neg), and KL(q || Binomial(N, pi)) over GE_N unlabelled pixels - q the count of positives among them
    as the network predicts it (a Gaussian of mean sum p and variance sum p (1 - p), on the integers 0..N), pi the
    class prior (pn.set_prior) averaged over the drawn pixels. The published criterion takes the cross-entropy
    -sum q log Binomial instead of the KL divergence (they differ by q's entropy); the shipped picknet.pt was trained
    with this one. A batch with no unlabelled pixel has no count term."""
    pos, neg = lab == pn.LAB_POS, lab == pn.LAB_NEG
    lp = (F.softplus(-logit) * pos).sum() / pos.sum().clamp_min(1)
    ln = (F.softplus(logit) * neg).sum() / neg.sum().clamp_min(1) if w_neg > 0 else 0.0
    unl = lab == pn.LAB_UNL
    if not bool(unl.any()):
        return lp + w_neg * ln
    pi_px = pri.view(-1, 1, 1).expand_as(logit)[unl]
    z = logit[unl]
    if z.numel() > GE_N:
        k = torch.randint(z.numel(), (GE_N,), device=z.device)
        z, pi_px = z[k], pi_px[k]
    p = torch.sigmoid(z)
    n = p.numel()
    pi = float(pi_px.mean())
    mu, var = p.sum(), (p * (1 - p)).sum()
    cnt = torch.arange(n + 1, device=p.device, dtype=torch.float32)
    q = F.softmax(-0.5 * (mu - cnt) ** 2 / (var + 1e-10), 0)
    lb = (torch.lgamma(torch.tensor(n + 1.0)) - torch.lgamma(cnt + 1) - torch.lgamma(n - cnt + 1)
          + cnt * math.log(pi) + (n - cnt) * math.log1p(-pi))
    kl = (q * (torch.log(q + 1e-10) - lb)).sum()
    return lp + w_neg * ln + GE_SLACK * kl


def train_ge(samples, net, a, dev, log=print):
    """pn.train's loop (sampling, optimiser, schedule, mixed precision) with the GE-binomial criterion."""
    torch.manual_seed(a.seed)
    net = net.to(dev).train()
    g = torch.Generator().manual_seed(a.seed)
    weights = torch.tensor([s.weight for s in samples], dtype=torch.float64)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    t0 = time.perf_counter()
    for it in range(a.steps):
        x, lab, pri = pn._batch(samples, weights, g, a.batch, a.crop, a.jitter, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logit = net(x)
        loss = ge_binomial_risk(logit.float(), lab, pri, a.w_neg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if (it + 1) % max(1, a.steps // 10) == 0:
            log(f"step {it + 1}/{a.steps} loss {float(loss.detach()):.4f} ({time.perf_counter() - t0:.0f} s)")
    return net.eval()


def pretrain(a):
    dev = _device(a)
    t0 = time.time()
    # The initial weights come from PyTorch's default generator, which nothing below seeds (--seed is set after the
    # network is built) and which PyTorch seeds at random in a new process: each run starts from other weights, the
    # shipped run too. Imports draw nothing from it, so its seed here is the process's; --init-seed sets it.
    if a.init_seed is not None:
        torch.manual_seed(a.init_seed)
    init_seed = torch.initial_seed()
    print(f"initial weights: default generator seed {init_seed}", flush=True)
    a.npx = a.npx or pn.NPX
    names = a.train.split(",")
    a.prior_factors = {k: float(v) for k, v in (x.split("=") for x in a.prior_factor.split(",") if x)}
    junk = None
    if a.junk_neg:
        from celeris import junknet
        junk = junknet.load_model(device=dev)
    samples = make_samples(names, dev, a, stems_of=(lambda s: s.stems()) if not a.even else (lambda s: s.stems()[::2]),
                           junk=junk)
    del junk
    print(f"{len(samples)} micrographs loaded in {time.time() - t0:.0f} s, peak {_peak():.1f} GiB", flush=True)
    net = pn.PickNet(tuple(int(x) for x in a.widths.split(",")))
    if a.loss == "ge_bin":
        net = train_ge(samples, net, a, dev)
    else:
        net = pn.train(samples, net, a.steps, a.batch, a.crop, a.lr, a.w_neg, a.jitter, a.seed, loss_kind=a.loss)
    os.makedirs(NETS, exist_ok=True)
    pn.save(net, f"{NETS}/{a.name}.pt", half=False, trained_on=names, steps=a.steps, npx=a.npx or pn.NPX, whiten=a.whiten,
            noflip=a.noflip, loss=a.loss, junk_neg=bool(a.junk_neg), seed=a.seed, init_seed=init_seed)
    print(f"{a.name}: {sum(p.numel() for p in net.parameters())} parameters, {time.time() - t0:.0f} s total, peak {_peak():.1f} GiB", flush=True)


def _net(name, dev):
    d = torch.load(f"{NETS}/{name}.pt", map_location="cpu", weights_only=True)
    net = pn.load(f"{NETS}/{name}.pt", dev)
    return net, d


def _scales(text: str) -> tuple:
    """--scales: a non-empty list of positive whole pixels per diameter, comma-separated."""
    try:
        v = tuple(int(x) for x in text.split(","))
    except ValueError:
        v = ()
    if not v or min(v) <= 0:
        raise argparse.ArgumentTypeError(f"positive whole numbers separated by commas, e.g. 16,20,24,28 (got {text!r})")
    return v


def _json_safe(x):
    """NaN (a set without truth has no average precision) as JSON null."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def mean_ap(results: dict):
    """The sets' mean average precision from their full values (ap_exact); None when a set has none (no truth)."""
    vals = [r.get("ap_exact", float("nan")) for r in results.values()]
    if not vals or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
        return None
    return float(np.mean(vals))


def _settings(name: str, sm: dict) -> tuple:
    """The scoring settings a summary records: scales (positive whole numbers), spacing and threshold (numbers)."""
    sc, md, th = sm.get("scales"), sm.get("min_dist"), sm.get("threshold")

    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if not (isinstance(sc, list) and sc and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in sc)
            and number(md) and number(th)):
        raise SystemExit(f"{name}: its summary does not record the scoring settings (scales {sc!r}, min_dist {md!r}, "
                         f"threshold {th!r}); score it again with pick --summary")
    return tuple(sc), float(md), float(th)


def load_summaries(names: list, template: str) -> dict:
    """network -> its pick --summary, read from template with {name} replaced; each must be that network's."""
    out = {}
    for n in names:
        f = template.replace("{name}", n)
        if not os.path.exists(f):
            raise SystemExit(f"{n}: no summary {f}; run pick {n} ... --summary first")
        sm = json.load(open(f))
        if sm.get("network") != n:
            raise SystemExit(f"{f} is the summary of network {sm.get('network')!r}, not of {n!r}; score {n} again")
        out[n] = sm
    return out


def choose_best(summaries: dict, sets: list) -> str:
    """summaries: network -> its pick --summary. The network with the highest mean average precision over exactly
    these sets, every set with a finite one, all scored at the same recorded settings; on an exact tie the first
    listed."""
    best, best_mean, how = None, None, None
    for name, sm in summaries.items():
        got = sm.get("sets") or {}
        missing = [x for x in sets if x not in got]
        if missing or sorted(got) != sorted(sets):
            raise SystemExit(f"{name}: scored on {', '.join(sorted(got)) or 'no set'}, not on the sets asked for "
                             f"({', '.join(sets)}); score it on these sets again")
        bad = [x for x in sets if mean_ap({x: got[x]}) is None]
        if bad:
            raise SystemExit(f"{name}: no average precision on {', '.join(bad)} (no curated particles there?); "
                             "no network is chosen")
        h = _settings(name, sm)
        if how is not None and h != how:
            raise SystemExit(f"{name}: scored at other settings (scales, spacing, threshold {h}) than the others "
                             f"{how}; score them alike")
        how = h
        m = float(np.mean([got[x]["ap_exact"] for x in sets]))
        print(f"{name}: mean average precision {m:.4f} over {len(sets)} sets", file=sys.stderr, flush=True)
        if best_mean is None or m > best_mean:
            best, best_mean = name, m
    if best is None:
        raise SystemExit("no network to choose from")
    return best


def choose(a):
    if not a.sets or "{name}" not in a.summary:
        raise SystemExit("choose NAME,NAME,... SET,SET,... --summary 'DIR/dev_{name}.json'")
    print(choose_best(load_summaries(a.name.split(","), a.summary), a.sets.split(",")), flush=True)


def pick_set(net, sname, arm, npx, whiten, noflip, threshold=0.5, min_dist=0.5, multiscale=False, scales=pn.GENERAL_SCALES,
             **info):
    dev = next(net.parameters()).device
    s = pb.BenchSet(sname)
    op = s.optics()
    rows, tp = {}, 0.0
    for st in s.stems():
        mic, apix, ctf, r = s.load(st, dev)
        t1 = time.perf_counter()
        img, wa = pn.prepare(mic, apix, s.diameter, ctf if not noflip else None, op, s.meta["dark"], npx=npx, whiten=whiten)
        prob = (pn.score_map_multi(net, mic, apix, s.diameter, ctf if not noflip else None, op, s.meta["dark"], img,
                                   npxs=scales) if multiscale else pn.score_map(net, img))
        c = pn.candidates(prob, img, wa, s.diameter, min_dist)
        ok = (c.xy_a[:, 0] / r.apix >= r.x0) & (c.xy_a[:, 0] / r.apix < r.x1) & (c.xy_a[:, 1] / r.apix >= r.y0) & (c.xy_a[:, 1] / r.apix < r.y1)
        keep = ok & (c.score >= threshold)
        tp += time.perf_counter() - t1
        reg = rg.region_map(mic, apix).ice_margin(c.xy_a, 0.5 * s.diameter)
        rows[st] = dict(xy_a=c.xy_a, score=c.score, keep=keep, local_std=c.local_std, local_mean=c.local_mean, region=reg)
    pb.save_arm(sname, arm, rows, seconds=tp / max(len(rows), 1), **info)
    stems = s.stems()[1::2]
    res = pb.score_arm(rows, s.truth, stems, s.diameter, excluded=s.excluded or None)
    print(sname, arm, f"{tp / max(len(rows), 1) * 1e3:.0f} ms/mic", json.dumps(_json_safe(res)), flush=True)
    return res


def pick(a):
    dev = _device(a)
    net, d = _net(a.name, dev)
    if a.multiscale and ((a.npx or int(d.get("npx", pn.NPX))) != pn.NPX or bool(d.get("whiten", False))):
        raise SystemExit(f"--multiscale scores (picknet.GENERAL_SCALES or --scales) around a base image at {pn.NPX} px per "
                         "diameter without whitening (as DeepPick runs the general model): this network or --npx differs")
    npx = a.npx or int(d.get("npx", pn.NPX))
    scales = a.scales if a.scales is not None else pn.GENERAL_SCALES
    # what scored the picks goes with them (the arm's info), so two scorings of one network are told apart
    how = dict(scales=list(scales) if a.multiscale else [npx], min_dist=a.min_dist, threshold=a.threshold)
    # the stored weights' precision: float16 for a file packed by ship.py (as shipped), float32 for a checkpoint
    weights = next((str(v.dtype).replace("torch.", "") for v in d["model"].values() if v.is_floating_point()), "")
    out = {}
    for sname in a.sets.split(","):
        out[sname] = pick_set(net, sname, a.arm or a.name, npx, bool(d.get("whiten", False)), bool(d.get("noflip", False)),
                              a.threshold, a.min_dist, multiscale=a.multiscale, scales=scales, scored_with=how,
                              weights=weights)
    mean = mean_ap(out)                                 # full precision; rounded only where it is shown
    none = [k for k, r in out.items() if not math.isfinite(r.get("ap_exact", float("nan")))]
    print(f"{a.name}: mean average precision " + (f"{mean:.4f} over {len(out)} sets" if mean is not None else
          f"not given: no average precision on {', '.join(none)} (no curated particles)"), flush=True)
    if a.summary:
        os.makedirs(os.path.dirname(os.path.abspath(a.summary)), exist_ok=True)
        with open(a.summary, "w") as f:
            sm = dict(network=a.name, arm=a.arm or a.name, weights=weights, mean_ap=mean, sets=out, **how)
            json.dump(_json_safe(sm), f, indent=1, allow_nan=False)


def tune(a):
    if a.loss == "ge_bin":
        raise SystemExit("--loss ge_bin is a pretrain option; tune trains with pu or bce (picknet.train)")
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
    ap.add_argument("--loss", default="pu", help="pu / bce (picknet.train), ge_bin (pretrain: the GE-binomial criterion)")
    ap.add_argument("--junk-neg", dest="junk_neg", action="store_true",
                    help="pretrain: what the junk network calls junk is negative where unlabelled")
    ap.add_argument("--prior-factor", dest="prior_factor", default="",
                    help="pretrain with --loss pu: SET=F,... the set's class prior = F x its labelled share (default 1.25)")
    ap.add_argument("--picks", type=int, default=300)
    ap.add_argument("--npz", default="", help="positives / negatives from downstream.py run --route")
    ap.add_argument("--no-neg", dest="no_neg", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-dist", dest="min_dist", type=float, default=0.5, help="pick: candidates this x diameter apart")
    ap.add_argument("--multiscale", action="store_true",
                    help="pick: the scales of picknet.GENERAL_SCALES averaged, as DeepPick runs the general model")
    ap.add_argument("--scales", type=_scales, default=None,
                    help="pick --multiscale: pixels per diameter averaged, e.g. 16,20,24,28 (default picknet.GENERAL_SCALES)")
    ap.add_argument("--summary", default="",
                    help="pick: write the per-set scores and their mean (mean_ap, full precision) to this JSON file; "
                         "choose: the summaries' path with {name} for the network")
    ap.add_argument("--init-seed", dest="init_seed", type=int, default=None,
                    help="pretrain: seed of the default generator that draws the initial weights (default: PyTorch's "
                         "own, random in every process, as for the shipped network; the run's seed is stored as init_seed)")
    ap.add_argument("--device", default="", help="torch device (default: cuda when available, else cpu)")
    a = ap.parse_args()
    if a.scales is not None and not a.multiscale:
        ap.error("--scales sets the scales of --multiscale; give both")
    dict(pretrain=pretrain, pick=pick, tune=tune, choose=choose)[a.what](a)

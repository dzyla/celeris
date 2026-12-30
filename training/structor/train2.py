# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training: the second stage (graph2.Stage2) on frozen-detector caches (mkcache.py).

    python train2.py TRAIN_CACHE[,TRAIN_CACHE2] VAL_CACHE OUT.pt [--steps 8000] [--dens] [--feat] [--edens] [--ipa]
                     [--passes 2]

Supervision (labels fixed per map from the cached candidates at their detector positions): each deposited C-alpha
matched one-to-one within MATCH_A (evaluate.match: most pairs, then least distance). Matched candidates: keep = 1,
Huber C-alpha loss (A) on every pass's moved position, Huber N / C point loss through the moved frame, residue type. Matches are fixed from the input positions for every
pass (identities do not swap as nodes move); edge targets are recomputed on each pass's graph.
Unmatched: keep = 0, except candidates more than 5 A from any deposited protein atom that lie in density the
deposited model does not explain as protein (within 3 A of another deposited heavy atom, or map value above
data.IGN_LEVEL), whose keep loss is masked (stage 1's rule). Links: on the graph's edges (i, j), successor of i = the
candidate matched to the deposited next residue of i's match; predecessor likewise; "end" when the deposited residue
has no neighbour on that side (and for unmatched i); "unavailable" when it has one that is matched to no candidate or
is not among i's edges. Masked: nodes outside a training crop's core, successor (predecessor) of a residue whose deposited
next (previous) residue lies outside the box (mkcache t_cut_n / t_cut_p) or is matched to a candidate outside the crop,
and of a node whose matched neighbour is in the crop but not among its graph edges (counted as miss<pass>).
Loss per pass  Lxyz + 0.5 Lframe + Lsucc + Lpred + 0.5 Lkeep + 0.3 Ltype, each normalised by its valid count; the
first of two passes at half weight. Crops: the CORE candidates nearest a random matched candidate (RANDOM_CENTRE of
crops: any candidate), plus the candidates nearest the core within HALO_A (at most CAP); losses on the core only.
Maps: --whole_share of steps from whole-map caches (detector replayed on whole maps: far false positives), the rest
from prep crops (the deposited model + 10 A).
Checkpoint: lowest validation loss (the validation maps whole, every --every steps).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import graph2 as G        # noqa: E402
import evaluate as E      # noqa: E402

MATCH_A = 3.0
CORE, HALO_A, CAP = 2000, 24.0, 8000     # the halo is an approximation of the receptive field (3 layers x 12 A x passes)
IGN_LEVEL = 0.15
W = dict(xyz=1.0, frame=0.5, succ=1.0, pred=1.0, keep=0.5, type=0.3)


def provenance(path):
    z = np.load(path)
    return json.loads(str(z["prov"])) if "prov" in z.files else {}


def require_full_map(paths):
    """Evaluation caches must come from the whole deposited map: a prep crop (cut around the deposited model) hides
    the false positives outside it."""
    bad = [p for p in paths if provenance(p).get("from_prep", True)]
    if bad:
        raise SystemExit(f"{len(bad)} caches made from prep crops (or without provenance), e.g. {bad[0]}")


def load_map(path, floor):
    z = np.load(path)
    c = {k: z[k] for k in z.files if not k.startswith("seq_") and k not in ("prov",)}
    sel = np.flatnonzero(c["score"] >= floor)
    for k in ("ca", "n", "c", "nxt", "prv", "score", "aa_prob", "feat", "vox"):
        c[k] = c[k][sel]
    nc, nt = len(c["ca"]), len(c["t_ca"])
    ti, pi = E.match(c["t_ca"], c["ca"], MATCH_A)
    t_of = -np.ones(nc, np.int64)
    t_of[pi] = ti
    keep_w = np.ones(nc, np.float32)
    un = t_of < 0
    if un.any():
        dp = cKDTree(c["heavy_prot"]).query(c["ca"][un])[0] if len(c["heavy_prot"]) else np.full(un.sum(), 99.0)
        da = cKDTree(c["heavy"]).query(c["ca"][un])[0] if len(c["heavy"]) else np.full(un.sum(), 99.0)
        vpath = os.path.join(os.path.dirname(path), "vol", os.path.basename(path)[:-4] + ".npy")
        dens = np.zeros(un.sum(), np.float32)
        if os.path.exists(vpath):
            v = np.load(vpath, mmap_mode="r")
            q = np.clip(np.rint(c["ca"][un][:, ::-1] / c["sp"]).astype(int), 0, np.array(v.shape) - 1)
            dens = np.asarray(v[q[:, 0], q[:, 1], q[:, 2]], np.float32)
        ign = (dp > 5.0) & ((da < 3.0) | (dens > IGN_LEVEL))
        keep_w[np.flatnonzero(un)[ign]] = 0.0
    c["t_of"], c["keep_w"] = t_of, keep_w
    c["name"] = os.path.basename(path)[:-4]
    c["vpath"] = os.path.join(os.path.dirname(path), "vol", c["name"] + ".npy")
    c["n_truth"] = nt
    return c


def to_state(c, sel, dev):
    T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
    st = {k: T(c[k][sel]) for k in ("ca", "n", "c", "nxt", "prv", "score")}
    st["aa"] = T(c["aa_prob"][sel])
    st["feat"] = T(c["feat"][sel])
    st["R"], st["degen"] = G.frames(st["ca"], st["n"], st["c"])
    return st


def sub_volume(c, sel, dev, margin=10.0, path=None):
    """The map (or another volume on its grid: path) around the crop's candidates (tensor) and the candidates' offset
    into it (A, x y z)."""
    v = np.load(path or c["vpath"], mmap_mode="r")
    sp = c["sp"]
    lo_a = c["ca"][sel].min(0) - margin
    hi_a = c["ca"][sel].max(0) + margin
    lo = np.clip(np.floor(lo_a[::-1] / sp).astype(int), 0, np.array(v.shape))
    hi = np.clip(np.ceil(hi_a[::-1] / sp).astype(int) + 1, 0, np.array(v.shape))
    sub = np.nan_to_num(np.asarray(v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], np.float32), posinf=6e4, neginf=-6e4)
    sub = torch.as_tensor(sub, device=dev)
    return sub, (lo * sp)[::-1].copy()


def labels(c, sel, core, out, dev):
    """Per pass labels on that pass's graph: succ / pred targets per node (edge index, -1 = none, -2 = masked)."""
    t_of = torch.as_tensor(c["t_of"][sel], device=dev)
    tn = torch.as_tensor(np.asarray(c["t_nxt"], np.int64), device=dev)
    nt = len(tn)
    tp = torch.full((nt,), -1, dtype=torch.long, device=dev)
    has = tn >= 0
    tp[tn[has]] = torch.nonzero(has)[:, 0]
    # where is each truth residue matched: inside the crop (local index), outside (-2), unmatched (-1)
    g_of = torch.full((nt,), -1, dtype=torch.long, device=dev)
    full = torch.as_tensor(c["t_of"], device=dev)
    g_of[full[full >= 0]] = -2
    loc = torch.nonzero(t_of >= 0)[:, 0]
    g_of[t_of[loc]] = loc
    src, dst = out["src"], out["dst"]
    N = len(sel)
    ign = (t_of < 0) & (torch.as_tensor(c["keep_w"][sel], device=dev) == 0) if "keep_w" in c else \
        torch.zeros(N, dtype=torch.bool, device=dev)
    res = {}
    cut = {"succ": torch.as_tensor(c["t_cut_n"], device=dev), "pred": torch.as_tensor(c["t_cut_p"], device=dev)}
    for name, nb in (("succ", tn), ("pred", tp)):
        tgt = torch.full((N,), -1, dtype=torch.long, device=dev)
        m = t_of >= 0
        other = torch.full((N,), -1, dtype=torch.long, device=dev)
        other[m] = nb[t_of[m]]                                         # truth index of the neighbour
        okm = m & (other >= 0)
        where = torch.full((N,), -1, dtype=torch.long, device=dev)
        where[okm] = g_of[other[okm]]
        # edges hitting the right node
        hit = (where[src] >= 0) & (dst == where[src])
        e_idx = torch.nonzero(hit)[:, 0]
        tgt[src[e_idx]] = e_idx
        # a real neighbour that is not among this node's edges - matched to no candidate, or matched in the crop but
        # not in the node's graph neighbourhood: "unavailable" (-3), not "end"
        miss = (where >= 0) & (tgt == -1)
        unav = miss | (okm & (where == -1))
        res["miss_" + name] = int(miss.sum())
        res["unav_" + name] = int(unav.sum())
        tgt[unav] = -3
        mask = ~core.clone() | ign                          # ignored (unexplained-density) candidates: no link targets
        mm = m.clone()
        mm[m] = cut[name][t_of[m]]
        mask |= mm | (where == -2)
        tgt[mask] = -2
        res[name] = tgt
    return res


def seg_nll(logp_edge, logp_extra, tgt):
    """tgt per node: edge index (>= 0), -1 end, -3 unavailable, -2 masked; logp_extra (n, 2) = end, unavailable."""
    v = tgt != -2
    if not bool(v.any()):
        return logp_extra.sum() * 0, 0
    lp = torch.where(tgt == -3, logp_extra[:, 1], logp_extra[:, 0]).clone()
    pos = tgt >= 0
    lp[pos] = logp_edge[tgt[pos]]                 # only positive targets index the (possibly empty) edge tensor
    return -(lp[v]).mean(), int(v.sum())


def huber(x, d=1.0):
    return torch.where(x < d, 0.5 * x * x / d, x - 0.5 * d)


def loss_fn(c, sel, core, outs, dev):
    t_of = torch.as_tensor(c["t_of"][sel], device=dev)
    m = (t_of >= 0) & core
    T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
    tca, tn_, tc_ = T(c["t_ca"]), T(c["t_n"]), T(c["t_c"])
    taa = torch.as_tensor(np.asarray(c["t_aa"], np.int64), device=dev)
    kw = T(c["keep_w"][sel]) * core.float()
    tot = 0.0
    stats = {}
    np_ = len(outs)
    for k, o in enumerate(outs):
        wp = 0.5 if (np_ > 1 and k < np_ - 1) else 1.0
        nx = o["next"]
        L = {}
        ti = t_of[m]
        L["xyz"] = huber((nx["ca"][m] - tca[ti]).norm(dim=1)).mean() if bool(m.any()) else nx["ca"].sum() * 0
        fl = []
        for key, tt in (("n", tn_), ("c", tc_)):
            ok = torch.isfinite(tt[ti]).all(1)
            if bool(ok.any()):
                fl.append(huber((nx[key][m][ok] - tt[ti][ok]).norm(dim=1)).mean())
        L["frame"] = sum(fl) / max(len(fl), 1) if fl else nx["ca"].sum() * 0
        lab = labels(c, sel, core, o, dev)
        L["succ"], _ = seg_nll(o["ls"], o["lxs"], lab["succ"])
        L["pred"], _ = seg_nll(o["lp"], o["lxp"], lab["pred"])
        y = (t_of >= 0).float()
        L["keep"] = (F.binary_cross_entropy_with_logits(o["keep"], y, reduction="none") * kw).sum() / kw.sum().clamp_min(1)
        ta = taa[t_of.clamp_min(0)] if len(taa) else torch.full_like(t_of, -1)
        okt = m & (ta >= 0) & (ta < 21)                # class 20 = 'other' (the detector's label) is trained too
        L["type"] = F.cross_entropy(o["aa"][okt], ta[okt]) if bool(okt.any()) else o["aa"].sum() * 0
        tot = tot + wp * sum(W[q] * L[q] for q in W)
        for q, v in L.items():
            stats[f"{q}{k}"] = float(v)
        stats[f"miss{k}"] = lab["miss_succ"] + lab["miss_pred"]
        stats[f"unav{k}"] = lab["unav_succ"] + lab["unav_pred"]
    return tot, stats


RANDOM_CENTRE = 0.25        # share of crops centred on any candidate (far false positives too), not a matched one


def crop(c, rng):
    n = len(c["ca"])
    if n <= CORE:
        sel = np.arange(n)
        return sel, np.ones(n, bool)
    mt = np.flatnonzero(c["t_of"] >= 0)
    any_ = rng.random() < RANDOM_CENTRE or not len(mt)
    centre = c["ca"][rng.integers(n) if any_ else rng.choice(mt)]
    d = np.linalg.norm(c["ca"] - centre, axis=1)
    core = np.argsort(d)[:CORE]
    isc = np.zeros(n, bool)
    isc[core] = True
    dh = cKDTree(c["ca"][core]).query(c["ca"][~isc], distance_upper_bound=HALO_A)[0]   # to the nearest core node
    rest = np.flatnonzero(~isc)
    ok = np.isfinite(dh)
    halo = rest[ok][np.argsort(dh[ok])][: max(CAP - CORE, 0)]
    sel = np.sort(np.concatenate([core, halo]))
    return sel, isc[sel]


def run(model, c, sel, dev):
    if len(sel) == 0:
        return None
    st = to_state(c, sel, dev)
    vol = sp = off = snr = None
    if model.cfg["dens"] or model.cfg.get("edens") or model.cfg.get("snr"):
        vol, off = sub_volume(c, sel, dev)
        if model.cfg.get("snr"):
            snr, _ = sub_volume(c, sel, dev, path=c["snrpath"])
        off = torch.as_tensor(off, dtype=torch.float32, device=dev)
        sp = c["sp"]
    return model(st, vol, sp, off, snr)


def attach_snr(maps, dirs):
    """Maps with a local-SNR file in one of dirs (snr/<EMDB>.npy, made from the half maps) get c["snrpath"]; the others are dropped."""
    out = []
    for c in maps:
        for d in dirs:
            p = os.path.join(d, "snr", c["name"] + ".npy")
            if os.path.exists(p):
                c["snrpath"] = p
                out.append(c)
                break
    return out


def graph_sampler(maps, whole_share, lowres_ids, lowres_share=None, excluded=()):
    """Shares are fractions of all steps. None preserves the original ordering and random stream."""
    names = {c["name"] for c in maps}
    overlap = names.intersection(excluded)
    if overlap:
        raise ValueError(f"graph caches overlap detector or held-out entries: {sorted(overlap)[:5]}")
    whole = [c for c in maps if c["whole"]]
    prep = [c for c in maps if not c["whole"]]
    missing = lowres_ids - {c["name"] for c in prep}
    if missing:
        raise ValueError(f"missing {len(missing)} low-resolution graph caches after filtering: {sorted(missing)[:5]}")
    coarse = [c for c in prep if c["name"] in lowres_ids]
    if lowres_share is not None:
        prep = [c for c in prep if c["name"] not in lowres_ids]
    share = 0.0 if lowres_share is None else lowres_share
    if not (0 <= whole_share <= 1 and 0 <= share <= 1 and whole_share + share <= 1):
        raise ValueError("whole and low-resolution shares must be nonnegative and sum to at most one")
    if (whole_share and not whole) or (share and not coarse) or (whole_share + share < 1 and not prep):
        raise ValueError("requested graph share has an empty pool")
    print(f"{len(whole)} whole maps, {len(prep)} prep crops, {len(coarse)} low-resolution maps, "
          f"whole share {whole_share}, low-resolution share {lowres_share} (None = mixed in prep)", flush=True)

    def sample(rng):
        draw = rng.random()
        pool = whole if draw < whole_share else coarse if draw < whole_share + share else prep
        return pool[rng.integers(len(pool))]
    return sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("val")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--dens", action="store_true")
    ap.add_argument("--feat", action="store_true")
    ap.add_argument("--edens", action="store_true")
    ap.add_argument("--ipa", action="store_true")
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--snr", default="", help="experiment (not used for structor-w2): folders "
                    "with snr/<EMDB>.npy local-SNR maps; only maps that have one")
    ap.add_argument("--snr_channel", action="store_true", help="feed the local SNR to the network (else: the same "
                    "maps without it, the paired control)")
    ap.add_argument("--env", action="store_true", help="experiment (not used for structor-w2): N / CA / C / CB "
                    "pair-distance edge features")
    ap.add_argument("--whole_share", type=float, default=0.35, help="share of steps on whole-map training caches")
    ap.add_argument("--arm_split", help="arm split.json for checking detector exclusions and lowres_s2 coverage")
    ap.add_argument("--lowres_share", type=float, help="explicit fraction of all steps on lowres_s2 (default mixed)")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not 0.0 <= a.whole_share <= 1.0:
        raise SystemExit("--whole_share must be in [0, 1]")
    paths = [p for d in a.train.split(",")                          # --limit per cache folder: both kinds stay
             for p in sorted(glob.glob(os.path.join(d, "*.npz")))[: a.limit or None]]
    t0 = time.time()
    tr = []
    for p in paths:
        try:
            c = load_map(p, a.floor)
        except Exception as ex:                                     # noqa: BLE001
            print("skip", p, repr(ex)[:120], flush=True)
            continue
        if (c["t_of"] >= 0).sum() >= 20:
            c["whole"] = not provenance(p).get("from_prep", True)
            tr.append(c)
    vpaths = sorted(glob.glob(os.path.join(a.val, "*.npz")))
    require_full_map(vpaths)
    va = [load_map(p, a.floor) for p in vpaths]
    if a.snr:
        dirs = a.snr.split(",")
        tr, va = attach_snr(tr, dirs), attach_snr(va, dirs)
        print(f"local SNR maps: {len(tr)} train / {len(va)} val maps kept", flush=True)
    elif a.snr_channel:
        raise SystemExit("--snr_channel needs --snr")
    print(f"{len(tr)} train maps, {len(va)} val maps loaded in {time.time() - t0:.0f} s", flush=True)
    reserved = set()
    excluded = {c["name"] for c in va}
    if a.arm_split:
        with open(a.arm_split) as f:
            split = json.load(f)
        reserved = {e["emdb"] for e in split["lowres_s2"]}
        excluded.update(e["emdb"] for k in ("train", "lowres_det", "ext_det", "val", "test") for e in split.get(k, []))
        if not reserved <= {e["emdb"] for e in split["train_ext"]}:
            raise ValueError("lowres_s2 incomplete in train_ext, regenerate the arm data in a fresh directory")
    elif a.lowres_share is not None:
        ap.error("--lowres_share requires --arm_split")
    sample = graph_sampler(tr, a.whole_share, reserved, a.lowres_share, excluded)
    nfeat = tr[0]["feat"].shape[1]
    model = G.Stage2(d=a.d, layers=a.layers, dens=a.dens, feat=a.feat, passes=a.passes, nfeat=nfeat, edens=a.edens,
                     ipa=a.ipa, snr=a.snr_channel, env=a.env).to(dev)
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters", model.cfg, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    best = 1e9
    hist = []
    agg = []
    for step in range(1, a.steps + 1):
        model.train()
        c = sample(rng)
        sel, core = crop(c, rng)
        outs = run(model, c, sel, dev)
        loss, st = loss_fn(c, sel, torch.as_tensor(core, device=dev), outs, dev)
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            print("skip step", step, c["name"], "non-finite gradient", flush=True)
            sched.step()
            continue
        opt.step()
        sched.step()
        agg.append(st)
        if step % a.every == 0 or step == a.steps:
            model.eval()
            vs = []
            with torch.no_grad():
                for cv in va:
                    sel = np.arange(len(cv["ca"]))
                    if len(sel) == 0:
                        continue
                    try:
                        o = run(model, cv, sel, dev)
                        vs.append(loss_fn(cv, sel, torch.ones(len(sel), dtype=torch.bool, device=dev), o, dev)[1])
                    except torch.OutOfMemoryError:     # a map with very many candidates: one fixed crop of it instead
                        o = None
                        torch.cuda.empty_cache()
                        sel, core = crop(cv, np.random.default_rng(0))
                        print("validation map", cv["name"], "does not fit the card whole:", len(sel), "of", len(cv["ca"]),
                              "candidates, one fixed crop", flush=True)
                        o = run(model, cv, sel, dev)
                        vs.append(loss_fn(cv, sel, torch.as_tensor(core, device=dev), o, dev)[1])
            last = f"{a.passes - 1}"
            vl = float(np.mean([sum(W[q] * v[q + last] for q in W) for v in vs]))
            row = dict(step=step, min=round((time.time() - t0) / 60, 1), val=vl,
                       train={k: round(float(np.mean([s[k] for s in agg])), 4) for k in agg[0]},
                       val_terms={k: round(float(np.mean([s[k] for s in vs])), 4) for k in vs[0]})
            hist.append(row)
            print(json.dumps(row), flush=True)
            agg = []
            ck = dict(state=model.state_dict(), cfg=model.cfg, step=step, val=vl, args=vars(a))
            torch.save(ck, a.out[:-3] + ".last.pt")
            if vl < best:
                best = vl
                torch.save(ck, a.out)
    json.dump(hist, open(a.out[:-3] + ".hist.json", "w"), indent=1)


if __name__ == "__main__":
    main()

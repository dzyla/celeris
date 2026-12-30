# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training: the second stage's inputs - a frozen detector's candidates with decoder features, the map,
and the labels.

    python mkcache.py DATA CKPT OUTDIR --split val            (full maps from DATA/raw: validation / test)
    python mkcache.py DATA CKPT OUTDIR --split train_ext --from_prep [--start 0 --step 1]

Per map OUTDIR/<EMDB>.npz, cache.py's fields (candidates in the map's grid frame, A, x y z, merged at
predict.MERGE_A; the deposited model in the same frame with its labels and entity sequences) plus
  feat        (N, widths[0]) float16 (24 channels for the shipped detector): the detector's last decoder tensor (the
              input of its two heads) mean-pooled over the 3^3 voxels around the candidate's peak voxel, read in the tile that owns the voxel (halo `--halo`)
  vox         (N, 3) int16 peak voxel (z y x)
  t_n, t_c    deposited N / C of each truth residue (NaN when absent; fetch.read_model need_backbone=False)
  t_b         deposited C-alpha B
  t_cut_n / t_cut_p   the residue's deposited next / previous residue lies outside the box (a crop boundary, not an end)
  heavy       every deposited heavy atom (protein, nucleic acid, ligands) in the frame
  t_lres      local resolution at each truth C-alpha (copied from --lres_dir files by position when given, NaN otherwise;
              not used in training)
and OUTDIR/vol/<EMDB>.npy: the network's normalised map (float16, z y x, spacing `sp`) for density patches.
The dense pass is predict.dense with the decoder tensor kept (dense_feat below: same tiles, halo, skip, peaks).
--from_prep (training maps): the detector runs on DATA/prep's crop as cache.from_prep does; everything in that crop's
frame. Candidates far from the deposited model are then missing (the crop is the model + 10 A).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cache as CA        # noqa: E402
import evaluate as E      # noqa: E402
import fetch              # noqa: E402
import predict as P       # noqa: E402

N_FEAT = 16


def forward_feat(model, x):
    """net.UNet3D.forward, also returning the last decoder tensor (the heads' input)."""
    x = model.stem(x)
    cond = getattr(model, "cond", False)
    if cond:
        x = model._film(x, model.film_in)
    skips = []
    for i, enc in enumerate(model.enc):
        if i > 0:
            x = model.down[i - 1](x)
        x = enc(x)
        skips.append(x)
    for j, (up, dec) in enumerate(zip(model.up, model.dec)):
        x = up(x)
        x = dec(torch.cat([x, skips[-2 - j]], 1))
    if cond:
        x = model._film(x, model.film_out)
    return torch.cat([model.geo(x), model.aa(x)], 1), x


# Test-time augmentation: the identity and the three half-turns about the map's axes (each = two axis flips, a proper
# rotation: a single flip would be a mirror image and turn right-handed helices left-handed). Outputs are turned back;
# the offset channels (2:17, five points x (z, y, x)) change sign along the flipped axes. Decoder features come from the
# identity pass only (the second stage was trained on those).
TTA_FLIPS = ((), (2, 3), (2, 4), (3, 4))


def tta_forward(model, xt, flips=TTA_FLIPS):
    o, f = forward_feat(model, xt)
    o, f = o[0].float(), f[0].float()
    pr = torch.sigmoid(o[:2]).clone()
    acc = o.clone()
    n = 1
    for fl in flips:
        if not fl:
            continue
        of, _ = forward_feat(model, torch.flip(xt, fl))
        of = torch.flip(of[0].float(), [d - 1 for d in fl])
        sign = torch.ones(of.shape[0], device=of.device)
        for ax in fl:
            sign[2 + (ax - 2):17:3] = -1.0              # axis ax (2 = z, 3 = y, 4 = x) of each of the five points
        of = of * sign[:, None, None, None]
        pr += torch.sigmoid(of[:2])
        acc[2:] += of[2:]
        n += 1
    acc[2:] /= n
    pr /= n
    acc[:2] = torch.logit(pr.clamp(1e-6, 1 - 1e-6))
    return acc, f


@torch.no_grad()
def dense_feat(vol, model, thr, dev, halo, skip=P.SKIP, tta=False):
    """predict.dense (shift 0) with the 3^3-pooled decoder tensor read at the peaks: ca, score, vec, aa, vox, feat."""
    TILE = P.TILE
    shp = np.array(vol.shape)
    step = TILE - 2 * halo
    ext = [n + (-n) % step for n in vol.shape]
    v = np.pad(vol, [(halo, halo + e - n) for n, e in zip(vol.shape, ext)])
    prob = np.zeros((2,) + tuple(ext), dtype=np.float32)
    keep_vox, keep_out, keep_feat = [], [], []
    c = slice(halo, TILE - halo)
    for z in range(0, ext[0], step):
        for y in range(0, ext[1], step):
            for x in range(0, ext[2], step):
                t = v[z:z + TILE, y:y + TILE, x:x + TILE]
                if skip is not None and t.max() < skip:
                    continue
                xt = torch.from_numpy(np.ascontiguousarray(t))[None, None].to(dev)
                with torch.autocast(dev if dev != "cpu" else "cpu", dtype=torch.bfloat16):
                    if tta:
                        o, f = tta_forward(model, xt)
                    else:
                        o, f = forward_feat(model, xt)
                        o, f = o[0].float(), f[0].float()
                f = F.avg_pool3d(f[None], 3, 1, 1)[0]
                oc, fc = o[:, c, c, c], f[:, c, c, c]
                pc = torch.sigmoid(oc[:2])
                prob[:, z:z + step, y:y + step, x:x + step] = pc.cpu().numpy()
                idx = torch.nonzero((pc > thr).any(0))
                if len(idx):
                    keep_vox.append((idx + torch.tensor([z, y, x], device=idx.device)).cpu().numpy())
                    keep_out.append(oc[:, idx[:, 0], idx[:, 1], idx[:, 2]].T.cpu().numpy())
                    keep_feat.append(fc[:, idx[:, 0], idx[:, 1], idx[:, 2]].T.half().cpu().numpy())
    prob = np.ascontiguousarray(prob[:, :shp[0], :shp[1], :shp[2]])
    if not keep_vox:
        return None
    kv, ko, kf = np.concatenate(keep_vox), np.concatenate(keep_out), np.concatenate(keep_feat)
    inb = np.all((kv >= 0) & (kv < shp), 1)
    kv, ko, kf = kv[inb], ko[inb], kf[inb]
    kflat = np.ravel_multi_index(tuple(kv.T), prob.shape[1:])
    order = np.argsort(kflat)
    kflat = kflat[order]
    pt = torch.from_numpy(prob[:1])
    pk = (pt == F.max_pool3d(pt[None], 3, 1, 1)[0]) & (pt > thr)
    idx = torch.nonzero(pk[0]).numpy()
    rows = order[np.searchsorted(kflat, np.ravel_multi_index(tuple(idx.T), prob.shape[1:]))]
    if not len(rows):
        return None
    base = idx.astype(np.float32)
    g = ko[rows]
    out = dict(score=prob[0][idx[:, 0], idx[:, 1], idx[:, 2]], vox=idx.astype(np.int16), feat=kf[rows])
    out["ca"] = np.clip(base + g[:, 2:5], 0.0, (shp - 1e-3).astype(np.float32))
    vec = g[:, 2:17].reshape(-1, 5, 3) + base[:, None, :]
    vec[:, 0] = out["ca"]
    out["vec"] = vec
    e = np.exp(g[:, 17:] - g[:, 17:].max(1, keepdims=True))
    out["aa"] = e / e.sum(1, keepdims=True)
    return out


def candidates(vol, sp, model, thr, dev, halo, tta=False):
    """Merged candidates (A, x y z in the volume's frame) as cache.py stores them, plus feat / vox."""
    t0 = time.perf_counter()
    c = dense_feat(vol, model, thr, dev, halo, tta=tta)
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    to_a = lambda q: (np.asarray(q, np.float64) * sp)[..., ::-1]
    if c is None:
        z3 = np.zeros((0, 3))
        return dict(ca=z3, n=z3, c=z3, nxt=z3, prv=z3, score=np.zeros(0), aa_prob=np.zeros((0, 21), np.float32),
                    feat=np.zeros((0, model.widths[0]), np.float16), vox=np.zeros((0, 3), np.int16)), time.perf_counter() - t0
    ca = to_a(c["ca"])
    keep = P._nms_merge(ca, c["score"], P.MERGE_A)
    vec = to_a(c["vec"][keep])
    return dict(ca=ca[keep], n=vec[:, 1], c=vec[:, 2], nxt=vec[:, 3], prv=vec[:, 4], score=c["score"][keep],
                aa_prob=c["aa"][keep].astype(np.float32), feat=c["feat"][keep], vox=c["vox"][keep]), \
        time.perf_counter() - t0


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--split", default="val")
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--halo", type=int, default=24)
    ap.add_argument("--tta", action="store_true", help="average the detector over the identity and the three half-turns "
                    "(test-time augmentation; four passes per tile)")
    ap.add_argument("--from_prep", action="store_true")
    ap.add_argument("--lres_dir", default="", help="optional: folder of <EMDB>.truth.npz files (t_ca, t_lres) giving the "
                    "local resolution at each deposited C-alpha; evaluation only, not used in training")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--reverse", action="store_true", help="the list from its end (a second job meeting the first)")
    ap.add_argument("--rotate", type=float, default=0.0, help="start this far into the list (several jobs on one list)")
    a = ap.parse_args()
    assert not (a.split == "test" and a.from_prep)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.join(a.out, "vol"), exist_ok=True)
    model = P.load_model(a.ckpt, dev)
    prov = dict(ckpt=os.path.abspath(a.ckpt), ckpt_sha256=sha(a.ckpt), thr=a.thr, halo=a.halo, tile=P.TILE,
                merge_a=P.MERGE_A, skip=P.SKIP, from_prep=a.from_prep, schema="mb1")
    entries = json.load(open(os.path.join(a.data, "split.json")))[a.split][a.start::a.step]
    if a.reverse:
        entries = entries[::-1]
    if a.rotate:
        k = int(len(entries) * a.rotate)
        entries = entries[k:] + entries[:k]
    for e in entries:
        num = e["emdb"].split("-")[1]
        cp = os.path.join(a.data, "raw", f"{e['pdb']}.cif")
        mp = os.path.join(a.data, "prep", f"{e['emdb']}.npz") if a.from_prep else \
            os.path.join(a.data, "raw", f"emd_{num}.map")
        dst = os.path.join(a.out, e["emdb"] + ".npz")
        if os.path.exists(dst):
            old = json.loads(str(np.load(dst)["prov"]))
            if {k: old.get(k) for k in prov if k != "ckpt"} != {k: v for k, v in prov.items() if k != "ckpt"}:
                raise SystemExit(f"{dst}: made with other settings")
            continue
        if not (os.path.exists(mp) and os.path.exists(cp)):
            print(e["emdb"], "missing input", flush=True)
            continue
        try:
            t = fetch.read_model(cp, need_backbone=False)
            lab, ent = CA.truth_labels(cp)
            assert len(lab) == len(t["ca"]), (len(lab), len(t["ca"]))
            if a.from_prep:
                import data as D
                z = np.load(mp)
                sp = z["spacing"].astype(np.float64)
                vol = D.load_entry(mp, cache=False)["vol"].astype(np.float32)
                shift = (np.asarray(z["org"], np.float64) + z["lo"] * sp)[::-1]
            else:
                d, vs, cands = fetch.read_map(mp)
                shift, _, _ = E.truth_frame(d, vs, cands, t["ca"])
                vol, sp, _ = P.prepare(mp)
                del d
        except Exception as ex:                                       # noqa: BLE001
            print(e["emdb"], "failed", repr(ex)[:200], flush=True)
            continue
        extent = (np.array(vol.shape) * sp)[::-1]
        P.set_res(model, e["res"])
        r, secs = candidates(vol, sp, model, a.thr, dev, a.halo, a.tta)
        tca = t["ca"] - shift
        keep = np.all((tca >= 0) & (tca < extent), 1)
        idx = -np.ones(len(keep), int)
        idx[keep] = np.arange(keep.sum())
        lres = np.full(int(keep.sum()), np.nan, np.float32)
        tp = os.path.join(a.lres_dir, f"{e['emdb']}.truth.npz") if a.lres_dir else ""
        if tp and os.path.exists(tp) and keep.any():
            tz = np.load(tp)
            from scipy.spatial import cKDTree
            dd, jj = cKDTree(tz["t_ca"]).query(tca[keep])
            lres = np.where(dd < 0.01, tz["t_lres"][jj], np.nan).astype(np.float32)
        out = dict(r, t_ca=tca[keep], t_n=(t["n"] - shift)[keep], t_c=(t["c"] - shift)[keep], t_aa=t["aa"][keep],
                   t_chain=t["chain"][keep], t_seqnum=t["seqnum"][keep], t_label_seq=lab[keep], t_entity=ent[keep],
                   t_b=t["b"][keep], t_lres=lres,
                   t_nxt=np.array([idx[j] if j >= 0 else -1 for j in t["nxt"][keep]], np.int32),
                   t_cut_n=np.array([j >= 0 and not keep[j] for j in t["nxt"][keep]], bool),
                   t_cut_p=np.array([j >= 0 and not keep[j] for j in t["prv"][keep]], bool),
                   heavy_prot=(t["heavy_prot"] - shift).astype(np.float32),
                   heavy=(t["heavy"] - shift).astype(np.float32),
                   extent=extent, sp=sp, shift=shift, res=np.float32(e["res"]), seconds=np.float32(secs),
                   prov=np.array(json.dumps(prov)))
        for k, s in CA.entity_sequences(cp).items():
            out[f"seq_{k}"] = np.array(s)
        np.save(os.path.join(a.out, "vol", e["emdb"] + ".npy"), np.clip(vol, -6e4, 6e4).astype(np.float16))  # finite
        tmp = dst[:-4] + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, **out)
        os.replace(tmp, dst)
        print(e["emdb"], e["res"], len(out["ca"]), "candidates", int(keep.sum()), "truth", f"{secs:.1f} s", flush=True)


if __name__ == "__main__":
    main()

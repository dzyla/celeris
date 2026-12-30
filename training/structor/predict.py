# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training: the detector on a whole map, C-alpha / P candidates read out (evaluation and candidate caches).

    r = predict_map(map_path, model)            # dict: ca (N, 3) A x y z in the map's frame, score, aa_prob (N, 21),
                                                #       n, c, nxt, prv (N, 3) A, p (M, 3), p_score, seconds
                                                #       local = the same less `org` (voxel 0 of the map at 0)
    org: Celeris' rule for a map's frame (maputil.mrc_origin): the header's origin, else n?start x voxel size.

Tiles of TILE^3 voxels stepping TILE - 2 HALO; each voxel's outputs come from the one tile whose central part holds it.
The C-alpha / P probabilities are stitched into whole-map arrays and the peaks (3^3 local maxima above `thr`) found
once over the whole map, inside it (the stitched array is cut to the map before the maximum filter: a tile's zero
padding past the map's edge neither gives a peak nor suppresses one); the other outputs are kept
for central voxels above `thr` and read at the peaks. Peaks are moved by their predicted offsets, then candidates
closer than MERGE_A to a stronger one dropped. (Peaks found tile by tile could be lost at a seam: two tiles' halos
disagree about the neighbour.)
HALO here is the evaluation's (16 voxels); the runtime reads its halo from the weight file's settings (24).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D          # noqa: E402
import fetch              # noqa: E402
import net as N           # noqa: E402

TILE = 96
HALO = 16
MERGE_A = 1.5
SKIP = 0.05             # a tile whose density maximum is below this is not run


def device(dev=None):
    return dev or ("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path, dev=None):
    """The detector of a train.py checkpoint (config + state) or of a packed weight file (scripts/structor_weights.py:
    detector config + state, convolutions stored as bfloat16)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "detector" in ck:
        ck = ck["detector"]
    cfg = dict(ck["config"])
    m = N.ResUNet3D(**cfg) if cfg.get("cond") else N.UNet3D(**cfg)
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    return m.to(device(dev)).eval()


def set_res(model, res):
    """The map's resolution for a detector that takes it (net.ResUNet3D); any other detector: nothing."""
    if getattr(model, "cond", False):
        model.res = float(res)


def normalise(vol):
    med = np.median(vol)
    pn = np.percentile(vol, D.NORM_Q)
    return ((vol - med) / max(pn - med, 1e-9)).astype(np.float32)


def prepare(map_path):
    d, vs, cands = fetch.read_map(map_path)
    shape = tuple(max(8, int(round(n * v / fetch.SPACING))) for n, v in zip(d.shape, (vs[2], vs[1], vs[0])))
    sp = np.array([d.shape[0] * vs[2] / shape[0], d.shape[1] * vs[1] / shape[1], d.shape[2] * vs[0] / shape[2]])
    vol = fetch.fourier_resize(d, shape) if tuple(shape) != d.shape else d
    start, origin = np.array(cands[0]), np.array(cands[1])
    org = origin if np.any(origin != 0) else start          # (x y z A; = maputil.mrc_origin)
    return normalise(vol), sp, org


def _nms_merge(pos, score, r):
    from scipy.spatial import cKDTree
    o = np.argsort(-score)
    pos, keep = pos[o], np.ones(len(o), bool)
    tree = cKDTree(pos)
    for i in range(len(pos)):
        if not keep[i]:
            continue
        for j in tree.query_ball_point(pos[i], r):
            if j > i:
                keep[j] = False
    return o[keep]


@torch.no_grad()
def dense(vol, model, thr=0.1, dev=None, skip=SKIP, shift=0, halo=HALO, info=False):
    """Candidates in voxel (z, y, x) coordinates of `vol`.

    The tiles' central parts (TILE - 2 halo) tile the map from voxel -shift (the tile phase; 0 = from voxel 0); a
    tile whose density maximum is below `skip` is not run (None: every tile). The stitched probabilities are cut to
    the map before the 3^3 maximum filter (the zero padding's outputs could suppress a real voxel next to the edge),
    and C-alphas moved by their offsets are kept inside the box [0, n). Returns ca, score, vec (N, 5, 3), aa, vox
    (the peak voxels), p, p_score; with info also prob (2, map) and skipped (map voxels of skipped tiles)."""
    dev = device(dev)
    shp = np.array(vol.shape)
    step = TILE - 2 * halo
    s = int(shift) % step
    ext = [s + n + (-(s + n)) % step for n in vol.shape]           # stitched length: map voxel m at m + s
    v = np.pad(vol, [(halo + s, halo + e - s - n) for n, e in zip(vol.shape, ext)])
    prob = np.zeros((2,) + tuple(ext), dtype=np.float32)
    skipped = np.zeros(tuple(ext), dtype=bool) if info else None
    keep_vox, keep_out = [], []
    c = slice(halo, TILE - halo)
    for z in range(0, ext[0], step):
        for y in range(0, ext[1], step):
            for x in range(0, ext[2], step):
                t = v[z:z + TILE, y:y + TILE, x:x + TILE]
                if skip is not None and t.max() < skip:
                    if info:
                        skipped[z:z + step, y:y + step, x:x + step] = True
                    continue
                xt = torch.from_numpy(np.ascontiguousarray(t))[None, None].to(dev)
                kind = torch.device(dev).type           # (bfloat16 on a GPU, as trained; float32 on the CPU)
                with torch.autocast(kind, dtype=torch.bfloat16, enabled=kind != "cpu"):
                    o = model(xt)[0].float()
                oc = o[:, c, c, c]
                pc = torch.sigmoid(oc[:2])
                prob[:, z:z + step, y:y + step, x:x + step] = pc.cpu().numpy()
                idx = torch.nonzero((pc > thr).any(0))
                if len(idx):
                    keep_vox.append((idx + torch.tensor([z - s, y - s, x - s], device=idx.device)).cpu().numpy())
                    keep_out.append(oc[:, idx[:, 0], idx[:, 1], idx[:, 2]].T.cpu().numpy())
    prob = np.ascontiguousarray(prob[:, s:s + shp[0], s:s + shp[1], s:s + shp[2]])     # the map only
    outs = {k: None for k in ("ca", "score", "vec", "aa", "vox", "p", "p_score")}
    if info:
        outs.update(prob=prob, skipped=skipped[s:s + shp[0], s:s + shp[1], s:s + shp[2]])
    if not keep_vox:
        return outs
    kv = np.concatenate(keep_vox)
    ko = np.concatenate(keep_out)
    inb = np.all((kv >= 0) & (kv < shp), 1)
    kv, ko = kv[inb], ko[inb]
    kflat = np.ravel_multi_index(tuple(kv.T), prob.shape[1:])
    order = np.argsort(kflat)
    kflat = kflat[order]
    pt = torch.from_numpy(prob)
    pk = (pt == F.max_pool3d(pt[None], 3, 1, 1)[0]) & (pt > thr)
    for ch, key in ((0, "ca"), (1, "p")):
        idx = torch.nonzero(pk[ch]).numpy()
        rows = order[np.searchsorted(kflat, np.ravel_multi_index(tuple(idx.T), prob.shape[1:]))]
        if not len(rows):
            continue
        sc = prob[ch][idx[:, 0], idx[:, 1], idx[:, 2]]
        base = idx.astype(np.float32)
        g = ko[rows]
        if key == "ca":
            outs["ca"] = np.clip(base + g[:, 2:5], 0.0, (shp - 1e-3).astype(np.float32))      # inside the box
            outs["score"] = sc
            outs["vox"] = idx
            outs["vec"] = g[:, 2:17].reshape(-1, 5, 3) + base[:, None, :]
            outs["vec"][:, 0] = outs["ca"]
            e = np.exp(g[:, 17:] - g[:, 17:].max(1, keepdims=True))
            outs["aa"] = e / e.sum(1, keepdims=True)
        else:
            outs["p"] = base
            outs["p_score"] = sc
    return outs


def predict_map(map_path, model, thr=0.1, dev=None):
    dev = device(dev)
    t0 = time.perf_counter()
    vol, sp, org = prepare(map_path)
    t1 = time.perf_counter()
    c = dense(vol, model, thr, dev)
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()
    t2 = time.perf_counter()

    def to_a(q):                                  # (z, y, x) voxels -> x y z A
        return (q * sp + org[::-1])[..., ::-1]
    r = dict(seconds=dict(prepare=t1 - t0, network=t2 - t1), sp=sp, org=org)
    r.update(ca=np.zeros((0, 3)), score=np.zeros(0), aa_prob=np.zeros((0, 21)), n=np.zeros((0, 3)),
             c=np.zeros((0, 3)), nxt=np.zeros((0, 3)), prv=np.zeros((0, 3)), p=np.zeros((0, 3)), p_score=np.zeros(0))
    if c["p"] is not None:                         # (a P-only result is kept when no C-alpha was found)
        kp = _nms_merge(to_a(c["p"]), c["p_score"], 3.0)
        r.update(p=to_a(c["p"][kp]), p_score=c["p_score"][kp])
    if c["ca"] is None:
        r["seconds"]["total"] = time.perf_counter() - t0
        r["local"] = {k: r[k] - org for k in ("ca", "n", "c", "nxt", "prv", "p")}
        return r
    keep = _nms_merge(to_a(c["ca"]), c["score"], MERGE_A)
    vec = to_a(c["vec"][keep])
    r.update(ca=to_a(c["ca"][keep]), score=c["score"][keep], aa_prob=c["aa"][keep], n=vec[:, 1], c=vec[:, 2],
             nxt=vec[:, 3], prv=vec[:, 4])
    r["seconds"]["total"] = time.perf_counter() - t0
    r["local"] = {k: r[k] - org for k in ("ca", "n", "c", "nxt", "prv", "p")}
    return r

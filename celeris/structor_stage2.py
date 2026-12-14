# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's stage 2: a graph network over the detector's candidates that keeps, moves and links them (builder
"stage2" of a weight file; structor.BUILDERS).

Every candidate i (detector score >= the network's training floor) is a node with a backbone frame R_i from its
predicted N, C-alpha, C (columns: x along C-alpha -> C, y toward N in the plane, z = x cross y). Edges: the union of
each node's K_NBR nearest neighbours within R_NBR, both directions. Node inputs: detector score, residue-type
probabilities, the lengths of its predicted vectors, the detector's pooled features, a 9^3 patch of the normalised map
at 1 A in the node's frame; edge inputs: the neighbour's atoms in the source's frame, endpoint distances, the relative
rotation, distance bases and N_LINE map samples along the C-alpha -> C-alpha segment. Blocks of attention over each
node's edges with invariant point attention terms (as AlphaFold's structure module); heads: keep (the candidate is a
residue), 21 types, a bounded C-alpha shift and frame rotation, successor / predecessor distributions over the node's
edges plus "end" and "unavailable". Two passes with shared weights, the positions moved between them.
Decoding (`link_stage2`): the final pass's moved candidates, duplicates within DEDUP_A of a stronger one merged, the
ones with keep >= `cut` linked one successor / one predecessor by cost -log p_succ(i -> j) - log p_pred(j <- i), an
open end -log(p_end + p_unavailable) + u (structor_trace.link).
Ported unchanged from the training code (training/structor/graph2.py, train2.to_state); weights in the weight file's "stage2" entry (format STAGE2_FORMAT).
"""
from __future__ import annotations

import math

import numpy as np

STAGE2_FORMAT = 1           # the weight file's "stage2" entry: kind, cfg (Stage2 keywords), state, floor
K_NBR, R_NBR = 16, 12.0
N_RBF = 16
SHIFT_MAX = 2.0
ROT_MAX = 0.5
PATCH = 9                   # density patch edge (voxels at 1 A)
EDGE_CHUNK = 1 << 19        # edges per chunk in messages / edge updates
NODE_CHUNK = 1 << 14        # nodes per chunk in the density patch encoder
N_LINE = 8
ENV_RBF = 8
DEDUP_A = 1.5
N_EDGE = 5 * 3 + 6 + 9 + N_RBF
N_ENV = 16 * ENV_RBF
N_NODE = 1 + 21 + 4 + 1


def needs_map(model) -> bool:
    return bool(model is not None and (model.cfg["dens"] or model.cfg.get("edens")))


# ------------------------------------------------------------------------------------------------- geometry (torch)
def frames(ca, n, c):
    """(N, 3, 3) right-handed frames, columns = axes; a degenerate N (along C-alpha -> C) gets any perpendicular.
    Returns R, degenerate (bool)."""
    import torch
    x = c - ca
    badx = x.norm(dim=1) < 1e-3
    if bool(badx.any()):
        alt = n - ca
        alt = torch.where(alt.norm(dim=1, keepdim=True) < 1e-3, torch.tensor([1.0, 0.0, 0.0], device=ca.device,
                                                                            dtype=ca.dtype).expand_as(x), alt)
        x = torch.where(badx[:, None], alt, x)
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)
    y = n - ca
    y = y - (y * x).sum(1, keepdim=True) * x
    ny = y.norm(dim=1)
    bad = ny < 1e-3
    if bool(bad.any()):
        ez = torch.tensor([0.0, 0.0, 1.0], device=ca.device, dtype=ca.dtype).expand_as(x)
        ey = torch.tensor([0.0, 1.0, 0.0], device=ca.device, dtype=ca.dtype).expand_as(x)
        alt = torch.cross(x, ez, dim=1)
        alt = torch.where(alt.norm(dim=1, keepdim=True) < 1e-3, torch.cross(x, ey, dim=1), alt)
        y = torch.where(bad[:, None], alt, y)
    y = y / y.norm(dim=1, keepdim=True).clamp_min(1e-6)
    z = torch.cross(x, y, dim=1)
    return torch.stack([x, y, z], 2), bad | badx


def rotvec(w):
    """Rodrigues: (N, 3) axis-angle -> (N, 3, 3)."""
    import torch
    th = w.norm(dim=1, keepdim=True).clamp_min(1e-8)
    k = w / th
    K = torch.zeros(len(w), 3, 3, device=w.device, dtype=w.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand(len(w), 3, 3)
    return eye + s * K + (1 - c) * (K @ K)


def knn_edges(ca, k=K_NBR, r=R_NBR, workers=8):
    """Union of directed kNN within r (exact, scipy cKDTree on the host) as an edge list (src, dst) sorted by
    src * N + dst, both directions present."""
    import torch
    from scipy.spatial import cKDTree
    N = len(ca)
    if N < 2:
        z = torch.zeros(0, dtype=torch.long, device=ca.device)
        return z, z
    kk = min(k + 1, N)
    x = ca.detach().float().cpu().numpy()
    d, j = cKDTree(x).query(x, k=kk, distance_upper_bound=r, workers=workers)
    d, j = d.reshape(N, kk), j.reshape(N, kk)
    i = np.broadcast_to(np.arange(N)[:, None], j.shape)
    ok = np.isfinite(d) & (j < N) & (j != i)
    ok &= np.cumsum(ok, 1) <= k                               # at most k per row (coincident points: self may be absent)
    src, dst = i[ok].astype(np.int64), j[ok].astype(np.int64)
    key = np.unique(np.concatenate([src * N + dst, dst * N + src]))
    key = torch.as_tensor(key, device=ca.device)
    return key // N, key % N


def seg_logsoftmax(logit, seg, n, extra):
    """Log-softmax of edge logits grouped by source node `seg` together with per-node logits extra (n, m) (end,
    unavailable): (edge log p, extra log p (n, m))."""
    import torch
    if extra.dim() == 1:
        extra = extra[:, None]
    m = torch.full((n,), -1e9, device=logit.device, dtype=logit.dtype)
    m = m.scatter_reduce(0, seg, logit, "amax", include_self=True)
    m = torch.maximum(m, extra.max(1).values).detach()
    s = torch.exp(extra - m[:, None]).sum(1)
    s = s.index_add(0, seg, torch.exp(logit - m[seg]))
    lse = m + torch.log(s)
    return logit - lse[seg], extra - lse[:, None]


def seg_softmax(logit, seg, n):
    import torch
    m = torch.full((n,) + logit.shape[1:], -1e9, device=logit.device, dtype=logit.dtype)
    m = m.scatter_reduce(0, seg[:, None].expand_as(logit), logit, "amax", include_self=True).detach()
    e = torch.exp(logit - m[seg])
    s = torch.zeros_like(m).index_add(0, seg, e)
    return e / s[seg].clamp_min(1e-20)


def edge_features(st, src, dst):
    import torch
    ca, R = st["ca"], st["R"]
    Rs = R[src]
    loc = lambda p: torch.einsum("ea,eab->eb", p - ca[src], Rs)              # noqa: E731
    okS = (~st["degen"][src]).to(ca.dtype)[:, None]
    okD = (~st["degen"][dst]).to(ca.dtype)[:, None]
    feats = [okS * loc(st[k][dst]) / 4.0 for k in ("ca", "nxt", "prv", "n", "c")]   # frame-dependent: off if degenerate
    sc = lambda x: x.clamp(0, 12)[:, None] / 4.0                              # noqa: E731
    d = (ca[dst] - ca[src]).norm(dim=1)
    feats += [sc((st["nxt"][src] - ca[dst]).norm(dim=1)), sc((st["prv"][dst] - ca[src]).norm(dim=1)),
              sc((st["prv"][src] - ca[dst]).norm(dim=1)), sc((st["nxt"][dst] - ca[src]).norm(dim=1)),
              sc((st["c"][src] - st["n"][dst]).norm(dim=1)), sc((st["c"][dst] - st["n"][src]).norm(dim=1))]
    feats.append(okS * okD * torch.einsum("eab,eac->ebc", Rs, R[dst]).reshape(-1, 9))
    mu = torch.linspace(2.0, R_NBR, N_RBF, device=ca.device)
    feats.append(torch.exp(-((d[:, None] - mu) / 0.75) ** 2))
    return torch.cat(feats, 1)


def virtual_cb(n, ca, c):
    """Ideal C-beta from N, CA, C. The three coefficients are those ProteinMPNN and trRosetta use; they follow from
    ideal backbone geometry (with N-CA 1.458 A, CA-C 1.525 A and N-CA-C 111.2 deg they give CA-CB 1.527 A, N-CA-CB
    110.3 deg, C-CA-CB 110.1 deg): numbers, not code taken from either program."""
    import torch
    b, cc = ca - n, c - ca
    a = torch.cross(b, cc, dim=1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def env_features(st, src, dst):
    """Pair distances among N, CA, C and virtual CB of both residues (16 pairs) in ENV_RBF radial bases (2 - 14 A);
    pairs with an atom of a degenerate frame are zero, CA - CA always kept (cfg env; off in the shipped network)."""
    import torch
    cb = virtual_cb(st["n"], st["ca"], st["c"])
    at = [st["n"], st["ca"], st["c"], cb]
    okS = (~st["degen"][src]).to(st["ca"].dtype)
    okD = (~st["degen"][dst]).to(st["ca"].dtype)
    mu = torch.linspace(2.0, 14.0, ENV_RBF, device=st["ca"].device)
    out = []
    for i, A in enumerate(at):
        for j, B in enumerate(at):
            d = (A[src] - B[dst]).norm(dim=1)
            w = torch.ones_like(d) if (i == 1 and j == 1) else (okS if i != 1 else 1.0) * (okD if j != 1 else 1.0)
            out.append(w[:, None] * torch.exp(-((d[:, None] - mu) / 1.5) ** 2))
    return torch.cat(out, 1)


def node_features(st):
    import torch
    ca = st["ca"]
    sc = lambda x: x.clamp(0, 12)[:, None] / 4.0                              # noqa: E731
    aa = st["aa"] / st["aa"].sum(1, keepdim=True).clamp_min(1e-9)
    return torch.cat([st["score"][:, None], aa, sc((st["nxt"] - ca).norm(dim=1)), sc((st["prv"] - ca).norm(dim=1)),
                      sc((st["n"] - ca).norm(dim=1)), sc((st["c"] - ca).norm(dim=1)), st["degen"][:, None].float()], 1)


def sample_points(vol, sp, pts):
    """Trilinear map values at points pts (..., 3) x y z A (vol (Z, Y, X) tensor, voxel i centred at i * sp, sp z y x
    A); zero outside."""
    import torch
    import torch.nn.functional as F
    shp = torch.tensor(vol.shape, device=pts.device, dtype=pts.dtype)
    spx = torch.as_tensor(sp, device=pts.device, dtype=pts.dtype).flip(0)
    norm = (2 * (pts / spx) + 1) / shp.flip(0) - 1                     # voxel centres (align_corners=False)
    flat = norm.reshape(1, -1, 1, 1, 3)
    out = F.grid_sample(vol[None, None].to(pts.dtype), flat, mode="bilinear", padding_mode="zeros",
                        align_corners=False)
    return out.reshape(pts.shape[:-1])


def edge_density(vol, sp, ca, src, dst, chunk=1 << 20):
    """(E, N_LINE) map values at N_LINE evenly spaced interior points of each segment C-alpha_src -> C-alpha_dst."""
    import torch
    t = torch.arange(1, N_LINE + 1, device=ca.device, dtype=ca.dtype) / (N_LINE + 1)
    out = []
    for s0 in range(0, len(src), chunk):
        a, b = ca[src[s0:s0 + chunk]], ca[dst[s0:s0 + chunk]]
        pts = a[:, None] + t[None, :, None] * (b - a)[:, None]
        out.append(sample_points(vol, sp, pts))
    return torch.cat(out) if out else torch.zeros(0, N_LINE, device=ca.device)


def sample_patches(vol, sp, ca, R, size=PATCH):
    """(N, 1, s, s, s) map patches at 1 A in each node's frame (trilinear)."""
    import torch
    h = (size - 1) / 2
    g = torch.arange(size, device=ca.device, dtype=ca.dtype) - h
    gz, gy, gx = torch.meshgrid(g, g, g, indexing="ij")
    loc = torch.stack([gx, gy, gz], -1).reshape(-1, 3)                 # local frame offsets (A), patch order z y x
    pts = ca[:, None] + torch.einsum("nab,pb->npa", R, loc)
    return sample_points(vol, sp, pts).reshape(len(ca), 1, size, size, size)


def bounded(v, mx):
    """v scaled so that its length is mx tanh(|v|) (smooth, at most mx)."""
    import torch
    nrm = v.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return v * (mx * torch.tanh(nrm) / nrm)


def move(st, shift_local, w):
    """Shift the C-alpha by R shift_local, rotate the frame by exp(w) (in the frame), carry N, C, next, prev rigidly."""
    import torch
    R = st["R"]
    ok = (~st["degen"]).to(R.dtype)[:, None]                  # no equivariant frame: no move
    shift_local, w = shift_local * ok, w * ok
    Rn = R @ rotvec(w.float()).to(R.dtype)
    ca = st["ca"] + torch.einsum("nab,nb->na", R, shift_local)
    out = dict(st)
    for k in ("n", "c", "nxt", "prv"):
        lo = torch.einsum("nab,na->nb", R, st[k] - st["ca"])
        out[k] = ca + torch.einsum("nab,nb->na", Rn, lo)
    out["ca"], out["R"] = ca, Rn
    return out


# ------------------------------------------------------------------------------------------------- network
def _modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Block(nn.Module):
        """Sparse attention over each node's edges (scalar query / key products + an edge-state bias, values =
        neighbour state + edge state); with ipa, invariant point attention terms (learned points on the residue frames,
        a squared-distance penalty per head, value points read back in the receiving frame), gated off where either
        frame is degenerate. Then a feed-forward and an edge update."""

        def __init__(self, d, de, heads, ipa=False, pts=2):
            super().__init__()
            self.h, self.dh, self.ipa, self.P = heads, d // heads, ipa, pts
            self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            self.eb = nn.Linear(de, heads)
            self.ev = nn.Linear(de, d)
            self.o = nn.Linear(d, d)
            self.n1, self.n2, self.ne = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(de)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
            self.eu = nn.Sequential(nn.Linear(2 * d + de, de), nn.GELU(), nn.Linear(de, de))
            if ipa:
                self.qp, self.kp, self.vp = (nn.Linear(d, heads * pts * 3) for _ in range(3))
                self.wp = nn.Parameter(torch.full((heads,), 0.5413))
                self.op = nn.Linear(heads * pts * 4, d)

        def _glob(self, lin, x, R, ca):
            p = lin(x).view(len(x), self.h, self.P, 3)
            return ca[:, None, None] / 10.0 + torch.einsum("nab,nhpb->nhpa", R, p)

        def forward(self, h, e, src, dst, R=None, ca=None, ok=None):
            N = len(h)
            x = self.n1(h)
            q = self.q(x).view(N, self.h, self.dh)
            k = self.k(x).view(N, self.h, self.dh)
            v = self.v(x)
            a = (q[src] * k[dst]).sum(-1) / math.sqrt(self.dh) + self.eb(e)
            if self.ipa:
                g = (ok[src] & ok[dst]).to(a.dtype)
                qg, kg = self._glob(self.qp, x, R, ca), self._glob(self.kp, x, R, ca)
                d2 = ((qg[src] - kg[dst]) ** 2).sum((-1, -2))
                w = F.softplus(self.wp) * math.sqrt(2.0 / (9.0 * self.P))
                a = (a - 0.5 * w * d2 * g[:, None]) / math.sqrt(2.0)
            a = seg_softmax(a, src, N)
            acc = torch.zeros(N, self.h * self.dh, device=h.device, dtype=v.dtype)
            for s0 in range(0, len(src), EDGE_CHUNK):
                sl = slice(s0, s0 + EDGE_CHUNK)
                msg = (a[sl][..., None] * (v[dst[sl]] + self.ev(e[sl])).view(-1, self.h, self.dh)).reshape(
                    -1, self.h * self.dh)
                acc = acc.index_add(0, src[sl], msg)
            upd = self.o(acc)
            if self.ipa:
                vg = self._glob(self.vp, x, R, ca)
                ag = (a * g[:, None])
                agg = torch.zeros(N, self.h, self.P, 3, device=h.device, dtype=vg.dtype)
                agg = agg.index_add(0, src, ag[..., None, None] * vg[dst])
                ws = torch.zeros(N, self.h, device=h.device, dtype=ag.dtype).index_add(0, src, ag)
                loc = torch.einsum("nab,nhpa->nhpb", R, agg - ca[:, None, None] / 10.0 * ws[..., None, None])
                pf = torch.cat([loc.reshape(N, self.h * self.P * 3), loc.norm(dim=-1).reshape(N, self.h * self.P)], 1)
                upd = upd + self.op(pf)
            h = h + upd
            h = h + self.ff(self.n2(h))
            if len(src) <= EDGE_CHUNK:
                e = e + self.eu(torch.cat([self.ne(e), h[src], h[dst]], -1))
            else:
                e = torch.cat([e[s0:s0 + EDGE_CHUNK] + self.eu(torch.cat([self.ne(e[s0:s0 + EDGE_CHUNK]),
                                                                           h[src[s0:s0 + EDGE_CHUNK]],
                                                                           h[dst[s0:s0 + EDGE_CHUNK]]], -1))
                               for s0 in range(0, len(src), EDGE_CHUNK)])
            return h, e

    class PatchEnc(nn.Module):
        def __init__(self, out=32):
            super().__init__()
            self.net = nn.Sequential(nn.Conv3d(1, 16, 3), nn.GELU(), nn.Conv3d(16, 32, 3, stride=2), nn.GELU(),
                                     nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(32, out))

        def forward(self, x):
            return self.net(x)

    class Stage2(nn.Module):
        def __init__(self, d=96, de=32, layers=3, heads=4, dens=False, feat=False, passes=2, nfeat=16, edens=False,
                     ipa=False, pts=2, snr=False, env=False):
            super().__init__()
            if snr:
                raise ValueError("Structor stage 2: a network reading local-SNR maps is not supported here")
            self.cfg = dict(d=d, de=de, layers=layers, heads=heads, dens=dens, feat=feat, passes=passes, nfeat=nfeat,
                            edens=edens, ipa=ipa, pts=pts, snr=snr, env=env)
            nin = N_NODE + (32 if dens else 0) + (nfeat if feat else 0)
            self.patch = PatchEnc(32) if dens else None
            self.ni = nn.Sequential(nn.Linear(nin, d), nn.GELU(), nn.Linear(d, d))
            self.prev = nn.Linear(d, d)
            self.ei = nn.Sequential(nn.Linear(N_EDGE + (N_LINE if edens else 0) + (N_ENV if env else 0), de),
                                    nn.GELU(), nn.Linear(de, de))
            self.blocks = nn.ModuleList(Block(d, de, heads, ipa, pts) for _ in range(layers))
            self.node_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1 + 21 + 3 + 3 + 4))
            self.edge_out = nn.Sequential(nn.LayerNorm(de), nn.Linear(de, de), nn.GELU(), nn.Linear(de, 2))

        def one_pass(self, st, h_prev, vol=None, sp=None, off=None):
            src, dst = knn_edges(st["ca"])
            nf = [node_features(st)]
            if self.patch is not None:
                pe = torch.cat([self.patch(sample_patches(vol, sp, st["ca"][s0:s0 + NODE_CHUNK] - off,
                                                          st["R"][s0:s0 + NODE_CHUNK]))
                                for s0 in range(0, len(st["ca"]), NODE_CHUNK)]) if len(st["ca"]) else \
                    torch.zeros(0, 32, device=st["ca"].device)
                pe = torch.where(st["degen"][:, None], pe * 0.0, pe)
                nf.append(pe)
            if self.cfg["feat"]:
                nf.append(st["feat"])
            h = self.ni(torch.cat(nf, 1))
            if h_prev is not None:
                h = h + self.prev(h_prev)
            ef = edge_features(st, src, dst)
            if self.cfg["edens"]:
                ef = torch.cat([ef, edge_density(vol, sp, st["ca"] - off, src, dst).to(ef.dtype)], 1)
            if self.cfg.get("env"):
                ef = torch.cat([ef, env_features(st, src, dst).to(ef.dtype)], 1)
            e = self.ei(ef)
            ok = ~st["degen"]
            for b in self.blocks:
                h, e = b(h, e, src, dst, st["R"], st["ca"], ok)
            no = self.node_out(h)
            eo = self.edge_out(e)
            N = len(h)
            ls, lxs = seg_logsoftmax(eo[:, 0], src, N, no[:, 28:30])
            lp, lxp = seg_logsoftmax(eo[:, 1], src, N, no[:, 30:32])
            return dict(h=h, keep=no[:, 0], aa=no[:, 1:22], shift_local=bounded(no[:, 22:25], SHIFT_MAX),
                        rot=bounded(no[:, 25:28], ROT_MAX), src=src, dst=dst, ls=ls, lp=lp,
                        lns=torch.logsumexp(lxs, 1), lnp=torch.logsumexp(lxp, 1))

        def forward(self, st, vol=None, sp=None, off=None):
            outs = []
            h = None
            for _ in range(self.cfg["passes"]):
                o = self.one_pass(st, h, vol, sp, off)
                nst = move(st, o["shift_local"], o["rot"])
                o["next"] = nst
                outs.append(o)
                h = o["h"]
                st = {kk: (v.detach() if torch.is_tensor(v) else v) for kk, v in nst.items()}
            return outs

    return Stage2


_STAGE2_CLASS = None


def load(entry: dict, dev):
    """The network of a weight file's "stage2" entry (on dev, eval mode)."""
    global _STAGE2_CLASS
    if int(entry.get("format", 1)) > STAGE2_FORMAT:
        raise ValueError(f"Structor: stage-2 entry format {entry['format']} is newer than this code's {STAGE2_FORMAT}: "
                         f"update Celeris")
    if _STAGE2_CLASS is None:
        _STAGE2_CLASS = _modules()
    m = _STAGE2_CLASS(**entry["cfg"])
    m.load_state_dict({k: v.float() for k, v in entry["state"].items()})
    m.floor = float(entry.get("floor", 0.05))
    return m.to(dev).eval()


# ------------------------------------------------------------------------------------------------- decoding
def to_state(c, sel, dev):
    import torch
    T = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)     # noqa: E731
    st = {k: T(c[k][sel]) for k in ("ca", "n", "c", "nxt", "prv", "score")}
    st["aa"] = T(c["aa_prob"][sel])
    st["feat"] = T(c["feat"][sel])
    st["R"], st["degen"] = frames(st["ca"], st["n"], st["c"])
    return st


def infer(model, c, dev, vol=None, sp=None) -> dict:
    """The network on candidates c (A, voxel 0 of the map at 0) above its training floor; vol = the detector's input
    (normalised, spacing sp z y x) when the network reads the map. Returns the final pass's moved candidates: pos, n,
    c, keep, aa (21), edges src / dst with ls / lp, open-end lns / lnp, order (kept after merging duplicates)."""
    import torch
    from .structor_nets import nms_merge
    keep = np.flatnonzero(c["score"] >= model.floor)
    c = {k: c[k][keep] for k in ("ca", "n", "c", "nxt", "prv", "score", "aa_prob", "feat")}
    if not len(keep):
        z3 = np.zeros((0, 3), np.float32)
        return dict(pos=z3, n=z3, c=z3, keep=np.zeros(0, np.float32), aa=np.zeros((0, 21), np.float32),
                    order=np.zeros(0, int))
    ts = to_state(c, np.arange(len(keep)), dev)
    vt = off = None
    if needs_map(model):
        if vol is None:
            raise ValueError("Structor stage 2 reads the map: no map given")
        vt = torch.as_tensor(np.asarray(vol, np.float32), device=dev)
        off = torch.zeros(3, device=dev)
    with torch.no_grad():
        o = model(ts, vt, sp, off)[-1]
    nx = o["next"]
    g = lambda x: x.float().cpu().numpy()                                     # noqa: E731
    r = dict(pos=g(nx["ca"]), n=g(nx["n"]), c=g(nx["c"]), keep=g(torch.sigmoid(o["keep"])), aa=g(o["aa"].softmax(1)),
             src=o["src"].cpu().numpy(), dst=o["dst"].cpu().numpy(), ls=g(o["ls"]), lp=g(o["lp"]), lns=g(o["lns"]),
             lnp=g(o["lnp"]))
    r["order"] = nms_merge(r["pos"], r["keep"], DEDUP_A) if len(r["pos"]) else np.zeros(0, int)
    return r


def links(r, idx, u):
    """Successor over nodes idx (indices into r) from stage 2's heads; probability on edges to nodes left out (below
    the cut, merged) goes to the open side."""
    from . import structor_trace as tr
    n = len(idx)
    if n < 2:
        return -np.ones(n, int)
    loc = -np.ones(len(r["pos"]), int)
    loc[idx] = np.arange(n)
    N = len(r["pos"])
    key = r["src"].astype(np.int64) * N + r["dst"]
    rev = np.searchsorted(key, r["dst"].astype(np.int64) * N + r["src"])
    ok = (loc[r["src"]] >= 0) & (loc[r["dst"]] >= 0)
    cost = -(r["ls"] + r["lp"][rev])
    e = np.stack([loc[r["src"][ok]], loc[r["dst"][ok]]], 1)
    drop = (loc[r["src"]] >= 0) & (loc[r["dst"]] < 0)
    ps = np.exp(r["lns"][idx].astype(np.float64))
    pp = np.exp(r["lnp"][idx].astype(np.float64))
    np.add.at(ps, loc[r["src"][drop]], np.exp(r["ls"][drop].astype(np.float64)))
    np.add.at(pp, loc[r["src"][drop]], np.exp(r["lp"][drop].astype(np.float64)))
    return tr.link(n, e, cost[ok], -np.log(np.clip(ps, 1e-30, None)) + u, -np.log(np.clip(pp, 1e-30, None)) + u)

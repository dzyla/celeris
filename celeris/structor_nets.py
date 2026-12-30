# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's networks: the detector (a residual 3D U-Net on a ~1 A grid) and the learnt linker (sparse attention over
the detected C-alpha candidates), and the detector's pass over a whole map.

The training code (training/structor/) trains these classes; the weights are read from structor.py's weight file
(structor.load_weights), never from a training run's checkpoint.

Detector output channels per voxel:
  0      C-alpha heat map logit (1 at the voxel nearest each C-alpha, Gaussian around it)
  1      nucleic-acid P heat map logit
  2:17   vectors in voxels from the voxel to: its C-alpha, N, C, the next C-alpha, the previous C-alpha (5 x 3)
  17:38  residue type logits (20 amino acids + other)
The map is resampled to SPACING A (exact Fourier crop / pad), normalised as (x - median) / (p99.99 - median), run in
tiles of TILE^3 voxels stepping TILE - 2 halo (each voxel's outputs from the one tile whose central part holds it); the
C-alpha probabilities are stitched over the whole map and its peaks (3^3 local maxima above thr) read out once, moved
by their predicted offsets, then candidates closer than MERGE_A to a stronger one dropped.

Linker: each candidate a token attending to its K_NBR nearest candidates within R_NBR, in its own backbone frame
(rotation / translation invariant); heads: successor / predecessor among the neighbours or none, real, residue type.
The assembler's edge cost is -log p_succ(i -> j) - log p_pred(j <- i), a node's end cost -log p_none.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_AA = 21
SPACING = 1.0               # the detector's grid (A)
NORM_Q = 99.99              # x = (raw - median) / (p99.99 - median)
TILE = 96
MERGE_A = 1.5
SKIP = 0.05                 # a tile whose density maximum is below this is not run
K_NBR, R_NBR = 16, 12.0     # the linker's neighbour lists
N_RBF = 16
LINK_CAP = 60000            # candidates per linker call (more: spatial tiles with a 4 x R_NBR halo)
LINK_HALO = 48.0


# ------------------------------------------------------------------------------------------------- detector
def _gn(c):
    return nn.GroupNorm(min(8, c // 4), c)


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, padding=1, bias=False)
        self.n1 = _gn(cout)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.n2 = _gn(cout)
        self.skip = nn.Conv3d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        y = F.silu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.silu(y + self.skip(x))


class UNet3D(nn.Module):
    def __init__(self, widths=(16, 32, 64, 128), blocks=(1, 1, 2, 2)):
        super().__init__()
        self.widths = tuple(widths)
        self.blocks = tuple(blocks)
        self.stem = Block(1, widths[0])
        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        for i, w in enumerate(widths):
            cin = widths[0] if i == 0 else widths[i - 1]
            if i > 0:
                self.down.append(nn.Conv3d(cin, cin, 2, stride=2))
            self.enc.append(nn.Sequential(*[Block(cin if k == 0 else w, w) for k in range(blocks[i])]))
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(widths) - 1, 0, -1):
            self.up.append(nn.ConvTranspose3d(widths[i], widths[i - 1], 2, stride=2))
            self.dec.append(Block(2 * widths[i - 1], widths[i - 1]))
        w0 = widths[0]
        self.geo = nn.Sequential(Block(w0, w0), nn.Conv3d(w0, 2 + 15, 1))
        self.aa = nn.Sequential(Block(w0, 2 * w0), nn.Conv3d(2 * w0, N_AA, 1))

    def features(self, x):
        """The heads' outputs and the last decoder tensor (the heads' input)."""
        x = self.stem(x)
        skips = []
        for i, enc in enumerate(self.enc):
            if i > 0:
                x = self.down[i - 1](x)
            x = enc(x)
            skips.append(x)
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = up(x)
            x = dec(torch.cat([x, skips[-2 - j]], 1))
        return torch.cat([self.geo(x), self.aa(x)], 1), x

    def forward(self, x):
        return self.features(x)[0]

    def config(self):
        return dict(widths=self.widths, blocks=self.blocks)


RESIZE_BYTES = 34       # fourier_resize's peak per voxel of the larger of the two grids: 32 measured on a GPU (200 to
                        # 900 px maps, to a finer and to a coarser grid), and a margin


def fourier_resize(vol, shape, dev=None):
    """Exact Fourier crop / pad of a real 3D map to `shape` (values kept: scaled by the voxel-count ratio). Cropping to
    an even length: the new Nyquist bin also takes the +m/2 coefficient; padding from an even length: the old Nyquist
    coefficient split between -n/2 and +n/2. Each intermediate is dropped as soon as the next is made (the peak is
    RESIZE_BYTES per voxel, not the sum of all of them)."""
    t = torch.from_numpy(np.array(vol, dtype=np.float32))
    if dev is not None:
        t = t.to(dev)
    Fq = torch.fft.fftn(t)
    del t
    Fq = torch.fft.fftshift(Fq)
    for ax, m in enumerate(shape):
        Fq = _resize_axis(Fq, ax, int(m))
    Fq = torch.fft.ifftshift(Fq)
    r = torch.fft.ifftn(Fq)
    del Fq
    r = r.real * (np.prod(shape) / np.prod(vol.shape))
    return r.float().cpu().numpy()


def resize_device(n_in, n_out, dev, who: str = "Structor"):
    """Where a map of n_in voxels is resampled to n_out: dev when its free memory holds the transform, else the host;
    refused when neither does."""
    from . import engine, gpu
    need = RESIZE_BYTES * max(int(n_in), int(n_out))
    if dev is not None and gpu.is_gpu(dev):
        if need <= engine.gpu_free(dev):
            return dev
        dev = None
    free = engine._host_available()
    if need > free:
        raise ValueError(f"{who}: resampling the map for the detector needs {need / 2 ** 30:.0f} GB of memory and "
                         f"{free / 2 ** 30:.0f} GB are free: crop the map to the molecule or bin it first")
    return dev


def _resize_axis(Fq, ax, m):
    n = Fq.shape[ax]
    if m == n:
        return Fq
    if m < n:
        lo = n // 2 - m // 2
        out = Fq.narrow(ax, lo, m).clone()
        if m % 2 == 0:
            out.narrow(ax, 0, 1).add_(Fq.narrow(ax, n // 2 + m // 2, 1))
        return out
    shape = list(Fq.shape)
    shape[ax] = m
    out = Fq.new_zeros(shape)
    lo = m // 2 - n // 2
    out.narrow(ax, lo, n).copy_(Fq)
    if n % 2 == 0:
        half = Fq.narrow(ax, 0, 1) / 2
        out.narrow(ax, lo, 1).copy_(half)
        out.narrow(ax, m // 2 + n // 2, 1).copy_(half)
    return out


def normalise(vol):
    med = np.median(vol)
    pn = np.percentile(vol, NORM_Q)
    return ((vol - med) / max(pn - med, 1e-9)).astype(np.float32)


def prepare(vol, voxel_xyz, dev=None):
    """A (z, y, x) map with voxel sizes (x, y, z) A -> the detector's input (normalised, on the ~SPACING A grid) and
    its spacing per axis (z, y, x). Voxel 0 stays at the same place (A): positions read on the new grid are in the
    frame of the map's voxel 0. A map whose transform the device's free memory does not hold is resampled on the host
    (resize_device)."""
    vs = voxel_xyz
    shape = tuple(max(8, int(round(n * v / SPACING))) for n, v in zip(vol.shape, (vs[2], vs[1], vs[0])))
    sp = np.array([vol.shape[0] * vs[2] / shape[0], vol.shape[1] * vs[1] / shape[1], vol.shape[2] * vs[0] / shape[2]])
    if tuple(shape) != vol.shape:       # (on the host when the GPU's free memory does not hold the transform)
        v = fourier_resize(vol, shape, resize_device(np.prod(vol.shape), np.prod(shape), dev))
    else:
        v = np.asarray(vol, np.float32)
    return normalise(v), sp


def nms_merge(pos, score, r):
    """Indices kept, strongest first: each drops the weaker ones within r of it."""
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


class Tiles:
    """The detector's pass over a (normalised) map kept tile by tile: run(keep= / box=) runs the tiles asked for that
    have not run yet, peaks(box=) reads the C-alpha peaks out of the tiles run (the whole map, or a box of voxels). dense
    = one Tiles over the whole map (or its keep) and its peaks; Exemplar's Build here (modelgrow) keeps one per map and
    runs only the tiles around each place it scans. Only the C-alpha channel's probabilities are kept (the peaks read
    nothing else)."""

    def __init__(self, vol, model, thr, dev, halo, skip=SKIP):
        self.shp = np.array(vol.shape)
        self.halo, self.step = int(halo), TILE - 2 * int(halo)
        self.ext = [n + (-n) % self.step for n in vol.shape]
        self.v = np.pad(vol, [(halo, halo + e - n) for n, e in zip(vol.shape, self.ext)])
        self.prob = np.zeros(tuple(self.ext), dtype=np.float32)
        self.model, self.thr, self.dev, self.skip = model, thr, dev, skip
        st = self.step
        self.tiles = [(z, y, x) for z in range(0, self.ext[0], st) for y in range(0, self.ext[1], st)
                      for x in range(0, self.ext[2], st)]
        self.out = {}                   # tile index -> (voxels above thr, their outputs, their pooled features)
        self.done = set()

    @property
    def vol(self):
        """The (normalised) map the tiles read, without the padding."""
        h = self.halo
        return self.v[h:h + self.shp[0], h:h + self.shp[1], h:h + self.shp[2]]

    @torch.no_grad()
    def run(self, keep=None, box=None, on_tile=None, stats=None) -> int:
        """The tiles not run yet whose central part holds a True voxel of keep (a boolean map on vol's grid) / meets box
        ((lo, hi) voxels z y x, hi exclusive) / all; stats gets tiles / tiles_skipped. Returns the tiles run now."""
        step, halo, thr = self.step, self.halo, self.thr
        c = slice(halo, TILE - halo)
        kind = torch.device(self.dev).type
        n_out = ran = last = 0
        for k, (z, y, x) in enumerate(self.tiles):
            if keep is not None and not keep[z:z + step, y:y + step, x:x + step].any():
                n_out += 1
                continue
            if box is not None and not all(o < b and a < o + step for a, b, o in zip(box[0], box[1], (z, y, x))):
                n_out += 1
                continue
            if k in self.done:
                continue
            t = self.v[z:z + TILE, y:y + TILE, x:x + TILE]
            if self.skip is not None and t.max() < self.skip:
                self.done.add(k)
                continue
            xt = torch.from_numpy(np.ascontiguousarray(t))[None, None].to(self.dev)
            with torch.autocast(kind, dtype=torch.bfloat16):
                o, f = self.model.features(xt)
            o, f = o[0].float(), F.avg_pool3d(f.float(), 3, 1, 1)[0]
            oc, fc = o[:, c, c, c], f[:, c, c, c]
            pc = torch.sigmoid(oc[:2])
            self.prob[z:z + step, y:y + step, x:x + step] = pc[0].cpu().numpy()
            idx = torch.nonzero((pc > thr).any(0))
            if len(idx):
                self.out[k] = ((idx + torch.tensor([z, y, x], device=idx.device)).cpu().numpy(),
                               oc[:, idx[:, 0], idx[:, 1], idx[:, 2]].T.cpu().numpy(),
                               fc[:, idx[:, 0], idx[:, 1], idx[:, 2]].T.half().cpu().numpy())
            self.done.add(k)                     # (only once its results are in: a tile that failed runs again)
            ran += 1
            if on_tile is not None:
                on_tile(k + 1, len(self.tiles))
                last = k + 1
        if on_tile is not None and ran and last < len(self.tiles):
            on_tile(len(self.tiles), len(self.tiles))   # (the trailing tiles were not run: the pass is still at its end)
        if stats is not None:
            stats.update(tiles=len(self.tiles), tiles_skipped=n_out)
        return ran

    def peaks(self, box=None):
        """C-alpha peaks of the tiles run in voxels (z, y, x): ca, score, vec (N, 5, 3), aa (N, 21), vox, feat; None
        without a peak. box ((lo, hi) voxels): only peaks inside it (the 3^3 maximum test reads one voxel beyond)."""
        shp, thr = self.shp, self.thr
        keys = sorted(self.out)
        if not keys:
            return None
        kv = np.concatenate([self.out[k][0] for k in keys])
        ko = np.concatenate([self.out[k][1] for k in keys])
        kf = np.concatenate([self.out[k][2] for k in keys])
        inb = np.all((kv >= 0) & (kv < shp), 1)
        lo, hi = np.zeros(3, int), shp.copy()
        if box is not None:
            lo = np.maximum(np.asarray(box[0], int) - 1, 0)
            hi = np.minimum(np.asarray(box[1], int) + 1, shp)
            if (hi <= lo).any():
                return None
            inb &= np.all((kv >= lo) & (kv < hi), 1)
        kv, ko, kf = kv[inb], ko[inb], kf[inb]
        sub = np.ascontiguousarray(self.prob[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        kflat = np.ravel_multi_index(tuple((kv - lo).T), sub.shape)
        order = np.argsort(kflat)
        kflat = kflat[order]
        pt = torch.from_numpy(sub[None])
        pk = (pt == F.max_pool3d(pt[None], 3, 1, 1)[0]) & (pt > thr)
        idx = torch.nonzero(pk[0]).numpy()
        if box is not None:
            g = idx + lo
            idx = idx[np.all((g >= np.asarray(box[0])) & (g < np.asarray(box[1])), 1)]
        if not len(idx):
            return None
        rows = order[np.searchsorted(kflat, np.ravel_multi_index(tuple(idx.T), sub.shape))]
        idx = idx + lo
        base = idx.astype(np.float32)
        g = ko[rows]
        out = dict(score=self.prob[idx[:, 0], idx[:, 1], idx[:, 2]], vox=idx.astype(np.int16), feat=kf[rows])
        out["ca"] = np.clip(base + g[:, 2:5], 0.0, (shp - 1e-3).astype(np.float32))
        vec = g[:, 2:17].reshape(-1, 5, 3) + base[:, None, :]
        vec[:, 0] = out["ca"]
        out["vec"] = vec
        e = np.exp(g[:, 17:] - g[:, 17:].max(1, keepdims=True))
        out["aa"] = e / e.sum(1, keepdims=True)
        return out


def dense(vol, model, thr, dev, halo, skip=SKIP, on_tile=None, keep=None, stats=None, hold=None):
    """C-alpha peaks of the whole (normalised) map in voxels (z, y, x): ca, score, vec (N, 5, 3), aa (N, 21), vox,
    feat (the heads' input mean-pooled over 3^3 voxels at the peak; for a stage-2 model). None without a peak.
    on_tile(i, n): called after each tile (progress). keep: a boolean map on vol's grid; a tile whose central part
    holds no True voxel is not run (structor.Region.tiles); stats gets tiles / tiles_skipped; hold (a dict) gets the
    Tiles as hold["tiles"] before the first tile runs (its probability volume fills in: the job's live view)."""
    t = Tiles(vol, model, thr, dev, halo, skip)
    if hold is not None:
        hold["tiles"] = t
    t.run(keep=keep, on_tile=on_tile, stats=stats)
    return t.peaks()


def as_candidates(c, sp, model):
    """dense's / Tiles.peaks' voxel peaks -> merged candidates (A, x y z, voxel 0 of the map at 0): ca, n, c, nxt, prv
    (N, 3), score, aa_prob (N, 21), feat, vox."""
    to_a = lambda q: (np.asarray(q, np.float64) * sp)[..., ::-1]           # noqa: E731
    if c is None:
        z3 = np.zeros((0, 3))
        return dict(ca=z3, n=z3, c=z3, nxt=z3, prv=z3, score=np.zeros(0), aa_prob=np.zeros((0, 21), np.float32),
                    feat=np.zeros((0, model.widths[0]), np.float16), vox=np.zeros((0, 3), np.int16))
    ca = to_a(c["ca"])
    keep = nms_merge(ca, c["score"], MERGE_A)
    vec = to_a(c["vec"][keep])
    return dict(ca=ca[keep], n=vec[:, 1], c=vec[:, 2], nxt=vec[:, 3], prv=vec[:, 4], score=c["score"][keep],
                aa_prob=c["aa"][keep].astype(np.float32), feat=c["feat"][keep], vox=c["vox"][keep])


def candidates(vol, sp, model, thr, dev, halo, on_tile=None, keep=None, stats=None, hold=None):
    """Merged candidates (A, x y z, voxel 0 of the map at 0): ca, n, c, nxt, prv (N, 3), score, aa_prob (N, 21),
    feat, vox. keep / stats / hold: dense's (tiles to run, what it counted, the Tiles)."""
    return as_candidates(dense(vol, model, thr, dev, halo, on_tile=on_tile, keep=keep, stats=stats, hold=hold), sp, model)


# ------------------------------------------------------------------------------------------------- linker
def frames(ca, n, c):
    """Right-handed orthonormal frames (N, 3, 3), columns = axes, x along C-alpha -> C."""
    x = c - ca
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    y = n - ca
    y = y - (y * x).sum(1, keepdims=True) * x
    bad = np.linalg.norm(y, axis=1) < 1e-3
    if bad.any():                                       # degenerate N: any perpendicular
        alt = np.cross(x[bad], np.array([0.0, 0.0, 1.0]))
        alt[np.linalg.norm(alt, axis=1) < 1e-3] = np.cross(x[bad][np.linalg.norm(alt, axis=1) < 1e-3], [0, 1.0, 0])
        y[bad] = alt
    y = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-6)
    z = np.cross(x, y)
    return np.stack([x, y, z], 2)


def graph(c, sel):
    """Neighbour lists (N, K) (-1 = none) and float32 node / edge features for candidates `sel`."""
    from scipy.spatial import cKDTree
    ca, n_, c_, nx, pv = (c[k][sel].astype(np.float64) for k in ("ca", "n", "c", "nxt", "prv"))
    N = len(ca)
    if N > 1:
        d, j = cKDTree(ca).query(ca, k=min(K_NBR + 1, N), distance_upper_bound=R_NBR)
        d, j = d[:, 1:], j[:, 1:]                           # drop self
        nbr = np.where(np.isfinite(d), j, -1)
    else:
        nbr = -np.ones((N, 0), int)
    if nbr.shape[1] < K_NBR:
        nbr = np.concatenate([nbr, -np.ones((N, K_NBR - nbr.shape[1]), int)], 1)
    R = frames(ca, n_, c_)
    jj = np.maximum(nbr, 0)
    loc = lambda p: np.einsum("nka,nab->nkb", p - ca[:, None], R)          # noqa: E731
    rel = [loc(ca[jj]), loc(nx[jj]), loc(pv[jj]), loc(n_[jj]), loc(c_[jj])]
    dca = np.linalg.norm(ca[jj] - ca[:, None], axis=2)
    dn = np.linalg.norm(nx[:, None] - ca[jj], axis=2)
    dp = np.linalg.norm(pv[jj] - ca[:, None], axis=2)
    dcn = np.linalg.norm(c_[:, None] - n_[jj], axis=2)
    dnc = np.linalg.norm(c_[jj] - n_[:, None], axis=2)
    rot = np.einsum("nab,nkac->nkbc", R, R[jj]).reshape(N, nbr.shape[1], 9)
    mu = np.linspace(2.0, R_NBR, N_RBF)
    rbf = np.exp(-((dca[..., None] - mu) / 0.75) ** 2)
    sc = lambda x: np.clip(x, 0, 12)[..., None] / 4.0                       # noqa: E731
    ef = np.concatenate([r / 4.0 for r in rel] + [sc(dn), sc(dp), sc(dcn), sc(dnc), rot, rbf], 2)
    ef[nbr < 0] = 0
    aa = c["aa_prob"][sel].astype(np.float64)
    nf = np.concatenate([c["score"][sel][:, None], aa / np.maximum(aa.sum(1, keepdims=True), 1e-9),
                         sc(np.linalg.norm(nx - ca, axis=1)), sc(np.linalg.norm(pv - ca, axis=1))], 1)
    return nbr, nf.astype(np.float32), ef.astype(np.float32)


class Layer(nn.Module):
    def __init__(self, d, de, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.eb = nn.Linear(de, heads)
        self.ev = nn.Linear(de, d)
        self.o = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.eu = nn.Sequential(nn.Linear(2 * d + de, de), nn.GELU(), nn.Linear(de, de))
        self.ne = nn.LayerNorm(de)

    def forward(self, h, e, nbr, valid):
        N, K = nbr.shape
        x = self.n1(h)
        q = self.q(x).view(N, 1, self.h, self.dh)
        kv = x[nbr.clamp(min=0)]
        k = self.k(kv).view(N, K, self.h, self.dh)
        v = (self.v(kv) + self.ev(e)).view(N, K, self.h, self.dh)
        a = (q * k).sum(-1) / math.sqrt(self.dh) + self.eb(e)            # (N, K, H)
        a = a.masked_fill(~valid[..., None], -1e4).softmax(1)
        a = a.masked_fill(~valid[..., None], 0.0)    # a node without neighbours gets no message
        h = h + self.o((a[..., None] * v).sum(1).reshape(N, self.h * self.dh))
        h = h + self.ff(self.n2(h))
        e = e + self.eu(torch.cat([self.ne(e), h[:, None].expand(-1, K, -1), h[nbr.clamp(min=0)]], -1))
        return h, e


class Linker(nn.Module):
    def __init__(self, dn, de, d=128, de_h=64, layers=4, heads=4):
        super().__init__()
        self.ni = nn.Sequential(nn.Linear(dn, d), nn.GELU(), nn.Linear(d, d))
        self.ei = nn.Sequential(nn.Linear(de, de_h), nn.GELU(), nn.Linear(de_h, de_h))
        self.layers = nn.ModuleList(Layer(d, de_h, heads) for _ in range(layers))
        self.edge_out = nn.Sequential(nn.LayerNorm(de_h), nn.Linear(de_h, de_h), nn.GELU(), nn.Linear(de_h, 2))
        self.none_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        self.real_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.aa_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 21))
        self.cfg = dict(dn=dn, de=de, d=d, de_h=de_h, layers=layers, heads=heads)

    def forward(self, nf, ef, nbr):
        valid = nbr >= 0
        h, e = self.ni(nf), self.ei(ef)
        for L in self.layers:
            h, e = L(h, e, nbr, valid)
        eo = self.edge_out(e).masked_fill(~valid[..., None], -1e4)
        no = self.none_out(h)
        succ = torch.cat([eo[..., 0], no[:, :1]], 1)
        pred = torch.cat([eo[..., 1], no[:, 1:]], 1)
        return succ, pred, self.real_out(h)[:, 0], self.aa_out(h)


def _link_forward(model, c, sel):
    nbr, nf, ef = graph(c, sel)
    T = lambda x, t: torch.as_tensor(x, dtype=t)                           # noqa: E731
    with torch.no_grad():
        s, p, r, a = model(T(nf, torch.float32), T(ef, torch.float32), T(nbr, torch.long))
    return nbr, s.log_softmax(1).numpy(), p.log_softmax(1).numpy()


def linker_out(model, c, sel, cap=LINK_CAP):
    """Global nbr (N, K) and log p_succ / log p_pred (N, K + 1) for candidates `sel` (on the CPU, as trained and
    measured), in spatial tiles with a 4 x R_NBR halo when there are more than cap (the same result as one call)."""
    ca = c["ca"][sel]
    N = len(sel)
    if N <= cap:
        return _link_forward(model, c, sel)
    lo, hi = ca.min(0), ca.max(0) + 1e-3
    dens = N / np.prod(hi - lo + 2 * LINK_HALO)
    L = max(24.0, (cap / dens) ** (1 / 3) - 2 * LINK_HALO)
    key = np.floor((ca - lo) / L).astype(int)
    K = K_NBR
    nbr_g = -np.ones((N, K), int)
    ls_g = np.zeros((N, K + 1), np.float32)
    lp_g = np.zeros((N, K + 1), np.float32)
    done = np.zeros(N, bool)
    kk = np.ravel_multi_index(tuple(key.T), key.max(0) + 1)
    for t in np.unique(kk):
        own = np.flatnonzero(kk == t)
        b0 = lo + key[own[0]] * L - LINK_HALO
        b1 = b0 + L + 2 * LINK_HALO
        chunk = np.flatnonzero(np.all((ca >= b0) & (ca < b1), 1))
        nbr, ls, lp = _link_forward(model, c, sel[chunk])
        pos = np.searchsorted(chunk, own)
        nbr_g[own] = np.where(nbr[pos] >= 0, chunk[np.maximum(nbr[pos], 0)], -1)
        ls_g[own], lp_g[own] = ls[pos], lp[pos]
        done[own] = True
    assert done.all()
    return nbr_g, ls_g, lp_g


def edge_costs(nbr, ls, lp):
    """Edges (i, j), their costs -log p_succ(i -> j) - log p_pred(j <- i) (p_pred read at i's slot in j's list; -20
    when i is not in j's list), and the end costs -log p_none (out, in)."""
    N, K = nbr.shape
    ii = np.repeat(np.arange(N), K)
    jj = nbr.reshape(-1)
    ks = np.tile(np.arange(K), N)
    ok = jj >= 0
    ii, jj, ks = ii[ok], jj[ok], ks[ok]
    hit = nbr[jj] == ii[:, None]
    has = hit.any(1)
    lpj = np.where(has, lp[jj, hit.argmax(1)], -20.0)
    cost = -ls[ii, ks] - lpj
    return np.stack([ii, jj], 1), cost, -ls[:, K], -lp[:, K]

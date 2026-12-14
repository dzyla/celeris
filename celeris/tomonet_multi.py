# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The pretrained tomogram picker: one 3D U-Net trained on annotated tomograms of many data sets, with a heatmap per
known particle class and a generic (class-agnostic) particle heatmap.

The design follows the learned picker of tomonet.py (heatmap peaks with CenterNet's penalty-reduced focal loss and
max-pool NMS, Zhou et al. 2019; the non-negative PU risk, Kiryo et al. 2017) and the leading entries of the CZII
cryo-ET object-identification challenge (Peck et al. 2026): a fixed working voxel (APIX, 10 Å), one output channel per
class, rotation / flip augmentation. What many data sets need on top:

- partial labels: a data set annotates some classes only; a class channel enters the loss only on the data sets that
  annotate it (`Volume.classes`), elsewhere it is left out;
- incomplete labels: no data set has every particle annotated; away from the labels a channel's voxels are
  unlabelled, through the PU estimate of the negative risk with a prior from the expected number of particles
  (`Volume.expected`: x the labelled ones);
- classes apart: on a data set annotating classes a and b, the cores of b's particles are certain background for a's
  channel (the negative term at full weight, tomonet's `neg`);
- the generic channel (GENERIC, channel 0): every annotated particle of every class, plus annotated objects of no
  known class (simulated data sets' proteins), each with its own diameter: "a particle centre", for particle types no
  class covers. Everything else is unlabelled, with a larger prior (cells are full of unannotated complexes).

Input: tomograms at APIX (Fourier-resampled), band-passed, dense = bright, robust z-scored, clipped (training/
tomopick/tomopick_data.py: the stored grids). Network (`MultiNet`): tomonet's residual U-Net, WIDTHS, 1 + len(CLASSES) logits
per voxel. Inference (`heatmaps`): sliding windows with tent weights; picks per class by max pooling + distance NMS
at NMS_FRAC x the class diameter (tomo_pick.peaks).

    net = MultiNet()
    info = train(net, volumes, steps=30000, log=print)
    P = heatmaps(net, data)                    # (1 + K, nz, ny, nx) probabilities
    idx, score = picks(P, "ribosome")          # (n, 3) voxel indices (z, y, x), scores

Shipped (SHIPPED, 9.1 MB float16, 4.8 M parameters): network B of the held-out selection rule, 20,000 steps on CC0
CryoET Data Portal datasets (celeris/licenses/NOTICE 4a; its own metadata `data` / `validation`); none of the held-out
sets (their depositions 10000, 10003, 10300, 10334 and the
challenge's private test) was trained on. TomoPick mode pretrained (an option, never the default): zero-shot, or
fine-tuned on positives. Measured: ribosomes / large abundant particles well
(in-cell F1 0.55-0.60 generic channel, no references; over-pick recall 0.97 at 5x), small or unseen proteins not
(F1 ~0, as TomoTwin), centres off by ~1/4 diameter on some sets.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tomonet import _Res3, _nn, _starts, _tent

APIX = 10.0
CLASSES = ("ribosome", "apo-ferritin", "beta-amylase", "beta-galactosidase", "thyroglobulin", "virus-like-particle",
           "groel")
GENERIC = "generic"
CHANNELS = (GENERIC,) + CLASSES
DIAMETER_A = {"ribosome": 300.0, "apo-ferritin": 120.0, "beta-amylase": 130.0, "beta-galactosidase": 180.0,
              "thyroglobulin": 260.0, "virus-like-particle": 270.0, "groel": 140.0}
WIDTHS = (16, 32, 64, 128, 192)   # 4 poolings, ~4 M parameters (8 MB in float16)
CROP = (64, 96, 96)               # training crop (z, y, x voxels at APIX: 640 x 960 x 960 Å)
BATCH = 8
WINDOW = 128                      # inference window, 50 % overlap
SIGMA_FRAC = 1.0 / 6.0            # heatmap sigma = this x the particle's diameter
NEAR_FRAC = 0.6                   # labelled neighbourhood = this x diameter
CORE_FRAC = 0.3                   # another class's particle: certain background for a channel within this x its diameter
NMS_FRAC = 0.6                    # picks of a class at least this x its diameter apart
TILT_DEG = 10.0
FLOOR = 0.02


# ---------------------------------------------------------------------------------------------- the network
class MultiNet(nn.Module):
    """tomonet's residual U-Net with one logit per channel (CHANNELS)."""

    def __init__(self, widths=WIDTHS, channels=CHANNELS):
        super().__init__()
        self.widths, self.channels = tuple(widths), tuple(channels)
        w = self.widths
        self.enc = nn.ModuleList([_Res3(1 if i == 0 else w[i - 1], w[i]) for i in range(len(w))])
        self.dec = nn.ModuleList([_Res3(w[i + 1] + w[i], w[i]) for i in reversed(range(len(w) - 1))])
        self.head = nn.Conv3d(w[0], len(self.channels), 1)
        nn.init.constant_(self.head.bias, -4.0)

    @property
    def stride(self) -> int:
        return 2 ** (len(self.widths) - 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool3d(x, 2))
            skips.append(x)
        x = skips.pop()
        for d in self.dec:
            s = skips.pop()
            x = d(torch.cat([F.interpolate(x, size=s.shape[-3:], mode="trilinear", align_corners=False), s], 1))
        return self.head(x)


# ---------------------------------------------------------------------------------------------- training data
@dataclass
class Volume:
    """A stored tomogram grid (numpy float16 (nz, ny, nx), host) and its labels: picks[class] (n, 3) voxel indices
    (z, y, x) of the classes it annotates (`classes`); generic_extra: (n, 4) z, y, x, diameter (Å) of annotated objects
    of no known class. expected / generic_expected: particles per tomogram = this x the labelled ones (the PU prior)."""
    data: np.ndarray
    picks: dict
    classes: tuple
    generic_extra: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    expected: float = 1.5
    generic_expected: float = 3.0
    weight: float = 1.0
    name: str = ""
    negatives: dict = field(default_factory=dict)      # class -> (n, 3) voxel indices of mined false picks

    def generic_points(self) -> np.ndarray:
        """(n, 4): every labelled particle with its diameter (Å)."""
        rows = [np.c_[np.asarray(p, float).reshape(-1, 3), np.full(len(p), DIAMETER_A[c])]
                for c, p in self.picks.items() if len(p)]
        rows.append(np.asarray(self.generic_extra, float).reshape(-1, 4))
        return np.concatenate(rows) if rows else np.zeros((0, 4))


def random_map(g: np.random.Generator, scale=(0.85, 1.18), tilt_deg: float = TILT_DEG) -> np.ndarray:
    """Crop map L (source offset = L u, (z, y, x)): any rotation about z, tilts about x / y within +-tilt_deg, flips of
    each axis (z = -z keeps the missing wedge), scale within `scale`."""
    from .tomonet import _rot
    t = math.radians(tilt_deg)
    R = _rot(0, g.uniform(0, 2 * math.pi)) @ _rot(1, g.uniform(-t, t)) @ _rot(2, g.uniform(-t, t))
    Fl = np.diag(np.where(g.random(3) < 0.5, -1.0, 1.0))
    return R @ Fl * g.uniform(*scale)


def _block(data: np.ndarray, c: np.ndarray, half: np.ndarray):
    """The host block data[c - half : c + half] (zero outside), as float32, and its start index."""
    lo = np.floor(c - half).astype(int)
    hi = lo + 2 * np.ceil(half).astype(int) + 2
    out = np.zeros(tuple(hi - lo), np.float16)
    s_lo = np.maximum(lo, 0)
    s_hi = np.minimum(hi, np.array(data.shape))
    if (s_hi > s_lo).all():
        out[tuple(slice(a - b, e - b) for a, e, b in zip(s_lo, s_hi, lo))] = \
            data[tuple(slice(a, e) for a, e in zip(s_lo, s_hi))]
    return out, lo


def _heat(G, P, diam_vox, chunk: int = 32):
    """Heatmap (max of Gaussians of sigma SIGMA_FRAC x diameter), near (within NEAR_FRAC x diameter) and core (within
    CORE_FRAC x diameter) masks of points P (n, 3) with diameters (n,) voxels, over grid points G (m, 3)."""
    m = G.shape[0]
    y = torch.zeros(m, device=G.device)
    near = torch.zeros(m, dtype=torch.bool, device=G.device)
    core = torch.zeros(m, dtype=torch.bool, device=G.device)
    if not len(P):
        return y, near, core
    Pt = torch.as_tensor(np.asarray(P, np.float32), device=G.device)
    dt = torch.as_tensor(np.asarray(diam_vox, np.float32), device=G.device)
    for i in range(0, len(Pt), chunk):
        d2 = torch.cdist(G, Pt[i:i + chunk]).pow_(2)
        dd = dt[i:i + chunk][None]
        sig = (SIGMA_FRAC * dd).clamp_min(0.5)
        y = torch.maximum(y, torch.exp(-0.5 * d2 / (sig * sig)).max(1).values)
        near |= (d2 <= (NEAR_FRAC * dd) ** 2).any(1)
        core |= (d2 <= (CORE_FRAC * dd) ** 2).any(1)
    return y, near, core


AUG = {"standard": dict(scale=(0.8, 1.2), offset=0.2, noise=0.3, tilt=TILT_DEG, blur=0.0),
       "heavy": dict(scale=(0.6, 1.6), offset=0.4, noise=0.6, tilt=25.0, blur=0.3)}
P_NEG = 0.2                       # crops centred near a mined false pick (when the volume has any)


def _blur(im, sigma):
    """Separable Gaussian blur of (1, z, y, x) by sigma voxels."""
    r = max(1, int(math.ceil(2 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=im.device, dtype=torch.float32) / sigma) ** 2)
    k = k / k.sum()
    x = im[None]
    for d in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + d] = len(k)
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - d)] = pad[2 * (2 - d) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape))
    return x[0]


def sample_batch(vols: list, g: np.random.Generator, batch: int, crop: int, dev, aug: bool = True,
                 balanced: bool = False, aug_level: str = "standard"):
    """Augmented crops: x (b, 1, crop^3) and per sample the targets of every channel it labels:
    list of dicts {channel index: (y, peak, near, unl, neg, prior)} (flattened crop^3 tensors)."""
    w = np.array([v.weight for v in vols], np.float64)
    which = g.choice(len(vols), batch, p=w / w.sum())
    cs = np.array((crop,) * 3 if np.isscalar(crop) else crop, int)
    mid = (cs - 1) / 2
    ax = [torch.arange(n, device=dev, dtype=torch.float32) - (n - 1) / 2 for n in cs]
    U = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    G = U + torch.as_tensor(mid, dtype=torch.float32, device=dev)  # crop voxel coordinates
    ims, targets = [], []
    for vi in which:
        V = vols[vi]
        shape = np.array(V.data.shape)
        gp = V.generic_points()
        labelled = [cn for cn in V.classes if len(V.picks.get(cn, ()))]
        negs = [cn for cn, P in V.negatives.items() if len(P)]
        if negs and g.random() < P_NEG:                     # near a mined false pick
            P = np.asarray(V.negatives[negs[g.integers(len(negs))]], float).reshape(-1, 3)
            c = P[g.integers(len(P))] + g.uniform(-cs / 4, cs / 4)
        elif balanced and labelled and g.random() < 0.5:     # a class first, then one of its particles
            P = np.asarray(V.picks[labelled[g.integers(len(labelled))]], float).reshape(-1, 3)
            c = P[g.integers(len(P))] + g.uniform(-cs / 4, cs / 4)
        elif len(gp) and g.random() < 0.5:
            c = gp[g.integers(len(gp)), :3] + g.uniform(-cs / 4, cs / 4)
        else:
            c = np.array([g.uniform(0, n - 1) for n in shape])
        A = AUG[aug_level]
        L = random_map(g, tilt_deg=A["tilt"]) if aug else np.eye(3)
        reach = np.abs(L) @ (cs / 2) + 2                            # half extent of the source block per axis
        blk, lo = _block(V.data, c, reach)
        bt = torch.as_tensor(blk, device=dev).float()
        Lt = torch.as_tensor(L, dtype=torch.float32, device=dev)
        src = U @ Lt.T + torch.as_tensor(c - lo, dtype=torch.float32, device=dev)
        bs = torch.as_tensor(np.array(blk.shape) - 1, dtype=torch.float32, device=dev)
        grid = (src / bs.clamp_min(1) * 2 - 1).flip(-1)
        im = F.grid_sample(bt[None, None], grid.view(1, *cs, 3), mode="bilinear", padding_mode="zeros",
                           align_corners=True)[0]
        srcg = src + torch.as_tensor(lo, dtype=torch.float32, device=dev)
        valid = ((srcg >= 0) & (srcg <= torch.as_tensor(shape - 1, dtype=torch.float32, device=dev))).all(1)
        if aug:
            if A["blur"] and g.random() < A["blur"]:
                im = _blur(im, g.uniform(0.5, 1.2))
            im = im * g.uniform(*A["scale"]) + g.uniform(-A["offset"], A["offset"])
            nz = g.uniform(0, A["noise"])
            if nz > 0:                                  # (a CPU draw from the crop's seed: the same on every GPU)
                from . import gpu
                im = im + nz * gpu.randn(tuple(im.shape), int(g.integers(1 << 62)), im.device)
        Li = np.linalg.inv(L)
        s = float(np.cbrt(abs(np.linalg.det(L))))
        rad = float(np.linalg.norm(cs)) / 2 * 1.3 + 40

        def local(P):
            P = np.asarray(P, np.float64).reshape(-1, 3)
            if not len(P):
                return P, np.zeros(0, bool)
            k = np.linalg.norm(P - c, axis=1) <= rad
            return (P[k] - c) @ Li.T + mid, k
        tg = {}
        cores = {}
        for cname in V.classes:
            P, _ = local(V.picks.get(cname, np.zeros((0, 3))))
            dv = DIAMETER_A[cname] / APIX / s
            y, near, core = _heat(G, P, np.full(len(P), dv))
            peak = _peaks(P, cs, dev)
            tg[CHANNELS.index(cname)] = [y, peak, near, len(V.picks.get(cname, ())), dv]
            cores[cname] = core
        out = {}
        for ci, (y, peak, near, n_lab, dv) in tg.items():
            neg = torch.zeros_like(near)
            for other, core in cores.items():
                if CHANNELS.index(other) != ci:
                    neg |= core
            mined = V.negatives.get(CHANNELS[ci])
            if mined is not None and len(mined):            # the class's mined false picks: their cores
                Pn, _ = local(mined)
                if len(Pn):
                    neg |= _heat(G, Pn, np.full(len(Pn), dv))[2]
            neg &= ~near & valid
            y = y.masked_fill(neg, 0.0)
            prior = _prior(n_lab, V.expected, V.data.size, dv)
            out[ci] = (y, peak & valid, near & valid, valid & ~near & ~neg, neg, prior)
        if len(gp):
            gpts, kk = local(gp[:, :3])
            dvs = gp[kk, 3] / APIX / s
            y, near, _ = _heat(G, gpts, dvs)
            peak = _peaks(gpts, cs, dev)
            dmean = float(np.mean(gp[:, 3])) / APIX / s
            prior = _prior(len(gp), V.generic_expected, V.data.size, dmean)
            out[0] = (y, peak & valid, near & valid, valid & ~near, torch.zeros_like(near), prior)
        ims.append(im)
        targets.append(out)
    return torch.stack(ims), targets


def _peaks(P, cs, dev):
    pk = torch.zeros(int(np.prod(cs)), dtype=torch.bool, device=dev)
    ij = np.round(np.asarray(P)).astype(int).reshape(-1, 3)
    ok = ((ij >= 0) & (ij < np.asarray(cs))).all(1)
    if ok.any():
        pk[torch.as_tensor((ij[ok, 0] * cs[1] + ij[ok, 1]) * cs[2] + ij[ok, 2], device=dev)] = True
    return pk


def _prior(n_lab: int, factor: float, n_vox: int, diam_vox: float) -> float:
    """pi: unlabelled particles' core voxels / unlabelled voxels ((factor - 1) x labelled particles per tomogram)."""
    core_r = SIGMA_FRAC * diam_vox * math.sqrt(2 * math.log(2))
    core = 4 / 3 * math.pi * core_r ** 3
    return float(np.clip(max(0.0, factor - 1.0) * n_lab * core / max(n_vox, 1), 0.0, 0.2))


def focal_pu(logit, y, peak, near, unl, prior: float, neg, alpha: float = 2.0, beta: float = 4.0):
    """tomonet.focal_pu_loss for one channel of one crop (flattened tensors)."""
    logit = logit.float()
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    lneg = -(p ** alpha) * F.logsigmoid(-logit).clamp_min(math.log(1e-4))
    lpos = -((1 - p) ** alpha) * F.logsigmoid(logit).clamp_min(math.log(1e-4))
    n = peak.sum().clamp_min(1).float()
    around = near & ~peak
    lab = ((lpos * peak).sum() + (lneg * (1 - y) ** beta * around).sum() + (lneg * neg).sum()) / n
    if not unl.any():
        return lab
    core = near & (y >= 0.5)
    ru = (lneg * unl).sum() / unl.sum()
    rp = (lneg * core).sum() / core.sum().clamp_min(1) if core.any() else torch.zeros((), device=logit.device)
    return lab + _nn(ru - prior * rp) * (unl.sum().float() / n)


def train(net: MultiNet, vols: list, steps: int = 30000, batch: int = BATCH, crop: int = CROP, lr: float = 1e-3,
          seed: int = 0, dev=None, log=None, checkpoint=None, every: int = 2000, warm: float = 0.05,
          channels: tuple | None = None, balanced: bool = False, aug_level: str = "standard"):
    """AdamW, one-cycle schedule, fp16 autocast. channels: train only these (indices; fine-tuning), all when None.
    balanced: half the crops centred near a particle of a class drawn uniformly among the volume's labelled classes
    (else near any labelled particle). aug_level: AUG's standard or heavy (wider contrast and noise, blur, tilts to
    25 deg: the missing wedge turned). checkpoint(step, net): called every `every` steps. Returns info."""
    dev = dev or next(net.parameters()).device
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(steps, 2), pct_start=warm)
    from . import gpu
    amp = gpu.is_gpu(dev)                                       # (float16 autocast and loss scaling on a GPU)
    scaler = torch.amp.GradScaler(dev.type if amp else "cpu", enabled=amp)
    t0 = time.perf_counter()
    hist = []
    batches = _prefetch(vols, g, batch, crop, dev, steps, balanced=balanced, aug_level=aug_level)
    for it in range(steps):
        x, tg = next(batches)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            out = net(x)
        out = out.float().flatten(2)                               # (b, C, crop^3)
        terms = []
        for b, t in enumerate(tg):
            for ci, (y, pk, nr, un, ng, pr) in t.items():
                if channels is not None and ci not in channels:
                    continue
                terms.append(focal_pu(out[b, ci], y, pk, nr, un, pr, ng))
        if not terms:
            continue
        L = torch.stack(terms).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(L).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        hist.append(float(L.detach()))
        if log is not None and (it + 1) % max(1, min(500, steps // 10)) == 0:
            log(f"[multinet] step {it + 1}/{steps} loss {np.mean(hist[-200:]):.4f} ({time.perf_counter() - t0:.0f} s)")
        if checkpoint is not None and (it + 1) % every == 0:
            checkpoint(it + 1, net)
            net.train()
    net.eval()
    return dict(steps=steps, seconds=round(time.perf_counter() - t0, 1), loss=float(np.mean(hist[-200:] or [0])),
                parameters=int(sum(p.numel() for p in net.parameters())), batch=batch, crop=crop, lr=lr, seed=seed)


def _prefetch(vols, g, batch, crop, dev, n, depth: int = 3, balanced: bool = False, aug_level: str = "standard"):
    """sample_batch in a background thread (its own CUDA stream), `depth` batches ahead: yields n batches."""
    import queue
    import threading
    q = queue.Queue(depth)
    from . import gpu
    side = gpu.stream(dev)                                      # (None on the CPU and MPS)

    def work():
        try:
            for _ in range(n):
                if side is None:
                    q.put(sample_batch(vols, g, batch, crop, dev, balanced=balanced, aug_level=aug_level))
                    continue
                with gpu.on_stream(side):
                    item = sample_batch(vols, g, batch, crop, dev, balanced=balanced, aug_level=aug_level)
                side.synchronize()
                q.put(item)
        except Exception as e:                            # handed to the training loop
            q.put(e)
    threading.Thread(target=work, daemon=True).start()
    main = gpu.current_stream(dev) if side is not None else None
    for _ in range(n):
        item = q.get()
        if isinstance(item, Exception):
            raise item
        if main is not None:
            item[0].record_stream(main)
            for t in item[1]:
                for v in t.values():
                    for x in v[:5]:
                        x.record_stream(main)
        yield item


# ---------------------------------------------------------------------------------------------- inference
@torch.no_grad()
def heatmaps(net: MultiNet, data, window: int = WINDOW, overlap: float = 0.5, batch: int = 2, flips: bool = False,
             dev=None, channels=None, slab: int = 0) -> torch.Tensor:
    """(C, nz, ny, nx) probabilities of a stored grid (numpy or tensor): sliding windows weighted by a tent; flips: the
    mean over the 8 axis flips (test-time augmentation). channels: these channel indices only (in this order; all
    when None). On a GPU, `plan` sizes the work from engine.gpu_free (maps and one forward's activations): the whole
    grid, or slabs along its longest axis (each with a window of margin; the result on the host), with batch 1 and
    smaller windows when memory is short, or the host. slab > 0: slabs of that many voxels whatever the memory."""
    dev = dev or next(net.parameters()).device
    chans = list(range(len(net.channels))) if channels is None else [int(c) for c in channels]
    shape = tuple(int(n) for n in data.shape)
    from . import gpu
    if slab <= 0 and gpu.is_gpu(dev):
        window, batch, slab = plan(shape, len(chans), window, batch, _free(dev))
        if slab < 0:                                     # (not even one small slab fits: a copy of the net on the host)
            import copy
            host = torch.device("cpu")
            return _heatmaps(copy.deepcopy(net).to(host), data.cpu() if torch.is_tensor(data) else data, window,
                             overlap, 1, flips, host, chans)
    if slab > 0:
        ax = int(np.argmax(shape))
        out = torch.zeros((len(chans),) + shape)
        for s0 in range(0, shape[ax], slab):
            s1 = min(shape[ax], s0 + slab)
            lo, hi = max(0, s0 - window), min(shape[ax], s1 + window)
            sl = [slice(None)] * 3
            sl[ax] = slice(lo, hi)
            part = _heatmaps(net, data[tuple(sl)], window, overlap, batch, flips, dev, chans)
            src = [slice(None)] * 4
            src[ax + 1] = slice(s0 - lo, s0 - lo + (s1 - s0))
            dst = [slice(None)] * 4
            dst[ax + 1] = slice(s0, s1)
            out[tuple(dst)] = part[tuple(src)].cpu()
            del part
        return out
    return _heatmaps(net, data, window, overlap, batch, flips, dev, chans)


ACT_BYTES = 520                   # GPU memory per voxel of a window per batch item in one forward (float16 autocast;
                                  # measured 490-506 at windows 64-128, batch 1-2, RTX PRO 6000)


def plan(shape, n_chans: int, window: int, batch: int, free: float) -> tuple:
    """(window, batch, slab) of heatmaps for a grid of `shape` with `free` bytes to plan with (engine.gpu_free): the
    whole grid at once (slab 0) when its maps (input, padded input, weights, sums and their quotient: (2C + 3) x 4
    bytes a voxel) and one forward's activations (ACT_BYTES x batch x window^3) fit in 90 % of it; else slabs along
    the longest axis, each with a window of margin both sides; batch 1 and smaller windows (down to 64) when one
    forward does not fit beside a slab; slab -1 when not even that fits (the host)."""
    n = int(np.prod(shape))
    per_vox = (2 * n_chans + 3) * 4
    budget = 0.9 * float(free)
    if n < 2 ** 31 - 1 and per_vox * n + ACT_BYTES * batch * window ** 3 <= budget:
        return window, batch, 0
    longest = max(shape)
    per = per_vox * n / longest                                # bytes per voxel plane across the longest axis
    for w, b in ((window, batch), (window, 1), (min(window, 96), 1), (min(window, 64), 1)):
        room = budget - ACT_BYTES * b * w ** 3
        slab = int(room / per) - 2 * w
        if slab >= 16 and per * (slab + 2 * w) <= room and (slab + 2 * w) * n / longest < 2 ** 31 - 1:
            return w, b, slab
    return min(window, 64), 1, -1


def _heatmaps(net, data, window, overlap, batch, flips, dev, chans):
    net = net.eval()
    x = torch.as_tensor(np.asarray(data), device=dev).float()[None] if not torch.is_tensor(data) else \
        data.to(dev).float()[None]
    shape = tuple(x.shape[1:])
    m = net.stride
    win = [min(window, int(math.ceil(n / m)) * m) for n in shape]
    pad = [max(0, w - n) for n, w in zip(shape, win)]
    x = F.pad(x, (0, pad[2], 0, pad[1], 0, pad[0]))
    full = tuple(x.shape[1:])
    C = len(chans)
    acc = torch.zeros((C,) + full, device=dev)
    wsum = torch.zeros(full, device=dev)
    wt = _tent(win[0], dev)[:, None, None] * _tent(win[1], dev)[None, :, None] * _tent(win[2], dev)[None, None, :]
    steps = [max(1, int(round(w * (1 - overlap)))) for w in win]
    boxes = [(a, b, c) for a in _starts(full[0], win[0], steps[0]) for b in _starts(full[1], win[1], steps[1])
             for c in _starts(full[2], win[2], steps[2])]
    flipsets = [()] if not flips else [(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]
    from . import gpu
    amp = gpu.is_gpu(dev)
    for i in range(0, len(boxes), batch):
        bb = boxes[i:i + batch]
        xb = torch.stack([x[:, a:a + win[0], b:b + win[1], c:c + win[2]] for a, b, c in bb])
        pr = 0
        for fl in flipsets:
            xi = xb.flip(fl) if fl else xb
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                o = torch.sigmoid(net(xi).float()[:, chans])
            pr = pr + (o.flip(fl) if fl else o)
        pr = pr / len(flipsets)
        for (a, b, c), p in zip(bb, pr):
            acc[:, a:a + win[0], b:b + win[1], c:c + win[2]] += p * wt
            wsum[a:a + win[0], b:b + win[1], c:c + win[2]] += wt
    return (acc / wsum.clamp_min(1e-6))[:, :shape[0], :shape[1], :shape[2]]


def _free(dev) -> float:
    """What this process may plan to use on dev (engine.gpu_free: headroom, CELERIS_VRAM_GB, a shared GPU's share)."""
    from . import gpu
    from .engine import gpu_free
    return float(gpu_free(dev)) if gpu.is_gpu(dev) else float("inf")


def picks(P: torch.Tensor, channel: str, diameter_a: float = 0.0, apix: float = APIX, floor: float = FLOOR,
          max_n: int = 5000, nms_frac: float = NMS_FRAC, dev=None):
    """Candidates of one channel (P: every channel's map, or that channel's alone): voxel indices (n, 3) (z, y, x,
    sub-voxel) and scores, at least nms_frac x the diameter (the class's, or `diameter_a` for the generic channel)
    apart. A map on the host with `dev` a GPU is searched in slabs along z on that GPU (each with the NMS distance
    of margin), the slabs' maxima joined by one greedy NMS."""
    from .tomo_pick import peaks, subvoxel
    d = diameter_a or DIAMETER_A.get(channel, 0.0)
    if d <= 0:
        raise ValueError(f"{channel}: give the particle diameter")
    prob = P if P.dim() == 3 else P[CHANNELS.index(channel)]           # (one channel's map, or all of them)
    md = nms_frac * d / apix
    big = prob.numel() >= 2 ** 31 - 1                    # (max pooling / nonzero index with int32 on a GPU)
    if dev is not None and torch.device(dev).type != "cpu" and (prob.device.type == "cpu" or big):
        return _picks_slabs(prob, md, max_n, floor, torch.device(dev))
    if big and prob.device.type != "cpu":
        return _picks_slabs(prob, md, max_n, floor, prob.device)
    idx = peaks(prob, md, max_n, floor)
    if not len(idx):
        return np.zeros((0, 3)), np.zeros(0, np.float32)
    s = prob[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy().astype(np.float32)
    return subvoxel(prob, idx), s


def _host_free() -> float:
    from .engine import _host_available
    return float(_host_available())


@torch.no_grad()
def candidates(net: MultiNet, data, channel: int, md: float, max_n: int, floor: float = FLOOR, dev=None,
               window: int = WINDOW, batch: int = 2):
    """One channel's candidates (sub-voxel (n, 3) z, y, x and scores; tomo_pick.peaks + subvoxel, NMS at md voxels)
    of a grid, never holding more of its map than fits: the whole map on dev when it fits there (plan, from
    engine.gpu_free) and on the host (engine._host_available); otherwise slab by slab along the longest axis, each
    slab's heatmap with a window of margin, its local maxima (max-pool radius of margin) and their sub-voxel offsets
    kept, then one greedy NMS over them all - no full map on the host. On a GPU too small for one slab, or with no GPU,
    the slabs are sized from host memory and run on the host."""
    from . import gpu
    from .tomo_pick import greedy_nms, subvoxel
    from .tomonet import candidates as whole_candidates
    dev = torch.device(dev) if dev is not None else next(net.parameters()).device
    shape = tuple(int(n) for n in data.shape)
    n = int(np.prod(shape))
    host = _host_free()
    if gpu.is_gpu(dev):
        w, b, slab = plan(shape, 1, window, batch, _free(dev))
        run_dev = dev
    else:
        w, b, slab = window, batch, 0
        run_dev = dev
    if slab < 0 or (not gpu.is_gpu(dev) and 6 * 4 * n > 0.5 * host):   # (the host does the work, in slabs it holds)
        run_dev = torch.device("cpu")
        w, b, slab = plan(shape, 1, min(window, 96), 1, 0.5 * host)
        if slab < 0:
            raise ValueError(f"a {shape[0]} x {shape[1]} x {shape[2]} grid does not fit in this machine's memory, "
                             "even in slabs")
    if slab == 0 and (run_dev.type == "cpu" and 6 * 4 * n > 0.5 * host):
        slab = max(16, int(0.5 * host / (6 * 4 * n / max(shape))) - 2 * w)
    net_run = net if run_dev == next(net.parameters()).device else __import__("copy").deepcopy(net).to(run_dev)
    if slab == 0:
        P = _heatmaps(net_run, data, w, 0.5, b, False, run_dev, [channel])[0]
        return whole_candidates(P, md, max_n, floor)
    r = max(1, int(math.floor(md / 2)))
    ax = int(np.argmax(shape))
    margin = max(w, r + 1)
    idx, sc, sub = [], [], []
    for s0 in range(0, shape[ax], slab):
        s1 = min(shape[ax], s0 + slab)
        lo, hi = max(0, s0 - margin), min(shape[ax], s1 + margin)
        sl = [slice(None)] * 3
        sl[ax] = slice(lo, hi)
        part = _heatmaps(net_run, data[tuple(sl)], w, 0.5, b, False, run_dev, [channel])[0]
        mp = F.max_pool3d(part[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]
        c = torch.nonzero((part == mp) & (part > floor))
        c = c[(c[:, ax] + lo >= s0) & (c[:, ax] + lo < s1)]
        if len(c):
            cc = c.cpu().numpy()
            sc.append(part[c[:, 0], c[:, 1], c[:, 2]].float().cpu().numpy().astype(np.float32))
            sub.append(subvoxel(part, cc) - cc)
            cc[:, ax] += lo
            idx.append(cc)
        del part, mp
    if not idx:
        return np.zeros((0, 3)), np.zeros(0, np.float32)
    I, S, D = np.concatenate(idx), np.concatenate(sc), np.concatenate(sub)
    keep = greedy_nms(I, S, md, max_n)
    pos = {tuple(v): k for k, v in enumerate(I)}
    k = np.array([pos[tuple(v)] for v in keep], int)
    return I[k] + D[k], S[k]


def _picks_slabs(prob, md, max_n, floor, dev, slab: int = 96):
    """tomo_pick.peaks + subvoxel of a map held on the host, the local maxima found on dev slab by slab (each with the
    max-pool radius of margin, so the same maxima as one pass), then one greedy NMS over them all: the candidates of a
    search of the whole map."""
    from .tomo_pick import greedy_nms, subvoxel
    r = max(1, int(math.floor(md / 2)))
    nz = prob.shape[0]
    idx, sc = [], []
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        lo, hi = max(0, z0 - r), min(nz, z1 + r)
        part = prob[lo:hi].to(dev)
        mp = F.max_pool3d(part[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]
        c = torch.nonzero((part == mp) & (part > floor))
        c = c[(c[:, 0] + lo >= z0) & (c[:, 0] + lo < z1)]
        if len(c):
            sc.append(part[c[:, 0], c[:, 1], c[:, 2]].cpu().numpy().astype(np.float32))
            c[:, 0] += lo
            idx.append(c.cpu().numpy())
        del part, mp
    if not idx:
        return np.zeros((0, 3)), np.zeros(0, np.float32)
    s = np.concatenate(sc)
    keep = greedy_nms(np.concatenate(idx), s, md, max_n)
    k = keep[:, 0], keep[:, 1], keep[:, 2]
    p = prob.cpu()
    return subvoxel(p, keep), p[k].numpy().astype(np.float32)


# ---------------------------------------------------------------------------------------------- save / load
def save(net: MultiNet, path: str, **info):
    sd = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}
    torch.save(dict(info, model=sd, widths=net.widths, channels=net.channels, input_apix=APIX), path)


def load(path: str, device=None):
    from .safeload import torch_load
    d = torch_load(path)
    net = MultiNet(tuple(d["widths"]), tuple(d["channels"]))
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in d["model"].items()})
    return net.to(device or "cpu").eval(), {k: v for k, v in d.items() if k != "model"}


# ---------------------------------------------------------------------------------------------- in TomoPick
SHIPPED = "tomopicknet.pt"        # the pretrained network in the package (TomoPick mode pretrained)
HIGHPASS_A = 600.0                # the input's band (training/tomopick/tomopick_data.py stores the training grids so)
LOWPASS_VOX = 2.5


def shipped_path() -> str:
    import os
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), SHIPPED)


def prepare(tomo, invert: bool = True, dev=None):
    """A tomo_pick.Tomogram as the network's input: Fourier-resampled to APIX (finer or coarser), band-passed
    (HIGHPASS_A, LOWPASS_VOX voxels), dense = bright (invert: the tomogram has dense matter dark), robust z-score
    clipped. Returns a Tomogram, its z offset kept. dev: where to work - when the tomogram, its spectrum and the
    resampled grid's do not fit in 80 % of what the process may use there (engine.gpu_free), on the host (the result
    stays there, as float16 when a float32 grid would take over a quarter of the host's available memory:
    candidates takes it in slabs); refused when not even the host holds the work (engine._host_available)."""
    from .tomo_pick import Tomogram, bandpass, rebin
    from .tomonet import robust_z
    dev = torch.device(dev) if dev is not None else tomo.data.device
    n_in = int(np.prod(tomo.data.shape))
    n_out = int(np.prod([max(1, round(n * a / APIX)) for n, a in zip(tomo.data.shape, tomo.apix)]))
    need = 4 * (4 * n_in + 6 * n_out)                   # (input and its half spectrum, the grid, its spectra, the band)
    work = dev if (gpu_device(dev) and need < 0.8 * _free(dev)) else torch.device("cpu")
    host = _host_free()
    if work.type == "cpu" and need > 0.9 * host:
        raise ValueError(f"a tomogram of {tomo.data.shape[0]} x {tomo.data.shape[1]} x {tomo.data.shape[2]} voxels "
                         f"needs about {need / 1e9:.0f} GB to resample to {APIX:g} Å; {host / 1e9:.0f} GB are free")
    t = rebin(Tomogram(tomo.data.to(work).float(), tomo.apix, tomo.z_offset_a), APIX)
    v = t.data.float()
    v = torch.fft.irfftn(bandpass(torch.fft.rfftn(v), v.shape, t.apix, HIGHPASS_A, LOWPASS_VOX * APIX), s=v.shape)
    z = robust_z(-v if invert else v)
    if z.device.type == "cpu" and 4 * z.numel() > 0.25 * host:
        z = z.half()
    return Tomogram(z, t.apix, t.z_offset_a)


OVERPICK_PHI = 0.1                # generic class, validation threshold: per tomogram at least this share of its volume
                                  # in particle volumes kept (the score scale of the generic heatmap moves between data
                                  # sets: the validation threshold kept 0.50 of 80S ribosomes within one radius on one
                                  # test set). Chosen on the in-cell validation tomograms: recall 0.93 within one radius
                                  # (0.82 at the threshold alone); 0.05: 0.88, 0.2: 0.94


def overpick_count(shape, apix, diameter_a: float) -> int:
    """The generic over-pick floor: OVERPICK_PHI x the grid's volume / one particle's (a sphere of diameter_a)."""
    vol = float(np.prod(shape)) * float(np.prod(apix))
    return int(OVERPICK_PHI * vol / (math.pi / 6 * float(diameter_a) ** 3))


def gpu_device(dev) -> bool:
    from . import gpu
    return gpu.is_gpu(dev)


_META = None


def shipped_meta() -> dict:
    """The shipped network's metadata (no weights kept): trained, data, training_depositions, validation,
    thresholds {channel: best F-beta 4 threshold on validation tomograms}, threshold_note."""
    global _META
    if _META is None:
        from .safeload import torch_load
        _META = {k: v for k, v in torch_load(shipped_path()).items() if k != "model"}
    return _META


def channel_of(name: str) -> int:
    if name not in CHANNELS:
        raise ValueError(f"object: one of {', '.join(CHANNELS)}")
    return CHANNELS.index(name)


FINETUNE_STEPS = 500              # fine-tuning on a few picks: 500 steps at FINETUNE_LR (on in-cell
FINETUNE_LR = 1e-4                # ribosomes, 30 picks, 3 seeds: F1 0.51 within 135 Å; 1500 steps at 3e-4: 0.40)


def finetune(net: MultiNet, vols: list, channel: str, steps: int = FINETUNE_STEPS, lr: float = FINETUNE_LR,
             seed: int = 0, log=None):
    """The pretrained network trained further on a few picks of one channel (Volumes labelling only that channel:
    the generic channel through generic_extra, a class through picks / classes); only that channel's loss."""
    dev = next(net.parameters()).device
    return train(net, vols, steps=steps, batch=BATCH, crop=CROP, lr=lr, seed=seed, dev=dev, log=log,
                 channels=(channel_of(channel),), warm=0.1)

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training: the detector (net.py) on fetch.py's preprocessed map / model pairs.

    python train.py DATA OUT --widths 16,32,64,128 --iters 60000 --batch 12
    torchrun --nproc_per_node G train.py DATA OUT ...      (several GPUs: --batch is per GPU)

DATA holds split.json and prep/ (fetch.py); OUT gets best.pt, last.pt (with the optimiser), val.json and done.json.

Losses: CenterNet focal loss on the C-alpha and P heat maps (negatives in density the model does not explain left
out), smooth L1 on the five vectors (voxels), cross entropy on the residue type. Augmentation on the GPU: a B factor
from B_RANGE (blur / sharpen), a scale and Gaussian noise; in the loader one of the 24 proper cube rotations.
Validation: fixed crops of the val entries - losses, C-alpha recall / precision within 1.5 voxels (peaks above 0.3
after 3^3 non-maximum suppression, central region), residue-type accuracy at the voxel nearest each C-alpha; and the
crops scored as evaluate.py scores a map (map_like_counts: offsets, merge, one-to-one matching at 1.5 A for C-alpha,
3 A for P, best F1 over SEL_THRS). best.pt: --select new = the highest score_sel = F1_CA + 0.5 F1_P (the default
for new runs), old = the lowest score_old = CA focal + vectors + 0.5 type CE (the rule of the earlier revision that
trained the base detectors S and M; a resumed run keeps its checkpoint's rule). val.json holds both.
Learning rate: linear warm-up over --warm iterations, then a cosine from --lr to 0 at --iters; AdamW (weight decay
1e-4), gradients clipped at 5, bfloat16 autocast on a GPU (float32 on the CPU).
Fine-tuning (--init): another run's weights, a fresh optimiser and the --iters / --lr / --warm schedule from 0.
--aug_local: that share of the crops gets a smooth random extra-B field and noise-level field across the crop (augment).
--weak / --outside: crops drawn toward weak C-alphas and whole-box negatives (data.Crops; fetch.py aux sidecars).
--crop / --val_batches exist for quick tests on the CPU (the defaults, 64 and 32 batches of 8, are what was trained).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D          # noqa: E402
import net as N           # noqa: E402

B_RANGE = (-30.0, 100.0)


def checkpoint_blocks(net):
    """Recompute the activations of the stem, encoder, up and decoder blocks in the backward pass (same values and
    gradients, about 30 % slower, a fraction of the memory): the wide detector of arm C does not fit 24 GB at batch 12.
    Only the forward methods are wrapped; the state dict keeps its names."""
    import functools
    from torch.utils.checkpoint import checkpoint

    def wrap(m):
        f = m.forward
        m.forward = functools.partial(lambda f, *a: checkpoint(f, *a, use_reentrant=False), f)
    wrap(net.stem)
    for lst in (net.enc, net.up, net.dec):
        for m in lst:
            wrap(m)
    return net


class Stream(torch.utils.data.IterableDataset):
    """An endless stream of collated batches of training crops; each loader worker draws from its own generator."""

    def __init__(self, crops, batch):
        self.crops, self.batch = crops, batch

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng((self.crops.seed, info.id if info else 0, int(time.time() * 1e3) % 100000))
        while True:
            crops, flags, res = [], [], []
            for _ in range(self.batch):
                crops.append(self.crops.sample(rng))
                flags.append(self.crops.last_lowres)
                res.append(self.crops.last_res)
            yield (*D.collate(crops), torch.tensor(flags), torch.tensor(res, dtype=torch.float32))


LOCAL_DB = 200.0           # spatially varying augmentation: the extra B field reaches up to amp x LOCAL_DB (A^2)
LOCAL_AMP = (0.3, 1.0)     # per crop
LOCAL_LEVELS = 6           # blur levels 0, 40, ..., 200 blended linearly by the field
LOCAL_SIG = 0.3            # the noise field reaches up to U(0, LOCAL_SIG) (map units: C-alpha density median 0.66)
LOCAL_BN = (0.0, 60.0)     # the noise's own B (coloured noise), per crop
LOCAL_GRID = 4             # field control points per axis (smooth over ~n / 3 voxels)
LOCAL_GAIN = 2.5           # field = sigmoid(gain x trilinear N(0, 1) control points): spans ~0-1 within one crop


def _smooth_field(b, n, g, dev):
    f = torch.randn(b, 1, LOCAL_GRID, LOCAL_GRID, LOCAL_GRID, device=dev, generator=g)
    return torch.nn.functional.interpolate(f, size=(n, n, n), mode="trilinear", align_corners=True)


BLUR_B_PER_A2 = 9.2         # blur arm: a Gaussian envelope exp(-B s^2 / 4) down to e^-2.3 (0.1) at s = 1 / R: B = 9.2 R^2 (A^2)
BLUR_SNR = (0.02, 0.12)     # noise U(...) added after the blur (map units), as the low-resolution maps' noise is not blurred


def blur_to_resolution(x, rng_t, share, res=(4.5, 8.0), want_res=False):
    """Low-pass augmentation of the low-resolution arm B: that share of the crops (high-resolution maps) is filtered by a
    Fourier Gaussian to a resolution R drawn from `res` (A, 1 A voxels), then its scale is restored so that the crop's
    99.9 % quantile equals its value before the filter (stand-in for the whole-map P99.99 normalisation, which a crop
    cannot repeat: approximate) and white noise U(BLUR_SNR) is added. Targets unchanged. share = 0: x unchanged.
    want_res: returns (x, R) with R the drawn resolution of each crop (NaN for the crops left as they are)."""
    if share <= 0:
        return (x, torch.full((x.shape[0],), float("nan"), device=x.device)) if want_res else x
    b = x.shape[0]
    dev = x.device
    sel = torch.rand(b, device=dev, generator=rng_t) < share
    if not bool(sel.any()):
        return (x, torch.full((b,), float("nan"), device=dev)) if want_res else x
    n = x.shape[-1]
    f = torch.fft.fftfreq(n, device=dev)
    fr = torch.fft.rfftfreq(n, device=dev)
    s2 = f[:, None, None] ** 2 + f[None, :, None] ** 2 + fr[None, None, :] ** 2
    R = torch.empty(b, device=dev).uniform_(*res, generator=rng_t)
    Bf = BLUR_B_PER_A2 * R ** 2
    y = torch.fft.irfftn(torch.fft.rfftn(x, dim=(-3, -2, -1)) * torch.exp(-Bf[:, None, None, None, None] * s2 / 4),
                         s=x.shape[-3:], dim=(-3, -2, -1))
    q0 = torch.quantile(x.flatten(1).float()[:, ::7], 0.999, dim=1)
    q1 = torch.quantile(y.flatten(1).float()[:, ::7], 0.999, dim=1).clamp_min(1e-3)
    y = y * (q0 / q1).clamp(1.0, 8.0)[:, None, None, None, None]
    sig = torch.empty(b, device=dev).uniform_(*BLUR_SNR, generator=rng_t)
    y = y + torch.randn(y.shape, device=dev, generator=rng_t) * sig[:, None, None, None, None]
    y = torch.where(sel[:, None, None, None, None], y, x)
    return (y, torch.where(sel, R, torch.full_like(R, float("nan")))) if want_res else y


def augment(x, rng_t, local=0.0):
    """Global B from B_RANGE, scale, white noise U(0, 0.1). With local > 0, that share of the crops gets instead a
    smooth random extra-B field (0 - amp x LOCAL_DB, blended between LOCAL_LEVELS globally blurred copies) and a smooth
    noise-level field (correlated 0.6 with the B field; coloured noise), so one crop holds sharp and weak, quiet and
    noisy regions. Targets are unchanged. local = 0 draws exactly what the plain augmentation draws."""
    b = x.shape[0]
    X = torch.fft.rfftn(x, dim=(-3, -2, -1))
    n = x.shape[-1]
    f = torch.fft.fftfreq(n, device=x.device)
    fr = torch.fft.rfftfreq(n, device=x.device)
    s2 = f[:, None, None] ** 2 + f[None, :, None] ** 2 + fr[None, None, :] ** 2
    B = torch.empty(b, device=x.device).uniform_(*B_RANGE, generator=rng_t)
    X = X * torch.exp(-B[:, None, None, None, None] * s2 / 4)
    x = torch.fft.irfftn(X, s=x.shape[-3:], dim=(-3, -2, -1))
    scale = torch.empty(b, device=x.device).uniform_(0.7, 1.4, generator=rng_t)
    sig = torch.empty(b, device=x.device).uniform_(0.0, 0.1, generator=rng_t)
    noise = torch.randn_like(x) * sig[:, None, None, None, None]
    if local > 0:
        dev = x.device
        loc = torch.rand(b, device=dev, generator=rng_t) < local
        lv = torch.linspace(0, LOCAL_DB, LOCAL_LEVELS, device=dev)
        Y = torch.fft.irfftn(X[:, None] * torch.exp(-lv[None, :, None, None, None, None] * s2 / 4),
                             s=x.shape[-3:], dim=(-3, -2, -1))                          # (b, L, 1, n, n, n)
        fb = _smooth_field(b, n, rng_t, dev)
        amp = torch.empty(b, device=dev).uniform_(*LOCAL_AMP, generator=rng_t)
        db = torch.sigmoid(LOCAL_GAIN * fb) * amp[:, None, None, None, None] * LOCAL_DB       # (b, 1, n, n, n)
        pos = db / (LOCAL_DB / (LOCAL_LEVELS - 1))
        i0 = pos.floor().clamp(0, LOCAL_LEVELS - 2)
        t = pos - i0
        i0 = i0.long()
        y = Y.gather(1, i0[:, None]).squeeze(1) * (1 - t) + Y.gather(1, i0[:, None] + 1).squeeze(1) * t
        fn = 0.6 * fb + 0.8 * _smooth_field(b, n, rng_t, dev)
        smax = torch.empty(b, device=dev).uniform_(0.0, LOCAL_SIG, generator=rng_t)
        sn = torch.sigmoid(LOCAL_GAIN * fn) * smax[:, None, None, None, None]
        bn = torch.empty(b, device=dev).uniform_(*LOCAL_BN, generator=rng_t)
        w = torch.randn(x.shape, device=dev, generator=rng_t)
        w = torch.fft.irfftn(torch.fft.rfftn(w, dim=(-3, -2, -1)) * torch.exp(-bn[:, None, None, None, None] * s2 / 4),
                             s=x.shape[-3:], dim=(-3, -2, -1))
        w = w / w.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-6)
        m = loc[:, None, None, None, None]
        x = torch.where(m, y, x)
        noise = torch.where(m, w * sn, noise)
    return x * scale[:, None, None, None, None] + noise


def focal(logit, heat, negmask):
    logit = logit.float()
    p = torch.sigmoid(logit)
    pos = heat >= 1.0
    lp = -((1 - p) ** 2 * F.logsigmoid(logit))[pos].sum()
    ln = -((p ** 2) * (1 - heat) ** 4 * F.logsigmoid(-logit) * negmask).sum()
    return (lp + ln) / pos.sum().clamp(min=1)


def losses(out, heat, ign, idx, reg, reg_m, aa):
    neg_ca = (~ign).float()
    l_ca = focal(out[:, 0], heat[:, 0], neg_ca)
    l_p = focal(out[:, 1], heat[:, 1], neg_ca)            # (unmodelled density: neither a C-alpha nor a P negative)
    if len(idx):
        g = out[:, 2:].permute(0, 2, 3, 4, 1).reshape(-1, out.shape[1] - 2)[idx].float()
        d = F.smooth_l1_loss(g[:, :15], reg, beta=0.5, reduction="none").view(-1, 5, 3).sum(-1)
        l_reg = (d * reg_m).sum() / reg_m.sum().clamp(min=1)
        l_aa = F.cross_entropy(g[:, 15:], aa)
        acc = (g[:, 15:].argmax(1) == aa).float().mean()
    else:
        l_reg = l_aa = out.sum() * 0
        acc = torch.tensor(0.0)
    tot = l_ca + 0.5 * l_p + l_reg + 0.5 * l_aa
    return tot, dict(ca=l_ca.item(), p=l_p.item(), reg=l_reg.item(), aa=l_aa.item(), acc=acc.item())


@torch.no_grad()
def peaks(prob, thr=0.3):
    mx = F.max_pool3d(prob, 3, stride=1, padding=1)
    return (prob == mx) & (prob > thr)


@torch.no_grad()
def validate(model, val_batches, dev):
    model.eval()
    dev = torch.device(dev)
    agg = {}
    tp = fp = fn = tpp = 0
    cnt_ca = cnt_p = None
    for x, heat, ign, idx, reg, reg_m, aa, res in val_batches:
        if getattr(model, "cond", False):
            model.res = res.to(dev)
        x, heat, ign = x.to(dev), heat.to(dev), ign.to(dev)
        idx, reg, reg_m, aa = idx.to(dev), reg.to(dev), reg_m.to(dev), aa.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model(x)
        _, parts = losses(out, heat, ign, idx, reg, reg_m, aa)
        for k, v in parts.items():
            agg[k] = agg.get(k, 0) + v / len(val_batches)
        prob = torch.sigmoid(out[:, :1].float())
        pk = peaks(prob)[:, 0]
        c = slice(8, -8)
        truth = (heat[:, 0] >= 1.0)
        # a truth voxel is found when a peak lies within 1 voxel (3^3), a peak is right when a truth lies within 1
        near_pk = F.max_pool3d(pk[:, None].float(), 3, 1, 1)[:, 0] > 0
        near_tr = F.max_pool3d(truth[:, None].float(), 3, 1, 1)[:, 0] > 0
        t_c, p_c, ig_c = truth[:, c, c, c], pk[:, c, c, c], ign[:, c, c, c]
        tp += (t_c & near_pk[:, c, c, c]).sum().item()
        fn += (t_c & ~near_pk[:, c, c, c]).sum().item()
        tpp += (p_c & near_tr[:, c, c, c]).sum().item()       # precision counts peaks, not found truths: two peaks
        fp += (p_c & ~near_tr[:, c, c, c] & ~ig_c).sum().item()   # at one atom were one true positive before
        cnt_ca, cnt_p = map_like_counts(out, heat, idx, reg, cnt_ca, cnt_p)
    agg["recall"] = tp / max(tp + fn, 1)
    agg["precision"] = tpp / max(tpp + fp, 1)
    agg["score_old"] = agg["ca"] + agg["reg"] + 0.5 * agg["aa"]
    for name, cnt in (("ca", cnt_ca), ("p", cnt_p)):
        rec = cnt[:, 0] / np.maximum(cnt[:, 1], 1)
        prec = cnt[:, 2] / np.maximum(cnt[:, 3], 1)
        f1 = 2 * rec * prec / np.maximum(rec + prec, 1e-9)
        k = int(np.argmax(f1))
        agg.update({f"{name}_f1": float(f1[k]), f"{name}_rec": float(rec[k]), f"{name}_prec": float(prec[k]),
                    f"{name}_thr": SEL_THRS[k]})
    agg["score_sel"] = agg["ca_f1"] + 0.5 * agg["p_f1"]
    model.train()
    return agg


SEL_THRS = (0.1, 0.2, 0.3, 0.4, 0.5)
SEL_R = (1.5, 3.0)                  # match radius (voxels ~ A) for C-alphas (evaluate's recall_1.5) and P (merge 3 A)


def map_like_counts(out, heat, idx, reg, cnt_ca=None, cnt_p=None):
    """Crop counts scored as evaluate.py scores a map: C-alpha peaks (3^3 maxima >= 0.1) moved by their offsets,
    merged at predict.MERGE_A, then for each threshold of SEL_THRS matched one-to-one (evaluate.match) to the true
    C-alpha positions (label voxel + its C-alpha vector) within SEL_R[0]; P peaks (no offset, merged at 3) to the P
    centre voxels within SEL_R[1]. Truths and predictions are counted in the crop's central region, matched against
    the whole crop. Every prediction counts (unexplained density too: evaluate's precision_3 is over the whole box).
    Rows per threshold: matched truths, truths, matched predictions, predictions."""
    import evaluate as E
    import predict as P
    cnt_ca = np.zeros((len(SEL_THRS), 4)) if cnt_ca is None else cnt_ca
    cnt_p = np.zeros((len(SEL_THRS), 4)) if cnt_p is None else cnt_p
    o = out.float()
    B, n = o.shape[0], o.shape[-1]
    prob = torch.sigmoid(o[:, :2])
    pk = (prob == F.max_pool3d(prob, 3, 1, 1)) & (prob > min(SEL_THRS))
    q = torch.nonzero(pk[:, 0])                                        # (k, 4): crop, z, y, x
    off = o[q[:, 0], 2:5, q[:, 1], q[:, 2], q[:, 3]].cpu().numpy()
    sc = prob[q[:, 0], 0, q[:, 1], q[:, 2], q[:, 3]].cpu().numpy()
    q = q.cpu().numpy()
    qp = torch.nonzero(pk[:, 1])
    scp = prob[qp[:, 0], 1, qp[:, 1], qp[:, 2], qp[:, 3]].cpu().numpy()
    qp = qp.cpu().numpy()
    tb = (idx // n ** 3).cpu().numpy()
    tv = np.stack(np.unravel_index((idx % n ** 3).cpu().numpy(), (n, n, n)), 1) + reg[:, :3].float().cpu().numpy()
    hp = torch.nonzero(heat[:, 1] >= 1.0).cpu().numpy()
    lo, hi = 8, n - 8

    def central(a):
        return np.all((a >= lo) & (a < hi), 1)

    def add(cnt, pred, score, truth, r, merge):
        if len(pred):
            keep = P._nms_merge(pred, score, merge)
            pred, score = pred[keep], score[keep]
        ct, cp = central(truth), central(pred)
        for k, t in enumerate(SEL_THRS):
            s = score >= t
            ti, pi = E.match(truth, pred[s], r)
            cnt[k] += (ct[ti].sum(), ct.sum(), cp[s][pi].sum(), cp[s].sum())
    for b in range(B):
        t = tv[tb == b]
        t = np.unique(np.round(t, 3), axis=0) if len(t) else t.reshape(0, 3)    # one row per C-alpha
        m = q[:, 0] == b
        add(cnt_ca, q[m, 1:] + off[m], sc[m], t, SEL_R[0], P.MERGE_A)
        mp = qp[:, 0] == b
        add(cnt_p, qp[mp, 1:].astype(np.float64), scp[mp], hp[hp[:, 0] == b, 1:].astype(np.float64), SEL_R[1], 3.0)
    return cnt_ca, cnt_p


def save_atomic(obj, path):
    """torch.save to a temporary name, then rename: an interrupted save never leaves a damaged last.pt / best.pt."""
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json_atomic(obj, path):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--widths", default="16,32,64,128")
    ap.add_argument("--blocks", default="1,1,2,2")
    ap.add_argument("--iters", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val_every", type=int, default=2500)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training entries (smoke test)")
    ap.add_argument("--stride", type=int, default=1, help="every k-th training entry (the list is grouped by resolution "
                    "bin, so this keeps the bins balanced: the learning curve's subsets)")
    ap.add_argument("--train_keys", default="train", help="split.json lists to train on, e.g. train,train_ext")
    ap.add_argument("--resume", default="", help="a last.pt with its optimiser state: go on from its iteration (same "
                    "--iters and --lr, so the learning-rate schedule continues, and the same validation panel: refused "
                    "otherwise unless --force_resume)")
    ap.add_argument("--select", choices=("new", "old"), default=None, help="best.pt by score_sel (new: map-like F1, "
                    "the default for a new run) or score_old (old: crop losses); a resumed run keeps its checkpoint's rule "
                    "(old when it records none)")
    ap.add_argument("--force_resume", action="store_true", help="resume although --iters / --lr / the validation panel "
                    "differ from the checkpoint's")
    ap.add_argument("--init", default="", help="start from this checkpoint's weights (fresh optimiser, the schedule of "
                    "--iters / --lr / --warm from iteration 0): fine-tuning arms")
    ap.add_argument("--warm", type=int, default=1000, help="linear warm-up iterations")
    ap.add_argument("--aug_local", type=float, default=0.0, help="share of crops with the spatially varying B / noise "
                    "fields (augment)")
    ap.add_argument("--weak", type=float, default=0.0, help="share of C-alpha crops drawn by weakness (data.Crops)")
    ap.add_argument("--outside", type=float, default=0.0, help="share of crops that are whole-box negatives (fetch.py "
                    "aux sidecars; data.Crops)")
    ap.add_argument("--lowres_keys", default="", help="split.json lists (of --train_keys) holding the 4.5-8 A maps, for "
                    "--lowres_share")
    ap.add_argument("--lowres_share", type=float, default=0.0, help="share of crops drawn from the --lowres_keys entries "
                    "(0 = every entry equally likely)")
    ap.add_argument("--blur", type=float, default=0.0, help="share of the high-resolution crops low-passed to 4.5-8 A "
                    "(blur_to_resolution; arm B; not applied to validation)")
    ap.add_argument("--blur_res", default="4.5,8.0", help="the blur's resolution range (A)")
    ap.add_argument("--ema", type=float, default=0.0, help="decay of an exponential moving average of the weights (0 = off): "
                    "validated with the weights at every validation, saved as ema.pt (latest) and best_ema.pt; training is unchanged")
    ap.add_argument("--cond", action="store_true", help="the map's resolution as an input (net.ResUNet3D: FiLM); a blurred "
                    "crop's resolution is the one it was blurred to. Training / evaluation only: not packable for the runtime")
    ap.add_argument("--ckpt_act", action="store_true", help="recompute block activations in the backward pass (memory for "
                    "time; the same training): wide detectors on 24 GB cards")
    ap.add_argument("--ign_level", type=float, default=None, help="IGN_LEVEL of this run (data.py; default the shipped 0.15)")
    ap.add_argument("--crop", type=int, default=64, help="crop edge in voxels (64 trained; smaller only for quick tests)")
    ap.add_argument("--val_batches", type=int, default=32, help="validation batches of 8 fixed crops (32 trained)")
    ap.add_argument("--seed", type=int, default=0, help="added to the crop streams' seeds and, when not 0, seeds the network start (0 = as trained: the start is unseeded)")
    ap.add_argument("--reload_flag", default="", help="when this file exists at a validation, save, write OUT/reload_exit and "
                    "exit with code 3, so that a wrapper can resume with --resume OUT/last.pt on the entries present then "
                    "(training while the data are still being downloaded)")
    a = ap.parse_args(argv)
    if a.ign_level is not None:
        D.set_ign_level(a.ign_level)
    # several GPUs: torchrun --nproc_per_node G train.py ... (DistributedDataParallel; --batch is per GPU, each rank its
    # own crop stream; rank 0 validates and saves)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    cuda = torch.cuda.is_available()
    rank, lrank = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        torch.cuda.set_device(lrank)
        torch.distributed.init_process_group("nccl", device_id=torch.device("cuda", lrank))
    main0 = rank == 0
    os.makedirs(a.out, exist_ok=True)
    split = json.load(open(os.path.join(a.data, "split.json")))
    prep = os.path.join(a.data, "prep")

    def load(names, got=None, aux=False):
        es = []
        for n in names:
            p = os.path.join(prep, n + ".npz")
            if os.path.exists(p):
                try:
                    es.append(D.load_aux(D.load_entry(p), p, a.outside > 0) if aux else D.load_entry(p))
                    if got is not None:
                        got.append(n)
                except Exception as ex:          # noqa: BLE001
                    print("skip", n, ex, flush=True)
        return es
    tr_names = [e["emdb"] for k in a.train_keys.split(",") for e in split[k]][:: a.stride]
    if a.limit:
        tr_names = tr_names[: a.limit]
    t0 = time.time()
    train_got = []
    train = load(tr_names, train_got, aux=a.weak > 0 or a.outside > 0)
    lr_names = {e["emdb"] for k in a.lowres_keys.split(",") if k for e in split[k]}
    res_of = {e["emdb"]: float(e["res"]) for k, v in split.items() if isinstance(v, list)
              for e in v if isinstance(e, dict) and "res" in e}
    for e, n in zip(train, train_got):
        e["lowres"] = n in lr_names
        e["res"] = res_of.get(n, 6.0)
    val_panel = []                               # the validation entries loaded (their crops are the panel)
    val = load([e["emdb"] for e in split["val"]], val_panel)
    for e, n in zip(val, val_panel):
        e["res"] = res_of.get(n, 6.0)
    settings = dict(iters=a.iters, lr=a.lr, widths=a.widths, blocks=a.blocks, batch=a.batch, train_keys=a.train_keys,
                    stride=a.stride, limit=a.limit, init=a.init, warm=a.warm, aug_local=a.aug_local, weak=a.weak,
                    outside=a.outside, crop=a.crop, lowres_keys=a.lowres_keys, lowres_share=a.lowres_share, blur=a.blur,
                    blur_res=a.blur_res, ign_level=D.IGN_LEVEL, ckpt_act=a.ckpt_act)
    if main0:
        print(f"loaded {len(train)} train, {len(val)} val entries in {time.time() - t0:.0f} s; {world} GPU(s), "
              f"batch {a.batch} per GPU", flush=True)
        if a.weak > 0 or a.outside > 0:
            print(f"aux: {sum('b' in e for e in train)} entries with B-factors, {sum('out' in e for e in train)} with "
                  f"whole-box negatives ({sum(len(e.get('out', ())) for e in train)} crops)", flush=True)
    dev = torch.device("cuda", lrank) if cuda else torch.device("cpu")
    if a.seed:                                 # the start of the network too (seed 0: unseeded, as the shipped weights were trained)
        torch.manual_seed(a.seed)
    net = N.detector(tuple(int(v) for v in a.widths.split(",")), tuple(int(v) for v in a.blocks.split(",")),
                     cond=a.cond).to(dev)
    if a.ckpt_act:
        checkpoint_blocks(net)
    if main0:
        print(f"params {N.n_params(net) / 1e6:.2f} M", flush=True)
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[lrank]) if world > 1 else net
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    ema = copy.deepcopy(net).eval() if a.ema > 0 and main0 else None
    best_ema = None
    warm = a.warm

    def lr_at(it):
        return a.lr * min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(it, a.iters) / a.iters))
    vrng = np.random.default_rng(123)
    vcrops = D.Crops(val, crop=a.crop, seed=123)
    val_batches = []
    for _ in range(a.val_batches):
        cs, rs = [], []
        for _ in range(8):
            cs.append(vcrops.sample(vrng))
            rs.append(vcrops.last_res)
        val_batches.append((*D.collate(cs), torch.tensor(rs, dtype=torch.float32)))
    ck0 = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None
    it0 = int(ck0["it"]) if a.resume else 0
    if a.resume:
        # the schedule continues only with the same --iters / --lr (40k of 60000 is cosine 0.25, of 120000 0.75), and
        # a best score compares only crops of the same validation panel
        bad = []
        old = ck0.get("settings")
        if old is None:
            print("resume: the checkpoint records no settings / panel (older train.py): not checked", flush=True)
        else:
            bad += [f"{k} {old[k]} -> {settings[k]}" for k in ("iters", "lr") if old.get(k) != settings[k]]
            if ck0.get("val_panel") is not None and ck0["val_panel"] != val_panel:
                bad.append(f"validation panel {len(ck0['val_panel'])} entries -> {len(val_panel)} "
                           f"(missing {sorted(set(ck0['val_panel']) - set(val_panel))[:5]}, new "
                           f"{sorted(set(val_panel) - set(ck0['val_panel']))[:5]})")
        ck_select = ck0.get("select", "old")             # (checkpoints before this option chose by the old score)
        if a.select is not None and a.select != ck_select:
            bad.append(f"best.pt selection {ck_select} -> {a.select}")
        if bad and not a.force_resume:
            raise SystemExit("resume refused: " + "; ".join(bad) + " (--force_resume to go on anyway)")
        if bad:
            print("resume forced despite: " + "; ".join(bad), flush=True)
    select = (a.select or ck0.get("select", "old")) if a.resume else (a.select or "new")
    # a resumed run's crops from another seed (the same seed would repeat the first run's crop sequence)
    loader = torch.utils.data.DataLoader(Stream(D.Crops(train, crop=a.crop, seed=rank + 7919 * it0 + a.seed, weak=a.weak,
                                                        outside=a.outside, lowres=a.lowres_share), a.batch), batch_size=None,
                                         num_workers=a.workers, persistent_workers=a.workers > 0,
                                         prefetch_factor=4 if a.workers > 0 else None)
    g = torch.Generator(device=dev)
    g.manual_seed(rank)
    best = None
    hist = []
    start = 0
    if a.init:
        assert not a.resume, "--init starts a new run; --resume continues one"
        ci = torch.load(a.init, map_location="cpu", weights_only=False)
        assert tuple(ci["config"]["widths"]) == tuple(net.config()["widths"]) and \
            tuple(ci["config"]["blocks"]) == tuple(net.config()["blocks"]), (ci["config"], net.config())
        net.load_state_dict(ci["state"])
        if ema is not None:
            ema.load_state_dict(net.state_dict())
        if main0:
            print(f"weights from {a.init} (iteration {ci.get('it')}); fresh optimiser, schedule from 0", flush=True)
    if a.resume:
        net.load_state_dict(ck0["state"])
        opt.load_state_dict(ck0["opt"])
        start, best = int(ck0["it"]), ck0.get("best")
        if ema is not None and ck0.get("ema") is not None:
            ema.load_state_dict(ck0["ema"])
            best_ema = ck0.get("best_ema")
        elif ema is not None:
            ema.load_state_dict(net.state_dict())
        if select != ck0.get("select", "old"):
            best = best_ema = None   # (forced: another rule's best is not comparable)
        if not os.path.exists(os.path.join(a.out, "best.pt")):
            best = None              # resumed into another folder: its first validation writes best.pt
        hp = os.path.join(a.out, "val.json")
        hist = json.load(open(hp)) if os.path.exists(hp) else []
        if main0:
            print(f"resumed from {a.resume} at iteration {start} with {len(train)} train entries", flush=True)
    t0 = time.time() - (60 * hist[-1]["min"] if hist else 0)
    run = {}
    reload_now = False
    for it, (x, heat, ign, idx, reg, reg_m, aa, is_lr, res) in enumerate(loader, start=start):
        if it >= a.iters:
            break
        for pg in opt.param_groups:
            pg["lr"] = lr_at(it)
        x = x.to(dev, non_blocking=True)
        if a.blur > 0:                 # only the crops of the high-resolution maps
            xb, rb = blur_to_resolution(x, g, a.blur, tuple(float(v) for v in a.blur_res.split(",")), want_res=True)
            hi = ~is_lr.to(dev)
            x = torch.where(hi[:, None, None, None, None], xb, x)
            res = torch.where((hi & ~torch.isnan(rb)).cpu(), rb.cpu(), res)
        x = augment(x, g, a.aug_local)
        if a.cond:
            net.res = res.to(dev)
        heat, ign = heat.to(dev, non_blocking=True), ign.to(dev, non_blocking=True)
        idx, reg, reg_m, aa = (t.to(dev, non_blocking=True) for t in (idx, reg, reg_m, aa))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
            out = model(x)
        loss, parts = losses(out, heat, ign, idx, reg, reg_m, aa)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if ema is not None:
            with torch.no_grad():
                for pe, pn in zip(ema.state_dict().values(), net.state_dict().values()):
                    if pe.dtype.is_floating_point:
                        pe.mul_(a.ema).add_(pn.detach(), alpha=1.0 - a.ema)
                    else:
                        pe.copy_(pn)
        for k, v in parts.items():
            run[k] = 0.98 * run.get(k, v) + 0.02 * v
        if it % 200 == 0 and main0:
            el = time.time() - t0
            print(f"it {it} {el / 60:.1f} min lr {lr_at(it):.2e} " + " ".join(f"{k} {v:.3f}" for k, v in run.items()),
                  flush=True)
        if ((it + 1) % a.val_every == 0 or it + 1 == a.iters) and not main0:
            torch.distributed.barrier()
        elif (it + 1) % a.val_every == 0 or it + 1 == a.iters:
            v = validate(net, val_batches, dev)
            v["it"] = it + 1
            v["min"] = (time.time() - t0) / 60
            hist.append(v)
            print("VAL " + json.dumps({k: round(x, 4) for k, x in v.items()}), flush=True)
            score = v["score_sel"] if select == "new" else v["score_old"]
            ck = dict(state=net.state_dict(), config=net.config(), it=it + 1, val=v, gpus=world, settings=settings,
                      val_panel=val_panel, select=select)
            if best is None or (score > best if select == "new" else score < best):
                best = score
                save_atomic(ck, os.path.join(a.out, "best.pt"))
            if ema is not None:
                ve = validate(ema, val_batches, dev)
                ve["it"] = it + 1
                v["ema_val"] = {k: round(x, 4) for k, x in ve.items()}
                print("VAL-EMA " + json.dumps(v["ema_val"]), flush=True)
                se = ve["score_sel"] if select == "new" else ve["score_old"]
                cke = dict(ck, state=ema.state_dict(), val=ve)
                save_atomic(cke, os.path.join(a.out, "ema.pt"))
                if best_ema is None or (se > best_ema if select == "new" else se < best_ema):
                    best_ema = se
                    save_atomic(cke, os.path.join(a.out, "best_ema.pt"))
            save_atomic(dict(ck, opt=opt.state_dict(), best=best, ema=None if ema is None else ema.state_dict(),
                             best_ema=best_ema), os.path.join(a.out, "last.pt"))
            write_json_atomic({"it": it + 1}, os.path.join(a.out, "last.json"))
            write_json_atomic(hist, os.path.join(a.out, "val.json"))
            if it + 1 == a.iters:
                write_json_atomic({"it": it + 1, "iters": a.iters}, os.path.join(a.out, "done.json"))
            if world > 1:
                torch.distributed.barrier()
        if a.reload_flag and ((it + 1) % a.val_every == 0) and it + 1 < a.iters:
            flag = torch.tensor([float(main0 and os.path.exists(a.reload_flag))], device=dev)
            if world > 1:
                torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            if flag.item() > 0:
                reload_now = True
                if main0:
                    print(f"reload flag at iteration {it + 1}: saved, exiting to load the entries present now", flush=True)
                    write_json_atomic({"it": it + 1}, os.path.join(a.out, "reload_exit"))  # torchrun turns exit 3 into 1
                break
    if world > 1:
        torch.distributed.destroy_process_group()
    if reload_now:
        sys.exit(3)


if __name__ == "__main__":
    main()

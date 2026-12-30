# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.


"""Experimental sequence-free backbone field on Structor crops. Train on a mk_arm_data split.

The field lives on every other voxel of the 1 A detector grid. It predicts soft occupancy of
the polyline through bonded C-alphas and a sign-independent tangent tensor in z,y,x order.
"""

import argparse
import json
from pathlib import Path

import data as D
import numpy as np
import torch
import train
from torch import nn
from torch.nn import functional as F

from celeris.structor_field import FieldNet


@torch.no_grad()
def targets(idx, reg, mask, batch, size):
    """Rasterize each bond once from the nearest labelled voxel. No interpolation across breaks."""
    use = (reg[:, :3].abs().amax(1) <= 0.5) & (mask[:, 3] > 0)
    i, reg = idx[use], reg[use]
    voxel = torch.stack([i // size**2 % size, i // size % size, i % size], 1)
    v = reg[:, 9:12] - reg[:, :3]
    u = F.normalize(v, dim=1)
    tensor = torch.cat([u.square(), u[:, :1] * u[:, 1:], u[:, 1:2] * u[:, 2:]], 1)
    offsets = torch.linspace(0, 1, 5, device=i.device)
    xyz = voxel[:, None] + reg[:, None, :3] + offsets[None, :, None] * v[:, None]
    q = (xyz / 2).round().long()
    n = size // 2
    valid = ((q >= 0) & (q < n)).all(2)
    z, y, x = q.unbind(2)
    loc = (i[:, None] // size**3 * n**3 + z * n * n + y * n + x)[valid]
    accum = reg.new_zeros(batch * n**3, 7)
    vals = torch.cat([torch.ones_like(u[:, :1]), tensor], 1)
    accum.index_add_(0, loc, vals[:, None].expand(-1, 5, -1)[valid])
    accum = accum.view(batch, n, n, n, 7).movedim(-1, 1)
    field = accum / accum[:, :1].clamp_min(1)
    # A narrow Gaussian spreads the vector evidence near the centreline.
    a = torch.arange(-1, 2, device=i.device).float()
    kernel = torch.exp(-torch.stack(torch.meshgrid(a, a, a, indexing="ij")).square().sum(0) / 0.7)
    smoothed = F.conv3d(field, kernel[None, None].expand(7, 1, 3, 3, 3), padding=1, groups=7)
    weight = smoothed[:, :1]
    return torch.cat([weight.clamp_max(1), smoothed[:, 1:] / weight.clamp_min(1e-6)], 1)


def field_loss(pred, target, ignore):
    y = target[:, 0]
    valid = (~ignore[:, ::2, ::2, ::2]).float()
    p = pred[:, 0].float()
    weight = valid * (1 + 9 * y)
    occupancy = (F.binary_cross_entropy_with_logits(p, y, reduction="none") * weight).sum() / weight.sum().clamp_min(1)
    error = (pred[:, 1:].float() - target[:, 1:]).square().sum(1)
    return occupancy + (error * y * valid).sum() / (y * valid).sum().clamp_min(1)


class Batches(torch.utils.data.IterableDataset):
    def __init__(self, entries, batch, seed):
        self.crops = D.Crops(entries, crop=48, lowres=0.5)
        self.seed, self.batch = seed, batch

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            samples, flags = [], []
            for _ in range(self.batch):
                samples.append(self.crops.sample(rng))
                flags.append(self.crops.last_lowres)
            x, _, ign, idx, reg, mask, _ = D.collate(samples)
            yield x, ign, idx, reg, mask, torch.tensor(flags)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    split = json.loads((args.data / "split.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device=dev).manual_seed(args.seed)

    def load(rows):
        entries = []
        for e in rows:
            path = args.data / "prep" / (e["emdb"] + ".npz")
            if path.is_file():
                record = D.load_entry(str(path))
                entries.append(dict(record, lowres=e["res"] > 4.5, name=e["emdb"]))
        print("maps", len(entries), "coarse", sum(e["lowres"] for e in entries), flush=True)
        if len({e["lowres"] for e in entries}) != 2:
            raise ValueError("need both sharp and coarse samples")
        return entries

    training = load(split["train"] + split["lowres_det"])
    validation = load(split["val"])
    ids = {e["name"] for e in training}
    excluded = {e["emdb"] for key in ("val", "lowres_s2") for e in split[key]}
    if ids & excluded:
        raise ValueError("field training overlaps validation or graph training")
    val_iter = iter(Batches(validation, args.batch, 42))
    panel = [next(val_iter) for _ in range(16)]
    del validation, val_iter
    stream = torch.utils.data.DataLoader(
        Batches(training, args.batch, args.seed),
        batch_size=None,
        num_workers=args.workers,
        **({"multiprocessing_context": "fork"} if args.workers else {}),
    )
    batches = iter(stream)
    model = FieldNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)

    def loss(batch, augment=False):
        x, ign, idx, reg, mask, coarse = (a.to(dev) for a in batch)
        if augment:
            x = torch.where(coarse[:, None, None, None, None], x, train.blur_to_resolution(x, g, 0.5))
            x = train.augment(x, g, 0.35)
        y = targets(idx, reg, mask, len(x), x.shape[-1])
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pred = model(x)
        return field_loss(pred, y, ign)

    best = float("inf")
    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        value = loss(next(batches), True)
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % args.every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                score = float(torch.stack([loss(b) for b in panel]).mean())
            print(json.dumps({"step": step, "train": value.item(), "val": score}), flush=True)
            if score < best:
                best = score
                train.save_atomic(
                    {
                        "state": model.state_dict(),
                        "format": 1,
                        "seed": args.seed,
                        "step": step,
                        "val": best,
                        "trained": sorted(ids),
                    },
                    str(args.out / "best.pt"),
                )


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fit two independent W2 residual heads. Only training maps enter optimization or model selection."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from celeris import structor_context as ctx
from training.structor.context_data import MANIFEST


def objective(task, out, letters, q, shift):
    if task == "fragment":
        # Separate targets for proximity at 1, 2 and 3 A, plus directed successor support.
        quality = F.binary_cross_entropy_with_logits(out[:, :4], q)
        err = F.smooth_l1_loss(0.8 * out[:, 4:].tanh(), shift, reduction="none", beta=0.25)
        return quality + (err.mean(1) * q[:, 1]).sum() / q[:, 1].sum().clamp_min(1)
    logits = out[:, :100].view(-1, 5, 20)
    logp = F.log_softmax(logits, dim=2)
    valid = letters >= 0
    ce = -logp.gather(2, letters.clamp_min(0).unsqueeze(2)).squeeze(2)
    center = valid[:, 2]
    type_loss = (ce[:, 2] * center).sum() / center.sum().clamp_min(1)
    flank_loss = (ce * valid).sum() / valid.sum().clamp_min(1)
    # Prefer the correct sequence window over reversal, shifts, shuffles, and unrelated windows.
    # Use offsets with full targets only. Missing letters cannot reveal which is the positive.
    choices = torch.stack(
        [
            letters,
            letters.flip(1),
            letters.roll(1, 1),
            letters.roll(-1, 1),
            letters[:, [2, 4, 1, 0, 3]],
            letters.roll(1, 0),
        ],
        2,
    )
    scores = logp.gather(2, choices.clamp_min(0)).sum(1)
    complete = valid.all(1)
    ranking = F.cross_entropy(scores, torch.zeros_like(letters[:, 0]), reduction="none")
    use = complete & complete.roll(1)
    contrast = (ranking * use).sum() / use.sum().clamp_min(1)
    unmatched = F.binary_cross_entropy_with_logits(out[:, 100], center.float())
    return type_loss + 0.6 * flank_loss + 0.2 * contrast + 0.5 * unmatched


def partition(root, task):
    manifest = json.loads((MANIFEST / "split_ext.json").read_text())
    train = {r["emdb"] for r in manifest["train_ext"]}
    protected = {r["emdb"] for key in ("val", "test") for r in manifest[key]}
    paths = sorted((root / ("standard" if task == "sequence" else "relaxed")).glob("EMD-*.npz"))
    if not paths or any(p.stem not in train or p.stem in protected or p.name.count(".") != 1 for p in paths):
        raise ValueError("expected clean training caches")
    hold = [p for p in paths if hashlib.sha256(p.stem.encode()).digest()[0] < 16]
    check = set(hold)
    if not hold or len(paths) == len(hold):
        raise ValueError("need both fit and held-out training maps")
    return [p for p in paths if p not in check], hold


def pack(paths, device):
    rows = []
    offset = 0
    for p in paths:
        with np.load(p) as z:
            x = ctx.features(z["geo"], z["grid"]).astype("f2")
            if not np.isfinite(x).all():
                raise ValueError("nonfinite inputs")
            ix = ctx.windows(z["chain"])
            ix[ix >= 0] += offset
            rows.append((x, ix.astype("i"), z["letters"], z["quality"], z["shift"]))
            offset += len(x)
    return tuple(torch.as_tensor(np.concatenate(parts), device=device) for parts in zip(*rows))


def step(model, data, idx):
    x, ix, letters, q, shift = data
    ids = ix[idx].long()
    scores = model(x[ids.clamp_min(0)], ids >= 0)
    return objective(model.task, scores, letters[idx].long(), q[idx].float(), shift[idx])


def train(a, task):
    torch.manual_seed(a.seed)
    fit, hold = partition(a.data, task)
    print(task, len(fit), len(hold), flush=True)
    tr, va = (pack(ps, a.device) for ps in (fit, hold))
    model = ctx.ContextNet(task).to(a.device)
    std, mu = torch.std_mean(tr[0][::7].float(), dim=0)
    model.mean.copy_(mu)
    model.scale.copy_(std.clamp_min(0.02))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    valid = torch.randint(len(va[0]), (16, a.batch), device=a.device)
    print("positions", len(tr[0]), len(va[0]), flush=True)
    start = time.monotonic()
    best = float("inf")
    total = torch.zeros((), device=a.device)
    count = 0
    for k in range(1, a.steps + 1):
        model.train()
        opt.param_groups[0]["lr"] = 0.0015 * min(k / 300, 1) * (0.55 + 0.45 * math.cos(math.pi * k / a.steps))
        idx = torch.randint(len(tr[0]), (a.batch,), device=a.device)
        opt.zero_grad(set_to_none=True)
        loss = step(model, tr, idx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.detach()
        count += 1
        if k % a.every == 0 or k == a.steps:
            model.eval()
            with torch.no_grad():
                val = torch.stack([step(model, va, i) for i in valid]).mean().item()
            print(
                json.dumps(
                    {
                        "task": task,
                        "step": k,
                        "train": total.item() / count,
                        "held": val,
                        "elapsed": round(time.monotonic() - start, 1),
                    }
                ),
                flush=True,
            )
            if not np.isfinite(val):
                raise RuntimeError("nonfinite validation loss")
            if val < best:
                best = val
                dest = a.out / f"{task}{a.seed}.pt"
                tmp = dest.with_suffix(".tmp")
                torch.save(
                    {
                        "context_format": ctx.CONTEXT_FORMAT,
                        "task": task,
                        "state": model.state_dict(),
                        "seed": a.seed,
                        "step": k,
                        "held_loss": best,
                        "training_maps": [p.stem for p in fit],
                        "held_maps": [p.stem for p in hold],
                    },
                    tmp,
                )
                tmp.replace(dest)
            total.zero_()
            count = 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tasks", nargs="+", default=["sequence", "fragment"], choices=("sequence", "fragment"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", default=12000, type=int)
    p.add_argument("--batch", default=1024, type=int)
    p.add_argument("--every", default=500, type=int)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("high")
    for task in args.tasks:
        train(args, task)

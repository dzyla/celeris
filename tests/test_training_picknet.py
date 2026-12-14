# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Smoke test of the general particle picker's training code (training/picknet/): a tiny synthetic picking set in the
pb.py layout, `train_net.py pretrain` for a few steps on the CPU, `ship.py`, and the result loaded by celeris.picknet.
Seconds on a CPU; checks that the code runs and the loss falls, not what the shipped network reaches
(docs/training.md)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "training", "picknet")


def _make_set(base: str, name: str = "syn", n_mics: int = 4, size: int = 256, apix: float = 4.0, diam_a: float = 100.0):
    """Dark Gaussian blobs of the particle's size on white noise; truth = their centres (A)."""
    d = os.path.join(base, "sets", name)
    os.makedirs(os.path.join(d, "b4"))
    g = np.random.default_rng(0)
    yy, xx = np.mgrid[:size, :size]
    sig = diam_a / apix / 4
    mics, truth = [], []
    for i in range(n_mics):
        st = f"m{i:02d}"
        img = g.normal(0, 1, (size, size)).astype(np.float32)
        c = g.uniform(20, size - 20, (14, 2))
        for y, x in c:
            img -= 2.5 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sig ** 2)).astype(np.float32)
        np.save(os.path.join(d, "b4", st + ".npy"), img)
        mics.append(dict(stem=st, path="", apix=apix, ny=size, nx=size, du=15000.0, dv=15000.0, ang=0.0,
                         x0=0, x1=size, y0=0, y1=size))
        truth += [dict(stem=st, x_a=x * apix, y_a=y * apix) for y, x in c]
    pd.DataFrame(mics).to_csv(os.path.join(d, "mics.csv"), index=False)
    pd.DataFrame(truth).to_csv(os.path.join(d, "truth.csv"), index=False)
    json.dump(dict(diameter_a=diam_a, kv=300.0, cs_mm=2.7, q0=0.07, dark=True), open(os.path.join(d, "meta.json"), "w"))


def _run(args, env):
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_picknet_training_runs_and_ships(tmp_path):
    base = str(tmp_path / "bench")
    _make_set(base)
    env = dict(os.environ, PICKBENCH=base, CELERIS_DEVICE="cpu", PYTHONPATH=ROOT)
    out = _run([os.path.join(TRAIN, "train_net.py"), "pretrain", "smoke", "--train", "syn", "--steps", "80",
                "--batch", "4", "--crop", "64", "--loss", "bce", "--npx", "24", "--widths", "8,8,16,16,16",
                "--noflip", "--device", "cpu"], env)
    losses = [float(x) for x in re.findall(r"step \d+/80 loss ([0-9.]+)", out)]
    assert len(losses) >= 4, out
    assert np.mean(losses[-2:]) < np.mean(losses[:2]), losses
    net_path = os.path.join(base, "nets", "smoke.pt")
    shipped = str(tmp_path / "picknet.pt")
    _run([os.path.join(TRAIN, "ship.py"), net_path, shipped, "--trained-on", "synthetic"], env)

    from celeris import picknet as pn
    net = pn.load(shipped, "cpu")
    d = torch.load(shipped, map_location="cpu", weights_only=True)
    assert d["trained_on"] == "synthetic" and int(d["npx"]) == 24 and int(d["steps"]) == 80
    assert tuple(net.widths) == (8, 8, 16, 16, 16)
    img = torch.randn(96, 96)
    p = pn.score_map(net, img)
    assert p.shape == img.shape and bool(torch.isfinite(p).all())

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Smoke test of the region network's training code (training/regions/train_regions.py): a tiny synthetic data folder
(binned micrographs + label maps), `train` for a few epochs on the CPU, and the weights loaded by celeris.regions.
Seconds on a CPU; checks that the code runs and the loss falls, not what the shipped network reaches
(docs/training.md)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "training", "regions", "train_regions.py")


def _module():
    spec = importlib.util.spec_from_file_location("train_regions_smoke", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_data(d: str, n: int = 8, size: int = 96):
    """Noise micrographs, each with a bright flat patch (film, label 1) and a dark disk (contamination, label 4); the
    rest is ice (label 0), a ring around the blobs unlabelled (255)."""
    os.makedirs(os.path.join(d, "mics"))
    os.makedirs(os.path.join(d, "labels"))
    g = np.random.default_rng(1)
    yy, xx = np.mgrid[:size, :size]
    for i in range(n):
        img = g.normal(0, 1, (size, size)).astype(np.float32)
        lab = np.zeros((size, size), np.uint8)
        y0, x0 = g.integers(5, size // 2, 2)
        film = (yy >= y0) & (yy < y0 + 30) & (xx >= x0) & (xx < x0 + 30)
        img[film] = 0.3 * img[film] + 3.0
        lab[film] = 1
        cy, cx = g.integers(15, size - 15, 2)
        r = np.hypot(yy - cy, xx - cx)
        img[r < 8] -= 4.0
        lab[r < 8] = 4
        lab[(r >= 8) & (r < 11) & ~film] = 255
        np.save(os.path.join(d, "mics", f"m{i:02d}.npy"), img + 10.0)       # (a positive level, as micrographs)
        np.save(os.path.join(d, "labels", f"m{i:02d}.npy"), lab)


def test_regions_training_runs_and_loads(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    tr = _module()
    tr.DEV = "cpu"
    data = str(tmp_path / "syn")
    _make_data(data)
    out = str(tmp_path / "regions.pt")
    a = argparse.Namespace(data=[data + ":0.25"], out=out, epochs=12, batch=2, crop=64, lr=3e-3, val_frac=0.3, seed=0)
    tr.train(a)
    text = capsys.readouterr().out
    losses = [float(x) for x in re.findall(r"loss ([0-9.]+)\s+val:", text)]
    assert len(losses) == 12, text
    assert np.mean(losses[-3:]) < np.mean(losses[:3]), losses
    split = json.load(open(str(tmp_path / "regions_split.json")))
    assert len(split["syn"]["val"]) == 2 and len(split["syn"]["train"]) == 6

    from celeris import regions as rg
    m = rg.load_model(out, "cpu")
    sd = torch.load(out, map_location="cpu", weights_only=True)
    assert sd["data"] == ["syn"] and tuple(sd["widths"]) == tuple(m.widths)
    mic = torch.randn(400, 400) + 10.0
    r = rg.region_map(mic, rg.WORK_APIX, model=m)
    assert r is not None

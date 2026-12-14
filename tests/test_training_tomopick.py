# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Smoke test of the pretrained tomogram picker's training code (training/tomopick/): a tiny synthetic store in
tomopick_data.py's layout (one case, two runs, bright spheres labelled apo-ferritin), `tomopick_train.py` for a few
steps on the CPU, and the network loaded and run by celeris.tomonet_multi. Seconds on a CPU; checks that the code runs
and the loss falls, not what the shipped network reaches (docs/training.md)."""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "training", "tomopick")


def _store(store: str, size=(32, 64, 64), n_runs: int = 2):
    """Spheres of apo-ferritin's diameter (12 voxels at 10 A) in noise, z-scored and float16 as the store keeps them."""
    case = os.path.join(store, "t_syn")
    os.makedirs(case)
    g = np.random.default_rng(0)
    zz, yy, xx = np.mgrid[:size[0], :size[1], :size[2]]
    runs = []
    for i in range(n_runs):
        v = g.normal(0, 1, size).astype(np.float32)
        c = np.c_[g.uniform(8, size[0] - 8, 10), g.uniform(8, size[1] - 8, 10), g.uniform(8, size[2] - 8, 10)]
        for z, y, x in c:
            v[(zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2 < 36] += 2.5
        v = np.clip((v - v.mean()) / v.std(), -5, 5)
        run = f"r{i}"
        np.save(os.path.join(case, f"{run}.raw.npy"), v.astype(np.float16))
        json.dump(dict(run=run, processings=["raw"], picks={"apo-ferritin": dict(zyx=np.round(c).tolist(), kind="gt")}),
                  open(os.path.join(case, run + ".json"), "w"))
        runs.append(run)
    spec = dict(apix=10.0, cases=[dict(case="t_syn", split="train", kind="simulated")])
    json.dump(dict(apix=10.0, cases={"t_syn": dict(split="train", family="t_syn", runs=runs)}),
              open(os.path.join(store, "index.json"), "w"))
    return spec


def test_tomopick_training_runs_and_loads(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    store = str(tmp_path / "store")
    spec = _store(store)
    spec_path = str(tmp_path / "spec.json")
    json.dump(spec, open(spec_path, "w"))
    out = str(tmp_path / "run")
    for p in (TRAIN, ROOT, os.path.join(ROOT, "scripts")):
        monkeypatch.syspath_prepend(p)
    import tomopick_train
    tomopick_train.main([store, "--spec", spec_path, "--out", out, "--steps", "60", "--batch", "2",
                         "--crop", "32,32,32", "--widths", "4,8,16", "--lr", "3e-3", "--every", "30", "--device", "cpu"])
    log = open(os.path.join(out, "train.log")).read()
    losses = [float(x) for x in re.findall(r"step \d+/60 loss ([0-9.]+)", log)]
    assert len(losses) >= 5, log
    assert losses[-1] < losses[0], losses
    rec = json.load(open(os.path.join(out, "train.json")))
    assert rec["volumes"] == ["t_syn/r0.raw", "t_syn/r1.raw"] and rec["info"]["steps"] == 60
    assert os.path.exists(os.path.join(out, "net_30.pt"))

    from celeris import tomonet_multi as tm
    net, info = tm.load(os.path.join(out, "net.pt"), "cpu")
    assert net.channels == tm.CHANNELS and net.widths == (4, 8, 16) and info["step"] == 60
    with torch.no_grad():
        y = net(torch.randn(1, 1, 16, 32, 32))
    assert y.shape == (1, len(tm.CHANNELS), 16, 32, 32) and bool(torch.isfinite(y).all())
    sys.modules.pop("tomopick_train", None)

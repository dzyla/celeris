# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Smoke test of the general micrograph denoiser's training code (training/denoise/denoise_bench.py): two tiny synthetic
even / odd caches, `pretrain` for a few steps on the CPU with the shipped recipe's switches (wiener, balanced halves),
`transfer --only-pretrained` on their held-out micrographs, and the file loaded by celeris.denoise. Seconds on a CPU;
checks that the code runs and the held-out loss falls, not what the shipped network reaches (docs/training.md)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "training", "denoise", "denoise_bench.py")


def _cache(path: str, seed: int, n: int = 4, size: int = 128, apix: float = 3.0):
    """Smooth random signal; even / odd halves = signal / 2 + independent white noise; full = their sum."""
    g = np.random.default_rng(seed)
    ky = np.fft.fftfreq(size)[:, None]
    kx = np.fft.rfftfreq(size)[None, :]
    env = np.exp(-(ky ** 2 + kx ** 2) / (2 * 0.04 ** 2))
    ev, od = [], []
    for _ in range(n):
        s = np.fft.irfft2(np.fft.rfft2(g.normal(0, 1, (size, size))) * env, s=(size, size))
        s *= 3.0 / s.std()
        ev.append(s / 2 + g.normal(0, 1, (size, size)))
        od.append(s / 2 + g.normal(0, 1, (size, size)))
    ev, od = np.array(ev, np.float16), np.array(od, np.float16)
    np.savez(path, even=ev, odd=od, full=(ev.astype(np.float32) + od).astype(np.float16),
             names=np.array([f"m{i}" for i in range(n)]), apix=np.float32(apix))


def _run(args):
    env = dict(os.environ, CELERIS_DEVICE="cpu", PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, SCRIPT] + args, capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_denoise_pretraining_runs_and_loads(tmp_path):
    a, b = str(tmp_path / "syn_a.npz"), str(tmp_path / "syn_b.npz")
    _cache(a, 0)
    _cache(b, 1)
    out = str(tmp_path / "denoise.pt")
    text = _run(["pretrain", a, b, "--out", out, "--test", "1", "--device", "cpu", "--set", "steps=120",
                 "wiener=true", "levels=2", "width=8", "patch=48", "batch=4", "warm=10", "val_every=20",
                 "--entries", "syn_a=EMPIAR-00000", "syn_b=EMPIAR-00001"])
    m = re.search(r"held-out strip loss: first ([0-9.]+), best ([0-9.]+)", text)
    assert m, text
    assert float(m.group(2)) < float(m.group(1)), text

    from celeris import denoise as dn
    net, info = dn.load_network(out, "cpu")
    assert info["trained_on"] == ["syn_a", "syn_b"] and info["general"] is True
    assert info["trained_on_entries"] == {"syn_a": "EMPIAR-00000", "syn_b": "EMPIAR-00001"}
    assert info["apix"] == dn.DEFAULT_APIX_2D and net.config()["inputs"] == 2
    d = torch.load(out, map_location="cpu", weights_only=True)
    assert all(v.dtype == torch.float16 for v in d["state"].values() if v.is_floating_point())

    row = json.loads(_run(["transfer", a, "--network", out, "--train", "3", "--test", "1", "--only-pretrained",
                           "--device", "cpu"]).strip().splitlines()[-1])
    assert np.isfinite(row["pretrained_db"])

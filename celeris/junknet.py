# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Junk network: which parts of a micrograph a person would mask before picking - ice crystals, ethane and other
contamination, aggregates, hole edges and the carbon film.

A small U-Net (JunkNet, 0.38M parameters, weights in junknet.pt next to this file) on the region map's input (regions.net_input: the
micrograph at ~8.5 A/px as fractional intensity and noise-normalised image), one output: P(junk) at ~17 A/px. It learned
from hand-drawn masks (MicrographCleaner's training set, Sanchez-Garcia et al. 2020), the curated particles of the
picking sets as places that are not junk, hand-outlined junk pasted on those micrographs, and drawn carbon edges
(training/regions/train_junk.py, docs/training.md). The region map (regions.py) learned from image statistics only; it
names the kind of region, this network decides what is junk (junkpicks.py).

    p = junk_prob(mic, apix)        # JunkMap: prob (h, w), apix_y, apix_x; about 1 ms on a GPU
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import gpu
from .regions import _Block, bin_micrograph, net_input

WEIGHTS = os.path.join(os.path.dirname(__file__), "junknet.pt")
PAD = 32                     # mirrored border (input px): without it the zero padding of the convolutions shows as a frame
CLAMP = 10.0                 # the input is cut here (a dead region or a broken micrograph is off any training range)


class JunkNet(nn.Module):
    """2-channel input at regions.WORK_APIX, logits (n_out) at 2x that: len(widths) levels, skip connections."""

    def __init__(self, widths=(16, 32, 64, 96), n_out=1):
        super().__init__()
        self.widths = w = tuple(widths)
        n = len(w)
        self.enc = nn.ModuleList([_Block(2 if i == 0 else w[i - 1], w[i]) for i in range(n)])
        self.dec = nn.ModuleList([_Block(w[i + 1] + w[i], w[i]) for i in range(n - 2, 0, -1)])
        self.head = nn.Conv2d(w[1], n_out, 1)

    def forward(self, x):
        skip = []
        for i, e in enumerate(self.enc):
            x = e(F.avg_pool2d(x, 2, ceil_mode=True) if i else x)
            skip.append(x)
        for k, d in enumerate(self.dec):
            q = skip[len(self.widths) - 2 - k]
            x = d(torch.cat([F.interpolate(x, size=q.shape[-2:], mode="bilinear", align_corners=False), q], 1))
        return self.head(x)


_models: dict = {}


def load_model(path: str | None = None, device=None) -> JunkNet:
    """The shipped network (or another weights file), cached per device, in eval mode."""
    path, device = path or WEIGHTS, gpu.here(device)
    key = (path, device)
    if key not in _models:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"The junk network file {os.path.basename(path)} is not in this installation (expected at {path}). "
                "Install Celeris again (pip install --force-reinstall --no-deps celeris, or the installer) to restore it; "
                "picking with region_filter off does not read it.")
        from .safeload import torch_load
        sd = torch_load(path, map_location="cpu")
        m = JunkNet(sd["widths"], sd["model"]["head.weight"].shape[0])
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd["model"].items()})
        _models[key] = m.to(device).eval()
    return _models[key]


@dataclass
class JunkMap:
    prob: torch.Tensor          # (h, w) P(junk)
    apix_y: float
    apix_x: float

    def index(self, xy_a: np.ndarray) -> tuple:
        """(rows, columns) of the map pixels that hold the positions (A)."""
        xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
        h, w = self.prob.shape
        return (np.clip((xy[:, 1] / self.apix_y).astype(int), 0, h - 1),
                np.clip((xy[:, 0] / self.apix_x).astype(int), 0, w - 1))


@torch.inference_mode()
def junk_prob(mic: torch.Tensor, apix: float, dark: bool = True, model: JunkNet | None = None) -> JunkMap:
    b, ay, ax = bin_micrograph(mic, apix)
    model = model or load_model(device=b.device)
    h, w = b.shape
    ph, pw = min(PAD, (h - 1) // 2 * 2), min(PAD, (w - 1) // 2 * 2)     # (a reflection is smaller than the image)
    x = F.pad(net_input(b, dark).clamp(-CLAMP, CLAMP), (pw, pw, ph, ph), mode="reflect")
    p = torch.sigmoid(model(x)[0, -1].float())
    p = p[ph // 2:p.shape[0] - ph // 2, pw // 2:p.shape[1] - pw // 2].clone()
    return JunkMap(p, ay * h / p.shape[0], ax * w / p.shape[1])

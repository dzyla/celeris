# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training: the detector network.

The class is the runtime's own (celeris.structor_nets.UNet3D), so a training checkpoint's state dict loads unchanged
into the network Celeris runs; `detector` adds only the training-time start of the two heat-map biases (-4: the
probabilities start near 0, as the focal loss expects).

Output channels per voxel:
  0      C-alpha heat map logit (CenterNet: 1 at the voxel nearest each C-alpha, Gaussian around it)
  1      nucleic-acid P heat map logit
  2:17   vectors in voxels from the voxel to: its C-alpha, N, C, the next C-alpha, the previous C-alpha (5 x 3)
  17:38  residue type logits (20 amino acids + other)
"""
from __future__ import annotations

import os
import sys

import torch

try:
    from celeris import structor_nets as sn
except ImportError:                                  # run from a checkout without an installed package
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from celeris import structor_nets as sn

N_AA = sn.N_AA
OUT = 2 + 15 + N_AA
UNet3D = sn.UNet3D


RES_MID, RES_SCALE = 5.0, 2.0       # the map's resolution enters as (res - RES_MID) / RES_SCALE


class ResUNet3D(UNet3D):
    """UNet3D that also takes the map's resolution (A): a per-sample scale and shift (FiLM, zero at the start: the plain
    network) of the stem output and of the last decoder tensor. The resolution is `self.res` (a float or a (batch,)
    tensor), set by the caller before each forward pass; None = no modulation. Training / evaluation only: not the
    runtime's class (the weight file packer refuses it)."""

    def __init__(self, widths=(16, 32, 64, 128), blocks=(1, 1, 2, 2), cond=True):
        super().__init__(widths, blocks)
        self.cond = bool(cond)
        self.res = None
        self.film_in = torch.nn.Linear(1, 2 * widths[0])
        self.film_out = torch.nn.Linear(1, 2 * widths[0])
        for f in (self.film_in, self.film_out):
            torch.nn.init.zeros_(f.weight)
            torch.nn.init.zeros_(f.bias)

    def _film(self, x, lin):
        if self.res is None:
            return x
        r = torch.as_tensor(self.res, dtype=x.dtype, device=x.device).reshape(-1, 1)
        r = ((r - RES_MID) / RES_SCALE).expand(x.shape[0], 1)
        g, b = lin(r).float().chunk(2, 1)
        return x * (1 + g[:, :, None, None, None].to(x.dtype)) + b[:, :, None, None, None].to(x.dtype)

    def features(self, x):
        x = self._film(self.stem(x), self.film_in)
        skips = []
        for i, enc in enumerate(self.enc):
            if i > 0:
                x = self.down[i - 1](x)
            x = enc(x)
            skips.append(x)
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = up(x)
            x = dec(torch.cat([x, skips[-2 - j]], 1))
        x = self._film(x, self.film_out)
        return torch.cat([self.geo(x), self.aa(x)], 1), x

    def config(self):
        return dict(widths=self.widths, blocks=self.blocks, cond=True)


def detector(widths=(16, 32, 64, 128), blocks=(1, 1, 2, 2), cond=False) -> UNet3D:
    """A new detector for training: UNet3D (cond: ResUNet3D, the resolution as an input) with the heat-map biases
    started at -4."""
    m = ResUNet3D(tuple(widths), tuple(blocks)) if cond else UNet3D(tuple(widths), tuple(blocks))
    with torch.no_grad():
        m.geo[-1].bias[:2].fill_(-4.0)
    return m


def n_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    for w in ((16, 32, 64, 128), (24, 48, 96, 192)):
        m = detector(w)
        print(w, f"{n_params(m) / 1e6:.2f} M params, {n_params(m) * 2 / 1e6:.1f} MB as bfloat16")
        print(m(torch.zeros(1, 1, 32, 32, 32)).shape)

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


def detector(widths=(16, 32, 64, 128), blocks=(1, 1, 2, 2)) -> UNet3D:
    """A new detector for training: UNet3D with the heat-map biases started at -4."""
    m = UNet3D(tuple(widths), tuple(blocks))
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

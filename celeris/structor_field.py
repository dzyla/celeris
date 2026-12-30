# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.


"""Experimental Structor backbone support map. Run python -m celeris.structor_field MAP CHECKPOINT OUT.mrc."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import affine_transform
from torch import nn

from . import maputil, structor_nets
from .safeload import torch_load
from .structor_nets import Block


class FieldNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, 24, 5, stride=2, padding=2), Block(24, 24))
        self.middle = nn.Sequential(nn.Conv3d(24, 48, 2, stride=2), Block(48, 48), Block(48, 48))
        self.deep = nn.Sequential(
            nn.Conv3d(48, 96, 2, stride=2), Block(96, 96), Block(96, 96), nn.ConvTranspose3d(96, 48, 2, stride=2)
        )
        self.up = nn.Sequential(Block(96, 48), nn.ConvTranspose3d(48, 24, 2, stride=2))
        self.out = nn.Sequential(Block(48, 24), nn.Conv3d(24, 7, 1))

    def forward(self, x):
        a = self.stem(x)
        b = self.middle(a)
        c = self.up(torch.cat([b, self.deep(b)], 1))
        return self.out(torch.cat([a, c], 1))


@torch.no_grad()
def predict(vol, model, device, *, batch_size=1, tangent=False):
    """Stride-two occupancy, optionally followed by raw zz, yy, xx, zy, zx, yx tensor entries."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    channels = 7 if tangent else 1
    out = np.empty((channels, *((n + 1) // 2 for n in vol.shape)), np.float32)
    starts = itertools.product(*(range(0, n, 32) for n in vol.shape))
    while batch := list(itertools.islice(starts, batch_size)):
        # Align to the input grid. Each 32-voxel block sees eight context voxels on each side.
        tiles = np.zeros((len(batch), 1, 48, 48, 48), np.float32)
        for tile, start in zip(tiles, batch, strict=True):
            source, dest = [], []
            for i, n in zip(start, vol.shape, strict=True):
                a, b = max(0, i - 8), min(n, i + 40)
                source.append(slice(a, b))
                dest.append(slice(a - i + 8, b - i + 8))
            tile[0][tuple(dest)] = vol[tuple(source)]
        pred = model(torch.from_numpy(tiles).to(device))[:, :channels, 4:20, 4:20, 4:20].float()
        if pred.shape[1] != channels:
            raise ValueError("Expected all seven backbone field channels")
        # A model can return a view of the input. Avoid modifying its output in place.
        pred = torch.cat((pred[:, :1].sigmoid(), pred[:, 1:]), dim=1).cpu().numpy()
        for block, start in zip(pred, batch, strict=True):
            region = out[(slice(None), *(slice(i // 2, i // 2 + 16) for i in start))]
            region[:] = block[tuple(slice(n) for n in region.shape)]
    return out


def occupancy(vol, model, device, *, batch_size=1):
    return predict(vol, model, device, batch_size=batch_size)[0]


def main(argv=None):
    from . import gpu

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("map")
    ap.add_argument("checkpoint")
    ap.add_argument("out", type=Path)
    ap.add_argument("--device")
    ap.add_argument("--batch-size", type=int, default=1, help="number of 48-voxel tiles per forward pass")
    args = ap.parse_args(argv)
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    if args.out.exists() or args.out.suffix.lower() not in (".map", ".mrc"):
        ap.error("supply a new .mrc or .map output file")
    dev = args.device or gpu.default()
    ck = torch_load(args.checkpoint, map_location="cpu")
    if ck.get("format") != 1:
        ap.error("unsupported field checkpoint")
    model = FieldNet()
    model.load_state_dict(ck["state"])
    vol, apix = maputil.read_mrc(args.map, cubic=True)
    if vol.ndim != 3 or not np.isfinite(apix) or apix <= 0 or not np.isfinite(vol).all():
        ap.error("expected a finite 3-D map with positive voxel size")
    origin = maputil.mrc_origin(args.map, apix)
    v, sp = structor_nets.prepare(vol, (apix,) * 3, dev)
    field = occupancy(v, model.to(dev).eval(), dev, batch_size=args.batch_size)
    # The detector grid is rounded independently along each axis. Restore the input sampling.
    data = affine_transform(field, np.diag(apix / (2 * sp)), output_shape=vol.shape, order=1, mode="nearest")
    maputil.write_mrc(str(args.out), data, apix, origin_a=origin)


if __name__ == "__main__":
    main()

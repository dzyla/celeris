# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Experimental local-context particle detector and architecture ablations.

This module does not change the production picker or its checkpoints. The compact variant has three pooling
stages, parallel dilated context, additive decoder skips and an optional center-offset head. All weights are
trained locally. PixelNorm normalizes channels at each spatial position, permitting ordinary halo tiling.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import picknet as pn


class PixelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return F.layer_norm(x.movedim(1, -1), (x.shape[1],), self.weight, self.bias, 1e-5).movedim(-1, 1)


def _norm(channels, kind):
    return PixelNorm(channels) if kind == "pixel" else nn.GroupNorm(8, channels)


class Residual(nn.Module):
    def __init__(self, i, o, norm="pixel"):
        super().__init__()
        self.a, self.b = nn.Conv2d(i, o, 3, padding=1), nn.Conv2d(o, o, 3, padding=1)
        self.na, self.nb = _norm(o, norm), _norm(o, norm)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x):
        y = F.silu(self.na(self.a(x)))
        return F.silu(self.nb(self.b(y)) + self.skip(x))


class PickNetV2(nn.Module):
    def __init__(self, compact=True, norm="pixel", offsets=False):
        super().__init__()
        if norm not in ("pixel", "group"):
            raise ValueError("normalization must be pixel or group")
        self.compact, self.norm_kind, self.has_offsets = compact, norm, offsets
        self.widths = (24, 40, 64, 96) if compact else (32, 48, 64, 96, 128)
        self.stride = 2 ** (len(self.widths) - 1)
        w = self.widths
        self.enc = nn.ModuleList([Residual(1 if i == 0 else w[i - 1], c, norm) for i, c in enumerate(w)])
        if compact:
            self.context = nn.ModuleList([nn.Conv2d(w[-1], w[-1], 3, padding=d, dilation=d) for d in (1, 2, 4)])
            self.context_norm = _norm(w[-1], norm)
            self.up = nn.ModuleList([nn.Conv2d(w[i + 1], w[i], 1) for i in reversed(range(len(w) - 1))])
            self.dec = nn.ModuleList([Residual(w[i], w[i], norm) for i in reversed(range(len(w) - 1))])
        else:
            self.dec = nn.ModuleList([Residual(w[i + 1] + w[i], w[i], norm) for i in reversed(range(len(w) - 1))])
        self.head = nn.Conv2d(w[0], 1, 1)
        nn.init.constant_(self.head.bias, -3.)
        if offsets:
            self.offset = nn.Conv2d(w[0], 2, 1)
            nn.init.zeros_(self.offset.weight)
            nn.init.zeros_(self.offset.bias)

    def forward(self, x, return_offsets=False):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        if self.compact:
            context = sum(layer(x) for layer in self.context) / math.sqrt(len(self.context))
            x = F.silu(self.context_norm(context) + x)
        for i, block in enumerate(self.dec):
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = self.up[i](x) + skip if self.compact else torch.cat([x, skip], 1)
            del skip
            x = block(x)
        score = self.head(x)[:, 0]
        if return_offsets:
            if not self.has_offsets:
                raise ValueError("this model has no offset head")
            return score, 8 * self.offset(x).tanh()
        return score


def center_map(shape, positions_a, wa, diameter_a):
    """Absolute working-pixel centers at supervised positive pixels, choosing the closest center on overlaps."""
    h, w = shape
    result = np.zeros((2, h, w), np.float32)
    best = np.full(shape, np.inf, np.float32)
    radius = max(1., pn.POS_FRAC * diameter_a / float(wa))
    R = int(math.ceil(radius))
    for x, y in pn.pk.xy_to_px(np.asarray(positions_a).reshape(-1, 2), wa):
        x0, x1 = max(0, int(round(x)) - R), min(w, int(round(x)) + R + 1)
        y0, y1 = max(0, int(round(y)) - R), min(h, int(round(y)) + R + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        # Match label_map's positive disk centered at the nearest pixel; retain the true subpixel target.
        support = (yy - round(y)) ** 2 + (xx - round(x)) ** 2 <= radius ** 2 + 1e-6
        distance = (yy - y) ** 2 + (xx - x) ** 2
        update = support & (distance < best[y0:y1, x0:x1])
        best[y0:y1, x0:x1][update] = distance[update]
        result[0, y0:y1, x0:x1][update] = x
        result[1, y0:y1, x0:x1][update] = y
    return torch.from_numpy(result)


def offset_targets(center_maps, geometry, crop, device):
    targets = []
    for i, y0, x0, size, grid, angle, scale, flipped in geometry:
        centers = center_maps[i][:, y0:y0 + size, x0:x0 + size].to(device=device, dtype=torch.float32)
        c = F.grid_sample(centers[None], grid, mode="nearest", align_corners=False)[0]
        position = ((grid[0].movedim(-1, 0) + 1) * size - 1) / 2
        position = position + position.new_tensor([x0, y0])[:, None, None]
        delta = c - position
        co, si = math.cos(angle), math.sin(angle)
        # Inverse crop rotation and scale: offsets are in output pixels, independent of input sampling.
        dx = (co * delta[0] + si * delta[1]) / scale
        dy = (-si * delta[0] + co * delta[1]) / scale
        target = torch.stack([dx, dy])
        if flipped:
            target = target.flip(-1)
            target[0].neg_()
        targets.append(target)
    return torch.stack(targets)


@torch.no_grad()
def infer(net, img, tiled=False, core=256, halo=128, smooth=1.):
    """Probability and optional offset maps. Tiling applies only to compact models with local normalization."""
    stride = getattr(net, "stride", pn.STRIDE)
    x, (h, w) = pn.pad_to(img[None, None].float(), stride)
    offset = getattr(net, "has_offsets", False)
    if tiled and (not getattr(net, "compact", False) or net.norm_kind != "pixel"):
        raise ValueError("tile equivalence is only supported for the compact pixel-normalized model")
    def forward(a):
        with torch.autocast(img.device.type, dtype=torch.float16, enabled=img.device.type == "cuda"):
            value = net(a, return_offsets=True) if offset else net(a)
        if offset:
            return value[0][0].float(), value[1][0].float()
        return value[0].float(), None
    if not tiled:
        logit, flow = forward(x)
    else:
        if core % stride or halo % stride or halo < 128:
            raise ValueError("tile core/halo must align with model stride and halo must be at least 128")
        H, W = x.shape[-2:]
        logit = img.new_empty((H, W), dtype=torch.float32)
        flow = img.new_empty((2, H, W), dtype=torch.float32) if offset else None
        for y in range(0, H, core):
            for z in range(0, W, core):
                y0, x0 = max(0, y - halo), max(0, z - halo)
                y1, x1 = min(H, y + core + halo), min(W, z + core + halo)
                lg, off = forward(x[..., y0:y1, x0:x1])
                dy, dx = min(core, H - y), min(core, W - z)
                logit[y:y + dy, z:z + dx] = lg[y - y0:y - y0 + dy, z - x0:z - x0 + dx]
                if offset:
                    flow[:, y:y + dy, z:z + dx] = off[:, y - y0:y - y0 + dy, z - x0:z - x0 + dx]
    logit = logit[:h, :w]
    if smooth:
        r = int(math.ceil(2.5 * smooth))
        g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=img.device).float() / smooth) ** 2)
        g /= g.sum()
        logit = F.conv2d(F.pad(logit[None, None], (r, r, 0, 0), mode="replicate"), g[None, None, None])[0]
        logit = F.conv2d(F.pad(logit[None], (0, 0, r, r), mode="replicate"), g[None, None, :, None])[0, 0]
    return logit.sigmoid(), None if flow is None else flow[:, :h, :w]

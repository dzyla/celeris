# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class averages turned one way: each class rotated in plane to match the largest class, whose long axis is put
horizontal (filaments: the helical axis along x; a polar filament keeps one direction, as the largest class's).

class_angles(images, pops) gives the angle (deg) to rotate each class by, in engine.rot_grid's convention (content
counter-clockwise, x = column, y = row); rotate(images, angles) applies it. A particle is shift_t(rot_psi(class)), so
a class written turned by a has psi - a for its particles (shifts unchanged): Class2D `orient` does both, the class
gallery's "one way" view only turns the pictures.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu
from .engine import rot_grid


def _circle(n: int) -> torch.Tensor:
    r = torch.arange(n, dtype=torch.float32) - n // 2
    return (r[:, None] ** 2 + r[None, :] ** 2 < (0.45 * n) ** 2).float()


def rotate(images, angles) -> np.ndarray:
    """Images (K, n, n) rotated about pixel n // 2 by angles (deg, rot_grid's convention), bilinear."""
    x = torch.as_tensor(np.asarray(images, np.float32))
    a = torch.as_tensor(np.asarray(angles, np.float32))
    n = x.shape[-1]
    out = F.grid_sample(x[:, None], rot_grid(a, n, n), mode="bilinear", padding_mode="border", align_corners=False)
    return out[:, 0].numpy()


def axis_angle(img, elongation: bool = False):
    """Direction (deg, from +x towards +y = rows, in [0, 180)) of an image's long axis: second moments of the density
    above the mean inside the particle circle; elongation: also the ratio of the moments along / across it."""
    a = np.asarray(img, np.float64)
    n = a.shape[-1]
    yy, xx = np.mgrid[:n, :n] - n // 2
    m = xx ** 2 + yy ** 2 < (0.45 * n) ** 2
    w = np.where(m, np.clip(a - a[m].mean(), 0, None), 0)
    cxx, cyy, cxy = (w * xx * xx).sum(), (w * yy * yy).sum(), (w * xx * yy).sum()
    d = float(np.degrees(0.5 * np.arctan2(2 * cxy, cxx - cyy)) % 180)
    if not elongation:
        return d
    tr, det = cxx + cyy, cxx * cyy - cxy * cxy
    disc = np.sqrt(max(tr * tr / 4 - det, 0.0))
    return d, float((tr / 2 + disc) / max(tr / 2 - disc, 1e-12))


ELONGATED = 1.3     # moments along / across the long axis above this: the class's own axis sets its angle


def class_angles(images, pops=None, step: float = 1.0, px: int = 64) -> np.ndarray:
    """Angle (deg) to rotate each class by so it matches the largest class (pops; else the first) turned with its
    long axis horizontal. An elongated class (a filament) is put on its own axis, and the cross-correlation with the
    reference only picks which way round (0 / 180: a polar filament's direction); any other class takes the best
    normalised cross-correlation over all in-plane rotations. On copies at most px wide."""
    imgs = np.asarray(images, np.float32)
    K, n = len(imgs), imgs.shape[-1]
    if K == 0:
        return np.zeros(0, np.float32)
    x = torch.as_tensor(imgs)
    if n > px:                                       # downsample (area) for the search: orientation, not detail
        x = gpu.adaptive_avg_pool(x[:, None], (px, px))[:, 0]
    m = x.shape[-1]
    circ = _circle(m)
    x = x - (x * circ).sum((1, 2), keepdim=True) / circ.sum()
    x = x * circ
    x = x / x.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None]
    ref_k = int(np.argmax(pops)) if pops is not None and len(pops) == K else 0
    a_ref = -axis_angle(imgs[ref_k])                 # rotating by -direction puts the axis on +x
    ref = F.grid_sample(x[ref_k][None, None], rot_grid(torch.tensor([a_ref]), m, m), mode="bilinear",
                        padding_mode="zeros", align_corners=False)[0, 0] * circ
    ref = ref / ref.norm().clamp_min(1e-12)
    ang = torch.arange(0.0, 360.0, step)
    best = torch.full((K,), -2.0)
    out = torch.zeros(K)
    for i in range(0, len(ang), 30):                 # (K, 30, m, m) at a time
        a = ang[i:i + 30]
        g = rot_grid(a, m, m)                        # (A, m, m, 2)
        r = F.grid_sample(x[:, None].expand(K, len(a), m, m).reshape(K * len(a), 1, m, m),
                          g.repeat(K, 1, 1, 1), mode="bilinear", padding_mode="zeros", align_corners=False)
        cc = (r.view(K, len(a), m, m) * ref).sum((2, 3))
        v, j = cc.max(1)
        take = v > best
        best = torch.where(take, v, best)
        out = torch.where(take, a[j], out)
    out[ref_k] = a_ref
    for k in range(K):
        if k == ref_k:
            continue
        d, e = axis_angle(imgs[k], elongation=True)
        if e < ELONGATED:
            continue
        c = torch.tensor([-d, 180.0 - d])            # its axis on +x, either way round
        r = F.grid_sample(x[k][None, None].expand(2, 1, m, m), rot_grid(c, m, m), mode="bilinear",
                          padding_mode="zeros", align_corners=False)[:, 0]
        out[k] = c[int((r * ref).sum((1, 2)).argmax())]
    return (((out.numpy() + 180.0) % 360.0) - 180.0).astype(np.float32)

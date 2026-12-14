# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reader of the retired deformation model (Manifold3D `model = "deform"`, retired for `model = "elastic"`,
elastic.py) and of the decoder format elastic exports: a decoder makes, from a latent point z, linear coefficients c(z)
and a displacement field u_z on an n_ctrl^3 grid of control points (trilinear between them) over the particle's cube,

    V_z(r) = sum_c ct_c(z) M_c(r + u_z(r)),    ct = (1, c(z)),

so the explorer, its browser payload and StatePathway read finished deform jobs and elastic jobs (a layer-free decoder:
u = W z, c = 0; elastic.to_flex) alike. Training a decoder (an auto-decoder with a neural displacement field) is gone;
new jobs use elastic (linear fields from registered group reconstructions, docs/elastic-motion.md).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FlexDecoder(nn.Module):
    """z (d) -> (c (K): a linear map + an MLP correction, u (3, n, n, n) control-point displacements in px)."""

    def __init__(self, d: int, K: int, n_ctrl: int = 8, hidden: int = 256, layers: int = 3, u_scale: float = 1.0):
        super().__init__()
        self.d, self.K, self.n_ctrl, self.hidden, self.layers = d, K, n_ctrl, hidden, layers
        self.u_scale = float(u_scale)           # px per unit of the displacement head (its learning rate)
        self.lin = nn.Linear(d, K)
        mods, k = [], d
        for _ in range(layers):
            mods += [nn.Linear(k, hidden), nn.SiLU()]
            k = hidden
        self.trunk = nn.Sequential(*mods)
        self.head_c = nn.Linear(k, K)
        self.head_u = nn.Linear(k, 3 * n_ctrl ** 3)
        for h in (self.head_c, self.head_u):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def forward(self, z: torch.Tensor):
        f = self.trunk(z)
        c = self.lin(z) + self.head_c(f)
        u = self.u_scale * self.head_u(f).view(*z.shape[:-1], 3, self.n_ctrl, self.n_ctrl, self.n_ctrl)
        return c, u

    def config(self) -> dict:
        return dict(d=self.d, K=self.K, n_ctrl=self.n_ctrl, hidden=self.hidden, layers=self.layers,
                    u_scale=self.u_scale)


def map_at(res: dict, z, b: int | None = None) -> torch.Tensor:
    """V_z on the working box (k, b, b, b) for latent points z (k, d) (or (d,): one map)."""
    dec, maps = res["decoder"], res["maps"]
    dev = maps.device
    z = torch.as_tensor(np.asarray(z), dtype=torch.float32, device=dev)
    one = z.dim() == 1
    z = z[None] if one else z
    bb = maps.shape[-1]
    L = res["L"]
    r = torch.arange(bb, device=dev, dtype=torch.float32) - bb // 2
    gz, gy, gx = torch.meshgrid(r, r, r, indexing="ij")
    pts = torch.stack([gx, gy, gz], -1).reshape(-1, 3)
    out = []
    with torch.no_grad():
        for k in range(len(z)):
            c, u = dec(z[k:k + 1])
            ct = torch.cat([torch.ones_like(c[:, :1]), c], 1)[0]
            v = torch.einsum("c,cxyz->xyz", ct, maps)
            q = pts
            if res.get("deform", True):
                gu = (pts / (L / 2)).view(1, -1, 1, 1, 3)
                du = F.grid_sample(u, gu, mode="bilinear", padding_mode="border", align_corners=True)[0, :, :, 0, 0].T
                q = pts + du
            g = (2 * (q + bb // 2) + 1) / bb - 1
            out.append(F.grid_sample(v[None, None], g.view(1, bb, bb, bb, 3), mode="bilinear", padding_mode="zeros",
                                     align_corners=False)[0, 0])
    v = torch.stack(out)
    return v[0] if one else v


def half_agreement(res1, z1, res2, z2, mask, n_max: int = 2000, seed: int = 0) -> dict:
    """The map change each half model predicts for the same particles (V_z minus those particles' mean V, in the
    mask), correlated between the two half models: pooled and per-particle median (as manifold.half_agreement); on
    n_max of the particles."""
    dev = res1["maps"].device
    n = len(z1)
    sel = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:n_max]
    mk = mask.to(dev).reshape(-1)
    keep = torch.nonzero(mk > 1e-3)[:, 0]
    wk = mk[keep]
    # two streamed passes (the maps of every particle at once took 26.8 GB at box 256 with 2,000 particles): the
    # particles' mean maps, then each particle's products about them
    bs = 16

    def batches():
        for i in range(0, len(sel), bs):
            j = sel[i:i + bs]
            yield (map_at(res1, z1[j].cpu()).reshape(len(j), -1)[:, keep] * wk,
                   map_at(res2, z2[j].cpu()).reshape(len(j), -1)[:, keep] * wk)
    m1 = torch.zeros(len(keep), device=dev)
    m2 = torch.zeros(len(keep), device=dev)
    for a, b in batches():
        m1 += a.sum(0)
        m2 += b.sum(0)
    m1 /= max(1, len(sel))
    m2 /= max(1, len(sel))
    n12, n11, n22 = [], [], []
    for a, b in batches():
        a = a - m1
        b = b - m2
        n12.append((a * b).sum(1))
        n11.append(a.pow(2).sum(1))
        n22.append(b.pow(2).sum(1))
        del a, b
    n12, n11, n22 = torch.cat(n12), torch.cat(n11), torch.cat(n22)
    pooled = float(n12.sum() / (torch.sqrt(n11.sum()) * torch.sqrt(n22.sum())).clamp_min(1e-30))
    per = (n12 / (torch.sqrt(n11) * torch.sqrt(n22)).clamp_min(1e-30)).cpu().numpy()
    return dict(agreement=round(pooled, 4), per_particle_median=round(float(np.median(per)), 4))

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Projection accuracy of abinitio.Volume (trilinear on the padded grid) at random orientations vs a direct DFT
(tests/projection_oracle.py), per frequency band, pad 1 / 2 / 4, gridding correction off / on: relative L2 error and
correlation per band. CPU, no data. PADS: a comma list (fractional pads: abinitio.grid_size).

    python scripts/projection_accuracy.py [BOX] [PADS]   (default 32 and 1,2,4; 48 takes ~2 min, ~10 GB)"""
import sys
sys.path.insert(0, "tests")
import numpy as np, torch
from celeris import abinitio as ab
from projection_oracle import forward
b = int(sys.argv[1]) if len(sys.argv) > 1 else 32
rng = np.random.default_rng(1)
z, y, x = np.mgrid[:b, :b, :b].astype(np.float64) - b // 2
v = np.zeros((b, b, b))
for _ in range(6):                                    # blobs
    c = rng.uniform(-0.2 * b, 0.2 * b, 3); s = rng.uniform(1.5, 3.0)
    v += np.exp(-0.5 * ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / s ** 2)
for _ in range(60):                                   # atoms: detail to Nyquist
    c = rng.uniform(-0.3 * b, 0.3 * b, 3)
    v += 0.6 * np.exp(-0.5 * ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / 0.6 ** 2)
v = torch.as_tensor(v)
q = torch.as_tensor(rng.normal(size=(24, 4))); q /= q.norm(dim=1, keepdim=True)
w_, x_, y_, z_ = q.T
A = torch.stack([torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_)], -1),
                 torch.stack([2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w_)], -1),
                 torch.stack([2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ * x_ + y_ * y_)], -1)], 1)
ky = torch.fft.fftfreq(b, dtype=torch.float64) * b; kx = torch.fft.rfftfreq(b, dtype=torch.float64) * b
KY, KX = torch.meshgrid(ky, kx, indexing="ij")
k = torch.stack([KX.flatten(), KY.flatten()], 1)
kr = torch.sqrt(KX ** 2 + KY ** 2).flatten() / (b / 2)         # fraction of Nyquist
exact = torch.cat([forward(v, A[i:i + 2], k) for i in range(0, len(A), 2)])
bands = [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.0)]
print(f"box {b}, 24 random orientations; relative L2 error of the projection per band (fraction of Nyquist):")
print("pad gc  " + "  ".join(f"{a:.2f}-{c:.2f}" for a, c in bands) + "   all<0.9")
pads = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 4]
for pad in pads:
    for gc in (False, True):
        V = ab.Volume(b, "cpu", pad=pad, grid_correct=gc); V.set_real(v.float())
        p = V.project(A.float()).reshape(len(A), -1).to(torch.complex128)
        e, cc = [], []
        for a, c in bands:
            m = (kr >= a) & (kr < c)
            e.append(float((p[:, m] - exact[:, m]).abs().norm() / exact[:, m].abs().norm()))
            cc.append(float((p[:, m] * exact[:, m].conj()).sum().real / (p[:, m].abs().norm() * exact[:, m].abs().norm())))
        m = kr < 0.9
        print(f"{pad:<4g}({V.G}) {int(gc)}   " + "  ".join(f"{100 * x:8.2f}%" for x in e) + f"   {100 * float((p[:, m] - exact[:, m]).abs().norm() / exact[:, m].abs().norm()):.2f}%   cc " + " ".join(f"{x:.4f}" for x in cc))

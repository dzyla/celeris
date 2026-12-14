# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Experimental matched-operator least-squares reconstruction at fixed poses.

Uses Volume's trilinear forward and adjoint without gridding pre/deapodization.
The prior is an explicit real-space L2 penalty; this is not RELION's gridding solver.
Kept separate from refinement defaults until real-data quality is established.
"""
import torch

from . import gpu
from .abinitio import Volume


class FourierSlices:
    def __init__(self, box, angles, ctf, pad=2, kmax=None, batch=64, ops=None):
        self.box, self.angles, self.ctf = box, angles, ctf
        self.dev, self.pad, self.batch = angles.device, pad, batch
        self.kmax = box / 2 - 1 if kmax is None else kmax
        self.ops = torch.eye(3, device=self.dev)[None] if ops is None else ops.to(self.dev)

    def forward(self, image):
        v = Volume(self.box, self.dev, pad=self.pad)
        v.set_real(image)
        band = v.kr <= self.kmax
        result = []
        for op in self.ops:
            row = []
            for i in range(0, len(self.angles), self.batch):
                a = self.angles[i:i + self.batch] @ op
                row.append(v.project(a) * self.ctf[i:i + self.batch] * band)
            result.append(torch.cat(row))
        return torch.stack(result)

    def adjoint(self, data):
        v = Volume(self.box, self.dev, pad=self.pad, ft=torch.empty(0, device=self.dev))
        for op, row in zip(self.ops, data):
            for i in range(0, len(self.angles), self.batch):
                x = row[i:i + self.batch] * self.ctf[i:i + self.batch]
                v.insert(x, torch.zeros_like(x.real), self.angles[i:i + self.batch] @ op, self.kmax)
        # Zero denominator + unit regularizer exposes the raw Fourier adjoint. The factor
        # pad^3/(2*box) matches set_real/real FFT normalization and the Hermitian
        # half-plane likelihood measure (kx=0 gets weight 1/2).
        v.solve(1.)
        v.free_acc()
        return v.real() * (self.pad ** 3 / (2 * self.box))

    def normal(self, image):
        """Stream P*P in batches without materializing all symmetry-expanded particle spectra."""
        src = Volume(self.box, self.dev, pad=self.pad)
        src.set_real(image)
        dst = Volume(self.box, self.dev, pad=self.pad, ft=torch.empty(0, device=self.dev))
        band = src.kr <= self.kmax
        for op in self.ops:
            for i in range(0, len(self.angles), self.batch):
                a = self.angles[i:i + self.batch] @ op
                c = self.ctf[i:i + self.batch]
                x = src.project(a) * c.square() * band
                dst.insert(x, torch.zeros_like(x.real), a, self.kmax)
        del src
        dst.solve(1.)
        dst.free_acc()
        return dst.real() * (self.pad ** 3 / (2 * self.box))


@torch.no_grad()
def solve(operator, data, ridge, iterations=5, initial=None, prior=None):
    """CG for (P*P + ridge I)x = P*data; an optional positive self-adjoint prior replaces ridge I.

    Returns map and normal-equation residual history. CG residual norms need not decrease monotonically.
    """
    if ridge <= 0 or not torch.isfinite(torch.tensor(ridge)):
        raise ValueError("ridge must be finite and positive")
    rhs = operator.adjoint(data)
    x = torch.zeros_like(rhs) if initial is None else initial.clone()

    def normal(v):
        return operator.normal(v) + (ridge * v if prior is None else prior(v))

    r = rhs - normal(x) if initial is not None else rhs.clone()
    p = r.clone()
    rr = r.square().sum(dtype=gpu.wide(r))
    history = [float(rr.sqrt())]
    for _ in range(iterations):
        if rr <= 1e-30:
            break
        ap = normal(p)
        curvature = (p * ap).sum(dtype=gpu.wide(r))
        if not torch.isfinite(curvature) or curvature <= 0:
            raise RuntimeError("CG normal operator is not finite positive definite")
        alpha = (rr / curvature).to(x.dtype)
        x.add_(p * alpha)
        r.sub_(ap * alpha)
        rr_new = r.square().sum(dtype=gpu.wide(r))
        history.append(float(rr_new.sqrt()))
        p = r + (rr_new / rr).to(x.dtype) * p
        rr = rr_new
    return x, history


def fsc_prior(box, fsc, scale):
    """Positive Fourier prior from half-map SSNR, in the real map's unpadded Fourier basis."""
    dev = fsc.device
    r = torch.fft.fftfreq(box, device=dev) * box
    x = torch.fft.rfftfreq(box, device=dev) * box
    shell = (r[:, None, None].square() + r[None, :, None].square() + x[None, None].square()).sqrt().round().long()
    f = fsc.clamp(1e-3, .999)
    penalty = scale * (1 - f) / f
    reg = penalty[shell.clamp_max(len(f) - 1)]

    def apply(v):
        return torch.fft.irfftn(torch.fft.rfftn(v) * reg, s=v.shape)

    return apply

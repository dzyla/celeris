# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Numerical primitives shared by density-map filters; cutoff policies belong to callers."""
from __future__ import annotations

import math

import torch


FILTER_VERSION = 2


def filter_volume(v: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Filter the last three axes, reusing the private FFT unless multiplication promotes its dtype."""
    axes = (-3, -2, -1)
    ft = torch.fft.rfftn(v, dim=axes)
    filtered = ft.mul_(weights) if weights.dtype == ft.real.dtype else ft * weights
    return torch.fft.irfftn(filtered, s=v.shape[-3:], dim=axes)


def cosine_weights(shape: tuple[int, ...], device: torch.device | str, apix: float, res_a: float) -> torch.Tensor:
    """Cosine roll-off from 0.9 to 1.1 times the cutoff, including rectangular helical boxes."""
    z, y, x = shape
    kz = torch.fft.fftfreq(z, device=device) / apix
    ky = kz if y == z else torch.fft.fftfreq(y, device=device) / apix
    kx = torch.fft.rfftfreq(x, device=device) / apix
    radius = (kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2).sqrt_()
    cutoff = 1.0 / res_a
    if radius.requires_grad:  # A trainable pixel size needs the sqrt output for backward.
        radius = radius.clone()
    ramp = radius.sub_(0.9 * cutoff).div_(0.2 * cutoff).clamp_(0, 1)
    return ramp.mul_(math.pi).cos_().add_(1).mul_(0.5)


def cosine_lowpass(v: torch.Tensor, apix: float, res_a: float) -> torch.Tensor:
    """Differentiable low-pass for a real volume or a batch of volumes."""
    return filter_volume(v, cosine_weights(v.shape[-3:], v.device, apix, res_a))


def rfft_radius(n: int, dev: torch.device | str) -> torch.Tensor:
    """Cycles per box. Keep rfftfreq rounding on the last axis, unlike maputil.kgrid3."""
    k = torch.fft.fftfreq(n, device=dev) * n
    kz = torch.fft.rfftfreq(n, device=dev) * n
    return (k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2).sqrt_()


def shell_weights(w: torch.Tensor, n: int) -> torch.Tensor:
    """Extend the last shell weight to the corners of a cubic half spectrum."""
    shells = rfft_radius(n, w.device).round_().clamp_max_(len(w) - 1)
    return w[shells.long()]


def finite_map(v: torch.Tensor) -> torch.Tensor:
    if not bool(torch.isfinite(v).all()):
        raise ValueError("map contains non-finite values")
    return v


def sharpening_gain(s2: torch.Tensor, b: float, weight: torch.Tensor) -> torch.Tensor:
    """weight * exp(-B s²/4), evaluating the exponential only on nonzero support.

    Reject invalid weights and supported overflow, rather than silently clipping gain or
    hiding corrupt inputs. Large exponents outside the low-pass support are harmless.
    """
    if not math.isfinite(float(b)):
        raise ValueError("B-factor must be finite")
    if not bool((torch.isfinite(weight) & (weight >= 0)).all()):
        raise ValueError("filter weights must be finite and nonnegative")
    if b == 0:
        return weight
    supported = weight > 0
    # Combining in log space also handles a tiny taper compensating large B gain.
    log_weight = torch.log(torch.where(supported, weight, 1.0))
    exponent = torch.where(supported, -float(b) * s2 / 4 + log_weight, 0.0)
    gain = torch.where(supported, torch.exp(exponent), 0.0)
    if not bool(torch.isfinite(gain).all()):
        raise ValueError("sharpening gain overflows inside the passband; reduce |B| or use a coarser low-pass")
    return gain

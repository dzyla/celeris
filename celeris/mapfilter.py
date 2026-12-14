# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Numerical primitives shared by density-map filters; cutoff policies belong to callers."""
from __future__ import annotations

import math

import torch


FILTER_VERSION = 2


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

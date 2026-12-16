# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Optional Fourier shell reduction for contiguous FP32 accumulators."""
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from . import gpu


@gluon.jit
def _shells(acc: gl.tensor, sums: gl.tensor, grid: gl.constexpr, pad: gl.constexpr) -> None:
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [8], [0])
    h: gl.constexpr = grid // 2
    i = gl.program_id(0) * 256 + gl.arange(0, 256, layout=layout)
    live = i < h * (h + 1) * (h + 1)
    x = i % h
    y = i // h % (h + 1)
    z = i // (h * (h + 1))
    radius = gl.sqrt_rn((x*x + y*y + z*z).to(gl.float32)) / pad
    # Match roundeven at half-integral radii.
    shell = gl.inline_asm_elementwise(
        "cvt.rni.s32.f32 $0, $1;", constraints="=r,f", args=[radius],
        dtype=gl.int32, is_pure=True, pack=1,
    )

    # The origin and Nyquist planes are their own mirrors.
    my = (y > 0) & (y < h)
    mz = (z > 0) & (z < h)
    a = ((h - z).to(gl.int64) * grid + h - y) * h + x
    b = a + 2*z*grid*h
    dy = 2*y*h
    value = gl.load(acc + 3*a + 2, live, 0.).to(gl.float64)
    value += gl.load(acc + 3*(a + dy) + 2, live & my, 0.).to(gl.float64)
    value += gl.load(acc + 3*b + 2, live & mz, 0.).to(gl.float64)
    value += gl.load(acc + 3*(b + dy) + 2, live & mz & my, 0.).to(gl.float64)
    value = gl.where(x > 0, value + value, value)
    count = (1 + my.to(gl.int32)) * (1 + mz.to(gl.int32)) * (1 + (x > 0).to(gl.int32))

    # Spread neighboring lanes over 64 stripes per shell to reduce atomic contention.
    pos = shell * 128 + i % 64
    gl.atomic_add(sums + pos, value, mask=live, sem="relaxed", scope="gpu")
    gl.atomic_add(sums + pos + 64, count.to(gl.float64), mask=live, sem="relaxed", scope="gpu")


def shell_totals(acc: torch.Tensor, grid: int, pad: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-shell sums and multiplicities in FP64."""
    sums = torch.zeros((n, 2, 64), device=acc.device, dtype=torch.float64)
    h = grid // 2
    blocks = (h * (h + 1)**2 + 255) // 256
    gpu.launch(_shells, (blocks,), acc.device)(acc, sums, grid, pad, num_warps=8, enable_fp_fusion=False)
    return sums.sum(-1).unbind(1)

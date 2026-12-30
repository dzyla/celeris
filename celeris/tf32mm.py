# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A float32 matrix product on TF32 tensor cores with its precision fixed per call: a Triton kernel (tl.dot with
input_precision "tf32", float32 accumulation and output). PyTorch's TF32 is a process-wide switch
(torch.backends.cuda.matmul.allow_tf32): turned on around one product, it changes every other thread's float32
products launched meanwhile (another GPU's worker, another job inline in the process). This kernel touches no switch,
so the global searches' candidate lists (abinitio.global_search's cross terms, fastsearch's screen) are computed in
TF32 while every other product stays float32 (the switch stays off: celeris/__init__.py).

mm(a, b) for a (M, K), b (K, N) float32 on one CUDA device, any strides. Where the kernel cannot run (no Triton, not
NVIDIA compute capability 8.0 or newer - TF32 tensor cores -, CELERIS_TF32_KERNEL=0, or it failed once) the product
is float32 (torch.mm, the switch untouched): slower, more precise, never a different switch for anyone else."""
from __future__ import annotations

import os

import torch

from . import gpu

_STATE = {"ok": None, "why": ""}
_K = {}
_ARCH: dict = {}
_BAD: set = set()               # devices where a launch failed (not out of memory): float32 products there
LAUNCHES: dict = {}             # device index -> kernel launches that ran (tests check the kernel ran)


def _build():
    if _K:
        return
    import triton
    import triton.language as tl

    @triton.jit
    def _to_tf32(x, RN: tl.constexpr):
        # NaN -> the quiet NaN (its payload can sit in the 13 bits TF32 drops: truncated or rounded it became an
        # infinity or a finite number), infinities kept; finite values rounded to the nearest TF32 value (RN, as
        # cuBLAS does; the tensor cores' own conversion truncates: twice the error). A finite value within half a TF32
        # step of float32's largest (rounding carried into the exponent) becomes the largest finite TF32 value, never
        # an infinity (an infinite cross term minus an infinite power is NaN)
        u = x.to(tl.uint32, bitcast=True)
        mag = u & 0x7FFFFFFF
        r = ((u + 0x1000) & 0xFFFFE000) if RN else u
        r = tl.where((mag < 0x7F800000) & ((r & 0x7F800000) == 0x7F800000), (u & 0x80000000) | 0x7F7FE000, r)
        r = tl.where(mag == 0x7F800000, u, r)
        r = tl.where(mag > 0x7F800000, (u & 0x80000000) | 0x7FC00000, r)
        return r.to(tl.float32, bitcast=True)

    @triton.jit
    def _mm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr, RN: tl.constexpr):
        pid = tl.program_id(0)
        npm = tl.cdiv(M, BM)
        npn = tl.cdiv(N, BN)
        # grouped ordering: GROUP row blocks share their column blocks while those are in the L2 cache
        width = GROUP * npn
        g = pid // width
        first = g * GROUP
        gs = tl.minimum(npm - first, GROUP)
        pm = first + (pid % width) % gs
        pn = (pid % width) // gs
        rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
        rn = (pn * BN + tl.arange(0, BN)).to(tl.int64)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = (k0 + rk).to(tl.int64)
            a = tl.load(a_ptr + rm[:, None] * sam + kk[None, :] * sak,
                        mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
            b = tl.load(b_ptr + kk[:, None] * sbk + rn[None, :] * sbn,
                        mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)
            a = _to_tf32(a, RN)
            b = _to_tf32(b, RN)
            acc = tl.dot(a, b, acc, input_precision="tf32")
        tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

    _K["mm"] = _mm_kernel


def enabled(t: torch.Tensor) -> bool:
    """Whether the kernel may run on t's device: CUDA (not ROCm), compute capability >= 8.0, Triton working."""
    if os.environ.get("CELERIS_TF32_KERNEL", "1") == "0" or not t.is_cuda or gpu.is_rocm():
        return False
    i = t.device.index
    if i in _BAD:
        return False
    if i not in _ARCH:
        a = gpu.nvidia_arch(t.device)
        _ARCH[i] = bool(a) and tuple(a[1]) >= (8, 0)
    if not _ARCH[i]:
        return False
    if _STATE["ok"] is None:
        try:
            _build()
            _STATE["ok"] = True
        except Exception as e:  # noqa: BLE001 - no Triton, or a broken install: float32 products
            _STATE["ok"], _STATE["why"] = False, f"{type(e).__name__}: {e}"
            if not isinstance(e, ImportError):
                gpu.kernel_fallback("TF32 matrix product (tf32mm.py)", e)
    return bool(_STATE["ok"])


# tiles: (BM, BN, BK, warps, stages) for M > 256 and for M <= 256 (a search's chunk of few particles). Timed against
# cuBLAS TF32 on an RTX PRO 4000 / RTX PRO 6000 Blackwell (M 8192 / 1024 / 2048, K 3400-3900, N 8192): 11.4 vs 10.9,
# 1.62 vs 1.58, 3.79 vs 3.56 ms / 4.38 vs 4.32, 0.69 vs 0.56, 1.31 vs 1.25 ms; float32 2.0-2.1x those. M 117: 0.064 vs
# 0.045 ms. Errors against float64 equal to cuBLAS TF32's (2.6-3.3e-4 of the largest value) with ROUND.
BIG, SMALL = (128, 256, 32, 8, 3), (128, 64, 32, 4, 4)
GROUP = 8
ROUND = os.environ.get("CELERIS_TF32_ROUND", "1") != "0"


def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b on TF32 tensor cores (float32 in and out, float32 accumulation), a (M, K), b (K, N) on one CUDA device;
    float32 (torch.mm) where the kernel cannot run."""
    if not (a.dtype == b.dtype == torch.float32) or not enabled(a):
        return torch.mm(a, b)
    a, b = a.resolve_neg(), b.resolve_neg()        # (a lazily negated view: the kernel reads raw memory)
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    if M == 0 or N == 0:
        return c
    if K == 0:
        return c.zero_()
    import triton
    bm, bn, bk, warps, stages = BIG if M > 256 else SMALL
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    try:
        gpu.launch(_K["mm"], grid, a.device)(a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                                             c.stride(0), c.stride(1), BM=bm, BN=bn, BK=bk, GROUP=GROUP, RN=ROUND,
                                             num_warps=warps, num_stages=stages)
    except Exception as e:  # noqa: BLE001
        c = None
        if gpu.is_oom(e):           # out of memory: the caller's own fallback (global_search's), the kernel stays on
            raise
        _BAD.add(a.device.index)    # another failure: float32 products on this GPU from now on, said once
        _STATE["why"] = f"{type(e).__name__}: {e}"
        gpu.kernel_fallback(f"TF32 matrix product (tf32mm.py) on GPU {a.device.index}", e)
    if c is None:                   # (outside the handler: its traceback held the failed launch's output)
        return torch.mm(a, b)
    LAUNCHES[a.device.index] = LAUNCHES.get(a.device.index, 0) + 1
    return c

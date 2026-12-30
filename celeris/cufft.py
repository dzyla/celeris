# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Batched 2D real FFTs through cuFFT's own 2D plans (ctypes on the libcufft PyTorch loaded), for the template
search's whole-micrograph correlations (tm2d_search: search_planes, search_full).

torch.fft.irfft2 runs a C2C transform along y, then a 1D C2R along x on a copy (cuFFT's C2R overwrites its input): on
template matching's (13, 1764, 883) batches (RTX 4500 Ada) that is the y pass 1.0 ms, a device-to-device copy 0.84,
the C2R's pre-processing 0.86 and its half-length FFT 0.81 ms per batch. A 2D C2R plan transforms our scratch
spectrum in place of that (its input is a buffer the caller overwrites anyway) with no copy, into a preallocated
output; the 2D R2C does the same for zero-padded projections (no padding copies). Workspaces are torch tensors (the
caching allocator, under cap_memory), allocated per call on the current stream.

c2r / r2c fall back to torch.fft (same values to float32 rounding) on the CPU, ROCm, XPU, MPS, without a loadable
libcufft, with CELERIS_TM_CUFFT=0, or when the first transform on a device does not match torch's (checked once)."""
from __future__ import annotations

import ctypes
import os
import threading

import torch

from . import gpu

CUFFT_R2C, CUFFT_C2R = 0x2A, 0x2C
_LIB = None                  # ctypes library, False: unavailable
_PLANS: dict = {}            # (device index, kind, batch, Ny, Nx) -> (handle, work bytes)
_ORDER: list = []            # plan keys, least recently used first
_MAX_PLANS = 12
_OK: dict = {}               # device index -> the self-check passed
_LOCK = threading.Lock()


def _find_lib():
    global _LIB
    if _LIB is not None:
        return _LIB or None
    _LIB = False
    if os.environ.get("CELERIS_TM_CUFFT", "1") == "0" or not gpu.available() or gpu.kind() != "cuda" or torch.version.hip \
            or not torch.version.cuda or os.name == "nt":
        return None
    try:                                              # make torch load its cuFFT first, then use that very library
        torch.fft.rfft(torch.zeros(8, device="cuda"))
    except Exception:                                 # noqa: BLE001
        return None
    paths = []
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                p = line.split()[-1] if line.strip() else ""
                if "libcufft.so" in os.path.basename(p) and p not in paths:
                    paths.append(p)
    except OSError:
        pass
    for p in paths:
        try:
            lib = ctypes.CDLL(p)
            lib.cufftExecC2R                          # noqa: B018 - the symbol must exist
        except Exception:                             # noqa: BLE001
            continue
        lib.cufftCreate.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.cufftSetAutoAllocation.argtypes = [ctypes.c_int, ctypes.c_int]
        ll = ctypes.c_longlong
        lib.cufftMakePlanMany64.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ll), ctypes.c_void_p, ll, ll,
                                            ctypes.c_void_p, ll, ll, ctypes.c_int, ll, ctypes.POINTER(ctypes.c_size_t)]
        lib.cufftSetWorkArea.argtypes = [ctypes.c_int, ctypes.c_void_p]
        lib.cufftSetStream.argtypes = [ctypes.c_int, ctypes.c_void_p]
        lib.cufftExecC2R.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib.cufftExecR2C.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib.cufftDestroy.argtypes = [ctypes.c_int]
        _LIB = lib
        return lib
    return None


def _check(r: int, what: str):
    if r != 0:
        raise RuntimeError(f"cuFFT {what} failed (cufftResult {r})")


def _plan(lib, dev: torch.device, kind: int, n: int, Ny: int, Nx: int, inplace: bool = False):
    key = (dev.index, kind, n, Ny, Nx, inplace)
    if key in _PLANS:
        _ORDER.remove(key)
        _ORDER.append(key)
        return _PLANS[key]
    h = ctypes.c_int(0)
    _check(lib.cufftCreate(ctypes.byref(h)), "create")
    try:
        _check(lib.cufftSetAutoAllocation(h, 0), "set auto allocation")
        dims = (ctypes.c_longlong * 2)(Ny, Nx)
        ws = ctypes.c_size_t(0)
        Nh = Nx // 2 + 1
        if inplace:                                   # C2R over the spectrum's own buffer: rows of 2 Nh reals
            ie, oe = (ctypes.c_longlong * 2)(Ny, Nh), (ctypes.c_longlong * 2)(Ny, 2 * Nh)
            _check(lib.cufftMakePlanMany64(h, 2, dims, ie, 1, Ny * Nh, oe, 1, Ny * 2 * Nh, kind, n,
                                           ctypes.byref(ws)), "plan")
        else:
            idist, odist = (Ny * Nh, Ny * Nx) if kind == CUFFT_C2R else (Ny * Nx, Ny * Nh)
            _check(lib.cufftMakePlanMany64(h, 2, dims, None, 1, idist, None, 1, odist, kind, n, ctypes.byref(ws)),
                   "plan")
    except Exception:
        lib.cufftDestroy(h)
        raise
    _PLANS[key] = (h.value, int(ws.value))
    _ORDER.append(key)
    while len(_ORDER) > _MAX_PLANS:
        old = _ORDER.pop(0)
        lib.cufftDestroy(_PLANS.pop(old)[0])
    return _PLANS[key]


def _exec(lib, kind: int, x: torch.Tensor, out: torch.Tensor, Ny: int, Nx: int, inplace: bool = False):
    dev = x.device
    with gpu.use(dev), _LOCK:
        h, ws = _plan(lib, dev, kind, x.shape[0], Ny, Nx, inplace)
        work = torch.empty(max(ws, 1), dtype=torch.uint8, device=dev)
        _check(lib.cufftSetWorkArea(h, ctypes.c_void_p(work.data_ptr())), "set work area")
        _check(lib.cufftSetStream(h, ctypes.c_void_p(gpu.current_stream(dev).cuda_stream)), "set stream")
        fn = lib.cufftExecC2R if kind == CUFFT_C2R else lib.cufftExecR2C
        _check(fn(h, ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(out.data_ptr())), "exec")
        del work                                      # (stream-ordered: reused only by later work on this stream)


def _usable(x: torch.Tensor):
    if x.device.type != "cuda" or not x.is_contiguous() or x.dim() != 3:
        return None
    lib = _find_lib()
    if lib is None:
        return None
    ok = _OK.get(x.device.index)
    if ok is None:
        ok = _OK[x.device.index] = _self_check(lib, x.device)
    return lib if ok else None


def _self_check(lib, dev) -> bool:
    """One small transform each way against torch.fft on dev; False (torch from then on) on any difference."""
    try:
        r = gpu.randn((3, 36, 50), 0, device=dev)              # drawn on the host: the same numbers on any GPU
        F = torch.empty((3, 36, 26), dtype=torch.complex64, device=dev)
        _exec(lib, CUFFT_R2C, r, F, 36, 50)
        ok = torch.allclose(F, torch.fft.rfft2(r), rtol=1e-4, atol=1e-3)
        X = torch.fft.rfft2(r)
        want = torch.fft.irfft2(X, s=(36, 50), norm="forward")
        out = torch.empty((3, 36, 50), device=dev)
        _exec(lib, CUFFT_C2R, X.clone(), out, 36, 50)
        ok = ok and torch.allclose(out, want, rtol=1e-4, atol=1e-3)
        Y = X.clone()
        _exec(lib, CUFFT_C2R, Y, Y, 36, 50, inplace=True)
        ok = ok and torch.allclose(torch.view_as_real(Y).reshape(3, 36, 52)[..., :50], want, rtol=1e-4, atol=1e-3)
    except Exception as e:                            # noqa: BLE001
        gpu.kernel_fallback("cuFFT 2D plans (tm2d)", e)
        return False
    if not ok:
        gpu.kernel_fallback("cuFFT 2D plans (tm2d)", RuntimeError("results differ from torch.fft"))
    return bool(ok)


def available(t: torch.Tensor) -> bool:
    """c2r / c2r_inplace / r2c run cuFFT's 2D plans for tensors like t (else torch.fft)."""
    return _usable(t) is not None


def c2r(X: torch.Tensor, Ny: int, Nx: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """irfft2(X, s=(Ny, Nx), norm="forward") of X (n, Ny, Nx // 2 + 1) complex64 - unnormalised - into out (n, Ny, Nx)
    float32 (contiguous; allocated when None). X MAY BE OVERWRITTEN (cuFFT's C2R uses it as scratch)."""
    lib = _usable(X)
    if lib is not None and X.dtype == torch.complex64 and (out is None or out.is_contiguous()):
        if out is None:
            out = torch.empty((X.shape[0], Ny, Nx), device=X.device)
        try:
            _exec(lib, CUFFT_C2R, X, out, Ny, Nx)
            return out
        except Exception as e:                        # noqa: BLE001
            gpu.kernel_fallback("cuFFT 2D plans (tm2d)", e)
            _OK[X.device.index] = False
    r = torch.fft.irfft2(X, s=(Ny, Nx), norm="forward")
    if out is None:
        return r
    out.copy_(r)
    return out


def c2r_inplace(X: torch.Tensor, Ny: int, Nx: int) -> torch.Tensor:
    """irfft2(X, s=(Ny, Nx), norm="forward") computed in X's own memory: a float32 view (n, Ny, 2 (Nx // 2 + 1)) whose
    first Nx columns are the maps (the rest padding). X (contiguous complex64) is consumed."""
    n = X.shape[0]
    Nh = Nx // 2 + 1
    lib = _usable(X)
    if lib is not None and X.dtype == torch.complex64:
        try:
            _exec(lib, CUFFT_C2R, X, X, Ny, Nx, inplace=True)
            return torch.view_as_real(X).view(n, Ny, 2 * Nh)
        except Exception as e:                        # noqa: BLE001
            gpu.kernel_fallback("cuFFT 2D plans (tm2d)", e)
            _OK[X.device.index] = False
    if not X.is_contiguous():   # Intel XPU's rfft2 returns a transposed layout: copy it to the row-major one
        X = X.contiguous()
    v = torch.view_as_real(X).view(n, Ny, 2 * Nh)
    v[..., :Nx] = torch.fft.irfft2(X, s=(Ny, Nx), norm="forward")
    return v


def r2c(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """rfft2(x) of x (n, Ny, Nx) float32 (unnormalised) into out (n, Ny, Nx // 2 + 1) complex64 (allocated when
    None); x is left as it was."""
    n, Ny, Nx = x.shape
    lib = _usable(x)
    if lib is not None and x.dtype == torch.float32 and (out is None or out.is_contiguous()):
        if out is None:
            out = torch.empty((n, Ny, Nx // 2 + 1), dtype=torch.complex64, device=x.device)
        try:
            _exec(lib, CUFFT_R2C, x, out, Ny, Nx)
            return out
        except Exception as e:                        # noqa: BLE001
            gpu.kernel_fallback("cuFFT 2D plans (tm2d)", e)
            _OK[x.device.index] = False
    r = torch.fft.rfft2(x)
    if out is None:
        return r
    out.copy_(r)
    return out

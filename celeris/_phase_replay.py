# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reproduce PyTorch CPU normal draws in parallel on CPU or from MT19937 checkpoints on CUDA.

The CUDA program follows the AVX2 Box-Muller transform used for FP32
CPU tensors. A device must first match CPU draws including partial groups,
multiple twists and transitions between volumes. The CPU implementation
remains the reference on incompatible builds.
"""
from typing import Any, TYPE_CHECKING
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
import math
import operator
import os
from pathlib import Path
import sys
import threading

import numpy as np
import torch

from . import gpu

if TYPE_CHECKING:
    from cuda.bindings.driver import CUfunction

try:
    from ._mapstats import checkpoints, twist
except ImportError:
    checkpoints = twist = None

_COUNT = 8
_LOCK = threading.Lock()


def _supported(size: int) -> bool:
    return (size >= 128**3 and sys.byteorder == "little"
            and torch.get_default_dtype() == torch.float32 and torch.get_default_device().type == "cpu")


def _layout(state: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    # CPU generator stores seed, left/seeded, next, then 624 words in 64-bit slots.
    if state.numel() != 5056 or sys.byteorder != "little":
        raise ValueError("unknown CPU generator layout")
    header = state.numpy().view(np.uint32)
    return header, header[6:6 + 2 * 624:2]


def _after(state: torch.Tensor, size: int) -> torch.Tensor | None:
    """Predict the next CPU generator state for a contiguous float32 normal fill."""
    if size < 16:
        return None
    out = state.clone()
    header, words = _layout(out)
    left, seeded, index = map(int, header[2:5])
    if seeded != 1 or not 1 <= left <= 624 or (index != 625 - left and (index, left) != (0, 1)):
        return None
    # PyTorch redraws the last 16 values for an incomplete SIMD block.
    draws = size + (16 if size % 16 else 0)
    rounds, used = divmod(draws - left, 624)
    header[2], header[4] = 624 - used, used + 1
    words[:] = np.frombuffer(twist(words.tobytes(), rounds + 1), dtype=np.uint32)
    return out


def parallel_draws(shape: tuple[int, ...], count: int, generator: torch.Generator) -> list[torch.Tensor] | None:
    """Return None with generator untouched on unsupported builds or mismatched boundaries."""
    size = math.prod(shape)
    workers = min(torch.get_num_threads(), count, _COUNT)
    if twist is None or workers < 2 or not _supported(size):
        return None
    state = generator.get_state()
    # Probe the installed torch implementation before loading a predicted state.
    probe = generator.clone_state()
    torch.randn(1251, generator=probe)
    try:
        predicted = _after(state, 1251)
    except ValueError:
        return None
    if predicted is None or not torch.equal(predicted, probe.get_state()):
        return None

    def draw(start: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator(device="cpu").set_state(start)
        volume = torch.randn(shape, generator=g)
        return volume, g.get_state()

    futures, starts = [], []
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="phase") as pool:
        for i in range(count):
            if i:
                state = _after(state, size)
            starts.append(state)
            try:
                futures.append(pool.submit(draw, state))
            except RuntimeError:
                # A process/thread limit can prevent the pool from growing.
                return None
    results = [f.result() for f in futures]
    # Each draw must end exactly where the next one began. Otherwise
    # discard the batch and let the caller run the original serial loop.
    for (_, end), start in zip(results, starts[1:]):
        if not torch.equal(start, end):
            return None
    generator.set_state(results[-1][1])
    return [volume for volume, _ in results]


def _rounds(n: int) -> int:
    # Large volumes can amortize each checkpoint over more twists.
    # Keep shorter blocks for smaller grids to expose enough parallelism.
    if n >= 400**3:
        return 256
    return 128 if n >= 256**3 else 64


def eligible(shape: tuple[int, ...], seed: int, count: int, dev: torch.device | str) -> bool:
    n = math.prod(shape)
    return (seed == 0 and 0 < count <= _COUNT and checkpoints is not None
            and n <= 512**3 and _supported(n) and os.environ.get("CELERIS_PHASE_REPLAY", "1") != "0"
            and not torch.are_deterministic_algorithms_enabled() and gpu.sm80_or_newer(dev))


def _states(n: int, count: int, seed: int) -> torch.Tensor:
    state = torch.Generator(device="cpu").manual_seed(seed).get_state()
    _, words = _layout(state)
    raw = checkpoints(words.tobytes(), n, count, _rounds(n))
    return torch.frombuffer(raw, dtype=torch.int32).reshape(count, -1, 624)


def prepare(n: int) -> torch.Tensor:
    # A prefetch worker and the first consumer can race on a cache miss.
    with _LOCK:
        return _prepare(n)


@lru_cache(maxsize=1)
def _prepare(n: int) -> torch.Tensor:
    return _states(n, _COUNT, 0)


def _check(result: tuple) -> Any:
    code, *values = result
    if int(code):
        raise RuntimeError(str(code))
    return values[0] if values else None


def _compile(dev: torch.device | str) -> 'CUfunction | None':
    from cuda.bindings import driver, nvrtc

    # A device guard alone may leave the driver context uninitialised.
    torch.empty(1, device=dev)
    major, minor = gpu.nvidia_arch(dev)[1]
    source = Path(__file__).with_suffix(".cu").read_bytes()
    options = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--fmad=true"]
    program = _check(nvrtc.nvrtcCreateProgram(source, b"phase_replay.cu", 0, [], []))
    try:
        _check(nvrtc.nvrtcCompileProgram(program, len(options), options))
        blob = bytes(_check(nvrtc.nvrtcGetCUBINSize(program)))
        _check(nvrtc.nvrtcGetCUBIN(program, blob))
    finally:
        _check(nvrtc.nvrtcDestroyProgram(program))
    module = _check(driver.cuModuleLoadData(blob))
    return _check(driver.cuModuleGetFunction(module, b"replay"))


def _draw(kernel: 'CUfunction', states: torch.Tensor, shape: tuple[int, ...], dev: torch.device | str) -> torch.Tensor:
    from cuda.bindings import driver

    n = math.prod(shape)
    stride = 624 * _rounds(n)
    blocks = (n + stride - 1) // stride + int(n % 16 != 0)
    if (not 16 <= n <= 512**3 or states.shape != (blocks, 624)
            or states.dtype != torch.int32 or not states.is_contiguous()):
        raise ValueError("invalid phase replay layout")
    with gpu.use(dev):
        starts = states.to(dev, non_blocking=True)
        out = torch.empty(shape, device=dev, dtype=torch.float32)
        args = (starts.data_ptr(), out.data_ptr(), out.numel(), _rounds(n))
        types = (ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int)
        stream = gpu.driver_stream_address(dev)
        _check(driver.cuLaunchKernel(kernel, len(starts), 1, 1, 104, 1, 1, 0, stream, (args, types), 0))
    return out


@lru_cache(maxsize=None)
def _verified(index: int) -> 'CUfunction | None':
    dev = torch.device("cuda", index)
    try:
        with gpu.use(dev):
            kernel = _compile(dev)
        for n in (131072, 131073, 131080, 131087):
            g = torch.Generator(device="cpu").manual_seed(0)
            for states in _states(n, 2, 0):
                result = _draw(kernel, states, (n,), dev)
                reference = torch.randn(n, generator=g, device="cpu", dtype=torch.float32)
                if not torch.equal(result.cpu().view(torch.int32), reference.view(torch.int32)):
                    return None
        return kernel
    except (ImportError, OSError):
        return None
    except Exception as exc:
        gpu.kernel_fallback("phase replay", exc)
        return None


class Draws:
    """Indexable draws with no persistent device allocation."""

    def __init__(self, kernel: 'CUfunction', shape: tuple[int, ...], count: int, dev: torch.device | str) -> None:
        self.kernel, self.shape, self.dev = kernel, shape, dev
        self.states = prepare(math.prod(shape))[:count]

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, index: int) -> torch.Tensor:
        index = operator.index(index)
        states = self.states[index]
        try:
            return _draw(self.kernel, states, self.shape, self.dev)
        except gpu.OutOfMemoryError:
            raise
        except Exception as exc:
            from .abinitio import phase_noise
            gpu.kernel_fallback("phase replay", exc)
            return phase_noise(self.shape, 0, len(self))[index]


def draws(shape: tuple[int, ...], count: int, dev: torch.device | str) -> 'Draws | None':
    with gpu.use(dev):
        if gpu.stream_capturing():
            return None
        index = gpu._index(dev).index
        kernel = _verified(index)
        if kernel is not None:
            try:
                return Draws(kernel, shape, count, torch.device("cuda", index))
            except (ValueError, MemoryError):
                return None
    return None

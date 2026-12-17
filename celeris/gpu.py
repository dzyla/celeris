# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The GPU backend, so nothing else names CUDA: NVIDIA (CUDA) and AMD (ROCm: PyTorch's ROCm build answers to torch.cuda
and the device name "cuda", torch.version.hip set) are "cuda"; Intel (torch.xpu, same calls) is "xpu"; Apple Silicon
(torch.backends.mps) is "mps"; "cpu" without a GPU. CELERIS_DEVICE=cuda / xpu / mps / cpu chooses one."""
from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import functools
import os
import re
import sys
import threading

import torch
from . import pathmap


_CAPS = "/dev/nvidia-caps"                     # (the driver's MIG capabilities: absent, no nvidia-smi is asked)


def settle_slices():
    """On a machine with MIG slices a process has one, and PyTorch must be told which before CUDA starts. It counts devices
    from CUDA_VISIBLE_DEVICES or else the cards (3 for one slice on a MIG cluster node), then at CUDA's start asks for each, and every
    GPU call of the process fails ("device=1, num_gpus=1"). So with none or several named: the first slice this process
    may use, said once. CELERIS_MIG_PICKED tells scheduler.queue_gpus this choice is not the user's."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if (vis is not None and "," not in vis) or not os.path.exists(_CAPS):
        return
    from . import gpulock
    rows = gpulock.gpu_table()
    if not any(r.get("parent_uuid") for r in rows):
        return
    ids = [x.strip() for x in (vis or "").split(",") if x.strip()]
    first = ids[0] if ids else ""
    if first.isdigit():
        first = next((r["uuid"] for r in rows if r["index"] == int(first)), "")
    first = first or rows[0]["uuid"]
    os.environ["CUDA_VISIBLE_DEVICES"], os.environ["CELERIS_MIG_PICKED"] = first, "1"
    print(f"[gpu] MIG: a process can use one slice: this one uses {first} (CUDA_VISIBLE_DEVICES was {vis!r}); "
          f"run one job per slice", flush=True)


_HOST: list = []                # [why] while this process is a host (host_only): it never starts the GPU backend
_TOUCHED: list = []             # [kind] once _backend asked the driver (cuInit and on: held until the process ends)
_BACKEND_LOCK = threading.RLock()   # two threads asking at once (the model editor asks on a thread while it opens): one
                                    # at a time - settle_slices sets CUDA_VISIBLE_DEVICES before CUDA may start


def _env_kind() -> str:
    return (os.environ.get("CELERIS_DEVICE") or "").strip().lower()


@functools.cache
def _backend() -> str:
    env = _env_kind()
    with _BACKEND_LOCK:
        b = env or _find_backend()
    if b == "xpu":      # a machine with an NVIDIA driver too: Triton counts two active drivers and refuses to compile
        os.environ.setdefault("TRITON_DEFAULT_BACKEND", "intel")
    return b


# PyTorch's bundled MAGMA has no kernels for NVIDIA cards below compute capability 8.0 (Turing: RTX 2080 Ti, TITAN
# RTX, T4): a batched LU / inverse of 24 x 24 or larger raised "no kernel image" and then illegal memory accesses
# (torch 2.12 + cu130; HelicalScan's and ModeMaps' batched inverses failed on every such card). cuSOLVER runs them
# (same results to 2e-6; on a Blackwell card it was also 1.5 - 2x faster than the default, which is left unchanged
# there).
MAGMA_MIN_CC = (8, 0)


def _linalg_library():
    """On a machine with an NVIDIA card below MAGMA_MIN_CC, PyTorch's linear algebra goes through cuSOLVER. Runs when
    CUDA starts (torch.cuda._lazy_call), so choosing the backend starts nothing."""
    if getattr(torch.version, "hip", None):
        return
    try:
        caps = [tuple(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]
    except Exception:                                   # noqa: BLE001 - a card that cannot be asked changes nothing
        return
    if caps and min(caps) < MAGMA_MIN_CC:
        torch.backends.cuda.preferred_linalg_library("cusolver")


def _find_backend() -> str:
    settle_slices()
    _TOUCHED.append("cuda")
    if torch.cuda.is_available():
        lazy = getattr(torch.cuda, "_lazy_call", None)
        if lazy is not None:
            lazy(_linalg_library)
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        _TOUCHED.append("xpu")
        return "xpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def kind() -> str:
    """The device type every job uses: cuda (NVIDIA or AMD), xpu (Intel), mps (Apple Silicon) or cpu. "cpu" in a host
    process (host_only), without asking the driver."""
    return "cpu" if _HOST else _backend()


def host_only(on: bool = True, why: str = "the dashboard"):
    """This process serves (webapp.main) and must never start the GPU backend: on WSL2 even torch.cuda.is_available()
    (cuInit) keeps /dev/dxg open and a driver thread for the process's life, and a dashboard holding that for days
    slowed Windows' own GPU work. kind() is then "cpu" (whatever the process computes itself runs on the CPU),
    `_mod` gives nothing, and the machine's GPUs are read from nvidia-smi (gpulock.gpu_table) or, without it, by `probe`
    in a short-lived process. Work that wants a GPU goes to a process of its own (jobs, the model editor's worker).
    Never call gpu.* at import time: a module the dashboard imports would start the backend before main runs. on=False: the backend may be used again (the old /api 2D endpoints, which classify in this process)."""
    _HOST.clear()
    if on:
        _HOST.append(why)


def is_host() -> bool:
    return bool(_HOST)


def started() -> bool:
    """This process has started the GPU backend (the driver asked: cuInit, a context), which it keeps until it ends.
    Starts nothing itself."""
    if torch.cuda.is_initialized():
        return True
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and hasattr(xpu, "is_initialized") and xpu.is_initialized():
        return True
    return bool(_TOUCHED) and _backend.cache_info().currsize > 0 and _backend() != "cpu"


def cuda_works() -> bool:
    """Whether CUDA itself answers (torch.cuda.is_available()); starts CUDA, so only for a process that runs GPU work,
    such as `celeris doctor` explaining a forced CUDA device with an unusable driver."""
    return torch.cuda.is_available()


def cuda_cards() -> list[tuple[str, str]]:
    """(name, raw UUID without "GPU-") of every CUDA card this process sees, in torch's numbering."""
    out = []
    for i in range(torch.cuda.device_count()):
        d = torch.cuda.get_device_properties(i)
        out.append((d.name, str(getattr(d, "uuid", None) or "").removeprefix("GPU-")))
    return out


def cuda_install_probe() -> dict:
    """CUDA capabilities and UUIDs in visibility order, for the installer's test process."""
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    return dict(devices=[(d.name, (d.major, d.minor)) for d in devices],
                uuids=[str(getattr(d, "uuid", None) or "") for d in devices])


def available() -> bool:
    return kind() != "cpu"


def _tdev(dev) -> torch.device:
    """torch.device(dev), a bare int read as an index of this process's backend (kind()), the CPU without one. torch
    2.15 reads an int as the current accelerator's index and raises "Cannot access accelerator device when none is
    available" on a CPU build (or a host process's dashboard: gpu.mem_get_info(0)); torch < 2.15 read it as CUDA's
    (wrong on XPU / MPS)."""
    if isinstance(dev, torch.device):
        return dev
    if isinstance(dev, int) and not isinstance(dev, bool):
        k = kind()
        return torch.device("cpu") if k == "cpu" else torch.device("mps") if k == "mps" else torch.device(k, dev)
    return torch.device(dev)


def _mod(dev=None):
    """torch.cuda, torch.xpu or torch.mps for dev (default: the backend); None for the CPU, and for everything in a host
    process (host_only: its memory / device calls answer as for the CPU)."""
    if _HOST:
        return None
    t = _tdev(dev).type if dev is not None else kind()
    if t in ("cuda", "xpu"):
        return getattr(torch, t)
    if t == "mps" and hasattr(torch, "mps"):
        return torch.mps
    return None


def is_gpu(dev) -> bool:
    return _tdev(dev).type in ("cuda", "xpu", "mps")


def nanmedian(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Lower median over valid values, without CUDA nanmedian's unordered index selection."""
    if not x.is_cuda or not torch.are_deterministic_algorithms_enabled() or not x.size(dim):
        return torch.nanmedian(x, dim).values
    # NaNs sort last. For an all-NaN slice index zero also returns NaN.
    middle = ((~x.isnan()).sum(dim, keepdim=True).clamp_min_(1) - 1) // 2
    return x.sort(dim=dim, stable=True).values.gather(dim, middle).squeeze(dim)


def weighted_bins(index: torch.Tensor, weights: torch.Tensor, minlength: int = 0) -> torch.Tensor:
    """Weighted bincount with a fixed reduction order when deterministic algorithms are enabled."""
    if not index.is_cuda or not torch.are_deterministic_algorithms_enabled():
        return torch.bincount(index, weights=weights, minlength=minlength)
    size = max(minlength, int(index.max()) + 1) if index.numel() else minlength
    dtype = torch.float32 if weights.dtype == torch.float32 else torch.float64
    return weights.new_zeros(size, dtype=dtype).index_add_(0, index.long(), weights.to(dtype))


_ORDER_LOCK = threading.Lock()
_ORDER_MODES: list[int] = []


@contextlib.contextmanager
def repeatable(*, strict: bool = False) -> Iterator[None]:
    """Use fixed-order reductions for particle reconstruction. CELERIS_REPEATABLE=0 opts out.

    Model refinement remains opt-in (CELERIS_REPEATABLE=1) and warns for unsupported operations.
    The torch setting is process-wide. Keep the strongest active request, including the caller's
    setting, even when jobs overlap or exit out of order.
    """
    if os.environ.get("CELERIS_REPEATABLE", "1" if strict else "0") != "1":
        yield
        return
    mode = 2 if strict else 1  # torch deterministic debug modes: 0 default, 1 warn, 2 error
    with _ORDER_LOCK:
        if not _ORDER_MODES:
            _ORDER_MODES.append(torch.get_deterministic_debug_mode())
        _ORDER_MODES.append(mode)
        torch.set_deterministic_debug_mode(max(_ORDER_MODES))
    try:
        yield
    finally:
        with _ORDER_LOCK:
            _ORDER_MODES.remove(mode)
            torch.set_deterministic_debug_mode(_ORDER_MODES.pop() if len(_ORDER_MODES) == 1 else max(_ORDER_MODES))


# Unified memory can leave tens of GiB free while the GPU also drives the display. Bound a batch's estimated
# temporaries independently of mem_get_info / engine.gpu_free (also used for box size and padding). 128 MiB
# gives about 4M projected samples at 32 bytes each, the existing Volume.project chunk. This is a work estimate,
# not a time guarantee. Apply it AFTER any throughput-oriented minimum batch size, down to one item.
MPS_BATCH_BYTES = 128 * 2 ** 20


def is_mps(dev) -> bool:
    return dev is not None and _tdev(dev).type == "mps"


def limit_batch(dev, count: int, item_bytes: int) -> int:
    if not is_mps(dev):
        return count
    return min(count, max(1, MPS_BATCH_BYTES // max(1, item_bytes)))


def large_mps_volume(dev, n: int) -> bool:
    """Whole-map FSC and sharpening cannot split their FFTs into particle batches. Above 256 cubed even two
    float32 half maps exceed the batch budget, before the FFTs and the reductions into a few hundred shells."""
    return is_mps(dev) and 8 * n ** 3 > MPS_BATCH_BYTES


def finish_mps_batch(dev):
    """End the Metal command buffer here, while the batch can still be undone if macOS stopped it."""
    if is_mps(dev):
        synchronize(dev)


def is_mps_watchdog(e: BaseException, dev) -> bool:
    """macOS stopped a long command buffer. PyTorch's AcceleratorError is a RuntimeError and may surface
    at the next synchronisation. Only retry on the device that submitted the work."""
    if not is_mps(dev) or not isinstance(e, RuntimeError):
        return False
    msg = str(e)
    return "Impacting Interactivity" in msg or "kIOGPUCommandBufferCallbackErrorImpactingInteractivity" in msg


def _dtype_dev(dev) -> str:
    if isinstance(dev, torch.Tensor):
        return dev.device.type
    return _tdev(dev if dev is not None else default()).type


def wide(dev=None) -> torch.dtype:
    """The wide float type for sums / accumulators on dev (a device or a tensor): float64, but float32 on MPS, which has
    no float64 (any float64 tensor there raises TypeError). float32 shell sums of ~1e5 elements per shell keep ~1e-5
    relative error: enough for FSCs, regularisation and least-squares weights. Deliberate float64 solves (normal
    equations whose optima move in float32) go to the CPU on MPS instead (`exact`)."""
    return torch.float32 if _dtype_dev(dev) == "mps" else torch.float64


def wide_complex(dev=None) -> torch.dtype:
    """complex128, or complex64 on MPS (see `wide`)."""
    return torch.complex64 if _dtype_dev(dev) == "mps" else torch.complex128


def exact(t: torch.Tensor) -> torch.Tensor:
    """t in float64 for a precision-critical step (a small solve, an eigendecomposition): on its own device, but on the
    CPU when t is on MPS (no float64 there; also the linalg ops MPS lacks). Results go back with .to(device)."""
    if t.device.type == "mps":
        t = t.cpu()
    return t.to(torch.complex128) if t.is_complex() else t.double()


def gather_patches(x: torch.Tensor, *axes: torch.Tensor) -> torch.Tensor:
    """Gather square or cubic patches from batched, pre-wrapped or clamped axis vectors."""
    if not x.is_cuda or not x.is_contiguous() or x.numel() >= 2**31 or x.requires_grad:
        return x[axes]
    # Below four million pixels the extra launches cost more than the saved traffic on H200.
    if axes[0].size(0) * axes[-1].size(-1) ** x.ndim < 2**22:
        return x[axes]
    # Advanced indexing can materialize one dense int64 grid per axis on CUDA.
    # Combine the narrow axis vectors first, using one int32 offset per pixel.
    offsets = axes[0].int()
    for size, axis in zip(x.shape[1:], axes[1:], strict=True):
        offsets = torch.add(axis.int(), offsets, alpha=size)
    return x.view(-1).index_select(0, offsets.flatten()).view(offsets.shape)


SPREAD_MAX = 1024              # copies of each bin bin_add spreads over
SPREAD_CELLS = 1 << 25         # at most this many accumulator cells (spread copies x the rest of out's shape)


def bin_add(out: torch.Tensor, dim: int, index: torch.Tensor, src: torch.Tensor, force: bool = False) -> torch.Tensor:
    """out.index_add_(dim, index, src) - sums into few bins (Fourier shells, groups) - with the additions spread over
    up to SPREAD_MAX copies of each bin on a CUDA / ROCm GPU, then summed: float atomics on one address serialise.
    AMD Instinct MI100 (ROCm 7.1), 8.5 M values into the 129 shells of a 256^3 grid: index_add_ 621 ms, spread over
    1024 copies 0.4 ms (RTX 5090: 0.60 -> 0.06 ms); corrected_masked_fsc at 256^3 took 11.2 s there (5090 50 ms).
    The same sums in another order (float32: relative differences ~1e-5 per shell, as index_add_'s own atomics vary
    between runs). The CPU, MPS and XPU keep index_add_ (force: spread anywhere, for tests)."""
    dim = dim % out.dim()
    n, L = out.shape[dim], index.numel()
    rest = out.numel() // max(n, 1)
    k = min(SPREAD_MAX, L // max(8 * n, 1), SPREAD_CELLS // max(n * rest, 1))
    if (out.device.type != "cuda" and not force) or k < 2:
        return out.index_add_(dim, index, src)
    spread = index * k + torch.arange(L, device=index.device) % k
    shape = list(out.shape)
    shape[dim] = n * k
    tmp = torch.zeros(shape, dtype=out.dtype, device=out.device).index_add_(dim, spread, src)
    shape[dim:dim + 1] = [n, k]
    return out.add_(tmp.view(shape).sum(dim + 1))


SPLIT_K = 4096                # long_mm's chunk of the summed dimension


def long_mm(a: torch.Tensor, b: torch.Tensor, force: bool = False) -> torch.Tensor:
    """a (m, K) @ b (K, n) for a small product over a long K (normal equations of least-squares fits over every
    spectrum pixel: (24 x 60k) @ (60k x 25) in float64), on a CUDA / ROCm GPU as a batched product of K / SPLIT_K
    chunks summed after (split-K by hand). rocBLAS ran such a product as one 96 x 96 tile on one compute unit: on an
    AMD Instinct MI100 estimate_ctf of a 2048^2 micrograph took 6.1 s, 95 % of it in these products (RTX 5090:
    0.13 s). The same sums in another order. ROCm only: on an RTX 5090 (cuBLAS splits K itself; its float64 is slow)
    the batched form made estimate_ctf 0.12 -> 0.78 s. Elsewhere, or for a short K: a @ b (force: split anywhere)."""
    K = a.shape[-1]
    s_ = -(-K // SPLIT_K)
    if not (force or (a.device.type == "cuda" and is_rocm())) or s_ < 2 or a.dim() != 2 or b.dim() != 2:
        return a @ b
    pad = s_ * SPLIT_K - K
    if pad:
        a = torch.nn.functional.pad(a, (0, pad))
        b = torch.nn.functional.pad(b, (0, 0, 0, pad))
    return torch.bmm(a.reshape(a.shape[0], s_, SPLIT_K).transpose(0, 1), b.reshape(s_, SPLIT_K, b.shape[1])).sum(0)


def back(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """An `exact` result t back in like's dtype and on its device (cast first: MPS takes no float64 copy). A no-op where
    t already is (CUDA / CPU, like float64)."""
    return t.to(like.dtype).to(like.device)


def exact_device(dev) -> torch.device:
    """Where float64 work on dev's data runs (statistics accumulated for a fit, the fit's solve): dev, or the CPU for
    MPS (no float64 there; torch 2.15's MPS has solve / eigh / svd / lstsq in float32, not linalg.eig)."""
    d = _tdev(dev.device if isinstance(dev, torch.Tensor) else dev)
    return torch.device("cpu") if d.type == "mps" else d


MPS_QR_ROWS = 32768           # the most rows MPS's QR takes (torch 2.15, macOS 26: 65,536 rows stopped the process)


def qr(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """torch.linalg.qr(a) (reduced). On MPS with more than MPS_QR_ROWS rows on the CPU, the factors moved back: there
    MPS's QR stops the whole process with an MPSNDArray assertion (no exception to catch). The tall-skinny QRs here
    (voxels x a few components) take milliseconds on the CPU."""
    if a.device.type == "mps" and a.shape[-2] > MPS_QR_ROWS:
        q, r = torch.linalg.qr(a.cpu())
        return q.to(a.device), r.to(a.device)
    return torch.linalg.qr(a)


def adaptive_avg_pool(x: torch.Tensor, size) -> torch.Tensor:
    """F.adaptive_avg_pool2d / 3d (by size's length: an int or a 2-tuple is 2D, a 3-tuple 3D). MPS refuses sizes the
    input's do not divide ("input sizes must be divisible by output sizes") and has no 3D one at all (torch 2.15:
    aten::_adaptive_avg_pool3d not implemented): there on the CPU, the result moved back."""
    import torch.nn.functional as F
    nd = 3 if (not isinstance(size, int) and len(size) == 3) else 2
    f = F.adaptive_avg_pool3d if nd == 3 else F.adaptive_avg_pool2d
    if x.device.type == "mps":
        out = (size,) * nd if isinstance(size, int) else tuple(size)
        if nd == 3 or any(o is not None and s % o for s, o in zip(x.shape[-nd:], out)):
            return f(x.cpu(), size).to(x.device)
    return f(x, size)


def default() -> str:
    """The device of a job that does not choose one: "cuda", "xpu", "mps" or "cpu" (the current device). In a process
    that holds GPUs in the machine's ledger itself (held: a script's eval_gpu.held_gpu, the CLI, a Session) whose
    current device is not one of them, in a thread that did not choose its device itself (use / set_device): the first
    it holds ("cuda:2") - an inline job there takes no hold of its own."""
    k = kind()
    gl = sys.modules.get(__package__ + ".gpulock")
    if gl is None or k in ("cpu", "mps") or not any(h.fds for h in gl._process_holds) or chose_device():
        return k                                # (a thread that chose its device - use, set_device - keeps it)
    h = held()
    return k if not h or _current() in h else device(h[0])


def _current() -> int | None:
    """The backend's current device index (None without one)."""
    m = _mod()
    return m.current_device() if m is not None and hasattr(m, "current_device") else None


def device(i: int) -> str:
    if not available():
        return "cpu"
    if kind() == "mps":
        return "mps"
    return f"{kind()}:{i}"


def named(spec) -> list[int] | None:
    """The GPUs (nvidia-smi numbers) a gpus setting names, None when the queue chooses: "auto" / "" one free GPU, "all"
    every free one, "any:2" two free ones. ValueError for anything else."""
    sp = str(spec or "auto").replace(" ", "").lower()
    if sp in ("auto", "all", "") or re.fullmatch(r"any:\d+", sp):
        return None
    try:
        return sorted({int(x) for x in sp.replace(";", ",").split(",") if x})
    except ValueError:
        raise ValueError(f"gpus setting {spec!r}: GPU numbers (e.g. 0,2), auto, all or any:2") from None


def wanted(spec) -> int | None:
    """How many GPUs a gpus setting asks the queue for: 1 for "auto", n for "any:n", None for "all" (every free one) or
    for a list (named says which)."""
    sp = str(spec or "auto").replace(" ", "").lower()
    if sp.startswith("any:"):
        return max(1, int(sp[4:]))
    return 1 if sp in ("auto", "") else None


def one_device(spec) -> str:
    """The device of a job that uses one GPU, from its gpus setting: the default one when the queue chose, else the
    first GPU of the list (nvidia-smi numbers, translated by local; "0,3" crashed int())."""
    g = named(spec)
    return auto_device() if g is None else device(local(g[0]))


def held() -> list[int]:
    """This process's GPUs (its own indices) that it holds itself in the machine's GPU ledger - a script's
    eval_gpu.held_gpu, the CLI, a Session, an inline job (gpulock.process_hold); [] when it holds none (a queued job's
    process sees only its own GPUs anyway). Automatic device choices keep to them: an inline job in such a process
    takes no hold of its own (scheduler.own_hold)."""
    if not available():
        return []
    from . import gpulock
    return gpulock.held_local()


def usable() -> list[int]:
    """The GPUs (this process's indices) an automatic device choice may use: those it holds (held), else every one."""
    return held() or list(range(count()))


def auto_device() -> str:
    """The device of a job that left the choice to the queue: the current one, or the first GPU this process holds
    when it holds GPUs and the current one is not among them."""
    h = held()                                  # (unlike default(), whatever device this thread chose: an automatic
    if not h:                                   # job in a process holding GPUs runs on one of those - own_hold took
        return default()                        # no slot of its own)
    return kind() if _current() in h else device(h[0])


def job_devices(spec) -> list[str]:
    """The devices of a job that shares its movies / micrographs among GPUs, one worker each (pipeline.run,
    DeepPick; multigpu.map_devices): "auto" one, the default device - on a cluster node (which
    sees only what its scheduler gave the job: cluster.run_node sets CELERIS_CATALOG) every GPU it sees; "all" every
    GPU this process sees (the queue starts a job with only its own visible); "any:n" the first n of them; a list those
    (nvidia-smi numbers, translated by local). CELERIS_FAKE_DEVICES=n on the CPU: n workers there (tests of the work
    sharing, which gpu.count() = 1 cannot show). Several GPUs whose copies between them return wrong data: the first
    alone (one_gpu_if_broken)."""
    if not available():
        fake = int(os.environ.get("CELERIS_FAKE_DEVICES") or 1)
        sp = str(spec or "auto").replace(" ", "").lower()
        if fake <= 1 or sp in ("auto", ""):
            return [default()]
        k = wanted(sp)
        n = len(named(sp) or []) or (fake if k is None else min(k, fake))
        return [default()] * max(1, n)
    if kind() == "mps":
        return [default()]
    sp = str(spec or "auto").replace(" ", "").lower()
    n = count()
    h = held()
    if h and named(sp) is None:                 # holding GPUs: "auto", "all", "any:n" among those
        if sp in ("auto", ""):
            return [auto_device()]
        k = wanted(sp)
        return one_gpu_if_broken([device(i) for i in (h if k is None else h[:k])])
    if sp in ("auto", ""):
        cluster = os.environ.get("CELERIS_CATALOG")
        return one_gpu_if_broken([device(i) for i in range(n)]) if cluster and n > 1 else [default()]
    g = named(sp)
    if g is not None:
        return one_gpu_if_broken([device(local(x)) for x in g])
    k = wanted(sp)
    return one_gpu_if_broken([device(i) for i in range(n if k is None else min(k, n))])


def here(dev=None) -> str:
    """dev with its index ("cuda" -> "cuda:1" on a thread whose current device is 1): a key for caches of tensors on a
    device (a cache keyed "cuda" handed one GPU's tensors to another GPU's thread)."""
    d = _tdev(dev if dev is not None else default())
    return str(_index(d)) if is_gpu(d) else str(d)


def local(i: int) -> int:
    """A GPU's index in this process for its physical (nvidia-smi) number i: the queue may start a job with only its
    GPUs visible (CELERIS_GPU_MAP lists them), so GPU 2 can be this process's GPU 0."""
    m = (os.environ.get("CELERIS_GPU_MAP") or "").strip()
    if not m:
        return int(i)
    ids = [x.strip() for x in m.split(",") if x.strip()]
    if not all(x.isdigit() for x in ids):       # UUIDs (a MIG slice's, a card's)
        from . import gpulock
        ids = [x if x.isdigit() else gpulock.index_of_uuid(x) for x in ids]
    phys = [None if x is None else int(x) for x in ids]
    if int(i) not in phys:
        raise ValueError(f"GPU {i} is not among the GPUs this job was given ({m})")
    return phys.index(int(i))


def uuid(i: int) -> str | None:
    """This process's GPU i by its UUID (whatever CUDA_DEVICE_ORDER / CUDA_VISIBLE_DEVICES did to the numbering), None
    where the backend does not say. A MIG slice: its MIG- UUID (the backend reports its card's, which slices share).
    AMD (ROCm): GPU-<unique id>, the form of gpulock's table (amdgpu.py) and of ROCR / HIP_VISIBLE_DEVICES (torch
    reports the 16 hex characters' codes as a UUID: MI100 0x3e149e482e8af11d -> 33653134-3965-3438-...). Intel (XPU):
    Level Zero's UUID as xpu-smi and gpulock's table (intelgpu.py) spell it (torch has its bytes the other way round)."""
    try:
        u = getattr(_mod().get_device_properties(i), "uuid", None)
        if u and kind() == "cuda" and getattr(torch.version, "hip", None):
            from . import amdgpu
            return amdgpu.torch_uuid(u) or str(u)
        if u and kind() == "xpu":
            from . import intelgpu
            return intelgpu.torch_uuid(u) or str(u)
        if u and "MIG" in _mod().get_device_name(i):
            from . import gpulock
            return gpulock.slice_of(i, str(u)) or str(u)
    except (AttributeError, RuntimeError):
        return None
    return str(u) if u else None


def count() -> int:
    """GPUs of the backend; 1 (the CPU) when CELERIS_DEVICE=cpu asks for the CPU (slow: tests, machines without a
    supported GPU)."""
    if not available():
        env = (os.environ.get("CELERIS_DEVICE") or "").strip().lower()
        return 1 if env == "cpu" else 0
    if kind() == "mps":
        return 1
    m = _mod()
    return m.device_count() if m is not None and hasattr(m, "device_count") else 1


def name(i: int = 0) -> str:
    if not available():
        return "CPU"
    if kind() == "mps":
        try:
            import subprocess
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if out:
                return f"{out} (Apple MPS)"
        except Exception:
            pass
        return "Apple Silicon (MPS)"
    m = _mod()
    if m is not None and hasattr(m, "get_device_name"):
        return m.get_device_name(i)
    return "GPU"


def nvidia_arch(dev) -> tuple[str, tuple[int, int], list[str]] | None:
    """An NVIDIA device's (name, compute capability, the PyTorch build's architecture list); None for any other
    device (CPU, MPS, XPU, ROCm) or when the backend cannot say."""
    if str(dev).split(":")[0] != "cuda" or is_rocm():
        return None
    try:
        return (torch.cuda.get_device_name(dev), tuple(torch.cuda.get_device_capability(dev)),
                list(torch.cuda.get_arch_list()))
    except Exception:                       # noqa: BLE001
        return None


def uses_cuda(dev: torch.device | str) -> bool:
    """PyTorch exposes both NVIDIA and ROCm tensors through this backend."""
    return _tdev(dev).type == "cuda"


def reduction_min_rows(dev: torch.device | str) -> int:
    """Rows needed to keep a 512-thread reduction from splitting a row across blocks."""
    props = _mod(dev).get_device_properties(_index(dev))
    return 1 + props.multi_processor_count * (getattr(props, "max_threads_per_multi_processor", 2048) // 512)


def sm80_or_newer(dev: torch.device | str | None) -> bool:
    """Common dispatch threshold for Ampere and newer NVIDIA GPUs."""
    arch = nvidia_arch(dev)
    return arch is not None and arch[1] >= (8, 0)


def nvidia_devices() -> tuple[list[tuple[str, tuple[int, int]]], list[str]] | None:
    """Every NVIDIA GPU this process sees as (name, compute capability), and the PyTorch build's architecture list;
    None without NVIDIA CUDA (CPU, MPS, XPU, ROCm) or when the backend cannot say."""
    try:
        if is_rocm() or not torch.cuda.is_available():
            return None
        caps = [(torch.cuda.get_device_name(i), tuple(torch.cuda.get_device_capability(i)))
                for i in range(torch.cuda.device_count())]
        return caps, list(torch.cuda.get_arch_list())
    except Exception:                       # noqa: BLE001
        return None


def is_rocm() -> bool:
    """An AMD GPU through ROCm's PyTorch (which answers to torch.cuda and the device name "cuda")."""
    return bool(getattr(torch.version, "hip", None))


def warp_size(dev) -> int:
    """Lanes of a warp / wavefront on dev: 32 on NVIDIA, 64 on AMD's CDNA (MI100 - MI300), 32 or 64 on RDNA; 32 when
    the backend does not say."""
    m = _mod(dev) if is_gpu(dev) else None
    if m is not None and hasattr(m, "get_device_properties"):
        return int(getattr(m.get_device_properties(_index(dev)), "warp_size", 32) or 32)
    return 32


def rocfft_cache():
    """ROCm's FFT library compiles its kernels when a process first uses a size (MI100: 5.9 s for the first 256^3 rfftn,
    the RTX 5090's cuFFT 54 ms), and without a cache file every job compiles them again. A file under the user's cache
    folder (ROCFFT_RTC_CACHE_PATH, unless set) keeps them for later jobs. Before the first FFT; nothing elsewhere."""
    if not is_rocm() or os.environ.get("ROCFFT_RTC_CACHE_PATH"):
        return
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    d = os.path.join(base, "celeris")
    try:
        os.makedirs(d, exist_ok=True)
        os.environ["ROCFFT_RTC_CACHE_PATH"] = os.path.join(d, "rocfft_kernel_cache.db")
    except OSError:
        pass


rocfft_cache()


def vendor() -> str:
    if kind() == "xpu":
        return "Intel (XPU)"
    if kind() == "mps":
        return "Apple Silicon (MPS)"
    if kind() == "cuda":
        return "AMD (ROCm)" if is_rocm() else "NVIDIA (CUDA)"
    return "CPU"


PROBE_AGE_S = 60.0              # a host process's probe answer is kept this long (machines without nvidia-smi)
PROBE_TIMEOUT_S = 120.0
_PROBE: dict = {}
_PROBE_LOCK = threading.Lock()


def _probe_here() -> dict:
    """probe's answer from this process's own backend."""
    gpus = []
    if available():
        for i in range(count()):
            r = dict(index=i, name=None, uuid=None, total_gb=None, free_gb=None)
            try:
                r["name"] = name(i)
                r["uuid"] = uuid(i)
                free_b, total_b = mem_get_info(device(i))
                r["total_gb"], r["free_gb"] = round(total_b / (1 << 30), 2), round(free_b / (1 << 30), 2)
            except Exception:                    # noqa: BLE001 - what the backend could not say stays None
                pass
            gpus.append(r)
    return dict(kind=kind(), vendor=vendor(), gpus=gpus)


def probe(max_age: float = PROBE_AGE_S) -> dict:
    """The backend's GPUs as this machine's processes see them: {kind, vendor, gpus: [{index, name, uuid, total_gb,
    free_gb}]}. Here from this process's backend; in a host process (host_only) from a short-lived process of its own
    (`python -c ...probe_main`, torch's import: a few seconds; the GPU context goes with it), kept max_age s - only for
    machines nvidia-smi does not describe (AMD, Intel), the callers ask nvidia-smi first."""
    if not _HOST:
        return _probe_here()
    import json
    import subprocess
    import time
    with _PROBE_LOCK:                            # (one probe at a time: the others wait for its answer)
        hit = _PROBE.get("v")
        if hit is not None and time.monotonic() - hit[0] < max_age:
            return hit[1]
        env = dict(os.environ)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = os.pathsep.join([here] + [p for p in [env.get("PYTHONPATH")] if p])
        try:
            from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
            out = subprocess.run([sys.executable, "-c", "from celeris import gpu; gpu.probe_main()"], env=child_env(env),
                                 capture_output=True, text=True, timeout=PROBE_TIMEOUT_S,
                                 stdin=subprocess.DEVNULL).stdout
            v = json.loads(out.strip().splitlines()[-1])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as e:
            v = dict(kind="cpu", vendor="CPU", gpus=[], error=f"{type(e).__name__}: {e}")
        _PROBE["v"] = (time.monotonic(), v)
        return v


def probe_main():
    """probe's process: its answer as one JSON line."""
    from .oomguard import apply as _oom_apply
    _oom_apply()
    import json
    print(json.dumps(_probe_here()), flush=True)


def _smi_rows() -> list[dict]:
    try:
        from . import gpulock
        return gpulock.gpu_table()
    except Exception:                            # noqa: BLE001 - nvidia-smi missing or broken: none
        return []


def exclusive_gpus(table: list[dict] | None = None) -> set[int]:
    """The GPUs (nvidia-smi numbers, as the queue numbers them) in exclusive-process compute mode: CUDA lets one process
    at a time use such a card, so a second job there fails "CUDA-capable device(s) is/are busy or unavailable" (the
    GPU queues of many clusters). Read from nvidia-smi (gpulock.gpu_table, its compute_mode), without starting the
    backend; an empty set when it cannot tell."""
    rows = _smi_rows() if table is None else table
    return {int(r["index"]) for r in rows if r.get("exclusive")}


def machine_count(table: list[dict] | None = None) -> int:
    """count() of the GPUs this process may see, in a host process without starting the backend: nvidia-smi's (those
    CUDA_VISIBLE_DEVICES names), else `probe`'s; CELERIS_DEVICE=cpu 1 as count(). Elsewhere count()."""
    if not _HOST:
        return count()
    if _env_kind() == "cpu":
        return 1
    rows = _smi_rows() if table is None else table
    from . import gpulock
    rows = gpulock.own_rows(rows)               # (a worker environment's GPUs are another environment's: envs.py)
    if rows:
        vis = gpulock.visible_indices(rows)
        return len(vis) if vis is not None else len(rows)
    return len(probe()["gpus"])


def machine_kind(table: list[dict] | None = None) -> str:
    """kind() of the processes this one starts (jobs): in a host process "cuda" when nvidia-smi lists GPUs, else
    `probe`'s (CELERIS_DEVICE as given); elsewhere kind()."""
    if not _HOST:
        return kind()
    env = _env_kind()
    if env:
        return env
    rows = _smi_rows() if table is None else table
    from . import gpulock
    own = gpulock.own_rows(rows)
    if own:
        return "xpu" if any(r.get("vendor") == "intel" for r in own) else "cuda"
    return probe()["kind"]


def nvidia_ours() -> bool:
    """Whether nvidia-smi's cards are this installation's GPUs. False when its PyTorch says it cannot use them: an XPU
    build (version "+xpu", or CELERIS_DEVICE=xpu) or a ROCm build (torch.version.hip). On a computer that also has an
    NVIDIA card such an installation listed that card as its queue's GPU 0 - name, memory and ledger slot - while its
    jobs ran on the Intel or AMD one; its GPUs are then the backend's (probe), as on a computer without nvidia-smi. No
    GPU backend is started."""
    if _env_kind() == "xpu":
        return False
    return not ("+xpu" in str(getattr(torch, "__version__", "")) or getattr(torch.version, "hip", None))


def cuda_build() -> bool:
    """Whether this installation's PyTorch is an NVIDIA CUDA build (not ROCm, XPU or CPU-only): the amdgpu driver's
    cards are then not its GPUs, whatever nvidia-smi answers. No GPU backend is started."""
    return bool(getattr(torch.version, "cuda", None)) and not getattr(torch.version, "hip", None) and _env_kind() != "xpu"


def cpu_install() -> bool:
    """Whether this installation runs every job on the processor: CELERIS_DEVICE=cpu, or a PyTorch with no GPU backend
    built in (a CPU-only wheel: no CUDA, ROCm or XPU, no Apple MPS). The machine's GPUs are then not its GPUs: the
    dashboard shows no GPU meters and no GPU-sharing settings. No GPU backend is started."""
    env = _env_kind()
    if env:
        return env == "cpu"
    if cuda_build() or getattr(torch.version, "hip", None) or "+xpu" in str(getattr(torch, "__version__", "")):
        return False
    try:
        mps = getattr(torch.backends, "mps", None)
        if sys.platform == "darwin" and mps is not None and mps.is_built():
            return False
    except Exception:                            # noqa: BLE001 - cannot tell: not a CPU install
        return False
    return True


def intel_ours() -> bool:
    """Whether the machine's Intel GPUs are this installation's: CELERIS_DEVICE=xpu, or (unset) an XPU build of PyTorch.
    gpulock then lists them (intelgpu.py) where nvidia-smi and the amdgpu driver list nothing of its own. No GPU
    backend is started."""
    env = _env_kind()
    if env:
        return env == "xpu"
    return "+xpu" in str(getattr(torch, "__version__", "")) and not getattr(torch.version, "hip", None)


def present() -> bool:
    """A GPU of the backend this process could use, asking nvidia-smi first (the backend is not started for the
    question: a model-editing worker that only works on the CPU never holds a GPU context); else available()."""
    env = _env_kind()
    if env == "cpu":
        return False
    if _HOST:
        return machine_count() > 0
    if env in ("", "cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1") and _smi_rows():
        return True
    return available()


def _index(dev) -> torch.device:
    dev = _tdev(dev)
    if dev.index is not None or kind() == "mps":
        return dev
    m = _mod(dev)
    cur = m.current_device() if m is not None and hasattr(m, "current_device") else 0
    return torch.device(dev.type, cur)


def _read_int(path: str) -> int | None:
    try:
        with open(path, encoding="utf-8") as f:
            t = f.read().strip()
    except OSError:
        return None
    return int(t) if t.isdigit() else None


def _stat_values(path: str) -> dict:
    """The key -> integer lines of a cgroup memory.stat file ({} when unreadable)."""
    out = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                k, _, v = line.partition(" ")
                try:
                    out[k] = int(v)
                except ValueError:
                    pass
    except OSError:
        pass
    return out


FILE_KEEP_B = 1 << 30           # page cache a cgroup keeps for its working files (libraries, the file being read) and
                                # is not counted as free: at most this, or 1/32 of the limit when that is smaller


def cgroup_used(limit: int, usage: int | None, stat: dict, v1: bool = False) -> int:
    """Bytes of a cgroup's memory that the kernel cannot drop: its usage less the clean page cache on the file LRU lists
    (active + inactive file pages, less dirty / under writeback ones, less FILE_KEEP_B), never below its anonymous +
    shared memory (pinned host memory is shared memory). Page cache counts against memory.current until it is
    reclaimed under the limit: a tomography job that had read 84 GB of movies under a 46 GB limit held 5 GB resident
    and refused a 2.8 GB tomogram with 2.4 GB "available" when active file pages counted as used. v1: the total_*
    keys of memory.stat (this cgroup and its children)."""
    p = "total_" if v1 else ""
    g = lambda k: max(0, int(stat.get(p + k, 0)))
    clean = max(0, g("active_file") + g("inactive_file") - g("dirty" if v1 else "file_dirty")
                - g("writeback" if v1 else "file_writeback"))
    keep = min(FILE_KEEP_B, max(0, int(limit)) // 32)
    floor = g("rss" if v1 else "anon") + g("shmem")
    return max(floor, max(0, int(usage or 0)) - max(0, clean - keep))


def cgroup_memory(proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> tuple[int, int] | None:
    """(available, limit) bytes under the tightest memory limit of this process's cgroup and its ancestors (cgroup v2
    memory.max, v1 memory.limit_in_bytes), or None without a limit. available = limit - cgroup_used (the usage less
    the clean page cache, which the kernel reclaims before it kills). A job under systemd-run -p MemoryMax, Slurm /
    LSF / PBS cgroups or a container sees the machine's MemAvailable in /proc/meminfo: sizing a cache from it (Polish
    cache_gb -1 took a third of a 122 GB workstation inside a 28 GB service) gets the job killed by the out-of-memory
    killer."""
    try:
        with open(proc_cgroup, encoding="utf-8") as f:
            lines = [ln.rstrip("\n").split(":", 2) for ln in f if ln.strip()]
    except OSError:
        return None
    best = None

    def take(limit, usage, stat_path, v1):
        nonlocal best
        if limit is None or limit <= 0 or limit >= 1 << 60:
            return
        avail = max(0, limit - cgroup_used(limit, usage, _stat_values(stat_path), v1))
        if best is None or avail < best[0]:
            best = (avail, limit)

    for parts in lines:
        if len(parts) != 3:
            continue
        _, ctrl, path = parts
        rel = path.strip("/")
        if ctrl == "":                                       # cgroup v2 (unified)
            base = root
        elif "memory" in ctrl.split(","):                    # cgroup v1 memory controller
            base = os.path.join(root, "memory")
        else:
            continue
        segs = rel.split("/") if rel else []
        for i in range(len(segs), -1, -1):                   # this cgroup and every ancestor up to the root
            d = os.path.join(base, *segs[:i])
            if ctrl == "":
                take(_read_int(os.path.join(d, "memory.max")), _read_int(os.path.join(d, "memory.current")),
                     os.path.join(d, "memory.stat"), False)
            else:
                take(_read_int(os.path.join(d, "memory.limit_in_bytes")),
                     _read_int(os.path.join(d, "memory.usage_in_bytes")), os.path.join(d, "memory.stat"), True)
    return best


def requested_memory(env=None) -> int | None:
    """Bytes of host memory this process was given by its batch job's request, or None: CELERIS_HOST_GB (a cluster
    lane's job script exports its memory request, lanes.values; a script of one's own may set it), else Slurm's
    SLURM_MEM_PER_NODE or SLURM_MEM_PER_CPU x SLURM_CPUS_ON_NODE (MB). A batch system that enforces no memory cgroup
    (LSF without one: memory.limit_in_bytes unlimited under -M and rusage[mem]) leaves /proc/meminfo and the cgroup
    saying the whole node, and a job sized from that takes the node's memory, not its request."""
    env = os.environ if env is None else env

    def num(k):
        try:
            v = float(str(env.get(k) or "").strip())
        except ValueError:
            return None
        return v if 0 < v < float("inf") else None
    gb = num("CELERIS_HOST_GB")
    if gb is not None:
        return int(gb * (1 << 30))
    mb = num("SLURM_MEM_PER_NODE")
    if mb is None and num("SLURM_MEM_PER_CPU") is not None:
        mb = num("SLURM_MEM_PER_CPU") * (num("SLURM_CPUS_ON_NODE") or 1)
    return int(mb * (1 << 20)) if mb is not None else None


def _own_rss(status: str = "/proc/self/status") -> int:
    """Resident bytes of this process (0 when unknown): what it already holds of a memory request."""
    try:
        with open(status, encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _ram(cgroup: bool = True) -> tuple[int, int]:
    """(available, total) bytes of system memory: the "device" memory of the CPU / unified memory. cgroup: within
    this process's memory limit (cgroup_memory) where that is tighter than the machine's (monitor.py: the machine)."""
    # 1. Linux /proc/meminfo
    try:
        info = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k.strip()] = int(v.split()[0]) * 1024
        avail, total = info.get("MemAvailable", info.get("MemFree", 0)), info["MemTotal"]
        cg = cgroup_memory() if cgroup else None
        if cg is not None:
            avail, total = min(avail, cg[0]), min(total, cg[1])
        asked = requested_memory() if cgroup else None
        if asked is not None:                  # (a batch job without a memory cgroup: its request, less what it holds)
            avail, total = min(avail, max(0, asked - _own_rss())), min(total, asked)
        return avail, total
    except (OSError, KeyError, ValueError):
        pass
    # 2. Windows GlobalMemoryStatusEx
    if sys.platform == "win32":
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('sullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys), int(stat.ullTotalPhys)
        except Exception:
            pass
    # 3. macOS (Darwin) sysctl + vm_stat
    if sys.platform == "darwin":
        try:
            import subprocess
            total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            out = subprocess.check_output(["vm_stat"], text=True)
            page_size = 4096
            free_pages = 0
            for line in out.splitlines():
                if "page size of" in line:
                    page_size = int(line.split()[-2])
                elif any(k in line for k in ("Pages free:", "Pages speculative:", "Pages inactive:")):
                    free_pages += int(line.split()[-1].rstrip("."))
            return free_pages * page_size, total
        except Exception:
            pass
    # 4. POSIX sysconf
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
        return avail, total
    except (AttributeError, ValueError, OSError):
        pass
    total = 16 << 30
    return total // 2, total


def total_memory(dev) -> int:
    if not is_gpu(dev) or kind() == "mps":
        return _ram()[1]
    m = _mod(dev)
    if m is not None and hasattr(m, "get_device_properties"):
        return m.get_device_properties(_index(dev)).total_memory
    return _ram()[1]


_STICKY = ("illegal memory access", "illegal address", "misaligned address", "unspecified launch failure",
           "device-side assert", "illegal instruction", "an illegal", "hardware stack error")


def device_fault(e: BaseException) -> bool:
    """A sticky device fault (the context is lost: every later kernel fails), not a kernel that cannot be built or
    loaded - Triton reports both as "Triton Error [CUDA]: ...", a driver too old for the PTX ("unsupported toolchain"),
    "too many resources requested for launch" or "no kernel image" are not faults: the PyTorch path then."""
    t = str(e).lower()
    return any(w in t for w in _STICKY)


_FALLBACKS: dict = {}


def kernel_fallback(what: str, e: BaseException | None = None) -> str:
    """A GPU kernel (Triton) that did not compile or launch: the PyTorch path runs instead, slower and otherwise
    unnoticed (GB10: Triton 3.4 refused splat's moments kernel and Refine3D's soft insertion took 32 s more
    without a word in the run log). One WARNING per kernel and process, in the running job's run log
    (project.note_active) and on stderr. Returns the line."""
    if what in _FALLBACKS:
        return _FALLBACKS[what]
    why = "" if e is None else f": {type(e).__name__}: {(str(e).strip().splitlines() or [''])[0][:200]}"
    msg = (f"WARNING: the GPU kernel for {what} did not run ({why[2:] or 'unknown error'}); the slower PyTorch path is "
           "used instead (update Triton / PyTorch, or report this)")
    _FALLBACKS[what] = msg
    try:
        from . import project
        project.note_active(msg)
    except Exception:                                # noqa: BLE001 - a warning never stops a job
        pass
    print(msg, file=sys.stderr, flush=True)
    return msg


@contextlib.contextmanager
def optional_kernel(name: str, *, fallback_on_oom: bool = False) -> Iterator[None]:
    """Report a failed fast path and continue with the caller's reference code.

    Propagate allocation failures to the batch retry loop unless the reference
    path can recover locally. Only use when partial output is safe to discard.
    """
    try:
        yield
    except Exception as exc:
        if not fallback_on_oom and isinstance(exc, OutOfMemoryError):
            raise
        kernel_fallback(name, exc)


_INTEGRATED: dict = {}


def integrated(dev) -> bool:
    """An NVIDIA GPU that shares the system's memory (device property is_integrated: GB10 / Grace Blackwell desktops,
    Jetson). MPS is not counted here (kind() "mps" has its own branches)."""
    if not is_gpu(dev) or kind() != "cuda" or is_rocm():
        return False
    i = _index(dev).index or 0
    if i not in _INTEGRATED:
        try:
            _INTEGRATED[i] = bool(getattr(_mod(dev).get_device_properties(i), "is_integrated", False))
        except (AttributeError, RuntimeError, AssertionError):
            _INTEGRATED[i] = False
    return _INTEGRATED[i]


def mem_get_info(dev) -> tuple[int, int]:
    """(free, total) bytes of the device (system memory for the CPU / unified memory). An integrated NVIDIA GPU
    (integrated): the system's available memory (MemAvailable, within this process's cgroup limit), at most the device's
    total - its cudaMemGetInfo free is MemFree, which leaves out the page cache the kernel gives back on demand (GB10:
    82 GB free next to 114 GB MemAvailable with 33 GB cached, so jobs planned around a third less memory
    than there was)."""
    if not is_gpu(dev) or kind() == "mps":
        return _ram()
    m, dev = _mod(dev), _index(dev)
    try:
        free, total = m.mem_get_info(dev)
    except (AttributeError, RuntimeError):           # a backend without it: what this process has not reserved
        total = total_memory(dev)
        return total - memory_reserved(dev), total
    if integrated(dev):
        avail = _ram()[0]
        if avail > 0:
            free = min(int(avail), int(total))
    return free, total


def memory_reserved(dev) -> int:
    if not is_gpu(dev):
        return 0
    m = _mod(dev)
    if m is not None:
        if hasattr(m, "memory_reserved"):
            return m.memory_reserved(dev)
        if hasattr(m, "driver_allocated_memory"):
            return m.driver_allocated_memory()
    return 0


def memory_allocated(dev) -> int:
    if not is_gpu(dev):
        return 0
    m = _mod(dev)
    if m is not None:
        if hasattr(m, "memory_allocated"):
            return m.memory_allocated(dev)
        if hasattr(m, "current_allocated_memory"):
            return m.current_allocated_memory()
    return 0


def max_memory_allocated(dev) -> int:
    if not is_gpu(dev):
        return 0
    m = _mod(dev)
    if m is not None and hasattr(m, "max_memory_allocated"):
        return m.max_memory_allocated(dev)
    return memory_allocated(dev)


def reset_peak_memory_stats(dev):
    if is_gpu(dev):
        m = _mod(dev)
        if m is not None and hasattr(m, "reset_peak_memory_stats"):
            m.reset_peak_memory_stats(dev)


def set_memory_fraction(fraction: float, dev):
    """Hard limit for this process: fraction x total_memory(dev). torch.mps takes no device and counts its fraction
    of recommendedMaxWorkingSetSize (0 - 2), not of the unified memory total_memory reports: converted here."""
    f = getattr(_mod(dev), "set_per_process_memory_fraction", None)
    if f is None:
        return
    if kind() == "mps":
        rec = getattr(torch.mps, "recommended_max_memory", None)
        rec = rec() if rec is not None else 0
        if rec > 0:
            f(float(min(2.0, max(0.0, fraction * total_memory(dev) / rec))))
            _MPS_CAP[0] = int(fraction * total_memory(dev))
        return
    f(fraction, _index(dev))


_MPS_CAP = [0]          # this process's MPS limit in bytes (set_memory_fraction), 0: none set


def cap_bytes(dev) -> int:
    """The hard limit set_memory_fraction put on dev in bytes, where the backend's free-memory figure does not see it
    (MPS: unified memory's free pages say nothing about this process's cap), else 0."""
    return _MPS_CAP[0] if kind() == "mps" else 0


def mps_memory() -> tuple[int, int]:
    """MPS: (bytes of torch's live tensors, bytes the Metal driver holds for this process). The driver's figure is the
    one its limit counts: it also holds the allocator's cached blocks and the buffers MPSGraph keeps for itself.
    (0, 0) where torch.mps does not report them."""
    m = getattr(torch, "mps", None)
    try:
        return int(m.current_allocated_memory()), int(m.driver_allocated_memory())
    except (AttributeError, RuntimeError):
        return 0, 0


def synchronize(dev=None):
    m = _mod(dev)
    if m is not None and (dev is not None or available()):
        if hasattr(m, "synchronize"):
            try:
                m.synchronize(dev) if dev is not None and kind() != "mps" else m.synchronize()
            except TypeError:
                m.synchronize()


def synchronize_used():
    """Wait for every GPU this process has memory on (the allocator's reserved blocks), not only the current device:
    release_cache unmaps the cached blocks of all of them. A GPU it never used is not touched (no context made)."""
    if not available():
        return
    if kind() == "mps":
        synchronize()
        return
    for i in range(count()):
        d = device(i)
        if memory_reserved(d) > 0:
            synchronize(d)


class Pace:
    """Bounds the work queued on dev's current stream: mark() after each batch records an event and waits for the one
    `depth` marks back. Several GPUs driven by threads of one process (TemplateMatch's micrographs shared among GPUs)
    then each wait in an event (outside Python's lock) instead of in a kernel launch on a full queue: with unbounded
    queues four GPUs of one node ran one at a time (one at 100 %, three at 0 %). No-op on the CPU."""

    def __init__(self, dev, depth: int = 2):
        self.m = _mod(dev) if is_gpu(dev) and kind() != "mps" else None    # (MPS: one device, current_stream() no arg)
        self.dev, self.depth, self.q = dev, depth, []

    def mark(self):
        if self.m is None or not hasattr(self.m, "Event") or os.environ.get("CELERIS_GPU_PACE", "1") == "0":
            return
        e = self.m.Event()
        e.record(self.m.current_stream(self.dev))
        self.q.append(e)
        while len(self.q) > self.depth:
            self.q.pop(0).synchronize()


_SHARED = threading.local()        # .on: this thread is one of several GPU workers of one process (multigpu)


def empty_cache():
    """Release the allocator's cached blocks; not inside a worker thread of several GPUs (multigpu.start_device):
    there it released blocks while another GPU's kernels ran, and those read freed memory (illegal memory access,
    TomoExtract on 2 GPUs). The worker pool's caller releases them when the workers have ended."""
    if getattr(_SHARED, "on", False):
        return
    if available():
        # every GPU with memory first: with expandable segments the release unmaps blocks at once, and a GPU's kernels
        # still queued on them (not the current device's: an inline run on GPU 2) faulted (Xid 31)
        synchronize_used()
        m = _mod()
        if m is not None and hasattr(m, "empty_cache"):
            m.empty_cache()


def used_devices() -> list[int]:
    """The GPUs this process has used: memory reserved there, or its current device (a GPU it never used is not
    touched: no context made); none on the CPU or before the backend started."""
    if not available() or not initialized():
        return []
    if kind() == "mps":
        return [0]
    cur = _current()
    return [i for i in range(count()) if i == cur or memory_reserved(device(i)) > 0]


def free_memory(devs: list[int] | None = None) -> list[tuple[int, int, int]]:
    """(index, free bytes, total bytes) of each GPU in devs (default used_devices())."""
    return [(i, *mem_get_info(device(i))) for i in (used_devices() if devs is None else devs)]


last_release: list[tuple[int, int, int, int]] = []     # release_between_jobs' last (index, free before, after, total)


_BETWEEN_JOBS: list = []     # what drops a module's tensors kept across the movies / particles of one job


def between_jobs(fn):
    """fn() is called by release_between_jobs before the memory is given back: a module keeping tensors on a device
    for the length of a job (preprocess: the gain and its defect mask) registers what drops them."""
    if fn not in _BETWEEN_JOBS:
        _BETWEEN_JOBS.append(fn)
    return fn


def release_between_jobs() -> list[tuple[int, int, int, int]]:
    """Between two jobs run by one process (a cluster node's chain segments, api inline / MCP runs, RefineChain's
    stages: all through scheduler.run_job), the GPU memory the finished job no longer uses but the process still holds:
    its last tensors are freed when its function returns - after its own release_cache - so they stay in PyTorch's
    allocator cache, which mem_get_info (and so engine.gpu_free, the next job's plan) counts as used; and tensors in
    reference cycles (a kept exception's traceback and its frames, objects pointing at each other) wait for the cyclic
    collector. gc.collect(), then the cached blocks and the pinned host cache are given back. EMPIAR-10216's chain on
    one node (CtfRefine -> Reconstruct -> Polish -> Refine3D): the Reconstruct started with 18.3 of 30 GB
    free (CtfRefine's 10.1 GB of particle spectra), the Refine3D with 15.1 GB (working box 474 px instead of 604:
    Nyquist 2.09 A); a simulated 30,000-particle CtfRefine on 2 GPUs of one node left 2.5 GB cached, the next job
    started with 30.58 GB free instead of 33.11 (gc.collect freed nothing there: the cache was the leak). Returns and
    keeps in last_release (index, free before, free after, total) per GPU the process has
    used."""
    import gc
    devs = used_devices()
    before = {i: f for i, f, _ in free_memory(devs)}
    for fn in list(_BETWEEN_JOBS):
        fn()
    gc.collect()
    empty_cache()
    empty_host_cache()
    out = [(i, before[i], f, tot) for i, f, tot in free_memory(devs)]
    last_release[:] = out
    return out


def describe_release(rel=None) -> str:
    """"GPU 0: 29.6 of 31.4 GB free (+11.8 GB released), ..." for a run log ("" without GPUs)."""
    rel = last_release if rel is None else rel
    return "; ".join(f"GPU {i}: {a / 1e9:.1f} of {t / 1e9:.1f} GB free ({(a - b) / 1e9:+.1f} GB released)"
                     for i, b, a, t in rel)


def _page_threshold(shape: tuple[int, ...]) -> int:
    # A 4K FP32 movie sum is typically just under 64 MiB.
    return (32 if len(shape) == 2 else 64) << 20


def host_buffer(shape: tuple[int, ...], dtype: torch.dtype, source: torch.device) -> torch.Tensor:
    """Pageable destination for a synchronous device transfer."""
    out = torch.empty(shape, dtype=dtype, device="cpu")
    if source.type == "cuda" and out.nbytes >= _page_threshold(out.shape) and torch.get_num_threads() > 1:
        # Fault in large pageable destinations in parallel. Otherwise the
        # synchronous CUDA copy pays for every new host page serially.
        out.zero_()
    return out


def host_volume(volume: torch.Tensor) -> torch.Tensor:
    """Like Tensor.cpu() for a row-major image or contiguous volume, without retaining pinned pages."""
    # FFT padding leaves a gap between rows in cropped movie sums.
    # Tensor.cpu() also packs these rows. Preserve other views' strides.
    packed_rows = (volume.ndim == 2 and volume.stride(1) == 1 and volume.stride(0) >= volume.size(1))
    if (volume.device.type != "cuda" or not (packed_rows or (volume.ndim == 3 and volume.is_contiguous()))
            or volume.requires_grad or volume.nbytes < _page_threshold(volume.shape) or torch.get_num_threads() == 1):
        return volume.cpu()
    return host_buffer(volume.shape, volume.dtype, volume.device).copy_(volume)


def empty_host_cache():
    """Release the pinned host memory PyTorch's host allocator keeps cached (torch._C._host_emptyCache): freed pinned
    blocks stay with the process and are reused only for requests of a fitting size, so a job that pins a store of
    another size each round grows by every round's store (a continuous Refine3D: 7.3 + 9.4 + 23.9 + 12.7 GB pinned
    after 4 rounds, 56 GB of shared memory when its memory limit killed it). Blocks in use are kept."""
    if not available():
        return
    f = getattr(torch._C, "_host_emptyCache", None)
    if f is not None:
        try:
            f()
        except RuntimeError:                         # (a backend without a host allocator)
            pass


def event():
    """A timing / ordering event of the backend (torch.cuda.Event on CUDA and ROCm); None where it has none."""
    m = _mod()
    return m.Event() if m is not None and hasattr(m, "Event") else None


def tf32() -> bool:
    """Whether float32 matrix products may use TF32 tensor cores (CUDA's process-wide switch; False elsewhere)."""
    return bool(torch.backends.cuda.matmul.allow_tf32) if kind() == "cuda" else False


def set_tf32(on: bool):
    """CUDA's process-wide TF32 switch for float32 matrix products (nothing on other backends)."""
    if kind() == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(on)


def get_rng_state(dev):
    """The random generator state of dev (None on the CPU or a backend without one): with set_rng_state, a step done
    again draws the same numbers (refine_particles' out-of-memory fallback)."""
    m = _mod(dev)
    if not is_gpu(dev) or m is None or not hasattr(m, "get_rng_state"):
        return None
    try:
        return m.get_rng_state(dev) if _tdev(dev).type != "mps" else m.get_rng_state()
    except Exception:                    # noqa: BLE001 - a backend without per-device states
        return None


def set_rng_state(state, dev):
    m = _mod(dev)
    if state is None or not is_gpu(dev) or m is None or not hasattr(m, "set_rng_state"):
        return
    if _tdev(dev).type == "mps":
        m.set_rng_state(state)
    else:
        m.set_rng_state(state, dev)


# Seeded draws that are the same numbers on every device. A CUDA generator's stream depends on the GPU model (its kernels
# spread the Philox offsets over a grid sized by the number of SMs), so torch.randn(..., generator=g, device="cuda") with
# one seed gave a GB10 (48 SMs), an RTX PRO 4000 (70) and a PRO 6000 (188) different numbers: the blob picker's noise
# copy, its automatic threshold and the picks differed (5,918 against 4,907 on the same movies and commit). These draw
# on a CPU generator and move the result to the device. seed: an int (a new CPU generator) or a CPU torch.Generator
# (its stream goes on, as torch.randn(..., generator=g) would).
def generator(seed) -> torch.Generator:
    """A CPU generator: seeded with the int seed, or seed itself when it is a CPU torch.Generator."""
    if isinstance(seed, torch.Generator):
        if seed.device.type != "cpu":
            raise ValueError(f"a seeded draw needs a CPU generator (a {seed.device.type} generator's numbers depend on "
                             f"the GPU model)")
        return seed
    return torch.Generator(device="cpu").manual_seed(int(seed))


def _moved(t: torch.Tensor, device) -> torch.Tensor:
    return t if device is None else t.to(device)


def randn(shape, seed, device=None, dtype=None) -> torch.Tensor:
    """Standard normal values: torch.randn(shape, generator=generator(seed), dtype=dtype) on device."""
    return _moved(torch.randn(tuple(shape), generator=generator(seed), dtype=dtype), device)


def randint(low: int, high: int, shape, seed, device=None) -> torch.Tensor:
    """Integers in [low, high): torch.randint(low, high, shape, generator=generator(seed)) on device."""
    return _moved(torch.randint(int(low), int(high), tuple(shape), generator=generator(seed)), device)


def sample(n: int, k: int, seed, device=None) -> torch.Tensor:
    """Indices of a random sample of k of n values for a statistic (a median, quantiles): all n in order when n <= k,
    else k drawn with replacement (randint: its cost does not grow with n, as a permutation of a 512^3 map's would)."""
    if n <= k:
        return torch.arange(int(n), device=device)
    return randint(0, n, (int(k),), seed, device)


def initialized() -> bool:
    m = _mod()
    if available() and m is not None:
        return m.is_initialized() if hasattr(m, "is_initialized") else True
    return False


_CHOSEN = threading.local()        # .n: this thread chose its device (use / set_device): default() keeps it


@contextlib.contextmanager
def use(dev):
    """with use(dev): kernels go to dev (the backend's device context; nothing on the CPU). Inside, default() is dev's
    "cuda" (current device), never redirected to a held GPU (gpu.default)."""
    if not is_gpu(dev):
        yield
        return
    _CHOSEN.n = getattr(_CHOSEN, "n", 0) + 1
    try:
        with _backend_use(dev):
            yield
    finally:
        _CHOSEN.n -= 1


def launch(kernel, grid, dev):
    """kernel[grid] launched on dev (the device of the tensors it reads): gpu.launch(kern, grid, t.device)(args...).
    Triton launches on the current device, so a kernel given tensors of another GPU (a job run inline with gpus = a
    card other than the current one) read that card's memory from the wrong one: "an illegal memory access"."""
    def run(*a, **k):
        with use(dev):
            return kernel[grid](*a, **k)
    return run


def conj_(x: torch.Tensor) -> torch.Tensor:
    """x.conj_physical_() (in place, returns x) on x's own device. PyTorch 2.11 (cu128) and 2.12 (cu130) launch the
    in-place conj_physical_ on the current device: for a tensor on another GPU it left x unchanged (no error) or
    failed later with "an illegal memory access" (SubtomoRefine run inline with gpus = a card other than the current
    one; scripts/sta3d_multigpu_check.py). The only one of 33 ops tried on 2.12 (in-place and out-of-place unary ops
    on complex and real tensors, conj_physical(), conj_physical(out=)) that did so."""
    if not is_gpu(x.device):
        return x.conj_physical_()
    with _backend_use(x.device):
        return x.conj_physical_()


def _backend_use(dev):
    m = _mod(dev)
    return m.device(dev) if m is not None and hasattr(m, "device") else contextlib.nullcontext()


# ------------------------------------------------------------------------------------------- copies between GPUs
# A PCIe machine whose peer-to-peer path is broken (IOMMU / ACS settings, some chipsets) answers "peer access: yes" and
# then copies wrong data from one GPU to another: on a 4-GPU workstation every pair did, the multi-GPU particle loader
# zeroed nearly every image and a 4-GPU E-step failed on a band that arrived corrupted. PyTorch has no switch for its
# peer copies, so a job whose GPUs fail check_peers runs on one GPU (one_gpu_if_broken: job_devices, cli.pick_devices,
# Classifier2D): slower there, never wrong. CELERIS_PEER_COPY=host: one GPU without a check.

PEER_CHECK_ELEMS = 1 << 18          # values per pattern (float32, float16, int8, complex64, int64: ~5 MB a direction)
PEER_FILE = "peer_copy.json"        # the user's answers per machine boot, driver and card pair (user cache folder)
PEER_KEEP = 256                     # answers kept in it (a home folder shared by a cluster's nodes: every node's)
PEER_LINE = "GPU-to-GPU copies on this machine return wrong data; this job runs on one GPU."
_PEER: dict = dict(pairs={}, said=False)
_PEER_LOCK = threading.Lock()


def _gpu_index(d) -> torch.device | None:
    """d as an indexed GPU device of a backend with several devices (CUDA / ROCm, XPU; "cuda" is the current one), else
    None."""
    d = _tdev(d)
    if d.type not in ("cuda", "xpu"):
        return None
    return _index(d)


def _pattern(n: int) -> list:
    """Host tensors of known values in the dtypes the jobs move between GPUs."""
    g = torch.Generator().manual_seed(20261127)
    f = torch.randn(n, generator=g)
    return [f, torch.randn(n, generator=g).half(), torch.randint(-127, 128, (n,), generator=g, dtype=torch.int8),
            torch.view_as_complex(torch.randn(n // 2, 2, generator=g)), torch.arange(n, dtype=torch.int64) * 7919]


def _peer(x: torch.Tensor, d, *a) -> torch.Tensor:
    """The copy check_peers tests: PyTorch's own, x.to(d, *a)."""
    return x.to(d, *a)


def _pair_ok(a: torch.device, b: torch.device, n: int = PEER_CHECK_ELEMS) -> bool | None:
    """Copies a -> b and b -> a return the values sent: a contiguous copy (the driver's peer copy), a strided one and a
    converting one (PyTorch's copy kernel, which reads the other GPU's memory itself). Read back to the host (a copy
    the peer path is not used for) and compared exactly. True / False; None when a copy could not be made at all (out
    of memory, a GPU busy or held by another process): unknown, not a broken pair."""
    try:
        for s, d in ((a, b), (b, a)):
            for h in _pattern(n):
                x = h.to(s)
                got, want = [_peer(x, d), _peer(x[::3], d)], [h, h[::3]]
                if not h.is_complex() and h.dtype != torch.int64:
                    got.append(_peer(x, d, torch.float64))
                    want.append(h.double())
                synchronize(s)
                synchronize(d)
                if not all(y.shape == w.shape and torch.equal(y.cpu(), w) for y, w in zip(got, want)):
                    return False
    except RuntimeError:                         # (OutOfMemoryError is one too)
        return None
    return True


def _machine_key(a: torch.device, b: torch.device) -> str | None:
    """The cache key of a pair's answer: this boot (IOMMU / ACS settings change only with a reboot; a boot id is unique
    per machine and boot), the driver and the two cards; None where there is no boot id (no cache)."""
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="utf-8") as f:
            boot = f.read().strip()
    except OSError:
        return None
    drv = ""
    for p in ("/proc/driver/nvidia/version", "/sys/module/amdgpu/version"):
        try:
            with open(p, encoding="utf-8") as f:
                drv = f.readline().strip()
            break
        except OSError:
            continue
    ua, ub = uuid(a.index), uuid(b.index)
    if not boot or not ua or not ub:
        return None
    return "|".join([boot, drv or str(torch.version.cuda or torch.version.hip), *sorted([ua, ub])])


def _cache_path() -> str | None:
    """The user's own file (never a shared folder another user could write): XDG_CACHE_HOME or ~/.cache, celeris/."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "celeris", PEER_FILE)


def _cache_read(p: str) -> dict:
    import json
    try:
        with open(p, encoding="utf-8") as f:
            v = json.load(f)
    except (OSError, ValueError):
        return {}
    return {k: x for k, x in v.items() if isinstance(k, str) and isinstance(x, bool)} if isinstance(v, dict) else {}


@contextlib.contextmanager
def _cache_lock(p: str):
    """An exclusive lock on p's lock file while the file is read and written again."""
    from . import flocks as fcntl
    fd = os.open(p + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _cache_get(keys: list) -> dict:
    p = _cache_path()
    if p is None or not keys:
        return {}
    v = _cache_read(p)
    return {k: v[k] for k in keys if k in v}


def _cache_put(new: dict):
    """Adds new {key: ok} to the user's file: under its lock, through a temporary file of mode 0600 and a replace (the
    temporary file removed if the write fails); the newest PEER_KEEP answers kept."""
    p = _cache_path()
    if p is None or not new:
        return
    import json
    import tempfile
    tmp = None
    try:
        os.makedirs(os.path.dirname(p), mode=0o700, exist_ok=True)
        with _cache_lock(p):
            v = _cache_read(p)
            for k in new:
                v.pop(k, None)
            v.update(new)
            v = dict(list(v.items())[-PEER_KEEP:])
            fd, tmp = tempfile.mkstemp(prefix=".peer_copy.", dir=os.path.dirname(p))
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(v, f)
            pathmap.replace(tmp, p)
            tmp = None
    except OSError:
        pass
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def check_peers(devs) -> bool:
    """Whether copies between every pair of the GPUs devs (a job's own: nothing else is touched) return the data sent.
    Each pair is checked once per process and remembered per boot of the machine (the user's cache file); only a
    definite mismatch counts as broken - a check that could not run (out of memory, a busy GPU) is unknown, not kept,
    and the pair counts as working. False with CELERIS_PEER_COPY=host. Nothing to check for fewer than two GPUs."""
    if (os.environ.get("CELERIS_PEER_COPY") or "").strip().lower() == "host":
        return False
    ds = sorted({x for x in (_gpu_index(d) for d in devs) if x is not None}, key=lambda x: (x.type, x.index))
    pairs = [(a, b) for i, a in enumerate(ds) for b in ds[i + 1:] if a.type == b.type]
    with _PEER_LOCK:
        todo = [(a, b) for a, b in pairs if (a.type, a.index, b.index) not in _PEER["pairs"]]
        if todo:
            keys = {(a, b): _machine_key(a, b) for a, b in todo}
            cache, new = _cache_get([k for k in keys.values() if k is not None]), {}
            for a, b in todo:
                k = keys[(a, b)]
                ok = cache.get(k) if k is not None else None
                if ok is None:
                    ok = _pair_ok(a, b)
                    if ok is None:                   # unknown: the job goes on as if it worked, checked next time
                        break                        # (a failed copy can leave the GPUs' contexts unusable)
                    if k is not None:
                        new[k] = ok
                _PEER["pairs"][(a.type, a.index, b.index)] = ok
            _cache_put(new)
        return all(_PEER["pairs"].get((a.type, a.index, b.index), True) for a, b in pairs)


def one_gpu_if_broken(devs: list, log=None) -> list:
    """devs, or its first device alone when copies between its GPUs return wrong data (check_peers), said once per
    process."""
    if sum(1 for d in devs if _gpu_index(d) is not None) < 2 or check_peers(devs):
        return devs
    with _PEER_LOCK:
        say, _PEER["said"] = not _PEER["said"], True
    if say:
        (log or (lambda m: print(m, flush=True)))(f"[gpu] {PEER_LINE}")
    return list(devs[:1])


def set_device(dev):
    """This thread's current device; from then on default() is that device (not redirected to a held GPU)."""
    if is_gpu(dev) and _tdev(dev).index is not None:
        _CHOSEN.set = True
        _backend_set_device(dev)


def _backend_set_device(dev):
    m = _mod(dev)
    if m is not None and hasattr(m, "set_device"):
        m.set_device(dev)


def chose_device() -> bool:
    """Whether this thread chose its device itself (inside use, or after set_device)."""
    return bool(getattr(_CHOSEN, "n", 0) or getattr(_CHOSEN, "set", False))


def stream(dev):
    """A side stream on dev (None on the CPU); `with on_stream(s)` uses it. None on MPS too: torch.mps.Stream takes
    no device, and work queued on a side stream read back unfinished on the default one (torch 2.15: ones * 2 summed
    to 0 after the `with`), so the loader's overlap would hand the engine unwritten spectra."""
    if kind() == "mps":
        return None
    m = _mod(dev)
    return m.Stream(dev) if is_gpu(dev) and m is not None and hasattr(m, "Stream") else None


_capture_threads = threading.local()


def capture_stream(dev: torch.device | str) -> torch.cuda.Stream | None:
    """Reuse one side stream per worker to avoid a new cuBLAS workspace for every graph."""
    device = current_stream(dev).device
    side = getattr(_capture_threads, "side", None)
    if side is None or side.device != device:
        side = _capture_threads.side = stream(device)
    return side


def capture_tensor(
    dev: torch.device | str, fn: Callable[[], torch.Tensor],
    *, side: torch.cuda.Stream | None = None, pool: tuple[int, int] | None = None,
) -> Callable[[], torch.Tensor] | None:
    """Capture a warmed, fixed-shape computation. The caller owns all input buffers and
    serializes replays on one stream. Clone the result so later replays cannot change it.
    Use local capture to leave unrelated workers alone and avoid flushing the allocator.
    """
    with use(dev):
        caller = current_stream(dev)
        if side is None:
            side = capture_stream(dev)
        side.wait_stream(caller)
        graph = torch.cuda.CUDAGraph()
        with on_stream(side):
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                result = fn()
            finally:
                graph.capture_end()
        caller.wait_stream(side)

    def replay() -> torch.Tensor:
        graph.replay()
        return result.clone()

    return replay


def stream_capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def _driver_check(result: tuple) -> object:
    code, *values = result
    if int(code):
        raise RuntimeError(str(code))
    return values[0] if values else None


def compile_kernel(dev: torch.device | str, source: bytes, name: bytes) -> object:
    """Compile a single optional NVRTC entry point under the caller's device guard."""
    from cuda.bindings import driver, nvrtc

    # A device guard alone may leave the driver context uninitialised.
    torch.empty(1, device=dev)
    major, minor = nvidia_arch(dev)[1]
    options = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--fmad=true"]
    program = _driver_check(nvrtc.nvrtcCreateProgram(source, name + b".cu", 0, [], []))
    try:
        _driver_check(nvrtc.nvrtcCompileProgram(program, len(options), options))
        blob = bytes(_driver_check(nvrtc.nvrtcGetCUBINSize(program)))
        _driver_check(nvrtc.nvrtcGetCUBIN(program, blob))
    finally:
        _driver_check(nvrtc.nvrtcDestroyProgram(program))
    module = _driver_check(driver.cuModuleLoadData(blob))
    return _driver_check(driver.cuModuleGetFunction(module, name))


def launch_compiled(kernel: object, dev: torch.device | str, blocks: int, threads: int,
                    args: tuple[int, ...], types: tuple[type, ...]) -> None:
    """Launch a driver kernel on the caller's current stream."""
    from cuda.bindings import driver

    stream = driver_stream_address(dev)
    _driver_check(driver.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, stream, (args, types), 0))


def driver_stream_address(dev: torch.device | str) -> int:
    return current_stream(dev).cuda_stream


def shared_by_threads(dev) -> bool:
    """Whether two threads of this process may run work on dev at the same time (the particle loader beside the
    classification). Not on MPS: a Class2D of 1,000,000 synthetic particles (box 48, K 80, M4 Pro 24 GB, torch 2.15)
    aborted in the loading window in 5 of 9 runs (an MPSGraph over-released, or a segmentation fault); the threads at
    the abort: the loader in its rfft2, the classification in torch.mps.empty_cache (_batch_budget). With the
    particles loaded first (engine._load_before_use) 0 of 6. Work on MPS runs one thread at a time, as denmod's two
    halves do. True on the CPU and the other backends."""
    return not (is_gpu(dev) and kind() == "mps")


def current_stream(dev):
    """dev's current stream (None on the CPU or a backend without one). None on MPS too, as stream(): its
    current_stream() takes no device, and without side streams there is nothing to order against it."""
    if kind() == "mps":
        return None
    m = _mod(dev)
    return m.current_stream(dev) if is_gpu(dev) and m is not None and hasattr(m, "current_stream") else None


def on_stream(s):
    return _mod(s.device).stream(s) if s is not None and hasattr(_mod(s.device), "stream") else contextlib.nullcontext()


OutOfMemoryError = getattr(torch, "OutOfMemoryError", getattr(torch.cuda, "OutOfMemoryError", RuntimeError))


def device_oom(e: BaseException) -> bool:
    """Out of GPU memory: torch's OutOfMemoryError, or the plain RuntimeError MPS raises for it. torch 2.15 raises no
    OutOfMemoryError on MPS ("MPS backend out of memory (...)"), so `except OutOfMemoryError` never sees an Apple
    GPU's; the handlers that halve a batch or skip a step catch Exception and ask this. The same errors as
    isinstance(e, OutOfMemoryError) on every other backend (narrower than is_oom: no MemoryError, no cuFFT /
    cuBLAS ALLOC_FAILED)."""
    return isinstance(e, OutOfMemoryError) or (isinstance(e, RuntimeError) and "MPS backend out of memory" in str(e))


def release_after_oom():
    """After an out-of-memory error, once its except block has ended: what the failed attempt held is freed
    (gc.collect: tensors in reference cycles too), then the cached blocks and the pinned host cache are given back
    (engine.release_cache's two calls). Inside the except block this frees nothing of the failed call: the exception's
    traceback keeps its frames, and with them their tensors, alive."""
    import gc
    gc.collect()
    if available():
        empty_cache()
        empty_host_cache()


def retry_on_oom(first, fallback, on_oom=None, catch=None):
    """first(); on out of GPU memory, fallback() - run only after the except block has ended, release_after_oom
    between them. A retry inside the handler ran with the failed attempt's tensors still alive (the exception's
    traceback holds its frames): TomoCtfRefine at box 512 on a 24 GB card had 20.8 GiB in use when the 2x-padded
    references failed and 23.3 GiB when the unpadded retry failed too.
    on_oom(e): called inside the handler (a log line, a record); it must not keep e. catch(e): which errors count
    (default device_oom: an OutOfMemoryError, or MPS's RuntimeError for it; abinitio._is_oom also takes cuFFT /
    cuBLAS ALLOC_FAILED); any other is raised. A fallback that runs out of memory too raises its own error with the
    first one's message as a note (not chained: a chained error would keep the first attempt's frames)."""
    catch = catch or device_oom
    try:
        return first()
    except Exception as e:                           # noqa: BLE001 - only out of memory (catch) is handled
        if not catch(e):
            raise
        first_error = f"{type(e).__name__}: {(str(e).strip().splitlines() or [''])[0]}"
        if on_oom is not None:
            on_oom(e)
    release_after_oom()                              # (out of the except block: the failed attempt's frames are gone)
    try:
        return fallback()
    except Exception as e:                           # noqa: BLE001 - re-raised, the first error noted
        if catch(e):
            e.add_note(f"Before this, the first attempt ran out of GPU memory: {first_error}")
        raise


_OOM_NAMES = ("ALLOC_FAILED", "CUDA_ERROR_OUT_OF_MEMORY", "cudaErrorMemoryAllocation", "hipErrorOutOfMemory",
              "OUT_OF_DEVICE_MEMORY", "OUT_OF_HOST_MEMORY")
_OOM_PHRASE = re.compile(r"out of memory(?!\s+(?:bounds?|access))", re.I)


def is_oom(e: BaseException) -> bool:
    """A failed allocation: the allocator's OutOfMemoryError, the host's MemoryError, or a RuntimeError whose text
    says so - "CUDA out of memory" / "HIP out of memory" / a launcher's "... out of memory", cuFFT / cuBLAS / cuSPARSE
    ALLOC_FAILED, the drivers' CUDA_ERROR_OUT_OF_MEMORY / cudaErrorMemoryAllocation / hipErrorOutOfMemory, Intel XPU's
    UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY / OUT_OF_HOST_MEMORY. Not a kernel fault that only mentions memory ("out of
    memory bounds access", "illegal memory access"): such a kernel is turned off, not tried again with less."""
    if isinstance(e, (OutOfMemoryError, MemoryError)):
        return True
    if not isinstance(e, RuntimeError):
        return False
    m = str(e)
    return any(k in m for k in _OOM_NAMES) or _OOM_PHRASE.search(m) is not None


def in_batches(compute, consume, n: int, per: int, catch=is_oom) -> int:
    """Items 0..n-1 in batches of per: out = compute(i, b), then consume(i, b, out). A batch that runs out of GPU memory
    (catch(e), default is_oom) is halved and computed again (after the except block, release_after_oom between:
    retry_on_oom); a batch of one raises. compute must not change anything a second call depends on (consume does
    that). A batch's output is dropped before the next is computed. Returns the last batch size (less than per: memory
    ran out)."""
    per, i, failed = max(1, int(per)), 0, object()
    while i < n:
        b = min(per, n - i)
        out = compute(i, b) if b == 1 else retry_on_oom(lambda: compute(i, b), lambda: failed, catch=catch)
        if out is failed:
            per = max(1, b // 2)
            continue
        consume(i, b, out)
        out = None
        i += b
    return per

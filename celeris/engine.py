# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""GPU maximum-likelihood 2D classification (PyTorch).

Model (per particle n, Fourier space, rfft2 half-plane, norm="forward"):
    X_n = C_n * shift_t( rot_psi( A_k ) ) + noise,   noise ~ CN(0, sigma2(|f|))

E-step: exhaustive search over classes k, in-plane rotations psi and a local
translation window around each particle's previous best offset. Rotations are
applied to the references (2x Fourier-upsampled, bilinear); translations are
evaluated exactly (sub-pixel) as separable DFT phase ramps, so the whole search
is two batched complex GEMMs per particle batch.

M-step: exact marginalisation over all (k, psi, t). The weighted back-shift is
the transpose of the E-step GEMMs; CTF^2 weights are accumulated on a 2x
oversampled Fourier grid and rotated back with the numerators. Classes are
Wiener-filtered with a data-driven per-shell signal power tau2 (Scheres 2012;
tau2_fudge), masked, and re-centred on their centre of mass each iteration.
"""
from __future__ import annotations

import math
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu, splat
from .clock import since
from .particlestore import Coded

TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------- #
# Fourier / geometry helpers. All spectra are rfft2 with norm="forward", which
# makes Fourier values invariant to the sampling (box) for a fixed field of view,
# so cropping a spectrum is exactly Fourier down-sampling.
# --------------------------------------------------------------------------- #
def release_cache():
    """Return PyTorch's cached GPU blocks, after every stream of every GPU with memory has finished (gpu.empty_cache
    waits: gpu.synchronize_used): a background stream (the particle loader) may still use blocks the cache holds, and
    with expandable segments the release unmaps them without waiting (an illegal memory access in the loader's kernels:
    EMPIAR-10291 ab initio while particles streamed in; the run GPU's irfftn when only GPU 0 was waited for)."""
    if gpu.available():
        gpu.empty_cache()           # (it waits for every GPU it has memory on first: gpu.synchronize_used)
        gpu.empty_host_cache()      # (pinned host blocks of freed stores: a job's later, larger store pins anew)


def gpu_share(total: int, dev=None) -> int | None:
    """This job's budget (bytes) on a GPU of `total` bytes when the GPU's slots are shared (gpulock.py, CELERIS_GPU_SHARE
    = the jobs_per_gpu it started under): the card less the headroom, divided among them. None when it has the GPU alone:
    no limit but what the card has free - also a shared GPU on which this process is found alone before its step
    (dev given; elastic_share)."""
    n = int(os.environ.get("CELERIS_GPU_SHARE") or 1)
    if n <= 1 or (dev is not None and _ALONE.get(_dev_number(dev))):
        return None
    return int((total - _headroom(total)) / n)


def _headroom(total: int) -> int:
    """The part of a GPU of `total` bytes that gpu_free never plans for: 10 % of the card, at least 1.5 GB."""
    return max(int(0.1 * total), int(1.5e9))


def planned_free(total: int) -> int:
    """gpu_free as a job will find it alone on an idle GPU of `total` bytes, before it holds anything there: the card
    less the headroom, capped by CELERIS_VRAM_GB. For a job that has not started yet (livesession's binned extraction:
    the GPU its refinements will run on); a running job asks gpu_free."""
    free = max(0, total - _headroom(total))
    cap = os.environ.get("CELERIS_VRAM_GB")
    if cap:
        free = min(free, max(0, int(float(cap) * 1e9)))
    return int(free)


_ALONE: dict = {}                # GPU number in this process -> True during a step taken alone on that shared GPU
_SAID_ALONE: dict = {}           # (elastic_share -> elastic_release) / what elastic_share last said of it
ELASTIC_TABLE_AGE_S = 3.0        # elastic_share's reading of the GPU's processes (nvidia-smi) is at most this old


def _dev_number(dev) -> int:
    i = gpu._index(dev).index
    return 0 if i is None else int(i)


def card_alone(dev, max_age: float = ELASTIC_TABLE_AGE_S) -> bool | None:
    """True: no other process uses GPU dev now - none of nvidia-smi's compute processes there is another than this one
    and its children, and (with the machine's GPU ledger) no other job holds one of its slots; False: another does;
    None: it cannot be told (no nvidia-smi or no process listed - WSL -, this process not among the listed ones - a
    container, CUDA MPS -, a MIG slice, AMD, Intel - its rows list only this user's processes -, the CPU)."""
    try:
        if not gpu.is_gpu(dev) or gpu.kind() == "mps":
            return None
        from . import gpulock
        from .monitor import _children, proc_tree
        u = gpu.uuid(_dev_number(dev))
        key = lambda x: str(x or "").lower().removeprefix("gpu-")      # noqa: E731 - (torch's UUID has no "GPU-")
        if not u or key(u).startswith("mig-"):
            return None
        table = gpulock.gpu_table(max_age=max_age)
        row = next((r for r in table if key(r.get("uuid")) == key(u)), None)
        if not row or row.get("vendor") in ("amd", "intel") or not row.get("procs"):
            return None
        mine = set(proc_tree(os.getpid(), _children()))
        pids = {p.get("pid") for p in row["procs"]}
        if not mine & pids:
            return None
        if pids - mine:
            return False
        led = gpulock.ledger()
        if led is not None:
            snap = led.snapshot(table=table, indices=[row["index"]])
            if any(g["index"] == row["index"] and int(g.get("used") or 0) > 1 for g in snap["gpus"]):
                return False                     # (a job given a slot whose process has not started yet)
        return True
    except Exception:            # noqa: BLE001 - (a reading for a memory limit: none when it cannot be had)
        return None


def elastic_share(dev, log=print) -> bool:
    """A job on a shared GPU (CELERIS_GPU_SHARE > 1: a Live session's jobs on one card) that works in steps - the movie
    chain, one movie at a time - calls this before each step: alone on the card (card_alone) it may use the whole card
    (less the headroom) for that step (the limit lifted: cap_memory), else its share (gpu_share). On one 24 GB card the
    third of a Live session (7.06 GiB) cut the first T20S super-resolution movie's gain check short (out of memory at
    a 436 MiB allocation with 16.4 GiB of the card free) four times, and the session stopped. True: alone now. Each
    such step ends with elastic_release, which puts the share back: between steps (Pick and Extract of the chain, a
    later job in this process) the job has its share, and a job that starts during a step finds the card at the
    share again at the step's end (nvidia-smi lists a new process only once it has a CUDA context: a step's time,
    seconds, is the window in which the two can use more than the card)."""
    if int(os.environ.get("CELERIS_GPU_SHARE") or 1) <= 1 or not gpu.is_gpu(dev):
        return False
    i = _dev_number(dev)
    alone, was = card_alone(dev) is True, bool(_SAID_ALONE.get(i))
    _ALONE[i] = alone
    cap_memory(dev)                      # (also when shared: what the neighbours use now, not at the last step)
    if alone != was:
        _SAID_ALONE[i] = alone
        total = gpu.total_memory(dev)
        share = (total - _headroom(total)) / int(os.environ.get("CELERIS_GPU_SHARE") or 1)
        log(f"[memory] alone on GPU {i}: it may use the whole card until another job starts there" if alone else
            f"[memory] another job uses GPU {i} now: back to this job's share, {share / 2 ** 30:.1f} GiB")
    return alone


def elastic_release(dev):
    """After a step of elastic_share's taken alone: back to the job's share (the limit, cap_memory) and the cached
    blocks above it go back to the card, so a job that starts before the next step plans with them."""
    i = _dev_number(dev) if gpu.is_gpu(dev) else None
    if i is None or not _ALONE.get(i):
        return
    _ALONE[i] = False
    n = int(os.environ.get("CELERIS_GPU_SHARE") or 1)
    total = gpu.total_memory(dev)
    if n > 1 and gpu.memory_reserved(dev) > (total - _headroom(total)) / n:
        release_cache()
    cap_memory(dev)


def cap_memory(dev, floor: float = 0.0):
    """Hard limit for this process on a GPU: the card less the headroom gpu_free plans around (at most its fair share
    when the GPU is shared, gpu_share, and at most CELERIS_VRAM_GB). Past it PyTorch frees its cache and retries, then
    raises out-of-memory: this job stops cleanly, its neighbours keep their memory, and the driver never spills GPU
    memory into system RAM (WSL does, and everything slows down many times). floor (bytes): not below this, within
    the card's headroom and those limits (box_for_memory: what its box was planned with, against a second reading
    that another process's moment of use lowered)."""
    if not gpu.is_gpu(dev):
        return
    total = gpu.total_memory(dev)
    head = _headroom(total)
    used_by_others = total - gpu.mem_get_info(dev)[0] - gpu.memory_reserved(dev)
    limit = total - head - max(0, used_by_others)
    if floor > 0:
        limit = max(limit, min(int(floor), total - head))
    cap = os.environ.get("CELERIS_VRAM_GB")
    if cap:
        limit = min(limit, int(float(cap) * 1e9))
    share = gpu_share(total, dev)
    if share is not None:
        limit = min(limit, share)
    gpu.set_memory_fraction(max(0.2 if share is None else min(0.2, share / total), limit / total), dev)


def mstep_dtype(fp16: bool, dev) -> torch.dtype:
    """The 2D M-step's GEMM dtype: fp16 where it is fast (GPU tensor cores, Params.mstep_fp16), else float32. PyTorch's
    CPU half GEMM is not fast: the M-step's bmm at box 74, K25 took 0.81 s in fp16 vs 0.014 s in float32 on 4 cores
    (Threadripper 9955WX, torch 2.11), most of a CPU-only Class2D's time; float32 is also the more exact."""
    return torch.float16 if fp16 and gpu.is_gpu(dev) else torch.float32


def fit_working_box(b: int, per_b3: float, fixed_gb: float, free: float, smallest: int = 64) -> int:
    """The largest even working box <= b (not below smallest) whose per_b3 x box^3 + fixed_gb GB fit in free bytes."""
    while b > smallest and per_b3 * float(b) ** 3 + fixed_gb * 1e9 > free:
        b -= 2
    return b


# Apple GPUs (MPS): the share of this process's limit (cap_bytes) planned for the memory the Metal driver holds beside
# torch's live tensors (the allocator's cached blocks, MPSGraph's own buffers). It is taken once work starts, after a
# job has planned: _plan_free counted only what the driver held at that moment (near zero), so a Class2D on a 24 GB Mac
# chose 1182 images per loader step (box 450) and ran out of memory with "other allocations" 5.17 GiB under a
# 13.02 GiB limit; Refine3D planned with 10.2 GB under 11.78 GiB and failed at its smallest footprint with 5.17 GiB
# held by the driver; a Class2D under 6.61 GiB failed with 2.87 GiB of it (public issue, EMPIAR-10204 tutorial, M3
# 24 GB: 40 / 44 / 43 % of the limit).
MPS_DRIVER_FRAC = 0.40
MPS_LOAD_CAP = 512       # Apple GPUs: at most this many images per loader step (load_step's cap; 2048 elsewhere)


PASS_MIN_BATCH = 4       # Classifier2D's pass: out of GPU memory, its batches are halved down to this (_batch_budget's
                         # smallest), then the error is raised


def load_cap(dev) -> int:
    """load_step's cap on images per GPU step for dev: MPS_LOAD_CAP on an Apple GPU, else load_step's 2048."""
    return MPS_LOAD_CAP if gpu.is_mps(dev) else 2048


def ordered_batch_budget(dev: torch.device | str) -> int | None:
    """Stable CUDA workspace sizing for operations whose batch shapes affect rounding.

    Reserve at most a quarter of the configured allowance for a batch, up to 8 GB.
    The loader and fitting loops still retry a smaller batch on actual exhaustion.
    """
    if not torch.are_deterministic_algorithms_enabled() or not gpu.uses_cuda(dev):
        return None
    total = gpu.total_memory(dev)
    share = gpu_share(total)
    return min(8_000_000_000, min(planned_free(total), total if share is None else share) // 4)


def _image_step(dev: torch.device | str, box: int) -> int:
    budget = ordered_batch_budget(dev)
    return load_step(box, gpu_free(dev) if budget is None else budget, cap=load_cap(dev))


def gpu_free(dev) -> int:
    """Memory (bytes) this process may still plan to use on dev: what the device has free, less a headroom of 10 % of
    the card (at least 1.5 GB) that is never planned for (the display, other programs, allocations that are not
    sized from free memory: a Refine3D sized from all free memory held 15.6 of 16 GB), and capped by
    CELERIS_VRAM_GB and by a shared GPU's fair share (budgets for everything this process holds)."""
    free, total = gpu.mem_get_info(dev)
    return _plan_free(dev, free, total)


def _plan_free(dev, free: int, total: int) -> int:
    """gpu_free of a device with `free` of its `total` bytes free."""
    free = max(0, free - _headroom(total))
    cap = gpu.cap_bytes(dev)
    if cap:                      # MPS only (cap_bytes is 0 on every other backend): within this process's own limit,
        # less torch's live tensors and the share the Metal driver takes beside them (MPS_DRIVER_FRAC)
        used, driver = gpu.mps_memory()
        other = max(driver - used, int(MPS_DRIVER_FRAC * cap))
        free = min(free, max(0, int(0.9 * cap) - used - other))
    cap = os.environ.get("CELERIS_VRAM_GB")
    if cap:
        free = min(free, max(0, int(float(cap) * 1e9) - gpu.memory_reserved(dev)))
    share = gpu_share(total, dev)
    if share is not None:
        free = min(free, max(0, share - gpu.memory_reserved(dev)))
    return int(free)


# GPU memory other programs hold (box_for_memory). A working box sized from free memory alone took whatever another
# program left: an InitialModel on a 24 GB card shared with other jobs (gpu_busy_ok) found 0.0 GB to plan with in its
# last stage, made its maps at 32 px instead of 96 and finished at 22.7 A where the same job with the card free gives
# about 7 A, as a normal finished job. A box that only other programs' memory keeps down is now waited for, then refused.
# Only memory nvidia-smi attributes to another process counts (gpulock's rule for a program beside a job: a compute
# process with at least FOREIGN_MIN_GB, not a desktop program, not this process or its children): memory no process
# accounts for (WSL's desktop, a driver, a container's neighbours, ROCm's hidden reserve) is never waited for, as before.
GPU_MEMORY_WAIT_S = 900.0    # the longest wait for that memory (CELERIS_GPU_MEMORY_WAIT_S; 0: refuse at once)
GPU_MEMORY_POLL_S = 10.0
_sleep, _clock = time.sleep, time.monotonic      # (box_for_memory's: a test replaces these, not the time module's)


class GpuMemoryShort(RuntimeError):
    """The working box a job needs fits the GPU but not the memory other programs leave free, and they did not free it
    within gpu_memory_wait_s: the job stops rather than work at a smaller box (a coarser Nyquist) than its GPU allows."""


def gpu_others(dev) -> tuple[float, list[str]]:
    """(bytes, ["pid 123 python (user) 20.1 GB", ...]) of GPU memory on dev that other processes hold, as nvidia-smi
    lists them (gpulock.gpu_table): compute processes with at least gpulock.FOREIGN_MIN_GB, not desktop programs, not
    this process or its children. (0, []) where that cannot be told: no nvidia-smi or no process listed (WSL), this
    process not among the listed ones (another PID namespace - a container - or CUDA MPS: its own memory would read as
    another's), a MIG slice (card-level rows may be a sibling slice's), AMD (sysfs rows), Intel (only this user's
    processes listed), the CPU, unified memory."""
    try:
        if not gpu.is_gpu(dev) or gpu.kind() == "mps":
            return 0.0, []
        from . import gpulock
        from .monitor import _children, proc_tree
        idx = gpu._index(dev).index              # (a bare "cuda": the current device, as mem_get_info reads it)
        u = gpu.uuid(0 if idx is None else idx)
        key = lambda x: str(x or "").lower().removeprefix("gpu-")      # noqa: E731 - (torch's UUID has no "GPU-")
        if not u or key(u).startswith("mig-"):
            return 0.0, []
        row = next((r for r in gpulock.gpu_table(max_age=0) if key(r.get("uuid")) == key(u)), None)
        if not row or row.get("vendor") in ("amd", "intel") or not row.get("procs"):
            return 0.0, []
        mine = set(proc_tree(os.getpid(), _children()))
        if not mine & {p.get("pid") for p in row["procs"]}:
            return 0.0, []
        held, txt = 0.0, []
        for p in sorted(row["procs"], key=lambda p: -float(p.get("mem_gb") or 0)):
            gb = float(p.get("mem_gb") or 0)
            if p.get("pid") in mine or gb < gpulock.FOREIGN_MIN_GB:
                continue
            info = gpulock._process_info(int(p["pid"]))
            if info["name"] in gpulock.DESKTOP_PROGRAMS or info["name"].startswith("nvidia-cuda-mps"):
                continue
            held += gb * 2 ** 30                 # (gpu_table: nvidia-smi's MiB / 1024; said in GB as the rest)
            txt.append(f"pid {p['pid']} {info['name']} ({info['user']}) {gb * 2 ** 30 / 1e9:.1f} GB")
        return held, txt
    except Exception:            # noqa: BLE001 - (a reading for a decision to wait: none when it cannot be had)
        return 0.0, []


def gpu_free_alone(dev, free: float) -> float:
    """A free-memory reading of dev (`free`: gpu_free's, or abinitio._free's) as it would be if the memory other
    processes hold there (gpu_others) were free - within this process's own limits (the card's headroom,
    CELERIS_VRAM_GB, a shared GPU's share: _plan_free). = free where no other process is seen."""
    held, _ = gpu_others(dev)
    if held <= 0:
        return free
    f, total = gpu.mem_get_info(dev)
    return float(max(free, min(free + held, _plan_free(dev, int(f + held), total))))


def gpu_memory_wait_s() -> float:
    """How long box_for_memory waits for other programs' memory: CELERIS_GPU_MEMORY_WAIT_S (finite, >= 0), else
    GPU_MEMORY_WAIT_S."""
    v = (os.environ.get("CELERIS_GPU_MEMORY_WAIT_S") or "").strip()
    try:
        w = float(v) if v else GPU_MEMORY_WAIT_S
    except ValueError:
        return GPU_MEMORY_WAIT_S
    return max(0.0, w) if math.isfinite(w) else GPU_MEMORY_WAIT_S


def pad2_box(b0: int, b3: float, gb: float, free: float, box_a: float, min_a: float = 0.0) -> tuple[int, bool]:
    """A Live round's working box (Params.fit_pad2_b3): b0, else the largest FFT-friendly even box below it (nice_box),
    whose padded refinement b3 x b^3 + gb GB fits free (bytes), not below the box whose Nyquist is min_a (A; 0: 64 px),
    tried last - (box, True); none down to there
    -> (that floor box, False): the round keeps the loader's pad-1 box. Fourier-cropping a round below the reference's
    resolution would throw away what it starts from; above it a padded map is the better one (pad-1 references are
    the ones the review flags)."""
    lo = 64
    if min_a > 0:
        lo = max(lo, int(math.ceil(2 * box_a / min_a / 2.0)) * 2)
    b = int(b0) - (int(b0) % 2)
    lo = min(lo, b)
    while b > lo and pad2_need(b, b3, gb) >= free:
        b -= 2
        while b > lo and not nice_box(b):                    # (FFT-friendly boxes only, down to the floor)
            b -= 2
    return b, pad2_need(b, b3, gb) < free                    # (strict, as abinitio.refine_pad)


def pad2_need(b: int, b3: float, gb: float) -> float:
    """The bytes a Live round's padded refinement plans for at working box b (pad2_box; the extraction's plan,
    pipeline_jobs.live_refine_box): b3 x b^3 + gb GB (jobs_sources.live_pad2_footprint)."""
    return b3 * float(b) ** 3 + gb * 1e9


def nice_box(b: int) -> bool:
    """An even box with no prime factor but 2, 3 and 5, 3 and 5 at most squared (picking.NICE's rule: the extraction's
    boxes, pipeline_jobs.EVEN_BOXES)."""
    if b < 2 or b % 2:
        return False
    for p in (3, 5):
        k = 0
        while b % p == 0:
            b //= p
            k += 1
        if k > 2:
            return False
    return b & (b - 1) == 0


def box_for_memory(b0: int, need, read, alone, *, smallest: int, dev, what: str, box_a: float, hint: str = "",
                   log=print) -> tuple[int, float]:
    """The largest even box <= b0 (not below smallest) whose need(b) bytes fit the free memory, and that free memory:
    (box, bytes). read() -> the free memory (in need's units); alone(free) -> that reading with the memory other
    processes hold counted free (gpu_free_alone; read only when the box would be lowered). A box below b0 that only
    other programs' memory keeps down (a larger one fits alone's reading) is not taken: the job waits until the free
    memory itself holds that box (gpu_memory_wait_s, read every GPU_MEMORY_POLL_S), then raises GpuMemoryShort with what
    holds it and how to go on (hint). A box the GPU cannot hold even alone is returned as it fits (the caller reports
    it: box_capped / working_box_cut). After a wait the allocator's limit is set again, not below what the box was
    planned with (cap_memory floor: the limit was set from the memory the others held when the job started)."""
    def fit(f):
        b = int(b0)
        while b > smallest and need(b) > f:
            b -= 2
        return b

    free = read()
    b = fit(free)
    if b >= b0:
        return b, free
    want = fit(alone(free))
    if want <= b:
        return b, free
    wait = gpu_memory_wait_s()
    nyq = lambda x: 2 * box_a / x                                   # noqa: E731

    def held_text():
        held, txt = gpu_others(dev)
        return (f"; other processes hold {held / 1e9:.1f} GB of it" if held > 0 else "") + \
            (f" ({', '.join(txt)})" if txt else "")
    if wait > 0:
        log(f"[memory] {what} {want} px needs {need(want) / 1e9:.1f} GB of GPU memory to plan with, {free / 1e9:.1f} GB "
            f"are available{held_text()}: waiting up to {wait / 60:g} min for it rather than working at {b} px "
            f"(Nyquist {nyq(b):.1f} A instead of {nyq(want):.1f} A)")
    t0 = last = _clock()
    while _clock() - t0 < wait:
        _sleep(min(GPU_MEMORY_POLL_S, max(0.0, wait - (_clock() - t0))))
        free = read()
        b = fit(free)
        if b >= want:                    # (the target kept: a reading of the others that fails is no reason to go on)
            log(f"[memory] {free / 1e9:.1f} GB of GPU memory available after {_clock() - t0:.0f} s: {what} {b} px")
            # (only after a wait: set while particles may still stream in, the limit is one word the allocator reads)
            cap_memory(dev, floor=gpu.memory_reserved(dev) + need(b) if gpu.is_gpu(dev) else 0.0)
            return b, free
        if _clock() - last >= 300:
            last = _clock()
            log(f"[memory] still waiting: {free / 1e9:.1f} GB available, {need(want) / 1e9:.1f} GB needed")
    raise GpuMemoryShort(
        f"Not enough free GPU memory: {what} {want} px (Nyquist {nyq(want):.1f} A) needs {need(want) / 1e9:.1f} GB to "
        f"plan with, {free / 1e9:.1f} GB were available" + (f" after waiting {wait / 60:g} min" if wait > 0 else "")
        + f"{held_text()}. The job stopped rather than work at {b} px (Nyquist {nyq(b):.1f} A). Free that memory (stop "
        f"the programs using the GPU, or run the job on another GPU) and run it again{hint}.")


def half_weights(b: int, device) -> torch.Tensor:
    """Weight (b//2+1,) of each column of a half spectrum in a sum over the whole spectrum, per Friedel pair: a
    column that holds both mates of its pairs counts half. That is kx = 0 and, for an even box only, the Nyquist
    column kx = b/2 (-b/2 is the same frequency); the last column of an odd box, kx = (b-1)/2, has its mates at
    -(b-1)/2 outside the half spectrum and counts whole."""
    hw = torch.ones(b // 2 + 1, device=device)
    hw[0] = 0.5
    if b % 2 == 0:
        hw[-1] = 0.5
    return hw


def add_from(dst: torch.Tensor, src: torch.Tensor, step_bytes: float | None = None) -> torch.Tensor:
    """dst += src, src on any device, at most step_bytes (REDUCE_BYTES) of it on dst's device at a time. A pass's
    per-rotation accumulators are summed on the master GPU this way: src.to(dst.device) made a whole copy beside the
    master's own (K 200, 45 rotations, box 256: 4.7 GB more than the 7.1 GB the batch was sized for, and no smaller
    batch avoids it). Slices along the first dimension; the same sums."""
    if src.ndim == 0 or (step_bytes is None and src.device == dst.device):
        return dst.add_(src.to(dst.device))
    row = max(1, src[0].numel() * src.element_size())
    n = max(1, int((REDUCE_BYTES if step_bytes is None else step_bytes) / row))
    for i in range(0, len(src), n):
        dst[i:i + n] += src[i:i + n].to(dst.device)
    return dst


def add_matmul(dst: torch.Tensor, a: torch.Tensor, b: torch.Tensor, step_bytes: float | None = None) -> torch.Tensor:
    """dst += (a @ b).float(), the product made MATMUL_BYTES (step_bytes) of rows at a time. The soft-pose M-step's
    per-rotation second-moment sum (references x oversampled pixels): made whole, the product and its float32 form
    were 1.5 x that accumulator beside it in every batch (K 200, 45 rotations, box 256: 2.2 + 4.4 GiB), which the
    batch size did not count and could not avoid. The chunk depends on the pixel count only, so a run repeats to the
    bit; against the whole product the last bits of a GEMM may differ."""
    row = b.shape[1] * (a.element_size() + 4)
    n = max(1, int((MATMUL_BYTES if step_bytes is None else step_bytes) / row))
    for i in range(0, len(a), n):
        dst[i:i + n] += (a[i:i + n] @ b).float()
    return dst


def freqs(b: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed row frequencies (b,) and column frequencies (b//2+1,), in cycles/box."""
    fy = torch.fft.fftfreq(b, d=1.0 / b, device=device)
    fx = torch.arange(b // 2 + 1, device=device, dtype=torch.float32)
    return fy, fx


def _ft_bands(src: int, dst: int) -> tuple[tuple[slice, slice], ...]:
    """Matching source and destination rows, with the even Nyquist row on the negative side."""
    if src == dst:
        return ((slice(None), slice(None)),)
    n = min(src, dst)
    p, q = (n + 1) // 2, n // 2
    return ((slice(0, p), slice(0, p)), (slice(src - q, src), slice(dst - q, dst)))


def ft_resize(ft: torch.Tensor, b_new: int) -> torch.Tensor:
    """Crop or zero-pad half spectra (..., b, b//2+1) -> (..., b_new, b_new//2+1)."""
    b = ft.shape[-2]
    if b == b_new:
        return ft
    c = min(b, b_new) // 2 + 1
    out = ft.new_zeros(ft.shape[:-2] + (b_new, b_new // 2 + 1))
    for src, dst in _ft_bands(b, b_new):
        out[..., dst, :c] = ft[..., src, :c]
    return out


def rot_grid(angles_deg: torch.Tensor, b_out: int, b_in: int) -> torch.Tensor:
    """grid_sample grid that rotates content counter-clockwise (x=col, y=row) by angle,
    about pixel b/2, reading from a (b_in/b_out)-times oversampled input."""
    dev = angles_deg.device
    c = b_out // 2
    r = torch.arange(b_out, device=dev, dtype=torch.float32) - c
    y, x = torch.meshgrid(r, r, indexing="ij")
    a = torch.deg2rad(angles_deg)[:, None, None]
    ca, sa = torch.cos(a), torch.sin(a)
    xs = ca * x + sa * y  # source = R(-a) @ (x, y)
    ys = -sa * x + ca * y
    s = b_in / b_out
    u = (xs * s + b_in // 2 + 0.5) / b_in * 2 - 1
    v = (ys * s + b_in // 2 + 0.5) / b_in * 2 - 1
    return torch.stack([u, v], dim=-1)


FINISH_BYTES = 2e9     # Classifier2D.iterate finish / _rotate_back (soft poses): working memory of one chunk of
                       # references / classes while a half set's per-rotation sums are reduced
MATMUL_BYTES = 0.25e9  # add_matmul: bytes of one row chunk of the product (its own dtype + the float32 form)
REDUCE_BYTES = 0.25e9  # add_from: bytes of another GPU's accumulator on the master at a time while a pass is summed
REFS_BYTES = 0.5e9    # Classifier2D.iterate: working memory of one class chunk while the rotated references are built
                      # (rotated images and a copy, the transform, its squared amplitudes: 8 b^2 + 28 b bh bytes a
                      # reference; the chunks' spectra are the same numbers as the whole set's)
COARSE_BYTES = 0.4e9  # Classifier2D._coarse_scores: bytes of one class chunk's first product (complex). The chunk was
                      # sized by ctx["mc"] (the soft-pose M-step's array, on the reconstruction box): 3 classes where 8
                      # fit. Class2D K 50 on 39k particles, 25 iterations on a 96 GB card, where the pass is limited by
                      # kernel launches: 39.2 / 40.9 -> 36.7 / 36.9 s; no change on a 24 GB card (80.7 / 82.7 s)
FINE_REFS_BYTES = 1.5e9  # Classifier2D._fine_refs: the fine stage's references as one table of the pass (every class at
                         # every coarse angle + fine offset) when it is at most this (and FINE_REFS_SHARE of each GPU's
                         # free memory); larger, or more table rows than the pass has pairs: built per pair as before.
                         # CELERIS_FINE_REFS_GB overrides the limit (benchmarks; 0: always per pair)
FINE_REFS_SHARE = 0.1
FINE_REFS_ROOM = 0.9          # ... past those, the table is still made when it fits in this share of the slowest GPU's
FINE_REFS_PLANNED_BYTES = 8e9  # free memory less what the batch size plans for (_batch_budget plans 0.75 of it) and is
                               # at most this (iterate, after the batch size: the run's numbers do not change)
REFINE_BYTES = 0.4e9  # Classifier2D._batch_refine: the pair temporaries of one particle chunk (~24 J b_al^2 bytes a pair)

AVERAGE_BYTES = 96    # Classifier2D.average: device bytes per particle per bm^2 at the peak - measured 74 for the
                      # shifted spectra, the 2x real image, the rotation grid and the rotated image (bm 160 - 400, 16 / 64
                      # particles, CUDA), plus the decoded images and the CTF terms. A fixed 512 at bm 320 (3.9 GB) asked
                      # for 1.7 GB more under a 9.8 GB cap and a 430 A particle's ClassAverages job failed


def average_batch(batch: int, bm: int, free: int | None) -> int:
    """Particles per step of Classifier2D.average: at most batch, within half of the free device memory (free None:
    not a GPU, batch as given); at least 8 (or batch, when smaller)."""
    if free is None:
        return int(batch)
    return int(min(int(batch), max(8, (free // 2) // (AVERAGE_BYTES * bm * bm))))


def upsample2(ft: torch.Tensor, b: int) -> torch.Tensor:
    """Half spectra at box b -> real images at box 2b (sinc interpolation)."""
    return torch.fft.irfft2(ft_resize(ft, 2 * b), s=(2 * b, 2 * b), norm="forward")


def _centered_half_indices(b: int, device: torch.device | str) -> torch.Tensor:
    """Map centered pixels to flat half-plane offsets, keeping the even Nyquist column as stored."""
    k = (torch.arange(b, device=device) - b // 2) % b
    # Negative x outside the stored half also reverses y.
    rows = torch.where(k > b // 2, (-k % b)[:, None], k[:, None])
    return rows * (b // 2 + 1) + torch.minimum(k, b - k)


def half_to_full_centered(h: torch.Tensor, b: int, *, indices=None) -> torch.Tensor:
    """Real, centro-symmetric half-plane maps (..., b, b//2+1) -> centred full plane (..., b, b); b even or odd."""
    # Amortize the index grid across planes. For a single plane keep only row indices.
    if indices is None and h.numel() >= 8 * b * (b // 2 + 1):
        indices = _centered_half_indices(b, h.device)
    if indices is not None:
        flat = h.flatten(-2)
        if gpu.uses_cuda(h.device):
            return flat.index_select(-1, indices.flatten()).unflatten(-1, (b, b))
        return flat[..., indices]
    full = h.new_empty(h.shape[:-2] + (b, b))
    full[..., : b // 2 + 1] = h
    rows = (-torch.arange(b, device=h.device)) % b
    full[..., b // 2 + 1 :] = h[..., rows, :][..., 1 : b - b // 2].flip(-1)   # (b // 2 - 1 columns even, b // 2 odd)
    return torch.fft.fftshift(full, dim=(-2, -1))


def apply_keep(x: torch.Tensor, keep) -> torch.Tensor:
    """x (n, b, b // 2 + 1) with keep applied: None (x itself), a dense mask of x's shape, or (positions, masks (k, b,
    b // 2 + 1)) for those images only. Never in place (x may be a view of the loaded store)."""
    if keep is None:
        return x
    if isinstance(keep, tuple):
        sel, m = keep[0].to(x.device), keep[1].to(x.device)
        x = x.clone()
        x[sel] = x[sel] * m
        return x
    return x * keep.to(x.device).reshape(x.shape)


def soft_circle(b: int, radius_px: float, edge_px: float, device) -> torch.Tensor:
    r = torch.arange(b, device=device, dtype=torch.float32) - b // 2
    rr = torch.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    m = torch.clamp((radius_px + edge_px - rr) / max(edge_px, 1e-3), 0, 1)
    return 0.5 - 0.5 * torch.cos(math.pi * m)



# The 3D jobs' box-edge window (image_mask_a < 0) is left out when the box is smaller than WINDOW_MIN_BOX x the
# particle, taken as the mask diameter (Params.diameter_a) / 1.25 - a Celeris Extract's mask is 1.25 x its particle
# size; an import without a particle size has 60 % of the box (1.67 x), so it has no window either. In a tight box the
# window cuts the CTF-delocalised signal that leaves the particle. HCN1 (a cryoSPARC refinement, 39,336 particles, C4, 165 A
# longest, images cropped from 256 px at 1.3 A, Reconstruct at cryoSPARC's poses, one mask per box; map-model FSC vs 5U6O
# in 4.5-3.6 A, window -> none): 198 A box (1.20 x) 0.384 -> 0.483 (corrected 4.28 -> 4.21 A), 229 A (1.39 x) 0.499
# -> 0.556 (4.14 -> 4.04), 260 A (1.58 x) 0.568 -> 0.606 (4.02 -> 4.00), 333 A (2.02 x) 0.654 -> 0.663 (3.93 -> 3.94,
# half-map band 0.287 -> 0.282); Refine3D in the 198 A box from cryoSPARC's poses 0.228 -> 0.301 (FSC 0.5 4.62 -> 4.40 A);
# beta-gal (RELION 5 tutorial job029, 319 A box, imported without a particle size: no window now) 2.910 vs 2.915 A,
# mean FSC 3.5-2.9 A 0.300 vs 0.298. 1.8 (not 1.5): the 1.58 x box still gained. Simulated (box 96 at 1.5 A, particle 110 A) at
# true poses, FSC to the truth 6-3.3 A: 0.865 -> 0.886 = relion_reconstruct's 0.886.
# The window left out of the loaded images is put back for alignment only (Classifier2D._fetch_align): in a tight box the
# alignment circle (1.5 x the particle mask radius) is wider than the box, so without it the scores saw the images'
# hard box edge. Measured with boxes cropped in real space, three disjoint subsets each, map-model vs a docked
# model; arms window / none / window in alignment only:
#   HCN1 (39,336, C4, 165 A, 5U6O) at 218 / 270 A (1.32 / 1.64 x): Refine3D global search to 8 A, all particles -
#   median angle error vs cryoSPARC 2.63 / 2.82 / 2.63 deg and 2.67 / 2.84 / 2.69 deg, share > 30 deg off 13.9 / 15.6 / 13.8 %
#   and 13.7 / 15.4 / 13.8 % (each third alike), map-model 15-8 A 0.848 / 0.847 / 0.850 and 0.848 / 0.846 / 0.849;
#   Reconstruct at cryoSPARC's poses: none above the window by 0.003 / 0.0005 (15-8 A), 0.015 / 0.005 (8-5 A); the
#   alignment-only arm is none there (Reconstruct does not align).
#   beta-gal 008 (3,965, D2, 180 A, 6CVM) at 234 / 289 A (1.30 / 1.60 x): the window does not move the poses (+-0.03 deg),
#   alignment-only ties the window (+-0.04 deg), map-model 15-8 A alignment-only >= none (+0.0005); Reconstruct none
#   better at 234 A (-0.0019 / -0.0033), equal at 289 A. InitialModel within seed noise on both.
#   Open: in the last 2-3 shells of a Fourier-cropped working box (8 A to its Nyquist) the full window's Refine3D maps
#   read 0.011-0.025 higher than the alignment-only arm's (both data sets).
#   At high resolution: LocalRefine of the HCN1 cytoplasmic region (333 A box, 1.67 x) lost to the window
#   in alignment (map-model 4.5-3.6 A 0.386 vs 0.413 without; the High resolution preset 0.465 vs 0.477), so
#   LocalRefine aligns without it (Classifier2D.align_window, set in subtract.run_local_refine); HCN1 Refine3D from
#   the same consensus ties (0.525 / 0.525 with, 0.524 without, 0.517 with it only above 8 A).
WINDOW_MIN_BOX = 1.8


def window_skipped(box_a: float, diameter_a: float) -> bool:
    """True when the box (box_a, A) is under WINDOW_MIN_BOX x the particle (the mask diameter diameter_a / 1.25): the
    loaded images of image_mask_a < 0 get no window, alignment gets it (Classifier2D._fetch_align)."""
    return diameter_a > 0 and box_a < WINDOW_MIN_BOX * diameter_a / 1.25


def edge_window(b: int, box_a: float, diameter_a: float, device) -> torch.Tensor:
    """The real-space window of image_mask_a < 0 (b x b): a soft edge from 0.85 to 1 x the box radius, or ones when the
    box is too tight for it (window_skipped)."""
    if window_skipped(box_a, diameter_a):
        return torch.ones(b, b, device=device)
    return soft_circle(b, 0.85 * b / 2, 0.15 * b / 2, device)


# Host-side per-particle state (offsets, psi, classes, CTF rows: N-long CPU tensors) is read and written through numpy:
# torch's CPU gather / scatter / elementwise ops on a few thousand elements or more go to the OpenMP thread pool, which
# on a loaded machine (other jobs on every core) waits 20-100 ms per op for its threads - per batch and per iteration
# that was most of a 2D iteration. numpy's fancy indexing is serial (us); the values are the same.
def _take(t: torch.Tensor, idx) -> torch.Tensor:
    """t[idx] for a host tensor t and host indices idx (a new tensor, as torch's advanced indexing)."""
    return torch.from_numpy(t.numpy()[np.asarray(idx)])


def _put(t: torch.Tensor, idx, v) -> None:
    """t[idx] = v for a host tensor t (v: a host tensor, array or scalar)."""
    t.numpy()[np.asarray(idx)] = v.numpy() if torch.is_tensor(v) else v


def _serial(fn, *xs, chunk: int = 1024) -> torch.Tensor:
    """fn applied to host tensors xs (same length, elementwise along dim 0) in chunks small enough that torch runs
    each chunk on the calling thread (see _take): bit-identical to fn(*xs) for elementwise fn."""
    n = len(xs[0])
    if n <= chunk:
        return fn(*xs)
    return torch.cat([fn(*(x[i:i + chunk] for x in xs)) for i in range(0, n, chunk)])


def _wls3(basis: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Weighted least squares on three basis columns: for each row y_k of y (K, n), the c minimising
    sum_i w_i (basis_i . c - y_ki)^2; basis (n, 3), w (n,) >= 0. Returns (3, K) float32. The 3 x 3 normal equations
    are summed in float64 and solved by Cramer's rule: the same bits for the same input on every call.
    torch.linalg.lstsq on the CPU (LAPACK gelsy) returned other last bits from call to call for one input, and EM
    carried them on: two Class2D runs with one seed and the same particles ended with other class images
    (tests/test_class2d_repro.py). A singular system (no weight off one line) fits nothing: zeros. On MPS (no float64)
    the sums run on the CPU and the result goes back to y's device."""
    dev = y.device
    if dev.type == "mps":
        return _wls3(basis.cpu(), w.cpu(), y.cpu()).to(dev)
    bw = basis * w[:, None]
    g = [[float(torch.sum(bw[:, i] * basis[:, j], dtype=torch.float64)) for j in range(3)] for i in range(3)]
    r = [torch.sum(y * bw[:, j], 1, dtype=torch.float64) for j in range(3)]                       # 3 x (K,)
    (a, b, c), (d, e, f), (g_, h, i) = g
    det = a * (e * i - f * h) - b * (d * i - f * g_) + c * (d * h - e * g_)
    if not math.isfinite(det) or abs(det) <= 1e-12 * max(abs(a * e * i), 1e-300):
        return torch.zeros((3, y.shape[0]), device=y.device, dtype=torch.float32)
    inv = [[e * i - f * h, c * h - b * i, b * f - c * e],
           [f * g_ - d * i, a * i - c * g_, c * d - a * f],
           [d * h - e * g_, b * g_ - a * h, a * e - b * d]]
    return torch.stack([(inv[k][0] * r[0] + inv[k][1] * r[1] + inv[k][2] * r[2]) / det for k in range(3)]).float()


def _iadd(acc: torch.Tensor, dim: int, index: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """acc.index_add_(dim, index, src) for dim 0 or the last one, the same sums in the same order on every run: on a GPU
    a product with a one-hot matrix (index_add_ adds by float atomics there, in whatever order the threads come, and
    EM amplifies the last-bit differences: a 25k set run twice with the same seed and the same subsets first differed
    in its 3rd iteration and ended with ARI 0.40). On the CPU index_add_ itself (deterministic there)."""
    if not gpu.is_gpu(acc.device):
        return acc.index_add_(dim, index, src)
    n, m = acc.shape[dim], len(index)
    oh = torch.zeros((n, m), device=acc.device, dtype=src.dtype)
    oh[index, torch.arange(m, device=acc.device)] = 1
    if dim == 0:
        acc += (oh @ src.reshape(m, -1)).view(acc.shape)
    else:
        acc += (src.reshape(-1, m) @ oh.T).view(acc.shape)
    return acc


# --------------------------------------------------------------------------- #
@dataclass
class Optics:
    voltage_kv: float
    cs_mm: float
    q0: float
    no_ctf: bool = False   # images without CTF information: CTF == 1 everywhere
    even_u4: tuple = ()    # even aberrations in the CTF phase (CtfRefine with the optics applied on the fly): the u^4
                           # terms of optics.EVEN - spherical, 4th-order astigmatism x / y, tetrafoil x / y - rad at
                           # u = s / even_s_max = 1; () none
    even_s_max: float = 0.0
    ctf_mag: tuple = ()    # (N00, N01, N10, N11): the k^4 terms of the CTF (spherical aberration, even_u4) at N k, for
                           # images resampled by optics.correct_images (on the fly: export.job_source) - their CTF is
                           # the detector's at N k, N = M^-1; the defocus term is exact already (transform_defocus)
    phase_flip: bool = False   # phase flipping only: CTF -> sign(CTF) x scale (no amplitude weighting, no Wiener
                               # terms from |CTF|: negative stain / low resolution, MotionCtf ctf "flip")
    premultiplied: bool = False   # the images were multiplied by their CTF once already (RELION 5 / TomoExtract tilt
                                  # stacks: x = w^2 P + w n): CTF -> scale x CTF^2 x exp(-B s^2 / 4), never negative - a
                                  # classification of such images then averages sum(w^2 x) / sum(w^4), not a CTF^2-filtered
                                  # average (tomo_class2d.TomoSource: scale = w's squared scale, B = its dose weight^2)
    refocus: tuple = ()    # EXPERIMENTAL (Params.refocus_a): the loaded images were multiplied by their CTF on the
                           # extracted box and then cut to a compact box and whitened (refocus_images); (table step A,
                           # g, gW): ctf_2d returns the matching transfer m / sqrt(v) (refocus_mv)

    @property
    def wavelength(self) -> float:
        v = self.voltage_kv * 1e3
        return 12.2643247 / math.sqrt(v * (1 + v * 0.978466e-6))


def quartic_phase(optics: Optics, sx: torch.Tensor, sy: torch.Tensor, th_offset=None) -> torch.Tensor:
    """The k^4 part of the CTF phase at frequencies (sx, sy) (1/A, broadcastable): -pi/2 Cs lambda^3 s^4 plus the
    even aberrations optics.even_u4, at optics.ctf_mag @ s when set. th_offset: radians added to the angle (a CTF
    expressed in a frame turned by it, ctf_2d's ang_offset_deg; the frequency is turned by it first)."""
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    if th_offset is not None and optics.ctf_mag:
        c, s_ = torch.cos(th_offset), torch.sin(th_offset)
        sx, sy = c * sx - s_ * sy, s_ * sx + c * sy
        th_offset = None
    if optics.ctf_mag:
        n00, n01, n10, n11 = (float(v) for v in optics.ctf_mag)
        sx, sy = n00 * sx + n01 * sy, n10 * sx + n11 * sy
    s2 = sx * sx + sy * sy
    out = -0.5 * math.pi * cs * lam ** 3 * s2 * s2
    if optics.even_u4:
        th = torch.atan2(sy, sx) + (0.0 if th_offset is None else th_offset)
        e = optics.even_u4
        u4 = (s2 / optics.even_s_max ** 2) ** 2
        out = out + u4 * (e[0] + e[1] * torch.cos(2 * th) + e[2] * torch.sin(2 * th) + e[3] * torch.cos(4 * th)
                          + e[4] * torch.sin(4 * th))
        if len(e) > 5:                  # 6th order (CtfRefine even_zernike 6): u^6 (1, cos / sin 2, 4, 6 th)
            u6 = u4 * s2 / optics.even_s_max ** 2
            out = out + u6 * (e[5] + e[6] * torch.cos(2 * th) + e[7] * torch.sin(2 * th) + e[8] * torch.cos(4 * th)
                              + e[9] * torch.sin(4 * th) + e[10] * torch.cos(6 * th) + e[11] * torch.sin(6 * th))
    return out


def _host_available() -> float:
    """Bytes of host RAM available for new allocations (Linux MemAvailable - within this process's cgroup memory limit
    when that is tighter: gpu._ram -, Windows, macOS, BSD; unknown -> unlimited), less what other Celeris processes in
    the same memory have reserved and not taken yet (hostmem.py: a continuous refinement's own memory still to come
    when continuous 2D sizes its next round's store)."""
    base = float("inf")
    try:
        from . import gpu
        avail, _ = gpu._ram()
        if avail > 0 or gpu.cgroup_memory() is not None:   # (0 under a cgroup limit at its end is 0, not the machine's
            base = float(max(0, avail))                    # MemAvailable)
    except Exception:
        pass
    if base == float("inf"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        base = float(line.split()[1]) * 1024
                        break
        except OSError:
            pass
    try:
        from . import hostmem
        return max(0.0, base - hostmem.others()["hold"])
    except Exception:                                # noqa: BLE001 - the ledger must never stop a job
        return base


HOST_OWN_2D_B = 5_000    # host bytes per particle a loaded particle set holds besides its spectra (reserved in the host
                         # ledger, hostmem.py): continuous 2D on 1,103,428 particles held 7.4 GB of its own (~3 GB fixed +
                         # 4 kB per particle), its store apart (simulated collection); 1.09M with the int8
                         # store on the GPU 5.6 GB; 3D jobs: Params.host_reserve_b


def pinned_bytes(nbytes: float) -> float:
    """Host memory a pinned block of nbytes takes: PyTorch's host allocator rounds every pinned block up to a power of
    two (2D's 26.2 GB square store held 34.4 GB)."""
    return float(1 << max(0, math.ceil(math.log2(max(nbytes, 1.0)))))


def square_store_place(nbytes: float, room: float, pin: bool) -> str:
    """Where the square store of nbytes goes on the host, given room bytes (0.6 x available): "pinned" when its
    pinned block (pinned_bytes) fits, "pageable" when only its own size does (no power-of-two rounding; contiguous
    runs are copied synchronously), else "disk"."""
    if nbytes > room:
        return "disk"
    return "pinned" if pin and pinned_bytes(nbytes) <= room else "pageable"


HOST_STORE_B3 = 24       # packed store of a 3D job: host bytes per working-box voxel kept free of it for the job's own
                         # box-sized volumes on the host (6-7 float32 maps at a refinement's peaks: maps, masks, the
                         # iteration's restore copies, FSC noise; 2.2-2.6 GB at box 450). Without it a box-450 Refine3D
                         # of 88,636 particles under a 15 GB limit planned 7.9 GB pinned and was killed with 0.3 GB
                         # left


def packed_host_budget(n: int, avail: float, reserve_b: float, box: int = 0) -> float:
    """Host bytes the packed store may take of avail: 0.6 x avail less the job's own memory (n x reserve_b, and with a
    working box HOST_STORE_B3 x box^3 for its box-sized volumes); the store's disc beyond what fits goes to the disk
    tier (at least 0.05 x avail stays in memory)."""
    return 0.6 * avail - n * reserve_b - HOST_STORE_B3 * float(box) ** 3


def _square_file():
    from .specstore import SquareFile        # (specstore imports engine's helpers: not at import)
    return SquareFile


def _reserve_host(clf, nbytes: float, what: str) -> None:
    """A loaded particle set's reservation in the host ledger (hostmem.py), given back with the set."""
    from . import hostmem
    tok = hostmem.reserve(nbytes, what)
    if tok is not None:
        import weakref
        clf._host_token = tok
        weakref.finalize(clf, hostmem.release, tok)


_BF_CACHE: list = []     # (table, its version, any B-factor) of the last few host CTF parameter tables


def has_bfactor(ctf_p: torch.Tensor) -> bool | None:
    """Whether any row of a host CTF parameter table (n, 6) has a B-factor, cached per table (and its in-place
    version): ctf_2d(bfactor=) then needs no test on the GPU, which waits for it once per batch. None for a table on
    a GPU."""
    if ctf_p.device.type != "cpu":
        return None
    for t_, v_, r_ in _BF_CACHE:
        if t_ is ctf_p and v_ == ctf_p._version:
            return r_
    r_ = bool((ctf_p[:, 4] != 0).any())
    _BF_CACHE[:] = [(ctf_p, ctf_p._version, r_)] + _BF_CACHE[:3]
    return r_


# ---- CTF refocusing (EXPERIMENTAL, Params.refocus_a; scripts/refocus_eval.py) ----------------
# The CTF spreads a particle's signal at frequency s by r(s) = |lambda dF s - Cs lambda^3 s^3| (A) around it, so a box
# cut close to the particle loses it (HCN1 at fixed poses, box 208 A: FSC to an independent half 4.5-4 A 0.124 vs
# 0.212 at 333 A). Multiplied by its CTF BEFORE the cut, y = W F^-1[c x], the signal is c^2 s = s / 2 - cos(2 chi) s / 2:
# the first half lies on the particle whatever the defocus, the second is spread by 2 r. Per Fourier pixel
#     E[y] = m s,  var[y] = v sigma^2,  m = c^2 Em + (1 - Em) / 2,  v = c^2 Ev + (1 - Ev) / 2,
# Em = g(2 r): the share of the particle's support that a shift by 2 r leaves inside the window (window x particle
# disc cross-correlation), Ev = gW(2 r): the window's autocorrelation (the window smooths the noise spectrum c^2).
# The stored image is y / sqrt(v) (white noise) and its CTF m / sqrt(v): at low resolution (Em = Ev = 1) the
# phase-flipped image with |c|, at high resolution sqrt(2) y with 1 / sqrt(2). Same test, box 208 A: 0.223.
REFOCUS_WINDOW = (0.85, 0.15)     # the compact box's soft circular window: flat to 0.85, zero at 1 x its radius
_refocus_cache: dict = {}


def refocus_tables(bs: int, particle_px: float, win: tuple = REFOCUS_WINDOW):
    """(W (bs, bs), g, gW): the compact box's window and the two tables at displacements 0 .. 2 bs px (step 1 px)."""
    W = soft_circle(bs, win[0] * bs / 2, win[1] * bs / 2, "cpu")
    n = 4 * bs
    pad = torch.zeros(n, n)
    pad[:bs, :bs] = W
    disc = torch.zeros(n, n)
    disc[:bs, :bs] = soft_circle(bs, min(particle_px / 2, bs / 2 - 1), 1.0, "cpu")
    fw, fd = torch.fft.rfft2(pad), torch.fft.rfft2(disc)
    g = torch.fft.irfft2(fw * fd.conj(), s=(n, n))[0, :2 * bs] / disc.sum()
    gw = torch.fft.irfft2(fw * fw.conj(), s=(n, n))[0, :2 * bs]
    return W, g.clamp(0, 1), (gw / gw[0]).clamp(0, 1)


def _refocus_lookup(table: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    r = r.clamp(0, len(table) - 1.001)
    i = r.floor().long()
    f = r - i
    return table[i] * (1 - f) + table[i + 1] * f


def refocus_mv(c: torch.Tensor, df: torch.Tensor, s: torch.Tensor, optics: Optics):
    """(m, v) of the refocused image model for the plain CTF c (n, b, bh), defocus df (A, broadcastable) at
    frequencies s (1 / A)."""
    step, g, gw = optics.refocus
    key = (id(g), str(c.device))
    tabs = _refocus_cache.get(key)
    if tabs is None:
        if len(_refocus_cache) > 16:
            _refocus_cache.clear()
        tabs = _refocus_cache[key] = (torch.tensor(g, device=c.device), torch.tensor(gw, device=c.device))
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    d = 2.0 * (lam * df * s - cs * lam ** 3 * s ** 3).abs() / step
    em, ev = _refocus_lookup(tabs[0], d), _refocus_lookup(tabs[1], d)
    c2 = c * c
    return c2 * em + 0.5 * (1 - em), (c2 * ev + 0.5 * (1 - ev)).clamp_min(1e-4)


def refocus_images(x: torch.Tensor, rows: torch.Tensor, optics_src: Optics, apix: float, bs: int, W: torch.Tensor,
                   optics: Optics, plain: bool = False, stored: bool = False) -> torch.Tensor:
    """Normalised images x (n, B, B) with CTF rows (n, 6) -> the compact, whitened spectra (n, bs, bs // 2 + 1) of
    refocus (above). optics_src: the images' own optics; optics: the same with .refocus. plain: the cut alone (W x
    the centre bs x bs; the control arm of the evaluation - its CTF is the plain one). stored: x (n, bs, bs) was
    multiplied by its CTF and cut by Extract (its setting refocus, picking.extract): windowed and whitened here."""
    B = x.shape[-1]
    lo = B // 2 - bs // 2
    if plain:
        return torch.fft.rfft2(x[:, lo:lo + bs, lo:lo + bs] * W, norm="forward")
    one = rows.clone()
    one[:, 4], one[:, 5] = 0.0, 1.0                                 # the plain CTF: no B-factor, scale 1 (they stay
                                                                    # in ctf_2d's m / sqrt(v))
    plain_o = Optics(optics_src.voltage_kv, optics_src.cs_mm, optics_src.q0, even_u4=optics_src.even_u4,
                     even_s_max=optics_src.even_s_max, ctf_mag=optics_src.ctf_mag)
    if stored:
        y = torch.fft.rfft2(x * W, norm="forward")
    else:
        fy, fx = freqs(B, x.device)
        c = ctf_2d(one, plain_o, fy, fx, B * apix, bfactor=False)
        y = torch.fft.irfft2(torch.fft.rfft2(x, norm="forward") * c, s=(B, B), norm="forward")
        y = torch.fft.rfft2(y[:, lo:lo + bs, lo:lo + bs] * W, norm="forward")
    fy, fx = freqs(bs, x.device)
    box_a = bs * apix
    sy, sx = (fy / box_a)[:, None], (fx / box_a)[None, :]
    s2 = sx * sx + sy * sy
    df = 0.5 * (rows[:, 0] + rows[:, 1])[:, None, None]
    _, v = refocus_mv(ctf_2d(one, plain_o, fy, fx, box_a, bfactor=False), df, torch.sqrt(s2), optics)
    return y * torch.rsqrt(v)


def ctf_2d(p: torch.Tensor, optics: Optics, fy: torch.Tensor, fx: torch.Tensor, box_a: float,
           ang_offset_deg: torch.Tensor | None = None, intact_first_peak: bool = False,
           bfactor: bool | None = None, *, at: torch.Tensor | None = None) -> torch.Tensor:
    """RELION-convention CTF on a half-plane grid.

    p: (n, 6) = defocusU, defocusV [A], defocus angle [deg], phase shift [deg], B-factor, scale.
    ang_offset_deg: (n,) rotation of the CTF frame (used to express a particle's CTF in a
    rotated class frame: astig angle -> angle - offset).
    intact_first_peak: 1 (times the scale and envelope) up to the first peak (RELION --ctf_intact_first_peak).
    bfactor: whether any row of p has a B-factor (has_bfactor of the table p comes from; None: tested here).
    at: optional 1D integer tensor of flat frequency indices. Returns (n, len(at)) instead of (n, ny, nx),
    selecting the geometry before forming per-particle tensors (CTF fitting uses only a narrow frequency band).
    """
    if optics.no_ctf:
        shape = (len(fy), len(fx)) if at is None else (len(at),)
        return torch.ones((p.shape[0], *shape), device=p.device)
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    k3 = math.atan(optics.q0 / math.sqrt(1 - optics.q0 ** 2))
    sy = (fy / box_a)[:, None]
    sx = (fx / box_a)[None, :]
    # Keep atan2 in the original plane layout. SIMD and scalar tails can differ by one ULP.
    s2 = sx * sx + sy * sy
    ang = torch.atan2(sy.expand_as(s2), sx.expand_as(s2))
    aberrations = bool(optics.even_u4 or optics.ctf_mag)
    if at is not None:
        s2, ang = s2.flatten()[at], ang.flatten()[at]
        if aberrations:
            flat = at.remainder(len(fy) * len(fx))
            sy, sx = sy[:, 0][flat // len(fx)], sx[0][flat % len(fx)]
    row_shape = (len(p),) + (1,) * s2.ndim
    du, dv, da, ph, bf, sc = (p[:, i].reshape(row_shape) for i in range(6))
    da = torch.deg2rad(da if ang_offset_deg is None else da - ang_offset_deg.reshape(row_shape))
    # Keep shared geometry and per-image scalars in torch. Fuse the large
    # particle-by-frequency arrays when every row shares a quartic phase.
    if (gpu.uses_cuda(p.device) and 1 << 20 <= len(p) * s2.numel() < 1 << 31
            and s2.numel() <= 65535 * 256 and not (aberrations and ang_offset_deg is not None)
            and not (optics.refocus or optics.phase_flip or optics.premultiplied)
            and p.dtype == da.dtype == ang.dtype == s2.dtype == torch.float32 and p.device == s2.device
            and not (p.requires_grad or da.requires_grad or s2.requires_grad or ang.requires_grad)
            and not torch.are_deterministic_algorithms_enabled() and os.getenv("CELERIS_CTF_PLANE") == "1"):
        if gpu.sm80_or_newer(p.device) and splat.enabled(p):
            with gpu.optional_kernel("CTF plane"):
                quartic = quartic_phase(optics, sx, sy) if aberrations else -0.5 * math.pi * cs * lam ** 3 * s2 * s2
                return splat.ctf_plane(s2, ang, quartic, du, dv, da, torch.deg2rad(ph), sc,
                                       math.pi * lam, k3, intact_first_peak, bf if bfactor is None or bfactor else None)
    # Reuse the defocus buffer for phase unless refocusing needs both.
    # Keep each multiplication and addition separately rounded.
    df = (ang - da).mul_(2).cos_()
    df.mul_(0.5 * (du - dv)).add_(0.5 * (du + dv))
    chi = math.pi * lam * df if optics.refocus else df.mul_(math.pi * lam)
    chi.mul_(s2)
    if aberrations:
        off = None if ang_offset_deg is None else torch.deg2rad(ang_offset_deg).reshape(row_shape)
        chi.add_(quartic_phase(optics, sx, sy, off))
    else:
        chi.sub_(0.5 * math.pi * cs * lam ** 3 * s2 * s2)
    chi.add_(k3).add_(torch.deg2rad(ph))
    if optics.refocus:
        m, v = refocus_mv(chi.sin_(), df, torch.sqrt(s2), optics)
        out = sc * m * torch.rsqrt(v)
    elif optics.phase_flip:
        # No flip for a failed defocus fit.
        return sc * torch.where(du + dv > 0, chi.sin_().sign_(), torch.ones_like(chi))
    elif optics.premultiplied:
        out = chi.sin_().square_().mul_(sc)
    else:
        intact = chi.abs() < 0.5 * math.pi if intact_first_peak else None
        out = chi.sin_().mul_(sc)
        if intact is not None:
            # Explicit expansion keeps the scale gradient reduction in its original dtype.
            out = torch.where(intact, sc.expand_as(out), out)
    if bool(torch.any(bf != 0)) if bfactor is None else bfactor:
        out.mul_((-bf * s2).div_(4).exp_())
    return out


# --------------------------------------------------------------------------- #
# --speed / the dashboard's and MCP's speed: sampling presets (Params fields), the same in every front end. "balanced"
# (the default) is the 2D classification job's sampling (jobs.Class2DSettings psi_factor 1, trans_div 4:
# the CLI and the job classify with the same shift steps); "fast" is coarser (~3x
# faster on large sets). "accurate" (psi 1, trans_div 4) became identical to balanced: retired, still accepted
SPEED_PRESETS = dict(fast=dict(psi_factor=1.5, trans_div=2.5), balanced=dict(psi_factor=1.0, trans_div=4.0))
SPEED_RETIRED = {"accurate": "balanced"}


def speed_preset(name: str) -> tuple[str, dict, str]:
    """(the speed used, its Params values, a one-line note or "") for a --speed / speed name; a retired name resolves
    to its replacement with a note; an unknown one raises ValueError."""
    if name in SPEED_RETIRED:
        new = SPEED_RETIRED[name]
        return new, dict(SPEED_PRESETS[new]), f"speed {name!r} is the same as {new!r} now (retired): {new} used"
    if name not in SPEED_PRESETS:
        raise ValueError(f"speed {name!r}: {' or '.join(SPEED_PRESETS)}")
    return name, dict(SPEED_PRESETS[name]), ""


TRANS_FAR_AUTO = 0.12   # trans_far_a -1: this x the mask diameter (measured: a 30 A ring for a 250 A mask)


def keeps_auto_modes(fn):
    """For a function fn(clf, ...) that fixes its first run's pose / prior mode for its later runs (clf._auto_hard /
    _auto_prior False, as ISAC, deep2D and multi-seed stability do): the classifier's automatic rules come back when
    it returns or fails - they had stayed off for good, so a Session reusing the classifier kept a subset's soft poses
    and class prior for a later classification of every particle."""
    import functools

    @functools.wraps(fn)
    def run(clf, *a, **kw):
        saved = (clf._auto_hard, clf._auto_prior)
        try:
            return fn(clf, *a, **kw)
        finally:
            clf._auto_hard, clf._auto_prior = saved
    return run


ALIGN_MODES = ("both", "rotation", "shift", "shift_membrane")


def resolve_search(p) -> None:
    """The automatic alignment-search limits of Params p, in place: max_offset_a < 0 -> diameter / 4, then
    precenter_a < 0 -> 0.15 x diameter (at most max_offset_a), trans_far_a < 0 -> TRANS_FAR_AUTO x diameter.
    Done when a Classifier2D is made, and by Session.classify when it is given new values."""
    if p.align not in ALIGN_MODES:
        raise ValueError(f"align {p.align!r}: {', '.join(ALIGN_MODES)}")
    if p.max_offset_a < 0:
        p.max_offset_a = p.diameter_a / 4
    if p.trans_far_a < 0:
        p.trans_far_a = TRANS_FAR_AUTO * p.diameter_a
    if p.precenter_a < 0:
        p.precenter_a = min(0.15 * p.diameter_a, p.max_offset_a)


def search_text(p, s: dict, n_rot: int, refine: bool) -> str:
    """One line on the alignment search an iteration runs (logged at the first and last): the shift grid around each
    particle's offset, the total offset allowed, pre-centring, and the in-plane step (coarse, refined)."""
    tg = s["tgrid"]
    nt = (len(tg) - 1) // 2
    st = float(tg[1] - tg[0]) if len(tg) > 1 else 0.0
    if p.trans_far_a > 0 and len(tg) > 1:   # a non-uniform grid: the local steps, then every 2nd step to the ring's edge
        st = float(s["tstep"])
        nl = int((torch.diff(tg) < 1.5 * st).sum()) // 2                                  # local half-width (steps)
        shift = (f"shifts +-{nl * st:.1f} A around each particle's offset in steps of {st:.2f} A and every 2nd step "
                 f"out to +-{float(tg[-1]):.1f} A (trans_far_a {p.trans_far_a:g}; {len(tg)} x {len(tg)} positions)"
                 + (f", the best refined within +-{st:.2f} A" if refine else ""))
    else:
        shift = (f"shifts +-{nt * st:.1f} A around each particle's offset in {len(tg)} x {len(tg)} steps of {st:.2f} A"
                 + (f", the best refined within +-{st:.2f} A" if refine else "") if nt else "no shift search")
    psi = 360.0 / n_rot
    rot = (f"psi step {psi:.2f} deg, refined to {psi / p.refine_split:.2f} deg" if refine else f"psi step {psi:.2f} deg")
    lim = (f"alignment at {s['res']:.1f} A (schedule {s['res_sched']:.1f} A; class resolution estimate "
           f"{s['res_est']:.1f} A + march_margin {p.march_margin:g} shells = {s['res_march']:.1f} A"
           + (f"; final passes no finer than the batches' {s['res_cap']:.1f} A" if s.get("res_cap") else "")
           + f"; max_res_a {p.max_res_a:.1f} A)")
    return (f"{shift} (total offset <= {p.max_offset_a:.1f} A"
            + (f", first visit pre-centred within {p.precenter_a:.1f} A" if p.precenter_a > 0 else "")
            + f"); {rot}; {'hard' if p.hard_pose else 'soft'} pose; {lim}")


@dataclass
class Params:
    n_classes: int = 20
    n_iter: int = 25
    diameter_a: float = 200.0
    max_res_a: float = 6.0          # final E/M-step resolution limit
    max_c64_gb: float = 0.0         # particle spectra larger than this (GB as complex64) are stored as fp16 even if they
                                    # fit (0: no limit); the 3D jobs set 1.5 to leave the GPU to their volumes
    gpu_reserve_b3: float = 0.0     # GPU memory kept free of particle spectra for later work: bytes per working-box voxel
    gpu_reserve_gb: float = 0.0     # (bm^3) plus GB. The 3D jobs keep one unpadded model's volumes twice over and 1.5 GB of
                                    # batches (jobs.session_3d): with spectra in 60 % of the free memory an 8 GB laptop
                                    # GPU had too little left for its refinement and ran out of memory
    fit_box_b3: float = 0.0         # the 3D jobs (jobs.session_3d): the working box bm is lowered (max_res_a coarser, logged,
    fit_box_gb: float = 0.0         # self.box_capped) until fit_box_b3 x bm^3 + fit_box_gb GB fit in 90 % of the master GPU's
                                    # free memory - a refinement's smallest footprint (pad 1). EMPIAR-10216 at 0.517 A/px
                                    # gave a 640 px box (Nyquist 1.03 A) and Refine3D ran out of memory on a 24 GB card
    fit_pad2_b3: float = 0.0        # a Live continuous refinement's round (jobs.session_3d): the working box is lowered
    fit_pad2_gb: float = 0.0        # first until fit_pad2_b3 x bm^3 + fit_pad2_gb GB - its refinement PADDED (pad 2) plus
    fit_pad2_min_a: float = 0.0     # the particle store - fit 90 % of the GPU memory free now (what the session's other
                                    # running jobs leave), not below the box whose Nyquist is fit_pad2_min_a (0.8 x the
                                    # round's reference resolution); no padded box down to there -> the pad-1 box below,
                                    # said in the log. During the collection a 24 GB A5000 had 6.8 GB free for a round
                                    # whose binned 384 px box fits pad 2 on the whole card: pad 1 at 364 px (pad2_box)
    nyquist_margin: float = 1.1     # max_res_a is at least this x Nyquist: 2D never classifies at Nyquist (the last shells
                                    # only carry interpolation/aliasing artefacts); 3D refinements use 1.0 (their FSC
                                    # decides; beta-gal at 3.1 A was capped by 2.2 x 1.24 A/px = 2.7 A). With bicubic
                                    # references 1.0 was still worse (beta-gal 2.38 A/px: psi 82.6 -> 81.3 %, FRC 8.18 ->
                                    # 8.54 A)
    ref_interp: str = "bilinear"    # interpolation of the class references rotated on their 2x-upsampled images each
                                    # iteration (_make_refs; the per-pair local search's stay bilinear): bicubic keeps
                                    # 0.85 of the power at 0.75-1 x Nyquist, bilinear 0.60. Beta-gal (Refine3D poses,
                                    # K 25, 2 seeds, psi within 10 deg of the 3D psi / per-class FRC): 2.38 A/px at
                                    # 5.24 A 81.0 -> 82.0 %, 8.20 -> 8.19 A; 0.885 A/px at 6 A 83.3 -> 83.2 %, 7.95 ->
                                    # 7.82 A (seed spread ~1.5 %): neutral to better. Not the default: the synthetic ab
                                    # initio from 2D classes (test_abinitio test_ab_initio_recovers_orientations) failed
                                    # in 1 of 4 runs with it (0.49 consistent orientations; bicubic in the per-pair
                                    # search too: 2 of 2), never in 9 runs with bilinear
    init_res_a: float = 30.0        # starting resolution limit (frequency marching)
    march_frac: float = 0.6         # fraction of iterations used to reach max_res
    psi_step_min: float = 2.0
    psi_factor: float = 1.0         # in-plane step = psi_factor * degrees(res / diameter)
    trans_div: float = 4.0          # translation step = res / trans_div
    psi_step_max: float = 15.0
    max_shift_a: float = 16.0       # local translation search radius around previous offset
    max_trans_half: int = 4         # cap on translation grid half-width (4 -> 9 x 9 positions)
    max_offset_a: float = -1.0      # cap on accumulated offset (-1 = diameter / 4)
    align: str = "both"             # what is aligned: both (in-plane angle and shift), rotation (shifts fixed at zero: every
                                    # particle stays at its pick; no shift grid, no pre-centring, classes not re-centred),
                                    # shift (the in-plane angle fixed at 0: one angle instead of every one), shift_membrane
                                    # (the angle fixed at the one that turns the particle's membrane normal up, source column
                                    # celMembraneNormalDeg; to the nearest angle of the search grid)
    trans_far_a: float = 0.0        # > 0: a sparse outer ring of shifts besides the local grid - every 2nd step beyond
                                    # it out to this distance (A) from each particle's offset - so that every class,
                                    # not only the one that set the offset, can reach the particle's best shift for it.
                                    # The offset is one per particle, from its best class; the local grid (+-2 steps in
                                    # the full passes) is centred on it for every class. Two look-alike classes whose
                                    # frames put the same particle ~23 A apart (a rare three-armed view and a two-armed
                                    # one centred on their own density) then score the other class off its best pose: a
                                    # cryoSPARC-classified test set (4,090 particles, its averages of the two fixed as
                                    # the only references, each particle against the other half's) separates them at
                                    # AUC 0.72 with the local grid, 0.90 with +-30 A (0.89 for a global shift search,
                                    # 0.989 at cryoSPARC's poses); K 2 from the two averages held: 63 % -> 18 % of the
                                    # two-armed view in the three-armed class. Free runs, 6 seeds: K 10 the three-armed
                                    # classes' recall / purity 0.53 / 0.48 -> 0.75 / 0.63, K 50 0.48 / 0.62 -> 0.49 /
                                    # 0.60 (the two-armed share in them ~0.25 either way); iterations 1.5-2.1 x the time.
                                    # Not the default for that. 0: off; -1: 0.12 x diameter (resolve_search)
    precenter_a: float = 0.0        # first visit of a particle: centre it within this radius on the rotational
                                    # average of the mean class before the local search (-1 = 0.15 x diameter, 0 = off).
                                    # The local window (max_shift_a) cannot reach off-centre picks: on a negative-stain set an
                                    # exhaustive E-step vs cryoSPARC's final classes drops F1 0.61 -> 0.42 at +-19 A
    # (+-38 A: 0.635; rotation step, alignment resolution and particle mask cost little)
    local_refine: bool = True       # hard pose: coarse global search at 2x the angular step, then for each particle's
                                    # best classes a local search at refine_split x finer angles and half-step shifts
                                    # around the coarse optimum; class sums by direct rotation at the fine pose. Every
                                    # iteration, not only full passes: with reseed_until 0.9, 4 seeds, single 5090,
                                    # one of our cryo sets F1/AP vs its curated set 0.507/0.434 -> 0.531/0.449 in 120 -> 61 s, a negative-stain set 0.452/0.392
                                    # -> 0.443/0.393 (seed sd 0.012) in 86 -> 52 s. Full passes only: 89 s and 69 s.
    preserve_rare: bool = False     # minority discovery profile: retain coarse contributions outside the fine
                                    # search, refine extra candidates, and validate small classes before replacing
                                    # them. More costly; validate rare recall and downstream quality on the target data.
    refine_split: int = 4           # fine angle step = coarse step / refine_split, searched over +-1 coarse step
    refine_classes: int = 2         # minimum classes per particle refined locally
    refine_classes_max: int = 4     # refine additional candidates up to this cap when the posterior is broad;
    refine_mass: float = 0.99       # target coarse class posterior mass covered by the fine search. Other classes
                                    # still contribute at their coarse pose; the M-step never renormalises top two.
    posterior_floor: float = 1e-7   # drop numerically negligible class weights, then use the same normalised
                                    # posterior for reporting, reconstruction, populations and noise estimation
    tau2_fudge: float = 2.0
    batch_per_class: int = 500      # online-EM subset size per class for the early iterations
    n_full_iter: int = -1           # final iterations over all particles (-1 = auto from N, then extended)
    full_converge: float = 0.10     # auto: add full passes while more than this fraction changes class
    max_full_iter: int = 3          # auto: the convergence extension adds full passes only while fewer than this many
                                    # were made (it does not cap the automatic schedule: 6 full passes up to 50k
                                    # particles, 3 to 500k, 2 above - _set_active). 6 doubled the time on 0.5-1.2M particles
                                    # for no measurable separation gain (one of our data sets vs its curated set F1 0.464 -> 0.469, another vs its curated set
                                    # 0.600 -> 0.611; seed noise +-0.03): what keeps changing are near-identical views
    rare_full_iter: int = 2         # auto: extra full passes allowed for a supported rare class still changing
    online_decay: float = 0.0       # online EM: running-statistics decay (0 = fresh batch each iter; 0.8 hurt)
    anneal_t0: float = 1.0          # likelihood temperature at iter 1 (1 = no annealing)
    reseed_frac: float = 0.25       # reseed classes holding < frac * N/K particles (early iters)
    reseed_patience: int = 3        # consecutive small visits before replacement; newly split classes get the same grace
    reseed_signal_nats: float = 10.0 # protect supported small classes by cross-half gain over phase-randomised copies
    reseed_signal_prob: float = 0.5 # other-half references must also prefer this class over competing classes
    reseed_signal_every: int = 5    # refresh their matched-null check at least this often (iterations)
    reseed_signal_min: int = 16     # minimum sampled hard members for a signal-based survival decision
    reseed_until: float = 0.9       # ... during the first reseed_until * n_iter iterations, never in full passes.
                                    # 0.7 left 4-7 of 50 classes empty on one of our cryo sets (they empty out once reseeding stops);
                                    # 0.9: 1-3, more distinct views. Reseeding late only below 0.02 N/K: no better
    reseed_full: bool = True        # keep reseeding during the full passes (all but the last two). Off, a class that
                                    # empties in the full passes stays empty (one of our cryo sets: pop[min] 181 -> 0 at the first
                                    # full pass, 2 empty classes per run)
    reseed_mode: str = "split"      # "split": the largest class is split along the first principal component of its
                                    # members (see _split_class); "noise": a copy of the largest class + 30 % noise.
                                    # A noise copy explains the same particles as its parent, loses, is Wiener-
                                    # filtered to a blob and dies once reseeding stops (one of our cryo sets classes 5, 6).
                                    # split + reseed_full + recenter_detrend vs the old defaults, 3 seeds, one RTX
                                    # PRO 4000: empty classes our set C 1.0 -> 0, one of our cryo sets 2.0 -> 0, tiny (< 2 % N/K) our set C
                                    # 2.3 -> 0, our set D 0.3 -> 0; F1 vs curated sets: negative stain 0.421 -> 0.428, one of our cryo sets 0.525
                                    # -> 0.527, RELION tutorial 0.845 -> 0.846; seed agreement and time unchanged
                                    # (the negative-stain set 46 s, one of our cryo sets 170 -> 178 s within its 158-201 s spread)
    center_classes: bool = True
    recenter_detrend: bool = True   # re-centre on the density after removing the best-fit plane inside the mask. A
                                    # class of a background gradient (ice / carbon edge; our set C) was being
                                    # re-centred by 40-55 A every iteration (other classes 2 A) until its particles'
                                    # offsets hit max_offset_a and it emptied; with the plane removed 4-14 A and the
                                    # edge classes persist as stable junk classes. Neutral on the curated sets.
    seed: int = 0
    batch_size: int = 0             # particles per GPU batch (0 = auto)
    polarity: int = 0               # 0 = auto-detect, +1 keep, -1 invert contrast
    march_margin: float = 0.0       # alignment (E-step) limit: shells beyond the current SSNR=1 resolution.
                                    # >0 lets alignment chase noise on low-SNR data (honeycomb attractors)
    recon_margin: float = 10.0      # class reconstruction may go this many shells further (Wiener decides)
    align_cap: bool = True          # full passes align no finer than the last online batch did (a full pass has more
                                    # particles per class, so its class SSNR - and the march - would run ahead of what one
                                    # particle's alignment supports). Off: sharper class averages on binned sets, no better
                                    # classes. A binned negative-stain set: half-set FRC 0.143 17.8 -> 15.1 A, F1 vs the
                                    # curated set 0.437-0.440 -> 0.435, time +35-45 %; on another binned set the whole
                                    # gain was reference bias (phase-randomised beyond 26 A: the same FRC). Unbinned
                                    # sets: classes the same; one of our cryo sets' FRC 10.9 -> 8.9 A at +16 % time,
                                    # not checked for bias
    polish: bool = False            # last iteration aligns out to the reconstruction limit, classes locked (sharper on
                                    # high-SNR data; scrambles poses on low-SNR data such as another set -> opt-in;
                                    # classes are converged, so noise gets one pass, not a feedback loop)
    normalize: bool = True          # per-particle background mean/std normalisation
    refocus_a: float = 0.0          # EXPERIMENTAL: compact box (A; 0 off) cut from the extracted images after
                                    # multiplying them by their CTF (refocus_images): the box, working box and 3D box
                                    # are this one, with the signal the CTF spreads beyond it kept. CELERIS_REFOCUS_PLAIN=1:
                                    # the cut alone (the evaluation's control)
    image_mask_a: float = 0.0       # soft circle applied to every particle image as it is loaded: 0 = the particle mask
                                    # (diameter_a), > 0 its diameter (A), < 0 a window at the box edge (0.85-1 x the box
                                    # radius: a real-space window; none in a box < 1.5 x the particle: edge_window). The 3D jobs use the window (and _fetch_align
                                    # for alignment): a mask at the particle size cuts away the CTF-delocalised
                                    # high-resolution signal. HCN1 (39k) at cryoSPARC's poses: 4.16 -> 3.74 A, = cryoSPARC's
                                    # own reconstruction at 3.74 A; Refine3D, RELION-scored: HCN1 4.38 -> 4.06 A (4.5 A FSC
                                    # 0.21 -> 0.50), our D2 set 5.20 -> 5.12, one of our data sets 3.38 -> 3.41, beta-gal 3.15 -> 3.19 (FSC
                                    # curves equal or higher)
    mstep_fp16: bool = True         # fp16 tensor-core M-step GEMMs
    frc_reg: bool = True            # Wiener filter from odd/even half-set FRC (not from a class's own power)
    particle_scale: bool = False    # E-step: fit a per-particle amplitude for every hypothesis (contrast varies
                                    # between particles, e.g. stain thickness); otherwise dim particles prefer dim classes.
                                    # a negative-stain set vs its curated set: single E-step recall 0.13 -> 0.28, but full runs worse (F1 0.457 -> 0.414)
    log_duplicates: bool = False    # diagnostic: log the class pairs whose odd/even halves agree across classes as well as
                                    # within them. Not used to merge: one of our data sets' distinct views (ratio 0.97-0.99) and that cryo set's
                                    # near-identical lattice classes (0.99-1.00) overlap, so no threshold separates them
    gold_standard: bool = False     # each half-set is aligned only to classes built from its own half, so the
                                    # half-set FRC (Wiener filter) cannot mistake a shared noise pattern for signal.
                                    # In practice the two half-classes drift apart and classes collapse: our set C 22 of
                                    # 50 empty, est_res 13 -> 17 A; RELION tutorial F1 0.845 -> 0.830, 4 empty
    ctf_intact_first_peak: bool = False  # CTF = 1 up to its first peak (RELION's option): low frequencies are not
                                    # down-weighted by the CTF in alignment and class sums. Neutral on beta-gal K50 (2
                                    # seeds, best-choice F1 vs our Select 0.827 / 0.826 -> 0.823 / 0.834)
    junk_classes: int = 0           # the last n of the K classes are junk decoys: rotationally averaged and low-passed
                                    # to junk_res_a every iteration, so they can only be "a featureless blob". Picks
                                    # without orientation-specific signal (dots, aggregates, ice, empty picks) may
                                    # collect there instead of building noise-attractor classes. Implies
                                    # class_by_evidence. Off: nothing goes there on real data - INX-6 230k K80 + 5:
                                    # 0.04 % of the user-rejected particles, 0 of the kept (best-choice F1 vs the
                                    # user's Select 0.868 -> 0.866, autoselect 0.841 -> 0.847); beta-gal K50 + 5: the
                                    # decoys end empty (0.827 -> 0.821). Their junk has orientation-specific signal.
                                    # K + 5 vs off, best-choice F1 / AP, seeds' mean: T20S vs cryoSPARC's refined set
                                    # 0.768 / 0.751 vs 0.773 / 0.751, beta-gal 0.903 / 0.913 vs 0.898 / 0.910, synthetic
                                    # low SNR 0.718 / 0.623 vs 0.725 / 0.640. Not tried again: a "no particle" hypothesis
                                    # (zero image, learned prior, origin/null-class) took 0.3 % of T20S's picks, 0.5 % of
                                    # beta-gal's, none of NF155's 113k nor of synthetic empty images (their pose-averaged
                                    # evidence stays above 0), F1 0.773 -> 0.773, 0.898 -> 0.897, 0.778 -> 0.784 (seed sd
                                    # 0.004), 0.725 -> 0.729. That evidence as a score: AUC 0.78 / 0.90 / 0.87 vs the
                                    # pick score's 0.70 / 0.73 / 0.74, but dropping by it before choosing classes gains
                                    # at most 0.007 with the threshold tuned on the truth; Otsu's: 0.773 -> 0.755
    junk_res_a: float = 25.0        # decoy low-pass (A)
    class_by_evidence: bool = False # hard pose: class posterior from each class's likelihood summed over the poses
                                    # searched (coarse grid) instead of its best pose, which a pattern fitted to noise
                                    # always wins somewhere; the pose stays the best one (soft pose, < 20k particles,
                                    # already compares classes this way: beta-gal 0.827 -> 0.826)
    sigma_init_factor: float = 1.0  # >1: noise inflated at the start, annealed to 1; off: hurt LoG separation
    sigma_anneal_start: int = 2
    sigma_anneal_iters: int = 15
    sigma_decay: float = 0.7        # online EM: running noise estimate = decay * old + (1 - decay) * batch
    recenter_thresh: float = 0.2    # re-centre on the centre of mass of density above this fraction of max
    solvent_flatten: bool = False   # mask each class by a soft envelope of its own density (flat solvent). Off by
                                    # default: on weak/small particles the envelope takes in the surrounding noise
                                    # and grows a honeycomb (two of our data sets); helps clean, well-separated views
    solvent_thresh: float = 0.08    # envelope core: 20 A low-passed density above this fraction of max
    solvent_dilate_a: float = 20.0  # envelope extends this far beyond the core (A)
    notch_thresh: float = 2.5       # zero Fourier pixels whose mean power is > this x their shell mean
                                    # (fixed-frame detector/extraction artefacts; 0 = off)
    noise_model: str = "coloured"   # "coloured": per-Fourier-pixel noise in the particle frame (down-weights
                                    # detector/extraction artefacts); "radial": one value per shell. Flat (white)
                                    # E-step weights agreed best with cryoSPARC's own classes in an exhaustive search,
                                    # but in full runs: a negative-stain set F1 0.442 -> 0.421 (estRes 16 -> 23 A), another set 0.451 -> 0.450,
                                    # RELION tutorial 0.849 -> 0.849 -> not kept
    init_classes: str = ""          # optional .mrc/.mrcs of starting class images (reference-based start)
    init_match: bool = False        # init_classes low-passed as the random starts (init_res_a) and each scaled to
                                    # their mean power (Class2D init_refs); off: as given, one scale for them all
    init_hold_iter: int = 0         # the init_classes classes are held for the first this many iterations: each stays
                                    # its seed image, scaled per shell to what its particles support (_held_classes),
                                    # not re-centred, never reseeded or split; 0: they evolve from the first iteration
                                    # (Class2D init_refs / init_hold_iter)
    spill_dir: str = ""             # where spectra go when they fit neither on the GPU nor in host RAM (a disk-backed
                                    # file read through the page cache; "" = $TMPDIR; several joined by os.pathsep, the
                                    # first with room; RAM file systems skipped: spill_dirs); a fast local SSD is best.
                                    # Project jobs pass the scratch folder, then the job's data folder (jobs._session)
    store_bits: int = 0             # particle spectra store: 0 = the square half spectra as fp16 / complex64 (the 2D
                                    # engine); 16 / 8 = packed (specstore.PackedSpectra): only the disc |k| <= box/2
                                    # (the half plane's corners, 21 %, are never inserted or scored in 3D), ordered
                                    # by |k|, fp16 or int8 with a per-particle, per-shell scale. CELERIS_STORE_BITS
                                    # overrides (benchmarks)
    store_res_a: float = 0.0        # packed store: in memory only the frequencies to this resolution (A), the rest of
                                    # the disc in a disk-backed file (spill_dirs) that fetches past it read (the last
                                    # reconstruction to b / 2 - 1); 0 = all in memory unless it does not fit in host RAM:
                                    # then the largest prefix that does (CELERIS_STORE_RES_A)
    store_mem_gb: float = 0.0       # packed store in host RAM: at most this many GB in memory, the rest of the disc in
                                    # the disk tier (0: as much as fits). Live's continuous refinement: LIVE_STORE_MEM_GB
    host_reserve_b: float = 0.0     # packed store in host RAM: bytes per particle kept free of it for the job's own
                                    # other host memory (the store takes at most 0.6 x available - N x this; the rest
                                    # of the disc on disk). 3D jobs: jobs.HOST_RESERVE_3D
    store_gpus: str = "auto"        # packed store on GPUs: auto = the master GPU under max_c64_gb and the reserve (as
                                    # the square store); all = shared among the job's GPUs (each its on_devices share)
                                    # when GPU_STORE_KEEP_B3 stays free on each; none = host (CELERIS_STORE_GPUS)
    hard_pose: bool | None = None   # best pose per class, soft over classes (maximum over poses); None = auto
    class_prior: bool | None = None # class populations as prior (False = uniform); None = auto
    # ---- filament segments (helical 2D; jobs.Class2D helical): the in-plane angle near the traced direction
    psi_prior_sigma_deg: float = 0.0    # Gaussian prior (deg) on each segment's in-plane angle about its filament's
                                    # direction (source column rlnAnglePsiPrior, either polarity: the class frame's
                                    # axis horizontal), 0: none. Segments without a prior are free
    psi_prior_range_deg: float = 0.0    # ... and a hard limit (deg; 0: 3 x sigma, at least two angular steps)
    membrane_psi_sigma_deg: float = 0.0 # particles picked by a membrane (source column celMembraneNormalDeg: the
                                    # membrane's outward normal in the micrograph): Gaussian prior (deg) on the in-plane
                                    # angle that puts that normal straight up in the class frame (outside up, one
                                    # polarity: period 360); 0: none. Particles without a membrane are free
    tube_mask_a: float = 0.0        # width (A) of a horizontal band the class images are masked to (the filament in
                                    # the class frame, soft 3-pixel edge) and only re-centred across; 0: none
    # auto: >= 100k particles -> hard pose + uniform prior (resists noise attractors on big low-SNR sets);
    # smaller sets -> soft marginalisation + class prior (Scheres 2012; keeps confidence informative).
    # Hard pose alone from 20k: 2.1-2.7x faster at quality within seed noise (3 seeds, K50, one RTX PRO 4000:
    # our set C 28k 88 -> 37 s, empties / agreement unchanged; the negative-stain set 30k subset F1 0.264+-0.012 -> 0.264+-0.009,
    # 46 -> 21 s); below 20k kept soft (RELION tutorial 6.8k: F1 0.845+-0.001 -> 0.841+-0.002, 43 -> 16 s)


def _ram_fs(path: str) -> bool:
    """True when path lies on a tmpfs / ramfs (a spill file there takes RAM, the thing it is meant to spare)."""
    try:
        path, best, kind = os.path.realpath(path), "", ""
        with open("/proc/mounts", encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) > 2:
                    mp = p[1].replace("\\040", " ")
                    if (path == mp or path.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best):
                        best, kind = mp, p[2]
        return kind in ("tmpfs", "ramfs")
    except OSError:
        return False


def spill_dirs(spill_dir: str = "", log=None) -> list:
    """Folders for disk-backed spectra, in order: Params.spill_dir (several joined by os.pathsep; the 3D / 2D jobs give
    the scratch folder, then the job's data folder, then $TMPDIR), else $TMPDIR - folders on a RAM file system left out
    (one workstation's /tmp is a 62 GB tmpfs: a 78 GB Refine3D spill failed there, and one that fitted would only have
    used RAM), and folders on a network file system after every local one (log: said when a configured one, the scratch
    folder, is moved back). Each spill also checks spill_room before it reserves its file."""
    ds = [d for d in (spill_dir or "").split(os.pathsep) if d.strip()] or [tempfile.gettempdir()]
    out = []
    for d in ds:
        d = os.path.abspath(os.path.expanduser(d.strip()))
        if d not in out and os.path.isdir(d) and not _ram_fs(d):
            out.append(d)
    # folders on a network file system last: a memory-mapped spill there died with SIGBUS (exit code -7) - three
    # Refine3D runs of a prospective-panel session, their disk tier in the project's data folder on the cluster's
    # BeeGFS, no scratch folder set); a page of an unlinked mapped file that has to come back over the
    # network can fail where a local disk's never does. A network folder is still used when no local one has room
    # (jobs.spill_dirs_for lists $TMPDIR after the job's folder: a local $TMPDIR now comes first)
    from .fsinfo import fs_type, on_network
    net = {d: on_network(d) for d in out}
    local = [d for d in out if not net[d]]
    if log is not None and local and out and net[out[0]]:
        log(f"[spill] {out[0]} is on a network file system ({fs_type(out[0]) or '?'}): disk-backed spectra go to a "
            f"local folder first ({local[0]}); a scratch folder on a local disk avoids this")
    return local + [d for d in out if net[d]]


def spill_room(d: str, nb: int) -> bool:
    """d's disk has room for nb more bytes and still keeps the scratch cache's reserve free (scratch.room: RESERVE_FRAC
    of the disk, at most RESERVE_MAX): a spill never fills $TMPDIR, which the GPU / host ledgers and other jobs need."""
    from .scratch import room
    return room(d) >= nb


class _LoadStopped(Exception):
    """Classifier2D.stop_loading (or the interpreter's exit) ended the loader before every particle was read (the
    loader's own signal; a wait for unread particles then raises LoadStoppedError)."""


class LoadStoppedError(RuntimeError):
    """A wait for particles a stopped load never read (Classifier2D.stop_loading): "particle loading stopped after n
    of N particles"."""


def _queue_load(items, bodies: list, stop: threading.Event, errs: list | None = None, timeout: float = 0.2,
                qu=None) -> list:
    """The multi-GPU loader's queue protocol: the calling thread (the producer) puts `items` into a queue that holds one
    item per worker; one daemon thread per body runs body(take), take() giving the next item or None (the end: return).
    Returns the workers' errors (also in `errs`, when given). A stop (`stop` set) or a worker's error ends the load:
    the other workers skip what they still take, a _LoadStopped raised inside an item only ends that item, the producer
    stops putting and drops the items not taken yet, then puts one end marker per worker. It never waits on a queue no
    live worker reads, and never drops a marker: dropping the queue's content after markers were put
    would leave a worker still in a GPU step without one, waiting in get for ever, and the producer in join - a
    stop timed just after a take, or one GPU's error among three, would hang the load instead of ending it.
    bodies and qu are parameters so that tests drive every ordering with stub items (tests/test_class2d_repro.py)."""
    import queue
    n = len(bodies)
    qu = queue.Queue(maxsize=n) if qu is None else qu
    errs = [] if errs is None else errs

    def take():
        while True:
            it = qu.get()
            if it is None:
                return None
            if not (errs or stop.is_set()):
                return it                  # (after a stop or an error: taken and skipped, so no put waits on it)

    def worker(body):
        try:
            body(take)
        except _LoadStopped:               # a stop inside an item: take (and skip) the rest until the end marker
            while take() is not None:
                pass
        except BaseException as e:  # noqa: BLE001 - returned to the producer
            errs.append(e)

    ths = [threading.Thread(target=worker, args=(b,), daemon=True) for b in bodies]
    for th in ths:
        th.start()

    def alive():
        return any(t.is_alive() for t in ths)

    def put(item, give_up) -> bool:
        while True:
            try:
                qu.put(item, timeout=timeout)
                return True
            except queue.Full:
                if give_up():
                    return False
    try:
        for it in items:
            if errs or stop.is_set() or not put(it, lambda: errs or stop.is_set() or not alive()):
                break
    finally:
        if errs or stop.is_set():          # the items nobody will process, once, before any end marker is put
            while True:
                try:
                    qu.get_nowait()
                except queue.Empty:
                    break
        for _ in ths:                      # a live worker always takes (it skips items once stopped or failed); the
            put(None, lambda: not alive())  # markers of ended workers fit (the queue holds one per worker)
        for th in ths:
            th.join()
    return errs


_LOADING: set = set()            # Classifier2D instances whose loader thread is still running
_LOADING_LOCK = threading.Lock()


def _stop_loaders_at_exit():
    """atexit: stop and join every Classifier2D loader still running. The loader is a daemon thread inside torch calls;
    left running into the interpreter's finalisation, it is ended by pthread_exit when it next takes the GIL, and that
    forced unwind through a torch call's noexcept GIL-release destructor aborts the process ("terminate called without
    an active exception", exit 134) after the script's own work has finished - a script or test that made a
    Classifier2D and ended before the load did. atexit callbacks run while threads still run normally."""
    with _LOADING_LOCK:
        live = list(_LOADING)
    if not live:                                     # (nothing to wait for; and no import at exit: `celeris
        return                                       # uninstall` has removed the package's files by then)
    for clf in live:                                 # every loader told first, then one deadline for them all
        clf._load_stop.set()
    deadline = time.monotonic() + 30.0
    for clf in live:
        clf._loader.join(max(0.0, deadline - time.monotonic()))
    from . import bgthreads                          # (joined in Python, the OS threads may still be in torch's
    bgthreads.wait_gone([clf._loader for clf in live])  # thread-local teardown: see bgthreads.wait_gone)


import atexit  # noqa: E402 - beside its one use
atexit.register(_stop_loaders_at_exit)


LOAD_GROUP = 1024   # Classifier2D's loader works on the images of several stack files at once (at least this
                    # many), sent to the GPU file by file (_on_device), and fills a pinned store by one DMA per run of
                    # rows (put_rows). Warm page cache, same node: one of our data sets of 103,606 particles in 4,998 fp16
                    # stack files (box 360, network file system; read alone 18 s) 111 -> 85 s, of which 66 s is the
                    # on-the-fly magnification correction (optics.correct_images); beta-gal 153k box 320 (local NVMe)
                    # 16.5 -> 5.4 s
NORM_MAX = 1e4          # a particle image with a value beyond this many background sd after normalisation is set to 0
                        # (corrupt slices with garbage floats, or a (nearly) constant background; real particles ~10-50)


LOAD_TEMP = 12          # float32 image-sized arrays the loader holds per image at once (the image, masked copy, its
                        # rfft, normalisation and optics temporaries), with a margin


def load_step(B: int, free_bytes: int, cap: int = 2048, floor: int = 32) -> int:
    """Images per GPU step of the loader for box B with free_bytes to plan for: at most cap, so that LOAD_TEMP
    image-sized temporaries fit. A fixed 2048 at box 800 (AAV2, EMPIAR-10202, 0.788 A/px) asked for 4.9 GB in one
    rfft2 beside a 24 GB store on a 32 GB card: out of memory, the Class2D failed. The floor (with nothing free to plan
    for) stays within gpu_free's headroom of 1.5 GB: 32 images up to box ~990, fewer above (box 1200: 21)."""
    per = B * B * 4 * LOAD_TEMP
    return int(max(load_floor(B, floor), min(cap, free_bytes // max(per, 1))))


def load_floor(B: int, floor: int = 32) -> int:
    """load_step's floor for box B: floor images, fewer where LOAD_TEMP of them would not fit gpu_free's 1.5 GB
    headroom (at least 1). The loader's out-of-memory retry halves its step down to this, not below."""
    return max(1, min(floor, int(1.5e9) // max(B * B * 4 * LOAD_TEMP, 1)))


def _load_retry(dev) -> bool:
    """Whether the loader does a group again after out of memory on dev (Classifier2D group_fit): on a GPU, where the
    images it blanks in place are its own device copies. On the CPU they can be the reader's arrays themselves (a
    float32 step from one array is not copied): a group done again would no longer see the images it blanked."""
    return gpu.is_gpu(dev)


def _grouped(chunks, n: int):
    """(rows, [image arrays]) of consecutive chunks joined until each holds >= n images (the last one fewer); the
    images stay the readers' arrays (no host copy: they go to the GPU one by one, _on_device)."""
    rows_, ims_, k = [], [], 0
    for rows, ims in chunks:
        rows_.append(np.asarray(rows))
        ims_.append(ims)
        k += len(rows)
        if k >= n:
            yield (rows_[0] if len(rows_) == 1 else np.concatenate(rows_)), ims_
            rows_, ims_, k = [], [], 0
    if rows_:
        yield (rows_[0] if len(rows_) == 1 else np.concatenate(rows_)), ims_


def _on_device(ims: list, dev, step: int):
    """The images of a _grouped group on dev, step at a time (float32): batches of exactly step images (the last
    fewer), cut across the stack files' boundaries, each sent piece by piece - never a whole stack at once (a small
    stack followed by a large one would otherwise put the large one on the GPU in one go). Compact stacks come as
    particlestore.Coded and are decoded on dev (int8 codes + two floats per image cross to the GPU; the decode is
    bit-identical to numpy's). Batches own their storage for in-place normalization."""
    parts, k = [], 0

    def joined():
        # Keep slices on the host until their final offsets are known.
        # Decode one stack at a time straight into the owned FP32 batch.
        batch = torch.empty((k, *parts[0].shape[1:]), device=dev, dtype=torch.float32)
        start = 0
        for piece in parts:
            dst = batch[start:start + len(piece)]
            if isinstance(piece, Coded):
                piece.to(dev, out=dst)
            else:
                src = torch.as_tensor(piece)
                # Keep half stacks compact during transfer.
                dst.copy_(src if src.dtype == dst.dtype else src.to(dev))
            start += len(piece)
        parts.clear()
        return batch

    for a in ims:
        i = 0
        while i < len(a):
            take = min(step - k, len(a) - i)
            parts.append(a[i:i + take])
            k, i = k + take, i + take
            if k == step:
                yield joined()
                k = 0
    if parts:
        yield joined()


LOST_MIN = 16           # _arrival_flags: a group of at least this many images, every one of them all zeros or non-finite


def _large_load(x: torch.Tensor) -> bool:
    return gpu.uses_cuda(x.device) and x.dtype == torch.float32 and x.nbytes > 512 << 20 and not x.requires_grad


def _background_split(n: int, width: int, minimum: int) -> tuple[int, int] | None:
    """Find a near-even split preserving the original CUDA mean multiplier."""
    # CUDA mean uses output count / input count, each rounded to FP32.
    # Two groups with the same row width can therefore differ by one ULP.
    def factor(rows: int) -> np.float32:
        return np.float32(rows) / np.float32(rows * width)

    target = factor(n)
    # A few rows of overlap let both reductions use the same multiplier.
    # Start the second group at a multiple of four rows for vector loads.
    size = max(minimum, (n + 1) // 2)
    sizes = range(size, min(size + 64, n))
    left = next((k for k in sizes if factor(k) == target), None)
    right = next((k for k in sizes if (n - k) % 4 == 0 and factor(k) == target), None)
    if left and right:
        return left, n - right
    return None


def _background_stats(x: torch.Tensor, bg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bound the gathered pixels without changing the loader's FFT or storage batches."""
    if (_large_load(x) and x.is_contiguous() and gpu.nvidia_arch(x.device) is not None
            and not torch.are_deterministic_algorithms_enabled()):
        # PyTorch's CUDA reduction can split a long row across blocks when
        # there are too few rows to fill the GPU. Keep both halves above
        # that threshold to preserve the FP32 reduction tree.
        minimum = gpu.reduction_min_rows(x.device)
        if len(x) >= 2 * minimum - 64 and len(x) > minimum:
            columns = bg.flatten().nonzero().flatten()
            split = _background_split(len(x), len(columns), minimum) if len(columns) else None
            if split is not None:
                end, start = split
                std, mean = [], []
                for images in (x[:end], x[start:]):
                    pixels = images.flatten(1).index_select(1, columns)
                    std.append(pixels.std(1))
                    mean.append(pixels.mean(1))
                    del pixels
                return torch.cat((std[0][:start], std[1])), torch.cat((mean[0][:start], mean[1]))
            pixels = x.flatten(1).index_select(1, columns)
            return pixels.std(1), pixels.mean(1)
    pixels = x[:, bg]
    return pixels.std(1), pixels.mean(1)


def _image_max_abs(x: torch.Tensor) -> torch.Tensor:
    """Reduce a large batch without materializing a full copy of the absolute values."""
    if _large_load(x):
        lo, hi = torch.aminmax(x.flatten(1), dim=1)
        return torch.maximum(lo.abs(), hi.abs())
    return x.flatten(1).abs().amax(1)


def _load_fft(x: torch.Tensor, box: int) -> torch.Tensor:
    """Keep normalisation batches intact. Bound the full-resolution FFT workspace before packing."""
    b = x.shape[-1]
    if (_large_load(x) and b >= 320 and b % 2 == 0 and box <= b and x.is_contiguous()
            and not torch.are_deterministic_algorithms_enabled()
            and os.environ.get("CELERIS_LOAD_FFT_TILES", "1") != "0"):
        if gpu.sm80_or_newer(x.device):
            out = x.new_empty((len(x), box, box // 2 + 1), dtype=torch.complex64)
            # About 128 MiB of source pixels per transform, with a short tail.
            step = max(1, (128 << 20) // (4 * b * b))
            for i in range(0, len(x), step):
                src, dst = x[i:i + step], out[i:i + step]
                if box == b:
                    torch.fft.rfft2(src, norm="forward", out=dst)
                else:
                    dst.copy_(ft_resize(torch.fft.rfft2(src, norm="forward"), box))
            return out
    return ft_resize(torch.fft.rfft2(x, norm="forward"), box)


def _arrival_flags(x: torch.Tensor) -> tuple[int, torch.Tensor]:
    """Count lost images and reuse the non-finite flags for blanking."""
    if _large_load(x):
        peak = _image_max_abs(x)
        bad = ~torch.isfinite(peak)
        return int(((peak == 0) | bad).sum()), bad
    v = x.flatten(1)
    bad = ~torch.isfinite(v).all(1)
    return int(((v == 0).all(1) | bad).sum()), bad


def _check_arrived(lost: int, n: int, dev):
    """Stops the load when every image of a group (the reader's >= LOAD_GROUP images from several stack files) came to
    its device as all zeros or non-finite: not a bad micrograph (its images are set to zero and counted) but a copy
    that lost them. On a workstation whose copies between GPUs returned wrong data the loader zeroed nearly every image
    and said only "too large for the store"."""
    if n >= LOST_MIN and lost == n:
        dev = torch.device(dev)
        where = f"GPU {dev.index}" if gpu.is_gpu(dev) and dev.index is not None else str(dev)
        raise RuntimeError(f"particle images came back empty after the copy to {where} (all {n} of one group zero or "
                           f"non-finite); loading stopped")


def put_rows(dst: torch.Tensor, rows, src: torch.Tensor):
    """dst[rows] = src, rows host indices. A pinned host dst and a GPU src: each run of consecutive rows is one
    asynchronous copy straight into dst (the GPU's DMA, on the current stream: synchronise before reading dst) instead
    of a copy to pageable memory and a CPU scatter - a project's particle table lists each micrograph's particles in a
    run. Otherwise (or for short runs) an ordinary indexed assignment."""
    r = np.asarray(torch.as_tensor(rows).cpu().numpy(), np.int64)
    # (not from MPS: a copy into a pinned buffer at an offset that is not a multiple of 4 bytes stops at PyTorch's
    # "Unaligned blit request" assert there - int8 spectra rows of an odd coefficient count)
    if dst.device.type == "cpu" and src.device.type not in ("cpu", "mps") and dst.is_pinned() and len(r):
        cut = np.flatnonzero(np.diff(r) != 1) + 1
        if len(cut) + 1 <= max(1, len(r) // 8):
            for a, z in zip(np.r_[0, cut], np.r_[cut, len(r)]):
                dst[int(r[a]):int(r[a]) + int(z - a)].copy_(src[int(a):int(z)], non_blocking=True)
            return
    dst[torch.as_tensor(r, device=dst.device)] = src.to(dst.device)


class _LoadProf:
    """CELERIS_PROFILE_LOAD=1: the loader's GPU-synchronised section times (s), added to its last log line."""

    def __init__(self, dev):
        self.on = os.environ.get("CELERIS_PROFILE_LOAD", "") not in ("", "0")
        self.dev, self.t, self.s = dev, time.perf_counter(), {}

    def __call__(self, name: str):
        if self.on:
            if gpu.is_gpu(self.dev):
                gpu.synchronize(self.dev)
            t = time.perf_counter()
            self.s[name] = self.s.get(name, 0.0) + t - self.t
            self.t = t

    def text(self) -> str:
        return ("; " + ", ".join(f"{k} {v:.1f}" for k, v in self.s.items())) if self.on else ""


class _LoadRate:
    """The particle loader's read speed: image bytes a source has read (sources' bytes_read, as stored on disk) over
    the time since the load started. text(): ", 412 MB/s" (", 3.2 GB at 412 MB/s" with total), "" for a source that
    does not count its bytes."""

    def __init__(self, source):
        self.source, self.t0 = source, time.perf_counter()
        self.b0 = self._bytes()

    def _bytes(self):
        b = getattr(self.source, "bytes_read", None)
        return int(b) if isinstance(b, (int, np.integer)) else None

    def text(self, total: bool = False) -> str:
        b = self._bytes()
        if b is None or self.b0 is None:
            return ""
        nb, dt = b - self.b0, max(time.perf_counter() - self.t0, 1e-6)
        if nb <= 0:
            return ""
        size = f"{nb / 1e9:.1f} GB" if nb >= 1e9 else f"{nb / 1e6:.0f} MB"
        return f", {size} at {nb / 1e6 / dt:.0f} MB/s" if total else f", {nb / 1e6 / dt:.0f} MB/s"


class _Waited:
    """An iterator that adds up the time spent waiting for its items (s)."""

    def __init__(self, it):
        self.it, self.s = iter(it), 0.0

    def __iter__(self):
        return self

    def __next__(self):
        t = time.perf_counter()
        try:
            return next(self.it)
        finally:
            self.s += time.perf_counter() - t


GPU_STORE_KEEP_B3 = 400  # Params.store_gpus all: GPU memory kept free beside the spectra, bytes per working-box
                         # voxel (+ 1.5 GB): a Refine3D of 88k particles of ours (box 360, pad 2, marginalize 4,
                         # ref_denmod) peaked at 17.7 GB (380 b^3) on a 24 GB card with the spectra in host RAM
ALIGN_MARGIN = 16   # Classifier2D._fetch_align(kmax=): shells read past the caller's band. The soft circle's spectrum
                    # (edge 0.05 x box) holds 1e-3 of its power beyond 16 shells, 4e-5 beyond 24 (box 360 / 450)
ALIGN_CIRCLE = 1.5  # Classifier2D._fetch_align: the alignment circle's radius / the particle mask radius (the default of
                    # Classifier2D.align_circle; 0 = no circle: InitialModel band high, sgd3d.HIGH_ALIGN_CIRCLE)


def _class_top_poses(ll: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Top 256 scores and winning pose per particle, in (rotation, y, x) order."""
    ty, m, n, tx = ll.shape
    if (gpu.uses_cuda(ll.device) and ll.is_contiguous() and ll.numel() >= 2**24 and ty * m * tx >= 50_000
            and not ll.requires_grad and not torch.are_deterministic_algorithms_enabled()):
        # The best 256 group maxima already supply 256 scores at least as
        # large as every omitted score. Only these groups need transposing.
        widths = (10, 5, 2, 1) if ty * m * tx >= 100_000 else (5, 2, 1)
        width = next(g for g in widths if (ty * m) % g == 0)
        groups = ll.view(-1, width, n, tx)
        rows = torch.arange(n, device=ll.device)
        for fast in (True, False):
            maxima = splat.class_group_max(groups) if fast else groups.amax((1, 3))
            chosen = maxima.T.topk(256, sorted=False).indices
            candidates = groups.permute(2, 0, 1, 3)[rows[:, None], chosen]
            top, ids = candidates.reshape(n, -1).topk(256)
            del candidates, maxima
            # A zero at the cutoff can make the sign of a group maximum
            # significant. Replay the original reduction then. Tied winners
            # still use the dense topk's choice of index.
            unique = top[:, 0] > top[:, 1]
            if fast:
                unique = unique & (top[:, -1] != 0)
            if bool(unique.all()):
                slot = ids[:, 0]
                ym = chosen[rows, slot // (width * tx)] * width + (slot // tx) % width
                return top, ((ym % m) * ty + ym // m) * tx + slot % tx
    flat = ll.permute(2, 1, 0, 3).reshape(n, -1)
    top, ids = flat.topk(min(256, flat.shape[1]))
    return top, ids[:, 0]


def _class_rows(y: torch.Tensor, phase: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack y * conj(phase) as [real, imag] and [-imag, real] for the M-step."""
    n, b, f = y.shape
    t = phase.size(1)
    if (gpu.uses_cuda(y.device) and 2**18 <= y.numel() * t < 2**30 and dtype in (torch.float16, torch.float32)
            and y.dtype == phase.dtype == torch.complex64 and y.device == phase.device
            and all(x.is_contiguous() and not (x.requires_grad or x.is_conj() or x.is_neg()) for x in (y, phase))
            and not torch.are_deterministic_algorithms_enabled() and gpu.sm80_or_newer(y.device)):
        if splat.enabled(y):
            with gpu.optional_kernel("Class2D rows"):
                return splat.class_rows(y, phase, dtype)

    # Pack before flattening to avoid another copy of the strided complex product.
    g = y.permute(1, 0, 2)[:, :, None, :] * phase.conj().T[None, None]
    g1 = torch.empty((b, n, t, 2 * f), dtype=dtype, device=y.device)
    g1[..., :f].copy_(g.real)
    g1[..., f:].copy_(g.imag)
    del g
    g1 = g1.view(b, n * t, 2 * f)
    g2 = torch.empty_like(g1)
    g2[..., :f].copy_(g1[..., f:]).neg_()
    g2[..., f:].copy_(g1[..., :f])
    return g1, g2


def _add_class_rows(dst: torch.Tensor, dim: int, rows: torch.Tensor, update: torch.Tensor) -> None:
    """Gather only after the product finishes. Packed row indices are unique."""
    if dim == 0 and gpu.uses_cuda(dst.device):
        if splat.class_add_rows(dst, rows, update):
            return
    dst.index_copy_(dim, rows, dst.index_select(dim, rows).add_(update))


def _class_numerator(
    numer: torch.Tensor, wts: torch.Tensor, marginal: torch.Tensor, phase: torch.Tensor, g1: torch.Tensor,
    g2: torch.Tensor, tile: int, scale: float,
    *, compact: bool,
) -> torch.Tensor | None:
    """Accumulate class spectra, optionally packing nonzero posterior rows.

    Each row is an independent (class, rotation) pair. Posterior weights
    are nonnegative, so a zero marginal for every particle removes the row.
    Keep the GEMM sizes, particle order and dense tail exactly as before.
    Return active rows from complete tiles for reuse in the denominator.
    """
    shifts, m, n, _ = wts.shape
    b = g1.shape[0]

    def product(weights: torch.Tensor) -> torch.Tensor:
        width = weights.shape[1]
        h = (phase @ weights.reshape(shifts, -1).to(g1.dtype)).view(2, b, width, n * shifts)
        del weights  # free the packed tile before allocating both products
        result = torch.bmm(h[0], g1)
        result.add_(torch.bmm(h[1], g2))
        del h
        return result.float().div_(scale)

    start = 0
    rows = None
    if compact and m >= 2 * tile:
        stop = m // tile * tile
        # Each nonnegative weight is bounded by its particle marginal.
        # Test that bound in the product's existing input dtype. If it
        # rounds to zero, every weight going into phase @ weights is zero.
        # The actual marginal stays untouched for the denominator and
        # class probabilities. FP32 products keep their FP32 test.
        bound = marginal[:stop].amax(dim=1)
        rows = torch.nonzero(bound.to(g1.dtype) != 0).flatten()
        if len(rows) * 4 <= stop * 3:
            start = stop
            for ids in rows.split(tile):
                if not len(ids):
                    continue
                # Discard padded results before scattering unique destinations.
                packed = F.pad(ids, (0, tile - len(ids))) if len(ids) < tile else ids
                _add_class_rows(numer, 1, ids, product(wts.index_select(1, packed))[:, :len(ids)])
    for i in range(start, m, tile):
        numer[:, i:i + tile] += product(wts[:, i:i + tile])
    return rows if start else None


def _class_denominator(
    dm2: torch.Tensor, marginal: torch.Tensor, ctf2: torch.Tensor, rows: torch.Tensor | None, tile: int,
) -> None:
    """Reuse the numerator's active rows, retaining its untested tail."""
    m, n = marginal.shape
    tail = m % tile
    # Very short or narrow products can select a different cuBLAS reduction.
    # Keep large output panels and short particle sums, with enough skipped
    # rows to pay for the gather and scatter. Never pad the reduction axis.
    # Even FP16 widths can also switch reduction order with the row count.
    stable_width = marginal.dtype == torch.float32 or n % 2 == 1
    if rows is not None and stable_width and 32 <= n <= 160 and ctf2.size(1) >= 16384:
        count = len(rows) + tail
        padded = (count + 1023) // 1024 * 1024
        if not count:
            return
        if 4 * padded <= m:
            if tail:
                rows = torch.cat((rows, torch.arange(m - tail, m, device=rows.device)))
            ids = F.pad(rows, (0, padded - count))
            update = marginal.index_select(0, ids) @ ctf2
            _add_class_rows(dm2, 0, rows, update[:count])
            return
    dm2.add_(marginal @ ctf2)


class Classifier2D:
    def __init__(self, source, prm: Params, devices=None, log=print):
        """source: object with N, box, apix, ctf (N x 6), optics, chunks() -> (rows, images)
        and optionally polarity_hint (+1 protein white / -1 protein dark). devices: default the backend's default one
        (asked here, not at import: importing this module must not start the GPU backend - the dashboard imports it)."""
        self.p, self.optics, self.log = prm, source.optics, log
        self.devs = [torch.device(d) for d in (devices if devices is not None else (gpu.default(),))]
        self.devs = gpu.one_gpu_if_broken(self.devs, log)      # (copies between them that return wrong data: one GPU)
        self.dev = self.devs[0]  # master device: references, reconstruction
        for d in self.devs:
            cap_memory(d)
        self.N, B, apix = source.N, source.box, source.apix
        self.B_src, self._refocus = B, None
        bs = 2 * int(round(prm.refocus_a / apix / 2)) if prm.refocus_a > 0 else 0
        if 16 <= bs < B and not (self.optics.no_ctf or self.optics.phase_flip or self.optics.premultiplied):
            from dataclasses import replace
            W, g, gw = refocus_tables(bs, prm.diameter_a / 1.25 / apix)
            plain = os.environ.get("CELERIS_REFOCUS_PLAIN", "") == "1"
            opt = self.optics if plain else replace(self.optics, refocus=(float(apix), tuple(g.tolist()), tuple(gw.tolist())))
            self._refocus = dict(bs=bs, W=W, src=self.optics, plain=plain, stored=False)
            self.optics = opt
            log(f"[load] EXPERIMENTAL compact box {bs} px ({bs * apix:.0f} A) cut from the {B} px images "
                + ("as they are (control)" if plain else "after multiplying by their CTF (refocus_a)"))
            B = bs
        stored = getattr(source, "refocused", None)       # an Extract with refocus: CTF-multiplied, compact as stored
        if stored and self._refocus is None:
            from dataclasses import replace
            W, g, gw = refocus_tables(B, prm.diameter_a / 1.25 / apix)
            self._refocus = dict(bs=B, W=W, src=self.optics, plain=False, stored=True)
            self.optics = replace(self.optics, refocus=(float(apix), tuple(g.tolist()), tuple(gw.tolist())))
            log(f"[load] EXPERIMENTAL: images refocused by their Extract / Polish job (window {stored.get('window')} x the "
                f"box): windowed and whitened as loaded")
        elif stored:
            raise ValueError("refocus_a: these particles were refocused by their Extract job already (set it to 0)")
        self.B_full, self.apix_full = B, apix
        self.box_a = B * apix
        self.rng = torch.Generator(device="cpu").manual_seed(prm.seed)
        torch.manual_seed(prm.seed)
        self._auto_full, self._auto_iter = prm.n_full_iter < 0, prm.n_iter < 0
        self._auto_hard, self._auto_prior = prm.hard_pose is None, prm.class_prior is None

        # never classify right at Nyquist: the last shells only carry interpolation/aliasing artefacts
        lim = 2 * prm.nyquist_margin * apix
        if prm.max_res_a < lim - 1e-6:
            log(f"[res] --max-res {prm.max_res_a:.1f} A is at Nyquist ({2 * apix:.1f} A); using {lim:.1f} A")
            prm.max_res_a = lim
        # working (maximum) box: Nyquist at max_res, even, never above the input box
        bmax = int(math.ceil(2 * self.box_a / prm.max_res_a / 2.0)) * 2 + 4
        self.bmax = min(B, bmax + (bmax % 2))
        # box_capped (loaded box, working box, GB to plan with, cause): cause "padded_round" (a Live round cropped to
        # refine padded beside the session's other jobs), "in_use" (the loader's cap: memory held now) or "gpu" (the
        # loader's cap, no larger box on the card alone) - refinecore.box_capped_summary, jobs_refine3d._round_cropped
        self.box_capped = None
        if prm.fit_pad2_b3 > 0 and gpu.is_gpu(self.dev):  # (a Live round: the box its padded refinement fits now)
            b0 = self.bmax
            free2 = 0.9 * gpu_free(self.dev)
            b2, fits = pad2_box(b0, prm.fit_pad2_b3, prm.fit_pad2_gb, free2, self.box_a, prm.fit_pad2_min_a)
            if fits and b2 < b0:
                self.bmax = b2
                prm.max_res_a = 2 * self.box_a / b2
                self.box_capped = (b0, b2, round(free2 / 1e9, 1), "padded_round")
                log(f"[load] working box {b2} px instead of {b0} (Nyquist {prm.max_res_a:.2f} A instead of "
                    f"{2 * self.box_a / b0:.2f} A) so that this round's refinement runs padded in the "
                    f"{free2 / 1e9:.1f} GB of GPU memory there is to plan with now; a later round with more free "
                    f"memory works at a larger box")
            elif not fits:
                log(f"[load] even at {b2} px (Nyquist {2 * self.box_a / b2:.2f} A) this round's refinement does not fit "
                    f"padded in the {free2 / 1e9:.1f} GB of GPU memory there is to plan with now: it refines without "
                    f"padding (pad 1) and is flagged; a later round with more free memory refines padded")
        if prm.fit_box_b3 > 0 and gpu.is_gpu(self.dev):   # (3D: the box the GPU can hold at its smallest footprint)
            b0, dev_ = self.bmax, self.dev
            need = lambda b: prm.fit_box_b3 * float(b) ** 3 + prm.fit_box_gb * 1e9     # noqa: E731
            # (memory other programs hold is waited for, then refused: box_for_memory)
            self.bmax, free = box_for_memory(
                b0, need, lambda: 0.9 * gpu_free(dev_),
                lambda f: 0.9 * gpu_free_alone(dev_, f / 0.9), smallest=64, dev=dev_,
                what="the particles' working box", box_a=self.box_a, log=log)
            if self.bmax < b0:
                prm.max_res_a = 2 * self.box_a / self.bmax
                loaded = self.box_capped[0] if self.box_capped else b0     # (the box before a Live round's crop)
                alone = fit_working_box(loaded, prm.fit_box_b3, prm.fit_box_gb,   # (the card to itself: no larger)
                                        0.9 * planned_free(gpu.total_memory(dev_)))
                card = alone <= self.bmax
                self.box_capped = (loaded, self.bmax, round(free / 1e9, 1), "gpu" if card else "in_use")
                log(f"[load] GPU memory: {free / 1e9:.1f} GB to plan with -> working box {self.bmax} px instead of {b0} "
                    f"(Nyquist {prm.max_res_a:.2f} A instead of {2 * self.box_a / b0:.2f} A): a 3D refinement's volumes at "
                    f"{b0} px would not fit (max_res_a / box_px can only lower it further; a GPU with more free memory "
                    f"raises it)")
        self.apix_max = self.box_a / self.bmax
        self.radius_a = prm.diameter_a / 2
        resolve_search(prm)
        self._mdt = mstep_dtype(prm.mstep_fp16, self.dev)
        # per-particle metadata/state lives on the host; batches are shipped to whichever GPU is free
        self.ctf_p = torch.as_tensor(np.asarray(source.ctf), dtype=torch.float32)

        nsh = self.bmax // 2 + 1
        fy, fx = freqs(self.bmax, self.dev)
        self.shell_max = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long().clamp_(max=nsh - 1)
        self.nsh = nsh
        self.polarity_hint = getattr(source, "polarity_hint", None)
        self.source_kind = getattr(source, "kind", None)   # "celeris": a project job's stack, white as written
        # polarity auto on files read directly reads them again (released once decided)
        self._contrast_src = source if self.source_kind != "celeris" and not prm.polarity else None
        # filament segments: the class-frame in-plane angle each one's traced direction asks for (mod 180; NaN: none).
        # particle = shift(rot_psi(class)), RELION's 3D psi of the axis = psi_prior: the axis lies along x in the class
        # frame at psi = -psi_prior (helspectra turns a segment's spectrum by psi_prior - 90 to put it vertical)
        self.psi_target = None
        self.psi_period = 180.0
        parts = getattr(source, "parts", None)
        # the odd / even half set of each particle (the FRC regulariser's, gold_standard's): index parity, but for
        # filament segments every filament in one half (filament.parts_halves). Overlapping segments share pixels, and
        # consecutive rows of one filament in opposite halves made the half-set FRC of pure-noise segments (boxes 9 % of
        # their length apart) read the resolution limit: nothing regularised the classes
        self.half_of = None
        if parts is not None and "rlnHelicalTubeID" in parts:
            from .filament import parts_halves
            h_ = parts_halves(parts, box_a=float(getattr(source, "box", 0) or 0) * float(getattr(source, "apix", 0) or 0))
            if h_ is not None and len(h_) == source.N:
                self.half_of = np.asarray(h_, np.int64)
                log(f"[2d] filament segments: half sets by filament ({int((h_ == 0).sum()):,} / {int((h_ == 1).sum()):,})")
        if prm.psi_prior_sigma_deg > 0 and parts is not None and "rlnAnglePsiPrior" in parts:
            self.psi_target = torch.as_tensor(np.remainder(-parts["rlnAnglePsiPrior"].to_numpy(np.float64), 180.0),
                                              dtype=torch.float32)
            log(f"[2d] in-plane angles within {prm.psi_prior_sigma_deg:g} deg (sigma) of each segment's filament "
                f"direction, either polarity")
        elif prm.membrane_psi_sigma_deg > 0 and parts is not None and "celMembraneNormalDeg" in parts:
            # the normal n lies at n - psi in the class frame (particle = rot_psi(class)); up = -90 deg (y down)
            self.psi_target = torch.as_tensor(np.remainder(parts["celMembraneNormalDeg"].to_numpy(np.float64) + 90.0,
                                                           360.0), dtype=torch.float32)
            self.psi_period = 360.0
            log(f"[2d] in-plane angles within {prm.membrane_psi_sigma_deg:g} deg (sigma) of the membrane's normal "
                f"pointing up: outside up")
        self.membrane_normal = (torch.as_tensor(np.array(parts["celMembraneNormalDeg"].to_numpy(np.float64)), dtype=torch.float32)
                                if parts is not None and "celMembraneNormalDeg" in parts else None)
        if prm.align in ("shift", "shift_membrane"):
            if self.psi_target is not None:
                raise ValueError(f"align {prm.align} fixes the in-plane angle: it cannot be combined with a filament or "
                                 "membrane_psi_sigma_deg prior on it - use align both or rotation, or no prior")
            if prm.align == "shift_membrane":
                if self.membrane_normal is None:
                    raise ValueError("align shift_membrane: these particles have no membrane normals (pick them with "
                                     "Pick membrane, then Extract)")
                nn = int(torch.isnan(self.membrane_normal).sum())
                if nn:
                    log(f"[warn] align shift_membrane: {nn} of {len(self.membrane_normal)} particles have no membrane "
                        "normal; their in-plane angle is fixed at 0")
        self._load(source)
        self.offsets = torch.zeros(self.N, 2)  # (x, y) in A, model shift t
        self.psi = torch.zeros(self.N)
        self.cls = torch.zeros(self.N, dtype=torch.long)
        self.maxprob = torch.zeros(self.N)
        self.loglik = torch.zeros(self.N)
        self.nsig = torch.zeros(self.N, dtype=torch.long)
        self.seen = torch.zeros(self.N, dtype=torch.bool)
        self._polarity_done = False
        self.stop_requested = False  # set from another thread: finish the current iteration, then return
        # a job's record of its last iteration (lastiter.py): with keep_iteration_state set, iterate leaves each
        # completed iteration's per-particle state (active rows, class -1 unvisited, psi, offsets, maxprob) in
        # iteration_state (with a host copy of its classes), which the job's snapshot thread writes to disk; ~13 MB for 355k
        # particles and K 50
        self.keep_iteration_state = False
        self.iteration_state = None
        self.stopped = False
        self.init_images = None  # optional (k, bmax, bmax) starting classes for the next run()
        self.notch = None        # (bmax, bmax//2+1) 0/1 mask of fixed-frame artefact pixels
        self._set_active(None)

    def _set_active(self, active):
        """Restrict classification to host indices `active` (None = all) and reset the run state.
        The loaded spectra are shared, so repeated runs on subsets (deep2D rounds) cost no I/O."""
        p = self.p
        if p.align in ("shift", "shift_membrane") and self.psi_target is not None:   # (a mode given after loading -
            raise ValueError(f"align {p.align} fixes the in-plane angle: it cannot be combined with a filament or "
                             "membrane_psi_sigma_deg prior on it - use align both or rotation, or no prior")   # Session.classify)
        self.active = torch.arange(self.N) if active is None else torch.as_tensor(np.asarray(active), dtype=torch.long)
        self.active_mask = torch.zeros(self.N, dtype=torch.bool)
        self.active_mask[self.active] = True
        self.Na = len(self.active)
        if self._auto_full:  # full passes are what costs time on big data sets
            p.n_full_iter = 6 if self.Na <= 50_000 else 3 if self.Na <= 500_000 else 2
        if self._auto_iter:  # big data sets get more (cheap) online-EM iterations
            p.n_iter = 25 if self.Na <= 100_000 else 40
        big = self.Na >= 100_000
        if self._auto_hard:
            p.hard_pose = self.Na >= 20_000
        if self._auto_prior:
            p.class_prior = not big
        self.offsets[self.active] = 0
        self.seen[self.active] = False
        self.S_num = self.S_den = self.S_pop = None  # running (online-EM) sufficient statistics, class frame
        self.S_numh = self.S_denh = None              # the same per half-set (gold-standard alignment)
        self.classes_h = None                         # (2, K, bm, bh) half-set classes (gold-standard)
        self._last_enc = float('nan')
        self._last_nbad, self._bad_logged = 0, False
        self._small_visits = torch.zeros(p.n_classes, dtype=torch.long)
        self._signal_cache = {}
        self._signal_failed = -10 ** 9                # (a failed check defers the next one within this run only)
        self._signal_deferred = False
        self.rare_diagnostics = []
        self._last_protected = 0
        self.prior = torch.full((p.n_classes,), 1.0 / p.n_classes, device=self.dev)
        self.class_res = torch.full((p.n_classes,), float(p.init_res_a))
        # per-particle class posterior (marginal over poses) of the last pass that saw the particle
        self.cpost = torch.zeros((self.N, p.n_classes), dtype=torch.float16)
        self.est_res = p.init_res_a
        self.align_cap = None
        self.history = []

    # ------------------------------------------------------------------ data
    def _load(self, source):
        """Start streaming particles in the background: normalise, mask, FFT, Fourier-crop to bmax and
        store fp16/complex64 spectra (master GPU if they fit, else pinned host RAM). Stack files are read
        in random order, so the particles available at any moment are a random sample; classification
        starts once a first batch is in and only full passes wait for the rest."""
        B, bm = self.B_full, self.bmax
        bh = bm // 2 + 1
        c64 = self.N * bm * bh * 8
        free = gpu_free(self.dev) if gpu.is_gpu(self.dev) else 0
        reserve = self.p.gpu_reserve_b3 * bm ** 3 + self.p.gpu_reserve_gb * 1e9
        if free and reserve:
            if free - reserve < 0.6 * free:
                self.log(f"[load] {reserve / 1e9:.1f} of {free / 1e9:.1f} GB free GPU memory kept for the {bm} px "
                         f"volumes and batches")
            free = max(0.0, free - reserve)
        limit = self.p.max_c64_gb * 1e9 if self.p.max_c64_gb else float("inf")
        self._packed = None
        bits = int(os.environ.get("CELERIS_STORE_BITS", "") or self.p.store_bits or 0)
        if bits:
            return self._load_packed(source, bits, free, reserve, limit)
        if c64 < 0.35 * free and c64 <= limit:
            self.half, where = False, self.dev
        elif ordered_batch_budget(self.dev) is not None:
            # Memory pressure may move spectra off device, never round them to fp16.
            self.half, where = False, torch.device("cpu")
        elif c64 / 2 < 0.6 * free and c64 / 2 <= limit:
            self.half, where = True, self.dev
        else:
            self.half, where = True, torch.device("cpu")
        self.store_scale = float(B)  # forward-FFT coefficients ~ 1/B for unit-variance images: keeps fp16 O(1)
        nb = c64 // 2 if self.half else c64
        shape = (self.N, bm, bh, 2) if self.half else (self.N, bm, bh)
        self._spill = None
        own_b = max(float(self.p.host_reserve_b or 0.0), HOST_OWN_2D_B)
        place, held = "gpu", 0.0
        if where.type == "cpu":
            pin = gpu.is_gpu(self.dev)
            place = square_store_place(nb, 0.6 * _host_available(), pin)
            held = pinned_bytes(nb) if place == "pinned" else nb if place == "pageable" else 0.0
        _reserve_host(self, held + self.N * own_b, f"{self.N:,} particles' square store ({place})")
        if place == "disk":
            # too big for RAM as well: a disk-backed array (the OS keeps what fits in its page cache). Under a memory
            # limit (specstore._drop_pages) a specstore.SquareFile instead: not mapped, no page cache kept (the mapped
            # array's cache counted against the limit and stayed resident while the job's own memory was swapped)
            from .specstore import SquareFile, _drop_pages, reserve_spill, spill_discard, spill_map, spill_unlink
            drop = _drop_pages()
            dirs = spill_dirs(self.p.spill_dir, self.log)
            fd, self._spill = reserve_spill(dirs, nb, "celeris_", ".f16" if self.half else ".c64", mapped=not drop)
            self.log(f"[load] {self.N} particles' spectra ({nb / 1e9:.0f} GB) do not fit in GPU or host memory: kept "
                     f"in a disk-backed file in {os.path.dirname(self._spill)} "
                     + ("(under a memory limit: read past the page cache)" if drop else "(read through the page cache)"))
            if drop:
                try:
                    self.data = SquareFile(self._spill, fd, shape)    # (fd closed with it)
                finally:
                    spill_unlink(self._spill)  # space freed with the store (its open descriptor keeps the file alive)
                self._spill_arr = None
            else:
                # "r+", not "w+": that truncates the file and gives the blocks reserved above back to the disk
                try:
                    arr = spill_map(self._spill, fd, dtype=np.float16 if self.half else np.complex64, shape=shape)
                finally:
                    spill_discard(self._spill, fd)  # space is freed when the array is (the mapping keeps the file alive)
                self.data = torch.from_numpy(arr)
                self._spill_arr = arr
        else:
            self.data = torch.empty(shape, dtype=torch.float16 if self.half else torch.complex64, device=where,
                                    pin_memory=place == "pinned")
        self._load_state()
        kind = ("fp16 " if self.half else "") + ("on " + str(where) if gpu.is_gpu(where) else
                                                 f"in a disk-backed file in {os.path.dirname(self._spill)} (larger "
                                                 f"than RAM; slower passes)" if self._spill else "in pinned host RAM"
                                                 if place == "pinned" else "in host RAM (not pinned: its pinned block, "
                                                 f"{pinned_bytes(nb) / 1e9:.1f} GB, does not fit)")
        self.log(f"[load] streaming {self.N} particles, box {B} -> working box {bm} ({self.apix_max:.3f} A/px), "
                 f"spectra {kind} ({nb / 1e9:.1f} GB)")
        self._loader = threading.Thread(target=self._load_worker, args=(source,), daemon=True)
        with _LOADING_LOCK:                          # registered before it runs: atexit sees it from the start
            _LOADING.add(self)
        from . import bgthreads                      # (also its OS thread's teardown waited for at exit, after it
        bgthreads.watch(self._loader, self._load_stop.set)   # left _LOADING: bgthreads.wait_gone)
        self._loader.start()
        self._load_before_use()

    def _load_state(self):
        self.flip = False
        self._loaded = {}                 # load sequence number of each group of images -> its host indices
        self._pool_target = 0             # _sample: active particles in its pool (a prefix of the load order)
        self._n_loaded = 0
        # per particle: its spectrum written (self.data is torch.empty: an unwritten row is whatever the allocator left
        # there - NaN / inf in fp16 - so _fetch never reads one; a refinement started right after load() did)
        self._row_loaded = torch.zeros(self.N, dtype=torch.bool)
        self.nonfinite = []               # host indices of particles whose images had NaN / inf (blanked)
        self._load_lock = threading.Condition()
        self._load_stop = threading.Event()
        self._load_err = None
        self._load_t0 = time.time()

    def _load_packed(self, source, bits: int, free: float, reserve: float, limit: float):
        """_load with the packed store (Params.store_bits; specstore.PackedSpectra): where its memory part goes -
        the master GPU (auto: under the GPU limit, as the square store), every GPU of the job (store_gpus all), pinned
        host RAM - and how much of the disc stays in memory (store_res_a, else all of it that fits in 60 % of the
        available host RAM; the rest on disk)."""
        from .specstore import PackedSpectra, disc_order, host_tier_bytes, packed_bytes
        B, bm = self.B_full, self.bmax
        self.half, self.data, self._spill = True, None, None
        self.store_scale = float(B)
        res_a = float(os.environ.get("CELERIS_STORE_RES_A", "") or self.p.store_res_a or 0)
        mode = (os.environ.get("CELERIS_STORE_GPUS", "") or self.p.store_gpus or "auto").lower()
        k_mem = self.box_a / res_a if res_a > 0 else None
        if k_mem is not None and k_mem >= bm // 2:
            k_mem = None
        # (no stored-disc limit: a store to 0.7 x the last round's resolution, zeros beyond, broke the continuous
        # refinement's per-particle scales - 5 / 50 / 95 % 0.31 / 1.00 / 1.84 against 0.71 / 1.00 / 1.26 - and every
        # round came out worse, 4.49 / 4.30 / 4.18 / 4.07 A after 3.92 A, simulated collection attempt 3;
        # the fetches past the memory tier read the disk tier's bands instead)
        cap_gb = float(os.environ.get("CELERIS_STORE_MEM_GB", "") or self.p.store_mem_gb or 0)
        per = packed_bytes(bm, bits, k_mem)
        total = self.N * per
        mem = "host"
        if mode != "none" and gpu.is_gpu(self.dev):
            if total < 0.6 * free and total <= limit:
                mem = "gpu"
            elif mode == "all":                  # max_c64_gb not applied: room kept for a refinement at pad 2
                share = total / len(self.devs)
                keep = GPU_STORE_KEEP_B3 * bm ** 3 + 1.5e9
                if all(share + keep < 0.9 * gpu_free(d) for d in self.devs):
                    mem = "shards" if len(self.devs) > 1 else "gpu"
        own_b = max(float(self.p.host_reserve_b or 0.0), HOST_OWN_2D_B)
        avail = _host_available()
        box_ = bm if self.p.host_reserve_b else 0           # (3D: its box volumes too; others HOST_OWN_2D_B)
        budget = packed_host_budget(self.N, avail, own_b, box_)
        cap = cap_gb * 1e9
        if cap > 0:
            budget = min(budget, cap)
        # what the memory tier to radius k takes of host RAM: its pinned pieces rounded up to a power of two
        # (specstore.host_tier_bytes; PackedSpectra pins them when the job has a GPU)
        _, r_, _ = disc_order(bm)
        pin_ = gpu.is_gpu(self.dev)

        def host_of(k):
            f = len(r_) if k is None else int(torch.searchsorted(r_, torch.tensor([float(k)]), right=True)[0])
            return host_tier_bytes(self.N, f, bm // 2 + 1, bits, pin_)
        if mem == "host" and k_mem is None and host_of(None) > budget:
            # the whole disc does not fit in host RAM (or store_mem_gb): its largest prefix that does, the rest on disk
            room = max(budget, min(0.05 * avail, cap or float("inf")))
            lo, hi = 1.0, float(bm // 2)
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if host_of(mid) <= room else (lo, mid)
            k_mem = lo
        dirs = spill_dirs(self.p.spill_dir, self.log) if k_mem is not None else []
        self._packed = PackedSpectra(self.N, bm, bits, self.store_scale, k_mem, mem, self.devs, dirs, log=self.log)
        _reserve_host(self, (self._packed.host_bytes if mem == "host" else 0.0) + self.N * own_b
                      + HOST_STORE_B3 * float(box_) ** 3,
                      f"{self.N:,} particles' packed store ({mem})")
        self._load_state()
        sq = self.N * bm * (bm // 2 + 1) * 4
        self.log(f"[load] streaming {self.N} particles, box {B} -> working box {bm} ({self.apix_max:.3f} A/px), "
                 f"spectra {self._packed.describe()} (square fp16 store: {sq / 1e9:.1f} GB)")
        self._loader = threading.Thread(target=self._load_worker, args=(source,), daemon=True)
        with _LOADING_LOCK:                          # registered before it runs: atexit sees it from the start
            _LOADING.add(self)
        from . import bgthreads                      # (also its OS thread's teardown waited for at exit, after it
        bgthreads.watch(self._loader, self._load_stop.set)   # left _LOADING: bgthreads.wait_gone)
        self._loader.start()
        self._load_before_use()

    def stop_loading(self, timeout: float | None = None):
        """Stop the background loader (the particles read so far stay usable) and wait up to `timeout` s for it to
        end. Also called for every running loader when the interpreter exits (_stop_loaders_at_exit)."""
        stop = getattr(self, "_load_stop", None)
        if stop is not None:
            stop.set()
        th = getattr(self, "_loader", None)
        if th is not None and th is not threading.current_thread():
            th.join(timeout)

    def _load_worker(self, source):
        try:
            self._load_worker_body(source)
        finally:
            with _LOADING_LOCK:
                _LOADING.discard(self)

    def _load_worker_body(self, source):
        stop = self._load_stop
        try:
            B, bm = self.B_src, self.bmax
            dev = self.dev
            rf = self._refocus
            src_box_a = B * self.apix_full
            r = torch.arange(B, device=dev, dtype=torch.float32) - B // 2
            rr = torch.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
            rad_px = self.radius_a / self.apix_full
            if self.p.image_mask_a < 0:
                mask = edge_window(B, src_box_a, self.p.diameter_a, dev)
            else:
                mask = soft_circle(B, (self.p.image_mask_a / 2 / self.apix_full) if self.p.image_mask_a else rad_px,
                                   0.05 * B, dev)
            bg = rr > rad_px
            if bg.sum() < 0.05 * B * B:  # mask fills the box: normalise on the outer ring instead
                bg = rr > 0.8 * (B / 2)
            # optics a CtfRefine applies on the fly (sources: export.job_source): odd phase and magnification taken out
            # of every image as it is read - the corrections the "stacks" CtfRefine writes into its own stacks
            fix = getattr(source, "optics_fix", None)
            if fix is not None:
                from .optics import correct_images
                fix_g = torch.as_tensor(np.asarray(source.optics_fix_group, np.int64))
            stream = gpu.stream(dev)
            next_log = [0]
            # the other GPUs of the job that load beside the master (CELERIS_LOAD_GPUS=1: the master alone)
            extra = [d for d in self.devs[1:] if gpu.is_gpu(d)] if (
                self._packed is not None and gpu.is_gpu(dev) and os.environ.get("CELERIS_LOAD_GPUS", "") != "1") else []
            with gpu.use(dev), gpu.on_stream(stream):
                # float16 stacks come as float16 and go to the device as they are (half the bytes, no conversion
                # on the reader threads), then to float32 there: the same values
                kw16 = {"native16": True} if getattr(source, "NATIVE16", False) else {}
                if os.environ.get("CELERIS_READ_THREADS"):          # reader threads (default the source's: 8)
                    kw16["threads"] = int(os.environ["CELERIS_READ_THREADS"])
                waits = _Waited(_grouped(source.chunks(shuffle_seed=self.p.seed, **kw16), LOAD_GROUP))
                rate = _LoadRate(source)
                lp = _LoadProf(dev)
                step = _image_step(dev, B) if gpu.is_gpu(dev) else 2048
                if step < 2048:
                    self.log(f"[load] {step} images per GPU step (box {B})")
                def group(seq, rows, imgs, dev, stream, step, lp, mask, bg, W):
                    """One group of images (number seq in the reader's order) through the loader on dev: to the
                    device, optics, normalisation, FFT, store. Returns the images it blanked with their warnings, which
                    publish commits (group_fit may do the group again before that)."""
                    pk = self._packed
                    rows_t = torch.as_tensor(rows, device=self.data.device) if pk is None else None
                    lp("other")
                    lost, blanked = 0, []
                    # zip retains its last tuple, including the original image batch.
                    starts = iter(range(0, len(rows), step))
                    for x in _on_device(imgs, dev, step):
                        i = next(starts)
                        if stop.is_set():
                            raise _LoadStopped()
                        lp("to GPU")
                        missing, bad = _arrival_flags(x)
                        lost += missing
                        if bool(bad.any()):  # one NaN image turns every class average into NaN: blank it, count it
                            x[bad] = 0.0
                            blanked.append((torch.as_tensor(rows[i:i + step])[bad.cpu()],
                                            f"[load] warning: {int(bad.sum())} particle images with NaN / inf values, "
                                            f"set to zero (the micrographs they were cut from are broken)"))
                        if fix is not None:
                            g_ = fix_g[torch.as_tensor(rows[i:i + step])]
                            x = torch.cat([correct_images(x[k:k + 256], fix, src_box_a, g_[k:k + 256])
                                           for k in range(0, len(x), 256)])
                        normalize = self.p.normalize and not (rf is not None and rf["stored"])
                        if normalize:
                            sd, mean = _background_stats(x, bg)
                            x.sub_(mean[:, None, None]).div_(sd.clamp_min(1e-6)[:, None, None])
                            # corrupt values (EMPIAR-10180's deposited stacks: 6 of 139,520 slices hold garbage floats up
                            # to ~1e34 among normal pixels) or a (nearly) constant background (sd ~0) leave the normalised
                            # image astronomically large but finite: the int8 store kept such rows and every second moment
                            # overflowed float32 (the fp16 store had dropped them as inf). Blank it, count it
                            blank = _image_max_abs(x) > NORM_MAX   # (a stack's own units do not matter)
                            if bool(blank.any()):
                                x[blank] = 0.0
                                blanked.append((torch.as_tensor(rows[i:i + step])[blank.cpu()],
                                                f"[load] warning: {int(blank.sum())} particle images with values beyond "
                                                f"{NORM_MAX:g} background sd after normalisation (corrupt values in the stack "
                                                f"or a (nearly) constant background), set to zero"))
                        if rf is not None:
                            rr_ = self.ctf_p[torch.as_tensor(rows[i:i + step])].to(dev)
                            ft = torch.cat([refocus_images(x[k:k + 256], rr_[k:k + 256], rf["src"], self.apix_full,
                                                           rf["bs"], W, self.optics, rf["plain"],
                                                           rf["stored"])
                                            for k in range(0, len(x), 256)])
                            ft = ft_resize(ft, bm)
                        else:
                            # Only a normalized batch is guaranteed to be a private tensor.
                            x = x.mul_(mask) if normalize and mask.dtype == x.dtype else x * mask
                            ft = _load_fft(x, bm)
                        del x
                        lp("FFT")
                        if pk is not None:
                            ok = pk.put(torch.as_tensor(rows[i:i + step]), ft)
                            del ft
                            lp("store")
                            if not bool(ok.all()):
                                bad = (~ok).cpu()
                                blanked.append((torch.as_tensor(rows[i:i + step])[bad],
                                                f"[load] warning: {int(bad.sum())} particle images too large for the store "
                                                f"after normalisation (a blank background?), set to zero"))
                            continue
                        if self.half:
                            ft = torch.view_as_real(ft * self.store_scale).half()
                            # an image whose background is (nearly) constant - a box over a micrograph's blank
                            # edge - is divided by a ~0 standard deviation and overflows fp16 to inf: one such row
                            # made EMPIAR-10180's mean map NaN (Modes3D's automatic mask came out empty)
                            bad = ~torch.isfinite(ft).flatten(1).all(1)
                            if bool(bad.any()):
                                ft[bad] = 0.0
                                blanked.append((torch.as_tensor(rows[i:i + step])[bad.cpu()],
                                                f"[load] warning: {int(bad.sum())} particle images too large for float16 "
                                                f"after normalisation (a blank background?), set to zero"))
                        if self._spill is None:
                            put_rows(self.data, rows[i:i + step], ft)
                        else:
                            self.data[rows_t[i:i + step]] = ft.to(self.data.device)
                        del ft
                        lp("store")
                    _check_arrived(lost, len(rows), dev)
                    if stream is not None:
                        stream.synchronize()  # rows are only published once their spectra are written
                    return blanked

                def publish(seq, rows, blanked):
                    """A loaded group's blanked images and warnings committed, its rows published (never retried)."""
                    for rows_b, msg in blanked:
                        self.nonfinite.append(rows_b)
                        self.log(msg)
                    with self._load_lock:
                        self._loaded[seq] = torch.as_tensor(rows)
                        self._row_loaded[torch.as_tensor(rows)] = True
                        self._n_loaded += len(rows)
                        self._load_lock.notify_all()
                        if self._n_loaded >= next_log[0]:
                            self.log(f"[load] {self._n_loaded}/{self.N} particles "
                                     f"({since(self._load_t0):.0f}s{rate.text()})")
                            next_log[0] += max(50_000, self.N // 10)

                def group_fit(seq, rows, imgs, dev, stream, step, *rest):
                    """group(); out of GPU memory, the group done again with half the images per step (its images
                    are still on the host, its rows not published yet), down to load_floor(B); at the floor the error
                    is raised. Returns the step it ended with. No cache release here: other threads (the
                    classification, the other GPUs' loaders) may be computing; the allocator gives its cached blocks
                    back itself before it reports out of memory, and the failed step's tensors are freed when the
                    except block ends."""
                    while True:
                        try:
                            blanked = group(seq, rows, imgs, dev, stream, step, *rest)
                            break
                        except Exception as e:           # noqa: BLE001 - only out of memory is retried
                            if not (gpu.is_oom(e) and _load_retry(dev)) or step <= load_floor(B):
                                raise
                        new = max(step // 2, load_floor(B))
                        self.log(f"[load] out of GPU memory at {step} images per GPU step: loading again with {new}")
                        step = new
                    publish(seq, rows, blanked)
                    return step

                if len(extra) == 0:
                    for seq, (rows, imgs) in enumerate(waits):
                        if stop.is_set():
                            raise _LoadStopped()
                        step = group_fit(seq, rows, imgs, dev, stream, step, lp, mask, bg,
                                         None if rf is None else rf["W"].to(dev))
                else:
                    # the job's other GPUs load too (packed store only: every worker writes its own rows): a thread per
                    # GPU takes the next group. On-the-fly optics (a fitted magnification: ~45 FFTs per image) made the
                    # load of 868k box-400 particles 534 s on the master alone with three more GPUs idle
                    def body(d):
                        def run(take):
                            st = gpu.stream(d)
                            with gpu.use(d), gpu.on_stream(st):
                                sp = _image_step(d, B)
                                m_, b_ = mask.to(d), bg.to(d)
                                w_ = None if rf is None else rf["W"].to(d)
                                while (g_ := take()) is not None:
                                    sp = group_fit(g_[0], g_[1], g_[2], d, st, sp, _LoadProf(d), m_, b_, w_)
                        return run

                    self.log(f"[load] {1 + len(extra)} GPUs load the images")
                    errs = _queue_load(((seq, rows, imgs) for seq, (rows, imgs) in enumerate(waits)),
                                       [body(d) for d in [dev] + extra], stop)
                    if errs:
                        raise errs[0]
                    if stop.is_set() and self._n_loaded < self.N:
                        raise _LoadStopped()
            if self._packed is not None:                 # (a write error a network file system kept back: now)
                self._packed.sync()
            self.log(f"[load] all {self.N} particles loaded in {time.time() - self._load_t0:.1f}s ({waits.s:.0f} s "
                     f"of it waiting for the stacks to be read{rate.text(total=True)}){lp.text()}")
        except _LoadStopped:       # stop_loading: a later wait for unread particles says so (_load_failure)
            self._load_err = LoadStoppedError(f"particle loading stopped after {self._n_loaded} of {self.N} particles")
        except BaseException as e:  # surfaced in the main thread by _wait_loaded
            self._load_err = e
        finally:
            with self._load_lock:
                self._load_lock.notify_all()

    def _await_progress(self, observed: int) -> None:
        # A group could have been published between testing the rows and
        # entering the condition. Never sleep through that notification.
        with self._load_lock:
            if self._n_loaded == observed and self._load_err is None:
                self._load_lock.wait(timeout=0.5)  # also recheck unexpected thread exits

    def _load_failure(self) -> Exception:
        """The exception a wait for particles that will not come raises: a stopped load's own LoadStoppedError (its
        text), else "particle loading failed" from the loader's error."""
        e = self._load_err
        if isinstance(e, LoadStoppedError):
            return LoadStoppedError(str(e))
        err = RuntimeError("particle loading failed")
        err.__cause__ = e
        return err

    def _ended_early(self) -> Exception:
        """The exception for a loader found ended with the particles still missing: its own error when it set one (it
        does before it ends, so a waiter that saw no error and then the thread ended reads it again here - a stopped
        load said "loader stopped early" instead of LoadStoppedError when it ended between the two checks), else the
        generic one."""
        if self._load_err is not None:
            return self._load_failure()
        return RuntimeError("particle loader stopped early")

    def _load_before_use(self):
        """A device two threads may not share (gpu.shared_by_threads: MPS): every particle loaded before the
        constructor returns, so no GPU work of the caller runs beside the loader's."""
        if not all(gpu.shared_by_threads(d) for d in self.devs):
            self.log("[load] On this GPU the particles are loaded before the work starts.")
            self._wait_loaded(self.N)

    def _wait_loaded(self, n: int):
        """Block until at least n particles are available (n >= N waits for everything)."""
        n = min(n, self.N)
        t0 = time.perf_counter()
        self._raise_write_error()
        while (observed := self._n_loaded) < n:
            if self._load_err is not None:
                raise self._load_failure()
            if not self._loader.is_alive() and self._n_loaded < n:
                raise self._ended_early()
            self._await_progress(observed)
        if time.perf_counter() - t0 > 1:
            self.log(f"[load] waited {time.perf_counter() - t0:.1f}s for {n} particles")

    def _raise_write_error(self):
        """The disk-backed spectra failed to reach their disk (specstore.SpillWriteError at the end of the load): raised
        to every waiter, also after every row was published (the rows' values cannot be trusted)."""
        from .specstore import SpillWriteError
        if isinstance(self._load_err, SpillWriteError):
            raise self._load_err

    def _wait_rows(self, idx):
        """Block until the particles idx (host indices) are loaded: self.data rows the loader has not written yet are
        uninitialised memory. The 2D engine only reads loaded particles (_pool); refine_particles & co. read any."""
        self._raise_write_error()
        rows = torch.as_tensor(idx).reshape(-1).cpu()
        t0 = time.perf_counter()
        observed = self._n_loaded
        while not bool(self._row_loaded[rows].all()):
            if self._load_err is not None:
                raise self._load_failure()
            if not self._loader.is_alive() and not bool(self._row_loaded[rows].all()):
                raise self._ended_early()
            self._await_progress(observed)
            observed = self._n_loaded
        if time.perf_counter() - t0 > 1:
            self.log(f"[load] waited {time.perf_counter() - t0:.1f}s for {len(rows)} particles still loading")

    def _pool(self, limit: int | None = None) -> torch.Tensor:
        """Host indices of the active particles in load order - the reader's groups of stack files (in the order of
        Params.seed) by sequence number, not by when they were published - as far as loaded without a gap; limit: the
        first `limit` of them."""
        act, parts, n, seq = self.active_mask.numpy(), [], 0, 0
        while limit is None or n < limit:
            with self._load_lock:
                rows = self._loaded.get(seq)
            if rows is None:
                break
            rows = rows.numpy()
            parts.append(rows[act[rows]])
            n, seq = n + len(parts[-1]), seq + 1
        pool = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        return torch.from_numpy(pool if limit is None else pool[:limit])

    def _sample(self, n: int) -> torch.Tensor:
        """Random sample of n active particles that does not depend on the loader's timing: drawn (self.rng) from a
        pool = the first L active particles in load order, L = max(n, the last call's L + n / 4) - grown by the calls,
        not the clock - and all of them after a full pass. Waits only for that prefix. The pool of loaded-so-far
        particles it replaces made the early subsets, and so the classes, depend on I/O timing: a 25k cryo set run
        twice with seed 0 agreed on 1.4 % of its particles (ARI 0.25)."""
        n = min(n, self.Na)
        self._pool_target = L = min(self.Na, max(n, self._pool_target + n // 4))
        t0 = time.perf_counter()
        observed = self._n_loaded
        pool = self._pool(L)
        while len(pool) < L:
            if self._load_err is not None:
                raise self._load_failure()
            if not self._loader.is_alive():
                pool = self._pool(L)
                if len(pool) < L:
                    raise self._ended_early()
                break
            self._await_progress(observed)
            observed = self._n_loaded
            pool = self._pool(L)
        if time.perf_counter() - t0 > 1:
            self.log(f"[load] waited {time.perf_counter() - t0:.1f}s for the first {L} particles")
        return _take(pool, torch.randperm(len(pool), generator=self.rng)[:n])

    def _fetch(self, idx: torch.Tensor, dev, b: int, kmax: float | None = None) -> torch.Tensor:
        """Particle spectra (complex64) for host indices idx, on device dev, cropped to box b. kmax (cycles per box):
        the caller uses no frequency beyond it - a packed store (store_bits) then reads and sends only those (zeros
        beyond); the square store ignores it."""
        if self._n_loaded < self.N:     # still streaming: wait for these rows (3D code reads any particle at once)
            self._wait_rows(idx)
        if getattr(self, "_packed", None) is not None:
            x = self._packed.get(idx, dev, b, kmax)
            if self.flip:
                x = -x
            if self.notch is not None:
                x = x * ft_resize(self.notch.to(x.device)[None], b)[0]
            return x if getattr(self, "_null_phase", None) is None else self._null_phase(idx, x)
        d = self.data
        # An even crop (every value of box b comes from the stored box: no zero padding) is cut first - in the gather
        # when the store is on the GPU - so the conversions below work on box b, not on the whole stored spectra
        # (score_poses' chunks: 3.8 of 7.6 GB at a CB1 Refine3D's peak). The same values: ft_resize's crop, element by
        # element.
        h = b // 2 if b < d.shape[1] and b % 2 == 0 else 0

        def crop(t):
            return torch.cat((t[:, :h, :h + 1], t[:, -h:, :h + 1]), 1)
        if gpu.is_gpu(d.device):
            ii = idx.to(d.device)
            x = torch.cat((d[ii, :h, :h + 1], d[ii, -h:, :h + 1]), 1) if h else d[ii]
        elif self._spill is not None and isinstance(d, _square_file()):
            x = d.crop(idx, h) if h else d[idx]     # (on disk under a memory limit: only the crop's rows of ky read)
        elif len(idx) > 1 and int(idx[-1]) - int(idx[0]) == len(idx) - 1 and bool((idx[1:] > idx[:-1]).all()):
            x = d[int(idx[0]):int(idx[-1]) + 1]      # a run of particles (refinements go in order): a view of the
                                                     # pinned store, copied asynchronously (a gather is pageable)
        else:
            x = d[idx]
        x = x.to(dev, non_blocking=True)
        if h and x.shape[1] != b:
            x = crop(x)
        if self.half:
            x = torch.view_as_complex(x.float()) / self.store_scale
        if self.flip:
            x = -x
        if self.notch is not None:
            nt = self.notch.to(x.device)
            x = x * (crop(nt[None])[0] if h else nt)
        x = ft_resize(x, b)
        return x if getattr(self, "_null_phase", None) is None else self._null_phase(idx, x)

    def _read_ahead(self, idx: torch.Tensor, b: int):
        """The square store on disk under a memory limit (specstore.SquareFile, read past the page cache): start reading
        what _fetch(idx, ., b) will read (_run_pass: the next batch while this one is on the GPU). Only once every row
        is loaded (a read ahead of a row the loader has not written would be kept)."""
        d = self.data
        if self._spill is None or not isinstance(d, _square_file()) or self._n_loaded < self.N:
            return
        d.prefetch(idx, b // 2 if b < d.shape[1] and b % 2 == 0 else 0)

    def _fetch_align(self, idx: torch.Tensor, dev, b: int, kmax: float | None = None,
                     keep: torch.Tensor | None = None) -> torch.Tensor:
        """_fetch for alignment: images loaded without the particle mask (image_mask_a != 0, the 3D jobs: they
        reconstruct from the unmasked images, as RELION does) get a soft circle here, at box b, 1.5 x the particle mask
        radius (self.align_circle, default ALIGN_CIRCLE; 0: no circle): neighbours and solvent far from the particle
        do not enter the scores, the delocalised high-resolution signal near it does; in a box too tight for the
        loader's window (window_skipped) the window too. RELION-scored vs the window alone / the particle mask: HCN1
        4.06 vs 4.01 / 4.11 A (4.5 A FSC 0.50 / 0.50 / 0.41), our D2 set 5.12 (5 A 0.122 / 0.091 / 0.130), one of
        our data sets 3.41 vs 3.38 / 3.35 (4 A 0.545 / 0.550 / 0.546). kmax: the caller's band (cycles per box); the
        images are read to kmax + ALIGN_MARGIN shells, as the circle mixes neighbouring frequencies
        (tests/test_specstore.py: the band's values within ~1e-3 of the full read's power). keep (n, b, b // 2 + 1):
        coefficients set to 0 before the circle (refine_particles' held-out sectors: the circle mixes neighbouring
        frequencies, so a held-out coefficient would otherwise reach the searched ones); the caller zeroes them after
        it too. keep may also be (positions, masks): masks for those images of the batch only (apply_keep)."""
        x = self._fetch(idx, dev, b, None if kmax is None else kmax + ALIGN_MARGIN)
        x = apply_keep(x, keep)
        if not self.p.image_mask_a:
            return x
        win = (self.p.image_mask_a < 0 and window_skipped(self.box_a, self.p.diameter_a)
               and getattr(self, "align_window", True))       # LocalRefine sets align_window False (subtract.py)
        circ = float(getattr(self, "align_circle", ALIGN_CIRCLE))   # 0: none (InitialModel band high)
        if circ <= 0 and not win:
            return x
        key = (b, str(x.device), win, circ)
        m = getattr(self, "_align_masks", {}).get(key)
        if m is None:
            m = (soft_circle(b, circ * self.radius_a / (self.box_a / b), 0.05 * b, x.device) if circ > 0
                 else torch.ones(b, b, device=x.device))
            if win:
                m = m * soft_circle(b, 0.85 * b / 2, 0.15 * b / 2, x.device)    # the window the loader left out
            self._align_masks = {**getattr(self, "_align_masks", {}), key: m}
        real = torch.fft.irfft2(x, s=(b, b), norm="forward")
        del x                         # the fetched spectrum need not live beside the forward FFT's output
        real.mul_(m)
        return torch.fft.rfft2(real, norm="forward")

    def ensure_polarity(self, n_wait: int = 20000):
        """Decide the contrast once per loaded dataset, before particle data is used. Everything that reads
        particles without starting a 2D run (ab initio from a restored 2D result) must call this: a negative-stain
        stack (a negative-stain set) used as stored gives a 3D map with dark protein."""
        if not self._polarity_done:
            self._wait_loaded(n_wait)
            self._check_polarity(self.polarity_hint)
            self._polarity_done = True

    def _check_polarity(self, hint):
        """Protein must be white. Files read directly (not a project's stack): decided as ImportParticles decides it
        (importparticles._flip_sign on 2,000 of its active particles' images, read again unmasked: the loaded spectra are
        masked to the particle, which hides the background and the particle's outer edge), refused when undetermined.
        --invert / --no-invert (polarity) override."""
        force = self.p.polarity
        if force:
            flip, self._contrast_src = force < 0, None
            how = "forced"
        elif getattr(self, "source_kind", None) == "celeris":
            # a project's own stack: Extract cut it out with the protein white (dark particles inverted as they were
            # cut, picking.extract; imports read in place carry their sign). Not guessed: the centre-ring test inverted
            # good cryo stacks (T20S barrels; crowded or off-centre picks), and a stack extracted with the wrong dark
            # setting is fixed by extracting again, or by invert yes
            flip, how = False, "as written by Celeris (protein white: dark particles are inverted when extracted)"
        else:
            # (not the centre (0.6 R) against a ring at R of the loaded Wiener average: a hollow capsid's
            # wall sits in the ring, and a large particle's undershoot reads as its contrast)
            from .importparticles import _flip_sign, contrast_numbers
            src = getattr(self, "_contrast_src", None)
            info = {}
            if src is None or not hasattr(src, "_read"):
                dark, info["reason"] = None, "this source's images cannot be read again"
            else:
                # 2,000 of the engine's own sample of its active particles (the draw the earlier test made: later
                # samples, and so the classes, stay what they were)
                rows = np.sort(np.asarray(self._sample(20000).cpu())[:2000])
                dark = _flip_sign(src, rows, float(self.radius_a), info)
            if dark is None:
                raise ValueError(f"[polarity] the protein contrast could not be decided from the data "
                                 f"({info.get('reason') or 'no rule'}"
                                 + (f"; {contrast_numbers(info)}" if info.get("rule") else "") + "): set it - --invert "
                                 "(protein dark in the files) or --no-invert (protein white); Contrast invert / keep "
                                 "on the page")
            flip, self._contrast_src = dark, None                   # (decided once per loaded set)
            how = f"auto ({info['rule']}: {contrast_numbers(info)}"
            how += f"; metadata: {hint})" if hint else ")"
        self.flip = flip
        self.log(f"[polarity] {how}: {'inverting to make protein white' if flip else 'protein already white'}")

    def _find_notch(self):
        """Fourier pixels whose mean power across particles is far above their shell average are artefacts
        fixed in the micrograph frame (detector/gain stripes, extraction): real particle signal is spread
        evenly over a shell by random in-plane orientations. Aligning on them turns noise picks into
        hexagonal 'honeycomb' classes, so they are zeroed in every particle (alignment and averages)."""
        self._notch_done = True
        if self.p.notch_thresh <= 0:
            return
        P = self._initial_noise()
        sh = self.shell_max
        rad = self._shell_mean(P, sh)
        ratio = P / rad[sh].clamp_min(1e-30)
        bad = (ratio > self.p.notch_thresh) & (sh >= 2) & (sh <= self.bmax // 2 - 1)
        if bad.any():
            self.notch = (~bad).float()
            fy, fx = freqs(self.bmax, self.dev)
            where = [f"({int(fy[r])},{int(fx[c])}) {float(ratio[r, c]):.1f}x {self.box_a / float(sh[r, c]):.1f}A"
                     for r, c in torch.nonzero(bad)[:6].tolist()]
            self.log(f"[notch] {int(bad.sum())} artefact Fourier pixels zeroed: " + ", ".join(where))

    def _initial_noise(self) -> torch.Tensor:
        """Mean power spectrum of (up to 20k) loaded particles -> initial per-shell noise."""
        sub = self._sample(20000)
        acc = torch.zeros((self.bmax, self.bmax // 2 + 1), device=self.dev)
        for j in range(0, len(sub), 2048):
            acc += (self._fetch(sub[j:j + 2048], self.dev, self.bmax).abs() ** 2).sum(0)
        return acc / len(sub)

    def _shell_mean(self, m2d: torch.Tensor, shell: torch.Tensor, weight=None) -> torch.Tensor:
        w = torch.ones_like(m2d) if weight is None else weight
        num = _iadd(torch.zeros(self.nsh, device=self.dev), 0, shell.flatten(), (m2d * w).flatten())
        den = _iadd(torch.zeros(self.nsh, device=self.dev), 0, shell.flatten(), w.flatten())
        return num / den.clamp_min(1e-12)

    def _sigma_factor(self, it):
        p = self.p
        a = np.clip(1.0 - (it - p.sigma_anneal_start) / max(p.sigma_anneal_iters, 1), 0.0, 1.0)
        return 1.0 + (p.sigma_init_factor - 1.0) * a

    # ------------------------------------------------------------- schedule
    def _iter_settings(self, it: int) -> dict:
        p = self.p
        n_march = max(1, int(round(p.march_frac * p.n_iter)) - 1)
        a = min(1.0, it / n_march)
        inv = (1 - a) / p.init_res_a + a / p.max_res_a
        # never march more than a few shells beyond the resolution the data currently support
        inv_sched = inv
        inv = min(inv_sched, 1.0 / self.est_res + p.march_margin / self.box_a)
        res = max(p.max_res_a, 1.0 / inv)                        # alignment limit
        why = dict(res_sched=1.0 / inv_sched, res_est=self.est_res,          # (what set it, for the [search] line)
                   res_march=1.0 / (1.0 / self.est_res + p.march_margin / self.box_a), res_cap=None)
        full_pass = it >= p.n_iter - p.n_full_iter or p.batch_per_class <= 0
        polish = p.polish and it == p.n_iter - 1 and it > 0
        if full_pass and p.align_cap and self.align_cap is not None and not polish:
            # alignment depends on per-PARTICLE signal; a full pass has far more particles per class, which
            # inflates the class SSNR estimate. Keep the limit the constant-size online batches established.
            res = max(res, self.align_cap)
            why["res_cap"] = self.align_cap
        elif not full_pass:
            self.align_cap = res
        klim = self.box_a / res
        b_al = min(self.bmax, int(math.ceil(klim)) * 2 + 4)
        inv_rec = max(inv, min(inv_sched, 1.0 / self.est_res + p.recon_margin / self.box_a))
        res_rec = max(p.max_res_a, 1.0 / inv_rec)                # reconstruction limit (>= alignment)
        if polish:
            res = res_rec
            b_al = min(self.bmax, int(math.ceil(self.box_a / res)) * 2 + 4)
        klim_rec = self.box_a / res_rec
        b = min(self.bmax, int(math.ceil(klim_rec)) * 2 + 4)
        klim = self.box_a / res
        step = float(np.clip(p.psi_factor * math.degrees(res / p.diameter_a), p.psi_step_min, p.psi_step_max))
        n_rot = 1 if p.align == "shift" else int(math.ceil(360.0 / step))   # shift: the one angle 0
        tstep = res / p.trans_div
        # local search around the previous offset, at most 9 x 9 positions: at high resolution the step is fine and
        # +-max_shift would mean 11 x 11 or more (cost ~ nt^2); larger offsets still accumulate over iterations
        nt = min(int(math.floor(p.max_shift_a / tstep)), p.max_trans_half)
        temp = 1.0 + (p.anneal_t0 - 1.0) * max(0.0, 1.0 - it / max(1, n_march))
        full = it >= p.n_iter - p.n_full_iter or p.batch_per_class <= 0
        if getattr(self, "_null_running", False):      # a diagnostic pass (noise_null) scores every particle it was
            full = True                                 # given: a mid-run one (preserve_rare) on a batch iteration
                                                        # left the unvisited ones with their old scores
        if full and it > p.n_iter - p.n_full_iter and it > 0:
            nt = min(nt, 2)  # every particle already has an offset from the previous full pass: refine locally
        if p.align == "rotation":
            nt = 0
        n_sub = self.Na if full else min(self.Na, p.batch_per_class * p.n_classes)
        tgrid = torch.arange(-nt, nt + 1, device=self.dev, dtype=torch.float32) * tstep
        if p.trans_far_a > 0 and p.align != "rotation":   # sparse outer ring: every 2nd step beyond the local grid, out to trans_far_a (none
            # when the local grid already reaches it: a 12 A ring on a 7.5 A step - arange(4, 3, 2) raised)
            far = torch.arange(nt + 2, max(nt + 2, int(math.ceil(p.trans_far_a / tstep - 1e-6)) + 1), 2,
                               device=self.dev, dtype=torch.float32)
            tgrid = torch.cat([-far.flip(0) * tstep, tgrid, far * tstep])
        return dict(**why, polish=polish, res=res, klim=klim, b_al=b_al, res_rec=res_rec, klim_rec=klim_rec, b=b, n_rot=n_rot, psi=torch.arange(n_rot, device=self.dev) * (360.0 / n_rot),
                    tgrid=tgrid, tstep=tstep, temp=temp, n_sub=n_sub, rot_fixed=p.align == "shift_membrane")

    # ------------------------------------------------------- initialisation
    def _template_count(self) -> int | None:
        """Starting templates this run takes (init_images, else the Params.init_classes stack; at most n_classes are
        used), None without any."""
        if self.init_images is not None:
            a = np.asarray(self.init_images)
            return 1 if a.ndim == 2 else int(a.shape[0]) if a.ndim == 3 else 0
        if self.p.init_classes:
            import mrcfile
            with mrcfile.open(self.p.init_classes, header_only=True, permissive=True) as m:
                nz = int(m.header.nz)
            return 1 if nz == 1 else nz        # (a 2D image or a stack of nz images)
        return None

    def init_classes(self):
        """Each class = CTF-corrected, unaligned average of a random particle subset."""
        K, bm = self.p.n_classes, self.bmax
        self.ensure_polarity(max(20000, K * 400))
        if not getattr(self, "_notch_done", False):
            self._find_notch()
        p2 = self._initial_noise()                                     # initial noise = data power (2D)
        nw = None if self.notch is None else self.notch.to(self.dev)
        self.sigma2_emp = self._shell_mean(p2, self.shell_max, nw)     # radial, for reconstruction
        if nw is not None:  # notched pixels hold no data: give them their shell's noise, never ~0
            p2 = torch.where(nw > 0, p2, self.sigma2_emp[self.shell_max])
        self.noise2d = p2.clone()                                      # particle frame, bmax half-plane
        fy, fx = freqs(bm, self.dev)
        perm = self._sample(K * max(1, min(self.Na // K, 1000)))
        num = torch.zeros((K, bm, bm // 2 + 1), dtype=torch.complex64, device=self.dev)
        den = torch.zeros((K, bm, bm // 2 + 1), device=self.dev)
        n_tpl = min(K, self._template_count() or 0)
        for k in range(K):
            # (fewer particles than classes - a run whose templates fill the rest (run() refuses more classes than
            # particles and templates): one particle each for the classes after the templates, the templates' own
            # slots too (their power scale); an empty average was 0 / 0 = NaN)
            idx = perm[k::K] if len(perm) >= K else perm[(k - n_tpl) % len(perm):][:1]
            for j in range(0, len(idx), 1024):
                sub = idx[j:j + 1024]
                c = self._ctf(_take(self.ctf_p, sub).to(self.dev), fy, fx, self.box_a)
                num[k] += (c * self._fetch(sub, self.dev, bm)).sum(0)
                den[k] += (c * c).sum(0)
        ft = num / (den + 0.5 * den.mean())
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        ft = ft * torch.exp(-0.5 * (kr / (self.box_a / self.p.init_res_a)) ** 2)
        ref, rescale = None, True
        self._held = 0                      # held starting classes (Params.init_hold_iter): the first _held
        if self.init_images is not None:  # in-memory templates (deep2D), consumed by this run
            ref = torch.as_tensor(np.asarray(self.init_images, dtype=np.float32), device=self.dev)
            self.init_images, rescale = None, False  # same run sampling and scale already
        elif self.p.init_classes:
            import mrcfile
            ref = torch.as_tensor(mrcfile.read(self.p.init_classes).astype(np.float32), device=self.dev)
        seed = None
        if ref is not None:
            if ref.ndim == 2:
                ref = ref[None]
            # Fourier-resample to this run's sampling (same field of view assumed), match power to the data
            ft_ref = ft_resize(torch.fft.rfft2(ref, norm="forward"), bm)[:K]
            n = len(ft_ref)
            if rescale and self.p.init_match:
                # as the random starts: the same low-pass, then each at their mean power (one scale for all let a
                # smooth image - binned, low resolution - outweigh the others at the first, coarse alignment)
                seed = ft_ref
                f = ft_ref * torch.exp(-0.5 * (kr / (self.box_a / self.p.init_res_a)) ** 2)
                pw = (f.abs() ** 2).flatten(1).sum(1).clamp_min(1e-30)
                ft[:n] = f * torch.sqrt((ft.abs() ** 2).flatten(1).sum(1).mean() / pw)[:, None, None]
            else:
                scale = (ft.abs() ** 2).sum() / (ft_ref.abs() ** 2).sum().clamp_min(1e-30) * n / K
                ft[:n] = ft_ref * (scale.sqrt() if rescale else 1.0)
            self.log(f"[init] {n} of {K} starting classes from templates"
                     + (", low-passed and power-matched as the random starts" if seed is not None else "")
                     + (f", held for {self.p.init_hold_iter} iterations" if rescale and self.p.init_hold_iter > 0
                        else ""))
            if rescale and self.p.init_hold_iter > 0:
                self._held = n
        self.classes = self._postprocess(self._decoys(ft, bm), bm, center=False)[0]
        if self._held:                      # the seeds as given (masked) for _held_classes: their scale is not used
            self._seed_ft = (self._postprocess(seed, bm, center=False)[0] if seed is not None
                             else self.classes[: self._held]).clone()
        # both half-sets start from the same (low-resolution) classes and then evolve independently
        self.classes_h = self.classes[None].repeat(2, 1, 1, 1) if self.p.gold_standard else None
        self.S_numh = self.S_denh = None

    # --------------------------------------------------------- references
    def _make_refs(self, b: int, psi: torch.Tensor, klim: float, classes=None, k0: int = 0, k1: int | None = None) -> torch.Tensor:
        """Rotated spectra of classes k0:k1 (all by default): ((k1 - k0) R, b, bh), m = k * R + r."""
        R = len(psi)
        cl = (self.classes if classes is None else classes)[k0:k1]
        up = upsample2(ft_resize(cl, b), b)                                            # (k, 2b, 2b)
        grid = rot_grid(psi, b, 2 * b)
        out = torch.empty((R, len(cl), b, b), device=self.dev)
        for r0 in range(0, R, 64):
            g = grid[r0:r0 + 64]
            out[r0:r0 + 64] = F.grid_sample(up[None].expand(len(g), -1, -1, -1), g, mode=self.p.ref_interp,
                                            padding_mode="zeros", align_corners=False)
        ft = torch.fft.rfft2(out.transpose(0, 1).reshape(len(cl) * R, b, b), norm="forward")
        del out
        fy, fx = freqs(b, self.dev)
        return ft.mul_(fy[:, None] ** 2 + fx[None, :] ** 2 <= klim ** 2)

    # ------------------------------------------------------------ iterate
    def iterate(self, it: int):
        p, K = self.p, self.p.n_classes
        s = self._iter_settings(it)
        refine = (p.local_refine and p.hard_pose and not (p.preserve_rare and p.particle_scale) and not s["polish"]
                  and not getattr(self, "_null_global", False) and s["n_rot"] >= 16
                  and p.refine_split >= 2 and not s["rot_fixed"])
        if refine:  # coarse global stage at twice the angular step; the fine stage covers +-1 coarse step
            R_c = int(math.ceil(s["n_rot"] / 2))
            s["n_rot"], s["psi"] = R_c, torch.arange(R_c, device=self.dev) * (360.0 / R_c)
        # alignment box (E-step, noise model) and reconstruction box (M-step, classes) are separate
        b, b_al, R, klim, klim_rec = s["b"], s["b_al"], s["n_rot"], s["klim"], s["klim_rec"]
        bh, bh_a, M = b // 2 + 1, b_al // 2 + 1, K * R
        t_start = time.perf_counter()
        fy, fx = freqs(b, self.dev)
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        fmask = ((kr <= klim_rec) & (kr > 0)).float()                  # reconstruction support
        shell = torch.round(kr).long().clamp_(max=self.nsh - 1)
        fy_a, fx_a = freqs(b_al, self.dev)
        kr_a = torch.sqrt(fy_a[:, None] ** 2 + fx_a[None, :] ** 2)
        fmask_a = ((kr_a <= klim) & (kr_a > 0)).float()                # alignment support
        shell_a = torch.round(kr_a).long().clamp_(max=self.nsh - 1)
        hw = half_weights(b_al, self.dev)
        rows_a = (fy_a.long() % self.bmax)                   # alignment-box frequencies on the bmax grid
        if self.notch is not None:  # zeroed artefact pixels carry no data: leave them out of the likelihood
            fmask_a = fmask_a * self.notch.to(self.dev)[rows_a][:, :bh_a]
        if p.noise_model == "coloured":
            noise = self.noise2d[rows_a][:, :bh_a]
        else:
            noise = self.sigma2_emp[shell_a]
        w8 = fmask_a * hw[None, :] / (noise * self._sigma_factor(it)).clamp_min(1e-30)  # (b_al, bh_a)

        # Rotated references, ONE layout on the device: (H, bh_a, M, b_al), x columns outside (H = 2: one set per
        # half set). The E-step's products run over y inside and x outside (_batch): the half spectrum has b_al rows
        # but only bh_a columns, so the batched product's inner dimension is b_al instead of bh_a and the second
        # product and the intermediate between them are half the size. Whoever needs rows outside takes a view
        # (finish, _batch_refine_rare); a second stored layout was 8 bytes a reference point more, on every GPU.
        # Built a few classes at a time (REFS_BYTES) straight into place: the rotated images, their transform and
        # its copies are 4 x the finished spectra, and made for a whole half set at once they, not the pass, were
        # the peak (K 200, 90 rotations, box 256: 19 GB beside what was built already).
        sets = self.classes_h if self.classes_h is not None else [None]
        H = len(sets)
        refs_x = torch.empty((H, bh_a, M, b_al), dtype=torch.complex64, device=self.dev)
        r2w = torch.empty((H, M, b_al * bh_a), device=self.dev)
        kc = max(1, int(REFS_BYTES / (R * b_al * (8 * b_al + 28 * bh_a))))
        for h, cl in enumerate(sets):
            for k0 in range(0, K, kc):
                ft = self._make_refs(b_al, s["psi"], klim, cl, k0, k0 + kc)        # (k R, b_al, bh_a)
                m0, m1 = k0 * R, k0 * R + len(ft)
                r2w[h, m0:m1] = (ft.abs() ** 2).reshape(len(ft), -1)        # (XPU's rfft2: a transposed layout)
                refs_x[h, :, m0:m1] = ft.permute(2, 0, 1)
                del ft
        if s["rot_fixed"]:
            self._fixed_psi_set()
        tg = s["tgrid"]
        T1 = len(tg)
        ph = TWO_PI / self.box_a
        ang = ph * fy[:, None] * tg[None, :]
        ctx = dict(refs_x=refs_x, r2w=r2w, w8=w8, tg=tg, psi=s["psi"],
                   ExT=torch.exp(-1j * ph * tg[:, None] * fx_a[None, :]).to(torch.complex64),  # (T1, bh_a)
                   Ey=torch.exp(-1j * ph * fy_a[:, None] * tg[None, :]).to(torch.complex64),   # (b_al, T1)
                   Exr=torch.exp(-1j * ph * fx[:, None] * tg[None, :]).to(torch.complex64),    # (bh, T1) M-step
                   E2=torch.cat([torch.cos(ang), torch.sin(ang)], 0).to(self._mdt),           # (2b, T1): conj(Ey)
                   logprior=torch.log(self.prior.clamp_min(1e-8)).repeat_interleave(R),       # (M,)
                   b=b, b_al=b_al, R=R, M=M, T1=T1, temp=s["temp"],
                   lock_class=s["polish"] or getattr(self, "_null_lock_class", False),
                   by_evidence=p.class_by_evidence or p.junk_classes > 0, rot_fixed=s["rot_fixed"])
        if refine:
            S = p.refine_split
            st = (float(tg[1] - tg[0]) if T1 > 1 else s["res"] / p.trans_div) if not p.trans_far_a > 0 else s["tstep"]
            sg = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=self.dev) * st      # fine shifts around the coarse one
            if p.align == "rotation":
                sg = torch.zeros(1, device=self.dev)            # no shifts: only the angle is refined
            cls_h = self.classes_h if self.classes_h is not None else self.classes[None]
            ctx.update(refine=True, C=max(1, min(p.refine_classes, K)),
                       Cmax=max(1, min(max(p.refine_classes, p.refine_classes_max) if p.preserve_rare else p.refine_classes, K)),
                       up_al=torch.stack([upsample2(ft_resize(ch, b_al), b_al) for ch in cls_h]),  # (H, K, 2ba, 2ba)
                       dpsi=(torch.arange(2 * S + 1, device=self.dev) - S) * (360.0 / R / S), sg=sg,
                       kmask_a=((kr_a <= klim).float()), logprior_k=torch.log(self.prior.clamp_min(1e-8)),
                       Exf=torch.exp(-1j * ph * fx_a[:, None] * sg[None, :]).to(torch.complex64),   # (bh_a, S)
                       EyfT=torch.exp(-1j * ph * sg[:, None] * fy_a[None, :]).to(torch.complex64))  # (S, b_al)
            fine = self._fine_refs(ctx["up_al"], s["psi"], ctx["dpsi"], b_al, ctx["kmask_a"], s["n_sub"] * ctx["C"])
            if fine is not None:           # (the oversampled class images are then read here only)
                ctx["fine"] = fine
                del ctx["up_al"]
        if p.precenter_a > 0 and p.align != "rotation":  # rotationally averaged mean class, noise-weighted (no half-plane weights: irfft2)
            mc_ = ft_resize(self.classes, b_al).mean(0).real
            rad = _iadd(torch.zeros(self.nsh, device=self.dev), 0, shell_a.flatten(), mc_.flatten())
            cnt = _iadd(torch.zeros(self.nsh, device=self.dev), 0, shell_a.flatten(), torch.ones_like(mc_).flatten())
            ctx["blob"] = (rad / cnt.clamp_min(1))[shell_a] * w8 / hw[None, :]

        n_sub = s["n_sub"]
        if n_sub < self.Na:
            idx_all = self._sample(n_sub)
            n_sub = len(idx_all)
        else:
            self._wait_loaded(self.N)
            idx_all = self.active
            if not getattr(self, "_null_running", False):
                self._pool_target = self.N      # later subsets (another run on these spectra) draw from all of them
        bn = p.batch_size if p.batch_size > 0 else self._batch_budget(
            b, b_al, M, T1, H, refine, sum(v.numel() * v.element_size() for v in ctx.values() if torch.is_tensor(v)))
        cap_ = getattr(self, "_batch_cap", None)     # (a pass that ran out of GPU memory before: its smaller batches)
        if cap_ is not None:
            bn = min(bn, cap_)
        ctx["mc"] = max(16, int(0.4e9 / (b * bn * T1 * 8)))  # reference chunk for the GEMMs
        plan = getattr(self, "_last_plan", None) if p.batch_size <= 0 else None
        if refine and "up_al" in ctx and plan is not None:
            # the fine stage's table past the limits above, made now if it fits beside what the batch size plans for:
            # the batch size is the one it is without the table, so the run is the same to the bit (the table holds
            # the per-pair references' numbers). Class2D K 50, 105k particles, box 116 (90 coarse angles, J 9: 2.2 GB,
            # over FINE_REFS_BYTES and a tenth of a 24 GB card's free memory): per pair, the references' rotation
            # grids, samples and transforms were about a quarter of every pass; RTX 4500 Ada 11.4 -> 7.7 s an
            # iteration of 25,000. With a reference set per half set and both halves past it, a table per half set,
            # made by _run_pass for the half it is on (a pass does one half after the other)
            room = min(FINE_REFS_PLANNED_BYTES, FINE_REFS_ROOM * plan[1] - plan[0])
            H_ = len(ctx["up_al"])
            args = (s["psi"], ctx["dpsi"], b_al, ctx["kmask_a"])
            fine = self._fine_refs(ctx["up_al"], *args, s["n_sub"] * ctx["C"], room=room)
            if fine is not None:
                ctx["fine"] = fine
                del ctx["up_al"]
            elif H_ > 1:
                up_, n_half = ctx["up_al"], s["n_sub"] * ctx["C"] // H_
                ctx["fine_half"] = lambda h: self._fine_refs(up_[h:h + 1], *args, n_half, room=room)
        old_cls = _take(self.cls, idx_all)                       # (copies)
        old_psi, old_off = _take(self.psi, idx_all), _take(self.offsets, idx_all)
        seen_before = _take(self.seen, idx_all)

        def finish(h, tot):
            """Half-set h done: its share of the expected residual power (noise model), then its sums rotated
            into the class frame, so the large per-rotation accumulators of one half are freed before the next."""
            if "num" in tot:  # local refinement: sums are in the class frame already, residual computed directly
                return tot.pop("res"), (torch.fft.rfft2(tot.pop("num"), norm="forward"), tot.pop("den"))
            nr, dm2 = tot.pop("numer"), tot.pop("dm2")
            numer = torch.complex(nr[..., :bh], nr[..., bh:])
            del nr
            refs_m = refs_x[min(h, H - 1)].permute(1, 2, 0)                             # (M, b_al, bh_a), a view
            # FINISH_BYTES of references at a time (one chunk for most runs: the numbers of the whole sum): whole,
            # the products were several times the references beside the accumulators (K 200, 45 rotations, box 256)
            r, ms = None, max(1, int(FINISH_BYTES / (b_al * bh_a * 40)))
            for m0 in range(0, M, ms):
                m1 = min(M, m0 + ms)
                dm1 = ft_resize(dm2.view(M, 2 * b, b + 1)[m0:m1, ::2, ::2], b_al)       # (m, b_al, bh_a)
                cross = (refs_m[m0:m1] * torch.conj(ft_resize(numer[:, m0:m1].permute(1, 0, 2), b_al))).real.sum(0)
                rc = (refs_m[m0:m1].abs() ** 2 * dm1).sum(0) - 2 * cross
                r = rc if r is None else r + rc
                del dm1, cross, rc
            return r, self._rotate_back(numer, dm2, s["psi"], b)

        while True:
            try:
                halves, sumx2, pop = self._run_pass(idx_all, ctx, bn, finish)
                break
            except Exception as e:                   # noqa: BLE001 - only out of GPU memory is retried
                if not gpu.is_oom(e) or bn <= PASS_MIN_BATCH:
                    raise
            # out of GPU memory in the pass (after the except block: its tensors are freed with its frames): the poses
            # it changed put back, then the pass done again with half the particles per batch - this iteration's and
            # the later ones' (_batch_cap). Nothing after the pass has run yet in this iteration
            for t_, v_ in ((self.cls, old_cls), (self.psi, old_psi), (self.offsets, old_off)):
                _put(t_, idx_all, v_)
            gpu.release_after_oom()
            bn = self._batch_cap = max(PASS_MIN_BATCH, bn // 2)
            ctx["mc"] = max(16, int(0.4e9 / (b * bn * T1 * 8)))
            self.log(f"[mem] out of GPU memory in iteration {it + 1}: its pass is done again with {bn} particles per "
                     f"batch")
        if self._last_nbad > 0.5 * n_sub:
            # a pass in which most likelihoods are non-finite carries no information; rebuilding the classes from it
            # would leave K identical empty classes that never separate again (a negative-stain set seed 2, it 36). Keep the state.
            for t_, v_ in ((self.cls, old_cls), (self.psi, old_psi), (self.offsets, old_off)):
                _put(t_, idx_all, v_)
            fin = lambda t: "ok" if bool(torch.isfinite(t).all()) else f"{int((~torch.isfinite(t)).sum())} non-finite"
            self.log(f"[warn] it {it + 1}: {self._last_nbad} of {n_sub} particles had non-finite likelihoods; "
                     f"classes and poses kept from the previous iteration (classes {fin(self.classes)}, "
                     f"refs {fin(refs_x)}, weights {fin(w8)}, prior {fin(ctx['logprior'])}, "
                     f"offsets {fin(old_off)}, noise min {float(self.noise2d.min()):.3g})")
            badk = ~torch.isfinite(self.classes).flatten(1).all(1)
            if badk.any():  # a non-finite class would poison every later pass too: replace it by the mean class
                self.classes[badk] = self.classes[~badk].mean(0) if (~badk).any() else 0
            h = dict(self.history[-1]) if self.history else dict(
                res=s["res"], res_rec=s["res_rec"], box=b, n_rot=R, n_trans=T1 * T1, est_res=self.est_res, maxprob=0.0,
                min_pop=0, max_pop=0, reseeded=0, enc=float("nan"))
            h.update(it=it + 1, n=n_sub, time=time.perf_counter() - t_start, changed=1.0, skipped=True)
            if not getattr(self, "_null_running", False):
                self.history.append(h)
            return

        # ---- noise model (exact expected residual power per frequency)
        res2 = (sumx2 + halves[0][0] + halves[1][0]) / n_sub
        sig_new = self._shell_mean(res2, shell_a, fmask_a)
        upd = torch.zeros(self.nsh, dtype=torch.bool, device=self.dev)
        upd[torch.unique(shell_a[fmask_a > 0])] = True
        lam_s = p.sigma_decay if n_sub < self.Na else 0.0   # online: running estimate; full pass: exact
        blended = lam_s * self.sigma2_emp + (1 - lam_s) * sig_new
        self.sigma2_emp = torch.where(upd & (sig_new > 0), blended, self.sigma2_emp)
        old = self.noise2d[rows_a][:, :bh_a]
        ok = (fmask_a > 0) & (res2 > 0)
        self.noise2d[rows_a, :bh_a] = torch.where(ok, lam_s * old + (1 - lam_s) * res2, old)
        del refs_x, r2w, ctx

        # ---- reconstruction from (running) sufficient statistics in the class frame
        (num0, den0), (num1, den1) = halves[0][1], halves[1][1]
        num_k, den_k = num0 + num1, den0 + den1
        del halves
        lam = 0.0 if (n_sub == self.Na or self.S_num is None) else p.online_decay
        bm = self.bmax
        self.S_num = ft_resize(num_k, bm) + (lam * self.S_num if lam else 0)
        self.S_den = ft_resize(den_k, bm) + (lam * self.S_den if lam else 0)
        self.S_pop = pop + (lam * self.S_pop if lam else 0)
        if self.classes_h is not None:
            nh, dh = torch.stack([ft_resize(num0, bm), ft_resize(num1, bm)]), torch.stack([ft_resize(den0, bm), ft_resize(den1, bm)])
            self.S_numh = nh + (lam * self.S_numh if lam and self.S_numh is not None else 0)
            self.S_denh = dh + (lam * self.S_denh if lam and self.S_denh is not None else 0)
        num_k, den_k, pop = ft_resize(self.S_num, b), ft_resize(self.S_den, b), torch.nan_to_num(self.S_pop.clone())
        sig = self.sigma2_emp[shell]  # reconstruction uses the empirical (un-annealed) noise
        sh_b = shell.flatten()
        nsh = self.nsh
        tau2 = torch.zeros((K, nsh), device=self.dev)
        a_ = (num_k.abs() ** 2 - sig * den_k).reshape(K, -1)
        bden = (den_k ** 2).reshape(K, -1)
        _iadd(tau2, 1, sh_b, a_)
        tden = _iadd(torch.zeros((K, nsh), device=self.dev), 1, sh_b, bden)
        tau2 = (tau2 / tden.clamp_min(1e-30)).clamp_min(0)
        # a class's SSNR must not rise again once it has fallen: running minimum outward from shell 2.
        # Otherwise noise classes aligned to noise "find" signal in the CTF-zero band (Thon-ring power of
        # empty ice) and the Wiener filter turns it into a lattice.
        dmean0 = _iadd(torch.zeros((K, self.nsh), device=self.dev), 1, shell.flatten(), den_k.reshape(K, -1))
        cnt0 = _iadd(torch.zeros(self.nsh, device=self.dev), 0, shell.flatten(),
                     torch.ones(shell.numel(), device=self.dev))
        dm = (dmean0 / cnt0.clamp_min(1)).clamp_min(1e-30)
        if p.frc_reg:
            # signal = what the odd and even half-sets agree on (not the class's own power, which
            # includes noise that particles were aligned to): SSNR_full = 2 FRC / (1 - FRC)
            def _half(nm, dn):
                return nm / (dn + 0.05 * dn.mean((1, 2), keepdim=True).clamp_min(1e-30))
            A0, A1 = _half(num0, den0), _half(num1, den1)
            cr = _iadd(torch.zeros((K, nsh), device=self.dev), 1, sh_b, (A0 * A1.conj()).real.reshape(K, -1))
            p0 = _iadd(torch.zeros((K, nsh), device=self.dev), 1, sh_b, (A0.abs() ** 2).reshape(K, -1))
            p1 = _iadd(torch.zeros((K, nsh), device=self.dev), 1, sh_b, (A1.abs() ** 2).reshape(K, -1))
            frc = (cr / (torch.sqrt(p0) * torch.sqrt(p1)).clamp_min(1e-30)).clamp(0, 0.995)
            ssnr0 = 2 * frc / (1 - frc)
            self._dups = self._duplicates(A0, A1, b, s["klim"], pop) if p.log_duplicates else []
            del A0, A1
        else:
            ssnr0 = tau2 * dm / self.sigma2_emp[None]
        ssnr0[:, 2:] = torch.cummin(ssnr0[:, 2:], dim=1).values
        tau2 = ssnr0 * self.sigma2_emp[None] / dm
        tau2f = ((1.0 if p.frc_reg else p.tau2_fudge) * tau2)[:, shell]                                       # (K, b, bh)
        # raised-cosine roll-off over the last 3 shells instead of a hard cut (no ringing / lattice artefacts)
        taper = 0.5 + 0.5 * torch.cos(math.pi * ((kr - (klim_rec - 3)) / 3).clamp(0, 1))
        ft = num_k * tau2f / (den_k * tau2f + sig) * fmask * taper
        self._wien = dict(tau2f=tau2f, sig=sig, support=fmask * taper, b=b)   # this iteration's filter (_split_class)
        # a class holding less than one particle's weight (late iterations, no more reseeding) has no average: its
        # shell-mean data weight underflows (dm -> 1e-30), tau2 ~ 1e20 multiplies stray numerator values to |class|
        # ~1e15, |ref|^2 overflows in the next E-step and every particle's likelihood is NaN (a cryo set with a loose mask,
        # a negative-stain set seed 2). It keeps its previous image instead: such classes often win particles back a few
        # iterations later, which a zeroed class never does (the negative-stain set: F1 0.428 when zeroed).
        low = pop < 1.0
        if low.any():
            ft[low] = ft_resize(self.classes[low], b)
        # SSNR-based resolution estimate (population weighted)
        dmean = _iadd(torch.zeros((K, nsh), device=self.dev), 1, sh_b, den_k.reshape(K, -1))
        cnt = _iadd(torch.zeros(nsh, device=self.dev), 0, sh_b, torch.ones_like(sh_b, dtype=torch.float32))
        ssnr = tau2 * dmean / cnt.clamp_min(1) / self.sigma2_emp[None]
        wpop = pop / pop.sum()
        gssnr = (ssnr * wpop[:, None]).sum(0)
        below = torch.nonzero(gssnr[1:] < 1.0)
        kres = int(below[0]) + 1 if len(below) else nsh - 1
        self.est_res = self.box_a / max(kres, 1)
        bad = ssnr[:, 1:] < 1.0  # per-class resolution: first shell with SSNR < 1
        kk = torch.where(bad.any(1), bad.float().argmax(1) + 1, torch.full_like(bad[:, 0], nsh - 1, dtype=torch.long))
        self.class_res = (self.box_a / kk.clamp_min(1).float()).cpu()

        J = min(p.junk_classes, K - 1)
        if J > 0:  # an empty decoy would stay a zero image for good: refill it with the mean class's blob
            dead = torch.nonzero(pop[-J:] < 1e-3 * pop.sum()).flatten() + (K - J)
            if len(dead):
                wr = pop[:K - J] / pop[:K - J].sum().clamp_min(1e-12)
                ft[dead] = (ft[:K - J] * wr[:, None, None]).sum(0)
            ft = self._decoys(ft, b)
        if not torch.isfinite(ft).all():  # never let one bad value poison every later iteration
            nb = int((~torch.isfinite(ft)).flatten(1).any(1).sum())
            self.log(f"[warn] it {it + 1}: non-finite values in {nb} class(es) zeroed")
            ft = torch.nan_to_num(ft, nan=0.0, posinf=0.0, neginf=0.0)
        classes, shifts = self._postprocess(ft, b, center=p.center_classes and p.align != "rotation")
        held = self._held_now(it)
        if held:                            # held starting classes: the seed itself, not re-centred, at the amplitude
            shifts[:held] = 0               # its particles support (_held_classes)
            classes[:held] = self._held_classes(ft[:held], b, shell)
        self.classes = ft_resize(classes, self.bmax)
        if self.classes_h is not None:
            # half-set classes: own data, but the signal estimate (tau2) of the full set and the same centring
            hs = []
            for h in (0, 1):
                nh, dh = ft_resize(self.S_numh[h], b), ft_resize(self.S_denh[h], b)
                fth = torch.nan_to_num(nh * tau2f / (dh * tau2f + sig) * fmask * taper, nan=0.0, posinf=0.0, neginf=0.0)
                if low.any():
                    fth[low] = ft_resize(self.classes_h[h][low], b)
                fth = self._decoys(fth, b)
                hs.append(self._postprocess(fth, b, center=p.center_classes and p.align != "rotation", shifts=shifts)[0])
            self.classes_h = ft_resize(torch.stack(hs), self.bmax)
            if held:
                self.classes_h[:, :held] = self.classes[:held]
        if p.center_classes and p.align != "rotation":  # keep running statistics and particles consistent with re-centred classes
            fyb, fxb = freqs(bm, self.dev)
            ramp_c = torch.exp(1j * TWO_PI / self.box_a * (
                fxb[None, None, :] * shifts[:, 0, None, None] + fyb[None, :, None] * shifts[:, 1, None, None]))
            self.S_num = self.S_num * ramp_c
            if self.S_numh is not None:
                self.S_numh = self.S_numh * ramp_c[None]
            dxy = _take(shifts.cpu(), _take(self.cls, idx_all))

            def moved(dxy, psi, off):
                a = torch.deg2rad(psi)
                ca, sa = torch.cos(a), torch.sin(a)
                rot = torch.stack([ca * dxy[:, 0] - sa * dxy[:, 1], sa * dxy[:, 0] + ca * dxy[:, 1]], 1)
                return (off + rot).clamp_(-p.max_offset_a, p.max_offset_a)
            _put(self.offsets, idx_all, _serial(moved, dxy, _take(self.psi, idx_all), _take(self.offsets, idx_all)))

        if p.class_prior:
            self.prior = (pop / pop.sum()).clamp_min(1e-4)
            self.prior /= self.prior.sum()
        if p.log_duplicates and getattr(self, "_dups", None):
            top = self._dups[:4]
            self.log(f"[dup] it {it + 1}: most similar pairs (small, large, cross/self, self_s, self_l): "
                     + ", ".join(f"({a + 1},{b_ + 1} {r:.3f} {s0:.2f} {s1:.2f})" for a, b_, r, s0, s1 in top)
                     + f"; {sum(1 for d in self._dups if d[2] >= 1.0)} pairs >= 1")
        reseeded = self._reseed(it, pop, idx_all, b, s["klim"])

        sb = seen_before.numpy()
        rare_changed = 0.0
        if sb.any():       # (torch's float32 mean of the 0 / 1 flags: an exact count over the number, in float32)
            previous, current = old_cls.numpy(), self.cls.numpy()[idx_all.numpy()]
            delta = previous != current
            ch = delta[sb]
            changed = float(np.float32(np.count_nonzero(ch)) / np.float32(len(ch)))
            for k, (checked, lower, _, _) in self._signal_cache.items():
                if lower is None or lower < p.reseed_signal_nats or it - checked > p.reseed_signal_every + 2:
                    continue
                members = sb & ((previous == k) | (current == k))
                if members.sum() >= p.reseed_signal_min:
                    rare_changed = max(rare_changed, float(delta[members].mean()))
        else:
            changed = 1.0
        _put(self.seen, idx_all, True)
        dt = time.perf_counter() - t_start
        info = dict(it=it + 1, res=s["res"], res_rec=s["res_rec"], box=b, n_rot=R, n_trans=T1 * T1, n=n_sub, time=dt,
                    est_res=self.est_res, maxprob=_take(self.maxprob, idx_all).mean().item(), changed=changed,
                    min_pop=int(pop.min().item()), max_pop=int(pop.max().item()), reseeded=reseeded, enc=self._last_enc)
        if p.preserve_rare:             # (the ordinary profile's history is as it was)
            info.update(protected=self._last_protected, rare_changed=rare_changed, posterior_scope="all_classes")
        if getattr(self, "_null_running", False):
            return  # diagnostic passes must not publish temporary progress/classes
        # the host copies first, then the progress that makes a snapshot thread read them (history, pop_live)
        if self.keep_iteration_state:                 # (lastiter.py; a new dict each time: the reader takes it whole)
            rows = self.active.numpy()
            cls = self.cls.numpy()[rows].astype(np.int16)
            cls[~self.seen.numpy()[rows]] = -1
            self.iteration_state = dict(it=it + 1, n_iter=int(p.n_iter), res=float(s["res"]), rows=rows.copy(),
                                        cls=cls, psi=self.psi.numpy()[rows].copy(),
                                        offsets=self.offsets.numpy()[rows].copy(),
                                        maxprob=self.maxprob.numpy()[rows].copy(),
                                        classes=self.classes.detach().cpu().clone())   # (the classes of this state)
        if gpu.kind() == "mps":                       # (class_images from another thread reads this host copy: MPS
            self.classes_live = self.classes.detach().cpu()   # kernels launched from a second thread segfaulted)
            self._live_thread = threading.get_ident()
        self.history.append(info)
        self.pop_live = pop.detach().float().cpu()    # class sizes of this iteration (dashboard live view)
        if it == 0 or it == p.n_iter - 1:              # what the job actually searched (Class2D's search settings)
            self.log(f"[search] it {it + 1}: {search_text(p, s, R, refine)}")
        self.log(f"[it {it + 1:3d}] align {s['res']:5.1f}A rec {s['res_rec']:5.1f}A box {b_al:3d}/{b:3d} rot {R:3d} ({360 / R:4.1f}deg) "
                 f"trans {T1}x{T1} n={n_sub:7d} | estRes {self.est_res:5.1f}A <Pmax> {info['maxprob']:.3f} ENC {self._last_enc:4.2f} "
                 f"changed {changed * 100:5.1f}% pop[{info['min_pop']},{info['max_pop']}]"
                 f"{' reseed ' + str(reseeded) if reseeded else ''} | {dt:6.2f}s")

    def _half(self, rows) -> np.ndarray:
        """The odd / even half set (0 / 1) of particles at global indices rows: by filament for filament segments
        (half_of), else index parity."""
        rows = np.asarray(rows, np.int64)
        h = getattr(self, "half_of", None)
        return rows % 2 if h is None else h[rows]

    # ------------------------------------------------------- E/M pass (multi-GPU)
    def _run_pass(self, idx_all, ctx, bn, finish):
        """E-step + M-step accumulation over idx_all, one odd/even half-set after the other: the per-rotation
        accumulators (the largest arrays, ~ K x rotations x box^2) exist for one half only, and finish(h, numer,
        dm2) reduces them before the next half starts. Batches are pulled from a shared queue by one thread per
        GPU (dynamic load balancing across GPUs of different speed); accumulators are summed on the master.
        Returns ([finish(0, ...), finish(1, ...)], sum |x|^2, class populations)."""
        c_dev = {}
        stats = []
        self._bad_logged = False
        out = []
        par = self._half(idx_all.numpy())
        for h in (0, 1):
            g = _take(idx_all, par == h)
            if ctx.get("rot_fixed"):   # batches of particles with near angles: each searches only those
                g = g[torch.argsort(self._fixed_psi[torch.as_tensor(g)], stable=True)]
            make = ctx.get("fine_half")
            if make is not None:            # the fine stage's table of this half set (iterate), the last one's freed
                had = ctx.get("fine") is not None
                ctx["fine"] = None
                for cd in c_dev.values():
                    cd["fine"] = None
                if had:
                    release_cache()
                ctx["fine"] = make(h) if len(g) else None        # (None: past the limits - built per pair)
                for d_, cd in c_dev.items():
                    cd["fine"] = None if ctx["fine"] is None else ctx["fine"].to(d_)
            lock = threading.Lock()
            batches = [g[i:i + bn] for i in range(0, len(g), bn)]
            queue = iter(range(len(batches)))
            if batches:
                self._read_ahead(batches[0], ctx["b"])

            def worker(dev):
                with gpu.use(dev):
                    if dev not in c_dev:
                        c_dev[dev] = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ctx.items()}
                    c = c_dev[dev]
                    b, M, bh = c["b"], c["M"], c["b"] // 2 + 1
                    if c.get("refine"):  # class-frame sums (direct rotation) + residual power
                        acc = dict(num=torch.zeros((self.p.n_classes, b, b), device=dev),
                                   den=torch.zeros((self.p.n_classes, b, bh), device=dev),
                                   res=torch.zeros((c["b_al"], c["b_al"] // 2 + 1), device=dev))
                    else:
                        acc = dict(numer=torch.zeros((b, M, 2 * bh), device=dev),
                                   dm2=torch.zeros((M, 2 * b * (b + 1)), device=dev))
                    acc.update(sumx2=torch.zeros((c["b_al"], c["b_al"] // 2 + 1), device=dev),
                               pop=torch.zeros(self.p.n_classes, device=dev, dtype=gpu.wide(dev)),   # (counts: wide)
                               enc=torch.zeros((), device=dev),
                               nbad=torch.zeros((), device=dev))
                    while True:
                        with lock:
                            k = next(queue, None)
                        if k is None:
                            break
                        if k + 1 < len(batches):
                            self._read_ahead(batches[k + 1], b)
                        self._batch(dev, c, batches[k], acc)
                    return acc

            if len(self.devs) == 1:
                accs = [worker(self.dev)]
            else:
                with ThreadPoolExecutor(len(self.devs)) as ex:
                    accs = list(ex.map(worker, self.devs))
            tot = {}
            for k in accs[0]:  # sum on the master, freeing each GPU's copy as it is added
                tot[k] = accs[0][k].to(self.dev)
                for a in accs[1:]:
                    add_from(tot[k], a[k])
                    a[k] = None
            del accs
            tot["pop"] = tot["pop"].float()         # (summed wide per batch and device: float32 counts stop at 2^24)
            out.append(finish(h, tot))
            stats.append(tot)
        self._last_enc = float(stats[0]["enc"] + stats[1]["enc"]) / max(len(idx_all), 1)
        self._last_nbad = int(stats[0]["nbad"] + stats[1]["nbad"])
        return out, stats[0]["sumx2"] + stats[1]["sumx2"], stats[0]["pop"] + stats[1]["pop"]

    def _batch_budget(self, b, b_al, M, T1, H, refine=False, ctx_bytes=None) -> int:
        """Particles per batch that fit the GPU memory that is actually free (the slowest-to-fit GPU decides).
        Fixed per pass: one half-set's accumulators (per rotation; with the local fine stage, refine, per class: its
        sums are in the class frame) and the rotated references; per particle: the posterior tensor (T x M x T, plus
        a working copy) and a few spectra. Windows/WSL drivers do not fail when memory runs out but swap to system RAM
        (several times slower), so the budget leaves headroom."""
        self._last_plan = None
        bh, bh_a = b // 2 + 1, b_al // 2 + 1
        if refine:
            fixed = 4 * self.p.n_classes * b * (b + bh)            # num + den (one half-set, class frame)
        else:
            fixed = 4 * (b * M * 2 * bh + M * 2 * b * (b + 1))     # numer + dm2 (one half-set)
        # what every GPU holds for the pass: the context iterate built (ctx_bytes: the rotated references, complex,
        # and |ref|^2, 12 bytes a point, and with the fine stage the oversampled class images up_al, ...)
        refs = H * M * b_al * bh_a * 12 if ctx_bytes is None else ctx_bytes
        per = 3 * 4 * M * T1 * T1 + 40 * (2 * b) * (b + 1) * 8     # posterior + copies, spectra / ramps / CTFs
        free = []
        for i, d in enumerate(self.devs):
            if not gpu.is_gpu(d):
                return int(np.clip(0.4e9 / (M * T1 * T1 * 4), 4, 1024))
            release_cache()  # cached blocks of the previous (smaller-box) iteration
            with gpu.use(d):
                release_cache()
            # memory left for the pass once the device holds the context: devs[0] holds it already (iterate
            # builds it before it asks for the batch size, so its free memory is net of it), the other GPUs
            # get their copies in _run_pass. Taken off the master's free memory a second time, a K 200 pass on a
            # 24 GB card (9.5 GB of references) was sized as if 9.5 GB less were free and warned of a shortage
            free.append(gpu_free(d) - (refs if i else 0))
        avail = 0.75 * min(free) - fixed
        bn = int(np.clip(min(avail / per, 0.4e9 / (M * T1 * T1 * 4)), 4, 1024))
        need = fixed + bn * per
        self._last_plan = (need, min(free))         # (what the pass plans for and the slowest GPU's free memory)
        if need > 0.9 * min(free) and not getattr(self, "_mem_warned", False):
            self._mem_warned = True
            need, free = need + refs, [f + refs for f in free]          # (reported with the references on both sides)
            self.log(f"[mem] warning: this iteration needs ~{need / 1e9:.1f} GB but only {min(free) / 1e9:.1f} GB "
                     f"of GPU memory is free; expect a slowdown (or an out-of-memory error). Fewer classes, a lower "
                     f"max resolution or more GPUs reduce it.")
        return bn

    def _precenter(self, x_a, ctf_a, blob, b_al):
        """Offsets (n, 2) (x, y) [A] that best match a centred, rotationally symmetric blob within precenter_a,
        on a 2x finer grid. irfft2 gives sum_f z exp(+2 pi i f.d / 2b), the E-step ramp exp(-2 pi i f.t / box_a),
        so t = -d * pixel."""
        b2 = 2 * b_al
        cc = torch.fft.irfft2(ft_resize(torch.conj(x_a) * ctf_a * blob, b2), s=(b2, b2)).flatten(1)
        t = -torch.fft.fftfreq(b2, d=1.0 / b2, device=x_a.device) * (self.box_a / b2)
        inside = (t[:, None] ** 2 + t[None, :] ** 2 <= self.p.precenter_a ** 2).flatten()
        a = cc.masked_fill(~inside[None], float("-inf")).argmax(1)
        return torch.stack([t[a % b2], t[a // b2]], 1)

    def _report_bad(self, idx, badn, x):
        if self._bad_logged:   # once per pass; the total is reported by iterate()
            return
        self._bad_logged = True
        bad = badn.nonzero()[:, 0]
        fin = torch.isfinite(x[bad]).flatten(1).all(1)
        self.log(f"[warn] {len(bad)} particle(s) with non-finite likelihood dropped from this pass "
                 f"(host idx {idx[bad.cpu()][:5].tolist()}; image finite: {fin[:5].tolist()})")

    def _psi_logprior(self, idx, ang, dev, pair: bool = False):
        """Log prior of in-plane angles for particles idx (filament segments; Params.psi_prior_sigma_deg): Gaussian in
        the distance to the segment's target angle or the target + 180, -inf beyond the range. ang: (R,) angles for every
        particle -> (n, R); pair: (n, J) angles one row per particle -> (n, J). None when there is no prior."""
        if self.psi_target is None:
            return None
        per = self.psi_period                         # 180: filament segments (either polarity); 360: membranes
        sig = float(self.p.psi_prior_sigma_deg if per == 180.0 else self.p.membrane_psi_sigma_deg)
        tgt = self.psi_target[idx.cpu() if torch.is_tensor(idx) else idx].to(dev)
        a = ang if pair else ang[None, :]
        d = torch.remainder(a - tgt[:, None] + per / 2, per) - per / 2              # distance mod the period
        lim = float(self.p.psi_prior_range_deg) or 3.0 * sig
        if not pair and len(ang) > 1:
            lim = max(lim, 2.0 * 360.0 / len(ang))
        lp = -0.5 * (d / sig) ** 2
        lp = lp.masked_fill(d.abs() > lim, float("-inf"))
        return torch.where(torch.isnan(tgt)[:, None], torch.zeros_like(lp), lp)

    def _coarse_scores(self, c, refs, z, d, lp=None):
        """Exhaustive hard-pose scores, reduced one class chunk at a time. refs (bh_a, K R, b_al) and
        z (bh_a, b_al, n T1) = q Ey: the batched product sums over y for each x column, c["ExT"] (T1, bh_a) then
        over x (_batch's E-step).

        Local refinement needs only a score and best pose per (class, particle).
        Keeping the full (Ty, K*R, n, Tx) likelihood and its class-major copy
        alive during refinement wastes memory and bandwidth. Each chunk contains
        complete classes so pose indices and first-maximum tie handling stay the same.
        """
        K, R, T1, bh_a = self.p.n_classes, c["R"], c["T1"], refs.shape[0]
        n = d.shape[0]
        kc = max(1, int(COARSE_BYTES / (bh_a * n * T1 * 8)) // R)       # classes per chunk: its (bh_a, kc R, n T1) product
        scores = d.new_empty((K, n))
        poses = torch.empty((K, n), dtype=torch.long, device=d.device)
        # This path needs only the maximum. Evidence, contrast fitting
        # and priors on individual orientations keep the full calculation.
        fused = False
        if (gpu.uses_cuda(d.device) and T1 == 5 and R * T1 * T1 <= 2048 and bh_a <= 128
                and lp is None and not self.p.particle_scale and not c["by_evidence"] and c["temp"] == 1.
                and not torch.are_deterministic_algorithms_enabled() and not torch.is_autocast_enabled()
                and os.getenv("CELERIS_CLASS_SHIFT", "1") != "0"):
            phase, prior = c["ExT"], c["logprior"]
            fused = (gpu.sm80_or_newer(d.device) and refs.dtype == z.dtype == phase.dtype == torch.complex64
                     and d.dtype == prior.dtype == torch.float32 and d.is_contiguous() and d.numel() < 2**31
                     and phase.is_contiguous() and prior.is_contiguous() and not phase.is_conj()
                     and not any(t.requires_grad or t.is_neg() for t in (refs, z, d, phase, prior))
                     and max(2 * bh_a, T1) * kc * R * n * T1 < 2**31 and splat.enabled(d))
        for k0 in range(0, K, kc):
            k1 = min(K, k0 + kc)
            m0, m1 = k0 * R, k1 * R
            a = torch.matmul(refs[:, m0:m1], z)
            if fused:
                with gpu.optional_kernel("Class2D coarse maximum"):
                    splat.class_pose_max(phase, a, d[:, m0:m1], prior[m0:m1], R, scores[k0:k1], poses[k0:k1])
                    del a
                    continue
                fused = False
            ll = torch.matmul(c["ExT"], a.view(bh_a, -1)).real.reshape(T1, m1 - m0, n, T1)     # [tx, m, n, ty]
            del a
            if self.p.particle_scale:
                ll = ll.clamp_min(0).square().div_(d[:, m0:m1].T.clamp_min(1e-30)[None, :, :, None])
            else:
                ll = ll * 2 - d[:, m0:m1].T[None, :, :, None]
            ll.add_(c["logprior"][None, m0:m1, None, None])
            if lp is not None:
                ll.view(T1, k1 - k0, R, n, T1).add_(lp.T[None, None, :, :, None])
            if c["temp"] != 1.0:
                ll.div_(c["temp"])
            llv = ll.view(T1, k1 - k0, R, n, T1).permute(1, 3, 2, 4, 0).reshape(k1 - k0, n, -1)   # (.., r, ty, tx)
            mx, arg = llv.max(-1)
            scores[k0:k1] = torch.logsumexp(llv, -1) if c["by_evidence"] else mx
            poses[k0:k1] = arg
            del ll, llv
        return scores, poses

    def _fine_refs(self, up_al, psi, dpsi, b_al, kmask, n_pairs, room=None):
        """The local fine stage's references as one table of the pass: (H, K R, J, b_al, bh_a) complex64, row k R + r
        holding class k at psi[r] + dpsi (J fine angles), from the oversampled class images up_al (H, K, 2 b_al,
        2 b_al), bilinear, masked by kmask - what _batch_refine builds for every (particle, class) pair of every
        batch (a rotation grid, a resampled image and a transform per pair and fine angle: 18 a particle with 2
        classes and 9 angles) depends only on the class, its coarse angle and the fine offset. None (built per pair)
        when the table is past FINE_REFS_BYTES or FINE_REFS_SHARE of a GPU's free memory, or has more rows than the
        pass has pairs (n_pairs). The same angles (psi[r] + dpsi[j], as the pair's), grids, samples and transforms as
        per pair: on the CPU the same bits (CUDA: the same Class2D results). room: bytes the table may take instead of
        those limits (iterate, after the batch size: what the GPUs have beside the batches' plan)."""
        H, K = up_al.shape[:2]
        R, J, bh_a = len(psi), len(dpsi), b_al // 2 + 1
        nbytes = H * K * R * J * b_al * bh_a * 8
        cap = os.environ.get("CELERIS_FINE_REFS_GB", "")            # (benchmarks: GB instead of FINE_REFS_BYTES; 0: per pair)
        if K * R > n_pairs or nbytes > (float(cap) * 1e9 if cap else FINE_REFS_BYTES if room is None else room):
            return None
        if room is None and any(gpu.is_gpu(d) and nbytes > FINE_REFS_SHARE * gpu_free(d) for d in self.devs):
            return None
        ang = (psi[:, None] + dpsi[None]).reshape(-1)                       # (R J,), as the pair's psi_c + dpsi
        out = torch.empty((H, K * R, J, b_al, bh_a), dtype=torch.complex64, device=self.dev)
        na = 64                                                             # angles a step (as _make_refs)
        kc = max(1, int(REFS_BYTES / (na * b_al * (8 * b_al + 16 * bh_a))))
        for a0 in range(0, R * J, na):
            grid = rot_grid(ang[a0:a0 + na], b_al, 2 * b_al)                # (a, b_al, b_al, 2)
            for h in range(H):
                for k0 in range(0, K, kc):
                    u = up_al[h, k0:k0 + kc]
                    img = F.grid_sample(u[None].expand(len(grid), -1, -1, -1), grid, mode="bilinear",
                                        padding_mode="zeros", align_corners=False)          # (a, k, b_al, b_al)
                    ft = (torch.fft.rfft2(img, norm="forward") * kmask).to(torch.complex64)
                    out[h, k0 * R:(k0 + len(u)) * R].view(len(u), R * J, b_al, bh_a)[:, a0:a0 + na] = ft.transpose(0, 1)
                    del img, ft
        return out

    def _fixed_psi_set(self):
        """Params.align shift_membrane: each particle's fixed in-plane angle (deg, class frame: its membrane normal turned
        up, as membrane_psi_sigma_deg's target; 0 where the normal is missing)."""
        if self.membrane_normal is None:
            raise ValueError("align shift_membrane: these particles have no membrane normals (pick them with Pick "
                             "membrane, then Extract)")
        self._fixed_psi = torch.nan_to_num(torch.remainder(self.membrane_normal + 90.0, 360.0), nan=0.0)

    def _batch(self, dev, c, idx, acc):
        """One batch of one half set. With Params.align shift_membrane the batch searches only the rotations its
        particles are fixed at (the grid angle nearest each one's membrane normal), not every one."""
        if not c.get("rot_fixed"):
            return self._batch_all(dev, c, idx, acc)
        K, R = self.p.n_classes, c["R"]
        tgt = self._fixed_psi[torch.as_tensor(idx)]
        r_own = (torch.round(tgt / (360.0 / R)).long() % R).to(dev)
        rs = torch.unique(r_own)
        Rn = len(rs)
        sel = (torch.arange(K, device=dev)[:, None] * R + rs[None, :]).reshape(-1)
        c2 = dict(c, R=Rn, M=K * Rn, refs_x=c["refs_x"][:, :, sel], r2w=c["r2w"][:, sel], logprior=c["logprior"][sel],
                  psi=c["psi"][rs], rot_allow=rs[None, :] == r_own[:, None])
        loc = dict(acc, numer=acc["numer"].new_zeros((acc["numer"].shape[0], K * Rn, acc["numer"].shape[2])),
                   dm2=acc["dm2"].new_zeros((K * Rn, acc["dm2"].shape[1])))
        self._batch_all(dev, c2, idx, loc)
        acc["numer"][:, sel] += loc["numer"]
        acc["dm2"][sel] += loc["dm2"]

    def _batch_all(self, dev, c, idx, acc):
        p, K = self.p, self.p.n_classes
        b, b_al, R, M, T1, mc = c["b"], c["b_al"], c["R"], c["M"], c["T1"], c["mc"]
        bh, bh_a = b // 2 + 1, b_al // 2 + 1
        hset = int(self._half(np.asarray([int(idx[0])]))[0]) if c["refs_x"].shape[0] == 2 else 0   # half-pure batches
        refs, r2w = c["refs_x"][hset], c["r2w"][hset]
        w8, tg, ExT, Ey, E2 = c["w8"], c["tg"], c["ExT"], c["Ey"], c["E2"]
        fy, fx = freqs(b, dev)
        fy_a, fx_a = freqs(b_al, dev)
        fy2, fx2 = freqs(2 * b, dev)
        ph = TWO_PI / self.box_a
        n = len(idx)
        x = self._fetch(idx, dev, b)                       # reconstruction box
        x_a = ft_resize(x, b_al)                           # alignment box
        ctfp = _take(self.ctf_p, idx).to(dev)
        ctf = self._ctf(ctfp, fy, fx, self.box_a)
        # the alignment box's CTF cropped from the reconstruction box's (bit-identical on the GPU; not for an odd box,
        # whose middle row ft_resize leaves empty)
        ctf_a = ft_resize(ctf, b_al) if b_al % 2 == 0 and b_al <= b else self._ctf(ctfp, fy_a, fx_a, self.box_a)
        t0 = _take(self.offsets, idx).to(dev)  # (n, 2) (x, y)
        new = ~_take(self.seen, idx)
        if "blob" in c and new.any():
            t0[new.to(dev)] = self._precenter(x_a[new.to(dev)], ctf_a[new.to(dev)], c["blob"], b_al)

        def ramp(fy_, fx_):
            return torch.exp(-1j * ph * (fy_[None, :, None] * t0[:, 1, None, None]
                                         + fx_[None, None, :] * t0[:, 0, None, None]))
        ramp0_a = ramp(fy_a, fx_a)
        q = torch.conj(x_a) * ctf_a * w8 * ramp0_a                                   # (n, b_al, bh_a)
        # ---- E-step: CC[ty, m, n, tx] = Re sum_f q R_m Ex Ey  (two fp32 complex GEMMs: over y for each x column,
        # then over x. The other order - over x for each y row - is the same sum with an inner dimension of bh_a
        # and a second product and intermediate twice the size: the pair took 1.4-1.55x the time, boxes 28-96)
        z = (q[..., None] * Ey[None, :, None, :]).permute(2, 1, 0, 3).reshape(bh_a, b_al, n * T1)
        d = ((ctf_a * ctf_a) * w8).reshape(n, -1) @ r2w.T                       # (n, M)
        lp = self._psi_logprior(idx, c["psi"], dev)                              # (n, R) or None
        if c.get("rot_allow") is not None:                                       # each particle at its own angle only
            la = torch.zeros(c["rot_allow"].shape, device=dev).masked_fill_(~c["rot_allow"], float("-inf"))
            lp = la if lp is None else lp + la
        if c.get("refine"):
            mx, arg = self._coarse_scores(c, refs, z, d, lp)
        else:
            ll = torch.empty((T1, M, n, T1), device=dev)
            for m0 in range(0, M, mc):
                m1 = min(M, m0 + mc)
                a = torch.matmul(refs[:, m0:m1], z)                                  # (bh_a, mc, n*T1)
                ll[:, m0:m1] = torch.matmul(ExT, a.view(bh_a, -1)).real.view(T1, m1 - m0, n, T1).permute(3, 1, 2, 0)
                del a
            if p.particle_scale:
                # max_a 2a CC - a^2 d = CC^2/d at a = CC/d (varying particle contrast).
                ll.clamp_(min=0).pow_(2).div_(d.T.clamp_min(1e-30)[None, :, :, None]).add_(c["logprior"][None, :, None, None])
            else:
                ll.mul_(2).sub_(d.T[None, :, :, None]).add_(c["logprior"][None, :, None, None])
            if lp is not None:
                ll.view(T1, K, R, n, T1).add_(lp.T[None, None, :, :, None])
            if c.get("lock_class"):  # polishing: refine poses inside each particle's converged class only
                cur = _take(self.cls, idx).to(dev)
                same = (torch.arange(M, device=dev)[:, None] // R) == cur[None, :]   # (M, n)
                ll.masked_fill_(~same[None, :, :, None], float("-inf"))
            if c["temp"] != 1.0:
                ll.div_(c["temp"])
        if p.hard_pose:
            # maximum over poses: soft over classes, each class takes its best pose only
            if not c.get("refine"):
                llv = ll.view(T1, K, R, n, T1).permute(1, 3, 2, 0, 4).reshape(K, n, R * T1 * T1)
                mx, arg = llv.max(-1)                                                  # (K, n)
                if c["by_evidence"]:  # class evidence summed over poses; each keeps its best pose
                    mx = torch.logsumexp(llv, -1)
            lse = torch.logsumexp(mx, dim=0)                                           # (n,)
            badn = ~torch.isfinite(lse)
            if badn.any():  # one non-finite particle would make every class NaN: park it in class 0, weight 0
                self._report_bad(idx, badn, x)
                acc["nbad"] += badn.sum()
                mx[:, badn] = float("-inf")
                mx[0, badn] = 0.0
                lse = torch.where(badn, torch.zeros_like(lse), lse)
                if c.get("refine"):
                    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            if c.get("refine"):
                del z, q, d, ramp0_a
                return self._batch_refine(dev, c, idx, acc, x, x_a, ctf, ctf_a, ctfp, t0, mx, arg, badn, hset)
            cpost = torch.exp(mx - lse[None])                                          # class posterior (K, n)
            cpost[:, badn] = 0.0
            r_, rest = arg // (T1 * T1), arg % (T1 * T1)
            ty_, tx_ = rest // T1, rest % T1
            kk = torch.arange(K, device=dev)[:, None].expand(K, n)
            nn = torch.arange(n, device=dev)[None, :].expand(K, n)
            ll.zero_()
            ll[ty_, kk * R + r_, nn, tx_] = cpost
            wts = ll
            wnm = wts.sum((0, 3))
            sw, kord = torch.sort(cpost.T, dim=1, descending=True)                     # (n, K)
            kb = kord[:, 0]
            ar = torch.arange(n, device=dev)
            best = ((kb * R + r_[kb, ar]) * T1 + ty_[kb, ar]) * T1 + tx_[kb, ar]
        else:
            if c.get("likelihood_only"):
                lse = torch.logsumexp(ll, dim=(0, 1, 3))
            else:
                top, best = _class_top_poses(ll)
                lse = splat.class_logsumexp(ll, top[:, 0])
            badn = ~torch.isfinite(lse)
            if badn.any():                                                            # drop broken particles
                self._report_bad(idx, badn, x)
                acc["nbad"] += badn.sum()
                ll[:, :, badn, :] = float("-inf")
                ll[0, 0, badn, 0] = 0.0
                lse = torch.where(badn, torch.zeros_like(lse), lse)
            if badn.any():
                top, best = _class_top_poses(ll)
            wnm = splat.class_posterior_(ll, lse, marginal=True)
            wts = ll
            sw = torch.exp(top - lse[:, None])

        if badn.any():  # a broken image must not reach the class sums
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            wts[:, :, badn, :] = 0.0    # (soft pose parked it at weight 1 in class 0: dm2, pop, cpost; hard: 0 already)
            sw[badn] = 0.0
            wnm[:, badn] = 0.0
        # ---- per-particle bookkeeping (best hypothesis), written back to host state
        bm_, bt = best // (T1 * T1), best % (T1 * T1)
        x2 = x_a.abs() ** 2

        # ---- M-step accumulation (exact marginalisation, transposed GEMMs).
        # Averaging only, so fp16 tensor cores with fp32 accumulation (rel. error ~5e-4 << noise).
        # (the reconstruction box's ramp is made here: the local fine stage - most passes - returned above and
        # shifts each particle by its own fine offset, so a ramp made before the E-step was n b bh complex
        # exponentials a batch that nothing read)
        y = ctf * x * torch.conj(ramp(fy, fx)) * self.store_scale                           # aligned to t0, O(1) scale
        wnm = wts.sum((0, 3))                                                         # (M, n)
        cp = wnm.view(K, R, n).sum(1)                                                 # class posterior (K, n)
        self._store(idx, bm_ // R, c["psi"][bm_ % R],
                    (t0 + torch.stack([tg[bt % T1], tg[bt // T1]], 1)).clamp_(-p.max_offset_a, p.max_offset_a),
                    sw[:, 0], (torch.cumsum(sw, 1) < 0.999).sum(1) + 1, lse - (x2 * w8).reshape(n, -1).sum(1), cp)
        acc["enc"] += (1.0 / (cp * cp).sum(0).clamp_min(1e-12)).sum()                 # effective no. of classes
        c2all = self._ctf(ctfp, fy2, fx2, 2 * self.box_a) ** 2              # (n, 2b, b+1), 2x oversampled
        # batches hold one odd/even half-set only (FRC regulariser); _run_pass keeps the halves apart
        g1, g2 = _class_rows(y, c["Exr"], self._mdt)
        del y
        compact = (gpu.nvidia_arch(dev) is not None and not wts.requires_grad
                   and not torch.are_deterministic_algorithms_enabled()
                   and os.getenv("CELERIS_CLASS_COMPACT", "1") != "0")
        rows = _class_numerator(acc["numer"], wts, wnm, E2, g1, g2, mc, self.store_scale, compact=compact)
        del wts, g1, g2
        _class_denominator(acc["dm2"], wnm.to(self._mdt), c2all.reshape(n, -1).to(self._mdt), rows, mc)
        acc["sumx2"] += x2.sum(0)
        acc["pop"] += wnm.view(K, R, n).sum((1, 2)).to(acc["pop"].dtype)


    def _batch_refine(self, dev, c, idx, acc, x, x_a, ctf, ctf_a, ctfp, t0, mx, arg, badn, hset, chunk=None):
        """Local fine search around the coarse optimum of each particle's best classes, then the M-step by direct
        rotation into the class frame at the fine pose (hard pose: soft over classes, one pose per class).
        chunk: particles per step (None: as many as keep the pair temporaries - rotation grids, rotated references
        and their products, ~24 J b_al^2 bytes a pair - within 0.4 GB, at least 96: small boxes in few steps, each
        step's ~60 kernels were launch-bound)."""
        if self.p.preserve_rare:        # the minority-discovery profile: its own fine stage and M-step (below)
            return self._batch_refine_rare(dev, c, idx, acc, x, x_a, ctf, ctf_a, ctfp, t0, mx, arg, badn, hset, chunk)
        p, K = self.p, self.p.n_classes
        b, b_al, T1, C = c["b"], c["b_al"], c["T1"], c["C"]
        tg, dpsi, sg, w8 = c["tg"], c["dpsi"], c["sg"], c["w8"]
        J, S = len(dpsi), len(sg)
        if chunk is None:
            chunk = max(96, int(REFINE_BYTES / (C * 24 * J * b_al * b_al)))
        ph = TWO_PI / self.box_a
        fy, fx = freqs(b, dev)
        fy_a, fx_a = freqs(b_al, dev)
        r_, rest = arg // (T1 * T1), arg % (T1 * T1)
        ty_, tx_ = rest // T1, rest % T1
        n = len(idx)
        fine = c.get("fine")            # (the fine references of the pass as a table, else built per pair from up)
        if fine is not None:
            fine = fine[min(hset, len(fine) - 1)]
        else:
            up = c["up_al"][min(hset, len(c["up_al"]) - 1)]
        cp_all = torch.zeros((K, n), device=dev)
        best_cls = torch.zeros(n, dtype=torch.long, device=dev)
        best_psi = torch.zeros(n, device=dev)
        best_t = torch.zeros((n, 2), device=dev)
        lse_all = torch.zeros(n, device=dev)
        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk)
            m = i1 - i0
            mxc = mx[:, i0:i1]
            topv, topk = mxc.topk(C, dim=0)                                             # (C, m)
            kp = topk.T.reshape(-1)                                                    # pairs, particle-major
            ip = torch.arange(m, device=dev).repeat_interleave(C)                      # chunk-local particle
            g = ip + i0
            P = len(kp)
            tc = t0[g] + torch.stack([tg[tx_[kp, g]], tg[ty_[kp, g]]], 1)              # coarse best shift (x, y)
            psi_c = c["psi"][r_[kp, g]]
            # references of class k at psi_c + dpsi (built per pair, like _make_refs)
            ang = (psi_c[:, None] + dpsi[None]).reshape(-1)
            if fine is not None:        # the pass's table (_fine_refs): class k at its coarse angle, the J fine ones
                Rf = fine[kp * c["R"] + r_[kp, g]]
            else:
                grid = rot_grid(ang, b_al, 2 * b_al).view(P, J * b_al, b_al, 2)
                img = F.grid_sample(up[kp][:, None], grid, mode="bilinear", padding_mode="zeros",
                                    align_corners=False)              # (bilinear: Params.ref_interp)
                Rf = (torch.fft.rfft2(img.view(P, J, b_al, b_al), norm="forward") * c["kmask_a"]).to(torch.complex64)
                del img, grid
            xa, ca = x_a[g], ctf_a[g]
            ramp_c = torch.exp(-1j * ph * (fy_a[None, :, None] * tc[:, 1, None, None] + fx_a[None, None, :] * tc[:, 0, None, None]))
            q = torch.conj(xa) * ca * w8 * ramp_c                                     # (P, b_al, bh_a)
            cc = (c["EyfT"] @ ((q[:, None] * Rf) @ c["Exf"])).real                      # (P, J, S[y], S[x])
            d = ((ca * ca * w8)[:, None] * Rf.abs() ** 2).sum((-2, -1))                # (P, J)
            if p.particle_scale:    # the coarse stage's objective: max_a 2a CC - a^2 d = CC^2 / d
                ll = cc.clamp_min(0).square() / d.clamp_min(1e-30)[..., None, None]
            else:
                ll = 2 * cc - d[..., None, None]
            ll = ll + c["logprior_k"][kp][:, None, None, None]
            lpj = None if self.psi_target is None else self._psi_logprior(      # (g.cpu() waits for the GPU)
                idx[g.cpu()] if torch.is_tensor(idx) else np.asarray(idx)[g.cpu().numpy()], ang.view(P, J), dev, pair=True)
            if lpj is not None:
                ll = ll + lpj[:, :, None, None]
            if c["temp"] != 1.0:
                ll = ll / c["temp"]
            val, am = ll.view(P, -1).max(1)
            jb, sy, sx = am // (S * S), (am // S) % S, am % S
            val = torch.where(torch.isfinite(val), torch.maximum(val, topv.T.reshape(-1)), topv.T.reshape(-1))
            mx2 = mxc.clone()
            if not c["by_evidence"]:  # (by evidence: the class posterior stays the coarse grid's summed likelihood)
                mx2[topk, torch.arange(m, device=dev)[None].expand(C, m)] = val.view(m, C).T
            lse = torch.logsumexp(mx2, 0)
            cpost = torch.exp(mx2 - lse[None])
            bad = badn[i0:i1]
            cpost = cpost.masked_fill(bad[None], 0.0)                                  # (no host sync)
            cp_all[:, i0:i1] = cpost
            lse_all[i0:i1] = torch.where(bad, torch.zeros_like(lse), lse)
            wp = cpost[kp, ip]
            wp = wp / wp.view(m, C).sum(1).clamp_min(1e-12)[ip]                      # weights of the refined classes
            wp = torch.where(bad[ip], torch.zeros_like(wp), wp)
            psi_f = psi_c + dpsi[jb]
            t_f = tc + torch.stack([sg[sx], sg[sy]], 1)
            bi = wp.view(m, C).argmax(1)
            sel = torch.arange(m, device=dev) * C + bi
            best_cls[i0:i1], best_psi[i0:i1], best_t[i0:i1] = kp[sel], psi_f[sel], t_f[sel]
            # residual power of the fitted model (noise estimate), alignment box, particle frame
            model = ca * Rf[torch.arange(P, device=dev), jb] * torch.exp(
                -1j * ph * (fy_a[None, :, None] * t_f[:, 1, None, None] + fx_a[None, None, :] * t_f[:, 0, None, None]))
            acc["res"] += (wp[:, None, None] * (model.abs() ** 2 - 2 * (torch.conj(xa) * model).real)).sum(0)
            del Rf, q, cc, model
            # M-step: CTF-weighted particle shifted by -t and rotated by -psi into the class frame
            # Broken images were blanked once by _batch. A bad.any() here forces
            # a GPU-to-host synchronization for every refinement chunk.
            y = ctf[g] * x[g] * torch.exp(1j * ph * (fy[None, :, None] * t_f[:, 1, None, None] + fx[None, None, :] * t_f[:, 0, None, None]))
            rim = F.grid_sample(upsample2(y, b)[:, None], rot_grid(-psi_f, b, 2 * b), mode="bilinear",
                                align_corners=False)[:, 0]                             # (P, b, b)
            _iadd(acc["num"], 0, kp, rim * wp[:, None, None])
            c2 = self._ctf(ctfp[g], fy, fx, self.box_a, ang_offset_deg=psi_f) ** 2
            _iadd(acc["den"], 0, kp, c2 * wp[:, None, None])
            _iadd(acc["pop"], 0, kp, wp.to(acc["pop"].dtype))
            del y, rim, c2
        # ---- per-particle bookkeeping
        x2 = x_a.abs() ** 2
        sw, _ = torch.sort(cp_all.T, dim=1, descending=True)
        self._store(idx, best_cls, torch.remainder(best_psi, 360.0), best_t.clamp_(-p.max_offset_a, p.max_offset_a),
                    sw[:, 0], (torch.cumsum(sw, 1) < 0.999).sum(1) + 1, lse_all - (x2 * w8).reshape(n, -1).sum(1), cp_all)
        enc = 1.0 / (cp_all * cp_all).sum(0).clamp_min(1e-12)
        acc["enc"] += torch.where(badn, torch.zeros_like(enc), enc).sum()       # (a boolean index waits for the GPU)
        acc["sumx2"] += x2.sum(0)

    def _batch_refine_rare(self, dev, c, idx, acc, x, x_a, ctf, ctf_a, ctfp, t0, mx, arg, badn, hset, chunk=None):
        """_batch_refine of Params.preserve_rare: the fine search covers the classes holding refine_mass of each
        particle's coarse class posterior (refine_classes to refine_classes_max of them), every other class keeps its
        posterior weight at its coarse pose, and that one posterior (tails below posterior_floor dropped, normalised
        once) drives the reconstruction, the noise estimate, the populations and the stored scores.
        chunk: particles per step (None: fine-pair temporaries, ~24 J b_al^2 bytes a pair, within 0.4 GB, at least
        16); the coarse contributions are accumulated in pair chunks bounded by memory."""
        p, K = self.p, self.p.n_classes
        b, b_al, T1, C = c["b"], c["b_al"], c["T1"], c["C"]
        Cmax = c.get("Cmax", C)
        tg, dpsi, sg, w8 = c["tg"], c["dpsi"], c["sg"], c["w8"]
        J, S = len(dpsi), len(sg)
        if chunk is None:
            chunk = max(16, int(REFINE_BYTES / (Cmax * 24 * J * b_al * b_al)))
        ph = TWO_PI / self.box_a
        fy, fx = freqs(b, dev)
        fy_a, fx_a = freqs(b_al, dev)
        r_, rest = arg // (T1 * T1), arg % (T1 * T1)
        ty_, tx_ = rest // T1, rest % T1
        n = len(idx)
        fine = c.get("fine")            # (the fine references of the pass as a table, else built per pair from up)
        if fine is not None:
            fine = fine[min(hset, len(fine) - 1)]
        else:
            up = c["up_al"][min(hset, len(c["up_al"]) - 1)]
        coarse_refs = c["refs_x"][hset].permute(1, 2, 0)  # (K*R, b_al, bh_al), a view
        cp_all = torch.zeros((K, n), device=dev)
        best_cls = torch.zeros(n, dtype=torch.long, device=dev)
        best_psi = torch.zeros(n, device=dev)
        best_t = torch.zeros((n, 2), device=dev)
        lse_all = torch.zeros(n, device=dev)
        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk)
            m = i1 - i0
            mxc = mx[:, i0:i1]
            topv, topk = mxc.topk(Cmax, dim=0)
            coarse_lse = torch.logsumexp(mxc, 0)
            coarse_prob = torch.exp(topv - coarse_lse[None])
            rank = torch.arange(Cmax, device=dev)[:, None]
            refine_pair = ((coarse_prob.cumsum(0) - coarse_prob < p.refine_mass) | (rank < C))
            fine_rank, ip = torch.nonzero(refine_pair, as_tuple=True)
            kp = topk[fine_rank, ip]
            g = ip + i0
            P = len(kp)
            tc = t0[g] + torch.stack([tg[tx_[kp, g]], tg[ty_[kp, g]]], 1)              # coarse best shift (x, y)
            psi_c = c["psi"][r_[kp, g]]
            # references of class k at psi_c + dpsi (built per pair, like _make_refs)
            ang = (psi_c[:, None] + dpsi[None]).reshape(-1)
            if fine is not None:        # the pass's table (_fine_refs): class k at its coarse angle, the J fine ones
                Rf = fine[kp * c["R"] + r_[kp, g]]
            else:
                grid = rot_grid(ang, b_al, 2 * b_al).view(P, J * b_al, b_al, 2)
                img = F.grid_sample(up[kp][:, None], grid, mode="bilinear", padding_mode="zeros",
                                    align_corners=False)              # (bilinear: Params.ref_interp)
                Rf = (torch.fft.rfft2(img.view(P, J, b_al, b_al), norm="forward") * c["kmask_a"]).to(torch.complex64)
                del img, grid
            xa, ca = x_a[g], ctf_a[g]
            ramp_c = torch.exp(-1j * ph * (fy_a[None, :, None] * tc[:, 1, None, None] + fx_a[None, None, :] * tc[:, 0, None, None]))
            q = torch.conj(xa) * ca * w8 * ramp_c                                     # (P, b_al, bh_a)
            cc = (c["EyfT"] @ ((q[:, None] * Rf) @ c["Exf"])).real                      # (P, J, S[y], S[x])
            d = ((ca * ca * w8)[:, None] * Rf.abs() ** 2).sum((-2, -1))                # (P, J)
            ll = 2 * cc - d[..., None, None] + c["logprior_k"][kp][:, None, None, None]
            lpj = None if self.psi_target is None else self._psi_logprior(      # (g.cpu() waits for the GPU)
                idx[g.cpu()] if torch.is_tensor(idx) else np.asarray(idx)[g.cpu().numpy()], ang.view(P, J), dev, pair=True)
            if lpj is not None:
                ll = ll + lpj[:, :, None, None]
            if c["temp"] != 1.0:
                ll = ll / c["temp"]
            val, am = ll.view(P, -1).max(1)
            jb, sy, sx = am // (S * S), (am // S) % S, am % S
            coarse_val = mxc[kp, ip]
            # A coarse optimum is always an allowed pose. If roundoff or a broken fine
            # score makes it win, retain its pose as well as its score.
            fallback = ~torch.isfinite(val)
            fallback |= val <= ll[:, J // 2, S // 2, S // 2]
            if not c["by_evidence"]:
                fallback |= val <= coarse_val
            jb = torch.where(fallback, torch.full_like(jb, J // 2), jb)
            sy = torch.where(fallback, torch.full_like(sy, S // 2), sy)
            sx = torch.where(fallback, torch.full_like(sx, S // 2), sx)
            val = torch.where(fallback, coarse_val, val)
            mx2 = mxc.clone()
            if not c["by_evidence"]:  # (by evidence: the class posterior stays the coarse grid's summed likelihood)
                mx2[kp, ip] = val
            lse = torch.logsumexp(mx2, 0)
            cpost = torch.exp(mx2 - lse[None])
            bad = badn[i0:i1]
            # One posterior everywhere. Only float-noise tails may be pruned; coarse
            # candidates outside the fine search retain their probability and pose.
            cpost = cpost.masked_fill(bad[None] | (cpost < min(max(p.posterior_floor, 0.0), 1.0 / K)), 0.0)
            cpost = cpost / cpost.sum(0).clamp_min(1e-30)[None]
            cp_all[:, i0:i1] = cpost
            lse_all[i0:i1] = torch.where(bad, torch.zeros_like(lse), lse)
            psi_f = psi_c + dpsi[jb]
            t_f = tc + torch.stack([sg[sx], sg[sy]], 1)
            fine_refs = Rf[torch.arange(P, device=dev), jb]
            # Use exactly the coarse reference if its score won the fine search.
            fine_refs = torch.where(fallback[:, None, None], coarse_refs[kp * c["R"] + r_[kp, g]], fine_refs)
            del Rf, q, cc, ll
            poses = c["psi"][r_[:, i0:i1]].clone()
            shifts = t0[None, i0:i1] + torch.stack([tg[tx_[:, i0:i1]], tg[ty_[:, i0:i1]]], -1)
            poses[kp, ip], shifts[kp, ip] = psi_f, t_f
            lookup = torch.full((K, m), -1, device=dev, dtype=torch.long)
            lookup[kp, ip] = torch.arange(P, device=dev)
            winner = cpost.argmax(0)
            ar = torch.arange(m, device=dev)
            best_cls[i0:i1] = winner
            best_psi[i0:i1], best_t[i0:i1] = poses[winner, ar], shifts[winner, ar]
            # Bound fallback work by pair memory, not K. Broad posteriors can have
            # more coarse contributions than finely searched candidates.
            ak, ai = torch.nonzero(cpost > 0, as_tuple=True)
            pair_chunk = max(16, int(0.15e9 / (64 * b * b)))
            for j0 in range(0, len(ak), pair_chunk):
                k, ipart = ak[j0:j0 + pair_chunk], ai[j0:j0 + pair_chunk]
                gpart = ipart + i0
                wt = cpost[k, ipart]
                ps, tr = poses[k, ipart], shifts[k, ipart]
                ref = coarse_refs[k * c["R"] + r_[k, gpart]].clone()
                fi = lookup[k, ipart]
                refined = fi >= 0
                ref[refined] = fine_refs[fi[refined]]
                model = ctf_a[gpart] * ref * torch.exp(-1j * ph * (
                    fy_a[None, :, None] * tr[:, 1, None, None] + fx_a[None, None, :] * tr[:, 0, None, None]))
                acc["res"] += (wt[:, None, None] * (model.abs() ** 2 - 2 * (x_a[gpart].conj() * model).real)).sum(0)
                y = ctf[gpart] * x[gpart] * torch.exp(1j * ph * (
                    fy[None, :, None] * tr[:, 1, None, None] + fx[None, None, :] * tr[:, 0, None, None]))
                rim = F.grid_sample(upsample2(y, b)[:, None], rot_grid(-ps, b, 2 * b), mode="bilinear",
                                    align_corners=False)[:, 0]
                _iadd(acc["num"], 0, k, rim * wt[:, None, None])
                c2 = self._ctf(ctfp[gpart], fy, fx, self.box_a, ang_offset_deg=ps) ** 2
                _iadd(acc["den"], 0, k, c2 * wt[:, None, None])
                _iadd(acc["pop"], 0, k, wt.to(acc["pop"].dtype))
        # ---- per-particle bookkeeping
        x2 = x_a.abs() ** 2
        sw, _ = torch.sort(cp_all.T, dim=1, descending=True)
        self._store(idx, best_cls, torch.remainder(best_psi, 360.0), best_t.clamp_(-p.max_offset_a, p.max_offset_a),
                    sw[:, 0], (torch.cumsum(sw, 1) < 0.999).sum(1) + 1, lse_all - (x2 * w8).reshape(n, -1).sum(1), cp_all)
        enc = 1.0 / (cp_all * cp_all).sum(0).clamp_min(1e-12)
        acc["enc"] += torch.where(badn, torch.zeros_like(enc), enc).sum()       # (a boolean index waits for the GPU)
        acc["sumx2"] += x2.sum(0)

    def _store(self, idx, cls, psi, offsets, maxprob, nsig, loglik, cpost):
        """Write a batch's per-particle results (on the GPU) into the host state: two copies to the host, not one (and
        one wait for the GPU) per array."""
        f = torch.cat([psi[:, None], offsets, maxprob[:, None], loglik[:, None], cls[:, None].float(),
                       nsig[:, None].float()], 1).cpu()                 # (class and count numbers are exact in float32)
        f, ix = f.numpy(), idx.numpy()
        self.psi.numpy()[ix], self.offsets.numpy()[ix], self.maxprob.numpy()[ix] = f[:, 0], f[:, 1:3], f[:, 3]
        self.loglik.numpy()[ix], self.cls.numpy()[ix], self.nsig.numpy()[ix] = f[:, 4], f[:, 5], f[:, 6]
        # numpy's scatter: torch's host setitem / index_copy_ of these (n, K) fp16 rows is parallelised over all the
        # cores and took 6-70 ms a call on a busy machine (12-36 us on one thread); the same values either way
        self.cpost.numpy()[idx.numpy()] = cpost.T.to(torch.float16).cpu().numpy()

    # --------------------------------------------------------------------
    def _rotate_back(self, numer, dm2, psi, b):
        """Sum the per-rotation accumulators in the class frame (rotate by -psi)."""
        K, R = self.p.n_classes, len(psi)
        bh = b // 2 + 1
        num_real = torch.zeros((K, b, b), device=self.dev)
        den_full = torch.zeros((K, b, b), device=self.dev)
        numer = numer.permute(1, 0, 2).reshape(K, R, b, bh)
        dm2 = dm2.view(K, R, 2 * b, b + 1)
        # 16 rotations of FINISH_BYTES of classes at a time (all classes for most runs): the oversampled images of
        # 16 rotations of every class were 16 K (2b)^2 x 4 bytes, twice, beside the accumulators (K 200, box 256: 3.4 GB)
        kc = max(1, int(FINISH_BYTES / (16 * (2 * b) ** 2 * 12)))
        for r0 in range(0, R, 16):
            r1 = min(R, r0 + 16)
            g = rot_grid(-psi[r0:r1], b, 2 * b)
            for k0 in range(0, K, kc):
                k1 = min(K, k0 + kc)
                up = upsample2(numer[k0:k1, r0:r1].transpose(0, 1), b)                    # (r, k, 2b, 2b)
                num_real[k0:k1] += F.grid_sample(up, g, mode="bilinear", align_corners=False).sum(0)
                del up
                dfull = half_to_full_centered(dm2[k0:k1, r0:r1].transpose(0, 1), 2 * b)    # (r, k, 2b, 2b)
                den_full[k0:k1] += F.grid_sample(dfull, g, mode="bilinear", align_corners=False).sum(0)
                del dfull
        num_k = torch.fft.rfft2(num_real, norm="forward")
        den_k = torch.fft.ifftshift(den_full, dim=(-2, -1))[..., :bh]
        return num_k, den_k

    def _shape_mask(self, ft, b, apix, circle):
        """Per-class soft envelope of the density (20 A low-pass, > 15 % of max, dilated ~12 A, soft 8 A edge).
        Keeps the solvent around compact views flat, so noise cannot build a pattern there for particles to
        align to (the 'honeycomb' around top views)."""
        fy, fx = freqs(b, self.dev)
        k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / self.box_a
        low = torch.fft.irfft2(ft * torch.exp(-0.5 * (k * 20.0) ** 2), s=(b, b), norm="forward") * circle
        core = (low > self.p.solvent_thresh * low.amax((1, 2), keepdim=True)).float()
        # dilate + soften with a Gaussian blur of the binary core (separable, in Fourier space)
        sig = max(self.p.solvent_dilate_a / apix, 1.0)
        g = torch.exp(-0.5 * (k * self.box_a * 2 * math.pi * sig / b) ** 2)
        blur = torch.fft.irfft2(torch.fft.rfft2(core) * g, s=(b, b))
        env = (blur / 0.25).clamp(0, 1)            # anything within ~1 sigma of the core is kept
        env = 0.5 - 0.5 * torch.cos(math.pi * env)
        empty = core.sum((1, 2)) < 4                # degenerate classes: keep the circular mask only
        env[empty] = 1.0
        return env * circle

    def _postprocess(self, ft, b, center: bool, shifts=None):
        """Mask classes in real space and (optionally) shift their centre of mass to the box centre.
        Returns (spectra, applied shifts d in A as (x, y): class_new = shift_{-d}(class_old))."""
        img = torch.fft.irfft2(ft, s=(b, b), norm="forward")
        apix = self.box_a / b
        mask = soft_circle(b, self.radius_a / apix, 3.0, self.dev)
        if self.p.tube_mask_a > 0:              # filament classes (axis along x): a band across the box
            r_ = (torch.arange(b, device=self.dev, dtype=torch.float32) - b // 2).abs()
            hw, e_ = 0.5 * self.p.tube_mask_a / apix, 3.0
            band = 0.5 - 0.5 * torch.cos(math.pi * torch.clamp((hw + e_ - r_) / e_, 0, 1))
            mask = mask * band[:, None]
        img = img * mask
        if self.p.solvent_flatten:
            img = img * self._shape_mask(ft, b, apix, mask)
        K = img.shape[0]
        given = shifts is not None
        if not given:
            shifts = torch.zeros((K, 2), device=self.dev)
        if center and not given:
            r = (torch.arange(b, device=self.dev, dtype=torch.float32) - b // 2) * apix
            src = img
            if self.p.recenter_detrend:
                # centre of mass of the compact density only: a class of a background gradient (ice / carbon edge)
                # has its centre of mass far off-centre and walks out of the box iteration after iteration, until
                # its particles' offsets hit the cap and it dies. Remove the best-fit plane inside the mask first.
                yy, xx = torch.meshgrid(r, r, indexing="ij")
                # The plane is fitted on the outer ring of the mask (0.75-1 x its radius: background, or the
                # gradient): fitted over the whole mask it tilts towards the heavier side of an asymmetric particle
                # and moves that particle's own centre (synthetic ab initio test: orientations 0.09-0.45 vs >= 0.8)
                basis = torch.stack([torch.ones_like(xx), xx, yy], -1).reshape(-1, 3)          # (b*b, 3)
                ring = (mask * (torch.sqrt(xx * xx + yy * yy) >= 0.75 * self.radius_a)).reshape(-1)
                coef = _wls3(basis, ring * ring, img.reshape(K, -1))                              # (3, K)
                src = (img - (basis @ coef).T.reshape(K, b, b)) * mask
            thr = self.p.recenter_thresh * src.amax((1, 2), keepdim=True)
            pos = torch.where(src > thr, src, torch.zeros_like(src))
            tot = pos.sum((1, 2)).clamp_min(1e-12)
            shifts = torch.stack([(pos.sum(1) * r).sum(1) / tot, (pos.sum(2) * r).sum(1) / tot], 1)
            if self.p.tube_mask_a > 0:          # a filament has no centre along its axis
                shifts[:, 0] = 0.0
        ft = torch.fft.rfft2(img, norm="forward")
        if center:
            fy, fx = freqs(b, self.dev)
            ph = TWO_PI / self.box_a
            ft = ft * torch.exp(1j * ph * (fx[None, None, :] * shifts[:, 0, None, None]
                                           + fy[None, :, None] * shifts[:, 1, None, None]))
            img2 = torch.fft.irfft2(ft, s=(b, b), norm="forward") * mask
            ft = torch.fft.rfft2(img2, norm="forward")
        return ft, shifts

    def _duplicates(self, A0, A1, b, klim, pop, n_rot=120):
        """Pairs of classes the data cannot tell apart: class k's odd half agrees with class j's even half (best
        in-plane rotation) at least as well as with its own even half. Band = alignment limit, circular mask.
        Returns [(smaller, larger, ratio)] sorted by ratio; ratio = cross / min(self_k, self_j)."""
        K = A0.shape[0]
        bd = min(b, int(math.ceil(klim)) * 2 + 4)
        fy, fx = freqs(bd, self.dev)
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        band = ((kr <= klim) & (kr > 0)).float()
        mask = soft_circle(bd, self.radius_a / (self.box_a / bd), 2.0, self.dev)

        def img(A):
            x = torch.fft.irfft2(ft_resize(A, bd) * band, s=(bd, bd), norm="forward") * mask
            x = x - (x * mask).sum((1, 2), keepdim=True) / mask.sum()
            x = x * mask
            return x / x.flatten(1).norm(dim=1).clamp_min(1e-30)[:, None, None]
        I0, I1 = img(A0), img(A1)
        psi = torch.arange(n_rot, device=self.dev) * (360.0 / n_rot)
        up1 = upsample2(torch.fft.rfft2(I1, norm="forward"), bd)                         # (K, 2bd, 2bd)
        cross = torch.full((K, K), -1.0, device=self.dev)
        for r0 in range(0, n_rot, 24):
            g = rot_grid(psi[r0:r0 + 24], bd, 2 * bd)
            rot = F.grid_sample(up1[None].expand(len(g), -1, -1, -1), g, mode="bilinear", align_corners=False)  # (r, K, bd, bd)
            cross = torch.maximum(cross, torch.einsum("kd,rjd->rkj", I0.flatten(1), rot.flatten(2)).amax(0))
        selfc = cross.diagonal().clamp_min(1e-6)
        cs = 0.5 * (cross + cross.T)
        ratio = cs / torch.minimum(selfc[:, None], selfc[None, :])
        ratio.fill_diagonal_(-1)
        out = []
        iu = torch.triu_indices(K, K, 1, device=self.dev)
        for k, j in iu.T.tolist():
            if pop[k] > 0 and pop[j] > 0 and selfc[k] > 0.2 and selfc[j] > 0.2:   # classes with signal only
                small, big = (k, j) if pop[k] < pop[j] else (j, k)
                out.append((small, big, float(ratio[k, j]), float(selfc[k]), float(selfc[j])))
        out.sort(key=lambda t: -t[2])
        return out

    def _ctf(self, p, fy, fx, box_a, ang_offset_deg=None):
        """p: rows of self.ctf_p."""
        return ctf_2d(p, self.optics, fy, fx, box_a, ang_offset_deg, self.p.ctf_intact_first_peak,
                      bfactor=has_bfactor(self.ctf_p))

    def _decoys(self, ft, b):
        """Junk decoys (the last junk_classes classes): rotational average about the box centre, low-passed to
        junk_res_a. The images are centred at b // 2, so their spectra carry exp(-2 pi i k (b // 2) / b) ((-1)^(ky+kx)
        for an even box): taken out, the real part (the symmetric part) averaged per shell, put back."""
        J = min(self.p.junk_classes, self.p.n_classes - 1)
        if J <= 0:
            return ft
        fy, fx = freqs(b, self.dev)
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        chk = torch.polar(torch.ones_like(kr), -2 * math.pi * (fy[:, None] + fx[None, :]) * (b // 2) / b)
        sh = torch.round(kr).long()
        nb = int(sh.max()) + 1
        w = (2 * half_weights(b, self.dev))[None, :].expand_as(kr)  # pixels of the full plane a half-plane one stands for
        d = (ft[-J:] * chk.conj()).real
        num = _iadd(torch.zeros((J, nb), device=self.dev), 1, sh.flatten(), (d * w).reshape(J, -1))
        den = _iadd(torch.zeros(nb, device=self.dev), 0, sh.flatten(), w.flatten())
        rad = (num / den.clamp_min(1e-12))[:, sh]
        lp = torch.exp(-0.5 * (kr / (self.box_a / self.p.junk_res_a)) ** 2)
        ft = ft.clone()
        ft[-J:] = (rad * lp * chk).to(ft.dtype)
        return ft

    def _small_class_signal(self, it, small, idx_all):
        """Matched-null evidence for small classes, without changing the EM state.

        Both real images and their null copies search the other half's averages.
        Shared discovery references still make this a conditional diagnostic, not
        a gold-standard significance test. Cache successes only briefly.
        """
        from .class2d_support import signal_summary, stratified_sample
        p = self.p
        self._signal_deferred = False
        if it - getattr(self, "_signal_failed", -10 ** 9) < max(1, p.reseed_signal_every):
            self._signal_deferred = True                # the check failed lately: not tried again at every iteration
            return set(small)
        if self._n_loaded < self.N:
            # Loader progress is asynchronous and must never be rolled back by a
            # diagnostic snapshot. Retain candidates until the full load finishes.
            self._signal_deferred = True
            return set(small)
        refresh = [k for k in small if k not in self._signal_cache or
                   it - self._signal_cache[k][0] >= max(1, p.reseed_signal_every)]
        if refresh and idx_all is not None:
            rows = idx_all.numpy()
            labels = self.cls.numpy()[rows]
            # Include ordinary classes too: otherwise their opposite-half averages
            # would have no data and could fall back to a shared full-set reference.
            sampled, _ = stratified_sample(rows, labels, cap=min(len(rows), max(512, p.n_classes * 32)),
                                            seed=p.seed + it, per_class=32, half=self._half(rows))
            sampled_labels = self.cls.numpy()[sampled].copy()
            try:
                null = self.noise_null(indices=sampled, iteration=it, seed=p.seed + it, class_specific=True)
                gains = (null["real_ll"] - null["ll"]).numpy()
                logprob = null["class_logprob"].numpy()
                for k in refresh:
                    mask = sampled_labels == k
                    half = self._half(sampled[mask])
                    stats = signal_summary(gains[mask], min_count=p.reseed_signal_min)
                    prob = float(np.median(np.exp(np.minimum(logprob[mask], 0.)))) if mask.any() else 0.
                    # A nominally supported class must actually have both halves.
                    if min(int((half == 0).sum()), int((half == 1).sum())) < 4:
                        stats["lower"] = None
                    if not np.isfinite(prob):
                        prob = 0.
                    if prob < p.reseed_signal_prob:
                        stats["lower"] = None
                    self._signal_cache[k] = (it, stats["lower"], stats["n"], prob)
            except (RuntimeError, ValueError) as exc:
                # A failed diagnostic does not count as evidence to erase a class.
                self.log(f"[2d] small-class signal check unavailable (small classes kept; tried again in "
                         f"{max(1, p.reseed_signal_every)} iterations): {exc}")
                self._signal_failed = it
                self._signal_deferred = True
                return set(small)
        return {k for k in small if k in self._signal_cache and self._signal_cache[k][1] is not None
                and self._signal_cache[k][1] >= p.reseed_signal_nats}

    def _held_now(self, it) -> int:
        """How many starting classes (the first ones) are held at iteration it (Params.init_hold_iter)."""
        n = getattr(self, "_held", 0)
        return n if n and it < self.p.init_hold_iter else 0

    def _held_classes(self, rec, b, shell):
        """Held starting classes: each seed image scaled, shell by shell, to the part of its class's new
        reconstruction (rec, Wiener-filtered, at box b) that the seed explains - the least-squares projection
        Re<seed, rec> / |seed|^2 per Fourier shell, never negative. The seed keeps its features; its amplitude
        follows the data (an image held as given, at the starting classes' power, lost every particle on a
        cryoSPARC-classified test set within a few iterations), and a seed its particles do not resemble fades."""
        sd = ft_resize(self._seed_ft, b)
        n, sh = len(sd), shell.flatten()
        num = _iadd(torch.zeros((n, self.nsh), device=self.dev), 1, sh, (sd.conj() * rec).real.reshape(n, -1))
        den = _iadd(torch.zeros((n, self.nsh), device=self.dev), 1, sh, (sd.abs() ** 2).reshape(n, -1))
        a = (num / den.clamp_min(1e-30)).clamp_min(0)
        return sd * a[:, shell]

    def _reseed(self, it, pop, idx_all=None, b=None, klim=None):
        p = self.p
        if getattr(self, "_null_running", False):
            return 0
        self._last_protected = 0
        last = min(int(p.reseed_until * p.n_iter), p.n_iter - p.n_full_iter)
        if p.reseed_full:  # also in full passes, except the last two (they must converge, not restart)
            last = max(last, p.n_iter - 2)
        if it >= last or p.reseed_frac <= 0:
            return 0
        Kr = p.n_classes - min(p.junk_classes, p.n_classes - 1) if p.junk_classes > 0 else p.n_classes
        thr = p.reseed_frac * pop[:Kr].sum() / Kr
        small_mask = (pop[:Kr] < thr).cpu()
        held = self._held_now(it)
        if held:                                # held starting classes are never replaced
            small_mask[:held] = False
        self._small_visits[:Kr] = torch.where(small_mask, self._small_visits[:Kr] + 1, 0)
        small = torch.nonzero(small_mask).flatten().tolist()   # decoys are never reseeded nor split
        patience = max(1, p.reseed_patience) if p.preserve_rare else 1
        ready = [k for k in small if self._small_visits[k] >= patience]
        protected = self._small_class_signal(it, ready, idx_all) if p.preserve_rare and p.reseed_signal_nats > 0 else set()
        self._last_protected = 0 if self._signal_deferred else len(protected)
        for k in (small if p.preserve_rare else ()):        # (the survival record: this profile only)
            cached = self._signal_cache.get(k, (it, None, 0, None))
            self.rare_diagnostics.append(dict(it=it + 1, cls=k + 1, population=float(pop[k]),
                signal_lower_nats=cached[1], sampled=cached[2], cross_class_probability=cached[3],
                action="deferred" if k in protected and self._signal_deferred else
                       "protected" if k in protected else "grace" if k not in ready else "replace"))
        n = 0
        for k in ready:
            if k in protected:
                continue
            big = held + int(torch.argmax(pop[held:Kr])) if 0 < held < Kr else int(torch.argmax(pop[:Kr]))
            split = None
            if p.reseed_mode == "split" and idx_all is not None:
                split = self._split_class(big, idx_all, b, klim)
            if split is not None:
                self.classes[k], self.classes[big] = split
                if self.classes_h is not None:
                    self.classes_h[:, k], self.classes_h[:, big] = self.classes[k], self.classes[big]
            else:
                noise = gpu.randn(self.classes[big].shape, self.rng, self.dev, torch.complex64)   # (seeded, any GPU)
                amp = self.classes[big].abs().mean()
                self.classes[k] = self.classes[big] + 0.3 * amp * noise * (self.classes[big] != 0)
                if self.classes_h is not None:  # same split in both half-sets keeps class k matched between them
                    self.classes_h[:, k] = self.classes_h[:, big] + 0.3 * amp * noise * (self.classes_h[:, big] != 0)
            if self.classes_h is not None:
                for S in (self.S_numh, self.S_denh):
                    S[:, k] = S[:, big] = 0.5 * S[:, big]
            self.prior[k] = self.prior[big] = 0.5 * self.prior[big]
            pop[k] = pop[big] = 0.5 * pop[big]
            for S in (self.S_num, self.S_den, self.S_pop):
                S[k] = S[big] = 0.5 * S[big]
            self._small_visits[k] = self._small_visits[big] = 0
            self._signal_cache.pop(k, None)
            self._signal_cache.pop(big, None)
            n += 1
        if n:
            self.prior /= self.prior.sum()
        return n

    def _split_class(self, big, idx_all, b, klim, n_max=1024):
        """Two classes from the members of class `big` (particles of the last pass), split along the first
        principal component of their aligned, phase-flipped, low-passed images (the direction of the largest real
        variation inside the class: a different view, a ligand, a broken particle). Each side is reconstructed with
        the Wiener filter of the parent class. A noise-perturbed copy of the parent (the alternative) explains the
        same particles as the parent; the data cannot tell the two apart and one of them dies again once reseeding
        stops. Returns (class_k, class_big) spectra at bmax, or None if the class has too few members."""
        members = _take(idx_all, self.cls.numpy()[idx_all.numpy()] == big)
        if len(members) < 32 or getattr(self, "_wien", None) is None or self._wien["b"] != b:
            return None
        if len(members) > n_max:
            members = members[torch.randperm(len(members), generator=self.rng)[:n_max]]
        dev, ph = self.dev, TWO_PI / self.box_a
        fy, fx = freqs(b, dev)
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        lowpass = torch.exp(-0.5 * (kr / max(klim, 1.0)) ** 2)
        al, pf, den = [], [], []
        for i in range(0, len(members), 512):
            j = members[i:i + 512]
            ps, t, ctfp = _take(self.psi, j).to(dev), _take(self.offsets, j).to(dev), _take(self.ctf_p, j).to(dev)
            c = self._ctf(ctfp, fy, fx, self.box_a)
            y = self._fetch(j, dev, b) * torch.exp(1j * ph * (fx[None, None, :] * t[:, 0, None, None]
                                                                + fy[None, :, None] * t[:, 1, None, None]))
            g = rot_grid(-ps, b, 2 * b)
            al.append(F.grid_sample(upsample2(c * y, b)[:, None], g, align_corners=False)[:, 0])
            pf.append(F.grid_sample(upsample2(torch.sign(c) * y * lowpass, b)[:, None], g, align_corners=False)[:, 0])
            den.append(self._ctf(ctfp, fy, fx, self.box_a, ang_offset_deg=ps) ** 2)
        al, pf, den = torch.cat(al), torch.cat(pf), torch.cat(den)
        mask = soft_circle(b, self.radius_a / (self.box_a / b), 3.0, dev)
        X = (pf * mask).flatten(1)
        X = X - X.mean(0)
        _, _, V = torch.pca_lowrank(X, q=1, center=False, niter=4)
        proj = X @ V[:, 0]
        side = proj > proj.median()
        if side.sum() < 8 or (~side).sum() < 8:
            return None
        w = self._wien
        tau2f = w["tau2f"][big]
        out = []
        for m in (~side, side):
            num = torch.fft.rfft2(al[m].sum(0), norm="forward")
            dn = den[m].sum(0)
            ft = num * tau2f / (dn * tau2f + w["sig"]) * w["support"]
            out.append(ft_resize(self._postprocess(ft[None], b, center=False)[0][0], self.bmax))
        return out[0], out[1]

    # --------------------------------------------------------------------
    def run(self, active=None, n_classes=None, seed=None, resume=False):
        """Classify the particles `active` (None = all) into n_classes (None = Params value).
        stop_requested (set from another thread) ends the run after the current iteration (self.stopped = True);
        run(resume=True) then continues the same run where it stopped, without re-initialising."""
        p = self.p
        t0 = time.time()
        if resume and self.history:
            it0 = len(self.history)
            n_iter0, n_full0 = self._run_plan
            self.log(f"[continue] from iteration {it0 + 1}")
        else:
            na = self.N if active is None else len(np.asarray(active))
            K_ = int(n_classes if n_classes is not None else p.n_classes)
            if not na:
                raise ValueError("no particles to classify (an empty selection)")
            n_tpl = self._template_count()
            if n_tpl == 0:
                raise ValueError("the starting templates hold no image")
            if K_ > na + min(n_tpl or 0, K_):
                # (the starting classes average Na // K particles each: none, so every one was 0 / 0 = NaN; templates
                # fill as many classes as they hold)
                tp = f" and {n_tpl} template(s)" if n_tpl else ""
                raise ValueError(f"{K_} classes from {na} particles{tp}: choose at most {na + (n_tpl or 0)} classes "
                                 f"(or more particles)")
            if n_classes is not None:
                p.n_classes = n_classes
            if seed is not None:
                self.rng.manual_seed(seed)
            self._set_active(active)
            self._elapsed = 0.0
            self.init_classes()
            it0 = 0
            n_iter0, n_full0 = p.n_iter, p.n_full_iter
            self._run_plan = (n_iter0, n_full0)
        # iterations beyond the plan (convergence full passes) are counted in the plan when resuming
        p.n_iter = max(n_iter0, it0)
        p.n_full_iter = n_full0 + max(0, it0 - n_iter0)
        self.stopped = False
        for it in range(it0, p.n_iter):
            if self.stop_requested:
                break
            self.iterate(it)
        # big data sets: one online-EM visit per particle is not enough, so keep doing full passes until the
        # assignments settle (5-10 full iterations are typical on 0.5-1M particles)
        def needs_full_pass():
            if not self.history:
                return False
            ordinary = p.n_full_iter < p.max_full_iter and self.history[-1]["changed"] > p.full_converge
            rare = (p.preserve_rare and p.n_full_iter < n_full0 + max(0, p.rare_full_iter)
                    and self.history[-1].get("rare_changed", 0.) > p.full_converge)
            return ordinary or rare

        while (not self.stop_requested and self._auto_full and p.batch_per_class > 0 and needs_full_pass()):
            p.n_iter += 1
            p.n_full_iter += 1
            self.log(f"[converge] {self.history[-1]['changed'] * 100:.0f}% changed class"
                     + (f", supported rare {self.history[-1].get('rare_changed', 0.) * 100:.0f}%" if p.preserve_rare else "")
                     + f" -> full pass {p.n_full_iter}")
            self.iterate(p.n_iter - 1)
        n_done = len(self.history)
        self.stopped = bool(self.stop_requested)
        p.n_iter, p.n_full_iter = n_iter0, n_full0
        for d in self.devs:
            gpu.synchronize(d)
        self._elapsed = getattr(self, "_elapsed", 0.0) + time.time() - t0
        self.total_time = self._elapsed
        if self.stopped:
            unseen = int((~self.seen[self.active]).sum())
            self.log(f"[stop] stopped after {n_done} iterations ({self.total_time:.1f}s)"
                     + (f"; {unseen} particles not classified yet" if unseen else ""))
        else:
            self.log(f"[done] {n_done} iterations in {self.total_time:.1f}s")

    # ------------------------------------------------------- noise null of the class resolutions
    def _snapshot(self, rows=None) -> list:
        """Save EM state for _restore, excluding loaded spectra and read-only CTF rows.
        With rows, clone only visited particle metadata; other tensors are cloned
        and restored in place so views remain valid. Stop requests are never rolled back.
        """
        out = []
        particle_state = {"offsets", "psi", "cls", "maxprob", "loglik", "nsig", "seen", "cpost"}
        for k, v in vars(self).items():
            if k in ("data", "_packed", "source", "devs", "log") or k.startswith("_null"):
                continue
            if isinstance(v, torch.Generator):
                out.append((k, v, v.get_state()))
            elif torch.is_tensor(v):
                if rows is not None and k in particle_state:
                    out.append((k, v, (rows, _take(v, rows).clone())))
                elif k == "ctf_p":  # read-only during classification and null scoring
                    out.append((k, v, None))
                else:
                    out.append((k, v, v.clone()))
            elif isinstance(v, list):
                out.append((k, v, list(v)))
            elif isinstance(v, dict):
                out.append((k, v, dict(v)))
            else:
                out.append((k, v, None))
        return out

    def _restore(self, snap: list):
        keys = {k for k, _, _ in snap}
        for k, v, c in snap:
            if k == "stop_requested":
                continue  # an asynchronous stop during a diagnostic must survive restoration
            setattr(self, k, v)
            if isinstance(v, torch.Generator):
                v.set_state(c)
            elif torch.is_tensor(v):
                if isinstance(c, tuple):
                    _put(v, c[0], c[1])
                elif c is not None:
                    v.copy_(c)
            elif isinstance(v, list):
                v[:] = c
            elif isinstance(v, dict):
                v.clear()
                v.update(c)
        for k in [k for k in vars(self) if k not in keys and not k.startswith("_null") and k not in
                  ("data", "_packed", "source", "devs", "log")]:
            delattr(self, k)                          # made by the null pass only (caches keyed on its state)

    def noise_null(self, cap: int = 20_000, seed: int = 0, indices=None, iteration=None,
                   class_specific: bool = False, stratified: bool | None = None) -> dict:
        """Evidence that the classes hold signal, from the run's last iteration done again (a full pass, the same
        search, nothing kept) on at most cap of the active particles (a random subset; stratified - default: with
        Params.preserve_rare - by class and half set, so small classes are in it, with sampling weights). First the odd and even
        particles' classes apart (that pass's half-set reconstructions); then every image, and a copy of it with its
        Fourier phases randomised and the loader's mask applied again (the same power: the same noise and CTF power, no
        structure; unmasked, the copies matched the masked classes worse than pure noise did: 7.7 nats), scored against
        the OTHER half's classes. Per particle, loglik(image) - loglik(copy) is what the image shares with classes it
        did not help to make: no self term. Scored against classes holding the image itself, pure noise gained
        0.2 - 9 nats per class (each image matches its own share of its class: ~ band pixels / class size), as much
        as weak signal can. Every state of the run is put back (three passes). Returns dict(idx, ll, real_ll (per
        particle of idx), weights, n, seconds). class_specific locks membership during training and matched-null
        scoring, uses the same global grid for all passes, and adds a free-class comparison to measure whether
        the particle prefers its own opposite-half class to the alternatives (four passes in total).
        """
        t0 = time.perf_counter()
        from .class2d_support import stratified_sample
        stratified = self.p.preserve_rare if stratified is None else bool(stratified)
        if indices is not None:
            act = self.active.numpy()
            sampled = np.sort(np.asarray(indices, dtype=np.int64))
            if len(np.unique(sampled)) != len(sampled) or not np.isin(sampled, act).all():
                raise ValueError("noise-null indices must be unique active particles")
            idx = torch.as_tensor(sampled, dtype=torch.long)
            out = dict(n=int(len(idx)), idx=idx.clone(), weights=np.ones(len(sampled), dtype=np.float64), sampling="given")
        elif stratified:
            act = self.active.numpy()
            sampled, weights = stratified_sample(act, self.cls.numpy()[act], cap=cap, seed=seed, half=self._half(act))
            idx = torch.as_tensor(sampled, dtype=torch.long)
            out = dict(n=int(len(idx)), idx=idx.clone(), weights=weights, sampling="class-stratified")
        else:                           # the ordinary profile: a random subset, as before
            act = self.active
            g = torch.Generator().manual_seed(seed)
            idx = act if len(act) <= cap else act[torch.randperm(len(act), generator=g)[:cap]].sort().values
            out = dict(n=int(len(idx)), idx=idx.clone())
        log = self.log
        # Only these particles are visited. A diagnostic on hundreds of images
        # must not clone the N x K posterior of a million-particle data set.
        snap = self._snapshot(rows=idx)
        it = max(0, self.p.n_iter - 1) if iteration is None else int(iteration)
        running = getattr(self, "_null_running", False)
        locked = getattr(self, "_null_lock_class", False)
        global_search = getattr(self, "_null_global", False)
        self._null_running = True
        self._null_global = class_specific
        quiet = lambda *a, **k: None               # noqa: E731

        def one(classes_h, lock=True):
            self.log = quiet
            self._null_lock_class = class_specific and lock
            self.active = idx
            self.active_mask = torch.zeros(self.N, dtype=torch.bool)
            self.active_mask[idx] = True
            self.Na = len(idx)
            self.classes_h, self.S_numh, self.S_denh = classes_h, None, None
            self.iterate(it)
            return self.loglik[idx].clone()

        try:
            one(self.classes[None].repeat(2, 1, 1, 1))
            other = self.classes_h[[1, 0]].clone()     # half h's particles meet the classes of half 1 - h
            self._restore(snap)
            out["real_ll"] = one(other.clone())
            self._restore(snap)
            if class_specific:
                out["class_logprob"] = out["real_ll"] - one(other.clone(), lock=False)
                self._restore(snap)
            salt = (seed + 1) * 0.6180339887

            def phase(ix, x):
                b = x.shape[-2]
                pdev = "cpu" if x.device.type == "mps" else x.device      # float64 phases: on the CPU on MPS
                fy, fx = freqs(b, pdev)
                fy, fx = fy.double(), fx.double()
                ii = ix.to(pdev).double()[:, None, None]
                ay = fy.abs()[None, :, None]
                u = torch.frac(torch.sin(ii * 12.9898 + ay * 78.233 + fx[None, None, :] * 37.719 + salt) * 43758.5453)
                ph = 2 * math.pi * u
                own = (fx == 0) | (fx == b // 2)      # the columns holding a frequency and its mate: Hermitian there,
                sgn = torch.where(own[None, None, :], torch.sign(fy)[None, :, None], torch.ones_like(fx)[None, None, :])
                ph = (ph * sgn).float().to(x.device)  # phase(-ky) = -phase(ky)
                y = torch.fft.irfft2(x.abs() * torch.exp(1j * ph), s=(b, b), norm="forward") * mask_at(b, x.device)
                y = torch.fft.rfft2(y, norm="forward")      # masked as the loader masked the image (below), its power
                e0 = (x.abs() ** 2).flatten(1).sum(1)       # put back: a copy spread over the whole box matched a
                e1 = (y.abs() ** 2).flatten(1).sum(1)       # masked reference worse than any masked image does
                return (y * torch.sqrt(e0 / e1.clamp_min(1e-30))[:, None, None]).to(x.dtype)
            masks = {}

            def mask_at(b, dev):                      # the loader's mask (_load_worker) at box b
                if (b, str(dev)) not in masks:
                    f = b / self.B_full
                    if self.p.image_mask_a < 0:
                        m_ = edge_window(b, self.box_a, self.p.diameter_a, dev)
                    else:
                        r_ = (self.p.image_mask_a / 2 if self.p.image_mask_a else self.radius_a) / self.apix_full
                        m_ = soft_circle(b, r_ * f, 0.05 * b, dev)
                    masks[(b, str(dev))] = m_
                return masks[(b, str(dev))]
            self._null_phase = phase
            out["ll"] = one(other)
        finally:
            self._null_phase = None
            self._restore(snap)
            self.log = log
            self._null_running = running
            self._null_lock_class = locked
            self._null_global = global_search
        out["seconds"] = round(time.perf_counter() - t0, 1)
        return out

    def average(self, idx, labels, n_groups, psi=None, offsets=None, wiener=0.1, batch=512) -> np.ndarray:
        """CTF-Wiener averages of particles `idx` grouped by `labels` (0..n_groups-1), using the given
        in-plane angles / shifts (default: the stored ones). Any subset, no re-classification."""
        dev, bm = self.dev, self.bmax
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        lab = torch.as_tensor(np.asarray(labels), dtype=torch.long)
        psi = _take(self.psi, idx) if psi is None else torch.as_tensor(np.asarray(psi), dtype=torch.float32)
        off = _take(self.offsets, idx) if offsets is None else torch.as_tensor(np.asarray(offsets), dtype=torch.float32)
        self._wait_loaded(self.N)
        fy, fx = freqs(bm, dev)
        ph = TWO_PI / self.box_a
        num = torch.zeros((n_groups, bm, bm), device=dev)
        den = torch.zeros((n_groups, bm, bm // 2 + 1), device=dev)
        batch = average_batch(batch, bm, gpu_free(dev) if gpu.is_gpu(dev) else None)
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            ps, t, g = psi[i:i + batch].to(dev), off[i:i + batch].to(dev), lab[i:i + batch].to(dev)
            ctfp = _take(self.ctf_p, j).to(dev)
            c = self._ctf(ctfp, fy, fx, self.box_a)
            y = c * self._fetch(j, dev, bm) * torch.exp(1j * ph * (fx[None, None, :] * t[:, 0, None, None]
                                                                    + fy[None, :, None] * t[:, 1, None, None]))
            al = F.grid_sample(upsample2(y, bm)[:, None], rot_grid(-ps, bm, 2 * bm), align_corners=False)[:, 0]
            _iadd(num, 0, g, al)
            _iadd(den, 0, g, self._ctf(ctfp, fy, fx, self.box_a, ang_offset_deg=ps) ** 2)
        ft = torch.fft.rfft2(num, norm="forward") / (den + wiener * den.mean((1, 2), keepdim=True).clamp_min(1e-12))
        img = torch.fft.irfft2(ft, s=(bm, bm), norm="forward")
        img = img * soft_circle(bm, self.radius_a / self.apix_max, 3.0, dev)
        return img.cpu().numpy().astype(np.float32)

    def class_images(self, ft=None) -> np.ndarray:
        """The class averages in real space (ft: class spectra to use instead, e.g. iteration_state's host copy). On MPS
        from a thread other than the classifier's: from the host copy of the last iteration (a dashboard snapshot
        thread's irfft2 on the device crashed the process)."""
        live = getattr(self, "classes_live", None)
        if ft is None:
            ft = self.classes
            if live is not None and threading.get_ident() != getattr(self, "_live_thread", None):
                ft = live
        img = torch.fft.irfft2(ft, s=(self.bmax, self.bmax), norm="forward")
        return img.cpu().numpy().astype(np.float32)

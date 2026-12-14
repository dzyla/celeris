# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One GPU slot of the machine ledger for an evaluation command (direct GPU users go through
gpulock.process_hold; nothing but celeris.gpu names the backend):

    from eval_gpu import held_gpu
    with held_gpu("side-chain held-out test") as dev:      # the device granted (the CPU without a GPU)
        ...

The first visible GPU the ledger grants is made the backend's current device (gpu.set_device), so "cuda" /
gpu.default() in every helper is the held one; the slot is released on exit. limit: up to this many such processes
share the slot (gpulock.process_hold). gpus: a gpus setting naming GPUs (nvidia-smi numbers, "0" / "1,2", as
Session.load takes it): exactly those are held, the first made current, so the slot and the work agree; None / "auto":
the first visible GPU the ledger grants."""
import contextlib


@contextlib.contextmanager
def held_gpu(label: str, timeout: float = 7200, limit: int | None = None, log=print, gpus=None):
    from celeris import gpu, gpulock
    dev = gpu.default()
    hold = None
    if gpu.is_gpu(dev):
        named = gpu.named(gpus) if gpus is not None else None
        if named:                                     # the GPUs asked for, all of them
            idx = [gpu.local(x) for x in named]
            ids = [gpu.uuid(i) or str(i) for i in idx]
            hold = gpulock.process_hold(uuids=ids, label=label, timeout=timeout, limit=limit, log=log)
            dev = gpu.device(idx[0])
        else:
            ids = [gpu.uuid(i) or str(i) for i in range(gpu.count())]
            hold = gpulock.process_hold(candidates=ids, count=1, label=label, timeout=timeout, limit=limit, log=log)
            if hold is not None:
                key = lambda u: str(u).lower().removeprefix("gpu-")  # noqa: E731
                held = {key(u) for u in hold.uuids}
                dev = gpu.device(next((i for i, u in enumerate(ids) if key(u) in held), 0))
        gpu.set_device(dev)
        log(f"device {dev}")
    try:
        yield dev
    finally:
        if hold is not None:
            gpulock.release_process_holds(hold)

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Out of GPU memory on Apple Silicon (MPS): torch 2.15 raises a plain RuntimeError there ("MPS backend out of
memory ..."), not torch.OutOfMemoryError, so handlers written `except gpu.OutOfMemoryError` let it through and a step
that skips or halves itself on CUDA stopped the job on a Mac. gpu.device_oom recognises both; the handlers of the
density-modified references, the optics fits' blocks, the FSC report's CPU retry, retry_on_oom's default and the
error hint use it. The first tests run anywhere (the MPS error raised by hand); the last only on Apple Silicon, in a
child process (it caps that process's MPS memory to provoke a real error).

    pytest -q tests/test_mps_oom.py
"""
import os
import subprocess
import sys

import pytest
import torch

from celeris import gpu

MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
# (the message torch 2.15 raises on an M4 Pro, as a RuntimeError)
MPS_OOM = ("MPS backend out of memory (MPS allocated: 7.16 GiB, other allocations: 5.17 GiB, max allowed: 11.78 GiB). "
           "Tried to allocate 592.00 MiB on shared pool.")


def test_device_oom_takes_the_mps_error_and_nothing_else():
    assert gpu.device_oom(RuntimeError(MPS_OOM))
    assert gpu.device_oom(gpu.OutOfMemoryError("CUDA out of memory"))
    assert not gpu.device_oom(RuntimeError("Expected all tensors to be on the same device"))
    assert not gpu.device_oom(MemoryError())
    assert not gpu.device_oom(ValueError(MPS_OOM))


def test_retry_on_oom_falls_back_after_the_mps_error():
    def first():
        raise RuntimeError(MPS_OOM)
    assert gpu.retry_on_oom(first, lambda: "fallback") == "fallback"
    with pytest.raises(RuntimeError, match="same device"):
        gpu.retry_on_oom(lambda: (_ for _ in ()).throw(RuntimeError("same device")), lambda: "fallback")


def test_density_modified_references_skip_a_half_that_runs_out_on_mps(monkeypatch):
    """A half whose estimate runs out of memory is left as it is (its record says so) and the refinement goes on, as
    on CUDA: the MPS error stopped refine_particles' iteration instead."""
    from celeris import denmod, refdenmod as rdm

    def oom(*a, **k):
        raise RuntimeError(MPS_OOM)
    monkeypatch.setattr(rdm, "refine_half", oom)
    hook = denmod.reference_prior(from_a=30.0, log=lambda *a: None)
    maps = [torch.zeros((16, 16, 16)), torch.zeros((16, 16, 16))]
    out, w, changed = hook.apply(maps, 3, dict(stage="half", res=6.0, apix=2.0, box_a=32.0, k_al=7.0))
    assert out[0] is maps[0] and out[1] is maps[1] and w == [None, None] and not changed
    assert [h["reason"] for h in hook.history[-1]["halves"]] == ["out of GPU memory"] * 2


def test_density_modified_references_raise_other_errors(monkeypatch):
    from celeris import denmod, refdenmod as rdm

    def bad(*a, **k):
        raise RuntimeError("a bug")
    monkeypatch.setattr(rdm, "refine_half", bad)
    hook = denmod.reference_prior(from_a=30.0, log=lambda *a: None)
    with pytest.raises(RuntimeError, match="a bug"):
        hook.apply([torch.zeros((16, 16, 16))] * 2, 3, dict(stage="half", res=6.0, apix=2.0, box_a=32.0, k_al=7.0))


def test_optics_blocks_halve_after_the_mps_error():
    from celeris import optics
    seen = []

    def work(i, j):
        seen.append(j - i)
        if j - i > 2:
            raise RuntimeError(MPS_OOM)
        return j - i
    got = []
    rows = optics.batched(8, 8, work, add=got.append)
    assert rows == 2 and sum(got) == 8 and seen[:3] == [8, 4, 2]


def test_fsc_report_goes_to_the_cpu_after_the_mps_error():
    from celeris import fscset
    where = []

    def compute(dev):
        where.append(str(dev))
        if str(dev) != "cpu":
            raise RuntimeError(MPS_OOM)
        return "curve"
    lines = []
    assert fscset._report_device(compute, "mps", "map", lines.append, "the FSC") == ("curve", "cpu")
    assert where == ["mps", "cpu"] and lines


def test_error_hint_names_gpu_memory_for_the_mps_error():
    from celeris import errorhelp
    assert "GPU ran out of memory" in errorhelp.hint(RuntimeError(MPS_OOM))


_CHILD = r"""
import torch
from celeris import gpu
torch.mps.set_per_process_memory_fraction(0.05)
n = int(0.1 * torch.mps.recommended_max_memory())      # twice the cap, whatever the Mac's memory
def first():
    x = torch.empty(n, dtype=torch.uint8, device="mps")
    x.fill_(1)
    torch.mps.synchronize()
    return "first"
try:
    first()
except Exception as e:
    print("TYPE", type(e).__name__, isinstance(e, gpu.OutOfMemoryError))
try:
    print("RETRY", gpu.retry_on_oom(first, lambda: "fallback"))
except Exception as e:
    print("RETRY raised", type(e).__name__, str(e).splitlines()[0][:120])
"""


@pytest.mark.skipif(not MPS, reason="needs Apple Silicon (MPS)")
def test_a_real_mps_out_of_memory_is_caught():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
                                                       + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    r = subprocess.run([sys.executable, "-c", _CHILD], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    # (torch 2.15: a plain RuntimeError, no OutOfMemoryError on MPS; a later torch's typed one is caught as well)
    assert "TYPE RuntimeError False" in r.stdout or "TYPE OutOfMemoryError True" in r.stdout, r.stdout
    assert "RETRY fallback" in r.stdout, r.stdout

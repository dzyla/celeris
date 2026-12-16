# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""GPU memory readings for sizing (abinitio._free) when PyTorch's cache holds blocks a large allocation cannot use
(fragmentation; a backend without expandable segments): the single-large-allocation choices read the memory after a
release (corrected_masked_fsc / corrected_masked_fscs go to the CPU, auto_pad takes pad 1), and global_search, which
counts the cached blocks as free (cache_free), runs again after a release when that attempt runs out of memory - with
the results of a search sized from the released reading. Fakes of the GPU calls, so it runs on the CPU (~10 s).

    CELERIS_DEVICE=cpu pytest -q tests/test_free_sizing.py
"""
import pytest
import torch

from celeris import _orientation_search as panelscan
from celeris import abinitio as ab
from celeris import gpu

GB = 1e9


class _Fragmented:
    """A GPU with 2 GB free outside PyTorch and 8 GB reserved by PyTorch for 2 GB of tensors: 6 GB cached, of which a
    release returns only 1 GB (the rest in blocks it cannot give back)."""

    def __init__(self, monkeypatch, gpu_calls=None):
        self.released = 0
        self.calls = 0
        self.gpu_calls = gpu_calls                    # is_gpu answers True this many times (None: always)
        monkeypatch.setattr(gpu, "is_gpu", self.is_gpu)
        monkeypatch.setattr(ab, "release_cache", self.release)
        monkeypatch.setattr(ab, "gpu_free", lambda dev: int((3 if self.released else 2) * GB))
        monkeypatch.setattr(gpu, "memory_reserved", lambda dev=None: int((7 if self.released else 8) * GB))
        monkeypatch.setattr(gpu, "memory_allocated", lambda dev=None: int(2 * GB))

    def is_gpu(self, dev):
        self.calls += 1
        return self.gpu_calls is None or self.calls <= self.gpu_calls

    def release(self):
        self.released += 1


def test_free_reads_after_a_release_unless_asked_not_to(monkeypatch):
    f = _Fragmented(monkeypatch)
    assert ab._free(torch.device("cpu"), release=False) == 8 * GB       # 2 free + 6 cached counted as free
    assert f.released == 0
    assert ab._free(torch.device("cpu")) == 3 * GB                       # what is left after the release
    assert f.released == 1


def test_auto_pad_takes_pad_1_when_the_cache_cannot_be_returned(monkeypatch):
    _Fragmented(monkeypatch)
    b = 80                                    # 2 volumes x 56 (2b)^3 = 0.46 GB: pad 2 fits 0.9 x 3 GB
    assert ab.auto_pad(b, 2, torch.device("cpu")) == 2
    b = 160                                   # 3.7 GB: more than 0.9 x 3 GB after the release
    assert ab.auto_pad(b, 2, torch.device("cpu")) == 1


def _halves(n=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, n, n, generator=g)
    h1 = base + 0.5 * torch.randn(n, n, n, generator=g)
    h2 = base + 0.5 * torch.randn(n, n, n, generator=g)
    mask = ab.sphere_mask(n, n / 3, 3.0, torch.device("cpu"))
    return h1, h2, mask


def test_corrected_masked_fsc_goes_to_the_cpu_when_the_released_reading_is_short(monkeypatch):
    h1, h2, mask = _halves()
    ref = ab.corrected_masked_fsc(h1, h2, mask, seed=1)
    # the GPU path needs ~40 n^3 bytes: the cache counted as free would hold it 4 times, the released reading half
    f = _Fragmented(monkeypatch, gpu_calls=2)          # the outer call's is_gpu and its _free's; the CPU run after
    monkeypatch.setattr(ab, "gpu_free", lambda dev: int(40 * 48 ** 3 * 0.5) if f.released else 0)
    monkeypatch.setattr(gpu, "memory_reserved", lambda dev=None: int(40 * 48 ** 3 * 4))
    monkeypatch.setattr(gpu, "memory_allocated", lambda dev=None: 0)
    out = ab.corrected_masked_fsc(h1, h2, mask, seed=1)
    assert f.released == 1                             # read after a release, not with the cache counted as free
    torch.testing.assert_close(out, ref)


def test_corrected_masked_fscs_goes_to_the_cpu_when_the_released_reading_is_short(monkeypatch):
    h1, h2, mask = _halves()
    masks = [mask, ab.sphere_mask(48, 12, 3.0, torch.device("cpu"))]
    ref = ab.corrected_masked_fscs(h1, h2, masks, seed=1)
    f = _Fragmented(monkeypatch, gpu_calls=2)
    monkeypatch.setattr(ab, "gpu_free", lambda dev: int(48 * 48 ** 3 * 0.5) if f.released else 0)
    monkeypatch.setattr(gpu, "memory_reserved", lambda dev=None: int(48 * 48 ** 3 * 4))
    monkeypatch.setattr(gpu, "memory_allocated", lambda dev=None: 0)
    out = ab.corrected_masked_fscs(h1, h2, masks, seed=1)
    assert f.released == 1
    for o, r in zip(out, ref):
        torch.testing.assert_close(o, r)


def test_global_search_searches_again_after_running_out_with_the_cache_counted(monkeypatch):
    from test_noise_start import _Loaded, _simulate
    x, ctf_p, optics, A, v, _ = _simulate(n=40, signal=1.0, noise=0.8, seed=2)
    clf = _Loaded(x, ctf_p, optics)
    vol = ab.Volume(v.shape[0], torch.device("cpu"))
    vol.set_real(v)
    idx, half = torch.arange(40), torch.arange(40) % 2
    t = torch.zeros(40, 2)
    kw = dict(log=lambda *a: None, shifts=torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]))
    ref = ab.global_search(clf, idx, A, t, [vol, vol], half, 20.0, 15.0, cache_free=False, **kw)
    seen, real = [], panelscan._global_scan_kept

    def scan(*a, **k):
        if not seen:
            seen.append(1)
            raise gpu.OutOfMemoryError("CUDA out of memory (simulated: cached blocks that a large allocation cannot use)")
        return real(*a, **k)
    monkeypatch.setattr(panelscan, "_global_scan_kept", scan)
    sizes = []
    real_free = ab._free
    monkeypatch.setattr(ab, "_free", lambda dev, release=True: sizes.append(release) or real_free(dev, release))
    logged = []
    out = ab.global_search(clf, idx, A, t, [vol, vol], half, 20.0, 15.0, **{**kw, "log": logged.append})
    assert sizes == [False, True]                      # cached blocks counted, then the released reading
    assert seen and any("out of GPU memory" in m for m in logged)
    for o, r in zip(out, ref):
        torch.testing.assert_close(o, r)


def test_multi_mask_fsc_fills_the_same_dip_after_cpu_fallback(monkeypatch):
    h1, h2, mask = _halves(n=8)
    monkeypatch.setattr(ab, "randomise_from", lambda _: 1)

    def curves():
        return iter(map(torch.tensor, ([1., .8, .7, .6, .4], [1., .4, .4, .2, .1], [1., .8, .55, .7, .4])))

    spectra = curves()
    monkeypatch.setattr(ab, "_fsc_spectra", lambda *a, **kw: next(spectra))
    opts = dict(n_rand=1, bridge=False, leakage=False, fill=True)
    direct = ab.corrected_masked_fscs(h1, h2, [mask], **opts)[0]
    assert ab.fsc_info_of(direct)["dip_filled"] == [2]

    spectra = curves()
    # Only the initial memory check simulates a GPU. All recursive work is on CPU.
    devices = iter((True,))
    monkeypatch.setattr(gpu, "is_gpu", lambda dev: next(devices, False))
    monkeypatch.setattr(ab, "_free", lambda dev: 0)
    fallback = ab.corrected_masked_fscs(h1, h2, [mask], **opts)[0]
    assert ab.fsc_info_of(fallback).get("dip_filled") == [2]
    torch.testing.assert_close(fallback, direct)


def test_optional_kernel_memory_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    events = []
    monkeypatch.setattr(gpu, "kernel_fallback", lambda name, exc: events.append((name, exc)))
    failure = RuntimeError("compile failed")
    oom = gpu.OutOfMemoryError("allocation failed")
    with gpu.optional_kernel("compile"):
        raise failure
    with pytest.raises(gpu.OutOfMemoryError), gpu.optional_kernel("retry"):
        raise oom
    with gpu.optional_kernel("recover", fallback_on_oom=True):
        raise oom
    assert events == [("compile", failure), ("recover", oom)]

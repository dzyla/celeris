# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""GPU memory of the padded 3D spectra's steps (abinitio.Volume.real / solve, merged_real): the same numbers as the larger-footprint versions they replaced, bit for bit, and less memory.

    CELERIS_DEVICE=cpu pytest -q tests/test_volume_memory.py       (CPU: the numbers; a GPU also checks the memory)
"""
from pathlib import Path
from typing import Any
import pytest
import torch

from celeris import abinitio as ab, gpu


def _devices():
    out = [torch.device("cpu")]
    if gpu.is_gpu(gpu.default()):
        out.append(gpu.default())
    return out


def _real_axis0_first(v: ab.Volume) -> torch.Tensor:
    """Volume.real as in earlier versions: axis 0 first into a (b, G, G) array, then axes 1 and 2."""
    b, G, dev = v.b, v.G, v.dev
    idx = (torch.arange(G, device=dev) + G // 2) % G
    c = (torch.arange(b, device=dev) - b // 2) % G
    s = max(1, int(16e6 // (G * G)))
    out = torch.empty((b, G, G), dtype=torch.complex64, device=dev)
    for j in range(0, G, s):
        jj = idx[j:j + s]
        x = torch.complex(v.ft[0][:, jj], v.ft[1][:, jj])[idx][:, :, idx]
        out[:, j:j + s] = torch.fft.ifft(x, dim=0, norm="forward")[c]
    out2 = torch.empty((b, b, G), dtype=torch.complex64, device=dev)
    for i in range(0, b, s):
        out2[i:i + s] = torch.fft.ifft(out[i:i + s], dim=1, norm="forward")[:, c]
    del out
    r = torch.empty((b, b, b), device=dev)
    for i in range(0, b, s):
        r[i:i + s] = torch.fft.ifft(out2[i:i + s], dim=2, norm="forward")[:, :, c].real
    r /= (b * v.pad ** 3)
    if v.grid_correct:
        k = v._kernel()
        K = k[:, None, None] * k[None, :, None] * k[None, None, :]
        if v.pre:
            r *= K
        else:
            r /= K
    return r


def _volume(b, pad, dev, seed, gc=False, pre=False):
    """A volume with a random (not Hermitian) spectrum: every column and plane of the grid matters."""
    g = torch.Generator().manual_seed(seed)
    v = ab.Volume(b, dev, pad=pad, grid_correct=gc, spectrum=False)
    v.ft = torch.randn((2, v.G, v.G, v.G), generator=g).to(dev)
    v.pre = pre
    return v


@pytest.mark.parametrize("b,pad,gc,pre", [(24, 2, False, False), (26, 2, True, True), (24, 1, True, False),
                                          (30, 1.5, True, False), (25, 2, True, False)])
def test_real_same_numbers(b, pad, gc, pre):
    for dev in _devices():
        v = _volume(b, pad, dev, 1, gc, pre)
        assert torch.equal(v.real(), _real_axis0_first(v)), (dev, b, pad)


def test_real_same_numbers_in_several_slabs():
    # a grid larger than one slab of real()'s 16M voxels: G 288 -> slabs of 192 columns
    dev = _devices()[-1]
    v = _volume(144, 2, dev, 2)
    assert int(16e6 // (v.G * v.G)) < v.G
    assert torch.equal(v.real(), _real_axis0_first(v))


@pytest.mark.parametrize("filt", [False, True])
def test_merged_real_same_numbers(filt):
    for dev in _devices():
        v0, v1 = _volume(28, 2, dev, 3, True, False), _volume(28, 2, dev, 4, True, False)
        f = torch.rand(40, generator=torch.Generator().manual_seed(5)).to(dev) if filt else None
        # refine_particles' final map in earlier versions: the halves' summed spectrum, halved, filtered, transformed
        out = ab.Volume(28, dev, pad=2, ft=(v0.ft + v1.ft).mul_(0.5), pre=v0.pre, grid_correct=v0.grid_correct)
        if filt:
            out.filter_shells(f)
        assert torch.equal(ab.merged_real(v0, v1, f), out.real()), dev
        # Reconstruct's form of the same (0.5 times the sum)
        out = ab.Volume(28, dev, pad=2, ft=0.5 * (v0.ft + v1.ft), pre=v0.pre, grid_correct=v0.grid_correct)
        if filt:
            out.filter_shells(f)
        assert torch.equal(ab.merged_real(v0, v1, f), out.real()), dev
        if torch.device(dev).type != "cpu":     # the map made on the host from spectra on the GPU (the fallback)
            out = ab.Volume(28, "cpu", pad=2, ft=(v0.ft.cpu() + v1.ft.cpu()).mul_(0.5), pre=v0.pre,
                            grid_correct=v0.grid_correct)
            if filt:
                out.filter_shells(f)
            assert torch.equal(ab.merged_real(v0, v1, f, "cpu"), out.real())


def test_solve_slab_changes_no_number(monkeypatch):
    monkeypatch.setenv("CELERIS_SPLAT", "0")  # exercise the slab fallback
    for dev in _devices():
        v = ab.Volume(20, dev, pad=2, spectrum=False)
        v.clear()
        g = torch.Generator().manual_seed(6)
        v.acc.copy_(torch.randn(v.acc.shape, generator=g).abs().to(dev))
        v._open = True
        reg = torch.rand(20, generator=g).to(dev) + 0.1
        outs = []
        for slab in (v.G * v.G * v.G, v.G * v.G * 3, v.G * v.G):      # one slab, slabs of 3 columns, of 1
            monkeypatch.setattr(ab, "SOLVE_SLAB", float(slab))
            w = ab.Volume(20, dev, pad=2, spectrum=False)
            w.acc, w._open = v.acc.clone(), True
            w.solve(reg)
            outs.append(w.ft)
        assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2]), dev


def _peaks() -> bool:
    """The default device counts its peak allocation (CUDA, ROCm, XPU); torch.mps has no peak counter."""
    return gpu.is_gpu(gpu.default()) and torch.device(gpu.default()).type != "mps"


@pytest.mark.skipif(not _peaks(), reason="a GPU's peak-memory counter (none on MPS)")
def test_real_and_merged_map_hold_less_gpu_memory():
    dev = gpu.default()
    b = 192                                     # G 384: real() in slabs of 108 columns
    v0, v1 = _volume(b, 2, dev, 7), _volume(b, 2, dev, 8)

    def peak(fn):
        gpu.synchronize(dev)
        gpu.empty_cache()
        base = gpu.memory_allocated(dev)
        gpu.reset_peak_memory_stats(dev)
        r = fn()
        gpu.synchronize(dev)
        return gpu.max_memory_allocated(dev) - base, r
    p_old, r_old = peak(lambda: _real_axis0_first(v0))
    p_new, r_new = peak(lambda: v0.real())
    assert torch.equal(r_old, r_new)
    # the (b, G, G) complex intermediate (32 b^3 bytes) is gone: the new peak is the (b, b, G) one, the map and a slab
    assert p_new < p_old - 24 * b ** 3, (p_old / 1e9, p_new / 1e9)
    p_m, _ = peak(lambda: ab.merged_real(v0, v1))
    # no third padded spectrum (8 G^3 = 64 b^3 bytes): real()'s own footprint and a slab of each half's columns
    assert p_m < p_new + 16 * b ** 3, (p_m / 1e9, p_new / 1e9)


def test_solve_slabs_hold_less_gpu_memory(monkeypatch):
    monkeypatch.setenv("CELERIS_SPLAT", "0")  # compare both PyTorch slab sizes
    if not _peaks():
        pytest.skip("a GPU's peak-memory counter (none on MPS)")
    dev = gpu.default()
    b = 256                                     # G 512: 30 columns per slab at 8M voxels, 122 at 32M (earlier versions)
    v = ab.Volume(b, dev, pad=2, spectrum=False)
    v.clear()
    v.acc.copy_(torch.rand(v.acc.shape, device=dev))
    reg = torch.rand(b, device=dev) + 0.1
    peaks, outs = [], []
    for slab in (32e6, ab.SOLVE_SLAB):
        monkeypatch.setattr(ab, "SOLVE_SLAB", slab)
        w = ab.Volume(b, dev, pad=2, spectrum=False)
        w.acc, w._open = v.acc.clone(), False
        gpu.synchronize(dev)
        gpu.empty_cache()
        base = gpu.memory_allocated(dev)
        gpu.reset_peak_memory_stats(dev)
        w.solve(reg)
        gpu.synchronize(dev)
        peaks.append(gpu.max_memory_allocated(dev) - base)
        outs.append(w.ft)
        w = None
    assert torch.equal(outs[0], outs[1])
    G = 2 * b
    # beyond the new spectrum (8 G^3 bytes): the slab's temporaries, about a quarter of what they were
    assert peaks[1] - 8 * G ** 3 < 0.5 * (peaks[0] - 8 * G ** 3), [p / 1e9 for p in peaks]


def test_spectra_parked_in_host_ram_come_back_the_same(monkeypatch, tmp_path):
    from celeris import hostmem
    monkeypatch.setenv("CELERIS_HOST_LEDGER", str(tmp_path))
    dev = gpu.default()
    vols = [_volume(24, 2, dev, 9), _volume(24, 2, dev, 10)]
    ft0 = [v.ft.clone() for v in vols]
    assert ab._park_spectra(vols, 0.0) is None                    # room enough: nothing moves
    held0 = len(hostmem._mine)
    parked = ab._park_spectra(vols, float("inf"))
    if gpu.is_gpu(dev):
        assert parked is not None and all(v.ft.device.type == "cpu" for v in vols)
        assert len(hostmem._mine) == held0 + 1                    # reserved in the host ledger while parked
    else:
        assert parked is None                                     # the CPU: nothing to free
    ab._unpark_spectra(vols, parked)
    assert len(hostmem._mine) == held0
    assert all(torch.equal(v.ft, f) and v.ft.device == f.device for v, f in zip(vols, ft0))


@pytest.mark.skipif(not gpu.is_gpu(gpu.default()), reason="a GPU's spectra")
def test_a_failed_park_leaves_no_spectrum_on_the_host(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from celeris import hostmem
    monkeypatch.setenv("CELERIS_HOST_LEDGER", str(tmp_path))
    dev = gpu.default()

    class _NoHostCopy:                                            # a spectrum whose host copy fails
        device = torch.device(dev)

        def numel(self):
            return 1

        def element_size(self):
            return 4

        def cpu(self):
            raise RuntimeError("host allocation failed")
    v0 = _volume(24, 2, dev, 11)
    ft0 = v0.ft.clone()
    held0 = len(hostmem._mine)
    with pytest.raises(RuntimeError):
        ab._park_spectra([v0, SimpleNamespace(dev=dev, ft=_NoHostCopy())], float("inf"))
    assert v0.ft.device == ft0.device and torch.equal(v0.ft, ft0) and len(hostmem._mine) == held0


def test_refine_pad_own_estimate(monkeypatch):
    """refine_particles' own estimate with one model (REFINE_ONE_B3, local regularisation included; measured after the
    2026-12 reductions) gives pad 2 at box 320 on an 11 GB card - ~9.6 GB to plan with - and at box 360 on a 24 GB one
    (~21 GB); the older estimate (256 b^3 per model, still that of several models, a reference prior and the fixed-pose
    jobs) gave pad 1 at box 320 there."""
    monkeypatch.setattr(ab, "_free", lambda dev, release=True: 9.6e9)
    assert ab.refine_pad(320, 1, "cpu", local_reg=True, own=True) == 2
    assert ab.refine_pad(320, 1, "cpu", local_reg=True) == 1
    assert ab.refine_pad(400, 1, "cpu", local_reg=True, own=True) == 1
    monkeypatch.setattr(ab, "_free", lambda dev, release=True: 21e9)
    assert ab.refine_pad(360, 1, "cpu", local_reg=True, own=True) == 2
    for kw in (dict(prior=True), dict(share=ab.SIEVE_SHARE)):
        assert ab.refine_peak(320, 1, 2, own=True, **kw) == ab.refine_peak(320, 1, 2, **kw)
    assert ab.refine_peak(320, 2, 2, own=True) == ab.refine_peak(320, 2, 2)
    assert ab.refine_peak(320, 1, 1, own=True) < ab.refine_peak(320, 1, 2, own=True)


def test_packed_solve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dev = gpu.default()
    if not gpu.nvidia_arch(dev) or not ab.splat.enabled(torch.empty(1, device=dev)):
        pytest.skip("requires NVIDIA Triton")
    monkeypatch.setattr(gpu, "kernel_fallback", lambda what, e: pytest.fail(str(e)))
    # Nonuniform row ends, empty rows, a signed zero, and a partial final slab.
    a, b = (ab.Volume(256, dev, pad=2, spectrum=False) for _ in range(2))
    a._acc()
    a.acc.view(512, 512, 256, 3)[20:260, 50:400, :75].uniform_()
    a.acc.view(512, 512, 256, 3)[-1, -1, 98, 1] = -0.
    b.acc, b._open = a.acc, False
    reg = torch.linspace(.1, 2., 93, device=dev)
    monkeypatch.setenv("CELERIS_SOLVE_ROWS", "0")
    a.solve(reg, compact=True)
    monkeypatch.setenv("CELERIS_SOLVE_ROWS", "1")
    b.solve(reg, compact=True)
    assert b._row_width == 99 and b._half.nbytes < a._half.nbytes // 4
    assert torch.equal(a.real(), b.real())
    filt = reg.flip(0)
    expected = ab.merged_real(a, a, filt)
    for left, right in ((a, b), (b, a), (b, b)):
        assert torch.equal(ab.merged_real(left, right, filt), expected)
    ab.require_finite_halves([[b, b]])
    monkeypatch.setenv("CELERIS_HOST_LEDGER", str(tmp_path))
    parked = ab._park_spectra([b], float("inf"))
    if parked:
        try:
            assert b._row_offsets.device.type == b._half.device.type == "cpu"
        finally:
            ab._unpark_spectra([b], parked)
    assert torch.equal(b.ft.view(torch.int32), a.ft.view(torch.int32))
    assert b._row_offsets is b._row_width is None
    # Compare both fallback expansions. PyTorch negation preserves the
    # sign change of zero on reflection, unlike Triton on some devices.
    def unsupported(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("simulate unavailable Friedel kernel")

    monkeypatch.setenv("CELERIS_SOLVE_ROWS", "0")
    a.solve(reg, compact=True)
    monkeypatch.setenv("CELERIS_SOLVE_ROWS", "1")
    b.solve(reg, compact=True)
    monkeypatch.setattr(ab.splat, "friedel", unsupported)
    monkeypatch.setattr(gpu, "kernel_fallback", lambda *args: None)
    assert torch.equal(b.ft.view(torch.int32), a.ft.view(torch.int32))
    b.acc[1, 0] = torch.nan
    b.solve(reg, compact=True)
    assert b._row_offsets is not None
    with pytest.raises(ab.NonFiniteMapError, match="2 of"):
        ab.require_finite_halves([[b]])


@pytest.mark.skipif(not torch.cuda.is_available() or torch.device(gpu.default()).type != "cuda", reason="CUDA transfer")
@pytest.mark.parametrize("dtype,shape", [(torch.float32, (3072, 4096)), (torch.float32, (256, 256, 512)),
                                         (torch.float16, (256, 256, 512))])
def test_large_cuda_volume_bits(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    # Include signed zeros, subnormals and NaN payloads in the copied data.
    x = torch.empty(shape, device="cuda", dtype=dtype)
    bits = x.view(torch.int16).flatten()
    bits.view(-1, 65536).copy_(torch.arange(-32768, 32768, device="cuda").short())
    before = x.cpu().view(torch.int16)
    result = gpu.host_volume(x)
    assert not result.is_pinned()
    assert torch.equal(result.view(torch.int16), before)
    assert torch.equal(x.view(torch.int16).cpu(), before)
    if x.ndim == 2:
        crop = x[:, 11:-23]
        staged = gpu.host_volume(crop)
        assert staged.is_contiguous()
        assert torch.equal(staged.view(torch.int16), before[:, 22:-46])
    view = x.transpose(0, -1)
    copied = gpu.host_volume(view)
    assert copied.stride() == view.stride()
    assert torch.equal(copied.transpose(0, -1).view(torch.int16), before)

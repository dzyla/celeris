# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Apple Silicon (MPS) paths of the refinement: the current stream (torch.mps.current_stream() takes no device; the
density-modified references' two halves at once called it with one and stopped) and the loader's copy of int8 spectra
rows into the pinned host store (a run copy from an MPS tensor at an offset that is not a multiple of 4 bytes stops at
PyTorch's "Unaligned blit request" assert), and the adaptive pooling MPS lacks (3D at all, 2D to sizes the input's do
not divide). The first two tests run anywhere; the others only on Apple Silicon.

    pytest -q tests/test_mps_paths.py
"""
import numpy as np
import pytest
import torch

from celeris import engine, gpu

MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def test_no_current_stream_on_mps(monkeypatch):
    class _MPS:                                     # (torch.mps as on a Mac: current_stream() takes no device)
        @staticmethod
        def current_stream():
            return "stream"
    monkeypatch.setattr(gpu, "kind", lambda: "mps")
    monkeypatch.setattr(gpu, "_mod", lambda dev=None: _MPS)
    assert gpu.current_stream(torch.device("mps")) is None


class _Store:
    """A pinned host store that records how put_rows wrote into it: "run" (a slice copied in place) or "indexed"."""

    def __init__(self, t):
        self.t, self.device, self.how = t, t.device, []

    def is_pinned(self):
        return True

    def __getitem__(self, k):
        self.how.append("run")
        return self.t[k]

    def __setitem__(self, k, v):
        self.how.append("indexed")
        self.t[k] = v


class _Rows:
    """Spectra rows on a GPU of type `kind` (held on the CPU: only the device type matters to put_rows' choice)."""

    def __init__(self, t, kind):
        self.t, self.device = t, torch.device(kind)

    def __getitem__(self, k):
        return self.t[k]

    def to(self, dev):
        return self.t


@pytest.mark.parametrize("kind, how", [("mps", "indexed"), ("cuda", "run")])
def test_put_rows_copies_runs_from_a_gpu_but_not_from_mps(kind, how):
    src = torch.arange(40 * 5, dtype=torch.int8).reshape(40, 5)      # (5 bytes a row: odd rows start off 4 bytes)
    dst = _Store(torch.zeros((64, 5), dtype=torch.int8))
    engine.put_rows(dst, np.arange(7, 47), _Rows(src, kind))
    assert set(dst.how) == {how}
    assert torch.equal(dst.t[7:47], src) and not dst.t[:7].any() and not dst.t[47:].any()


@pytest.mark.skipif(not MPS, reason="needs Apple Silicon (MPS)")
def test_current_stream_on_this_mac():
    assert gpu.current_stream(torch.device("mps")) is None


@pytest.mark.skipif(not MPS, reason="needs Apple Silicon (MPS)")
def test_odd_rows_from_mps_into_the_pinned_store():
    w = 10810                                                          # (5,405 coefficients of 2 bytes: odd rows at 2 mod 4)
    dst = torch.zeros((64, w), dtype=torch.int8).pin_memory()
    src = torch.randint(-100, 100, (40, w), dtype=torch.int8).to("mps")
    engine.put_rows(dst, np.arange(7, 47), src)
    gpu.synchronize(torch.device("mps"))
    assert torch.equal(dst[7:47], src.cpu()) and not dst[:7].any() and not dst[47:].any()


@pytest.mark.skipif(not MPS, reason="needs Apple Silicon (MPS)")
def test_adaptive_pool_3d_on_this_mac():
    """MPS has no 3D adaptive pooling (torch 2.15), not even for sizes the input's divide: the running refinement's
    live maps (live.py, a 256 px map pooled to 128) were silently not written."""
    import torch.nn.functional as F
    x = torch.randn(1, 1, 64, 64, 64, device="mps")
    y = gpu.adaptive_avg_pool(x, (32, 32, 32))
    assert y.device.type == "mps"
    assert torch.allclose(y.cpu(), F.adaptive_avg_pool3d(x.cpu(), (32, 32, 32)), atol=1e-6)


@pytest.mark.skipif(not MPS, reason="needs Apple Silicon (MPS)")
def test_exposure_with_an_ice_map_on_this_mac():
    """MotionCtf junk_mask "on": the micrograph pooled to the region map's grid, whose sizes need not divide it."""
    from celeris import preprocess as pp
    g = torch.Generator().manual_seed(0)
    mic = torch.rand((370, 383), generator=g) * 10 + 100
    ice = torch.ones((37, 40))
    want = pp.exposure(mic, 1.0, ice)
    assert want is not None
    assert pp.exposure(mic.to("mps"), 1.0, ice.to("mps")) == pytest.approx(want, rel=1e-5)


@pytest.mark.skipif(not MPS, reason="needs Apple Silicon (MPS)")
def test_hetero_mask_overlap_check_on_this_mac():
    """HeteroRefine with a given mask: the check that the mask covers each start summed in float64 on the starts'
    device - on MPS a TypeError stopped the job."""
    from celeris.jobs_hetero import mask_overlap_refusal
    st = torch.zeros((8, 8, 8), device="mps")
    st[2:6, 2:6, 2:6] = 1.0
    covers = torch.zeros((8, 8, 8))
    covers[3:5, 3:5, 3:5] = 0.5
    mask_overlap_refusal([st], covers, ["a"])
    with pytest.raises(ValueError, match="covers none"):
        mask_overlap_refusal([st], torch.zeros((8, 8, 8)), ["a"])


@pytest.mark.skipif(not MPS, reason="needs Apple Silicon (MPS)")
def test_float64_pose_steps_on_this_mac():
    """Two float64 steps on the job's GPU raised TypeError on MPS: InitialModel sgd_center "shift" (sgd3d._shift_offset,
    the map offset from the batch's poses and shifts) and Refine3D symmetry relaxation to Cn (n > 1;
    jobs_refine3d.turned_symmetric). Both now give the CPU's numbers on MPS."""
    from celeris import abinitio as ab
    from celeris import sgd3d
    from celeris.jobs_refine3d import turned_symmetric
    g = torch.Generator().manual_seed(0)
    A = ab.euler_to_matrix(torch.rand(400, generator=g) * 360, torch.rand(400, generator=g) * 180,
                           torch.rand(400, generator=g) * 360)
    t = -(A @ torch.tensor([3.0, -2.0, 5.0]))[:, :2]
    w = torch.ones(400, 1)
    for sym in ("C1", "C4"):
        want = sgd3d._shift_offset(A[:, None], t[:, None], w, sym)
        got = sgd3d._shift_offset(A[:, None].to("mps"), t[:, None].to("mps"), w.to("mps"), sym)
        assert got.device.type == "mps" and torch.allclose(got.cpu(), want, atol=1e-5)
    m = torch.rand((24, 24, 24), generator=g)
    R = ab.euler_to_matrix(torch.tensor([30.0]), torch.tensor([50.0]), torch.tensor([10.0]))[0].double()
    ops = ab.symmetry_ops("C2").double()
    want = turned_symmetric(m, R, ops)
    got = turned_symmetric(m.to("mps"), R, ops)
    assert got.device.type == "mps" and torch.allclose(got.cpu(), want, atol=1e-4)

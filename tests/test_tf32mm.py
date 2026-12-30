# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""tf32mm.mm: the TF32 product with its precision per call (a Triton kernel) - as accurate as cuBLAS TF32 against
float64, any shapes and strides, the process-wide switch untouched; the searches' candidates with it are those of
the cuBLAS TF32 path. Needs an NVIDIA GPU of compute capability 8.0 or newer (skipped elsewhere)."""
import os
import sys
import threading

import pytest
import torch

from celeris import abinitio as ab, gpu, tf32mm

sys.path.insert(0, os.path.dirname(__file__))
from test_refinex import N, setup      # noqa: E402,F401  (the refinement tests' simulated particles)

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and tf32mm.enabled(torch.zeros(1, device="cuda"))),
                                reason="needs the TF32 kernel (NVIDIA, compute capability >= 8.0, Triton)")


def _cublas_tf32(a, b):
    was = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        return torch.mm(a, b)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = was


def _ran(dev, f):
    """f()'s result, asserting the kernel itself ran on dev (a tensor's device; not the float32 fallback)."""
    i = torch.device(dev).index
    n0 = tf32mm.LAUNCHES.get(i, 0)
    out = f()
    assert tf32mm.LAUNCHES.get(i, 0) > n0, "the TF32 kernel did not run"
    return out


@pytest.mark.parametrize("M,K,N", [(1, 5, 3), (117, 1301, 8192), (300, 77, 129), (2048, 3400, 2000), (64, 70000, 96)])
def test_tf32_product_as_accurate_as_cublas(M, K, N):
    g = torch.Generator(device="cuda").manual_seed(M + N)
    a = torch.randn(M, K, device="cuda", generator=g)
    b = torch.randn(K, N + 9, device="cuda", generator=g)[:, 4:4 + N]          # a column slice: strided
    ref = (a.double() @ b.double()).float()
    out, cb = _ran(a.device, lambda: tf32mm.mm(a, b)), _cublas_tf32(a, b)
    err = lambda o: float((o - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
    assert out.shape == (M, N) and out.dtype == torch.float32
    # (cuBLAS may run a tiny product in float32: there the bound is TF32's own, 2^-10 per input)
    assert err(out) <= max(1.5 * err(cb), 2e-3), (err(out), err(cb))
    assert torch.backends.cuda.matmul.allow_tf32 is False


def test_nan_inf_and_empty():
    """NaN and infinities go through as in float32 (a NaN whose payload sits in the bits TF32 drops stays NaN); empty
    dimensions give empty or zero products; a lazily negated view is read negated."""
    a = torch.randn(130, 40, device="cuda")
    b = torch.randn(40, 70, device="cuda")
    bits = torch.tensor([0x7FFFFFFF, 0x7F800001, 0xFF800001], dtype=torch.int64).to(torch.int32)
    a.view(-1)[:3] = bits.view(torch.float32).to("cuda")           # NaNs with payloads only in the low 13 bits
    a[5, 7], a[9, 3], b[2, 11] = float("inf"), -float("inf"), float("nan")
    out, ref = _ran(a.device, lambda: tf32mm.mm(a, b)), torch.mm(a, b)
    assert torch.equal(torch.isnan(out), torch.isnan(ref)) and torch.equal(torch.isinf(out), torch.isinf(ref))
    assert torch.equal(torch.signbit(out[torch.isinf(out)]), torch.signbit(ref[torch.isinf(ref)]))
    fin = torch.isfinite(ref)
    assert torch.allclose(out[fin], ref[fin], rtol=1e-2, atol=1e-2)
    assert tf32mm.mm(torch.zeros(0, 4, device="cuda"), torch.zeros(4, 3, device="cuda")).shape == (0, 3)
    assert tf32mm.mm(torch.zeros(5, 4, device="cuda"), torch.zeros(4, 0, device="cuda")).shape == (5, 0)
    assert torch.equal(tf32mm.mm(torch.ones(5, 0, device="cuda"), torch.ones(0, 3, device="cuda")),
                       torch.zeros(5, 3, device="cuda"))
    z = torch.randn(64, 32, dtype=torch.complex64, device="cuda")
    neg = z.conj().imag                                             # a lazily negated float32 view
    w = torch.randn(32, 16, device="cuda")
    assert torch.allclose(_ran(w.device, lambda: tf32mm.mm(neg, w)), torch.mm(neg.resolve_neg(), w), rtol=1e-2, atol=1e-2)


def test_largest_finite_values_stay_finite():
    """A finite value within half a TF32 step of float32's largest is rounded to the largest finite TF32 value (sign
    kept), never to an infinity: rounding to nearest carries into the exponent there."""
    big = torch.finfo(torch.float32).max
    a = torch.tensor([[big], [-big], [3.0e38], [1.0]], device="cuda")
    out = _ran(a.device, lambda: tf32mm.mm(a, torch.ones(1, 3, device="cuda")))
    top = float(torch.tensor([0x7F7FE000], dtype=torch.int32).view(torch.float32))
    assert torch.isfinite(out).all(), out
    assert (out[0] == top).all() and (out[1] == -top).all() and (out[3] == 1.0).all()
    assert torch.allclose(out[2], torch.full((3,), 3.0e38, device="cuda"), rtol=2 ** -10)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_other_gpu_and_stream():
    """Tensors on GPU 1 while GPU 0 is the current device: the kernel runs on GPU 1, on its current stream (the
    default one, then a stream of its own that waits for the inputs)."""
    torch.cuda.set_device(0)
    a = torch.randn(300, 500, device="cuda:1")
    b = torch.randn(500, 200, device="cuda:1")
    ref = (a.double() @ b.double()).float()
    bound = max(1.5 * float((_cublas_tf32(a, b) - ref).abs().max() / ref.abs().max()), 2e-3)
    assert torch.cuda.current_device() == 0
    out = _ran(a.device, lambda: tf32mm.mm(a, b))                   # GPU 1 not current, its default stream
    assert torch.cuda.current_device() == 0 and out.device == a.device
    assert float((out - ref).abs().max() / ref.abs().max()) <= bound
    s = torch.cuda.Stream(device="cuda:1")
    s.wait_stream(torch.cuda.default_stream(a.device))              # the inputs were made on the default stream
    with torch.cuda.stream(s):
        out2 = _ran(a.device, lambda: tf32mm.mm(a, b))
    torch.cuda.default_stream(a.device).wait_stream(s)
    torch.cuda.synchronize(a.device)
    assert torch.cuda.current_device() == 0
    assert float((out2 - ref).abs().max() / ref.abs().max()) <= bound


def test_out_of_memory_raises_and_other_failures_stay_on_their_gpu(monkeypatch):
    """Out of memory in the kernel's launch is the caller's (global_search searches again without blocks), the kernel
    stays on; any other failure turns it off on that GPU only, the product then float32."""
    a = torch.randn(300, 64, device="cuda")
    b = torch.randn(64, 100, device="cuda")

    def oom(*a_, **k):
        def run(*x, **y):
            raise RuntimeError("Triton Error [CUDA]: out of memory")
        return run
    monkeypatch.setattr(gpu, "launch", oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        tf32mm.mm(a, b)
    assert tf32mm.enabled(a)

    import gc
    import weakref
    seen = {}

    def broken_keep(*a_, **k):
        def run(*x, **y):
            seen["c"] = weakref.ref(x[2])                           # the launch's output tensor
            raise RuntimeError("some compiler failure")
        return run
    real_mm = torch.mm

    def mm_check(x, y):                                            # the float32 fallback: the output already let go
        gc.collect()
        seen["released"] = seen["c"]() is None
        return real_mm(x, y)
    monkeypatch.setattr(gpu, "launch", broken_keep)
    monkeypatch.setattr(tf32mm, "_BAD", set())
    monkeypatch.setattr(torch, "mm", mm_check)
    out = tf32mm.mm(a, b)
    monkeypatch.setattr(torch, "mm", real_mm)
    assert seen["released"]
    assert torch.equal(out, torch.mm(a, b)) and not tf32mm.enabled(a) and tf32mm._BAD == {a.device.index}
    monkeypatch.setattr(tf32mm, "_BAD", set())
    assert tf32mm.enabled(a)


def test_tf32_product_leaves_other_threads_float32():
    """A float32 product in one thread while another runs TF32 products: the float32 one stays float32 bit for bit."""
    a = torch.randn(1024, 2048, device="cuda")
    b = torch.randn(2048, 1024, device="cuda")
    ref = torch.mm(a, b).cpu()
    bad = []

    i = a.device.index
    n0 = tf32mm.LAUNCHES.get(i, 0)

    def tf32_worker():
        for _ in range(300):
            tf32mm.mm(a, b)

    def fp32_worker():
        for _ in range(300):
            if not torch.equal(torch.mm(a, b).cpu(), ref):
                bad.append(1)
    ts = [threading.Thread(target=tf32_worker), threading.Thread(target=fp32_worker)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert tf32mm.LAUNCHES.get(i, 0) - n0 == 300, "the TF32 kernel did not run every time"
    assert not bad


@pytest.mark.parametrize("blocked", [False, True])
def test_search_candidates_as_with_cublas_tf32(monkeypatch, blocked):
    """The rescue's search (tf32) with the kernel lists the candidates the cuBLAS TF32 path lists, whole grid kept and
    in blocks."""
    from test_score_blocks import _case
    from celeris.engine import freqs
    clf, refs, A, t, half = _case(n=40, J=1, b=24)
    if refs[0].ft is None or refs[0].ft.device.type != "cuda":
        pytest.skip("the search runs on the CPU here (CELERIS_DEVICE=cpu)")
    for r in refs:
        r.projection_layout()
    A, t = A[:, 0], t[:, 0]
    idx = torch.arange(len(A))
    g = torch.tensor([-1.5, 0.0, 1.5])
    shifts = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
    if blocked:
        fy, fx = freqs(24, "cpu")
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        Fb = int(((kr >= 1) & (kr <= clf.box_a / 8.0)).sum())
        H = len(ab.global_grid(12.0, None, 0.0, "cpu", refine=True))
        monkeypatch.setattr(ab, "GLOBAL_KEEP_HC", 128)
        monkeypatch.setattr(ab, "_free", lambda *a, **k: 4 * Fb * 12 * (H // 3 + 1))
    out = _ran(refs[0].ft.device, lambda: ab.global_search(clf, idx, A, t, refs, half, 8.0, 12.0, shifts=shifts, topk=8, tf32=True,
                                                log=lambda *a: None))
    monkeypatch.setattr(ab, "_mm", lambda a, b, tf32: _cublas_tf32(a, b) if tf32 else torch.mm(a, b))
    ref = ab.global_search(clf, idx, A, t, refs, half, 8.0, 12.0, shifts=shifts, topk=8, tf32=True,
                           log=lambda *a: None)
    best_same = float((out[0][:, 0] - ref[0][:, 0]).abs().flatten(1).max(1).values.lt(1e-6).float().mean())
    assert best_same == 1.0
    assert torch.allclose(out[1], ref[1], rtol=1e-3, atol=1e-3 * float(ref[1].abs().max()))


def _candidate_overlap(a, b):
    """(share of particles with the same best candidate, share of top-k candidates found in the other list): global
    search results (A (n, k, 3, 3), t (n, k, 2)) compared hypothesis by hypothesis."""
    A1, t1, A2, t2 = a[0].cpu(), a[3].cpu(), b[0].cpu(), b[3].cpu()
    same = ((A1[:, :, None] - A2[:, None]).abs().flatten(3).amax(3) < 1e-4) & \
        ((t1[:, :, None] - t2[:, None]).abs().amax(3) < 1e-4)
    return float(same[:, 0, 0].float().mean()), float(same.any(2).float().mean())


@pytest.mark.parametrize("scaled", [False, True])
def test_search_candidates_tf32_against_float32(setup, scaled):
    """The global search's candidate lists with the TF32 cross term against float32 on simulated particles (800 at box
    48 searched on the working box, the refinement tests' set): the best candidate and the top-8 sets nearly always the same - on the scaled path
    (each hypothesis at its best contrast scale, c^2 / (2 p): the TF32 error of c doubled by the square) as on the
    plain one. Every pose taken from such a list is scored again in float32 first. Measured (RTX A5000): best
    candidate the same for 0.9875 / 0.9950 of the particles (plain / scaled), top-8 sets 0.9895 / 0.9955 - the
    differences are near-ties between neighbouring hypotheses; the bound leaves room for other GPUs."""
    clf, A0, vol = setup
    dev = torch.empty(0, device=gpu.default()).device       # (with its index: the kernel counts launches per GPU)
    if dev.type != "cuda":
        pytest.skip("the TF32 kernel runs on the GPU (CELERIS_DEVICE names another device)")
    b = clf.bmax                                            # (the search's grid: the start map put on it as the
    V = ab.Volume(b, dev)                                   # refinement puts it)
    V.set_real(ab._start_at(vol, b, dev))
    V.projection_layout()
    idx = torch.arange(N)
    half = idx % 2
    t = torch.zeros(N, 2)
    g = torch.tensor([-3.0, 0.0, 3.0])
    shifts = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)

    def search(tf32):
        return ab.global_search(clf, idx, A0, t, [V, V], half, 15.0, 10.0, shifts=shifts, topk=8, tf32=tf32,
                                scaled=scaled, log=lambda *a: None)
    out = _ran(dev, lambda: search(True))
    ref = search(False)
    best, top = _candidate_overlap(out, ref)
    print(f"[tf32] scaled={scaled}: best same {best:.4f}, top-8 sets {top:.4f}")
    assert best >= 0.97 and top >= 0.97, (best, top)


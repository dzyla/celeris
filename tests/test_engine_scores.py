# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Chunked pose reduction against an explicit Fourier sum, including pose indexing.

Run on CPU in CI; CELERIS_DEVICE=cuda also checks the actual GPU GEMMs.
"""
from typing import Any
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from celeris import engine, gpu
from celeris.engine import Classifier2D


@pytest.mark.parametrize("evidence,scale,temp", [(False, False, 1.), (True, False, 1.7),
                                                (False, True, 1.3), (True, True, 1.)])
@pytest.mark.parametrize("chunk_bytes", [1500, 5000, 1e9])        # 1, 3 and all 5 classes a chunk (1,440 B a class)
def test_coarse_scores_fourier_oracle(evidence, scale, temp, chunk_bytes, monkeypatch):
    from celeris import engine
    monkeypatch.setattr(engine, "COARSE_BYTES", chunk_bytes)
    torch.manual_seed(17)
    dev = gpu.default()
    K, R, n, T, b, bh = 5, 4, 3, 3, 8, 5
    refs = torch.randn(b, K * R, bh, dtype=torch.complex64, device=dev)
    q = torch.randn(n, b, bh, dtype=torch.complex64, device=dev)
    tg = torch.tensor([-1.2, 0, 1.2], device=dev)
    ex = torch.exp(-2j * torch.pi * torch.arange(bh, device=dev)[:, None] * tg / b)
    ey = torch.exp(-2j * torch.pi * tg[:, None] * torch.fft.fftfreq(b, device=dev)[None])
    # the engine's layout: x columns outside, y inside (refs_x (bh, M, b), z = q Ey (bh, b, n T)), then ExT over x
    z = (q[..., None] * ey.T[None, :, None, :]).permute(2, 1, 0, 3).reshape(bh, b, n * T)
    d = torch.rand(n, K * R, device=dev) + 1
    prior = torch.rand(K, device=dev).log().repeat_interleave(R)
    c = dict(R=R, T1=T, b_al=b, ExT=ex.T.contiguous(), logprior=prior, temp=temp, by_evidence=evidence)
    clf = Classifier2D.__new__(Classifier2D)
    clf.p = SimpleNamespace(n_classes=K, particle_scale=scale)
    actual, poses = clf._coarse_scores(c, refs.permute(2, 1, 0).contiguous(), z, d)

    # Independent direct sum over both Fourier axes: (class*rotation, particle, ty, tx).
    cc = torch.einsum("ymf,nyf,fx,ty->mntx", refs, q, ex, ey).real
    ll = cc.clamp_min(0).square() / d.T[:, :, None, None] if scale else 2 * cc - d.T[:, :, None, None]
    ll = (ll + prior[:, None, None, None]) / temp
    flat = ll.view(K, R, n, T, T).permute(0, 2, 1, 3, 4).reshape(K, n, -1)
    expected, best = flat.max(-1)
    if evidence:
        expected = torch.logsumexp(flat, -1)
    torch.testing.assert_close(actual, expected, atol=3e-4, rtol=2e-5)
    assert torch.equal(poses, best)


@pytest.mark.parametrize("evidence", [False, True])
def test_coarse_scores_ties_and_nonfinite(evidence, monkeypatch):
    from celeris import engine
    monkeypatch.setattr(engine, "COARSE_BYTES", 400)                # (2 of the 3 classes a chunk: 192 B a class)
    dev = gpu.default()
    clf = Classifier2D.__new__(Classifier2D)
    clf.p = SimpleNamespace(n_classes=3, particle_scale=False)
    c = dict(R=4, T1=3, b_al=2, ExT=torch.ones(3, 2, dtype=torch.complex64, device=dev),
             logprior=torch.zeros(12, device=dev), temp=1., by_evidence=evidence)
    refs = torch.zeros(2, 12, 2, dtype=torch.complex64, device=dev)
    z = torch.ones(2, 2, 6, dtype=torch.complex64, device=dev)
    d = torch.zeros(2, 12, device=dev)
    d[1] = torch.nan
    scores, poses = clf._coarse_scores(c, refs, z, d)
    assert torch.equal(poses[:, 0], torch.zeros(3, dtype=torch.long, device=dev))
    torch.testing.assert_close(scores[:, 0], torch.full((3,), 36., device=dev).log() if evidence
                               else torch.zeros(3, device=dev))
    assert torch.isnan(scores[:, 1]).all()  # caller drops these particles, as in the dense path


def test_average_batch_fits_free_memory():
    """Classifier2D.average's step: the fixed 512 on a CPU, within half the free device memory on a GPU (1.4 GB left
    at bm 320: a few tens of particles, not 512), never under 8."""
    from celeris.engine import AVERAGE_BYTES, average_batch
    assert average_batch(512, 320, None) == 512
    n = average_batch(512, 320, int(1.4e9))
    assert 8 <= n < 512 and n * AVERAGE_BYTES * 320 ** 2 <= 0.5 * 1.4e9, n
    assert average_batch(512, 64, int(20e9)) == 512
    assert average_batch(512, 600, 0) == 8
    assert average_batch(4, 320, int(20e9)) == 4             # (never above the batch asked for)


# ------------------------------------------------------------------ a small run, its pass contexts recorded
class _Source:
    kind, polarity_hint, parts = None, None, None

    def __init__(self, images, apix=10.0):
        from celeris.engine import Optics
        self.images = images
        self.N, self.box, self.apix = len(images), images.shape[-1], apix
        self.ctf = np.zeros((self.N, 6), np.float32)
        self.optics = Optics(voltage_kv=300.0, cs_mm=2.7, q0=0.1, no_ctf=True)

    def chunks(self, threads=8, shuffle_seed=None, native16=False):
        for i in range(0, self.N, 200):
            g = np.arange(i, min(i + 200, self.N))
            yield g, self.images[g]


def _images(box, n=400):
    g = torch.Generator().manual_seed(2)
    r = torch.arange(box, dtype=torch.float32) - box // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    shapes = torch.stack([torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 8.0) for cx, cy in ((-4, 0), (4, 3))])
    lab = torch.randint(0, 2, (n,), generator=g)
    return (shapes[lab] + 0.5 * torch.randn(n, box, box, generator=g)).numpy().astype(np.float32)


def _recorded_run(box, monkeypatch, **kw):
    """Classifier after a 3-iteration run on the CPU, and what each pass was given: (ctx tensors, noise2d then)."""
    from celeris.engine import Params
    seen = []
    run_pass = Classifier2D._run_pass

    def spy(self, idx_all, ctx, bn, finish):
        seen.append(({k: v for k, v in ctx.items() if torch.is_tensor(v)} | dict(b_al=ctx["b_al"], M=ctx["M"]),
                     self.noise2d.clone()))
        return run_pass(self, idx_all, ctx, bn, finish)
    monkeypatch.setattr(Classifier2D, "_run_pass", spy)
    p = Params(**dict(dict(n_classes=2, diameter_a=160.0, max_res_a=25.0, seed=1, polarity=1, n_iter=3, n_full_iter=1,
                           hard_pose=True), **kw))
    clf = Classifier2D(_Source(_images(box)), p, devices=["cpu"], log=lambda *a: None)
    clf.run()
    return clf, seen


@pytest.mark.parametrize("gold", [False, True])
def test_a_pass_holds_the_rotated_references_once(gold, monkeypatch):
    """The rotated references are the largest tensor of a pass (K x rotations x b_al x bh_a complex, per half set with
    gold_standard) and every GPU gets a copy of the pass context: one layout of them, 8 bytes a point. A second layout
    stored for the E-step's products made it 16 (K 200, 90 rotations, box 256, two half sets: 23.8 GB with the squared
    amplitudes against 14.3 GB, over a 24 GB card before any batch was sized). No tensor of the context is a view,
    which a copy to another device would turn into a tensor of its own."""
    clf, seen = _recorded_run(24, monkeypatch, gold_standard=gold)
    assert len(seen) == 3 and torch.isfinite(clf.classes).all()
    for ctx, _ in seen:
        b_al, M, H = ctx["b_al"], ctx["M"], 2 if gold else 1
        points = H * M * b_al * (b_al // 2 + 1)
        # (the fine stage's table, engine._fine_refs, is its own bounded tensor: at most FINE_REFS_BYTES and a tenth
        # of a GPU's free memory, else not made)
        big = {k: v for k, v in ctx.items() if torch.is_tensor(v) and v.numel() >= points and k != "fine"}
        assert sorted(big) == ["r2w", "refs_x"], sorted(big)
        assert sum(v.numel() * v.element_size() for v in big.values()) == 12 * points
        assert ctx["refs_x"].shape == (H, b_al // 2 + 1, M, b_al)
        assert all(v.is_contiguous() for v in ctx.values() if torch.is_tensor(v))


def test_references_built_in_class_chunks_are_the_whole_sets(monkeypatch):
    """The rotated references are built a few classes at a time (engine.REFS_BYTES of working memory: built for a whole
    half set at once the rotated images, their transform and its copies were 4 x the finished spectra). One class a
    chunk gives the references of all classes at once to float32 rounding, on purpose not to the bit: a batched FFT's
    last bits depend on the batch's shape (measured 1.7e-8 absolute on unit-scale spectra), so the check is 1e-6 of
    the largest value, in every iteration, and the same classes for every particle."""
    from celeris import engine
    whole, seen_w = _recorded_run(24, monkeypatch, n_classes=3, gold_standard=True)
    monkeypatch.undo()
    monkeypatch.setattr(engine, "REFS_BYTES", 1.0)
    chunked, seen_c = _recorded_run(24, monkeypatch, n_classes=3, gold_standard=True)
    assert len(seen_w) == len(seen_c) == 3
    for (w, _), (c, _) in zip(seen_w, seen_c):
        assert w["refs_x"].shape == c["refs_x"].shape and w["refs_x"].abs().max() > 0
        torch.testing.assert_close(c["refs_x"], w["refs_x"], rtol=0, atol=1e-6 * float(w["refs_x"].abs().max()))
        torch.testing.assert_close(c["r2w"], w["r2w"], rtol=1e-5, atol=1e-10 * float(w["r2w"].max()))
    assert torch.equal(chunked.cls, whole.cls)


def test_a_run_repeats_to_the_bit_with_references_in_chunks(monkeypatch):
    """The chunks depend on the settings only (rotations, alignment box, class count), so a run with the same settings
    builds the same batches: its references and results repeat exactly. Two classes a chunk of five: a last chunk of
    another shape."""
    from celeris import engine
    per_class = lambda c: c["refs_x"].shape[2] // 5 * c["b_al"] * (8 * c["b_al"] + 28 * (c["b_al"] // 2 + 1))
    runs = []
    for _ in range(2):
        monkeypatch.undo()
        monkeypatch.setattr(engine, "REFS_BYTES", 2.5 * 16 * 24 * (8 * 24 + 28 * 13))
        runs.append(_recorded_run(24, monkeypatch, n_classes=5))
    (a, seen_a), (b, seen_b) = runs
    assert any(1 <= engine.REFS_BYTES // per_class(c) < 5 for c, _ in seen_a)            # (really several chunks)
    for (x, _), (y, _) in zip(seen_a, seen_b):
        assert torch.equal(x["refs_x"], y["refs_x"]) and torch.equal(x["r2w"], y["r2w"])
    assert torch.equal(a.cls, b.cls) and torch.equal(a.psi, b.psi) and torch.equal(a.classes, b.classes)


def test_batch_budget_counts_the_references_once(monkeypatch):
    """Particles per batch from the free GPU memory (Classifier2D._batch_budget): iterate has built the references on
    devs[0] when it asks, so that GPU's free memory is net of them, while a second GPU gets its copy afterwards. Both
    are the same GPU once the pass runs, so both give the same batch; the references were taken off the master's free
    memory a second time (a smaller batch than fits, and a warning of a shortage that was not there)."""
    from contextlib import nullcontext
    from celeris import engine
    b, b_al, M, T1, H = 64, 64, 4000, 9, 2
    refs = H * M * b_al * (b_al // 2 + 1) * 12
    fixed = 4 * (b * M * 2 * (b // 2 + 1) + M * 2 * b * (b + 1))
    per = 3 * 4 * M * T1 * T1 + 40 * (2 * b) * (b + 1) * 8
    free = {}
    logs = []
    monkeypatch.setattr(engine.gpu, "is_gpu", lambda d: True)
    monkeypatch.setattr(engine.gpu, "use", lambda d: nullcontext())
    monkeypatch.setattr(engine, "release_cache", lambda: None)
    monkeypatch.setattr(engine, "gpu_free", lambda d: free[d])

    def budget(**f):
        free.clear()
        free.update(f)
        clf = SimpleNamespace(devs=list(f), log=logs.append)
        return Classifier2D._batch_budget(clf, b, b_al, M, T1, H)
    total = (fixed + refs + 40 * per) / 0.75 + refs       # a card on which about 40 particles fit beside everything
    one = budget(master=total - refs)                      # the master, its references allocated
    assert one == int((0.75 * (total - refs) - fixed) / per) and 4 < one < 300
    assert budget(master=1e12, second=total) == one        # the same card as a second GPU, its copy still to come
    assert budget(master=total - refs, second=total) == one
    assert not logs                                        # 75 % of what is free: no shortage to warn of
    assert budget(master=(fixed + 4 * per) / 0.95) == 4 and len(logs) == 1     # the floor of 4 does not fit in 90 %
    said = logs[0]
    need, have = (fixed + 4 * per + refs) / 1e9, ((fixed + 4 * per) / 0.95 + refs) / 1e9
    assert f"~{need:.1f} GB" in said and f"{have:.1f} GB" in said              # with the references on both sides
    # with the local fine stage the sums are per class, not per rotation: those accumulators are not counted
    clf = SimpleNamespace(devs=["master"], log=logs.append, p=SimpleNamespace(n_classes=50))
    free.clear()
    free.update(master=total - refs)
    small = 4 * 50 * b * (b + b // 2 + 1)
    fine = Classifier2D._batch_budget(clf, b, b_al, M, T1, H, True)
    assert fine == int((0.75 * (total - refs) - small) / per) and fine > one and len(logs) == 1


@pytest.mark.parametrize("b", [8, 9, 24, 25])
def test_half_weights_sum_a_half_spectrum_as_the_whole(b):
    """engine.half_weights: 2 x the weighted sum over a half spectrum is the sum over the whole one (Parseval, any
    real image). kx = 0 counts half for every box, the last column only for an even box (its Nyquist column)."""
    from celeris import engine
    hw = engine.half_weights(b, "cpu")
    assert hw[0] == 0.5 and hw[-1] == (0.5 if b % 2 == 0 else 1.0) and (hw[1:-1] == 1).all()
    x = torch.randn(b, b, generator=torch.Generator().manual_seed(b), dtype=torch.float64)
    whole = torch.fft.fft2(x).abs().square().sum()
    half = (torch.fft.rfft2(x).abs().square() * hw.double()[None, :]).sum()
    torch.testing.assert_close(2 * half, whole, rtol=1e-12, atol=0)


@pytest.mark.parametrize("box", [24, 25])
def test_alignment_weights_of_the_last_column(box, monkeypatch):
    """The E-step's weights (ctx w8 = band x half weights / noise) when the alignment box is the whole working box and
    the band reaches its last column: half there for an even box, whole for an odd one (it was half for both, so an
    odd box under-weighted the column kx = (box - 1) / 2 by 2). The band reaches that column only with nyquist_margin
    below box / (box - 1) (default 1.1: the column is outside the band and nothing changes)."""
    clf, seen = _recorded_run(box, monkeypatch, max_res_a=20.0, init_res_a=20.0, march_margin=50.0, noise_model="white",
                              nyquist_margin=1.0)
    assert clf.bmax == box
    ctx, noise = seen[-1]
    assert ctx["b_al"] == box
    w = ctx["w8"]                                         # (b_al, bh_a); white noise: one value per shell
    ky_last = box // 2                                    # (0, kx_last) and (ky_last, 0) are one shell; kx = 0 counts half
    assert w[0, -1] > 0 and w[ky_last, 0] > 0
    torch.testing.assert_close(w[0, -1], w[ky_last, 0] * (1.0 if box % 2 == 0 else 2.0), rtol=1e-5, atol=0)


@pytest.mark.parametrize("shape", [(), (7,), (6, 3, 4)])
@pytest.mark.parametrize("step_bytes", [1, 100, 1e9])
def test_add_from_is_the_sum_in_slices(shape, step_bytes):
    """engine.add_from (a pass's accumulators summed on the master GPU): the plain sum, whatever the slice."""
    from celeris import engine
    g = torch.Generator().manual_seed(5)
    a, b = torch.randn(shape, generator=g), torch.randn(shape, generator=g)
    want = a + b
    out = engine.add_from(a, b, step_bytes)
    assert out is a and torch.equal(a, want)


def test_add_from_moves_one_slice_at_a_time():
    """Another device's accumulator is never whole on the master: src.to(master) was a full copy beside the master's
    own accumulator (as large as the accumulators the batch was sized for). Checked where there is a GPU."""
    from celeris import engine
    dev = torch.device(gpu.default())
    if dev.type != "cuda":
        pytest.skip("needs a CUDA device (peak memory)")
    dst = torch.zeros((64, 1 << 18), device=dev)                  # 67 MB
    src = torch.ones((64, 1 << 18))
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    before = torch.cuda.memory_allocated(dev)
    engine.add_from(dst, src, 4e6)
    assert torch.cuda.max_memory_allocated(dev) - before <= 8e6   # (the whole copy: 67 MB)
    assert bool((dst == 1).all())


def test_batch_budget_counts_the_whole_pass_context_on_a_second_gpu(monkeypatch):
    """What a second GPU still has to receive is the whole pass context (ctx_bytes), not the references alone: with
    the fine stage the oversampled class images (up_al, 16 K b^2 bytes a half set) are copied too."""
    from contextlib import nullcontext
    from celeris import engine
    b, b_al, M, T1, H = 64, 64, 4000, 9, 2
    refs = H * M * b_al * (b_al // 2 + 1) * 12
    ctx = refs + 300e6                                            # references + other tensors of the context
    free = {}
    monkeypatch.setattr(engine.gpu, "is_gpu", lambda d: True)
    monkeypatch.setattr(engine.gpu, "use", lambda d: nullcontext())
    monkeypatch.setattr(engine, "release_cache", lambda: None)
    monkeypatch.setattr(engine, "gpu_free", lambda d: free[d])

    def budget(ctx_bytes, **f):
        free.clear()
        free.update(f)
        clf = SimpleNamespace(devs=list(f), log=lambda *a: None, p=SimpleNamespace(n_classes=50))
        return Classifier2D._batch_budget(clf, b, b_al, M, T1, H, True, ctx_bytes)
    total = 2.5e9
    one = budget(ctx, master=total - ctx)                         # the master, the context held
    assert 4 < one < 300
    assert budget(ctx, master=1e12, second=total) == one          # the same card as a second GPU
    assert budget(None, master=1e12, second=total) > one          # (the references alone: 300 MB too many)


@pytest.mark.parametrize("box", [24, 25])
def test_decoy_radial_average_is_the_full_planes(box):
    """Classifier2D._decoys averages a class spectrum per shell over the full plane from its half: every half-plane
    pixel stands for two but the kx = 0 column and, for an even box, the Nyquist column (it doubled 1:-1 for every
    box, so an odd box's last column counted once)."""
    from celeris.engine import freqs
    clf = Classifier2D.__new__(Classifier2D)
    clf.p = SimpleNamespace(junk_classes=1, n_classes=2, junk_res_a=1e-6)       # (no low-pass)
    clf.dev, clf.box_a = torch.device("cpu"), float(box)
    img = torch.randn(2, box, box, generator=torch.Generator().manual_seed(box))
    out = clf._decoys(torch.fft.rfft2(img, norm="forward"), box)
    fy, fx = freqs(box, "cpu")
    chk = torch.polar(torch.ones(box, box // 2 + 1), -2 * torch.pi * (fy[:, None] + fx[None, :]) * (box // 2) / box)
    got = (out[1] * chk.conj()).real                             # the decoy's shell means, half plane
    kf = torch.fft.fftfreq(box, d=1.0 / box)                     # the same means from the full plane
    chk_f = torch.polar(torch.ones(box, box), -2 * torch.pi * (kf[:, None] + kf[None, :]) * (box // 2) / box)
    d = (torch.fft.fft2(img[1], norm="forward") * chk_f.conj()).real
    sh = torch.round(torch.sqrt(kf[:, None] ** 2 + kf[None, :] ** 2)).long()
    n = int(sh.max()) + 1
    mean = (torch.zeros(n).index_add_(0, sh.flatten(), d.flatten())
            / torch.zeros(n).index_add_(0, sh.flatten(), torch.ones(box * box)))
    sh_h = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long()
    torch.testing.assert_close(got, mean[sh_h], rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(out[0], torch.fft.rfft2(img[0], norm="forward"))          # other classes untouched

@pytest.mark.parametrize("step_bytes", [1, 4000, 1e9])
def test_add_matmul_is_the_product_in_row_chunks(step_bytes):
    """engine.add_matmul (the soft-pose M-step's per-rotation second-moment sum): dst += a @ b a few rows of a at a
    time. One chunk is the whole product to the bit; smaller chunks equal it to float32 rounding (a GEMM's last bits
    may depend on its shape: 1e-6 of the largest value allowed, on purpose), and the same chunks repeat to the bit."""
    from celeris import engine
    dev = gpu.default()
    g = torch.Generator().manual_seed(9)
    a, b = torch.rand(37, 11, generator=g).to(dev), torch.rand(11, 60, generator=g).to(dev)
    start = torch.rand(37, 60, generator=g).to(dev)
    want = start + (a @ b).float()
    got = engine.add_matmul(start.clone(), a, b, step_bytes)
    if step_bytes >= 1e9:
        assert torch.equal(got, want)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-6 * float(want.abs().max()))
    assert torch.equal(engine.add_matmul(start.clone(), a, b, step_bytes), got)
    h = engine.add_matmul(start.clone(), a.half(), b.half(), step_bytes)           # fp16 factors, fp32 sum (GPU M-step)
    assert h.dtype == torch.float32
    torch.testing.assert_close(h, want, rtol=0, atol=5e-3 * float(want.abs().max()))


def test_add_matmul_holds_one_chunk_of_the_product():
    """The product was made whole before it was added: a temporary as large as the accumulator (and its fp16 form),
    which no batch size avoids. Checked where there is a GPU."""
    from celeris import engine
    dev = torch.device(gpu.default())
    if dev.type != "cuda":
        pytest.skip("needs a CUDA device (peak memory)")
    a, b = torch.rand(4096, 8, device=dev).half(), torch.rand(8, 4096, device=dev).half()
    dst = torch.zeros(4096, 4096, device=dev)                      # 67 MB
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    before = torch.cuda.memory_allocated(dev)
    engine.add_matmul(dst, a, b, 4e6)
    assert torch.cuda.max_memory_allocated(dev) - before <= 8e6   # (whole: 34 MB fp16 + 67 MB fp32)


def test_soft_pose_sums_in_chunks_are_the_whole_sums(monkeypatch):
    """Soft poses keep per-rotation sums; their second-moment product (add_matmul), the residual power and the
    rotation back into the class frame (FINISH_BYTES) are made a chunk at a time. With the default sizes a small run
    is one chunk (the numbers of the whole sums); one row / reference / class a chunk gives the same classes to
    float32 rounding (1e-4 of the largest value: sums in another order, iterated) and the same class for every particle, and
    repeats to the bit."""
    from celeris import engine
    whole, _ = _recorded_run(24, monkeypatch, n_classes=3, hard_pose=False)
    runs = []
    for _ in range(2):
        monkeypatch.undo()
        monkeypatch.setattr(engine, "MATMUL_BYTES", 1.0)
        monkeypatch.setattr(engine, "FINISH_BYTES", 1.0)
        runs.append(_recorded_run(24, monkeypatch, n_classes=3, hard_pose=False)[0])
    a, b = runs
    assert torch.isfinite(whole.classes).all() and whole.classes.abs().max() > 0
    # (1e-4 of the largest value: the sums' order differs every iteration and the run iterates - on a cluster CPU node
    # 2.9e-5 of the largest value at most, on others under 1e-5; a wrong chunk sum is off by the value itself)
    torch.testing.assert_close(a.classes, whole.classes, rtol=0, atol=1e-4 * float(whole.classes.abs().max()))
    assert torch.equal(a.cls, whole.cls)
    assert torch.equal(a.classes, b.classes) and torch.equal(a.cls, b.cls) and torch.equal(a.psi, b.psi)


@pytest.mark.parametrize("gold,hard", [(False, True), (True, True), (True, False)])
def test_a_run_with_transforms_in_a_transposed_layout(gold, hard, monkeypatch):
    """Intel XPU's rfft2 returns its spectra in a transposed layout (each image's rows and columns swapped in memory,
    the values the same), and abs() keeps that layout: a .view of them over the last two dimensions failed every
    Class2D pass there. A run whose every rfft2 gives that layout must give the classes of the row-major one (sums
    in another order: 1e-4 of the largest value) and the same class for every particle."""
    whole, _ = _recorded_run(24, monkeypatch, gold_standard=gold, hard_pose=hard)
    monkeypatch.undo()
    rfft2 = torch.fft.rfft2

    def transposed(*a, **k):
        y = rfft2(*a, **k)
        return y.mT.contiguous().mT if y.dim() >= 2 and y.shape[-1] > 1 and y.shape[-2] > 1 else y
    monkeypatch.setattr(torch.fft, "rfft2", transposed)
    assert not transposed(torch.zeros(3, 8, 8)).is_contiguous()
    t, _ = _recorded_run(24, monkeypatch, gold_standard=gold, hard_pose=hard)
    assert torch.isfinite(whole.classes).all() and whole.classes.abs().max() > 0
    torch.testing.assert_close(t.classes, whole.classes, rtol=0, atol=1e-4 * float(whole.classes.abs().max()))
    assert torch.equal(t.cls, whole.cls)


@pytest.mark.parametrize("kw", [dict(), dict(preserve_rare=True), dict(gold_standard=True)])
def test_fine_references_as_a_table_of_the_pass_are_the_per_pair_ones(kw, monkeypatch):
    """The local fine stage's references depend on the class, its coarse angle and the fine offset only: one table a
    pass (engine._fine_refs) instead of a rotation grid, a resampled image and a transform per (particle, class) pair
    and fine angle in every batch. On the CPU the run is the same to the bit with the table and without
    (FINE_REFS_BYTES 0: per pair), also in the minority-discovery profile and with one reference set per half set."""
    from celeris import engine
    table, seen = _recorded_run(24, monkeypatch, n_classes=3, **kw)
    assert all("fine" in c and "up_al" not in c for c, _ in seen)
    H, K = (2 if kw.get("gold_standard") else 1), 3
    for c, _ in seen:
        R, J = len(c["psi"]), len(c["dpsi"])
        assert c["fine"].shape == (H, K * R, J, c["b_al"], c["b_al"] // 2 + 1)
        # row k R + r, fine offset j = S (0 deg) is the coarse reference of class k at psi[r] up to the interpolation
        # (the coarse ones: Params.ref_interp on the same oversampled image; both bilinear by default)
        coarse = c["refs_x"][0].permute(1, 2, 0)
        torch.testing.assert_close(c["fine"][0][:, J // 2], coarse, rtol=0, atol=1e-5 * float(coarse.abs().max()))
    monkeypatch.undo()
    monkeypatch.setattr(engine, "FINE_REFS_BYTES", 0)
    pair, seen = _recorded_run(24, monkeypatch, n_classes=3, **kw)
    assert all("up_al" in c and "fine" not in c for c, _ in seen)
    for name in ("classes", "cls", "psi", "offsets", "maxprob", "noise2d"):
        assert torch.equal(getattr(table, name), getattr(pair, name)), name
    assert table.history[-1]["enc"] == pair.history[-1]["enc"]


def _planned(monkeypatch, free=1e12):
    """_batch_budget as on a GPU with `free` bytes (the CPU has no plan): the plan iterate's late table reads."""
    budget = Classifier2D._batch_budget

    def plan(self, *a, **k):
        bn = budget(self, *a, **k)
        self._last_plan = (0.0, free)
        return bn
    monkeypatch.setattr(Classifier2D, "_batch_budget", plan)


@pytest.mark.parametrize("kw", [dict(), dict(gold_standard=True), dict(gold_standard=True, preserve_rare=True)])
def test_a_fine_reference_table_past_the_limits_made_after_the_batch_size(kw, monkeypatch):
    """A table past FINE_REFS_BYTES (or a tenth of the free memory) is made after the batch size when it fits beside
    the batches' plan (FINE_REFS_ROOM), so the batch size and the run's numbers are those of the per-pair run; with a
    reference set per half set and both halves past that room, one table per half set, made by _run_pass for the half
    it is on. The same run to the bit on the CPU as per pair."""
    from celeris import engine
    monkeypatch.setenv("CELERIS_FINE_REFS_GB", "0")                 # per pair, both ways
    pair, _ = _recorded_run(24, monkeypatch, n_classes=3, **kw)
    monkeypatch.undo()
    monkeypatch.setattr(engine, "FINE_REFS_BYTES", 0)               # (the table before the batch size: never)
    _planned(monkeypatch)
    late, seen = _recorded_run(24, monkeypatch, n_classes=3, **kw)
    assert all("fine" in c and "up_al" not in c for c, _ in seen)
    if kw.get("gold_standard"):
        monkeypatch.undo()
        made = []
        fine_refs = Classifier2D._fine_refs

        def halves_only(self, up_al, *a, **k):
            if len(up_al) > 1:
                return None                                 # (both halves' table past the room)
            t = fine_refs(self, up_al, *a, **k)
            made.append(t is not None)
            return t
        monkeypatch.setattr(Classifier2D, "_fine_refs", halves_only)
        _planned(monkeypatch)
        half, seen = _recorded_run(24, monkeypatch, n_classes=3, **kw)
        assert all("fine" not in c and "up_al" in c for c, _ in seen)
        assert len(made) == 2 * len(seen) and all(made)      # a table per half set and pass
    else:
        half = late
    for name in ("classes", "cls", "psi", "offsets", "maxprob", "noise2d"):
        assert torch.equal(getattr(late, name), getattr(pair, name)), name
        assert torch.equal(getattr(half, name), getattr(pair, name)), name
    assert late.history[-1]["enc"] == half.history[-1]["enc"] == pair.history[-1]["enc"]


def test_no_late_fine_reference_table_without_room(monkeypatch):
    """No room beside the batches' plan (or a plan larger than the free memory): per pair, as before."""
    from celeris import engine
    monkeypatch.setattr(engine, "FINE_REFS_BYTES", 0)
    _planned(monkeypatch, free=1.0)
    _, seen = _recorded_run(24, monkeypatch, n_classes=3)
    assert all("fine" not in c and "up_al" in c for c, _ in seen)


def test_fine_reference_table_only_when_it_is_small_and_pays(monkeypatch):
    """No table past FINE_REFS_BYTES, nor when it has more rows (classes x coarse angles) than the pass has
    (particle, class) pairs: those passes build the references per pair, as before."""
    from celeris import engine
    clf = Classifier2D.__new__(Classifier2D)
    clf.dev, clf.devs = "cpu", ["cpu"]
    K, R, S, b = 3, 8, 4, 16
    up = torch.randn(1, K, 2 * b, 2 * b)
    psi, dpsi = torch.arange(R) * (360.0 / R), (torch.arange(2 * S + 1) - S) * (360.0 / R / S)
    kmask = torch.ones(b, b // 2 + 1)
    t = clf._fine_refs(up, psi, dpsi, b, kmask, n_pairs=K * R)
    assert t.shape == (1, K * R, 2 * S + 1, b, b // 2 + 1)
    assert clf._fine_refs(up, psi, dpsi, b, kmask, n_pairs=K * R - 1) is None
    monkeypatch.setattr(engine, "FINE_REFS_BYTES", t.numel() * 8 - 1)
    assert clf._fine_refs(up, psi, dpsi, b, kmask, n_pairs=10 ** 6) is None
    monkeypatch.setenv("CELERIS_FINE_REFS_GB", "0")                 # the benchmarks' switch: per pair
    monkeypatch.setattr(engine, "FINE_REFS_BYTES", 1e9)
    assert clf._fine_refs(up, psi, dpsi, b, kmask, n_pairs=10 ** 6) is None
    monkeypatch.delenv("CELERIS_FINE_REFS_GB")
    # in angle and class chunks of one: the same table
    monkeypatch.setattr(engine, "FINE_REFS_BYTES", 1e9)
    monkeypatch.setattr(engine, "REFS_BYTES", 1.0)
    assert torch.equal(clf._fine_refs(up, psi, dpsi, b, kmask, n_pairs=10 ** 6), t)
    # each row is the pair's own reference: class k turned by psi[r] + dpsi[j]
    k, r, j = 2, 5, 1
    img = F.grid_sample(up[0, k][None, None], engine.rot_grid((psi[r] + dpsi[j])[None], b, 2 * b), mode="bilinear",
                        padding_mode="zeros", align_corners=False)[0, 0]
    assert torch.equal(t[0, k * R + r, j], torch.fft.rfft2(img, norm="forward").to(torch.complex64))



@pytest.mark.parametrize("b,rotations,n", [(34, 37, 3), (40, 47, 109), (64, 64, 128)])
def test_fused_coarse_scores(
    monkeypatch: pytest.MonkeyPatch, b: int, rotations: int, n: int, triton_device: str, no_kernel_fallback: None,
) -> None:
    from celeris import splat
    dev = triton_device
    g = torch.Generator().manual_seed(206)
    classes, shifts = 5, 5
    rows = rotations * classes
    refs = torch.randn(b, rows, b // 2 + 1, dtype=torch.complex64, generator=g).to(dev)
    z = torch.randn(b, b // 2 + 1, n * shifts, dtype=torch.complex64, generator=g).to(dev)
    power = torch.rand(n, rows, generator=g).to(dev)
    phase = torch.randn(shifts, b, dtype=torch.complex64, generator=g).to(dev)
    prior = torch.rand(classes, generator=g).repeat_interleave(rotations).to(dev)
    c = dict(R=rotations, T1=shifts, b_al=b, mc=rotations * 2, ExT=phase, logprior=prior, temp=1., by_evidence=False)
    clf = Classifier2D.__new__(Classifier2D)
    clf.p = SimpleNamespace(n_classes=classes, particle_scale=False)
    # All poses tie for the first particle. Two nonfinite rotations
    # must select the earliest NaN in the second particle's first class.
    z[:, :, :shifts] = 0
    power[0] = 0
    power[1, 2:4] = float("nan")
    monkeypatch.setenv("CELERIS_CLASS_SHIFT", "0")
    monkeypatch.setattr("celeris.engine.COARSE_BYTES", b * n * shifts * 8 * rotations * 2)
    expected = clf._coarse_scores(c, refs, z, power)
    calls = []
    kernel = splat.class_pose_max

    def record(*args: Any) -> None:
        calls.append(args[2].shape[1])
        kernel(*args)

    monkeypatch.setattr(splat, "class_pose_max", record)
    monkeypatch.setenv("CELERIS_CLASS_SHIFT", "1")
    actual = clf._coarse_scores(c, refs, z, power)
    assert calls == [2 * rotations, 2 * rotations, rotations]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("active", [0, 1, 8, 13, 31, 35])
def test_class_numerator_matches_dense_products(active: int) -> None:
    """Include a full tile, partial packing, dense fallback and untouched tail."""
    dev = gpu.default()
    b, n, t, m, tile = 18, 19, 5, 35, 8
    gen = torch.Generator().manual_seed(195)
    dtype = torch.float16 if gpu.nvidia_arch(dev) else torch.float32
    phase = torch.randn(2*b, t, generator=gen).to(dev, dtype)
    g1, g2 = torch.randn(2, b, n*t, b+2, generator=gen).to(dev, dtype)
    wts = torch.zeros(t, m, n, t)
    rows = torch.randperm(m, generator=gen)[:active]
    wts[:, rows] = torch.rand(t, active, n, t, generator=gen)
    wts = wts.to(dev)
    expected = torch.randn(b, m, b+2, generator=gen).to(dev)
    actual = expected.clone()
    for i in range(0, m, tile):
        block = wts[:, i:i+tile]
        h = (phase @ block.reshape(t, -1).to(dtype)).view(2, b, block.shape[1], n*t)
        expected[:, i:i+tile] += (torch.bmm(h[0], g1) + torch.bmm(h[1], g2)).float() / 17.
    engine._class_numerator(actual, wts, wts.sum((0, 3)), phase, g1, g2, tile, 17., compact=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tie", [False, True])
def test_class_top_poses_match_dense_order(tie: bool) -> None:
    dev = gpu.default()
    # A tie between two groups must use the original full-row topk tie break.
    m, n = (4010, 168) if gpu.sm80_or_newer(dev) else (13, 4)
    ll = torch.randn(5, m, n, 5, generator=torch.Generator().manual_seed(314)).to(dev)
    ll[3, m - 1, 1, 2] = 100
    if tie:
        ll[0, 0, 1, 0] = 100
    flat = ll.permute(2, 1, 0, 3).reshape(n, -1)
    values, indices = flat.topk(256)
    got, best = engine._class_top_poses(ll)
    assert torch.equal(got, values)
    assert torch.equal(best, indices[:, 0])


def test_class_posterior_in_place_matches_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    from celeris import splat

    dev = gpu.default()
    ll = torch.randn(7, 705, 127, 7, generator=torch.Generator().manual_seed(711)).to(dev) * 21
    ll[0, 0, :, 0] = -torch.inf
    lse = ll.logsumexp((0, 1, 3))
    expected = (ll - lse[None, None, :, None]).exp()
    monkeypatch.setattr(gpu, "kernel_fallback", lambda name, exc: pytest.fail(f"{name}: {exc}"))
    assert splat.class_posterior_(ll, lse) is ll
    assert torch.equal(ll, expected)

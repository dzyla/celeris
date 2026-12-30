# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The global search's kept projections (abinitio.GLOBAL_KEEP_PROJ) and score_poses' fused 3 x 3 offset grid
(SCORE_POSES_FUSED): the same candidates and scores as the paths they replace (float32 summation order aside).
The fused scoring needs splat's kernels (a GPU); the kept projections run on the CPU too."""
import pytest
import torch

from celeris import abinitio as ab, splat

from test_score_blocks import _case


@pytest.fixture
def flags():
    keep = (ab.GLOBAL_KEEP_PROJ, ab.RESCUE_TF32, ab.SCORE_POSES_FUSED, ab.GLOBAL_KEEP_BLOCKS)
    yield
    ab.GLOBAL_KEEP_PROJ, ab.RESCUE_TF32, ab.SCORE_POSES_FUSED, ab.GLOBAL_KEEP_BLOCKS = keep


@pytest.mark.parametrize("topk,S", [(1, 1), (1, 9), (5, 9)])
def test_kept_projections_match_chunked_search(flags, topk, S):
    clf, refs, A, t, half = _case(n=13, J=1, b=16)
    for r in refs:
        r.projection_layout()
    A, t = A[:, 0], t[:, 0]
    idx = torch.arange(len(A))
    g = torch.tensor([-1.5, 0.0, 1.5])
    shifts = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2) if S > 1 else None
    out = {}
    ab.RESCUE_TF32 = False
    for keep in (False, True):
        ab.GLOBAL_KEEP_PROJ = keep
        out[keep] = ab.global_search(clf, idx, A, t, refs, half, 8.0, 20.0, shifts=shifts, topk=topk, log=lambda *a: None)
    old, new = out[False], out[True]
    assert torch.allclose(old[1], new[1], rtol=1e-4, atol=1e-4)          # best / top-k scores
    assert torch.allclose(old[0], new[0], atol=1e-6)                       # the same orientations
    assert torch.allclose(old[2], new[2], rtol=1e-5, atol=1e-5)            # current-pose score
    if S > 1:
        assert torch.allclose(old[3], new[3])                              # and shifts


def _blocked_case(monkeypatch, n=13):
    """A search whose grid does not fit in a quarter of the free memory, cut into several chunks of particles and of
    orientations (limit_batch capped at 5): the path without kept projections and the blocked one see the same
    sizes."""
    from celeris import gpu
    from celeris.engine import freqs
    clf, refs, A, t, half = _case(n=n, J=1, b=16)
    for r in refs:
        r.projection_layout()
    fy, fx = freqs(16, "cpu")
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    Fb = int(((kr >= 1) & (kr <= clf.box_a / 8.0)).sum())
    H = len(ab.global_grid(20.0, None, 0.0, "cpu", refine=True))
    monkeypatch.setattr(ab, "_free", lambda *a, **k: 4 * Fb * 12 * 23)      # a quarter holds 23 orientations
    monkeypatch.setattr(gpu, "limit_batch", lambda dev, k, per: max(1, min(int(k), 5)))
    return clf, refs, A[:, 0], t[:, 0], half, H


@pytest.mark.parametrize("topk,S,scaled", [(1, 9, False), (5, 9, False), (5, 1, False), (5, 9, True), (1, 1, True)])
def test_kept_projections_in_blocks_are_the_chunked_search(flags, monkeypatch, topk, S, scaled):
    """GLOBAL_KEEP_BLOCKS: the grid's projections kept a block of orientations at a time give exactly the results of
    the search without kept projections (the same chunks, products and merges in the same order)."""
    clf, refs, A, t, half, H = _blocked_case(monkeypatch)
    idx = torch.arange(len(A))
    g = torch.tensor([-1.5, 0.0, 1.5])
    shifts = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2) if S > 1 else None
    calls = []
    scan = ab._global_scan_blocks
    monkeypatch.setattr(ab, "_global_scan_blocks", lambda *a: (calls.append(a[16]), scan(*a))[1])
    out = {}
    for blocks in (False, True):
        ab.GLOBAL_KEEP_BLOCKS = blocks
        out[blocks] = ab.global_search(clf, idx, A, t, refs, half, 8.0, 20.0, shifts=shifts, topk=topk, scaled=scaled,
                                       log=lambda *a: None)
    ab.GLOBAL_KEEP_BLOCKS = True
    assert calls and calls[0] == 20 and H > 3 * calls[0]          # blocks of 20 (a multiple of the chunk of 5)
    for a, b in zip(out[False], out[True]):
        assert torch.equal(a, b)


def test_blocked_search_ties_and_out_of_memory(flags, monkeypatch):
    """Exactly tied scores pick the same candidates as the search without kept projections; out of memory while the
    blocks are held, the search runs again without them."""
    clf, refs, A, t, half, H = _blocked_case(monkeypatch)
    idx = torch.arange(len(A))
    zero = [torch.zeros_like(r.ft) for r in refs]
    for r, z in zip(refs, zero):
        r.ft = z
    out = {}
    for blocks in (False, True):
        ab.GLOBAL_KEEP_BLOCKS = blocks
        out[blocks] = ab.global_search(clf, idx, A, t, refs, half, 8.0, 20.0, topk=5, scaled=True, log=lambda *a: None)
    ab.GLOBAL_KEEP_BLOCKS = True
    assert float(out[True][1].abs().max()) == 0.0
    for a, b in zip(out[False], out[True]):
        assert torch.equal(a, b)
    logs = []

    def oom(*a):
        raise RuntimeError("CUDA out of memory (test)")
    monkeypatch.setattr(ab, "_global_scan_blocks", oom)
    got = ab.global_search(clf, idx, A, t, refs, half, 8.0, 20.0, topk=5, scaled=True, log=logs.append)
    assert any("without them" in l for l in logs)
    for a, b in zip(out[False], got):
        assert torch.equal(a, b)


@pytest.mark.parametrize("topk,S", [(1, 9), (5, 9), (5, 1)])
def test_tf32_search_in_blocks_is_the_whole_kept_grid(flags, monkeypatch, topk, S):
    """With tf32 (the rescue's search) a grid that does not fit is scanned in blocks as the whole kept grid is (one
    [Re; Im] GEMM per chunk, TF32 on a GPU): the same candidates and shifts as the whole grid kept, at that precision.
    On the CPU (no TF32) bit for bit; on a GPU the same candidates, scores to TF32's rounding."""
    from celeris.engine import freqs
    clf, refs, A, t, half = _case(n=13, J=1, b=16)
    for r in refs:
        r.projection_layout()
    A, t = A[:, 0], t[:, 0]
    idx = torch.arange(len(A))
    g = torch.tensor([-1.5, 0.0, 1.5])
    shifts = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2) if S > 1 else None
    fy, fx = freqs(16, "cpu")
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    Fb = int(((kr >= 1) & (kr <= clf.box_a / 8.0)).sum())
    H = len(ab.global_grid(20.0, None, 0.0, "cpu", refine=True))
    monkeypatch.setattr(ab, "GLOBAL_KEEP_HC", 64)
    ab.GLOBAL_KEEP_PROJ = ab.GLOBAL_KEEP_BLOCKS = True
    calls = []
    scan = ab._global_scan_kept_blocks
    monkeypatch.setattr(ab, "_global_scan_kept_blocks", lambda *a: (calls.append(a[16]), scan(*a))[1])
    out = {}
    real_free = ab._free
    for arm, free in (("whole", None), ("blocks", 4 * Fb * 12 * (H // 3 + 1))):
        monkeypatch.setattr(ab, "_free", real_free if free is None else (lambda *a, f=free, **k: f))
        out[arm] = ab.global_search(clf, idx, A, t, refs, half, 8.0, 20.0, shifts=shifts, topk=topk, tf32=True,
                                    log=lambda *a: None)
    assert calls and calls[0] % 64 == 0 and calls[0] < H
    w, bl = out["whole"], out["blocks"]
    assert torch.equal(w[0], bl[0])                                        # the same orientations
    if S > 1:
        assert torch.equal(w[3], bl[3])                                    # and shifts
    if w[1].device.type == "cpu":
        assert torch.equal(w[1], bl[1]) and torch.equal(w[2], bl[2])
    else:
        assert torch.allclose(w[1], bl[1], rtol=1e-3, atol=1e-3)


def test_one_precision_on_every_memory_path(flags, monkeypatch):
    """With tf32 every path of the search (whole grid kept, kept in blocks, kept in blocks of chunks smaller than the
    kept path's, without kept projections) runs its cross terms on TF32 and its power terms in float32; without tf32
    everything in float32. A quarter of the free memory under one of the kept path's chunks shrinks the chunks
    instead of leaving TF32."""
    from celeris.engine import freqs
    clf, refs, A, t, half = _case(n=13, J=1, b=16)
    for r in refs:
        r.projection_layout()
    A, t = A[:, 0], t[:, 0]
    idx = torch.arange(len(A))
    g = torch.tensor([-1.5, 0.0, 1.5])
    shifts = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
    fy, fx = freqs(16, "cpu")
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    Fb = int(((kr >= 1) & (kr <= clf.box_a / 8.0)).sum())
    H = len(ab.global_grid(20.0, None, 0.0, "cpu", refine=True))
    calls, kept = [], []
    mm = ab._mm
    monkeypatch.setattr(ab, "_mm", lambda a, b, tf32: (calls.append((a.shape[0], bool(tf32))), mm(a, b, tf32))[1])
    scan = ab._global_scan_kept_blocks
    monkeypatch.setattr(ab, "_global_scan_kept_blocks", lambda *a: (kept.append(a[16:18]), scan(*a))[1])
    real_free = ab._free
    arms = (("whole", True, None, 8192), ("blocks", True, H // 3 + 1, 64),
            ("small chunks", True, H // 3 + 1, 100000), ("not kept", False, None, 8192))
    for name, keep, quarter, khc in arms:
        ab.GLOBAL_KEEP_PROJ = keep
        monkeypatch.setattr(ab, "GLOBAL_KEEP_HC", khc)
        monkeypatch.setattr(ab, "_free", real_free if quarter is None else (lambda *a, q=quarter, **k: 4 * Fb * 12 * q))
        for tf32 in (True, False):
            calls.clear()
            ab.global_search(clf, idx, A, t, refs, half, 8.0, 20.0, shifts=shifts, topk=5, tf32=tf32,
                             log=lambda *a: None)
            assert calls, name
            cross = {f for rows, f in calls if rows > 13}           # (S m rows, m of one half set's 13)
            power = {f for rows, f in calls if rows <= 13}
            assert cross == {tf32} and power == {False}, (name, tf32, cross, power)
    # (blocks and small chunks went through the kept scan in blocks; small chunks with chunks under 64 orientations)
    assert len(kept) == 2 and kept[1][0] < H and kept[1][1] <= H // 3 + 1


def test_search_never_touches_the_process_wide_tf32_switch(flags, monkeypatch):
    """TF32 is chosen per product (tf32mm.py), never by PyTorch's process-wide switch, which would change other
    threads' float32 products launched meanwhile: a TF32 search on every memory path leaves it alone."""
    from celeris import gpu
    touched = []
    monkeypatch.setattr(gpu, "set_tf32", lambda on: touched.append(on))
    clf, refs, A, t, half, H = _blocked_case(monkeypatch)
    idx = torch.arange(len(A))
    for keep, blocks in ((True, True), (False, True), (True, False)):
        ab.GLOBAL_KEEP_PROJ, ab.GLOBAL_KEEP_BLOCKS = keep, blocks
        ab.global_search(clf, idx, A, t, refs, half, 8.0, 20.0, topk=5, tf32=True, log=lambda *a: None)
    assert touched == []
    assert not any(hasattr(ab, n) for n in ("_tf32", "_TF32_LOCK"))


def test_blocked_fallback_lets_go_of_the_first_attempt(flags, monkeypatch):
    """Out of memory with the blocks held: the first attempt's grid is released before the search makes it again."""
    import gc
    import weakref
    clf, refs, A, t, half, H = _blocked_case(monkeypatch)
    idx = torch.arange(len(A))
    grids = []
    grid = ab.global_grid
    ab._GRID_KEPT.clear()                   # (a grid kept by an earlier search of this step: made anew here)

    def record(*a, **k):
        if grids:
            gc.collect()
            assert grids[0]() is None, "the first attempt's grid is still held"
        out = grid(*a, **k)
        grids.append(weakref.ref(out))
        return out
    monkeypatch.setattr(ab, "global_grid", record)

    def oom(*a):
        raise RuntimeError("CUDA out of memory (test)")
    monkeypatch.setattr(ab, "_global_scan_blocks", oom)
    ab.global_search(clf, idx, A, t, refs, half, 8.0, 20.0, topk=5, log=lambda *a: None)
    assert len(grids) == 2


def test_fused_poses_match_torch(flags):
    clf, refs, A, t, half = _case(n=9, J=6, b=24)
    for r in refs:
        r.projection_layout()
    if refs[0].ft is None or refs[0].ft.dtype != torch.float32 or not splat.enabled(refs[0].ft):
        pytest.skip("splat kernels not available here")
    idx = torch.arange(len(A))
    g = torch.tensor([-0.7, 0.0, 0.7])
    offs = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
    tb = t[:, :1].expand(-1, 6, -1).reshape(9, 2, 3, 2)[:, :, :1].expand(-1, -1, 3, -1).reshape(9, 6, 2)  # 2 blocks
    res = {}
    for fused in (False, True):
        ab.SCORE_POSES_FUSED = fused
        res[fused] = (ab.score_poses(clf, idx, A, t[:, 0], refs, half, 8.0, shifts=offs),
                      ab.score_poses(clf, idx, A, tb, refs, half, 8.0, shifts=offs, t_blocks=2))
    for k in range(2):
        (l0, s0), (l1, s1) = res[False][k], res[True][k]
        assert torch.allclose(l0, l1, rtol=1e-4, atol=1e-4)
        assert torch.allclose(s0, s1)


@pytest.mark.parametrize("scaled,prior,topk", [(False, False, 1), (False, True, 1), (True, False, 1), (False, False, 4),
                                               (True, True, 4)])
def test_best_offset_first_gives_the_subtract_first_scores(scaled, prior, topk):
    """_global_scan_kept takes each orientation's best offset before the power term and the prior (the same for every
    offset; what follows is monotone in the cross term, rounding included): the scores, orientations and offsets of
    subtracting first and taking the best offset after, bit for bit."""
    g = torch.Generator().manual_seed(3)
    S, m, F, H, hc = 7, 11, 40, 53, 16
    Xs = torch.complex(torch.randn(S * m, F, generator=g), torch.randn(S * m, F, generator=g))
    C2 = torch.rand(m, F, generator=g)
    Pk = torch.randn(2 * F, H, generator=g)
    P2k = Pk[:F] ** 2 + Pk[F:] ** 2
    lp = torch.randn(H, generator=g) if prior else None
    sel = torch.arange(m)

    def fresh():
        return (torch.full((m, topk), -float("inf")), torch.zeros((m, topk), dtype=torch.long),
                torch.zeros((m, topk), dtype=torch.long)) if topk > 1 else \
            (torch.full((m,), -float("inf")), torch.zeros(m, dtype=torch.long), torch.zeros(m, dtype=torch.long))
    got = fresh()
    ab._global_scan_kept(Xs, C2, Pk, P2k, hc, S, sel, scaled, lp, topk, got if topk > 1 else None,
                         None if topk > 1 else got)
    ref = fresh()                                   # the order before: power term and prior on (S, m, Hc), then max
    Xc = torch.cat([Xs.real, -Xs.imag], 1)
    for c in range(0, H, hc):
        c1 = min(H, c + hc)
        pw = torch.mm(C2, P2k[:, c:c1]).mul_(0.5)
        ll = torch.mm(Xc, Pk[:, c:c1]).view(S, m, -1)
        ll = ll.clamp_min(0) ** 2 / (4 * pw.clamp_min(1e-30)) if scaled else ll.sub_(pw)
        if lp is not None:
            ll.add_(lp[c:c1])
        ll, sb = ll.max(0)
        if topk > 1:
            v, k = torch.topk(torch.cat([ref[0], ll], 1), topk, dim=1)
            hh = torch.cat([ref[1], torch.arange(c, c1).expand(m, -1)], 1)
            ref = (v, hh.gather(1, k), torch.cat([ref[2], sb], 1).gather(1, k))
            continue
        v, k = ll.max(1)
        upd = v > ref[0]
        ref[0][upd], ref[1][upd] = v[upd], k[upd] + c
        ref[2][upd] = sb.gather(1, k[:, None])[:, 0][upd]
    for a, b in zip(got, ref):
        assert torch.equal(a, b)


@pytest.mark.parametrize("scaled,prior,S", [(False, False, 7), (False, True, 7), (True, False, 7), (False, False, 1)])
def test_float16_candidates_rescored_give_the_float32_scan(scaled, prior, S):
    """global_search cand16 (_scan_candidates): the float16 scan's candidates scored again in float32 at every offset -
    the float32 scan's orientations and offsets, its scores up to summation order."""
    g = torch.Generator().manual_seed(5)
    m, F, H, hc, T = 9, 48, 70, 16, 8
    Xs = torch.complex(torch.randn(S * m, F, generator=g), torch.randn(S * m, F, generator=g))
    C2 = torch.rand(m, F, generator=g)
    Pk = torch.randn(2 * F, H, generator=g)
    P2k = Pk[:F] ** 2 + Pk[F:] ** 2
    lp = torch.randn(H, generator=g) if prior else None
    sel = torch.arange(m)

    def fresh():
        return torch.full((m,), -float("inf")), torch.zeros(m, dtype=torch.long), torch.zeros(m, dtype=torch.long)
    ref, got = fresh(), fresh()
    ab._global_scan_kept(Xs, C2, Pk, P2k, hc, S, sel, scaled, lp, 1, None, ref)
    sp = Pk.abs().amax()
    ab._global_scan_kept(Xs, C2, Pk, P2k, hc, S, sel, scaled, lp, 1, None, got, c16=((Pk / sp).half(), sp, T))
    assert torch.equal(ref[1], got[1]) and torch.equal(ref[2], got[2])
    assert torch.allclose(ref[0], got[0], rtol=1e-5, atol=1e-5)


def test_one_map_for_both_halves_is_projected_once(flags, monkeypatch):
    """global_search with the same reference for both half sets (a search from one start map) projects the grid once;
    the results are those of two equal references."""
    import copy
    clf, refs, A, t, half = _case(n=13, J=1, b=16)
    for r in refs:
        r.projection_layout()
    A, t = A[:, 0], t[:, 0]
    idx = torch.arange(len(A))
    ab.GLOBAL_KEEP_PROJ = True
    n_proj = [0]
    real = ab.Volume.project

    def project(self, A_, *a, **k):
        n_proj[0] += A_.reshape(-1, 3, 3).shape[0]
        return real(self, A_, *a, **k)
    monkeypatch.setattr(ab.Volume, "project", project)
    one = ab.global_search(clf, idx, A, t, [refs[0], refs[0]], half, 8.0, 20.0, log=lambda *a: None)
    n_one, n_proj[0] = n_proj[0], 0
    two = ab.global_search(clf, idx, A, t, [refs[0], copy.deepcopy(refs[0])], half, 8.0, 20.0, log=lambda *a: None)
    H = len(ab.global_grid(20.0, None, 0.0, "cpu", refine=True))
    assert n_proj[0] - n_one == H
    for a, b in zip(one, two):
        assert torch.equal(a, b)

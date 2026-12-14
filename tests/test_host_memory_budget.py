# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Accumulators a refinement keeps on the host between its reconstructions (active_set keep, anneal_basins alt_cache):
two padded accumulators each, 2 x G^2 (G / 2) x 12 bytes (8.7 GB at a working box of 450 px, pad 2). They are
kept only when they fit in the host memory available (engine._host_available: the cgroup limit's), else every particle
is inserted at each reconstruction - the same map. Why: a Refine3D of 88,636 particles at box 450 under a 15 GB
memory limit was killed with its store sized from the limit and these copies outside it. CPU, ~1 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_kept_host_memory.py
"""
import torch

from celeris import abinitio as ab, engine


def test_active_set_keeps_its_accumulators_only_with_host_room(monkeypatch):
    from test_active_set import _cc, _parts, _refine
    o = dict(share=0.34, judge=False, sweeps=1)
    mf, Af, tf, hf, laf, _, _ = _refine(marginalize=4, active_set=dict(o, keep=False))
    monkeypatch.setattr(engine, "_host_available", lambda: 1e6)          # 1 MB free: no room for them
    m, A, t, h, la, lines, _ = _refine(marginalize=4, active_set=o)
    assert [x["active"]["kind"] for x in _parts(h)] == ["probe", "rest"]
    assert not [r for r in la if r.get("reconstruction")]                 # every particle inserted each time
    assert any("host memory" in ln and "kept accumulators" in ln for ln in lines), lines
    assert _cc(m, mf) > 0.99999
    assert float((A - Af).abs().max()) < 1e-4
    # room for them: kept as before
    monkeypatch.setattr(engine, "_host_available", lambda: 1e12)
    _, _, _, _, la2, lines2, _ = _refine(marginalize=4, active_set=o)
    assert [r for r in la2 if r.get("reconstruction")]
    assert not any("host memory" in ln for ln in lines2)


def test_anneal_kept_insertions_only_with_host_room(monkeypatch):
    from test_anneal_basins import _hold_run
    m0, s0, r0 = _hold_run(alt_cache=False)
    monkeypatch.setattr(engine, "_host_available", lambda: 1e6)
    m1, s1, r1 = _hold_run(alt_cache=True, alt_tol=0.0)
    assert not [r for r in r1 if "alt_rows" in r]                         # no kept rows: inserted every time
    assert torch.allclose(m1, m0, atol=1e-6 * float(m0.abs().max()))
    monkeypatch.setattr(engine, "_host_available", lambda: 1e12)
    m2, s2, r2 = _hold_run(alt_cache=True, alt_tol=0.0)
    assert [r for r in r2 if "alt_rows" in r]


def test_kept_host_room_rule(monkeypatch):
    monkeypatch.setattr(engine, "_host_available", lambda: 10e9)
    assert ab.kept_host_room(4.9e9)
    assert not ab.kept_host_room(5.1e9)
    assert not ab.kept_host_room(3e9, more=2.5e9)                         # beside a pair already promised
    assert ab.kept_bytes(900) == 2 * 900 ** 2 * 450 * 12             # 8.7 GB: box 450 at pad 2


def test_phase_noise_over_its_budget_holds_two_volumes(monkeypatch):
    """phase_noise (corrected_masked_fsc's phase randomisation, every refinement iteration): over its cache budget the
    volumes are drawn as they are used, at most two held at once - not all 2 x n_rand (8 x 365 MB = 2.9 GB at box 450,
    drawn outside any budget: what overran a 15 GB limit in a Refine3D of 88,636 particles at box 450). The same numbers
    as the volumes drawn at once and kept."""
    import gc
    import weakref
    shape, seed, count = (24, 24, 24), 5, 8
    monkeypatch.setattr(ab, "_noise_budget", lambda: 1e12)
    ab._NOISE.clear()
    want = [v.clone() for v in ab.phase_noise(shape, seed, count)]
    ab._NOISE.clear()
    monkeypatch.setattr(ab, "_noise_budget", lambda: 1.0)
    alive, at_draw = [], []
    randn = torch.randn

    def counted(*a, **k):                                               # live draws when the next one is allocated
        gc.collect()
        at_draw.append(sum(r() is not None for r in drawn))
        v = randn(*a, **k)
        drawn.append(weakref.ref(v))
        return v
    drawn = []
    monkeypatch.setattr(torch, "randn", counted)
    seq = ab.phase_noise(shape, seed, count)
    assert len(seq) == count
    for i in range(count):
        v = seq[i]
        assert torch.equal(v, want[i])
        alive.append(weakref.ref(v))
        del v
        gc.collect()
        assert sum(r() is not None for r in alive) <= 2, i
    for i, v in enumerate(seq):                                         # a second pass: drawn again, the same numbers
        assert torch.equal(v, want[i])
    del v
    assert torch.equal(seq[3], want[3]) and torch.equal(seq[1], want[1])        # out of order too
    assert at_draw and max(at_draw) <= 1                                # a new draw beside at most one kept
    assert not ab._NOISE                                                # nothing kept over the budget


def test_corrected_fsc_the_same_over_the_noise_budget(monkeypatch):
    g = torch.Generator().manual_seed(0)
    base = torch.randn(32, 32, 32, generator=g)
    h1, h2 = base + 0.5 * torch.randn(32, 32, 32, generator=g), base + 0.5 * torch.randn(32, 32, 32, generator=g)
    r = torch.linspace(-1, 1, 32)
    mask = ((r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2) < 0.5).float()
    monkeypatch.setattr(ab, "_noise_budget", lambda: 1e12)
    ab._NOISE.clear()
    f0 = ab.corrected_masked_fsc(h1, h2, mask)
    ab._NOISE.clear()
    monkeypatch.setattr(ab, "_noise_budget", lambda: 1.0)
    f1 = ab.corrected_masked_fsc(h1, h2, mask)
    assert torch.equal(f0, f1)


def test_no_headroom_under_a_limit_is_zero_not_the_machines_memory(monkeypatch):
    """engine._host_available under a cgroup limit with nothing left (gpu._ram: 0 available of the limit) is 0, not the
    machine's MemAvailable (a budget would otherwise approve gigabytes at the limit)."""
    import importlib.util
    from celeris import gpu, hostmem, tomo_refine
    spec = importlib.util.spec_from_file_location("celeris._hostmem_unpatched", hostmem.__file__)
    hm = importlib.util.module_from_spec(spec)                         # (conftest replaces hostmem.available)
    spec.loader.exec_module(hm)
    monkeypatch.setenv("CELERIS_HOST_LEDGER", "off")
    monkeypatch.setattr(gpu, "_ram", lambda cgroup=True: (0, int(16e9)))
    monkeypatch.setattr(gpu, "cgroup_memory", lambda *a, **k: (0, int(16e9)))
    assert engine._host_available() == 0.0
    assert hm.available() == 0.0
    assert tomo_refine._mem_available() == 0.0
    # no limit: a 0 is not a measurement (as before - e.g. a vm_stat without its page lines on macOS)
    monkeypatch.setattr(gpu, "cgroup_memory", lambda *a, **k: None)
    assert engine._host_available() > 0 and hm.available() == float("inf") and tomo_refine._mem_available() > 0
    monkeypatch.setattr(gpu, "_ram", lambda cgroup=True: (int(3e9), int(16e9)))
    assert engine._host_available() == 3e9


def test_3d_store_budget_leaves_room_for_box_volumes():
    """The packed store's host budget of a 3D job (host_reserve_b > 0) leaves HOST_STORE_B3 bytes per working-box voxel
    for the refinement's own box-sized volumes on the host (6-7 float32 maps at its peaks: 2.2-2.6 GB at box 450, which
    the per-particle term does not cover - a box-450 Refine3D under a 15 GB limit was killed with 0.3 GB left)."""
    n, avail, own = 88636, 14.9e9, 12000.0
    plain = engine.packed_host_budget(n, avail, own)
    assert plain == 0.6 * avail - n * own                                # (no box: as before)
    b = engine.packed_host_budget(n, avail, own, box=450)
    assert abs((plain - b) - engine.HOST_STORE_B3 * 450 ** 3) < 1.0
    assert 2.0e9 <= plain - b <= 3.0e9


def test_noise_draws_let_go_before_the_leak_judge(monkeypatch):
    """corrected_masked_fsc's second correction lets the noise volumes it holds over the budget go (drop_kept_noise)
    before the two-shell judge draws its own, so the two are never held together; a later use draws them again."""
    monkeypatch.setattr(ab, "_noise_budget", lambda: 1.0)
    seq = ab.phase_noise((8, 8, 8), 1, 4)
    want = seq[1].clone()
    seq[0], seq[1]
    assert len(seq._kept) == 2
    ab.drop_kept_noise(seq)
    assert not seq._kept and torch.equal(seq[1], want)
    ab.drop_kept_noise([torch.zeros(2)])                                # (a list within the budget: nothing to do)
    import inspect
    src = inspect.getsource(ab.corrected_masked_fsc) + inspect.getsource(ab.corrected_masked_fscs)
    assert src.count("drop_kept_noise(noise)") >= 2

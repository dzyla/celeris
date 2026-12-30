# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Active sets in the converged iterations of a 3D refinement (refine_particles active_set; activeset.py): the blocks
partition every half set, a sweep visits every particle once, the kept accumulators' delta replaces exactly the
insertions that changed, and a refinement with the option searches a block per pass at the finest step, reconstructs
from all particles and ends near the refinement without it. CPU, ~2 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_active_set.py
"""
import torch

from celeris import abinitio as ab, activeset as acs
from test_noise_start import QUIET, _Loaded, _simulate

N = 160


def test_settings():
    assert acs.settings(None) is None and acs.settings(0) is None and acs.settings(1.0) is None
    a = acs.settings(0.25)
    assert a["blocks"] == 4 and a["keep"] and a["sweeps"] == 0 and a["judge"] and a["gain"] == 0.001
    assert acs.settings(dict(share=0.3))["blocks"] == 4 and acs.settings(dict(share=0.5, keep=False))["blocks"] == 2
    assert acs.settings(True)["share"] == acs.DEFAULTS["share"]
    try:
        acs.settings(dict(nonsense=1))
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown setting must be refused")


def test_blocks_partition_each_half_and_a_sweep_visits_every_particle_once():
    half = torch.randperm(1001, generator=torch.Generator().manual_seed(1)) % 2
    blk = acs.blocks(half, 4, seed=3, chunk=1)
    assert blk.min() == 0 and blk.max() == 3
    for h in (0, 1):                    # each half set split evenly: no block is one half's alone
        c = torch.bincount(blk[half == h], minlength=4)
        assert int(c.max() - c.min()) <= 1
    seen = torch.zeros(1001, dtype=torch.long)
    for k in range(4):
        rows, w = acs.pick(blk, k, 4)
        seen[rows] += 1
        assert abs(float(w.sum()) - 1001) < 1e-2          # the block stands for the whole set
    assert bool((seen == 1).all())
    assert torch.equal(acs.pick(blk, 5, 4)[0], acs.pick(blk, 1, 4)[0])      # the blocks come round again
    assert not torch.equal(acs.blocks(half, 4, seed=3), acs.blocks(half, 4, seed=4))
    # chunks of consecutive particles: a block is a few runs, the blocks within a chunk of each other in size
    bc = acs.blocks(torch.zeros(100000, dtype=torch.long), 4, seed=3)
    runs = int((bc[1:] != bc[:-1]).sum()) + 1
    c = torch.bincount(bc, minlength=4)
    assert runs <= 100000 // 2048 + 1 and int(c.max() - c.min()) <= 2048 and bool((c > 0).all())


def test_pick_with_movers_extrapolates_by_stratum():
    blk = torch.arange(100) % 4
    mover = torch.zeros(100, dtype=torch.bool)
    mover[[1, 2, 3, 40]] = True                           # (40 is in block 0 as well)
    rows, w = acs.pick(blk, 0, 4, mover)
    assert set(rows.tolist()) == set(range(0, 100, 4)) | {1, 2, 3}
    wm = dict(zip(rows.tolist(), w.tolist()))
    assert wm[1] == wm[2] == wm[3] == wm[40] == 1.0       # movers: all searched, each stands for itself
    assert abs(wm[0] - 96 / 24) < 1e-6                    # 96 others, 24 of them in the block
    off = torch.zeros(len(rows))
    off[rows == 1] = 1.0
    off[rows == 0] = 0.5
    assert abs(acs.extrapolate(off, w) - (1.0 + 0.5 * 4.0)) < 1e-5


def _rows(n=40, K=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = ab.euler_to_matrix(*(torch.rand(n * K, 3, generator=g) * torch.tensor([360., 180., 360.])).T).reshape(n, K, 3, 3)
    t = torch.randn(n, K, 2, generator=g)
    wv = torch.rand(n, K, generator=g) + 0.1
    return A.float(), t, wv, wv * 1.1


def test_delta_replaces_exactly_what_changed():
    A, t, wv, wd = _rows()
    wd[5], wv[5] = 0.0, 0.0                               # a particle left out of the reconstruction
    rows, Ar, tr, vr, dr, rec, info = acs.delta(None, A, t, wv, wd)
    assert info["rebuilt"] and info["changed"] == 39 and 5 not in rows.tolist() and Ar.shape[1] == 3
    # nothing changed: nothing to insert
    rows, *_, rec2, info = acs.delta(rec, A, t, wv, wd)
    assert len(rows) == 0 and not info["rebuilt"] and info["changed"] == 0
    # three particles change (a pose, a shift, a weight), a dropped one comes back, a point without weight moves
    A2, t2, wv2, wd2 = (x.clone() for x in (A, t, wv, wd))
    A2[3, 1] = A[4, 1]
    t2[7, 0] += 0.3
    wv2[9, 2] *= 1.5
    wv2[5], wd2[5] = 0.5, 0.6
    wd2[11, 0] = wv2[11, 0] = 0.0
    rec = acs.delta(None, A2, t2, wv2, wd2)[5]            # (the record with point (11, 0) at weight 0)
    A3 = A2.clone()
    A3[11, 0] = A2[12, 0]                                 # a point with no weight in either: not a change
    assert len(acs.delta(rec, A3, t2, wv2, wd2)[0]) == 0
    rows, Ar, tr, vr, dr, rec3, info = acs.delta(acs.delta(None, A, t, wv, wd)[5], A3, t2, wv2, wd2)
    assert sorted(rows.tolist()) == [3, 5, 7, 9, 11] and Ar.shape[1] == 6 and not info["rebuilt"]
    # the old points with the opposite weights, then the new ones: the sums over all points equal the new minus the old
    i = rows.tolist().index(9)
    assert torch.allclose(vr[i, :3], -wv[9]) and torch.allclose(vr[i, 3:], wv2[9]) and torch.equal(Ar[i, :3], A[9])
    assert torch.allclose(vr.sum(), (wv2 - wv).sum(), atol=1e-5)
    assert torch.equal(rec3["wv"], wv2) and torch.equal(rec3["A"], A3)
    # most particles changed: the accumulators are made anew from the new points alone
    rows, Ar, *_, info = acs.delta(rec3, A3.flip(0), t2, wv2, wd2, rebuild=0.5)
    assert info["rebuilt"] and Ar.shape[1] == 3 and len(rows) == 40


def _data(seed=9):
    x, ctf_p, optics, A, v, _ = _simulate(n=N, signal=1.0, noise=1.0, seed=seed)
    t0 = 1.1 * (torch.rand(N, 2, generator=torch.Generator().manual_seed(2)) - 0.5) * 3.0
    return _Loaded(x, ctf_p, optics), A, v, t0


def _refine(n_iter=8, **kw):
    clf, A, v, t0 = _data()
    lines = []
    maps, A1, t1, *_ = ab.refine_particles(clf, torch.arange(N), A.clone(), t0, [v], n_iter=n_iter, res_start=12.0,
                                           step_start=3.0, step_min=1.5, rescue_frac=0.0, subpixel=True,
                                           particle_scale=True, **kw,
                                           **dict(QUIET, log=lambda *a: lines.append(" ".join(str(x) for x in a))))
    r = ab.refine_particles
    return maps[0], A1, t1, list(r.last_history), r.last_active, lines, r.last_scale.clone()


def _cc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])


def _parts(h):
    return [x for x in h if "active" in x]


def test_probe_then_rest_while_the_half_map_fsc_rises():
    m0, A0, t0, h0, la0, _, _ = _refine(marginalize=4)
    assert la0 is None and not _parts(h0)
    m1, A1, t1, h1, la1, lines, sc1 = _refine(marginalize=4, active_set=dict(share=0.34))
    part = _parts(h1)
    assert part and h1[0]["it"] == 1 and "active" not in h1[0]
    # every partial pass is at the finest step, after a pass over every particle at that step
    first = min(h["it"] for h in part)
    assert all(h["step"] == 1.5 for h in part) and [h for h in h1 if h["it"] == first - 1][0]["step"] == 1.5
    kinds = [h["active"]["kind"] for h in part]
    assert kinds[0] == "probe" and all(k in ("probe", "rest") for k in kinds)
    assert all(a != b for a, b in zip(kinds, kinds[1:]))                 # probe, rest, probe, ...
    for h in part:                                                       # a probe: one block; a rest: the others
        want = N / 3 if h["active"]["kind"] == "probe" else 2 * N / 3
        assert abs(h["active"]["searched"] - want) <= 8
    for a, b in zip(part, part[1:]):
        if a["active"]["kind"] == "probe" and b["active"]["kind"] == "rest":
            assert a["active"]["searched"] + b["active"]["searched"] == N
    # the judge: a rest follows a probe whose gain (scaled to all particles) is above the threshold, and only then;
    # the hard refinement also ends where under 15 % of the searched particles left the grid centre, as without the
    # option
    ju = [r for r in la1 if "probe" in r or r.get("few")]
    assert len(ju) == kinds.count("probe") or (len(ju) == kinds.count("probe") + 1 and kinds[-1] == "rest")
    for r, nxt in zip(ju, kinds[1::2] + [None] * len(ju)):
        if "probe" in r:
            assert r["done"] == (r["gain"] <= 0.001)
        assert (nxt == "rest") == (not r["done"])
    assert ju[-1]["done"] or kinds[-1] == "rest"                         # ended by the judge, or by the iterations
    if ju[-1].get("few"):
        assert part[-1]["moved"] < 0.15 and any("under 15 %" in l for l in lines)
    # the reconstruction after a probe replaced that block's insertions only
    rec = [r for r in la1 if r.get("reconstruction")]
    assert rec[0]["rebuilt"] and rec[0]["inserted"] == N
    assert not rec[1]["rebuilt"] and rec[1]["inserted"] <= N / 3 + 8
    # the map and the poses stay those of the refinement that searches every particle in every pass
    assert _cc(m1, m0) > 0.97
    d = torch.rad2deg(torch.arccos((((A0.transpose(1, 2) @ A1).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    assert float(d.median()) < 1.5
    assert bool(torch.isfinite(sc1).all()) and 0.5 < float(sc1.median()) < 2.0


def test_kept_accumulators_give_the_map_of_a_full_back_projection():
    """The same passes (probe and rest, no judge) with every particle inserted at each reconstruction: the same map, to
    the accuracy of single-precision sums in another order."""
    o = dict(share=0.34, judge=False, sweeps=1)
    mk, Ak, tk, hk, lak, _, _ = _refine(marginalize=4, active_set=o)
    mf, Af, tf, hf, laf, _, _ = _refine(marginalize=4, active_set=dict(o, keep=False))
    assert not [r for r in laf if r.get("reconstruction")]
    assert [h["active"]["kind"] for h in _parts(hk)] == ["probe", "rest"] == [h["active"]["kind"] for h in _parts(hf)]
    assert [h.get("active") for h in hk] == [h.get("active") for h in hf]
    assert _cc(mk, mf) > 0.9995
    assert float((Ak - Af).abs().max()) < 1e-3 and float((tk - tf).abs().max()) < 0.05
    # a rest changes more than half of the particles: the accumulators are made anew
    rec = [r for r in lak if r.get("reconstruction")]
    assert [r["rebuilt"] for r in rec[:3]] == [True, False, True]


def test_hard_insertion_and_nothing_to_save():
    """Without marginalisation (one pose per particle); and with a soft final iteration, which follows the probes as
    without the option."""
    m0, *_ = _refine()
    m1, _, _, h1, la1, _, _ = _refine(active_set=dict(share=0.5, judge=False, sweeps=1))
    assert [h["active"]["kind"] for h in _parts(h1)] == ["probe", "rest"]
    assert _cc(m1, m0) > 0.97
    m2, _, _, h2, la2, _, _ = _refine(marginalize=4, soft_final=1, active_set=dict(share=0.34, judge=False, sweeps=1))
    assert _parts(h2) and h2[-1].get("soft_final") and "active" not in h2[-1]
    assert ab.refine_particles.last_soft is not None
    # passes to the end of the iterations (no judge): the soft final iteration still follows them
    m4, _, _, h4, la4, _, _ = _refine(n_iter=6, marginalize=4, soft_final=1, active_set=dict(share=0.34, judge=False))
    k4 = [h["active"]["kind"] for h in _parts(h4)]
    assert k4 and k4[-1] == "rest" and len(k4) % 2 == 0 and h4[-1].get("soft_final") and "active" not in h4[-1]
    # with a single pass over every particle left there is nothing to save: the run is the one without the option
    m3, _, _, h3, la3, _, _ = _refine(n_iter=4, marginalize=4, soft_final=1, active_set=dict(share=0.34))
    assert not _parts(h3) and h3[-1].get("soft_final") and not la3


def test_out_of_memory_in_a_block_pass_gives_the_set_back(monkeypatch):
    """A block's pass makes the per-particle arrays the block's until its search has ended. Out of memory in that
    search (here: before its first batch, as when the references are copied to a second GPU) redoes the iteration
    from its start without the option: with the set's indices, half sets and count again, so the run is the one whose
    error came in the same iteration's reconstruction, before any array was the block's."""
    from celeris import gpu
    real_on = ab.on_devices
    seen = dict(bp=0, at=None, n=None)

    def watch(c, n_, work, *a, **k):
        if work.__name__ in ("bp", "bpk"):
            seen["bp"] += 1
        elif work.__name__ == "estep" and n_ < N and seen["at"] is None:
            seen["at"], seen["n"] = seen["bp"], n_
        return real_on(c, n_, work, *a, **k)
    monkeypatch.setattr(ab, "on_devices", watch)
    o = dict(marginalize=4, active_set=dict(share=0.34))
    _refine(**o)
    assert seen["at"] and seen["n"] < N                   # a block's search, after reconstruction number `at`

    def fail(name, block):
        calls = dict(bp=0, done=False)

        def on(c, n_, work, *a, **k):
            if work.__name__ in ("bp", "bpk"):
                calls["bp"] += 1
            hit = (work.__name__ in name and not calls["done"] and calls["bp"] == seen["at"]
                   and (not block or n_ < N))
            if hit:
                calls["done"] = True
                raise gpu.OutOfMemoryError("CUDA out of memory (injected)")
            return real_on(c, n_, work, *a, **k)
        monkeypatch.setattr(ab, "on_devices", on)
        out = _refine(**o)
        assert calls["done"]
        return out, list(ab.refine_particles.last_memory_fallback), dict(ab.refine_particles.last_active_status)
    (m_b, A_b, t_b, h_b, *_), fb_b, st_b = fail(("bp", "bpk"), False)
    # the set's own arrays (kept aside while the block's stood in) are let go before the restore allocates them
    # again from the snapshot, not after
    import sys
    real_restore, held = ab._IterState.restore, []

    def restore(self):
        held.append(sys._getframe(1).f_locals.get("full_"))
        return real_restore(self)
    monkeypatch.setattr(ab._IterState, "restore", restore)
    (m_e, A_e, t_e, h_e, *_), fb_e, st_e = fail(("estep",), True)
    assert held == [None]
    assert len(fb_b) == len(fb_e) == 1 and fb_b[0]["iteration"] == fb_e[0]["iteration"]
    assert st_b["used"] is False and st_e["used"] is False
    assert A_e.shape == A_b.shape and [h["it"] for h in h_e] == [h["it"] for h in h_b]
    assert torch.equal(A_e, A_b) and torch.equal(t_e, t_b) and torch.equal(m_e, m_b)

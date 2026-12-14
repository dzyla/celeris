# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Annealed multi-basin marginalisation (refine_particles anneal_basins; annealmarg.py, fastsearch.basin_candidates):
the weights of two competing poses split at a high temperature and cool to one; the candidate search returns both
poses of a nearly two-fold symmetric reference and a pose 18 A from the stored shift. Runs on the CPU."""
import math
import os

import numpy as np
import torch

from celeris import abinitio as ab, annealmarg as am, fastsearch as fs
from celeris.engine import ctf_2d, freqs

from test_bounded_search import _angle, _blobs, _case

OPTS = fs.BoundedOptions(screen_res_a=20.0, level_res_a=(14.0,), keep=(16, 8), polish_keep=(4, 4), final_step_deg=1.5)


def test_schedule_and_settings():
    assert am.settings(None) is None and am.settings(0) is None
    a = am.settings(dict(iters=3, t_start=8.0, t_end=2.0))
    assert a["at"] is None and a["n"] == 3 and a["hold"]
    assert [round(x, 6) for x in a["temps"]] == [8.0, 4.0, 2.0]
    assert am.settings(1)["temps"] == [4.0]                    # one iteration: the end temperature
    a = am.settings(dict(at=(2, 4), t_start=6.0, t_end=2.0))
    assert a["at"] == (2, 4) and a["temps"] == [6.0, 2.0]
    assert am.settings(dict(iters=2, temps=(5, 3)))["temps"] == [5.0, 3.0]
    try:
        am.settings(dict(nonsense=1))
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown setting must be refused")


def test_two_basin_weights_split_then_cool_to_one():
    # two poses 3 units of the 3D score apart, a third far below, a missing fourth
    ll = torch.tensor([[10.0, 7.0, -20.0, -float("inf")]])
    hot = am.basin_weights(ll, 24.0)
    assert 0.5 < float(hot[0, 0]) < 0.6 and float(hot[0, 1]) > 0.4          # shared at a high temperature
    w8, w2 = am.basin_weights(ll, 8.0), am.basin_weights(ll, 2.0)
    assert abs(float(w8[0, 1]) - 1 / (1 + math.exp(0.75))) < 0.01            # exp(2 dl / T) with dl = 3, T = 8
    assert abs(float(w2[0, 1]) - 1 / (1 + math.exp(3.0))) < 1e-3             # T = 2: the local marginalisation's weights
    seq = [float(am.basin_weights(ll, T)[0, 0]) for T in am.schedule(6, 24.0, 0.25)]
    assert all(b >= a for a, b in zip(seq, seq[1:])) and seq[-1] == 1.0      # cools to one pose
    for w in (hot, w8, w2):
        assert abs(float(w.sum()) - 1.0) < 1e-6 and float(w[0, 3]) == 0.0
    assert float(am.basin_weights(ll, 2.0, prune=0.05)[0, 1]) == 0.0         # under the pruning threshold: left out
    assert am.basin_weights(torch.full((2, 3), -float("inf")), 2.0).tolist() == [[1.0, 0.0, 0.0]] * 2


def _two_fold_case(n=12, b=24, apix=4.0, noise=0.03, seed=3, asym=0.1):
    """Images of a map that is two-fold symmetric about z but for a weak asymmetric part: every particle has a second
    basin at its two-fold mate, a few units of score below the true pose."""
    clf, _, _, half = _case(n=n, b=b, apix=apix, noise=noise, seed=seed)
    g = torch.Generator().manual_seed(seed)
    v0 = _blobs(b, g)
    sym = v0 + torch.flip(v0, (1, 2))                       # + the copy turned by 180 deg about z (even box: roll)
    sym = v0 + torch.roll(torch.flip(v0, (1, 2)), (1, 1), (1, 2))
    vol = sym + asym * _blobs(b, g)
    refs = []
    for _ in range(2):
        v = ab.Volume(b, clf.dev)
        v.set_real(vol)
        refs.append(v.projection_layout())
    A_true = ab.euler_to_matrix(*(torch.rand(n, 3, generator=g) * torch.tensor([360., 180., 360.])).T)
    fy, fx = freqs(b, clf.dev)
    keep = torch.ones(b, b // 2 + 1, dtype=torch.bool)
    P = refs[0].project(A_true, keep).reshape(n, b, b // 2 + 1)
    c = ctf_2d(clf.ctf_p, clf.optics, fy, fx, clf.box_a)
    x = c * P + noise * float(P.abs().mean()) * torch.randn(n, b, b // 2 + 1, dtype=torch.complex64, generator=g)
    clf._fetch_align = lambda idx, d, box: x[idx].to(d)
    return clf, refs, A_true, half, x


def test_candidates_hold_both_basins_and_the_weights_cool_to_the_true_one():
    clf, refs, A_true, half, _ = _two_fold_case()
    n = len(A_true)
    C2 = ab.symmetry_ops("C2").float()[1]
    A_k, t_k, ll, cur = fs.basin_candidates(clf, torch.arange(n), torch.eye(3).expand(n, 3, 3).clone(), torch.zeros(n, 2),
                                            refs, half, 10.0, 10.0, k=4, min_deg=8.0, shift_radius_a=0.0, opts=OPTS,
                                            log=lambda *a: None)
    assert A_k.shape == (n, 4, 3, 3) and ll.shape == (n, 4)
    assert bool((ll[:, :-1] >= ll[:, 1:]).all())                                   # best first
    d_true = torch.stack([_angle(A_k[:, k], A_true) for k in range(4)], 1)
    d_mate = torch.stack([_angle(A_k[:, k], A_true @ C2) for k in range(4)], 1)
    assert float(d_true[:, 0].max()) < 4.0                                         # the best candidate: the true pose
    has_mate = d_mate.min(1).values < 4.0
    assert float(has_mate.float().mean()) >= 0.75                                  # its mate is among the others
    hot, cold = am.basin_weights(ll, 64.0), am.basin_weights(ll, 1e-5)   # (scores without a noise model: small units)
    km = d_mate.argmin(1)
    ar = torch.arange(n)
    assert float(hot[ar, km][has_mate].min()) > 0.1                                # hot: the mate shares the particle
    assert float(hot[:, 0].max()) < 0.9
    assert float(cold[:, 0].min()) > 0.99                                          # cold: one pose, the true one
    # distinct: no two candidates of a particle within 8 deg of each other
    for i in range(4):
        for j in range(i + 1, 4):
            both = torch.isfinite(ll[:, i]) & torch.isfinite(ll[:, j])
            assert float(_angle(A_k[:, i], A_k[:, j])[both].min()) > 8.0 - 1e-3
    # the current pose joins the candidates with its own score: started at the true poses, it is the best one
    A_k2, _, ll2, cur2 = fs.basin_candidates(clf, torch.arange(n), A_true.clone(), torch.zeros(n, 2), refs, half, 10.0,
                                             10.0, k=4, min_deg=8.0, shift_radius_a=0.0, opts=OPTS, log=lambda *a: None)
    assert bool(cur2[:, 0].all()) and float(_angle(A_k2[:, 0], A_true).max()) < 4.0


def test_candidates_cover_a_wide_shift_range():
    """A particle 18 A from its stored shift: bounded_search alone looks a few A around it; shift_screen finds the
    other centre and the candidates about it win."""
    clf, refs, A_true, half = _case(n=10, b=32, apix=4.0, noise=0.02, seed=11)
    n = len(A_true)
    b = 32
    fy, fx = freqs(b, clf.dev)
    t_true = torch.zeros(n, 2)
    t_true[::2] = torch.tensor([18.0, -6.0])                       # every other particle is off-centre
    x0 = clf._fetch_align(torch.arange(n), clf.dev, b)
    ph = 2 * math.pi / clf.box_a
    x = x0 * torch.exp(-1j * ph * (fx[None, None, :] * t_true[:, 0, None, None] + fy[None, :, None] * t_true[:, 1, None, None]))
    clf._fetch_align = lambda idx, d, box: x[idx].to(d)
    A0 = torch.eye(3).expand(n, 3, 3).clone()
    near, far, t_far = fs.shift_screen(clf, torch.arange(n), torch.zeros(n, 2), refs, half, res_a=24.0, step_deg=15.0,
                                       radius_a=24.0, step_a=6.0)
    assert bool((far[::2] > near[::2]).all()) and bool((near[1::2] > far[1::2]).all())
    assert float((t_far[::2] - t_true[::2]).norm(dim=1).max()) < 4.5
    A_k, t_k, ll, _ = fs.basin_candidates(clf, torch.arange(n), A0, torch.zeros(n, 2), refs, half, 10.0, 10.0, k=4,
                                          min_deg=8.0, shift_radius_a=24.0, shift_step_a=6.0, shift_res_a=24.0,
                                          shift_step_deg=15.0, far_frac=0.6, opts=OPTS, log=lambda *a: None)
    assert float((t_k[:, 0] - t_true).norm(dim=1).max()) < 1.5      # the best candidate has the true shift ...
    assert float(_angle(A_k[:, 0], A_true).max()) < 4.0             # ... and orientation


def test_refinement_inserts_every_particle_at_its_weighted_candidates(monkeypatch):
    """refine_particles(anneal_basins): at a very high temperature every particle goes into the next reconstruction at
    several poses whose weights sum to one; cold, at one pose; the annealed run's map stays the truth's."""
    from test_noise_start import QUIET, _Loaded, _simulate
    N = 80
    x, ctf_p, optics, A, v, _ = _simulate(n=N, signal=1.0, noise=1.0, seed=9)
    clf = _Loaded(x, ctf_p, optics)
    t0 = torch.zeros(N, 2)
    got = {}

    def run(**ann):
        seen = []
        old = ab.ANNEAL_HOOK
        ab.ANNEAL_HOOK = lambda it, d: seen.append((it, d["w"].clone(), d["ll"].clone(), d["T"]))
        rows = []
        ins = ab.Volume.insert

        def rec(self, x_, w_, A_, kmax, ops=None):
            rows.append(len(A_))
            return ins(self, x_, w_, A_, kmax, ops)
        monkeypatch.setattr(ab.Volume, "insert", rec)
        try:
            maps, *_ = ab.refine_particles(clf, torch.arange(N), A.clone(), t0, [v], n_iter=3, res_start=12.0,
                                           step_start=3.0, step_min=1.5, rescue_frac=0.0, subpixel=False,
                                           anneal_basins=dict(dict(k=3, shift_radius_a=0.0, min_deg=10.0, hold=False, min_decided=0.0,
                                                              min_shared=0.0), **ann), **QUIET)
        finally:
            ab.ANNEAL_HOOK = old
            monkeypatch.undo()
        return maps, seen, sum(rows), list(ab.refine_particles.last_anneal)

    m_hot, s_hot, r_hot, rec_hot = run(at=(1, 2), temps=(1e6, 1e6))
    m_cold, s_cold, r_cold, rec_cold = run(at=(1, 2), temps=(1e-6, 1e-6))
    assert [r["it"] for r in rec_hot] == [1, 2] and rec_hot[0]["T"] == 1e6 and not rec_hot[0]["hold"]
    for _, w, ll, _ in s_hot + s_cold:
        assert torch.allclose(w.sum(1), torch.ones(N), atol=1e-5)
    n_hot = (s_hot[0][1] > 0).sum(1).float()
    assert float(n_hot.mean()) > 2.0                                   # hot: nearly every candidate, equal weights
    fin = torch.isfinite(s_hot[0][2])
    assert torch.allclose(s_hot[0][1][fin], (1.0 / n_hot)[:, None].expand(-1, 3)[fin], atol=1e-3)
    assert bool(((s_cold[0][1] > 0).sum(1) == 1).all())                # cold: one pose each
    assert r_hot > r_cold + N                                          # the hot run inserted the other candidates too
    cc = lambda a, b: float(torch.corrcoef(torch.stack([a.reshape(-1), b.reshape(-1)]))[0, 1])
    assert cc(m_cold[0], v) > 0.5 and cc(m_hot[0], v) > 0.5
    m_def, _, _, rec_def = run(iters=2, from_res_a=20.0, t_end=2.0)
    assert [round(r["T"], 3) for r in rec_def] == [4.0, 2.0]
    assert cc(m_def[0], m_cold[0]) > 0.9                               # annealed: the same map on this easy case
    # hold: one search, then the kept candidates are scored again in every later iteration, to the end
    m_h, s_h, _, rec_h = run(at=(1,), hold=True, temps=(1e6,), t_end=1e6)
    assert [(r["it"], r["hold"]) for r in rec_h] == [(1, False), (2, True), (3, True)]
    assert all(r["T"] == 1e6 for r in rec_h)
    assert float((s_h[-1][1] > 0).sum(1).float().mean()) > 1.5         # still several poses in the last E-step
    assert cc(m_h[0], v) > 0.5
    # the guard: poses not decided well enough at the first search (here: any threshold above 1) - the option turns
    # itself off and the run is the run without it
    m_g, s_g, r_g, rec_g = run(iters=1, from_res_a=20.0, hold=True, min_decided=1.01)
    assert am.decided(0.125, 8) == 0.0 and am.decided(1.0, 8) == 1.0 and abs(am.decided(0.27, 8) - 0.1657) < 1e-3
    assert len(rec_g) == 1 and rec_g[0]["skipped"] and rec_g[0]["it"] == 2 and not s_g
    maps0, *_ = ab.refine_particles(clf, torch.arange(N), A.clone(), t0, [v], n_iter=3, res_start=12.0, step_start=3.0,
                                    step_min=1.5, rescue_frac=0.0, subpixel=False, **QUIET)
    assert torch.allclose(m_g[0], maps0[0], atol=1e-5 * float(maps0[0].abs().max()))


def test_kept_candidates_are_scored_again():
    """rescore_candidates: the candidates of a search scored against the references again give the search's scores
    (same objective; each may move one step), and merge_candidates keeps their order and the current pose."""
    clf, refs, A_true, half, _ = _two_fold_case()
    n = len(A_true)
    idx = torch.arange(n)
    A_k, t_k, ll, cur = fs.basin_candidates(clf, idx, A_true.clone(), torch.zeros(n, 2), refs, half, 10.0, 10.0, k=4,
                                            min_deg=8.0, shift_radius_a=0.0, opts=OPTS, log=lambda *a: None)
    A_r, t_r, ll_r = fs.rescore_candidates(clf, idx, A_k, t_k, torch.isfinite(ll), refs, half, 10.0, step_deg=1.0)
    fin = torch.isfinite(ll)
    assert bool((torch.isfinite(ll_r) == fin).all())
    assert bool((ll_r[fin] >= ll[fin] - 1e-4).all())                        # the pose itself is among the 27
    assert float((ll_r[fin] - ll[fin]).max()) < 0.05 * float(ll[fin].abs().max())
    A_m, t_m, ll_m, cur_m = fs.merge_candidates(A_r, t_r, ll_r, A_true, torch.zeros(n, 2), None, 4, 8.0, 4.0)
    assert bool(cur_m[:, 0].all()) and float(_angle(A_m[:, 0], A_true).max()) < 4.0


def test_half_set_record_notes_multi_pose_insertion():
    """A refinement whose maps were made with the option carries a note in its half-set record (status unchanged); a
    run in which the option turned itself off, or one without it, has none."""
    from celeris import validation as vl
    ran = dict(anneal=[dict(it=2, hold=False, T=4.0), dict(it=3, hold=True, T=4.0)])
    notes = vl.multi_pose_notes(ran)
    assert [(r["code"], r["status"]) for r in notes] == [("multi_pose_insertion", "note")]
    assert "one shell" in notes[0]["text"]
    assert vl.multi_pose_notes(dict(anneal=[dict(it=2, skipped=True)])) == []
    assert vl.multi_pose_notes({}) == [] and vl.multi_pose_notes(dict(anneal=None)) == []
    rec = vl.decide(dict(extra=notes)) if hasattr(vl, "decide") else None
    if rec is not None:
        assert rec["status"] != "compromised" and any(r["code"] == "multi_pose_insertion" for r in rec["reasons"])


def test_alt_delta_turns_the_kept_rows_into_the_target():
    """alt_delta: the insertions that change accumulators holding one set of rows into another - the weights' differences
    at poses both hold (none within the tolerance), minus the weight of rows no longer there, the new rows in full."""
    g = torch.Generator().manual_seed(0)
    n, K = 5, 3
    A = ab.euler_to_matrix(*(torch.rand(n * K, 3, generator=g) * torch.tensor([360., 180., 360.])).T).reshape(n, K, 3, 3)
    t = torch.randn(n, K, 2, generator=g)
    wv = torch.rand(n, K, generator=g) + 0.1
    wv[0, 2] = 0.0                                                   # an empty slot
    wd = wv * 0.9
    rows, content, m = am.alt_delta(None, A, t, wv, wd)
    assert m == n * K - 1 and all(torch.equal(a, b) for a, b in zip(rows, (A, t, wv, wd)))
    # next: particle 0's rows change order, particle 1's first weight moves a little, its second a lot, particle 2
    # loses a row and gets a new pose, particle 3 is as it was
    A2, t2, wv2, wd2 = A.clone(), t.clone(), wv.clone(), wd.clone()
    A2[0], t2[0], wv2[0], wd2[0] = A[0, [1, 0, 2]], t[0, [1, 0, 2]], wv[0, [1, 0, 2]], wd[0, [1, 0, 2]]
    wv2[1, 0] += 0.005
    wd2[1, 0] += 0.005
    wv2[1, 1] += 0.3
    wd2[1, 1] += 0.3
    A2[2, 0] = ab.euler_to_matrix(torch.tensor([10.0]), torch.tensor([20.0]), torch.tensor([30.0]))[0]
    rows2, content2, m2 = am.alt_delta(content, A2, t2, wv2, wd2, tol=0.02)
    dA, dt, dv, dd = rows2
    assert dA.shape == (n, 2 * K, 3, 3) and m2 == 3
    assert float(dd[0].abs().max()) == 0 and float(dd[3].abs().max()) == 0 and float(dd[4].abs().max()) == 0
    assert float(dd[1, 0]) == 0 and abs(float(dd[1, 1]) - 0.3) < 1e-6          # within the tolerance / the difference
    assert abs(float(dd[2, 0]) - float(wd2[2, 0])) < 1e-6                      # the new pose in full ...
    assert abs(float(dd[2, K]) + float(wd[2, 0])) < 1e-6                       # ... and the old one taken out
    assert abs(float(content2[3][1, 0]) - float(wd[1, 0])) < 1e-6              # the content keeps what was inserted
    assert abs(float(content2[3][1, 1]) - float(wd2[1, 1])) < 1e-6

    # the sums the accumulators hold: sum of w over rows at each pose equals the target's to within the tolerance
    def total(rows_list):
        out = {}
        for Ar, tr, _, wr in rows_list:
            for i in range(n):
                for k in range(Ar.shape[1]):
                    if float(wr[i, k]) != 0:
                        key = (i,) + tuple(round(float(x), 4) for x in Ar[i, k].reshape(-1)) + tuple(round(float(x), 3) for x in tr[i, k])
                        out[key] = out.get(key, 0.0) + float(wr[i, k])
        return {k_: v for k_, v in out.items() if abs(v) > 1e-9}
    have, want = total([rows, rows2]), total([(A2, t2, wv2, wd2)])
    assert set(have) == set(want) and all(abs(have[k_] - want[k_]) <= 0.02 + 1e-6 for k_ in want)


def test_alt_delta_numerator_only_change():
    """A kept row whose value weight changes while its weight stays (particle scale, posterior): the insertion kernels
    leave out rows with weight 0, so the change is made as the old row taken out and the new one inserted in full."""
    A = ab.euler_to_matrix(torch.tensor([10.0]), torch.tensor([20.0]), torch.tensor([30.0])).reshape(1, 1, 3, 3)
    t = torch.zeros(1, 1, 2)
    _, content, _ = am.alt_delta(None, A, t, torch.ones(1, 1), torch.ones(1, 1))
    for tol in (0.0, 0.02):
        rows, content2, m = am.alt_delta(content, A, t, torch.full((1, 1), 2.0), torch.ones(1, 1), tol=tol)
        dA, dt, dv, dd = rows
        assert m == 2 and float(content2[2][0, 0]) == 2.0 and float(content2[3][0, 0]) == 1.0
        assert bool((dd[dv != 0] != 0).all())                    # no row with a value weight but weight 0
        assert abs(float(dv.sum()) - 1.0) < 1e-6 and abs(float(dd.sum())) < 1e-6    # the sums: +1 value, same weight
    # within the tolerance nothing is inserted
    rows, content3, m = am.alt_delta(content, A, t, torch.full((1, 1), 1.01), torch.ones(1, 1), tol=0.02)
    assert m == 0 and float(content3[2][0, 0]) == 1.0
    # an empty target slot (weight 0) stays empty
    rows, _, m = am.alt_delta(None, A, t, torch.zeros(1, 1), torch.zeros(1, 1))
    assert m == 0


def _hold_run(_stats=False, **ann):
    from test_noise_start import QUIET, _Loaded, _simulate
    N = 80
    x, ctf_p, optics, A, v, _ = _simulate(n=N, signal=1.0, noise=1.0, seed=9)
    clf = _Loaded(x, ctf_p, optics)
    seen = []
    old = ab.ANNEAL_HOOK
    ab.ANNEAL_HOOK = lambda it, d: seen.append((it, d["w"].clone()))
    try:
        maps, *_ = ab.refine_particles(clf, torch.arange(N), A.clone(), torch.zeros(N, 2), [v], n_iter=4, res_start=12.0,
                                       step_start=3.0, step_min=1.5, rescue_frac=0.0, subpixel=False,
                                       anneal_basins=dict(dict(k=3, shift_radius_a=0.0, min_deg=10.0, hold=True, at=(1,),
                                                               temps=(1000.0,), t_end=1000.0, min_decided=0.0), **ann),
                                       iter_stats=_stats, **QUIET)
    finally:
        ab.ANNEAL_HOOK = old
    if _stats:
        return maps[0], seen, list(ab.refine_particles.last_anneal), ab.refine_particles.last_iters
    return maps[0], seen, list(ab.refine_particles.last_anneal)


def test_kept_insertions_are_reused_between_reconstructions():
    """alt_cache: the other candidates' insertions kept from one reconstruction to the next give the map of inserting
    them all every time (tolerance 0: the same sums; the default tolerance: nearly), with fewer insertions."""
    m0, s0, r0 = _hold_run(alt_cache=False)
    m1, s1, r1 = _hold_run(alt_cache=True, alt_tol=0.0)
    m2, s2, r2 = _hold_run(alt_cache=True)
    sc = float(m0.abs().max())
    assert float((s0[-1][1] > 0).sum(1).float().mean()) > 1.5            # several poses per particle to the end
    assert torch.allclose(m1, m0, atol=2e-4 * sc)
    cc = lambda a, b: float(torch.corrcoef(torch.stack([a.reshape(-1), b.reshape(-1)]))[0, 1])
    assert cc(m2, m0) > 0.999
    rows = [(r["alt_rows"], r["alt_inserted"]) for r in r2 if "alt_rows" in r]
    assert rows and rows[0][0] == rows[0][1]                             # the first time: every row
    assert sum(b for _, b in rows[1:]) < sum(a for a, _ in rows[1:])     # later: only the rows that changed


def test_decided_particles_keep_one_pose():
    """single_above: a particle whose largest weight at the search reaches the threshold keeps its best candidate alone."""
    _, s_all, r_all = _hold_run()
    _, s_one, r_one = _hold_run(single_above=1e-6)
    _, s_some, r_some = _hold_run(single_above=0.5)
    assert float((s_all[0][1] > 0).sum(1).float().mean()) > 1.5
    assert bool(((s_one[0][1] > 0).sum(1) == 1).all()) and r_one[0]["single"] == 1.0
    top = s_all[0][1].max(1).values
    n_some = (s_some[0][1] > 0).sum(1)
    assert bool((n_some[top >= 0.5] == 1).all()) and bool((n_some[top < 0.5] > 1).all())
    assert abs(r_some[0]["single"] - float((top >= 0.5).float().mean())) < 1e-3
    assert bool(((s_one[-1][1] > 0).sum(1) == 1).all())                  # ... to the end


def test_kept_candidates_scored_again_every_other_iteration():
    """rescore_every 2: the kept candidates are scored again in the first, third, ... kept iteration and keep their
    weights in between; still_stop and rescue are settings of the option (off / on by default)."""
    _, s1, r1 = _hold_run()
    _, s2, r2 = _hold_run(rescore_every=2)
    assert [(r["it"], r["hold"]) for r in r1] == [(1, False), (2, True), (3, True)]
    assert [(r["it"], r["hold"]) for r in r2] == [(1, False), (2, True)]              # the second kept iteration: as they are
    assert float((s2[-1][1] > 0).sum(1).float().mean()) > 1.5
    a = am.settings(1)
    assert a["rescue"] is False and a["still_stop"] is False and a["alt_cache"] is True and a["single_above"] == 0.0
    assert a["soft_confirm"] is True and am.search_options(a).level_children == (27, 27, 7)
    o = am.search_options(am.settings(dict(iters=1, search=dict(level_children=[27, 27, 7], topk_factor=1.5))))
    assert o.level_children == (27, 27, 7) and o.topk_factor == 1.5 and o.final_step_deg == a["final_step_deg"]


def test_the_converging_pass_can_be_the_soft_final_iteration():
    """soft_confirm: with one soft final iteration to come, the pass that shows the poses converged keeps the soft support
    and the last reconstruction is made from it - one iteration fewer, the same map."""
    from test_noise_start import _Loaded, _simulate
    N = 80
    x, ctf_p, optics, A, v, _ = _simulate(n=N, signal=1.0, noise=1.0, seed=9)
    clf = _Loaded(x, ctf_p, optics)

    def run(**ann):
        lines = []
        maps, *_ = ab.refine_particles(clf, torch.arange(N), A.clone(), torch.zeros(N, 2), [v], n_iter=10, res_start=12.0,
                                       step_start=3.0, step_min=1.5, rescue_frac=0.0, subpixel=False, soft_final=1,
                                       marginalize=4, log=lambda *a: lines.append(" ".join(str(q) for q in a)),
                                       anneal_basins=dict(dict(k=3, shift_radius_a=0.0, min_deg=10.0, hold=True, at=(1,),
                                                               temps=(1000.0,), t_end=1000.0, min_decided=0.0), **ann))
        return maps[0], list(ab.refine_particles.last_history), lines, ab.refine_particles.last_soft

    m0, h0, l0, s0 = run(soft_confirm=False)
    m1, h1, l1, s1 = run(soft_confirm=True)
    assert [bool(r.get("soft_final")) for r in h0][-2:] == [False, True]
    assert len(h1) == len(h0) - 1 and bool(h1[-1].get("soft_final")) and not any(r.get("soft_final") for r in h1[:-1])
    assert any("the pass that showed the poses converged" in l for l in l1)
    assert s0 is not None and s1 is not None and s1["w"].shape == s0["w"].shape      # both end with a soft support
    cc = float(torch.corrcoef(torch.stack([m1.reshape(-1), m0.reshape(-1)]))[0, 1])
    assert cc > 0.999


def test_accumulators_added_within_a_band():
    """Volume.add_acc(kmax): another volume's accumulators added only within kmax shells (+ one grid point); None: all."""
    b = 16
    v, o = ab.Volume(b, torch.device("cpu"), spectrum=False), ab.Volume(b, torch.device("cpu"), spectrum=False)
    v.clear()
    o.clear()
    o.acc += 1.0
    v.add_acc(o, kmax=4.0)
    G, H = v.G, v.G // 2
    a = v.acc.view(G, G, H, 3)
    r = torch.arange(G, dtype=torch.float32) - G // 2
    rr = (r[:, None, None] ** 2 + r[None, :, None] ** 2 + torch.arange(H, dtype=torch.float32)[None, None, :] ** 2).sqrt()
    inside = rr <= 4.0 * v.pad + 1.0
    assert bool((a[inside] == 1.0).all()) and bool((a[~inside] == 0.0).all()) and 0 < int(inside.sum()) < inside.numel()
    v.add_acc(o)
    assert bool((v.acc.view(G, G, H, 3)[~inside] == 1.0).all()) and bool((v.acc.view(G, G, H, 3)[inside] == 2.0).all())


def test_insertion_in_a_ring_of_shells_completes_the_band():
    """Volume.insert(kmax=(lo, hi)): the frequencies lo < |k| <= hi, so insertions at lo and then at (lo, hi) are the
    insertion at hi - while the insertion at a full band cropped to lo afterwards is not the insertion at lo (the
    trilinear gridding carries a frequency just past lo into grid points within it)."""
    b, dev = 16, torch.device("cpu")
    fy, fx = freqs(b, dev)
    x = torch.zeros(1, b, b // 2 + 1, dtype=torch.complex64)
    x[0, 1, 3] = 1.0 + 0.5j                                     # only (ky 1, kx 3): |k| = 3.16
    w = (x.abs() > 0).float()
    A = torch.eye(3)[None]
    vols = {}
    for name in ("lo", "hi", "ring", "full"):
        vols[name] = ab.Volume(b, dev, pad=2, spectrum=False)
        vols[name].clear()
    vols["lo"].insert(x, w, A, kmax=3.0)
    assert float(vols["lo"].acc.abs().sum()) == 0.0             # past the band: nothing inserted
    vols["full"].insert(x, w, A, kmax=b / 2 - 1)
    crop = ab.Volume(b, dev, pad=2, spectrum=False)
    crop.clear()
    crop.add_acc(vols["full"], kmax=3.0)
    assert float(crop.acc.abs().sum()) > 0.5                    # a crop keeps some of it
    g = torch.Generator().manual_seed(1)
    xr = torch.randn(3, b, b // 2 + 1, dtype=torch.complex64, generator=g)
    wr = torch.rand(3, b, b // 2 + 1, generator=g)
    Ar = ab.euler_to_matrix(*(torch.rand(3, 3, generator=g) * torch.tensor([360., 180., 360.])).T)
    for v in vols.values():
        v.clear()
    vols["lo"].insert(xr, wr, Ar, kmax=3.0)
    vols["lo"].insert(xr, wr, Ar, kmax=(3.0, 5.5))
    vols["hi"].insert(xr, wr, Ar, kmax=5.5)
    assert torch.allclose(vols["lo"].acc, vols["hi"].acc, atol=1e-5)
    vols["ring"].insert(xr, wr, Ar, kmax=(5.5, 5.5))             # an empty ring: nothing
    assert float(vols["ring"].acc.abs().sum()) == 0.0


def test_kept_insertions_follow_the_band_exactly():
    """alt_cache with tolerance 0 gives the map of inserting every candidate at each reconstruction (the band grows
    between the reconstructions: the kept rows get the ring of shells between the bands, not a crop)."""
    old = ab.ALT_CACHE_CPU
    ab.ALT_CACHE_CPU = True
    try:
        m0, s0, r0, i0 = _hold_run(_stats=True, alt_cache=False)
        m1, s1, r1, i1 = _hold_run(_stats=True, alt_cache=True, alt_tol=0.0)
    finally:
        ab.ALT_CACHE_CPU = old
    bands = [r["alt_band"] for r in r1 if "alt_band" in r]
    assert len(bands) >= 2 and bands[0] < bands[1]                           # kept insertions, a band that grew
    for f0, f1 in zip(i0["fsc"], i1["fsc"]):                                 # every reconstruction's FSC the same
        a_, b_ = np.nan_to_num(f0[0]), np.nan_to_num(f1[0])
        assert np.abs(a_ - b_).max() < 1e-4, np.abs(a_ - b_).max()
    assert torch.allclose(m1, m0, atol=1e-5 * float(m0.abs().max()))
    assert all(torch.allclose(a_[1], b_[1], atol=1e-5) for a_, b_ in zip(s0, s1))             # the same weights


def test_a_decided_sample_turns_the_option_off():
    """min_shared / probe: when in a sample searched first the candidates other than the best hold too little of the
    weight, the whole set is not searched and the run is the run without the option; otherwise it goes on."""
    from test_noise_start import QUIET, _Loaded, _simulate
    N = 80
    x, ctf_p, optics, A, v, _ = _simulate(n=N, signal=1.0, noise=1.0, seed=9)
    clf = _Loaded(x, ctf_p, optics)

    def run(**ann):
        lines = []
        maps, *_ = ab.refine_particles(clf, torch.arange(N), A.clone(), torch.zeros(N, 2), [v], n_iter=3, res_start=12.0,
                                       step_start=3.0, step_min=1.5, rescue_frac=0.0, subpixel=False,
                                       log=lambda *a: lines.append(" ".join(str(q) for q in a)),
                                       anneal_basins=None if ann.get("off") else dict(dict(
                                           k=3, shift_radius_a=0.0, min_deg=10.0, hold=True, at=(1,), temps=(1000.0,),
                                           t_end=1000.0, min_decided=0.0, probe=16), **ann))
        return maps[0], list(ab.refine_particles.last_anneal or []), lines

    m_off, _, _ = run(off=True)
    m_skip, r_skip, l_skip = run(min_shared=2.0)                 # (no sample can share that much)
    assert len(r_skip) == 1 and r_skip[0]["skipped"] and r_skip[0]["reason"] == "decided" and r_skip[0]["sample"] == 16
    assert 0.0 < r_skip[0]["shared"] < 1.0 and any("the option is off for this run" in l for l in l_skip)
    assert torch.allclose(m_skip, m_off, atol=1e-5 * float(m_off.abs().max()))
    m_on, r_on, l_on = run(min_shared=0.01)
    assert not r_on[0].get("skipped") and len(r_on) == 3 and any("every particle is searched" in l for l in l_on)
    m_all, r_all, l_all = run(min_shared=2.0, probe=40)          # a set under four samples: searched at once, same test
    assert len(r_all) == 1 and r_all[0]["skipped"] and r_all[0]["reason"] == "decided" and "sample" not in r_all[0]
    assert not any("sample of" in l for l in l_all)
    assert torch.allclose(m_all, m_off, atol=1e-5 * float(m_off.abs().max()))
    from celeris import validation as vl
    assert vl.multi_pose_notes(dict(anneal=r_skip)) == []



def test_a_clearly_decided_sample_turns_the_recovery_off():
    """max_decided (a Refine3D start from a map alone: jobs.map_start_anneal): the option runs only while the poses are
    not decided - a sample (or, for a set under four samples, the first search) whose median particle's best candidate
    is decided at least max_decided turns it off and the run is the run without the option."""
    from test_noise_start import _Loaded, _simulate
    N = 80
    x, ctf_p, optics, A, v, _ = _simulate(n=N, signal=1.0, noise=1.0, seed=9)
    clf = _Loaded(x, ctf_p, optics)

    def run(**ann):
        lines = []
        maps, *_ = ab.refine_particles(clf, torch.arange(N), A.clone(), torch.zeros(N, 2), [v], n_iter=3, res_start=12.0,
                                       step_start=3.0, step_min=1.5, rescue_frac=0.0, subpixel=False,
                                       log=lambda *a: lines.append(" ".join(str(q) for q in a)),
                                       anneal_basins=None if ann.get("off") else dict(dict(
                                           k=3, shift_radius_a=0.0, min_deg=10.0, hold=True, at=(1,), temps=(1000.0,),
                                           t_end=1000.0, min_decided=0.0, probe=16), **ann))
        return maps[0], list(ab.refine_particles.last_anneal or []), lines

    m_off, _, _ = run(off=True)
    for probe in (16, 40):                                       # the sample, then a set searched at once
        m_skip, r_skip, l_skip = run(max_decided=-1.0, probe=probe)     # (every median is decided at least that much)
        assert len(r_skip) == 1 and r_skip[0]["skipped"] and r_skip[0]["reason"] == "decided"
        assert ("sample" in r_skip[0]) == (probe == 16) and "decided_share" in r_skip[0]
        assert any("the poses are decided - the option is off for this run" in l for l in l_skip)
        assert any("only if the poses are not decided" in l for l in l_skip)
        assert torch.allclose(m_skip, m_off, atol=1e-5 * float(m_off.abs().max()))
    _, r_on, _ = run(max_decided=1.0)                            # (1: never off)
    assert not r_on[0].get("skipped") and len(r_on) == 3
    lines = []                  # extend_to: the option stays on -> more iterations, the annealed ones to the last but one
    ab.refine_particles(clf, torch.arange(N), A.clone(), torch.zeros(N, 2), [v], n_iter=2, res_start=12.0,
                        step_start=3.0, step_min=1.5, rescue_frac=0.0, subpixel=False,
                        log=lambda *a: lines.append(" ".join(str(q) for q in a)),
                        anneal_basins=dict(k=3, shift_radius_a=0.0, min_deg=10.0, at=(1,), min_decided=0.0, probe=16,
                                           extend_to=4))
    assert any("4 iterations instead of 2" in l for l in lines)
    assert [r["it"] for r in ab.refine_particles.last_anneal if not r.get("hold")][:3] == [1, 2, 3]
    _, r_skip, _ = run(max_decided=-1.0, extend_to=4)            # (off at its test: n_iter stays)
    assert len(r_skip) == 1 and r_skip[0]["skipped"]


def test_a_start_from_a_map_alone_shares_undecided_poses():
    """jobs.map_start_anneal: a Refine3D start from a map alone with anneal_iters 0 gets the annealed iterations
    from MAP_START_ANNEAL to the one before the last, gated by MAP_START_DECIDED; anneal_iters or a helical refinement keep their
    own; a run the option does not support (several models) turns it off without a line."""
    import dataclasses
    from celeris import jobs
    s = jobs.Refine3DSettings()
    a = jobs.map_start_anneal(s)
    assert a["at"] == tuple(range(jobs.MAP_START_ANNEAL, s.n_iter)) and a["max_decided"] == jobs.MAP_START_DECIDED
    assert a["min_decided"] == 0.0 and a["auto"] and am.settings(a)["n"] == s.n_iter - jobs.MAP_START_ANNEAL
    assert am.settings(a)["temps"][0] == jobs.MAP_START_TEMPS[0] and am.settings(a)["temps"][-1] == jobs.MAP_START_TEMPS[1]
    assert a["extend_to"] == jobs.MAP_START_N_ITER
    assert jobs.map_start_anneal(dataclasses.replace(s, n_iter=4))["at"] == (2, 3)
    assert jobs.map_start_anneal(dataclasses.replace(s, n_iter=4))["extend_to"] == 0      # (a chosen n_iter is kept)
    assert jobs.map_start_anneal(dataclasses.replace(s, n_iter=2)) is None
    assert jobs.map_start_anneal(dataclasses.replace(s, anneal_iters=2)) is None
    assert jobs.map_start_anneal(dataclasses.replace(s, particle_weights=True)) is None     # (the run it was)
    assert jobs.map_start_anneal(dataclasses.replace(s, coarse_sample=20000)) is None
    assert jobs.map_start_anneal(dataclasses.replace(s, anneal_policy=0))["at"] == a["at"]   # (not known: the current)
    assert jobs.map_start_anneal(dataclasses.replace(s, helical_rise_a=4.75, helical_twist_deg=-1.0)) is None
    from test_noise_start import _Loaded, _simulate
    N = 40
    x, ctf_p, optics, A, v, _ = _simulate(n=N, signal=1.0, noise=1.0, seed=9)
    lines = []
    ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(N), A.clone(), torch.zeros(N, 2), [v, v], n_iter=2, res_start=12.0, step_start=3.0, step_min=1.5,
                        rescue_frac=0.0, subpixel=False, anneal_basins=a,
                        log=lambda *q: lines.append(" ".join(str(w) for w in q)))
    assert not any("anneal" in l for l in lines) and ab.refine_particles.last_anneal is None

def _policy_project(tmp_path, monkeypatch):
    """A project whose Refine3D jobs are stored at settings version 2; commits "aaa..." come before the policy-2
    commit, "bbb..." hold it, anything else is not known here (jobs._commit_holds)."""
    from celeris import jobs
    from celeris.project import Project
    from celeris import jobs_refine3d  # (split: patched where used)
    for _mod in (jobs, jobs_refine3d):
        monkeypatch.setattr(_mod, "_commit_holds", lambda c, anc: {"aaa": False, "bbb": True}.get(str(c)[:3]))
    return Project(str(tmp_path / "prj"), sync_maps=False)


def _old_refine(prj, anneal_iters=1, runs=(), **extra):
    from celeris import audit
    j = prj.new_job("Refine3D", dict(anneal_iters=anneal_iters, settings_version=2, **extra))
    for commit, dirty in runs:
        audit.record(prj, "job.started", j, code=dict(commit=commit, dirty=dirty))
    return prj.job(j.id)


def test_stored_jobs_keep_their_annealing_policy(tmp_path, monkeypatch):
    """anneal_policy of a Refine3D stored at settings version 2: from the code its runs recorded (policy-2 commit:
    2, before it: 1); not known (no run, local changes, an unknown commit, runs on both sides): 0 - the job asks for a
    choice; without annealing it does not matter (2). New jobs: 2. Policy 1 is the option as first made."""
    from celeris import jobs
    from celeris.jobspec import params_of, settings_of
    R = jobs.Refine3DSettings
    prj = _policy_project(tmp_path, monkeypatch)
    assert R.VERSION >= 3 and R().anneal_policy == am.POLICY == 2
    pol = lambda j: settings_of(j, R).anneal_policy                                   # noqa: E731
    before, after = _old_refine(prj, runs=[("aaa111", False)]), _old_refine(prj, runs=[("bbb222", False)])
    assert pol(before) == 1 and pol(after) == 2
    assert pol(_old_refine(prj, runs=[("aaa111", False), ("aaa333", False)])) == 1
    for runs in ((), [("aaa111", True)], [("aaa111", None)], [("ccc999", False)], [("aaa111", False), ("bbb222", False)]):
        assert pol(_old_refine(prj, runs=runs)) == 0, runs
    assert pol(_old_refine(prj, anneal_iters=0)) == 2                              # (no annealing: no difference)
    assert pol(_old_refine(prj, runs=[("aaa111", False)], anneal_policy=2)) == 2   # an explicit one is kept
    # the run log's version line when the audit trail has no run
    logged = _old_refine(prj)
    with open(os.path.join(logged.path, f"j{logged.id:03d}_run.log"), "w", encoding="utf-8") as f:
        f.write("2026-11-17 10:00:00 Celeris 1.0, commit bbb2220000 (main), /x/celeris, Python 3.12\n")
    assert pol(logged) == 2
    # a rerun / a new job from it (spec.make stores params_of(settings_of(old))): the policy goes with it
    assert params_of(settings_of(before, R))["anneal_policy"] == 1
    # the two settings policies
    a1, a2 = am.settings(jobs.anneal_arg(settings_of(before, R))), am.settings(jobs.anneal_arg(settings_of(after, R)))
    assert a1["rescue"] is True and a1["alt_cache"] is False and a1["soft_confirm"] is False
    assert a1["min_shared"] == 0.0 and a1["search"] is None and a1["rescore_every"] == 1
    assert am.search_options(a1) == fs.BoundedOptions(final_step_deg=a1["final_step_deg"])
    assert all(a2[k] == v for k, v in am.DEFAULTS.items() if k not in ("iters", "k", "t_start", "t_end",
                                                                         "shift_radius_a", "hold", "at"))


def test_restart_in_place_keeps_the_policy_of_earlier_runs(tmp_path, monkeypatch):
    """restart_in_place (and the queue's start, _pin_settings) writes the resolved policy into the job before its run
    log goes and before the new run records other code; an unknown policy is refused before any work."""
    import pytest
    from celeris import audit, jobs, scheduler
    from celeris.jobspec import settings_of
    R = jobs.Refine3DSettings
    prj = _policy_project(tmp_path, monkeypatch)
    j = _old_refine(prj, runs=[("aaa111", False)])
    prj.set_status(j, "failed")
    j = scheduler.restart_in_place(prj, j.id, log=lambda *a: None)
    assert j.params["anneal_policy"] == 1 and j.status == "queued"
    audit.record(prj, "job.started", j, code=dict(commit="bbb222", dirty=False))   # the new run, on newer code
    assert settings_of(prj.job(j.id), R).anneal_policy == 1
    k = _old_refine(prj, runs=[("bbb222", False)])
    scheduler._pin_settings(prj, [k])
    assert prj.job(k.id).params["anneal_policy"] == 2
    u = _old_refine(prj)                                                         # never ran: not known
    scheduler._pin_settings(prj, [u])
    assert "anneal_policy" not in prj.job(u.id).params
    with pytest.raises(ValueError, match="set anneal_policy 1"):
        jobs.run_refine3d(prj, u.id, log=lambda *a: None)
    with pytest.raises(ValueError, match="set anneal_policy 1"):
        jobs.check_refine3d(settings_of(prj.job(u.id), R))


def test_an_unknown_policy_is_refused_when_the_job_is_made():
    """anneal_policy outside annealmarg.POLICIES: refused by the settings check (job creation, RefineChain) - with
    annealing off too - not after the source and the start map are prepared."""
    import pytest
    from celeris import jobs
    from celeris.jobspec import coerce
    for vals in (dict(anneal_iters=1, anneal_policy=3), dict(anneal_iters=0, anneal_policy=3),
                 dict(anneal_iters=1, anneal_policy=0)):
        s = jobs.Refine3DSettings(**coerce(jobs.Refine3DSettings, vals))
        with pytest.raises(ValueError, match="anneal_policy"):
            jobs.check_refine3d(s)
    jobs.check_refine3d(jobs.Refine3DSettings(anneal_iters=1, anneal_policy=1))

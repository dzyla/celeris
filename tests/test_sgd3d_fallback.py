# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""InitialModel from particles: the symmetry fallback (sgd3d.RandomStart.sym_fallback, InitialModel sgd_sym_fallback), its
schedule, the settings migration, and the research hooks (ViewPrior, CELERIS_ABINIT). CPU only, no particles."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import jobs, sgd3d, symalign
from celeris.jobspec import settings_of, version_of


def _clf(diameter=143.0, box_a=318.7, bmax=112):
    return SimpleNamespace(p=SimpleNamespace(diameter_a=diameter), box_a=box_a, bmax=bmax, dev="cpu")


def test_fallback_schedule_is_finer():
    """0.6 x the start and 0.7 x the end resolution of the job's schedule, the group from the first round."""
    rs = sgd3d.RandomStart(res_end=10.0)
    clf = _clf()
    assert sgd3d.schedule(143.0, 318.7 / 112, rs) == (25.0, 10.0)
    r2 = sgd3d.fallback_schedule(clf, rs)
    assert r2.res_start == pytest.approx(15.0) and r2.res_end == pytest.approx(7.0) and not r2.c1_first
    assert sgd3d.schedule(143.0, 318.7 / 112, r2) == pytest.approx((15.0, 7.0))
    # never finer than 2.4 pixels of the loaded stack (schedule's own floor)
    r3 = sgd3d.fallback_schedule(_clf(bmax=64), rs)
    assert sgd3d.schedule(143.0, 318.7 / 64, r3)[1] == pytest.approx(2.4 * 318.7 / 64)


@pytest.mark.parametrize("sym, scores, fallback, triggered, fits, kept", [
    ("C8", (0.931, 0.930), True, True, (16.8, 19.5), "fallback"),   # EMPIAR-10444: the C1 map shows no 8-fold
    ("C4", (0.625, 0.661), True, True, (9.3, 8.9), "c1_first"),     # the held-out particles prefer the first route
    ("C8", (0.931, 0.930), False, False, None, None),               # off (jobs before settings version 4)
    ("C3", (0.944, 0.782), True, False, None, None),                # EMPIAR-10097: the C1 map shows the group
    ("D2", (0.919, 0.834, 0.863, 0.835), True, False, None, None),
    ("D7", (0.571, 0.728), True, False, None, None),                # Dn never (T20S guard reads below the control)
])
def test_symmetric_start_fallback_rule(monkeypatch, sym, scores, fallback, triggered, fits, kept):
    calls, cont = [], []

    def vol(tag):
        V = ab.Volume(8, "cpu")
        V.set_real(torch.zeros(8, 8, 8))
        V.tag = tag
        return V

    def fake_best(clf, idx, s, rs, seed, log=print, group=None, split=None):
        trained = len(split[1]) if split is not None else len(idx)
        held = set(split[0].tolist()) if split is not None else set()
        calls.append((s, rs.res_start, rs.res_end, rs.c1_first, trained, frozenset(held), rs.n_starts))
        sgd3d._best_of_starts.last = dict(requested=3, executed=3, selection=True, fits=[1.0, 2.0, 3.0], stage=s)
        return vol("fallback" if s != "C1" else "c1")

    def fake_continue(clf, idx, s, rs, seed, init=None, rounds=None, tag="", log=print):
        cont.append(set(idx.tolist()))
        return vol("c1_first")

    monkeypatch.setattr(sgd3d, "_best_of_starts", fake_best)
    sgd3d._best_of_starts.last = None
    frame_scores = dict(zip(("C" + sym[1:] + " about its axis", "control: rotation",
                             "2-fold perpendicular", "2-fold perpendicular, median over directions"), scores))
    monkeypatch.setattr(symalign, "sym_frame", lambda v, apix, s, res_a=0, log=print: (
        torch.eye(3), dict(scores=frame_scores)))
    monkeypatch.setattr(symalign, "apply_frame", lambda v, A, R: (v, A))
    monkeypatch.setattr(sgd3d, "sgd_from_random", fake_continue)
    monkeypatch.setattr(sgd3d, "_heldout_fit", lambda clf, held, V, rs, views=None, sym="C1": (
        fits[0] if V.tag == "c1_first" else fits[1]))
    rs = sgd3d.RandomStart(res_end=10.0, sym_fallback=fallback, holdout=100, n_starts=3)
    lines = []
    out = sgd3d._symmetric_start(_clf(), torch.arange(1000), sym, rs, seed=0, log=lines.append)
    warning = sgd3d._best_of_starts.last.get("frame_warning")
    if sym == "C3":
        assert not warning
    else:
        assert warning and f"{sym} frame check" in warning and all(str(x) in warning for x in scores)
        assert any(warning in line for line in lines)
    assert calls[0][0] == "C1"                                # the C1 stage always runs first
    can_fall = fallback and sym[0] == "C"
    if can_fall:                     # the judging particles drawn once, before the C1 stage, and left out of it
        held = calls[0][5]
        assert len(held) == 100 and calls[0][4] == 900
    else:
        assert calls[0][4] == 1000 and not calls[0][5]
    if triggered:
        # every reconstruction of both routes without the held-out particles, the same training pool and the same
        # judging set; the second route with the group from round 1 on the finer schedule, 3 starts
        assert len(cont) == 1 and len(cont[0]) == 900 and not (cont[0] & held)
        assert len(calls) == 2 and calls[1][:4] == (sym, pytest.approx(15.0), pytest.approx(7.0), False)
        assert calls[1][4] == 900 and calls[1][5] == held and calls[1][6] == 3
        rec = sgd3d._best_of_starts.last["sym_fallback"]
        assert rec["group"] == sym and rec["n_fold"] == scores[0] and rec["kept"] == kept
        assert rec["held"] == 100 and rec["trained_on"] == 900
        assert out.tag == kept
    else:
        assert len(calls) == 1 and len(cont) == 1 and len(cont[0]) == 1000 and out.tag == "c1_first"


def test_best_of_starts_with_a_given_split_keeps_every_start(monkeypatch):
    """With the caller's (held, rest) every start trains on rest and the held particles choose; no second holdout, so
    3 starts run even when rest is smaller than 2 x holdout (the nested threshold cut them to 1 before)."""
    seen = []

    def sgd(clf, idx, s, rs, seed, tag="", log=print, **kw):
        seen.append(set(idx.tolist()))
        V = ab.Volume(8, "cpu")
        V.set_real(torch.zeros(8, 8, 8))
        return V

    monkeypatch.setattr(sgd3d, "sgd_from_random", sgd)
    monkeypatch.setattr(sgd3d, "_heldout_fit", lambda clf, held, V, rs, views=None, sym="C1": float(len(held)))
    idx = torch.arange(300)
    held, rest = idx[:100], idx[100:]
    rs = sgd3d.RandomStart(n_starts=3, holdout=2000)
    sgd3d._best_of_starts(None, idx, "C8", rs, 0, log=lambda *a: None, group="C8", split=(held, rest))
    assert len(seen) == 3 and all(s_ == set(range(100, 300)) for s_ in seen)
    assert sgd3d._best_of_starts.last["executed"] == 3 and sgd3d._best_of_starts.last["holdout"] == 100


def test_fallback_schedule_not_overridden_twice(monkeypatch):
    """CELERIS_SGD is applied once (run_particles / _symmetric_start); the fallback's schedule derived from it keeps
    0.6 / 0.7 x and is not overridden again in sgd_from_random."""
    monkeypatch.setenv("CELERIS_SGD", '{"res_end": 12.0}')
    rs = sgd3d.overrides(sgd3d.RandomStart(res_end=10.0))
    assert rs.res_end == 12.0 and rs.overridden
    r2 = sgd3d.fallback_schedule(_clf(), rs)
    assert r2.res_end == pytest.approx(8.4) and sgd3d.overrides(r2).res_end == pytest.approx(8.4)
    monkeypatch.setenv("CELERIS_SGD", '{"overridden": true}')
    with pytest.raises(ValueError):
        sgd3d.overrides(sgd3d.RandomStart())


def test_fallback_memory_budget(monkeypatch):
    """The fallback's fixed memory = FALLBACK_VOL_BYTES x box^3 + FALLBACK_SEARCH_BYTES against engine.gpu_free: fits ->
    as planned; too large -> the last resolution coarsened to the box that fits; not even the job's own end -> skipped.
    A 1,250 A box loaded at 512 px (Nyquist 7 A at the fallback's end: box 428) needs ~20.8 GB."""
    from celeris import engine, gpu
    clf = _clf(diameter=143.0, box_a=318.7, bmax=112)
    clf.dev = "cuda:0"
    monkeypatch.setattr(gpu, "is_gpu", lambda dev: True)
    rs2 = sgd3d.fallback_schedule(clf, sgd3d.RandomStart(res_end=10.0))
    b2, b1 = sgd3d._sgd_box(clf, 7.0), sgd3d._sgd_box(clf, 10.0)
    monkeypatch.setattr(engine, "gpu_free", lambda dev: int(20e9))
    got, rec = sgd3d._fallback_budget(clf, rs2, b1, 10.0)
    assert got is rs2 and rec["box"] == b2 and "skipped" not in rec and rec["need_gb"] < 3
    big = _clf(diameter=900.0, box_a=1250.0, bmax=512)
    big.dev = "cuda:0"
    rsb = sgd3d.fallback_schedule(big, sgd3d.RandomStart(res_end=10.0))
    bb2, bb1 = sgd3d._sgd_box(big, 7.0), sgd3d._sgd_box(big, 10.0)
    monkeypatch.setattr(engine, "gpu_free", lambda dev: int(12e9))
    got, rec = sgd3d._fallback_budget(big, rsb, bb1, 10.0, log=lambda *a: None)
    assert rec["need_gb"] > 18 and got is not None and 7.0 < got.res_end < 10.0 and bb1 < rec["box"] < bb2
    monkeypatch.setattr(engine, "gpu_free", lambda dev: int(3e9))
    got, rec = sgd3d._fallback_budget(big, rsb, bb1, 10.0)
    assert got is None and "skipped" in rec


def test_fallback_budget_counts_the_decayed_sums(monkeypatch):
    """Band high (RandomStart.sums) keeps a second half set's batch map and both halves' decayed sums, split_a also a
    second running map: the fallback's budget counts them (304 b^3 alone under-budgets ~512 b^3)."""
    import dataclasses
    from celeris import engine, gpu
    rs = sgd3d.RandomStart(res_end=10.0)
    hi, _, _ = sgd3d.band_settings("high", rs, apix=1.0)
    two, sums, half = sgd3d.FALLBACK_SUMS_BYTES
    assert sgd3d.fallback_vol_bytes(rs) == sgd3d.FALLBACK_VOL_BYTES
    assert sgd3d.fallback_vol_bytes(hi) == sgd3d.FALLBACK_VOL_BYTES + two + sums == 512
    assert sgd3d.fallback_vol_bytes(dataclasses.replace(hi, split_a=15.0)) == 512 + half
    clf = _clf(diameter=143.0, box_a=318.7, bmax=112)
    clf.dev = "cuda:0"
    monkeypatch.setattr(gpu, "is_gpu", lambda dev: True)
    monkeypatch.setattr(engine, "gpu_free", lambda dev: int(20e9))
    rs2 = sgd3d.fallback_schedule(clf, rs)
    b1 = sgd3d._sgd_box(clf, 10.0)
    _, plain = sgd3d._fallback_budget(clf, rs2, b1, 10.0)
    _, with_sums = sgd3d._fallback_budget(clf, dataclasses.replace(rs2, sums=0.9), b1, 10.0)
    assert with_sums["box"] == plain["box"]
    assert with_sums["need_gb"] == pytest.approx(plain["need_gb"] + (two + sums) * plain["box"] ** 3 / 1e9, abs=0.011)


def test_fallback_budget_coarsened_box_really_fits(monkeypatch):
    """The coarsened resolution's real SGD box (_sgd_box rounds up) is what is checked: box_a 1,250 A, bmax 512 - for
    every free memory from 4 to 24 GB the box the fallback will run at fits, retained maps included."""
    from celeris import engine, gpu
    big = _clf(diameter=900.0, box_a=1250.0, bmax=512)
    big.dev = "cuda:0"
    monkeypatch.setattr(gpu, "is_gpu", lambda dev: True)
    rsb = sgd3d.fallback_schedule(big, sgd3d.RandomStart(res_end=10.0))
    b1 = sgd3d._sgd_box(big, 10.0)
    for free_gb in [x / 10 for x in range(40, 241, 3)] + [18.4, 12.0]:
        monkeypatch.setattr(engine, "gpu_free", lambda dev, f=free_gb: int(f * 1e9))
        got, rec = sgd3d._fallback_budget(big, rsb, b1, 10.0, log=lambda *a: None)
        if got is None:
            continue
        b = sgd3d._sgd_box(big, sgd3d.schedule(900.0, 1250.0 / 512, got)[1])
        assert b == rec["box"]
        assert sgd3d.FALLBACK_VOL_BYTES * b ** 3 + sgd3d.FALLBACK_SEARCH_BYTES <= free_gb * 1e9, (free_gb, b)


def test_best_of_starts_keeps_only_the_best_map_with_the_fit_choice(monkeypatch):
    """With the held-out fit's choice (any group above C1, the symmetry fallback) only the best finished start stays
    alive besides the one growing; the C1 agreement still gets every start. Saved starts are host copies."""
    import gc
    import weakref
    refs, alive = [], []

    def sgd(clf, idx, s, rs, seed, tag="", log=print, **kw):
        alive.append(sum(r() is not None for r in refs))
        V = ab.Volume(8, "cpu")
        V.set_real(torch.full((8, 8, 8), float(seed)))
        refs.append(weakref.ref(V))
        return V

    fits = iter([1.0, 3.0, 2.0])
    monkeypatch.setattr(sgd3d, "sgd_from_random", sgd)
    monkeypatch.setattr(sgd3d, "_heldout_fit", lambda clf, held, V, rs, views=None, sym="C1": next(fits))
    clf = SimpleNamespace(box_a=100.0)
    idx = torch.arange(300)
    rs = sgd3d.RandomStart(n_starts=3, save_starts=True)
    gc.disable()
    try:
        V = sgd3d._best_of_starts(clf, idx, "C8", rs, 0, log=lambda *a: None, group="C8", split=(idx[:100], idx[100:]))
    finally:
        gc.enable()
    assert alive == [0, 1, 1]                 # before each start: no map, then only the best one so far
    assert float(V.real().mean()) == 101.0 and len(sgd3d._best_of_starts.maps) == 3


def test_settings_version_and_migrate():
    assert version_of(jobs.InitialModelSettings) == 5 and jobs.InitialModelSettings().sgd_sym_fallback is True
    old = settings_of(SimpleNamespace(params=dict(settings_version=3, start="particles")), jobs.InitialModelSettings)
    assert old.sgd_sym_fallback is False
    new = settings_of(SimpleNamespace(params=dict(settings_version=4)), jobs.InitialModelSettings)
    assert new.sgd_sym_fallback is True


def test_view_prior_learns_a_preferred_direction():
    """ViewPrior (off by default): poses near the pole raise the prior there and lower it at the equator; the prior
    has the group's symmetry (a pose and its C8 copy score alike)."""
    ops = ab.symmetry_ops("C8")
    vp = sgd3d.ViewPrior(ops, 1.0, rate=1.0)
    g = torch.Generator().manual_seed(0)
    n = 400
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rand(n, generator=g) * 15, torch.rand(n, generator=g) * 360)
    vp.update(A[:, None], torch.ones(n, 1))
    side = ab.euler_to_matrix(torch.zeros(4), torch.full((4,), 90.0), torch.zeros(4))
    assert float(vp(A[:20]).mean()) > 0 > float(vp(side).mean())
    assert vp.concentration() > 0.5
    assert torch.allclose(vp(A[:5]), vp(A[:5] @ ops[1]), atol=1e-5)
    assert sgd3d.RandomStart().view_prior == 0.0


def test_abinit_overrides(monkeypatch):
    prm = ab.AbinitioParams(sym="C8")
    monkeypatch.delenv("CELERIS_ABINIT", raising=False)
    assert sgd3d.abinit_overrides(prm) is prm
    monkeypatch.setenv("CELERIS_ABINIT", '{"res_start": 30.0, "global_iters": 5}')
    p2 = sgd3d.abinit_overrides(prm)
    assert p2.res_start == 30.0 and p2.global_iters == 5 and p2.sym == "C8"
    monkeypatch.setenv("CELERIS_ABINIT", '{"no_such_field": 1}')
    with pytest.raises(ValueError):
        sgd3d.abinit_overrides(prm)


@pytest.mark.parametrize("kept, sgd_res", [("fallback", 7.0), ("c1_first", 10.0)])
def test_sgd_resolution_record_is_the_kept_routes(monkeypatch, tmp_path, kept, sgd_res):
    """sgd_res_a (what the half-set record takes as the band the poses saw before the halves were split) is the finest
    SGD resolution of the map that was kept: the symmetry fallback's own schedule (0.7 x the job's last resolution)
    when its map won, the job's schedule otherwise. Always the job's (10 A beside a 7 A fallback map) would understate the
    shared band in the record when the fallback is kept."""
    clf = SimpleNamespace(p=SimpleNamespace(diameter_a=143.0), box_a=318.7, bmax=112, dev="cpu", N=500,
                          _wait_loaded=lambda n: None, ensure_polarity=lambda: None)

    def fake_start(clf_, idx, sym, rs, seed, log=print):
        sgd3d._best_of_starts.last = dict(requested=3, executed=3, selection=True, fits=[1.0, 2.0, 3.0],
                                          sym_fallback=dict(group=sym, kept=kept, res_start_a=15.0, res_end_a=7.0))
        V = ab.Volume(8, "cpu")
        V.set_real(torch.zeros(8, 8, 8))
        return V

    seen = {}
    monkeypatch.setattr(sgd3d, "_symmetric_start", fake_start)
    monkeypatch.setattr(sgd3d, "_place", lambda clf_, idx, V, rs, log=print, sym="C1": (
        torch.eye(3).repeat(len(idx), 1, 1), torch.zeros(len(idx), 2), torch.ones(len(idx))))
    monkeypatch.setattr(ab, "run", lambda clf_, result, outdir, prm, start=None, **kw: seen.update(start["record"]) or {})
    sgd3d.run_particles(clf, str(tmp_path), ab.AbinitioParams(sym="C8"), sgd3d.RandomStart(res_end=10.0, sym_fallback=True),
                        log=lambda *a: None)
    assert seen["sgd_res_a"] == pytest.approx(sgd_res)


def test_duplicates_leave_before_the_held_out_draw(monkeypatch, tmp_path):
    """The default route (no gold-standard SGD) removed duplicate picks only after the SGD, whose starts draw their
    held-out set from every particle: one pick of a duplicated pair could be held out and the other trained on. Now the
    picked-centre dedup runs first, so the SGD (its held-out draw included) never sees both of a pair."""
    clf = SimpleNamespace(p=SimpleNamespace(diameter_a=143.0), box_a=318.7, bmax=112, dev="cpu", N=400,
                          _wait_loaded=lambda n: None, ensure_polarity=lambda: None)
    seen = {}

    def fake_start(clf_, idx, sym, rs, seed, log=print):
        seen["sgd"] = idx.numpy().copy()
        V = ab.Volume(8, "cpu")
        V.set_real(torch.zeros(8, 8, 8))
        return V

    def dedup(t, fit, rows):                        # particles 2k and 2k + 1 are one pick twice: keep the even one
        return np.asarray(rows) % 2 == 0

    monkeypatch.setattr(sgd3d, "_symmetric_start", fake_start)
    monkeypatch.setattr(sgd3d, "_place", lambda clf_, idx, V, rs, log=print, sym="C1": (
        torch.eye(3).repeat(len(idx), 1, 1), torch.zeros(len(idx), 2), torch.ones(len(idx))))
    monkeypatch.setattr(ab, "run", lambda clf_, result, outdir, prm, start=None, **kw: seen.update(placed=result.idx) or {})
    rs = sgd3d.RandomStart(res_end=10.0, n_starts=3)
    assert not rs.split_a > 0                       # the default route
    sgd3d.run_particles(clf, str(tmp_path), ab.AbinitioParams(sym="C1"), rs, dedup=dedup, log=lambda *a: None)
    assert len(seen["sgd"]) == 200 and (seen["sgd"] % 2 == 0).all()
    assert (np.asarray(seen["placed"]) % 2 == 0).all()


def test_heldout_fit_respects_shift_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    rs = sgd3d.RandomStart(res_end=10.0, shift_a=48.0, max_shifts=12)
    monkeypatch.setattr(sgd3d, "_noise_model", lambda *args: None)
    seen = []

    def search(*args: object, shifts: torch.Tensor, **kwargs: object) -> tuple[None, torch.Tensor, None, None]:
        seen.append(shifts)
        return None, torch.zeros(2), None, None

    monkeypatch.setattr(ab, "global_search", search)
    sgd3d._heldout_fit(_clf(), torch.arange(2), SimpleNamespace(b=112), rs)
    assert torch.equal(seen[0], sgd3d.shift_grid(48.0, 13.0 / 2.2, 12))

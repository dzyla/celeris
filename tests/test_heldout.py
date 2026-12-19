# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""heldout.py: the free set, the held-out sectors, the power choice and its freezing, and refine_particles'
local_reg_heldout (the free particles out of the reconstructions until the choice is frozen, then back in).

    CELERIS_DEVICE=cpu pytest -q tests/test_heldout.py"""
import numpy as np
import pytest
import torch

from celeris import heldout as ho


def test_free_set_is_a_tenth_of_each_half_and_the_same_every_run():
    idx = torch.arange(5000)
    half = torch.as_tensor(np.random.default_rng(0).integers(0, 2, 5000))
    f = ho.select_free(idx, half)
    for h in (0, 1):
        n_h = int((half == h).sum())
        assert int((f & (half == h)).sum()) == round(0.1 * n_h)
    assert torch.equal(f, ho.select_free(idx, half))                    # a hash of the particle: the same set
    g = ho.select_free(torch.arange(100, 5100), half)                   # other particles: another set
    assert not torch.equal(f, g)
    small = ho.select_free(torch.arange(40), torch.arange(40) % 2)      # never more than half of a half
    assert int(small.sum()) <= 20
    capped = ho.select_free(torch.arange(100000), torch.arange(100000) % 2, n_max=1500)
    assert int((capped & (torch.arange(100000) % 2 == 0)).sum()) == 1500


def test_copies_of_one_image_are_free_together():
    img = torch.arange(1000).repeat_interleave(4)             # symmetry-expanded rows: 4 copies per image
    half = (img % 2)
    f = ho.select_free(img, half)
    per_img = f.reshape(1000, 4)
    assert bool(((per_img.all(1)) | (~per_img.any(1))).all())  # all copies or none
    assert int(per_img[:, 0].sum()) == 200                     # 100 of each half's 500 images


def test_held_out_sector_is_not_searched_and_mates_share_it():
    b = 32
    idx = torch.arange(8)
    active = torch.tensor([True, False] * 4)
    hold = ho.HoldOut(idx, active, b)
    keep = hold.keep(torch.arange(8), "cpu")                            # (8, b, b // 2 + 1)
    for r in range(8):
        held = keep[r] == 0
        if active[r]:
            share = float(held.float().mean())
            assert 0.15 < share < 0.35, share                           # one of 4 sectors
            assert bool((hold.inner(torch.tensor([r]), "cpu")[0] <= held.float()).all())   # interior inside it
        else:
            assert not bool(held.any())                                 # inactive rows keep everything
    # the kx = 0 column holds a frequency and its mate (+ky, -ky): the same sector
    sec = hold.out[int(hold.sector[0])]
    col = sec[:, 0]
    for ky in range(1, b // 2):
        assert col[ky] == col[-ky]


def test_power_choice_freezes_after_two_equal_iterations():
    c = ho.PowerChoice(powers=(1, 4, 9), stable=2)
    assert not c.record(2, (1.0, 4.0), [[0, 0, 0], [0, 0, 0]])
    assert not c.record(3, (9.0, 9.0), [[0, 0, 0], [0, 0, 0]])
    assert c.frozen is None
    assert c.record(4, (9.0, 9.0), [[0, 0, 0], [0, 0, 0]])
    assert c.frozen == (9.0, 9.0) and c.frozen_at == 4
    assert not c.record(5, (1.0, 1.0), [[0, 0, 0], [0, 0, 0]])         # frozen stays
    assert c.frozen == (9.0, 9.0)
    s = c.summary()
    assert s["frozen"] == [9.0, 9.0] and s["frozen_after_iteration"] == 4 and len(s["choices"]) == 4


@pytest.mark.parametrize("stable", [2, 100])
def test_refine_particles_chooses_then_puts_the_free_set_back(monkeypatch, stable):
    """While the choice is open no free particle is in any reconstruction and the scores are made; once it is frozen
    (stable 2: two equal choices, or before the last search) no score is made and every free particle is back in -
    always in the final reconstruction, after a search of its whole spectrum."""
    from test_refine_honesty import _run
    import test_refine_honesty as th
    calls, logs = [], []
    real = ho.free_loglik

    def counting(*a, **k):
        calls.append(k.get("sigma2", a[5] if len(a) > 5 else None))
        return real(*a, **k)
    monkeypatch.setattr(ho, "free_loglik", counting)
    orig = th.ab.refine_particles

    def logged(*a, **k):
        k["log"] = lambda *m: logs.append(" ".join(str(x) for x in m))
        return orig(*a, **k)
    monkeypatch.setattr(th.ab, "refine_particles", logged)
    n_iter = 7
    _run(1.0, b=40, n=600, n_iter=n_iter, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
         local_reg_heldout=dict(stable=stable, powers=(1.0, 9.0)))
    rp = th.ab.refine_particles                 # (refine_particles sets its records on the module attribute)
    rec, ins = rp.last_heldout, rp.last_heldout_inserted
    assert rec and rec["frozen"] is not None, rec
    fz = rec["frozen_after_iteration"]
    scored = [c for c in rec["choices"]]
    # 2 powers per half and scored iteration: each half until its own choice froze (halves freeze on their own), none after
    assert len(calls) == 2 * sum(c["iteration"] <= hv["iteration"] for c in scored for hv in rec["halves"])
    assert all(c["iteration"] <= hv["iteration"] or all(x is None for x in c["scores"][h])
               for c in scored for h, hv in enumerate(rec["halves"]))
    assert all(c["iteration"] <= fz for c in scored)
    n_free = ins[0][2]
    assert n_free > 0
    fz_first = min(hv["iteration"] for hv in rec["halves"])     # (a half's free set returns on its own choice)
    for it_, inside, _ in ins:                  # (it_: 0-based; a choice of iteration k frees from reconstruction k)
        if it_ + 1 <= fz_first:
            assert inside == 0, (it_, inside, fz_first, ins)
    assert ins[-1][1] == n_free, ins            # the final reconstruction holds every free particle
    if stable == 100:
        assert rec["frozen_why"] in ("last choice", "no evidence")
        assert fz >= n_iter - 1                 # freed before the last search, not earlier
    assert any("left out of the reconstructions" in m for m in logs)


def test_holdout_refuses_rescue_searches():
    from test_refine_honesty import _run
    with pytest.raises(ValueError, match="local searches only"):
        _run(1.0, b=40, n=200, n_iter=2, res_start=12, spread=3, rescue_at=(1,), rescue_frac=0.5, local_reg=True,
             local_reg_heldout={})


def test_no_evidence_does_not_freeze():
    c = ho.PowerChoice(powers=(1, 9), stable=2)
    assert ho.PowerChoice.best([float("nan"), float("nan")], (1, 9)) is None
    assert ho.PowerChoice.best([0.5, 0.5], (1, 9)) is None             # no difference: no evidence
    assert ho.PowerChoice.best([0.5, 0.7], (1, 9)) == 9
    assert not c.record(2, (None, 9.0), [[0, 0], [0, 1]])
    assert not c.record(3, (None, 9.0), [[0, 0], [0, 1]])
    assert c.frozen is None and c.half_frozen(0) is None               # half 1: no evidence, nothing frozen
    assert c.half_frozen(1) == 9.0                                     # half 2 chose on its own: kept
    assert c.freeze_last(4, 1.0) == (1.0, 9.0)                         # half 1 the default, half 2 its own choice
    assert c.halves[0][2] == "no evidence" and c.halves[1][2] == "stable"
    c2 = ho.PowerChoice(powers=(1, 9), stable=2)
    c2.record(2, (9.0, 1.0), [[0, 1], [1, 0]])
    st = c2.state()
    c2.record(3, (9.0, 1.0), [[0, 1], [1, 0]])
    assert c2.frozen == (9.0, 1.0)
    c2.set_state(st)                                                   # an out-of-memory retry of iteration 3
    assert c2.frozen is None and len(c2.history) == 1


def test_old_presets_and_explicit_powers_keep_their_meaning():
    from types import SimpleNamespace as NS

    import pandas as pd

    from celeris import jobpresets, subtract
    p = jobpresets.check(dict(type="LocalRefine", name="mine", values=dict(max_angle_deg=10.0), version=7))
    assert p["values"].get("local_reg") is False and p["values"].get("local_reg_choose") == "fixed"
    s = subtract.LocalRefineSettings()
    assert s.local_reg and not s.ref_denmod and subtract.local_reg_choice(s) == "heldout"
    s4 = subtract.LocalRefineSettings(local_reg_power=4.0)           # a job that names an exponent keeps it
    assert subtract.local_reg_choice(s4) == "fixed" and subtract.heldout_args(s4, None, [0, 1]) is None
    s1 = subtract.LocalRefineSettings(local_reg_power=1.0)           # ... 1 and 0 included
    assert subtract.local_reg_choice(s1) == "fixed"
    s0 = subtract.LocalRefineSettings(local_reg_power=0.0)
    assert subtract.local_reg_choice(s0) == "fixed" and subtract.power_of(s0) == 0.0
    old0 = subtract.LocalRefineSettings.migrate(dict(local_reg=True, local_reg_power=0.0), 7)
    assert old0["local_reg_power"] == 0.0 and old0["local_reg_choose"] == "fixed"   # a stored job keeps power 0
    nu = jobpresets.check(dict(type="LocalRefine", name="old", values=dict(nu=True), version=1))
    assert nu["values"].get("local_reg") is True                       # (nu = local_reg: the preset's own value)
    assert nu["values"].get("local_reg_choose") == "fixed" and nu["values"].get("local_reg_power") == 1.0
    # the free set by physical particle: rows (each a copy loaded as an image of its own) of one uid together
    src = NS(parts=pd.DataFrame(dict(celUid=[7, 7, 7, 9, 9, 9])))
    a = subtract.heldout_args(s, src, np.arange(6))
    assert list(a["groups"]) == [7, 7, 7, 9, 9, 9]
    keep = jobpresets.check([q for q in jobpresets.BUILTIN if q["type"] == "LocalRefine"
                             and q["name"] == "Keep every particle"][0])
    assert keep["values"]["local_reg"] is False                        # as it ran before: no regularisation, no free set


def test_density_modification_noise_groups_leave_the_free_set_out(monkeypatch):
    """With ref_denmod (its noise from two groups of each half's own particles, back-projected apart): no free particle
    in those groups while the choice is open."""
    from test_refine_honesty import _run
    import test_refine_honesty as th
    from celeris import reconstruct
    from celeris.denmod import reference_prior
    seen = []
    real = reconstruct.backproject

    def recording(clf, img, *a, **k):
        seen.append(set(int(i) for i in np.asarray(torch.as_tensor(img).cpu())))
        return real(clf, img, *a, **k)
    monkeypatch.setattr(reconstruct, "backproject", recording)
    _run(1.0, b=40, n=600, n_iter=5, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
         local_reg_heldout=dict(stable=100, powers=(1.0, 9.0)),
         ref_prior=reference_prior(from_a=100.0, log=lambda *a: None))
    rp = th.ab.refine_particles
    free = set(int(i) for i in np.nonzero(rp.last_free.numpy())[0])        # (_run: row i is image i)
    rec = rp.last_heldout
    assert free and rec and rec["frozen_after_iteration"] is not None
    fz = min(hv["iteration"] for hv in rec["halves"])
    n_open = sum(1 for it_, _, _ in rp.last_heldout_inserted if it_ + 1 <= fz)
    fz = min(hv["iteration"] for hv in rec["halves"])
    groups = [g for it_, g in rp.last_heldout_groups if it_ + 1 <= fz]  # the groups made in the reconstruction pass
    assert seen or groups, "ref_denmod's noise groups were never made"
    assert all(g == 0 for g in groups), rp.last_heldout_groups
    for s_ in seen[:2 * n_open]:                                          # (made apart: two halves per iteration)
        assert not (s_ & free), sorted(s_ & free)[:5]


def test_freezing_needs_consecutive_iterations():
    c = ho.PowerChoice(powers=(1, 9), stable=2)
    assert not c.record(2, (9.0, 9.0), [[0, 1], [0, 1]])
    assert not c.record(4, (9.0, 9.0), [[0, 1], [0, 1]])               # iteration 3 made no choice: not frozen
    assert c.frozen is None
    assert c.record(5, (9.0, 9.0), [[0, 1], [0, 1]])


def test_an_invalid_reference_never_wins():
    """free_loglik of a reference with a NaN is NaN (not 0), and NaN scores are no evidence."""
    from test_refine_honesty import _Loaded  # noqa: F401  (the honesty module's loaded-particle stand-in)
    import test_refine_honesty as th
    calls = []
    real = ho.free_loglik

    def poisoned(*a, **k):
        a = list(a)
        if len(calls) % 2:                                             # every other candidate: a NaN in its map
            a[6] = a[6].clone()
            a[6].view(-1)[0] = float("nan")
        calls.append(1)
        return real(*a, **k)
    import pytest as _pt
    mp = _pt.MonkeyPatch()
    mp.setattr(ho, "free_loglik", poisoned)
    try:
        th._run(1.0, b=40, n=600, n_iter=4, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
                local_reg_heldout=dict(stable=100, powers=(1.0, 9.0)))
    finally:
        mp.undo()
    rec = th.ab.refine_particles.last_heldout
    for c in rec["choices"]:
        for sc in c["scores"]:
            assert sc[1] is None                                       # the NaN map's score: no number
        assert c["power"] is None or all(p_ in (None, 1.0) for p_ in c["power"])


def test_each_half_scores_with_its_own_noise_only(monkeypatch):
    """The two halves' scores get different noise spectra, and shells a half has no residuals in are NaN (not
    scored) - never the pooled spectrum."""
    import test_refine_honesty as th
    sig = []
    real = ho.free_loglik

    def rec(*a, **k):
        sig.append(a[5].detach().cpu().clone())
        return real(*a, **k)
    monkeypatch.setattr(ho, "free_loglik", rec)
    th._run(1.0, b=40, n=600, n_iter=4, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
            local_reg_heldout=dict(stable=100, powers=(1.0, 9.0)))
    assert len(sig) >= 4
    h1, h2 = sig[0], sig[2]                                            # (half 1 power 1, half 2 power 1)
    fin = torch.isfinite(h1) & torch.isfinite(h2)
    assert fin.any() and not torch.allclose(h1[fin], h2[fin])
    assert not torch.isfinite(h1[-1])                                  # the outer shells: no residual, no number


def test_early_convergence_brings_the_free_set_back():
    """A run that would stop early with the choice open keeps searching once more with the free set back in."""
    import test_refine_honesty as th
    n_iter = 15                                 # (step_min 3: the poses converge after ~10 of them)
    th._run(1.0, b=40, n=600, n_iter=n_iter, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
            step_min=3.0, local_reg_heldout=dict(stable=100, powers=(1.0, 9.0)))
    rp = th.ab.refine_particles
    ins = rp.last_heldout_inserted
    assert len(ins) < n_iter + 1, ins                                    # it did stop early
    assert ins[-1][1] > 0.8 * ins[-1][2], ins                           # eligible again (drop_frac aside)
    assert ins[-2][1] > 0, ins                                           # and searched whole before the last map
    assert rp.last_heldout["frozen"] is not None


def test_held_out_sector_never_reaches_the_searched_coefficients():
    """engine.Classifier2D._fetch_align with keep: the alignment circle mixes neighbouring frequencies, so the held-out
    sector is zeroed before it - a change inside the sector changes no searched coefficient."""
    from types import SimpleNamespace as NS

    from celeris.engine import Classifier2D
    b = 64
    g = torch.Generator().manual_seed(0)
    X = torch.fft.rfft2(torch.randn(1, b, b, generator=g), norm="forward")
    fake = NS(p=NS(image_mask_a=-1.0, diameter_a=40.0), box_a=float(b), radius_a=20.0, align_circle=1.0,
              align_window=False, _align_masks={})
    fake._fetch = lambda idx, dev, b_, kmax=None: X.clone()
    hold = ho.HoldOut(torch.tensor([3]), torch.tensor([True]), b)
    keep = hold.keep(torch.tensor([0]), "cpu")
    sec = (keep[0] == 0) & (hold.inner(torch.tensor([0]), "cpu")[0] > 0)
    ky, kx = [int(v[0]) for v in torch.nonzero(sec, as_tuple=True)]
    a1 = Classifier2D._fetch_align(fake, None, "cpu", b, keep=keep) * keep
    X[0, ky, kx] += 10.0
    a2 = Classifier2D._fetch_align(fake, None, "cpu", b, keep=keep) * keep
    assert float((a1 - a2).abs().max()) < 1e-6
    b1 = Classifier2D._fetch_align(fake, None, "cpu", b) * keep            # (without keep the circle leaks it)
    X[0, ky, kx] -= 10.0
    b2 = Classifier2D._fetch_align(fake, None, "cpu", b) * keep
    assert float((b1 - b2).abs().max()) > 1e-4


def test_out_of_memory_in_the_choice_holds_no_graded_candidate(monkeypatch):
    """An out-of-memory error while a candidate is scored (graded alignment mask on, the harness's dynamic solvent mask):
    the retry starts with none of the choice's candidate references, their graded masks, the half's reference mask or
    the dynamic masks' inputs (the masked average and half difference) still held."""
    import gc
    import linecache
    import sys
    import weakref

    import test_refine_honesty as th
    from celeris import gpu
    held, left, alive = [], [1], []
    real_g, real_s = th.ab.graded_reference, ho.free_loglik

    def graded(*a, **k):
        r = real_g(*a, **k)
        f_ = sys._getframe(1)       # (the choice's candidates only, told by the calling line: f_locals would hold them)
        line_ = linecache.getline(f_.f_code.co_filename, f_.f_lineno)
        del f_
        if "gm_c_ = graded_reference" in line_:
            held.extend(weakref.ref(x) for x in (*r, a[1]))
        return r

    def scorer(*a, **k):
        if left[0]:
            left[0] -= 1
            raise gpu.OutOfMemoryError("CUDA out of memory (injected in the held-out scorer)")
        return real_s(*a, **k)

    real_r = gpu.release_after_oom

    def rel(*a, **k):           # (the moment the failed attempt is let go: what it held must be gone already)
        if held and not left[0] and not alive:
            gc.collect()
            alive.append(sum(w() is not None for w in held))
        return real_r(*a, **k)
    from celeris import masking
    real_m = masking.auto_mask

    def amask(*a, **k):         # (each half's own reference mask: its half-difference input, held by ref_masks_)
        if sys._getframe(1).f_code.co_name == "ref_masks_" and k.get("halves") is not None and left[0]:
            held.append(weakref.ref(k["halves"][0]))
        return real_m(*a, **k)
    monkeypatch.setattr(masking, "auto_mask", amask)
    monkeypatch.setattr(th.ab, "graded_reference", graded)
    monkeypatch.setattr(ho, "free_loglik", scorer)
    monkeypatch.setattr(gpu, "release_after_oom", rel)
    th._run(1.0, b=40, n=600, n_iter=3, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
            local_reg_opts=dict(mask_floor=0.6), local_reg_heldout=dict(stable=100, powers=(1.0, 9.0)))
    assert left[0] == 0 and held and alive == [0], (left, len(held), alive)


def test_noise_start_leaves_the_free_set_out(monkeypatch):
    """noise_start: the first spectrum is measured without the held-out particles (their held-out sectors would weight
    the first search)."""
    import test_refine_honesty as th
    seen = []
    real = th.ab.noise_spectrum

    def rec(clf, idx, half=None, *a, skip=None, **k):
        seen.append(None if skip is None else torch.as_tensor(skip).clone())
        return real(clf, idx, half, *a, skip=skip, **k)
    monkeypatch.setattr(th.ab, "noise_spectrum", rec)
    th._run(1.0, b=40, n=600, n_iter=2, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
            noise_start=True, local_reg_heldout=dict(stable=100, powers=(1.0, 9.0)))
    free = th.ab.refine_particles.last_free
    assert seen and seen[0] is not None and torch.equal(seen[0].bool().cpu(), torch.as_tensor(free).bool().cpu())


def test_each_half_starts_on_its_own_kept_particles_scale(monkeypatch):
    """The start map's scale is fitted per half on that half's kept particles (the caller - LocalRefine - fits no
    pooled scale first): no free image and nothing of the other half enters a half's first search, whatever sign a
    pooled fit would have had."""
    import test_refine_honesty as th
    from celeris import refinecore
    calls = []
    real = refinecore.scale_start

    def rec(clf, idx_, *a, **k):
        calls.append(torch.as_tensor(idx_).cpu().clone())
        return real(clf, idx_, *a, **k)
    monkeypatch.setattr(refinecore, "scale_start", rec)
    th._run(1.0, b=40, n=600, n_iter=2, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
            local_reg_heldout=dict(stable=100, powers=(1.0, 9.0)))
    rp = th.ab.refine_particles
    free = torch.as_tensor(rp.last_free).bool().cpu()
    half = torch.as_tensor(rp.last_half).long().cpu() if hasattr(rp, "last_half") else None
    assert len(calls) == 2, len(calls)
    assert rp.last_start_scales is not None and len(rp.last_start_scales) == 2
    for c in calls:                                     # (idx = arange(n): images are rows)
        assert not free[c].any()
    if half is not None:
        assert len(set(half[calls[0]].tolist())) == 1 and len(set(half[calls[1]].tolist())) == 1
        assert half[calls[0]][0] != half[calls[1]][0]


def test_every_search_reads_free_images_without_their_held_out_sector(monkeypatch):
    """A search the guard did not plan for (the view limit's global search of starting poses moved to its edge) reads
    the free images through heldout.HeldOutImages: their held-out sectors are zero there."""
    import test_refine_honesty as th
    seen = []
    real = th.ab.global_search_multi

    def g(clf, idx_, *a, **k):
        ii = torch.as_tensor(idx_).cpu()
        x = clf._fetch(ii, "cpu", 40)
        st = None
        if isinstance(clf, ho.HeldOutImages) and clf._is_open():
            r = clf._lut[ii]
            f = r >= 0
            leak = (x[f] * (1 - clf._hold.keep(r[f], "cpu", 40))).abs().max() if f.any() else torch.tensor(0.)
            st = (int(f.sum()), float(leak))
        seen.append(st)
        return real(clf, idx_, *a, **k)
    monkeypatch.setattr(th.ab, "global_search_multi", g)
    th._run(1.0, b=40, n=600, n_iter=2, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
            limit_tilt=60.0, local_reg_heldout=dict(stable=100, powers=(1.0, 9.0)))
    assert seen and all(s_ is not None for s_ in seen), seen
    assert sum(s_[0] for s_ in seen) > 0 and max(s_[1] for s_ in seen) == 0.0, seen


def test_sector_masks_agree_across_boxes():
    """A coefficient keeps its sector at any box the images are read at (cropped boxes: the working box's sectors)."""
    b, b2 = 64, 32
    hold = ho.HoldOut(torch.arange(8), torch.ones(8, dtype=torch.bool), b)
    big, small = hold.keep(torch.arange(8), "cpu"), hold.keep(torch.arange(8), "cpu", b2)
    h = b2 // 2
    crop = torch.cat((big[:, :h, :h + 1], big[:, -h:, :h + 1]), 1)          # (engine's even crop of box b to b2)
    assert torch.equal(crop, small)


def test_held_out_reads_mask_only_the_free_images_and_never_in_place():
    """heldout.HeldOutImages: masks built for the free images of a batch only, the loaded store never changed."""
    from types import SimpleNamespace as NS
    b = 32
    X = torch.randn(6, b, b // 2 + 1, dtype=torch.complex64)
    raw = NS(_fetch=lambda idx, dev, b_, kmax=None: X[torch.as_tensor(idx)[0]:torch.as_tensor(idx)[-1] + 1])  # a view
    free = torch.tensor([False, True, False, False, True, False])
    hold = ho.HoldOut(torch.arange(6), free, b)
    view = ho.HeldOutImages(raw, torch.arange(6), hold, lambda: True)
    X0 = X.clone()
    k = view._keep(torch.arange(6), b, "cpu")
    assert k[0].tolist() == [1, 4] and k[1].shape == (2, b, b // 2 + 1)
    x = view._fetch(torch.arange(6), "cpu", b)
    assert torch.equal(X, X0)                                           # the store untouched
    assert torch.equal(x[[0, 2, 3, 5]], X0[[0, 2, 3, 5]])
    assert torch.equal(x[[1, 4]], X0[[1, 4]] * hold.keep(torch.tensor([1, 4]), "cpu"))
    closed = ho.HeldOutImages(raw, torch.arange(6), hold, lambda: False)
    assert closed._fetch(torch.arange(6), "cpu", b) is not None and closed._keep(torch.arange(6), b, "cpu") is None


def test_active_sets_stay_off_with_the_held_out_choice():
    """active_set would end the run with the free set still out of the reconstructions: it stays off then."""
    import test_refine_honesty as th
    th._run(1.0, b=40, n=600, n_iter=3, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
            active_set=True, local_reg_heldout=dict(stable=100, powers=(1.0, 9.0)))
    rp = th.ab.refine_particles
    st = rp.last_active_status
    assert st is None or ("held-out power choice" in st["why_not"] and not st["used"])
    ins = rp.last_heldout_inserted
    assert ins[-1][1] > 0.8 * ins[-1][2], ins                          # the free set back in the last reconstruction


def test_int8_store_scale_moves_the_choice_no_more_than_rounding(monkeypatch):
    """The packed int8 store scales each shell by its largest value, held-out sector included, so a free image's kept
    coefficients depend on its held-out ones through that scale (as every pixel of an int8 particle stack depends on
    every coefficient through its rounding). Measured here: the held-out scores with the store as it is, against a store
    quantising the kept coefficients and the held-out sector with scales of their own (no such dependence), differ no
    more than two roundings of the same data without it (values x (1 + 1e-3 noise)) - the dependence acts as
    quantisation noise, not as information about the held-out data."""
    import test_refine_honesty as th
    from celeris.specstore import PackedSpectra
    mode = {"m": None, "free": None}
    orig = th._Loaded.__init__

    def init(self, x, ctf_p, optics, d, dev):
        orig(self, x, ctf_p, optics, d, dev)
        if mode["m"] is None:
            return
        X, dev_ = self.X.cpu(), self.X.device          # (quantised on the host, put back where the stand-in keeps it)
        N, b = X.shape[0], X.shape[-2]

        def rt(Y):
            s_ = PackedSpectra(N, b, 8, float(b), None, "host", ["cpu"])
            s_.put(torch.arange(N), Y)
            return s_.get(torch.arange(N), "cpu", b)
        if mode["m"] == "whole":
            self.X = rt(X).to(dev_)
            return
        keep = ho.HoldOut(torch.arange(N), mode["free"], b).keep(torch.arange(N), "cpu")
        if mode["m"] == "dither":
            X = X * (1 + 1e-3 * torch.randn(X.shape, generator=torch.Generator().manual_seed(123)))
        self.X = (rt(X * keep) + rt(X * (1 - keep))).to(dev_)
    monkeypatch.setattr(th._Loaded, "__init__", init)
    kw = dict(b=40, n=600, n_iter=5, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
              align_circle=1.5, local_reg_heldout=dict(stable=100, powers=(1.0, 4.0, 9.0)), seed=1)
    th._run(1.0, **kw)
    mode["free"] = torch.as_tensor(th.ab.refine_particles.last_free).bool().cpu()
    sc = {}
    for m in ("whole", "split", "dither"):
        mode["m"] = m
        th._run(1.0, **kw)
        sc[m] = [x for c in th.ab.refine_particles.last_heldout["choices"] for h in c["scores"] for x in h]
    leak = max(abs(a - c) for a, c in zip(sc["whole"], sc["split"]) if a is not None and c is not None)
    noise = max(abs(a - c) for a, c in zip(sc["dither"], sc["split"]) if a is not None and c is not None)
    assert leak <= 2 * noise, (leak, noise)


def test_out_of_memory_after_a_choice_without_evidence_keeps_its_record(monkeypatch):
    """A choice frozen without evidence (before the last search) and an out-of-memory retry of the last reconstruction:
    the summary still records the frozen powers."""
    import test_refine_honesty as th
    from celeris import gpu
    left = [1]
    real = th.ab.Volume.solve

    def solve(self, *a, **k):       # (every device's reconstructions end in solve)
        rec_ = th.ab.refine_particles.last_heldout
        if left[0] and rec_ and rec_.get("frozen") is not None:
            left[0] -= 1
            raise gpu.OutOfMemoryError("CUDA out of memory (injected in the last reconstruction)")
        return real(self, *a, **k)
    monkeypatch.setattr(th.ab.Volume, "solve", solve)
    th._run(1.0, b=40, n=600, n_iter=2, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
            local_reg_heldout=dict(stable=100, powers=(1.0, 9.0)))
    rec = th.ab.refine_particles.last_heldout
    assert left[0] == 0
    assert rec is not None and rec["frozen"] == [1.0, 1.0] and rec["frozen_why"] == "no evidence", rec


def test_coarse_sampling_stays_off_with_the_held_out_choice(monkeypatch):
    """coarse_sample puts the rows in another order: it stays off while the exponent is chosen, so every row of a
    physical particle is free or kept together."""
    import test_refine_honesty as th
    msgs = []
    real = th.ab.refine_particles

    def logged(*a, **k):
        k["log"] = msgs.append
        return real(*a, **k)
    monkeypatch.setattr(th.ab, "refine_particles", logged)
    n = 600
    groups = np.arange(n) // 2                              # (two rows per physical particle, as symmetry copies)
    th._run(1.0, b=40, n=n, n_iter=3, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
            coarse_sample=150, coarse_until=3, half=torch.as_tensor(groups % 2),     # (a particle's rows: one half)
            local_reg_heldout=dict(stable=100, powers=(1.0, 9.0), groups=groups))
    assert any("coarse_sample not used: held-out power choice" in str(m) for m in msgs), msgs[:5]
    free = np.asarray(torch.as_tensor(th.ab.refine_particles.last_free).cpu())
    assert free.any()
    for g in np.unique(groups[free]):
        assert free[groups == g].all()


def _scripted_run(monkeypatch, scores, n_iter=8, **kw):
    """One held-out refinement whose scores are scripted per half (scores[h](k): the score of candidate k = 0 / 1 of
    half h), so that what a half's choice does to the OTHER half can be read off: -> (summary, per-half insertions)."""
    import test_refine_honesty as th
    n = 600
    half = torch.randperm(n, generator=torch.Generator().manual_seed(1)) % 2       # (refine_particles' own default split)
    seen = {0: 0, 1: 0}

    def scripted(*a, **k):
        rows = a[14] if len(a) > 14 else k["rows"]
        h = int(half[int(torch.as_tensor(rows)[0])])
        sc = scores[h](seen[h] % 2)
        seen[h] += 1
        return sc
    monkeypatch.setattr(ho, "free_loglik", scripted)
    th._run(1.0, b=40, n=n, n_iter=n_iter, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
            local_reg_heldout=dict(stable=2, powers=(1.0, 9.0)), **kw)
    rp = th.ab.refine_particles
    return rp.last_heldout, list(rp.last_heldout_inserted_halves)


def test_halves_free_their_particles_on_their_own_choice_only(monkeypatch):
    """Half 1's free particles return on half 1's own frozen choice: whatever half 2 chooses (a clear choice that
    freezes at once, or no evidence until the last search), half 1's choices, the iteration it freezes and the free
    rows in each of its reconstructions are the same - and half 2's own timeline follows its own choice."""
    clear = lambda k: [0.0, 1.0][k]                      # noqa: E731  (power 9 always wins)
    none = lambda k: 0.0                                 # noqa: E731  (no two scores differ: no evidence)
    a_rec, a_ins = _scripted_run(monkeypatch, {0: clear, 1: clear})
    b_rec, b_ins = _scripted_run(monkeypatch, {0: clear, 1: none})
    c_rec, c_ins = _scripted_run(monkeypatch, {0: none, 1: clear})
    ha, hb, hc = a_rec["halves"], b_rec["halves"], c_rec["halves"]
    assert ha[0]["why"] == "stable" and ha[1]["why"] == "stable"
    assert hb[0] == ha[0], (ha, hb)                       # half 1: the same freeze (power, iteration, why)
    assert hb[1]["why"] != "stable" and hb[1]["iteration"] > ha[1]["iteration"]      # half 2 only at the last search
    assert hc[1] == ha[1], (ha, hc)                       # ... and the other way round
    assert hc[0]["why"] != "stable" and hc[0]["iteration"] > ha[0]["iteration"]
    col = lambda ins, h: [(it_, n_[h], f_[h]) for it_, n_, f_ in ins]           # noqa: E731
    assert col(a_ins, 0) == col(b_ins, 0)                 # half 1's reconstructions hold the same free rows
    assert col(a_ins, 1) == col(c_ins, 1)
    assert col(a_ins, 1) != col(b_ins, 1) and col(a_ins, 0) != col(c_ins, 0)
    for ins, rec in ((a_ins, a_rec), (b_ins, b_rec)):     # a half's free rows are out exactly until its own choice
        for h in (0, 1):
            for it_, n_, f_ in ins:
                assert (n_[h] == 0) == (it_ + 1 <= rec["halves"][h]["iteration"]), (h, it_, n_, rec["halves"][h])
            assert ins[-1][1][h] > 0                       # the final reconstruction holds them


def test_a_held_out_run_is_deterministic():
    """The same run twice: the same choices, the same freezing and the same free rows in every reconstruction."""
    import test_refine_honesty as th
    out = []
    for _ in range(2):
        r = th._run(1.0, b=40, n=600, n_iter=6, res_start=12, spread=3, rescue_at=(), rescue_frac=0., local_reg=True,
                    local_reg_heldout=dict(stable=2, powers=(1.0, 9.0)))
        rp = th.ab.refine_particles
        rec = rp.last_heldout
        out.append((r, [(c["iteration"], c["power"]) for c in rec["choices"]], rec["halves"],
                    list(rp.last_heldout_inserted_halves)))
    assert out[0][1:] == out[1][1:]
    from celeris import gpu
    tol = 1e-6 if str(gpu.default()) == "cpu" else 0.03       # (a GPU's atomic additions: float noise in the maps)
    for k in ("reported", "true", "pose"):
        assert out[0][0][k] == pytest.approx(out[1][0][k], rel=tol, abs=tol)


def test_a_released_half_is_read_without_masks():
    """Once a half's free particles are released (HoldOut.set_active) its images take no sector mask - no mask is made,
    and the other half's free images keep theirs."""
    from types import SimpleNamespace as NS
    b = 32
    hold = ho.HoldOut(torch.arange(8), torch.ones(8, dtype=torch.bool), b)
    imgs = ho.HeldOutImages(NS(), torch.arange(8), hold, lambda: True)
    assert imgs._keep(torch.arange(8), b, "cpu")[0].tolist() == list(range(8))
    act = torch.ones(8, dtype=torch.bool)
    act[::2] = False                                   # half 1 (even rows) released
    hold.set_active(act)
    sel, keep = imgs._keep(torch.arange(8), b, "cpu")
    assert sel.tolist() == [1, 3, 5, 7] and keep.shape[0] == 4
    hold.set_active(torch.zeros(8, dtype=torch.bool))
    assert imgs._keep(torch.arange(8), b, "cpu") is None

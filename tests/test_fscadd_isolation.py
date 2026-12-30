# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The within-half ref_denmod estimator (refdenmod.py) and its callers: each half refined from its own particles only
(a run with half 2's images changed leaves half 1 unchanged; planted leaks are caught), what the callers hand it
(LocalRefine's level window, Refine3D's dynamic mask, each half's own particles and particle scales in its noise
groups), HeteroRefine's record, the HIV number on every page and the pure-noise honesty case. (The transitive check that
no paired function is reachable lives in tests/test_refdenmod.py.)

    CELERIS_DEVICE=cpu pytest -q tests/test_fscadd_isolation.py
"""
import inspect
import os
import re
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from celeris import abinitio as ab          # noqa: E402
from celeris import denmod                  # noqa: E402
from celeris import gpu                     # noqa: E402
from celeris import refdenmod as rdm        # noqa: E402

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from test_refinex import BOX, N, setup      # noqa: E402,F401  (the refinex fixture: 800 particles, box 48)
from test_subtract import sim               # noqa: E402,F401  (test_subtract's LocalRefine project, box 64)


def _recording_hook():
    """reference_prior with every application's context recorded (what refine_particles hands the one-half estimator)."""
    hook = denmod.reference_prior(from_a=100.0, log=lambda *a: None)
    seen = []
    inner = hook.apply

    def apply(maps, it, ctx):
        seen.append({k: (tuple(v.shape) if torch.is_tensor(v) else (None if v is None else type(v).__name__))
                     for k, v in ctx.items()})
        return inner(maps, it, ctx)
    hook.apply = apply
    return hook, seen


def _focus(b):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    return (((x - 4.0) ** 2 + y ** 2 + z ** 2).sqrt() < 0.3 * b).float().to(gpu.default())


def _run(setup, n_iter=2, **kw):
    clf, A0, vol = setup
    return ab.refine_particles(clf, torch.arange(N), A0, torch.zeros(N, 2), [vol], n_iter=n_iter, res_start=20.0,
                               half=torch.arange(N) % 2, pad=2, log=lambda *a: None, **kw)


def _windows(hook):
    return [h.get("noise_level_window") for r in hook.history for h in r["halves"] if h.get("applied")]


# ------------------------------------------------------------------------------------------ LocalRefine's level window
def test_static_focus_mask_level_is_read_in_the_focus_region(setup):
    """LocalRefine's default mask "static" calls refine_particles with solvent_mask=<the focus mask>,
    solvent_within=None and ref_level_window=<the focus mask> (subtract.py run_local_refine): the global noise level is
    read in the focus. A Refine3D with a user mask (fixed_mask, no level window) keeps the particle sphere."""
    hook, seen = _recording_hook()
    f = _focus(setup[0].bmax)
    _run(setup, ref_prior=hook, solvent_mask=f, solvent_within=None, ref_level_window=f)
    assert seen and all(c.get("fixed_mask") == (setup[0].bmax,) * 3 and c.get("within") is None for c in seen), seen
    w = _windows(hook)
    assert w and all(x == "focus" for x in w), w
    hook2, _ = _recording_hook()
    _run(setup, ref_prior=hook2, solvent_mask=f, solvent_within=None)          # a user mask, no level window
    w2 = _windows(hook2)
    assert w2 and all(x == "sphere" for x in w2), w2


def test_dynamic_focus_mask_level_is_read_in_the_focus_region(setup):
    """mask "dynamic" (solvent_mask auto + solvent_within = the focus): within is the focus and the level is read
    there - the only route on which the documented focus level runs."""
    hook, seen = _recording_hook()
    _run(setup, ref_prior=hook, solvent_mask="auto", solvent_within=_focus(setup[0].bmax))
    assert seen and all(c.get("within") == (setup[0].bmax,) * 3 and c.get("fixed_mask") is None for c in seen), seen
    w = _windows(hook)
    assert w and all(x == "focus" for x in w), w


def test_local_refine_job_static_reads_the_focus(sim):
    """At the job level: a LocalRefine with the defaults (mask static) and ref_denmod on reads its
    noise level in the focus mask for every applied half."""
    from celeris.subtract import LocalRefineSettings, local_refine_job, run_local_refine
    prj = sim["prj"]
    lj = local_refine_job(prj, sim["ex"], sim["cons"], sim["mask"], None,
                          LocalRefineSettings(n_iter=3, drop_frac=0.0, max_angle_deg=30.0, subtract=True,
                                              prior_angle_deg=10.0, prior_shift_a=3.3, ref_denmod=True,
                                              ref_denmod_from_a=30.0), label="static_focus")
    summ = run_local_refine(prj, lj, log=lambda *a: None)
    w = [h.get("noise_level_window") for r in summ["ref_denmod"] for h in r["halves"] if h.get("applied")]
    assert w and all(x == "focus" for x in w), w


# ------------------------------------------------------------------------------------------ the boundary (expected pass)
def test_refine3d_dynamic_mask_never_reaches_the_one_half_estimator(setup):
    """Refine3D's default (solvent_mask auto: a mask made from both halves' average and half difference): the hook's
    context holds no fixed_mask and no within; only the images' FSC (weighting) and the hook's own global level cross."""
    hook, seen = _recording_hook()
    _run(setup, ref_prior=hook, solvent_mask="auto")
    assert seen
    for c in seen:
        assert c.get("fixed_mask") is None and c.get("within") is None, c
        assert "halves" not in c, c


def _spy_rows(monkeypatch):
    real = ab._noise_rows
    seen = []

    def spy(sel, hh, gk, h, g):
        r = real(sel, hh, gk, h, g)
        if r.any():
            seen.append((h, g, hh[r].unique().tolist(), gk[r].unique().tolist()))
        return r
    monkeypatch.setattr(ab, "_noise_rows", spy)
    return seen


@pytest.mark.parametrize("mode", ["pass", "separate"])
def test_each_halfs_noise_groups_hold_its_own_particles_only(setup, monkeypatch, mode):
    """refine_particles' noise groups (the callback the hook calls for a half's noise sample): each group Volume
    receives rows of ONE half set and one refdenmod.group_of group only - made beside the half maps (pass) or by a
    back-projection of the groups alone when the noise is asked for (separate)."""
    monkeypatch.setenv("CELERIS_REFDENMOD_NOISE_PASS", mode)
    seen = _spy_rows(monkeypatch)
    hook, _ = _recording_hook()
    _run(setup, ref_prior=hook, solvent_mask="auto", n_iter=3)
    paths = ab.refine_particles.last_noise_paths
    assert set(paths) == {"separate"} if mode == "separate" else "in-pass" in paths, paths
    assert seen and all(hu == [h] and gu == [g] for h, g, hu, gu in seen)
    assert {h for h, _, _, _ in seen} == {0, 1}


def test_noise_groups_in_the_half_maps_pass_give_the_separate_pass_numbers(setup, monkeypatch):
    """The noise samples are the same (to float rounding: the half map is then the sum of its two groups) and the maps
    within 1 % whether the groups are inserted in the half maps' pass (default) or back-projected alone when the noise
    is asked for (CELERIS_REFDENMOD_NOISE_PASS=separate): one operator."""
    def run(mode):
        monkeypatch.setenv("CELERIS_REFDENMOD_NOISE_PASS", mode)
        hook = denmod.reference_prior(from_a=100.0, log=lambda *a: None)
        inner, zs = hook.apply, []

        def apply(maps, it, ctx):
            nz = ctx["noise"]

            def noise(h):
                z = nz(h)
                zs.append(z.detach().cpu().clone())
                return z
            return inner(maps, it, dict(ctx, noise=noise))
        hook.apply = apply
        out = _run(setup, ref_prior=hook, solvent_mask="auto", n_iter=3)
        return zs, out[0].cpu(), list(ab.refine_particles.last_noise_paths)
    za, ma, pa = run("pass")
    zb, mb, pb = run("separate")
    assert "in-pass" in pa and set(pb) == {"separate"}, (pa, pb)
    assert len(za) == len(zb) > 0
    for a, b in zip(za, zb):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max())), float((a - b).abs().max())
    # (the maps: the half map as the sum of its groups rounds differently, and a pose decided by a rounding error
    # differs after three iterations - within 1 % of the map's peak)
    assert float((ma - mb).abs().max()) < 1e-2 * float(mb.abs().max()), float((ma - mb).abs().max())


def test_noise_groups_take_their_own_particle_scales(setup, monkeypatch):
    """With particle scales the noise groups are inserted with the scales shrunk to 1 by their reliability
    (abinitio.NOISE_GROUP_SCALES: the scales are fitted per image against the half's own reference, and on pure noise a
    sample weighted by them read finer than the data allow), in the half maps' pass beside the half map or in a pass of
    their own: the same samples either way."""
    def run(mode):
        monkeypatch.setenv("CELERIS_REFDENMOD_NOISE_PASS", mode)
        hook = denmod.reference_prior(from_a=100.0, log=lambda *a: None)
        inner, zs, dens = hook.apply, [], []
        cg = rdm.combine_groups

        def cg_(q1, q2, seed=0):
            for q in (q1, q2):
                q._acc()
                q._finish()
            dens.append((q1.den + q2.den).clone())
            return cg(q1, q2, seed)
        monkeypatch.setattr(rdm, "combine_groups", cg_)

        def apply(maps, it, ctx):
            nz = ctx["noise"]

            def noise(h):
                z = nz(h)
                zs.append(z.detach().cpu().clone())
                return z
            return inner(maps, it, dict(ctx, noise=noise))
        hook.apply = apply
        out = _run(setup, ref_prior=hook, solvent_mask="auto", n_iter=5, particle_scale=True)   # (k > 0 from it 3)
        monkeypatch.setattr(rdm, "combine_groups", cg)
        return zs, dens, list(ab.refine_particles.last_noise_paths), ab.refine_particles.last_scale
    seen = []
    real_gs = ab._group_scales

    def gs(ps, k):
        out = real_gs(ps, k)
        seen.append((ps.detach().cpu().clone(), out.detach().cpu().clone()))
        return out
    monkeypatch.setattr(ab, "_group_scales", gs)
    za, da, pa, sc = run("pass")
    zb, db, pb, _ = run("separate")
    # (shrunk: neither the half's scales nor all 1 once the scales are fitted)
    shrunk_ = [(p_, o_) for p_, o_ in seen if not torch.equal(p_, torch.ones_like(p_))]
    assert shrunk_ and any(not torch.equal(o_, p_) and not torch.equal(o_, torch.ones_like(o_)) for p_, o_ in shrunk_)
    assert "in-pass" in pa and set(pb) == {"separate"}, (pa, pb)
    assert len(za) == len(zb) > 0
    for a, b in zip(za, zb):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5 * float(b.abs().max())), float((a - b).abs().max())
    assert float(sc.std()) > 1e-3, sc              # (the particles carried scales)


def test_scale_reliability_is_each_halfs_own_empirical_bayes():
    """abinitio.scale_reliability: scales that are only estimate noise get k ~ 0, a real spread k ~ v_s / (v_s + v_e);
    each half set's k comes from its own particles only (half 2's spread changed, half 1's k bit-identical); invalid or
    too few estimates give k = 0, never NaN or a stale value."""
    g = torch.Generator().manual_seed(3)
    n = 4000
    half = torch.arange(n) % 2
    pw = torch.full((n,), 50.0)                                   # v_e = 1 / (2 * 50) = 0.01 at med 1
    noise = 1.0 + torch.randn(n, generator=g) * 0.1               # spread all estimate
    k0 = ab.scale_reliability(noise, noise, pw, 1.0, half)
    assert float(k0.max()) < 0.15, float(k0.max())
    real = 1.0 + torch.randn(n, generator=g) * 0.3                # true spread 0.09 + estimate 0.01
    k1 = ab.scale_reliability(real, real, pw, 1.0, half)
    assert abs(float(k1.mean()) - 0.09 / 0.10) < 0.05, float(k1.mean())
    other = real.clone()
    other[half == 1] = 1.0 + torch.randn(int((half == 1).sum()), generator=g) * 2.0
    k2 = ab.scale_reliability(other, other, pw, 1.0, half)
    assert torch.equal(k1[half == 0], k2[half == 0])              # (half 1 never sees half 2's scales)
    assert not torch.equal(k1[half == 1], k2[half == 1])
    bad = real.clone()
    bad_raw = real.clone()
    bad_raw[:10] = float("nan")
    pw_b = pw.clone()
    pw_b[10:20] = 0.0
    pw_b[20:30] = float("inf")
    kb = ab.scale_reliability(bad, bad_raw, pw_b, 1.0, half)
    assert torch.isfinite(kb).all() and float(kb[:20].abs().max()) == 0.0
    assert float(kb[20:30].abs().max()) == 0.0                    # (infinite precision: not a valid estimate)
    one = torch.zeros(n)
    one[0] = 1.0
    assert float(ab.scale_reliability(real, real, pw * one, 1.0, half).abs().max()) == 0.0    # (< 2 valid per half)
    assert float(ab.scale_reliability(real, real, pw, float("nan"), half).abs().max()) == 0.0
    flat = torch.ones(n)
    assert float(ab.scale_reliability(flat, flat, pw, 1.0, half).abs().max()) == 0.0


def test_half_medians_count_only_fitted_estimates():
    """A half's scale median is taken over its fitted estimates only (finite, with a precision): unfitted rows (scale
    1e-6 placeholders, precision 0) do not move it."""
    a = torch.tensor([0.5, 1.0, 1.5, 1e-6, 1e-6, 1e-6, 1e-6, 2.0, 2.0])
    pw = torch.tensor([50.0, 50.0, 50.0, 0.0, 0.0, 0.0, 0.0, 50.0, 50.0])
    half = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1])
    m = ab.half_medians(a, half, torch.isfinite(a) & (pw > 0))
    assert torch.allclose(m, torch.tensor([1.0, 2.0]))
    assert float(ab.half_medians(a, half)[0]) < 1e-3                 # (every row counted: the placeholders win)


def test_a_half_without_fitted_scales_takes_a_unit_median():
    """A half with particles but no valid estimate gets median 1 - never the other half's: changing half 2's scales
    leaves half 1's median (and so its normalised scales) bit-identical."""
    half = torch.tensor([0, 0, 0, 1, 1, 1])
    pw = torch.tensor([0.0, 0.0, 0.0, 50.0, 50.0, 50.0])
    for two in (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([2.0, 4.0, 6.0])):
        a = torch.cat([torch.tensor([0.7, 1.0, 1.3]), two])
        m = ab.half_medians(a, half, pw > 0)
        assert torch.equal(m[0], torch.tensor(1.0)) and float(m[1]) == float(two[1])


def test_a_bad_override_is_harmless_without_noise_groups(setup, monkeypatch):
    """CELERIS_NOISE_GROUP_SCALES is read only where noise groups are made: a refinement without ref_denmod runs."""
    monkeypatch.setenv("CELERIS_NOISE_GROUP_SCALES", "nonsense")
    _run(setup, n_iter=2, particle_scale=True)


def test_group_scale_modes(monkeypatch):
    """NOISE_GROUP_SCALES: shrunk (default) k (a - 1) + 1, unit 1, raw a; an unknown override is refused."""
    ps = torch.tensor([0.5, 2.0])
    k = torch.tensor([0.5, 0.0])
    monkeypatch.delenv("CELERIS_NOISE_GROUP_SCALES", raising=False)
    assert torch.allclose(ab._group_scales(ps, k), torch.tensor([0.75, 1.0]))
    for mode, want in (("unit", [1.0, 1.0]), ("raw", [0.5, 2.0]), (" Shrunk ", [0.75, 1.0])):
        monkeypatch.setenv("CELERIS_NOISE_GROUP_SCALES", mode)
        assert torch.allclose(ab._group_scales(ps, k), torch.tensor(want)), mode
    monkeypatch.setenv("CELERIS_NOISE_GROUP_SCALES", "shrunkk")
    with pytest.raises(ValueError):
        ab._group_scales(ps, k)


def test_noise_groups_without_room_leave_the_half_with_its_outside_noise(setup, monkeypatch):
    """No room for the four noise-group accumulators (abinitio._noise_groups_room): the half maps are made as they are
    without ref_denmod, no noise sample is made, and each half is modified with its noise from outside the particle
    (the record says why)."""
    monkeypatch.setattr(ab, "_noise_groups_room", lambda d, need: False)
    hook, _ = _recording_hook()
    _run(setup, ref_prior=hook, solvent_mask="auto", n_iter=3)
    assert "in-pass" not in ab.refine_particles.last_noise_paths
    halves = [h for r in hook.history for h in r["halves"]]
    assert halves and all("not made" in (h.get("noise_sample") or "") for h in halves if h.get("applied")), halves


def test_out_of_memory_in_the_groups_scatter_is_the_plain_pass_again(setup, monkeypatch):
    """An out-of-memory error after part of the noise groups' insertion (the four group accumulators beside the half
    maps): the same back-projection again without them, the groups by a pass of their own when the references are
    made - the padding unchanged, and the numbers those of CELERIS_REFDENMOD_NOISE_PASS=separate."""
    import sys as sys_
    real = ab._noise_rows
    hits = {"n": 0}

    def rows(sel, hh, gk, h, g):            # (where a batch's rows go into the groups: every insertion path passes here)
        f = sys_._getframe(1)
        while f is not None and f.f_code.co_name != "backproject_once":
            f = f.f_back
        if f is not None and not f.f_locals.get("groups_only"):
            key = id(f)                         # (this pass: fail after a first insertion into a group)
            hits[key] = hits.get(key, 0) + 1
            if hits[key] > 1:
                hits["n"] += 1
                raise gpu.OutOfMemoryError("test: out of memory in the groups' scatter")
        return real(sel, hh, gk, h, g)

    def run(mode, oom):
        monkeypatch.setenv("CELERIS_REFDENMOD_NOISE_PASS", mode)
        if oom:
            monkeypatch.setattr(ab, "_noise_rows", rows)
        hook = denmod.reference_prior(from_a=100.0, log=lambda *a: None)
        out = _run(setup, ref_prior=hook, solvent_mask="auto", n_iter=3)
        monkeypatch.setattr(ab, "_noise_rows", real)
        return out[0].cpu(), list(ab.refine_particles.last_noise_paths), ab.refine_particles.last_pad, hook.history
    ma, pa, pad_a, ha = run("pass", True)
    mb, pb, pad_b, hb = run("separate", False)
    assert hits["n"] > 0 and set(pa) == {"separate"}, (hits, pa)
    assert pad_a == pad_b, (pad_a, pad_b)
    assert all(h["applied"] for r in ha for h in r["halves"]), ha
    if gpu.is_gpu(gpu.default()):       # (the GPU's scatter adds are not deterministic: the same to their rounding)
        assert float((ma - mb).abs().max()) < 1e-2 * float(mb.abs().max())
    else:
        assert torch.equal(ma, mb), float((ma - mb).abs().max())


def test_noise_groups_repeat_the_active_sets_kept_operator(setup, monkeypatch):
    """Active sets keep the half maps' accumulators between reconstructions (every particle inserted to Nyquist, the
    band cropped after): the noise groups' own pass does the same, so each half's two groups add up to its accumulators
    (to float rounding) in every iteration, kept ones included - not an insertion at the band (which differs where the
    trilinear gridding carries frequencies across the band's edge)."""
    monkeypatch.setenv("CELERIS_REFDENMOD_NOISE_PASS", "separate")     # (every noise sample after its half's solve)
    halves, diffs, logs = [], [], []
    rs = ab._regularise_solve

    def rs_(v, *a, **k):
        if v.acc is not None and getattr(v, "nch", 3) == 3:
            v._acc()
            v._finish()
            halves.append(v.acc[:, :3].clone())
        return rs(v, *a, **k)
    cg = rdm.combine_groups

    def cg_(q1, q2, seed=0):
        for q in (q1, q2):
            q._acc()
            q._finish()
        hv = halves[-2 + len(diffs) % 2]
        diffs.append(float((q1.acc[:, :3] + q2.acc[:, :3] - hv).abs().max() / hv.abs().max()))
        return cg(q1, q2, seed)
    monkeypatch.setattr(ab, "_regularise_solve", rs_)
    monkeypatch.setattr(rdm, "combine_groups", cg_)
    clf, A0, vol = setup
    hook = denmod.reference_prior(from_a=100.0, log=lambda *a: None)
    ab.refine_particles(clf, torch.arange(N), A0, torch.zeros(N, 2), [vol], n_iter=9, res_start=20.0, step_min=4.0,
                        half=torch.arange(N) % 2, pad=2, log=logs.append, ref_prior=hook, active_set=0.25,
                        solvent_mask="auto")
    assert any("insertions replaced in the kept accumulators" in str(x) for x in logs)      # (kept iterations ran)
    assert len(diffs) >= 10 and max(diffs) < 1e-5, diffs
    assert all(h["applied"] and h.get("noise") != "outside the particle" for r in hook.history for h in r["halves"])


def test_a_turned_half_two_gets_no_sample_from_half_ones_pass(setup, monkeypatch):
    """Symmetry relaxation turns half 2 (map and poses) after its reconstruction. Half 1's sample is made by the groups'
    own pass at the poses now; half 2's must not be taken from that pass - its half map was made at its poses before the
    turn: it is checked against the reconstruction's own record and bypassed (noise outside the particle)."""
    monkeypatch.setattr(ab, "relax_half_operator", lambda v0, v1, ops, kmax, **k: (1, [0.1, 0.5]))
    hook = denmod.reference_prior(from_a=100.0, log=lambda *a: None)
    _run(setup, ref_prior=hook, solvent_mask="auto", n_iter=4, relax_ops=ab.symmetry_ops("C2"), relax_iters=4)
    recs = [(r["it"], h) for r in hook.history for h in r["halves"] if h.get("applied")]
    one = [h for _, h in recs if h["half"] == 1]
    two = [h for _, h in recs if h["half"] == 2]
    assert one and all(h.get("noise") != "outside the particle" for h in one), one
    assert two and all("not made" in (h.get("noise_sample") or "") for h in two), two


def test_a_second_noise_call_gets_the_same_sample(setup, monkeypatch):
    """The parallel halves' out-of-memory retry asks a half's noise again: the refinement's callback gives the sample it
    made (kept per half and iteration), not a fallback to the noise outside the particle."""
    hook = denmod.reference_prior(from_a=100.0, log=lambda *a: None)
    inner, same = hook.apply, []

    def apply(maps, it, ctx):
        nz = ctx["noise"]

        def twice(h):
            z1 = nz(h)
            z2 = nz(h)
            same.append(bool(torch.equal(z1.cpu(), z2.cpu())) and getattr(z1, "filled_share", None) ==
                        getattr(z2, "filled_share", None))
            return z2
        return inner(maps, it, dict(ctx, noise=twice))
    hook.apply = apply
    _run(setup, ref_prior=hook, solvent_mask="auto", n_iter=3)
    assert same and all(same), same


def test_probe_failure_reaches_the_estimator(monkeypatch):
    """A failed probe draw (out of host memory) is raised to the estimator, never a wait for ever."""
    import time as time_

    def boom(*a, **k):
        raise MemoryError("test: no host memory for the probes")
    monkeypatch.setattr(rdm.torch, "randn", boom)
    a = rdm._DrawAhead(3, 8, 4)
    t0 = time_.time()
    with pytest.raises(MemoryError):
        a()
    assert time_.time() - t0 < 5


def test_helical_priors_take_each_segments_own_screw():
    """helical_log_prior / register_candidates with each segment's half set's (rise, twist) as rows give what one
    screw gives each row alone (the neighbour search no longer averages the two halves' fitted screws)."""
    from celeris import helical as hx
    torch.manual_seed(0)
    nb = 6
    A = ab.euler_to_matrix(torch.rand(nb) * 360, 60 + torch.rand(nb) * 60, torch.rand(nb) * 360)
    t = torch.randn(nb, 2)
    sym = torch.tensor([[4.7, 22.0], [4.9, 21.5]])[torch.arange(nb) % 2]
    cand = torch.rand(nb, 3) * 360
    rows = hx.register_candidates(A, t, cand, sym[:, 0], sym[:, 1])
    for i in range(nb):
        one = hx.register_candidates(A[i:i + 1], t[i:i + 1], cand[i:i + 1], float(sym[i, 0]), float(sym[i, 1]))
        assert torch.allclose(rows[i:i + 1], one, atol=1e-5)
    s = hx.HelicalRefine(4.7, 22.0, "C1", 0.3, 60.0)
    Ac = A[:, None, None].expand(nb, 1, 2, 3, 3)
    th = torch.rand(nb) * 360
    c = dict(tilt=torch.zeros(nb), g=A[:, :2, 2] / A[:, :2, 2].norm(dim=-1, keepdim=True), perp=torch.zeros(nb),
             theta=th, theta_w=torch.ones(nb), sym=sym)
    th_hyp = t[:, None, None, :].expand(nb, 1, 1, 2)
    lp = hx.helical_log_prior(Ac, th_hyp, t, c, s, 1.0)
    for i in range(nb):
        ci = {k: (v[i:i + 1] if torch.is_tensor(v) and k != "sym" else v) for k, v in c.items()}
        ci["sym"] = (float(sym[i, 0]), float(sym[i, 1]))
        assert torch.allclose(lp[i:i + 1], hx.helical_log_prior(Ac[i:i + 1], th_hyp[i:i + 1], t[i:i + 1], ci, s, 1.0),
                              atol=1e-5)


def test_a_rerun_keeps_the_removed_value_note():
    """A job that stored regulariser "sampling" runs "fixed" and says so; a rerun of it (made from the converted
    settings) carries the note (jobspec.retired_carry -> params retired_from)."""
    from celeris import jobspec

    class Old:
        params = dict(regulariser="sampling")
    carry = jobspec.retired_carry(Old.params)
    assert carry == {"retired_from": {"regulariser": "sampling"}}

    class New:
        params = dict(regulariser="fixed", **carry)
    assert jobspec.retired_note(New) == jobspec.retired_note(Old) and "removed" in jobspec.retired_note(New)
    assert jobspec.retired_carry(dict(regulariser="fixed")) == {}


def test_coarse_sample_carries_each_rows_physical_particle(monkeypatch):
    """coarse_sample puts the rows in another order (a sample first): each row's noise key (its physical particle)
    goes with it, as idx, poses and halves do."""
    n = 400
    keys = torch.arange(n) * 7 + 3
    got = {}

    def fake(**kw):
        got.update(kw)
        return None, kw["A"], kw["t"], None, None, None, None
    monkeypatch.setattr(ab, "refine_particles", fake)
    kw = dict(log=lambda *a: None, idx=torch.arange(n), coarse_sample=100, inits=[None], coarse_until=3, rescue_at=(),
              rescue_frac=0.0, settle_from=1, soft=False, z=None, helical=None, limit_A=None, max_angle=None,
              limit_tilt=None, prior=None, noise_groups=None, seed_starts=None, relax_ops=None, relax_iters=0,
              anneal_basins=False, local_reg_heldout=None, local_reg=False, n_iter=6, half=None, A=torch.eye(3).repeat(n, 1, 1), t=torch.zeros(n, 2),
              noise_keys=keys)
    ab._coarse_sample_run(kw)
    assert not torch.equal(got["idx"], torch.arange(n))          # (reordered)
    assert torch.equal(torch.as_tensor(got["noise_keys"]), keys[got["idx"]])


# ------------------------------------------------------------------------------------------ old jobs / summaries
def test_heterorefine_records_its_ref_denmod_and_the_old_job_note():
    """HeteroRefine's per-class refinements build a hook per class (refinecore.engine_args); their
    history goes into the summary (labelled by class) and an old job's ref_denmod_note into the summary and the log."""
    from celeris import jobs_hetero
    src = inspect.getsource(jobs_hetero)
    assert "old_job_note" in src and "ref_denmod_note" in src.replace("# before run the within-half one and say so in "
                                                                       "their summary, ref_denmod_note", "")


# ------------------------------------------------------------------------------------------ public documents
def test_hiv_chain_number_is_the_same_on_every_page():
    """The HIV chain with ref_denmod reads 3.51 A in mask_fsc.mrc on every page (docs/results.md's
    3.37 A is labelled "Earlier runs": a record, left out here)."""
    stale = []
    for rel in ("docs/wiki/tomoctfrefine.md",):
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            if "3.37 Å" in f.read():
                stale.append(rel)
    assert not stale, stale


def test_refine3d_wiki_honesty_claim_is_tested():
    """docs/wiki/refine3d.md's pure-noise sentence (without a solvent mask) is tested by
    tests/test_refine_honesty.py, whose noise case runs ref_denmod."""
    with open(os.path.join(ROOT, "tests", "test_refine_honesty.py"), encoding="utf-8") as f:
        src = f.read()
    m = re.search(r'@pytest\.mark\.parametrize\("arm", (\[[^\]]*\]|\w+)\)\s*\ndef test_prior_noise_reports_nothing', src)
    assert m and "ref_denmod" in m.group(1), m and m.group(1)


def test_ref_denmod_pure_noise_without_a_solvent_mask_reports_nothing_past_the_start():
    """The case the wiki's sentence holds for: pure noise from a 15 A start, no solvent mask, ref_denmod from 20 A (CPU:
    15.93 A). With the default dynamic mask the same case read 14.92 A with ref_denmod, 14.81 A without any prior and
    14.88 A with local_reg: past the start, from the mask, not from ref_denmod."""
    from test_refine_honesty import APIX as HA, B as HB, _run as hrun, prior_kwargs
    r = hrun(6.0, signal=False, solvent_mask=None, **prior_kwargs("ref_denmod", 0.75 * HB * HA))
    assert r["reported"] > 15.0, r


# ------------------------------------------------------------------------------------------ the boundary, at run time
# the cross-half channels the rule permits (no refinement step fits one half against the other; the other half enters only through the global per-shell FSC): replayed from the first run in the second - the
# per-shell FSC curves (ref_denmod's level: only its FSC, refdenmod.window_fsc; each half's own power stays live) and the
# geometry masks are made of (the 3D sphere grown to the density's envelope)
PERMITTED = [(ab, n) for n in ("fsc", "fsc_maps", "masked_fsc", "corrected_masked_fsc", "fsc_sphere",
                                "envelope_diameter")] + [(rdm, "window_fsc")]
# the pooled particle statistics of noise_model "residual" (common search settings, each particle
# scored only against its own half's reference): the noise spectrum from every particle's residual and the starting
# estimate (noise_start) - replayed where an arm runs the default noise model instead of the white one
POOLED_NOISE = [(ab, "pooled_residual_spectrum"), (ab, "noise_spectrum")]
# ... and the rescue fraction's cut (abinitio.rescue_cut: which particles fit worst, from every particle's fit)
POOLED_RESCUE = [(ab, "rescue_cut")]


def _changed_half_two(fetch):
    """clf._fetch (every read: _fetch_align reads through it) with half 2's particles (odd rows here) changed: a fixed
    half of each spectrum's frequencies negated - other images, the same every time they are read."""
    def g(idx, dev, b, *a, **k):
        x = fetch(idx, dev, b, *a, **k)
        sel = torch.as_tensor(idx).cpu() % 2 == 1
        if bool(sel.any()):
            flip = (torch.rand(x.shape[1:], generator=torch.Generator().manual_seed(11 + b)) < 0.5).to(x.device)
            x = torch.where(sel.to(x.device)[:, None, None] & flip[None], -x, x)
        return x
    return g


def _frozen(x):
    """x as it is now (tensors cloned, containers copied): a replayed value is the one the first run's call returned,
    not what that run later did to it in place."""
    if torch.is_tensor(x):
        y = x.clone()       # (with what was set on it: corrected_masked_fsc's fsc_info / fsc_random / fsc_masked)
        for k_, v_ in getattr(x, "__dict__", {}).items():
            setattr(y, k_, _frozen(v_))
        return y
    if isinstance(x, (tuple, list)):
        return type(x)(_frozen(v) for v in x)
    if isinstance(x, dict):
        return {k: _frozen(v) for k, v in x.items()}
    return x


def _replayed(real, name, store, replay):
    """real recorded (store empty) or replayed in call order, its info dict's writes too (auto_mask(info=))."""
    def w(*a, **k):
        info = k.get("info")
        if not replay:
            out = real(*a, **k)
            store.setdefault(name, []).append((_frozen(out), None if info is None else dict(info)))
            return out
        i = store.setdefault("next_" + name, [0])
        assert i[0] < len(store[name]), f"{name}: called more often than in the first run"
        out, inf = store[name][i[0]]
        i[0] += 1
        if info is not None and inf is not None:
            info.clear()
            info.update(inf)
        if name in LIVE_RECORD:     # (only the pooled value replayed: the record beside it - each half's own
            return (_frozen(out[0]),) + tuple(real(*a, **k)[1:])    # spectra - from this run)
        return _frozen(out)
    return w


# local_reg (and a dynamic mask) act below solvent_from_a: this set of 800 particles reaches 16-20 A, so the default
# 15 A would leave every reference of the run unregularised
SOLVENT_FROM_A = 40.0
MEMBRANE_APPLY = dict(mask_floor=0.6, align_factor=2.0)     # (jobs_refine3d.MEMBRANE_APPLY: what membrane turns on)
MEMBRANE_AUTO_APPLY = ("mask_floor", "align_factor")        # (what auto applies, half by half)


def _membrane_kw(membrane, threshold) -> dict:
    """refine_particles' arguments of Refine3D `membrane`: "on" (the settings from the start), "auto" (each half's own
    decision at the first iteration with a mask and an FSC; threshold 0 = detected whatever the measurement)."""
    if membrane == "on":
        return dict(local_reg_opts=dict(mask_floor=MEMBRANE_APPLY["mask_floor"]),
                    align_factor=MEMBRANE_APPLY["align_factor"])
    if membrane in ("auto", "auto, the decision live"):
        return dict(membrane_auto=dict(at_a=1e3, key="low_signal_pct", threshold=threshold,
                                       apply={k: MEMBRANE_APPLY[k] for k in MEMBRANE_AUTO_APPLY}))
    assert membrane is None, membrane
    return {}


LIVE_RECORD = {"noise_spectrum"}


def _scrambled(A0, share: float):
    """A share of the starting poses replaced by random orientations (fixed seed): rescues and global searches then
    find poses that fit clearly better and take them."""
    g = torch.Generator().manual_seed(7)
    pick = torch.rand(len(A0), generator=g) < share
    R = ab.euler_to_matrix(torch.rand(len(A0), generator=g) * 360 - 180,
                           torch.rad2deg(torch.arccos(torch.rand(len(A0), generator=g) * 2 - 1)),
                           torch.rand(len(A0), generator=g) * 360 - 180)
    return torch.where(pick[:, None, None], R.to(A0.dtype), A0.cpu()).to(A0.device)


def _second_model(vol):
    """A second starting map for the two-model arm: the first with a third of its density moved 6 voxels along x."""
    v = vol.clone()
    b = v.shape[0]
    moved = torch.zeros_like(v)
    moved[:, :, 6: 6 + b // 3] = v[:, :, : b // 3]
    v[:, :, : b // 3] = 0
    return v + moved


def _traced_run(setup, monkeypatch, change, store, solvent_mask, masks=(), leak=None, scales=False, membrane=None,
                threshold=0.0, extra=None, replay=(), scramble=0.0, models=1, gain0=False, logs=None, evidence=None,
                alt_cpu=False):
    """refine_particles with local_reg and ref_denmod on, the permitted channels recorded (store empty) or replayed,
    the pooled particle statistics fixed; half 1's tensors at every step that could carry the other half. leak: a
    planted cross-half route (the test of the test). membrane: Refine3D's membrane settings on / decided in the run
    ("auto", "auto, the decision live": each half decides from its own map - nothing of the decision replayed). extra: engine arguments of an option arm over these; replay: more permitted
    channels replayed (POOLED_NOISE); scramble: that share of the starting poses random; models: 2 = a second starting
    map (several models: ref_prior / local_reg are one-model options, left out there); gain0: the rescues'
    RESCUE_GAIN 0 (ARMS); logs: a list the run's log lines go to. evidence(h, change): each half's membrane value in
    place of its measurement (a decision of half 2 planted to follow half 2's images); alt_cpu: anneal's kept
    insertions on the CPU too. trace["bands"]: each half's alignment shell per iteration; trace["refs"]: half 1's
    alignment reference as the search gets it (after local_reg and the low-pass), per iteration."""
    clf, A0, vol = setup
    replay_ = bool(store)
    from celeris import localreg, masking
    if gain0:
        monkeypatch.setattr(ab, "RESCUE_GAIN", 0.0)
    if alt_cpu:
        monkeypatch.setattr(ab, "ALT_CACHE_CPU", True)
    if evidence is not None:
        calls = [0]

        def ev_(*a, **k):           # (abinitio._membrane_decide asks half 1, then half 2)
            h = calls[0] % 2
            calls[0] += 1
            return dict(low_signal_pct=float(evidence(h, change)))
        monkeypatch.setattr(localreg, "half_evidence", ev_)
    for mod, name in PERMITTED + list(replay) + [(masking, m_) for m_ in masks]:
        monkeypatch.setattr(mod, name, _replayed(getattr(mod, name), name, store, replay_))
    if leak == "level":             # inside a function that reads both halves: half 2's noise level for half 1
        lv0 = rdm.fsc_noise_levels

        def lv(*a, **k):
            levels, w = lv0(*a, **k)
            return torch.stack([levels[1], levels[1]]), w
        monkeypatch.setattr(rdm, "fsc_noise_levels", lv)
    if leak == "rescue":            # the rescue's search: every particle searched against the other half's reference
        gs0 = ab.global_search_multi

        def gs(clf_, idx_, A_, t_, refs_, half_, *a, **k):
            return gs0(clf_, idx_, A_, t_, refs_, 1 - half_, *a, **k)
        monkeypatch.setattr(ab, "global_search_multi", gs)
    trace = {"refine_half": [], "prior_in": [], "prior_out": [], "taken": [], "refs": [], "searched": set()}

    def tr_(ev, d):
        if ev == "local":           # (the band each local search pass really used, and the half it kept)
            trace["searched"].add((d.get("kept_half"), d.get("k_al"), d.get("n_band")))
        if ev == "iteration":
            r1 = d["refs"][0][0]
            trace["refs"].append(r1.ft.clone() if getattr(r1, "ft", None) is not None else None)
    monkeypatch.setattr(ab, "TRACE", tr_)
    # half 1's (even rows') adoptions per path: each rescue's decision (RESCUE_HOOK), each global search's (its
    # adoption rule on what global_search_multi returned; arms without a rescue), the cross-class rescue's rows below
    monkeypatch.setattr(ab, "RESCUE_HOOK", lambda d: trace["taken"].append(
        (d["it"], int((d["w"][d["take"].to(d["w"].device)].cpu() % 2 == 0).sum()))))
    gsm0 = ab.global_search_multi

    def gsm(clf_, idx_, *a, **k):
        out = gsm0(clf_, idx_, *a, **k)
        if len(out) == 3:
            tk_ = (out[1] > out[2] + ab.RESCUE_GAIN).cpu()
            trace["taken"].append(("global", int((torch.as_tensor(idx_).cpu()[tk_] % 2 == 0).sum())))
        return out
    monkeypatch.setattr(ab, "global_search_multi", gsm)
    rh = rdm.refine_half

    def rh_(x, *a, **k):
        z = k.get("noise_sample")
        trace["refine_half"].append((k.get("seed"), x.clone(), None if z is None else z.clone()))
        return rh(x, *a, **k)
    monkeypatch.setattr(rdm, "refine_half", rh_)
    graded, gr = [], ab.graded_reference
    regularised, lr = [], localreg.local_regularise

    def gr_(*a, **k):
        graded.append(1)
        return gr(*a, **k)

    def lr_(*a, **k):
        regularised.append(1)
        return lr(*a, **k)
    monkeypatch.setattr(ab, "graded_reference", gr_)
    monkeypatch.setattr(localreg, "local_regularise", lr_)
    fa = clf._fetch
    if change:              # (only _fetch: _fetch_align reads through it - changed twice, the sign flips cancelled and
        monkeypatch.setattr(clf, "_fetch", _changed_half_two(fa))   # the searches saw half 2's original images)
    hook = denmod.reference_prior(from_a=100.0, log=lambda *a: None)
    inner = hook.apply

    def ap(maps, it, ctx):
        trace["prior_in"].append(maps[0].clone())
        out, w_, ch = inner(maps, it, ctx)
        if leak == "map":           # half 2's map added to half 1's modified reference
            out = [out[0] + 1e-3 * maps[1], out[1]]
        trace["prior_out"].append(out[0].clone())
        return out, w_, ch
    hook.apply = ap
    kw = dict(n_iter=4, res_start=20.0, half=torch.arange(N) % 2, pad=2, log=lambda *a: None, ref_prior=hook,
              local_reg=True, solvent_mask=solvent_mask, noise_model="white", particle_scale=scales, drop_frac=0.0,
              step_scale=1.0, solvent_from_a=SOLVENT_FROM_A, **_membrane_kw(membrane, threshold))
    kw.update(extra or {})
    if logs is not None:
        kw["log"] = lambda *a: logs.append(" ".join(str(x) for x in a))
    starts = [vol] if models == 1 else [vol, _second_model(vol)]
    A_in = _scrambled(A0, scramble) if scramble else A0
    try:
        maps, A, t, z, _, _, vols = ab.refine_particles(clf, torch.arange(N), A_in, torch.zeros(N, 2), starts, **kw)
    finally:
        monkeypatch.undo()
    trace["membrane"] = dict(ab.refine_particles.last_membrane or {}, graded=len(graded))
    trace["bands"] = [list(k_) for k_ in ab.refine_particles.last_align_bands]
    trace["anneal"] = [dict(e_) for e_ in (ab.refine_particles.last_anneal or ())]
    trace["regularised"] = len(regularised)
    trace.update(A1=A[0::2].clone(), t1=t[0::2].clone(), A2=A[1::2].clone(), A1_in=A_in[0::2].clone(),
                 z1=None if z is None else torch.as_tensor(z)[0::2].clone(),
                 h1=[v[0].real().clone().cpu() for v in vols],
                 heldout=getattr(ab.refine_particles, "last_heldout", None),
                 pweights=_half_one_b(getattr(ab.refine_particles, "last_pweights", None)))
    for r_ in getattr(ab.refine_particles, "last_cross_rescue", None) or []:
        trace["taken"].append(("cross", int((r_["rows"].cpu() % 2 == 0).sum())))
    trace["halves"] = [h for r in hook.history for h in r["halves"] if h["half"] == 1]
    return trace


def _half_one_b(pw):
    """Half 1's (even rows') fitted particle B factors of a run with particle_weights, else None."""
    b_ = (pw or {}).get("b")
    return None if b_ is None else torch.as_tensor(b_)[0::2].clone()


def _sphere_mask(b):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    return ((x * x + y * y + z * z).sqrt() < 0.4 * b).float().to(gpu.default())


def _half_one_differs(setup, monkeypatch, mask, leak=None, scales=False, prior=True, membrane=None, threshold=0.0,
                      seen=None, own_noise=True, runs=None, **arm) -> tuple:
    """What of half 1 differs when half 2's images change (the permitted channels replayed): ([] when nothing, the
    first run's trace). prior: ref_denmod applied every time and local_reg run (one model); seen: a dict that takes
    the two runs' membrane records; own_noise: every ref_denmod sample from its own particles (False: the
    outside-the-particle sample allowed - anneal's kept insertions make no in-pass groups); runs: takes both traces."""
    store = {}
    sm, mk = (_sphere_mask(setup[0].bmax), ()) if mask == "fixed" else ("auto", ("auto_mask", "lowpass_dynamic"))
    logs = []
    a = _traced_run(setup, monkeypatch, False, store, sm, mk, leak, scales, membrane, threshold, logs=logs, **arm)
    b = _traced_run(setup, monkeypatch, True, store, sm, mk, leak, scales, membrane, threshold, **arm)
    a["logs"] = logs
    if runs is not None:
        runs.extend((a, b))
    if seen is not None:
        seen.update(a=a["membrane"], b=b["membrane"])
    assert not torch.equal(a["A2"], b["A2"])                    # (half 2 did change)
    if prior:
        assert a["prior_in"] and len(a["prior_in"]) == len(b["prior_in"])
        assert a["regularised"] >= 4 and b["regularised"] >= 4, (a["regularised"], b["regularised"])   # (local_reg ran)
        assert all(h["applied"] and (h.get("noise") != "outside the particle" or not own_noise)
                   for h in a["halves"]), a["halves"]
    bad = [k for k in ("prior_in", "prior_out") if len(a[k]) != len(b[k])
           or not all(torch.equal(x_, y_) for x_, y_ in zip(a[k], b[k]))]
    h1 = [(s, x_, z_) for i, (s, x_, z_) in enumerate(a["refine_half"]) if i % 2 == 0]   # (half 1 first each time)
    h1b = [(s, x_, z_) for i, (s, x_, z_) in enumerate(b["refine_half"]) if i % 2 == 0]
    def same_z(z1, z2):
        if z1 is None or z2 is None:
            return z1 is None and z2 is None and not own_noise
        return torch.equal(z1, z2)
    if not (len(h1) == len(h1b) and all(s1 == s2 and torch.equal(x1, x2) and same_z(z1, z2)
                                        for (s1, x1, z1), (s2, x2, z2) in zip(h1, h1b))):
        bad.append("estimator inputs")
    if not (torch.equal(a["A1"], b["A1"]) and torch.equal(a["t1"], b["t1"])):
        bad.append("poses")
    if [k_[0] for k_ in a["bands"]] != [k_[0] for k_ in b["bands"]]:
        bad.append("band")
    assert a["refs"] and a["h1"], "no references / maps traced"
    if len(a["refs"]) != len(b["refs"]) or not all(
            (x_ is None and y_ is None) or (x_ is not None and y_ is not None and torch.equal(x_, y_))
            for x_, y_ in zip(a["refs"], b["refs"])):
        bad.append("references")
    if a["z1"] is not None and not torch.equal(a["z1"], b["z1"]):
        bad.append("models")
    if len(a["h1"]) != len(b["h1"]) or not all(torch.equal(x_, y_) for x_, y_ in zip(a["h1"], b["h1"])):
        bad.append("final half-1 map")
    if (a["pweights"] is None) != (b["pweights"] is None) or (
            a["pweights"] is not None and not torch.equal(a["pweights"], b["pweights"])):
        bad.append("particle weights")
    ho_ = [[(c_["power"][0], c_["scores"][0]) for c_ in (r_ or {}).get("choices", [])]
           for r_ in (a["heldout"], b["heldout"])]
    if ho_[0] != ho_[1]:
        bad.append("held-out choice")
    return bad, a


CPU_ONLY = pytest.mark.skipif(gpu.is_gpu(gpu.default()), reason="bit-identity needs deterministic sums: CELERIS_DEVICE=cpu")


@CPU_ONLY
@pytest.mark.parametrize("mask,scales", [("fixed", False), ("dynamic", False), ("fixed", True)])
def test_half_one_never_sees_half_two(setup, monkeypatch, mask, scales):
    """Not by names: a refinement with local_reg and ref_denmod run twice, half 2's images changed in the second, the
    permitted cross-half channels replayed from the first - per-shell FSC curves (ref_denmod's level: only its FSC,
    refdenmod.window_fsc - each half's own power stays live), the envelope the 3D sphere grows to, and with the dynamic
    mask its masks (their info writes too) - and the pooled particle statistics fixed (white noise model, no particle
    scale, no drop, the step from the resolution). Half 2's poses change; half 1's poses, every ref_denmod input, noise
    sample and output, and its final map stay bit-identical - any other route from half 2 to half 1, whatever its code,
    fails this. With particle scales (each half's median, the noise groups' shrinkage from each half's own spread) too.
    (The option arms below: the same check under every other engine option.)"""
    assert _half_one_differs(setup, monkeypatch, mask, scales=scales)[0] == []


def _anneal():
    import dataclasses
    from celeris.jobs_refine3d import Refine3DSettings, anneal_arg
    a = anneal_arg(dataclasses.replace(Refine3DSettings(), anneal_iters=2))
    a["at"] = (2, 3)        # (the test's band never gets finer than from_res_a: annealed iterations named)
    return a


def _refine3d_defaults():
    """Refine3D's default engine arguments (refinecore.engine_args) at 4 iterations, rescues and the late rescue due
    in them, the default noise model (its pooled spectra replayed), no drop, and membrane auto as Refine3D gives it
    (jobs_refine3d.membrane_args: each half's own decision and band), decided in the run (at_a moved to the first
    iteration with a mask and an FSC)."""
    import dataclasses
    from celeris import refinecore as rc
    from celeris.jobs_refine3d import Refine3DSettings
    s = dataclasses.replace(Refine3DSettings(), n_iter=4)
    kw = rc.engine_args(s, log=lambda *a: None)
    for k in ("ref_prior", "n_iter", "pad", "sym", "noise_keys", "noise_groups", "limit_tilt", "iter_stats"):
        kw.pop(k, None)
    kw.update(noise_model="residual", drop_frac=0.0, rescue_frac=s.rescue_frac, rescue_at=(2,), rescue_shift=12.0,
              rescue_res=s.rescue_res_a, rescue_topk=s.rescue_topk, late_rescue=(3,), late_rescue_frac=1.0,
              solvent_from_a=100.0)
    from celeris.jobs_refine3d import membrane_args
    auto, _ = membrane_args(s, kw)
    assert auto is not None and "align_factor" in auto["apply"], auto
    kw["membrane_auto"] = dict(auto, at_a=1e3)
    return kw


_RESCUE = dict(rescue_at=(2,), rescue_shift=12.0, rescue_res=30.0, rescue_topk=16)
_LATE = dict(late_rescue=(3,), rescue_topk=16, rescue_shift=12.0)
# the matrix of engine options: name -> the arm. kw: engine arguments ("anneal" / "defaults": built above);
# mask: the solvent mask ("dynamic" default); scramble: share of random starting poses; gain0: RESCUE_GAIN 0 - with the
# test's forward-normalised spectra no rescue clears the default gain, so without it the pose-taking paths would run
# without taking a pose (and a leak there would go unseen); taken: the paths (rescue iteration, "global", "cross") that
# must take half-1 poses; local_reg runs finer than solvent_from_a (SOLVENT_FROM_A here): local_reg_active / heldout
# run it from the first iteration on; replay: POOLED_NOISE
# for the default noise model, POOLED_RESCUE for a rescue of a share; heldout: the held-out choice must run on evidence;
# models / prior as _traced_run.
ARMS = {
    "rescue_all": dict(kw=dict(rescue_frac=1.0, **_RESCUE), scramble=0.3, gain0=True, taken=(2,)),
    "rescue_part": dict(kw=dict(rescue_frac=0.5, **_RESCUE), scramble=0.3, gain0=True, taken=(2,),
                        replay=POOLED_RESCUE),
    "late_rescue": dict(kw=dict(late_rescue_frac=1.0, **_LATE), scramble=0.3, gain0=True, taken=(3,)),
    "late_rescue_part": dict(kw=dict(late_rescue_frac=0.3, **_LATE), scramble=0.3, gain0=True, taken=(3,),
                             replay=POOLED_RESCUE),
    "global_search": dict(kw=dict(global_at=(3,), global_res=20.0), scramble=0.3, gain0=True, taken=("global",)),
    "anneal": dict(kw="anneal", scramble=0.3),
    "soft_final": dict(kw=dict(soft_final=1)),
    "marginalize": dict(kw=dict(marginalize=4)),
    "subpixel": dict(kw=dict(subpixel=True)),
    "grid_correct": dict(kw=dict(grid_correct=True)),
    "wiener": dict(kw=dict(wiener=1.0)),
    "particle_weights": dict(kw=dict(particle_weights=True, particle_weights_from_a=100.0)),
    "particle_scale": dict(kw=dict(particle_scale=True)),
    "ewald_both": dict(kw=dict(ewald="both")),
    "mask_tighten": dict(kw=dict(mask_tighten="edges")),
    "mask_grow": dict(kw=dict(mask_grow=True)),
    "residual_noise": dict(kw=dict(noise_model="residual", noise_start=True), replay=POOLED_NOISE),
    "local_reg_active": dict(kw=dict(solvent_from_a=100.0), local_reg=True),
    "heldout": dict(kw=dict(noise_model="residual", local_reg_heldout={}, solvent_from_a=100.0), mask="fixed",
                    replay=POOLED_NOISE, heldout=True, local_reg=True),
    "refine3d_defaults": dict(kw="defaults", scramble=0.3, gain0=True, replay=POOLED_NOISE + POOLED_RESCUE,
                              taken=(2, 3), local_reg=True),
    "two_models": dict(kw=dict(rescue_frac=1.0, rescue_cross=True, **_RESCUE), models=2, prior=False, scramble=0.3,
                       gain0=True, taken=("cross",)),
}



def _arm(name):
    a = dict(ARMS[name])
    kw = a.pop("kw")
    kw = dict(anneal_basins=_anneal()) if kw == "anneal" else _refine3d_defaults() if kw == "defaults" else dict(kw)
    return a, kw


def _run_arm(setup, monkeypatch, name, leak=None):
    a, kw = _arm(name)
    taken, heldout, lr = a.pop("taken", ()), a.pop("heldout", False), a.pop("local_reg", False)
    mask, prior = a.pop("mask", "dynamic"), a.pop("prior", True)
    bad, first = _half_one_differs(setup, monkeypatch, mask, leak=leak, prior=prior, extra=kw, **a)
    return bad, first, taken, heldout, lr


@CPU_ONLY
@pytest.mark.parametrize("arm", list(ARMS))
def test_half_one_never_sees_half_two_under_every_option(setup, monkeypatch, arm):
    """The check above under each engine option of ARMS: rescues and late rescues (all particles and a
    share, with poses that do get taken: a third of the starting poses random and the rescue's gain at 0), a global
    search, annealing, the soft final iteration, marginalisation, subpixel, gridding correction, Wiener, particle
    weights and scales, Ewald "both", mask tightening and growth, the default noise model (its pooled spectra replayed:
    a permitted pooled statistic), the held-out choice of local_reg's power deciding on evidence, Refine3D's default
    engine arguments, and two models. Half 1 bit-identical in every arm."""
    bad, first, taken, heldout, lr = _run_arm(setup, monkeypatch, arm)
    assert bad == [], bad
    if lr:                              # (local_reg made the references: its path ran)
        assert first["regularised"] > 0
    for path in taken:                  # (each pose-taking path took poses in half 1: a leak there would show)
        assert sum(n_ for k_, n_ in first["taken"] if k_ == path) > 0, (path, first["taken"])
    if taken:
        assert _moved_far(first) > 0
    if heldout:                         # (half 1's choice on evidence: a power chosen by its held-out scores)
        ho = first["heldout"] or {}
        assert any(c_["power"][0] is not None for c_ in ho.get("choices", [])), ho


def _moved_far(trace, deg: float = 30.0) -> int:
    """Half-1 particles whose final pose is more than deg from their starting pose (first model): poses a rescue or
    global search took - the local search moves a few steps only."""
    A1, A0 = trace["A1"].float().cpu(), trace["A1_in"].float().cpu()
    A1 = A1[:, 0] if A1.dim() == 4 else A1
    tr = (A1 @ A0.transpose(-1, -2)).diagonal(dim1=-2, dim2=-1).sum(-1)
    return int((torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1))) > deg).sum())


@CPU_ONLY
@pytest.mark.parametrize("leak,arm", [("level", None), ("map", None), ("rescue", "rescue_all"),
                                      ("rescue", "global_search")])
def test_a_planted_leak_fails_the_half_isolation_check(setup, monkeypatch, leak, arm):
    """The check above catches a leak inside a function that reads both halves (half 2's noise level given to half 1,
    inside fsc_noise_levels, whose FSC part is replayed), one in the reference (half 2's map added to half 1's) and one
    in the rescue's and the global search's search (each particle's candidates from the other half's reference, the
    poses taken)."""
    if arm is None:
        assert _half_one_differs(setup, monkeypatch, "fixed", leak)[0] != []
    else:
        assert _run_arm(setup, monkeypatch, arm, leak=leak)[0] != []


@CPU_ONLY
@pytest.mark.parametrize("membrane", ["on", "auto"])
def test_half_one_never_sees_half_two_with_the_membrane_settings(setup, monkeypatch, membrane):
    """Refine3D `membrane`: the graded alignment mask (each half's reference weighted by its own signal fraction) and
    the wider alignment band from the start ("on"), and turned on by each half's own decision ("auto", detected here
    whatever the measurement): each half measures its own map (localreg.half_evidence: its map, the mask and the
    images' FSC), so nothing of half 2 reaches half 1 and nothing of the decision is replayed."""
    seen = {}
    assert _half_one_differs(setup, monkeypatch, "fixed", membrane=membrane, seen=seen)[0] == []
    assert all(rec["graded"] >= 2 for rec in seen.values()), seen      # (the graded references were made, both halves)
    if membrane == "auto":
        for rec in seen.values():
            assert rec.get("detected_halves") == [True, True], rec
            assert all(e_.get("low_signal_pct") is not None for e_ in rec["evidence"]), rec


@CPU_ONLY
@pytest.mark.parametrize("membrane", ["on", "auto"])
@pytest.mark.parametrize("leak", ["level", "map"])
def test_a_planted_leak_fails_the_check_with_the_membrane_settings(setup, monkeypatch, leak, membrane):
    assert _half_one_differs(setup, monkeypatch, "fixed", leak, membrane=membrane)[0] != []


def _own_pct(rec, h):
    return rec["evidence"][h]["low_signal_pct"]


@CPU_ONLY
def test_half_two_deciding_differently_never_reaches_half_one(setup, monkeypatch):
    """Membrane auto per half, the decision live: half 2's images move half 2's own measurement and never half 1's; a
    threshold between half 2's two measurements makes half 2 decide differently in the two runs - half 1 decides
    alike and stays bit-identical."""
    seen = {}
    live = "auto, the decision live"
    assert _half_one_differs(setup, monkeypatch, "fixed", membrane=live, seen=seen)[0] == []
    assert _own_pct(seen["a"], 0) == _own_pct(seen["b"], 0), seen
    v2 = [_own_pct(seen[k], 1) for k in ("a", "b")]
    assert v2[0] != v2[1], "half 2's images do not move its measurement here: the flip cannot be shown"
    seen2 = {}
    assert _half_one_differs(setup, monkeypatch, "fixed", membrane=live, threshold=0.5 * sum(v2), seen=seen2)[0] == []
    assert seen2["a"]["detected_halves"][1] != seen2["b"]["detected_halves"][1], seen2
    assert seen2["a"]["detected_halves"][0] == seen2["b"]["detected_halves"][0], seen2


@CPU_ONLY
@pytest.mark.parametrize("arm", ["half_two_widens", "half_two_stays", "half_two_widens_annealed"])
def test_half_two_deciding_its_own_band_never_moves_half_one(setup, monkeypatch, arm):
    """Membrane auto's wider band, half by half: half 2's decision planted to follow half 2's images (it decides only
    in one of the two runs) while half 1 decides alike in both - never (half_two_widens: half 2 widens its band in the
    run with its images changed) or always (half_two_stays: half 2 widens only with its own images). Half 1's band in
    every iteration, its poses, references, every ref_denmod input / output and its final map stay bit-identical;
    half 2's band differs (the local search then runs once per half). annealed: with anneal's kept insertions of the
    other candidates (each half's own band, ring and rebuild)."""
    kw = {}
    annealed = arm.endswith("_annealed")
    if annealed:
        # (the fixture's poses are too undecided for the option's own gate: min_decided 0; no search about a second
        # centre - its share is ranked over both halves, a pooled search setting, not this test's subject)
        kw = dict(anneal_basins=dict(at=(2, 3, 4), alt_cache=True, min_decided=0.0, min_shared=0.0, far_frac=0.0))
        arm = arm[:-len("_annealed")]
    one = arm == "half_two_stays"
    if not one:
        evidence = lambda h, change: 100.0 if (h == 1 and change) else 0.0       # noqa: E731
    else:
        evidence = lambda h, change: 100.0 if (h == 0 or not change) else 0.0    # noqa: E731
    runs = []
    bad = _half_one_differs(setup, monkeypatch, "fixed", membrane="auto, the decision live", threshold=50.0,
                            evidence=evidence, extra=kw, alt_cpu=annealed, own_noise=not annealed, runs=runs)[0]
    assert bad == [], bad
    a, b = runs
    assert a["membrane"]["detected_halves"] == [one, one] and b["membrane"]["detected_halves"] == [one, not one], \
        (a["membrane"], b["membrane"])
    assert any(ka[1] != kb[1] for ka, kb in zip(a["bands"], b["bands"])), (a["bands"], b["bands"])   # half 2 moved
    assert any(k[0] != k[1] for k in b["bands"]), b["bands"]      # (two bands searched in the second run)
    # the two passes really searched in the two bands, each keeping its own half: half 1's pass in half 1's band
    k1 = {k_[0] for k_ in b["bands"]}
    k2 = {k_[1] for k_ in b["bands"]}
    two = {(h_, k_) for h_, k_, _ in b["searched"] if h_ is not None}
    assert {h_ for h_, _ in two} == {0, 1}, b["searched"]
    assert all(k_ in (k1 if h_ == 0 else k2) for h_, k_ in two), (two, b["bands"])
    assert any(k_ not in k1 for h_, k_ in two if h_ == 1), (two, b["bands"])
    if annealed:                # (the kept-insertion path ran - per-half band, reset and rebuild; on this small set every
        #                         row moves past alt_tol between the passes, so no kept row is reused)
        assert all(any("alt_rows" in e_ for e_ in r["anneal"]) for r in runs), [r["anneal"] for r in runs]


def test_each_half_map_start_is_scaled_on_its_own_half_set(monkeypatch):
    """A start of two half maps (Refine3D / LocalRefine continued from a refinement): each half map's scale is fitted
    on its own half set's particles alone (refinecore.half_scales) - one fit of the merged map on both half sets'
    particles put half 2's images and map into half 1's start. Half 2's images, poses or map changed (each alone):
    half 1's scaled start is bit-identical and half 2's is not; two half maps without the rows' half sets are
    refused."""
    import numpy as np
    from celeris import jobs as J
    from celeris import refinecore as rc
    n = 40
    g = torch.Generator().manual_seed(3)
    data = torch.randn(n + 100, generator=g)                          # per image (idx: image numbers, not rows)

    def fit(clf, idx, A, t, vol, b, res_a, n=None, k_lo=2.0):        # (a scale that reads images, poses and map)
        ii = torch.as_tensor(idx).long()
        return float(1.0 + 0.1 * data[ii].mean() + 0.01 * A.mean() + 0.01 * t.mean() + 0.001 * vol.sum())
    monkeypatch.setattr(J, "_scale_to_data", fit)
    idx = torch.arange(n).flip(0) + 100                               # (rows -> images: not the identity)
    half = np.arange(n) % 2
    two = torch.as_tensor(half == 1)
    A0, t0 = torch.randn(n, 3, 3, generator=g), torch.randn(n, 2, generator=g)
    h1, h2 = torch.ones(8, 8, 8), 2 * torch.ones(8, 8, 8)
    quiet = lambda *a: None                                          # noqa: E731

    def start(A, t, h2_):
        return rc.scale_start(None, idx, A, t, 0.5 * (h1 + h2_), 8, 10.0, log=quiet, halves=[h1, h2_], half=half)[1]
    a1, a2 = start(A0, t0, h2)
    d0 = data.clone()
    data[idx[two]] += 5.0                                             # half 2's images
    b1, b2 = start(A0, t0, h2)
    data.copy_(d0)
    A1, t1 = A0.clone(), t0.clone()
    A1[two] += 1.0
    t1[two] += 3.0                                                    # half 2's poses
    c1, c2 = start(A1, t1, h2)
    e1, e2 = start(A0, t0, 3 * torch.ones(8, 8, 8))                   # half 2's map
    for x1, x2 in ((b1, b2), (c1, c2), (e1, e2)):
        assert torch.equal(a1, x1) and not torch.equal(a2, x2)
    with pytest.raises(ValueError, match="half set"):
        rc.scale_start(None, idx, A0, t0, h1, 8, 10.0, log=quiet, halves=[h1, h2])
    # the callers that start from two half maps hand over the rows' half sets
    for mod, pat in (("jobs_refine3d", r"rc\.scale_start\([^)]*halves0[^)]*half=None if halves0 is None else half\)"),
                     ("subtract", r"rc\.half_scales\(clf, idx, A, t, hm_, half,")):
        src = open(os.path.join(ROOT, "celeris", mod + ".py")).read()
        assert len(re.findall(pat, src, re.S)) == (2 if mod == "jobs_refine3d" else 1), mod

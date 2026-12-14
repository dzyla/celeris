# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoPolish's image-warp estimator beyond 3 x 3 square grids (CPU-capable): the warp_grid ladder up to M's 6 x 4,
per-half-set fields (warp_halves: gold standard), the other half map as the reference (warp_reference), the field the
job holds (summary image_field, data/jNNN_image_field.npz)."""

import math

import numpy as np
import pytest
import torch

from celeris import tomo_warp as tw
from celeris import tomo_ctfrefine as tc


def _terms(xy, shape, d_true, seed=0, noise=0.0, nk=1500):
    """TiltTerms of particles whose images sit d_true (n, 2) Å from where the model puts them (as test_tomo_warp)."""
    rng = np.random.default_rng(seed)
    k = rng.uniform(-1 / 6, 1 / 6, (nk, 2))
    k = k[np.hypot(*k.T) > 1 / 40]
    m2 = rng.uniform(0.5, 1.5, (len(xy), len(k)))
    ph = 2 * np.pi * (d_true @ k.T)
    G = m2 * np.exp(1j * ph) + noise * (rng.normal(size=m2.shape) + 1j * rng.normal(size=m2.shape))
    t = lambda a: torch.as_tensor(np.asarray(a))
    return tw.TiltTerms(t(G.astype(np.complex64)), t(m2.sum(1).astype(np.float32)), t(k[:, 0].astype(np.float32)),
                        t(k[:, 1].astype(np.float32)), xy, shape)


def _about(d):
    return d - d.mean(0)


def test_grid_ladder():
    """warp_grid's ladder: "3x3" is the square ladder TomoPolish fitted before; "6x4" climbs both axes in proportion
    to M's 6 x 4; "auto" puts 6 nodes along the image's longer side. Bad specifications are refused."""
    assert tw.grid_ladder("3x3", (100, 100)) == [1, 2, 3]
    assert tw.grid_ladder("6x4", (100, 100)) == [1, 2, (3, 2), (4, 3), (5, 4), (6, 4)]
    assert tw.grid_ladder("auto", (5760, 4092))[-1] == (4, 6)                # (ny, nx): taller than wide
    assert tw.grid_ladder("auto", (4092, 5760))[-1] == (6, 4)
    assert tw.grid_label((6, 4)) == "6x4" and tw.grid_label(3) == "3"

    class S:
        warp_grid, warp_reference, warp_halves, tilt_rotation, joint_defocus = "9x4", "own", False, False, False
        motion, volume_warp = False, ""

    def refuse(m):
        raise ValueError(m)
    with pytest.raises(ValueError):
        tc.check_warp_settings(S, refuse)
    S.warp_grid, S.warp_reference = "6x4", "theirs"
    with pytest.raises(ValueError):
        tc.check_warp_settings(S, refuse)
    S.warp_reference, S.warp_halves, S.tilt_rotation = "other", True, True
    with pytest.raises(ValueError):
        tc.check_warp_settings(S, refuse)
    S.tilt_rotation = False
    tc.check_warp_settings(S, refuse)
    # the other half's map with motion or a volume warp: those would be fitted against the other half's data
    for extra in (dict(motion=True), dict(volume_warp="auto")):
        for k, v in extra.items():
            setattr(S, k, v)
        with pytest.raises(ValueError, match="not be independent"):
            tc.check_warp_settings(S, refuse)
        S.motion, S.volume_warp = False, ""
    S.warp_reference = "own"
    S.volume_warp = "auto"
    tc.check_warp_settings(S, refuse)                       # (own + volume warp: as before)
    # a job made before warp_grid / warp_halves / warp_reference runs as it did
    old = tc.TomoPolishSettings.migrate(dict(max_grid=3), 1)
    assert old["warp_grid"] == "" and old["warp_halves"] is False and old["warp_reference"] == "own"
    # per-particle motion: on by default since settings version 3; a job made before keeps it off, one that asked for
    # it keeps it on, and a preset saved before that never named it leaves today's default in place
    from celeris import jobpresets, jobspec
    assert tc.TomoPolishSettings().motion is True and tc.TomoPolishSettings.VERSION >= 3   # (4: confirm_shifts by a random split)
    assert tc.TomoPolishSettings.migrate(dict(max_grid=3), 2)["motion"] is False
    assert tc.TomoPolishSettings.migrate(dict(max_grid=3, motion=True), 2)["motion"] is True
    assert "motion" not in tc.TomoPolishSettings.migrate(dict(max_grid=3), 3)

    class Job:
        params = dict(max_grid=3, settings_version=2)
    assert jobspec.settings_of(Job, tc.TomoPolishSettings).motion is False
    Job.params = dict(max_grid=3, settings_version=3)
    assert jobspec.settings_of(Job, tc.TomoPolishSettings).motion is True
    chk = jobpresets.check(dict(type="TomoPolish", name="old", values=dict(max_grid=2), version=2))
    assert "motion" not in chk["values"] and chk["values"]["max_grid"] == 2, chk


def _bent(xy, shape, amp=6.0):
    """A field with two bends along x and one along y, zero mean: a 3 x 3 spline cannot hold it, a 6 x 4 one can
    nearly."""
    u = xy[:, 0] / (shape[1] - 1)
    v = xy[:, 1] / (shape[0] - 1)
    d = np.c_[amp * np.sin(2.5 * np.pi * u) * (1 - v), amp * np.cos(1.5 * np.pi * v) * u]
    return d - d.mean(0)


def test_ladder_fits_a_field_finer_than_3x3():
    """A field with two bends across the image: the square ladder to 3 x 3 leaves most of it; the 6 x 4 ladder
    (warp_grid) keeps a finer grid by held-out particles and recovers it to < 30 % of its rms; the old ladder's result
    stays on square grids <= 3 when no ladder is given (it stops at the first grid that does not gain)."""
    rng = np.random.default_rng(3)
    n, shape = 1500, (800, 1200)
    xy = np.c_[rng.uniform(0, shape[1], n), rng.uniform(0, shape[0], n)]
    d = _bent(xy, shape)
    tt = _terms(xy, shape, d, noise=8.0)
    ho = tw.holdout_split(np.arange(n) % 2)
    sq = tw.fit_field(tt, ho, max_grid=3, sigma_a=10.0)
    fine = tw.fit_field(tt, ho, max_grid=3, sigma_a=10.0, ladder=tw.grid_ladder("6x4", shape))
    e_sq = np.sqrt(((tw.displacements(tt, sq["n"], sq["V"]) - d) ** 2).sum(1).mean())
    e_fine = np.sqrt(((tw.displacements(tt, fine["n"], fine["V"]) - d) ** 2).sum(1).mean())
    rms = np.sqrt((d ** 2).sum(1).mean())
    assert tw.grid_size(fine["n"]) >= 12, fine["gains"]                   # at least (4, 3)
    assert e_fine < 0.3 * rms and e_fine < 0.6 * e_sq, (e_fine, e_sq, rms, fine["n"], sq["n"])
    assert set(sq["gains"]) <= {1, 2, 3} and sq["n"] in (1, 2, 3)


def test_halves_fit_their_own_fields():
    """warp_halves: each half set's field comes from its own particles alone. Two half sets displaced by opposite
    fields: a joint fit (both halves, as before) finds about their mean (nothing), each half's own fit finds its own
    field, and the halves' disagreement shows (each field scored on the other half's particles loses; halves r < 0),
    while each half is still confirmed by its own held-out particles.
    With the same field in both, the halves agree (r > 0.9) and each gains on the other's particles."""
    rng = np.random.default_rng(5)
    n, shape = 1200, (800, 1200)
    xy = np.c_[rng.uniform(0, shape[1], n), rng.uniform(0, shape[0], n)]
    half = np.arange(n) % 2
    f = np.c_[4.0 * (2 * xy[:, 0] / shape[1] - 1), -3.0 * (2 * xy[:, 1] / shape[0] - 1)]
    d = np.where(half[:, None] == 0, f, -f)
    tt = _terms(xy, shape, d, noise=6.0)
    ho = tw.holdout_split(half)

    class S:
        warp_sigma_a, max_shift_a, confirm_shifts = 10.0, 20.0, False
    joint = tw.fit_field(tt, ho, max_grid=3)
    dj = tw.displacements(tt, joint["n"], joint["V"])
    res, dh, cg, ag = tc._fit_halves(tt, ho, half, 3, None, S)
    rms = lambda a: float(np.sqrt((a ** 2).sum(1).mean()))
    assert rms(dh - d) < 0.25 * rms(d), (rms(dh - d), rms(d))
    assert rms(dj - d) > 0.8 * rms(d)
    assert ag[0] / math.sqrt(ag[1] * ag[2]) < -0.8 and all(g < 0 for g in cg), (ag, cg)
    assert res["confirmed"]          # each half gains on its own held-out particles (cross gains: a report)
    same = _terms(xy, shape, f, noise=6.0, seed=1)
    res2, dh2, cg2, ag2 = tc._fit_halves(same, ho, half, 3, None, S)
    assert ag2[0] / math.sqrt(ag2[1] * ag2[2]) > 0.9 and all(g > 0 for g in cg2) and res2["confirmed"], (ag2, cg2)
    assert rms(dh2 - f) < 0.25 * rms(f)


def test_halves_confirm_by_own_particles():
    """confirm_shifts with warp_halves: each half set keeps or drops its field by its OWN held-out particles. Half
    set 1's particles carry a field, half set 2's the opposite one: each half keeps its own field (before, both were
    dropped because each field lost on the other half's particles - a choice made with the other half's data). A
    half set with too few particles in the tilt keeps none and is recorded as why "halves", not "no_gain"."""
    rng = np.random.default_rng(7)
    n, shape = 1200, (800, 1200)
    xy = np.c_[rng.uniform(0, shape[1], n), rng.uniform(0, shape[0], n)]
    half = np.arange(n) % 2
    f = np.c_[5.0 * (2 * xy[:, 0] / shape[1] - 1), -4.0 * (2 * xy[:, 1] / shape[0] - 1)] + [3.0, -2.0]
    d = np.where(half[:, None] == 0, f, -f)
    tt = _terms(xy, shape, d, noise=6.0, seed=2)
    ho = tw.holdout_split(half)

    class S:
        warp_sigma_a, max_shift_a, confirm_shifts = 10.0, 20.0, True
    res, dh, cg, ag = tc._fit_halves(tt, ho, half, 3, None, S)
    rms = lambda a: float(np.sqrt((a ** 2).sum(1).mean()))
    assert all(g < 0 for g in cg), cg                           # (each field loses on the other half)
    assert rms(dh - d) < 0.25 * rms(d), rms(dh - d)
    assert res["confirmed"] and res["why"] == ""
    few = half.copy()
    few[np.flatnonzero(half == 1)[5:]] = 0                       # half set 2: 5 particles
    res2, dh2, _, _ = tc._fit_halves(tt, ho, few, 3, None, S)
    assert res2["why"] == "halves" and not res2["confirmed"]
    assert not np.any(dh2[few == 1])
    mid = half.copy()                                           # half set 2: 15 particles, too few for a held-out
    mid[np.flatnonzero(half == 1)[15:]] = 0                     # set (round(0.2 x 15) = 3 < 5): not tested
    res3, dh3, _, _ = tc._fit_halves(tt, ho, mid, 3, None, S)
    assert res3["why"] == "halves" and res3["kept"] == [True, False] and not np.any(dh3[mid == 1]), res3


def test_image_field_summary_per_half_means(tmp_path):
    """image_field with warp_halves: fitted_rms_a is about each (tilt, half set)'s mean, so two half sets whose fields
    are different constant shifts (a frame difference between the half maps) read as no field, and the difference
    shows as half_mean_difference_rms_a; halves_independent is true for own, false for other or a shared field."""
    from types import SimpleNamespace
    rng = np.random.default_rng(0)
    T, per = 3, 40
    rows = np.repeat(np.arange(T), per)
    pid = np.tile(np.arange(per), T)
    half = np.arange(per) % 2
    field = np.where(half[pid][:, None] == 0, [2.0, 0.0], [-2.0, 0.0]) + 0.0 * rng.normal(size=(T * per, 2))
    S = SimpleNamespace(tilt_row=rows, pid=pid, half=half, img_uid=pid, img_tilt_uid=rows)
    job = SimpleNamespace(name="t", out=lambda name: str(tmp_path / name))
    fitted = np.ones(T, bool)
    o = tc._image_field_summary(None, job, S, field, np.zeros_like(field), fitted, True, False, np.ones(3), [], print)
    assert o["fitted_rms_a"] < 1e-6 and abs(o["half_mean_difference_rms_a"] - 4.0) < 1e-6, o
    assert o["half_shift_median_a"] == [2.0, 2.0] and o["halves_independent"] is True
    o2 = tc._image_field_summary(None, job, S, field, np.zeros_like(field), fitted, True, True, np.ones(3), [], print)
    o3 = tc._image_field_summary(None, job, S, field, np.zeros_like(field), fitted, False, False, None, [], print)
    assert o2["halves_independent"] is False and o3["halves_independent"] is False
    assert abs(o3["fitted_rms_a"] - 2.0) < 1e-6                 # (a shared field: about the tilt's mean)


def _cut_errors(tp, true, warped, tr):
    """Per half set (the extraction's own subset column): median |cut shift - true field| (Å) at the warped tilts'
    images of extraction tp; true[t](x_px, y_px, half) -> (dx, dy) Å."""
    half_of = dict(zip(np.asarray(tp.particles["uid"]).tolist(), np.asarray(tp.particles["subset"]).tolist()))
    tu = np.asarray(tp.ts_set.tilts["tilt_uid"])
    ang = np.asarray(tp.ts_set.tilts["tilt_deg"])
    row = np.array([int(np.argmin(np.abs(ang - a))) for a in tr.TILTS])
    e = {1: [], 2: []}
    for t in warped:
        k = np.flatnonzero(tp.tilts["tilt_uid"] == tu[row[t]])
        sh = np.c_[tp.tilts["shift_dx_a"][k], tp.tilts["shift_dy_a"][k]]
        xy = np.c_[tp.tilts["x_px"][k], tp.tilts["y_px"][k]] - sh / 4.0
        h = np.array([half_of[int(u)] for u in tp.tilts["uid"][k]])
        err = np.hypot(*(sh - np.stack(true[t](xy[:, 0], xy[:, 1], h), 1)).T)
        for hh in (1, 2):
            e[hh].append(err[h == hh])
    return {hh: float(np.median(np.concatenate(v))) for hh, v in e.items()}


def test_polish_warp_halves_end_to_end(tmp_path, monkeypatch):
    """TomoPolish warp_halves on simulated tilt series whose four warped tilts hold a field shared by both half sets
    (linear, +-5 Å at the edges: an image warp) plus one that differs between them (half set 1's particles moved by
    +4 Å along the image x, half set 2's by -4 Å; the half sets interleaved), so that no single field fits both:
    one joint field would leave each half 4 Å off. Each half set's field is fitted from its own particles, the
    tilt series keeps its input's shifts and warp (the fields are per image, in ishifts/), and TomoExtract with
    tilts = the job cuts EACH half set at its own field. A second round - a refinement of those particles, then an
    extraction with picks = it and tilts = the polish - cuts at them through the carried shifts and does not warn;
    with local_shifts off it warns. warp_reference other with the 6 x 4 ladder runs, records halves_independent
    false and warns. On a base tilt series that already holds a warp (a default TomoPolish), warp_halves keeps that
    warp and the extraction cuts at both. A failing check of the positions never fails an extraction."""
    import test_tomo_refine as tr
    from celeris import tomojobs
    from celeris.tomo_extract import TomoParticles
    from celeris.tomo_io import TiltSeriesSet
    monkeypatch.setattr(tr, "APIX", 4.0)
    size, spacing = 400, 44
    im = size + 32
    warped = [3, 11, 19, 26]
    lin = lambda x, y: (5.0 * (2 * np.asarray(x) / (im - 1) - 1), -5.0 * (2 * np.asarray(y) / (im - 1) - 1))
    A = tr.tilt_matrices(np.zeros(len(tr.TILTS)), tr.TILTS, np.full(len(tr.TILTS), tr.PSI))
    order = np.argsort(np.abs(tr.TILTS), kind="stable")
    sgn = {1: 4.0, 2: -4.0}

    def motion(X0, pre):                                 # half set 1 (even index) +4 Å, half set 2 -4 Å along x
        t = int(order[int(round(pre / 3.0))])
        if t not in warped:
            return np.zeros((len(X0), 3))
        s_ = np.where(np.arange(len(X0)) % 2 == 0, sgn[1], sgn[2])
        return s_[:, None] * A[t][0][None]
    true = {t: (lambda x, y, h: (lin(x, y)[0] + np.where(np.asarray(h) == 1, sgn[1], sgn[2]), lin(x, y)[1]))
            for t in warped}
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=4, noise=0.5, spacing=spacing, size=size,
                                           warp={t: lin for t in warped}, motion=motion)
    halves = np.arange(len(X)) % 2 + 1
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, halves)
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    t4 = TiltSeriesSet.load(P, j4.id)
    sett = dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0, layout="series", dtype="float32")
    pol = dict(max_res_a=8.5, min_particles=10, motion=False)     # (the warp fields alone)
    # own reference, square ladder to 3: each half set cut at its own field
    j5 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(pol, warp_halves=True, warp_grid="3x3"))
    s5 = reg["TomoPolish"].run(P, j5)
    f = s5["image_field"]
    assert f["held"].startswith("per image") and f["halves_independent"] is True, f
    assert 6.0 < f["half_mean_difference_rms_a"] * math.sqrt(31 / 4) < 10.0, f   # 8 Å on the 4 warped tilts
    assert s5["tilts_shifted_halves"][0] >= 4 and s5["tilts_shifted_halves"][1] >= 4, s5
    assert P.job(j5.id).find("polish.png")
    t5 = TiltSeriesSet.load(P, j5.id)
    for c in ("x_shift_a", "y_shift_a"):                        # the tilt series as its input
        assert np.allclose(t5.column(c), t4.column(c))
    assert "polish_grid_h2" in t5.tilts and not np.any(np.nan_to_num(t5.column("warp_n", default=0.0)))
    z = P.table(P.job(j5.id), "ishifts").read()
    assert "fx_a" in z and np.abs(np.asarray(z["fx_a"])).max() > 3.0
    assert tw.motion_job(P, j5.id, j4.id) is not None
    j6 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id, tilts=j5.id), sett)
    s6 = reg["TomoExtract"].run(P, j6)
    assert not any("does not apply" in w for w in s6.get("warnings", []))
    err = _cut_errors(TomoParticles.load(P, j6.id), true, warped, tr)
    assert err[1] < 1.5 and err[2] < 1.5, err                   # (one joint field: ~4 Å each)
    # local_shifts off: the per-half fields are not applied, and the extraction says so
    j7 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id, tilts=j5.id), dict(sett, local_shifts=False))
    s7 = reg["TomoExtract"].run(P, j7)
    assert any("does not apply" in w and "local_shifts is off" in w for w in s7.get("warnings", [])), s7
    # a second round: a refinement of the polished particles, then picks = it with tilts = the polish
    r2 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j6.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, r2)
    e2 = tomojobs.new_job(P, "TomoExtract", dict(picks=r2.id, tilts=j5.id), sett)
    s_e2 = reg["TomoExtract"].run(P, e2)
    assert not any("does not apply" in w for w in s_e2.get("warnings", [])), s_e2
    err = _cut_errors(TomoParticles.load(P, e2.id), true, warped, tr)
    assert err[1] < 1.5 and err[2] < 1.5, err
    e3 = tomojobs.new_job(P, "TomoExtract", dict(picks=r2.id, tilts=j5.id), dict(sett, local_shifts=False))
    s_e3 = reg["TomoExtract"].run(P, e3)
    assert any("does not apply" in w and "local_shifts is off" in w for w in s_e3.get("warnings", [])), s_e3
    # the check failing (a refinement that cannot be read, say) is logged, never fails the extraction
    def broken(*a, **k):
        raise KeyError("no such job")
    monkeypatch.setattr(tw, "unapplied_fields", broken)
    e4 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id, tilts=j5.id), sett)
    assert reg["TomoExtract"].run(P, e4)["particles"] > 0
    monkeypatch.undo()
    monkeypatch.setattr(tr, "APIX", 4.0)
    # the other half map as reference: runs, labelled not gold standard
    j8 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(pol, warp_halves=True, warp_grid="6x4",
                                                                     warp_reference="other"))
    s8 = reg["TomoPolish"].run(P, j8)
    assert s8["image_field"]["halves_independent"] is False
    assert any("not a gold-standard" in w for w in s8.get("warnings", []))
    # a base that already holds a warp: kept in the tilt series, the per-half fields on top of it
    j9 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(pol, max_grid=2))
    reg["TomoPolish"].run(P, j9)
    t9 = TiltSeriesSet.load(P, j9.id)
    assert np.nan_to_num(t9.column("warp_n", default=0.0)).max() >= 2
    j10 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id, tilts=j9.id), dict(pol, warp_halves=True,
                                                                                    warp_grid="3x3"))
    s10 = reg["TomoPolish"].run(P, j10)
    t10 = TiltSeriesSet.load(P, j10.id)
    for c in ("x_shift_a", "y_shift_a"):
        assert np.allclose(t10.column(c), t9.column(c))
    r9 = tw.read_warp(t9, np.arange(len(t9.tilts["ts"])))
    r10 = tw.read_warp(t10, np.arange(len(t10.tilts["ts"])))
    assert all((a is None and b is None) or (a[0] == b[0] and np.allclose(a[1], b[1], atol=1e-4))
               for a, b in zip(r9, r10))
    assert s10["image_field"]["base_rms_a"] > 0.5
    j11 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id, tilts=j10.id), sett)
    reg["TomoExtract"].run(P, j11)
    err = _cut_errors(TomoParticles.load(P, j11.id), true, warped, tr)
    assert err[1] < 1.5 and err[2] < 1.5, err

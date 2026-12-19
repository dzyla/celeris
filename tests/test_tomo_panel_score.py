# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The tomography panel's scorers (scripts/tomo_panel_score.py) against known answers: a deposited tomogram made from
ours by a known orientation, voxel size, box and shift; point sets moved by a known orientation and translation;
matching counts on hand-made sets."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import tomo_panel_score as ps  # noqa: E402


def _blobs(shape, apix, n=60, seed=0):
    """A volume (z, y, x) of Gaussian blobs (sigma 60 Å) at random centres (Å about the centre, x y z)."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    c = np.stack([rng.uniform(-0.4, 0.4, n) * nx, rng.uniform(-0.4, 0.4, n) * ny, rng.uniform(-0.35, 0.35, n) * nz], 1) * apix
    z, y, x = [(np.arange(m) - m // 2) * apix for m in shape]
    v = np.zeros(shape, np.float32)
    for p in c:
        v += np.exp(-((x[None, None, :] - p[0]) ** 2 + (y[None, :, None] - p[1]) ** 2 + (z[:, None, None] - p[2]) ** 2)
                    / (2 * 60.0 ** 2)).astype(np.float32)
    return v, c


@pytest.mark.parametrize("swap,flips", [(False, (1, 1, 1)), (False, (1, -1, -1)), (True, (1, 1, -1)), (False, (-1, 1, 1))])
def test_register_volumes_recovers_orientation_and_points(swap, flips):
    """Ours 40 x 96 x 128 at 20 Å; the 'deposited' tomogram = ours re-oriented, binned to 40 Å voxels and padded to
    another box: the orientation (hence the mirror flag) is found, and known points map back within a voxel."""
    apix = 20.0
    ours, cen = _blobs((40, 96, 128), apix)
    dep_full = ps.orient(ours, swap, flips)
    dep = ps.binned(np.ascontiguousarray(dep_full), 2)                     # 40 Å voxels
    dep = ps.pad_to(dep, (dep.shape[0] + 4, dep.shape[1] + 6, dep.shape[2] + 2))   # another box (centre kept)
    r = ps.register_volumes(ours, apix, dep, 40.0, voxel_a=40.0)
    assert r["mirror"] == (not ps.proper(swap, flips))
    assert r["cc"] > 0.5 and (r["improper_cc"] if ps.proper(swap, flips) else r["proper_cc"]) < 0.5 * r["cc"]
    # the blob centres as deposited voxels (x y z): ours (Å about the centre) -> our voxels -> oriented -> binned -> padded
    nz, ny, nx = ours.shape
    vox = np.stack([cen[:, 0] / apix + nx // 2, cen[:, 1] / apix + ny // 2, cen[:, 2] / apix + nz // 2], 1)
    o = ps.orient_points(vox, ours.shape, swap, flips)                       # voxels of dep_full
    b = ps.vox_to(o, apix, 40.0)                                             # voxels of the binned volume
    sh = np.array(ps.binned(np.ascontiguousarray(dep_full), 2).shape)[::-1]  # x y z sizes
    padded = b - sh // 2 + np.array(dep.shape)[::-1] // 2
    back = r["map"](padded)
    err = np.linalg.norm(back - cen, axis=1)
    assert np.median(err) < 25.0, np.median(err)


def test_register_volumes_rectangular_against_square_box():
    """A rectangular tomogram (x 128 > y 64, the tilt axis along y) against a deposited one turned 90 degrees in plane
    (swap + a flip, a proper rotation) in a box of other proportions: found as a proper turn (no mirror)."""
    apix = 20.0
    ours, _ = _blobs((32, 64, 128), apix, seed=3)
    dep = ps.orient(ours, True, (1, 1, -1))                                  # 128 (y) x 64 (x): turned in plane
    r = ps.register_volumes(ours, apix, np.ascontiguousarray(dep), apix, voxel_a=40.0)
    assert r["swap"] and not r["mirror"] and r["cc"] > 0.5


def test_match_one_to_one():
    picks = np.array([[0, 0, 0], [5, 0, 0], [100, 0, 0], [300, 0, 0]], float)
    truth = np.array([[2, 0, 0], [101, 0, 0], [400, 0, 0]], float)
    n, hit = ps.match(picks, truth, 20.0)
    assert n == 2 and hit.tolist() == [True, False, True, False]   # [0] and [5] both near truth[0]: one pair only
    assert ps.match(picks[:0], truth, 20.0)[0] == 0


def test_register_points_known_move_and_chance():
    """Our picks = the deposited points turned by an axis-aligned proper orientation, shifted by (300, -200, 50) Å,
    jittered by 15 Å, 20 % of the points missing and 30 % extra false picks: the orientation is found, the share of
    matches is the share kept, and the x-mirrored control matches few."""
    rng = np.random.default_rng(1)
    T = np.stack([rng.uniform(-4000, 4000, 400), rng.uniform(-3000, 3000, 400), rng.uniform(-800, 800, 400)], 1)
    swap, f = True, (1, -1, 1)
    moved = ps.orient_vector(T, swap, f) + np.array([300.0, -200.0, 50.0])
    keep = rng.random(len(T)) > 0.2
    P = np.concatenate([moved[keep] + rng.normal(0, 15, (int(keep.sum()), 3)),
                        np.stack([rng.uniform(-4000, 4000, 120), rng.uniform(-3000, 3000, 120), rng.uniform(-800, 800, 120)], 1)])
    r = ps.register_points(T, P, radius_a=100.0)
    assert (r["swap"], tuple(r["flips_zyx"])) == (swap, f) and not r["mirror"]
    assert abs(r["share"] - keep.mean()) < 0.05
    assert r["chance_matched"] < 0.15 * r["matched"]
    err = np.linalg.norm(r["map"](T[keep]) - moved[keep], axis=1)
    assert np.median(err) < 15.0


def test_pick_scores_known_counts():
    T = np.array([[i * 500.0, 0, 0] for i in range(10)])
    P = np.concatenate([T[:6] + 10.0, [[0, 3000.0, 0], [0, 6000.0, 0]]])    # 6 true, 2 false
    s = np.array([9, 8, 7, 6, 5, 4, 3, 2], float)
    keep = s >= 4                                                            # the 6 true ones kept
    r = ps.pick_scores(P, s, keep, T, 100.0)
    assert r["kept"] == 6 and r["r100"]["matched"] == 6
    assert r["r100"]["recall"] == 0.6 and r["r100"]["precision"] == 1.0
    assert r["best_f1"]["n"] == 6 and r["best_f1"]["f1"] == 0.75


def test_fsc_crossing_identical_and_noise():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(32, 32, 32))
    m = ps.soft_sphere(32, 2.0, 25.0)
    c = ps.fsc_curve(a, a, m)
    assert np.allclose(c[1:], 1.0)
    assert ps.crossing_a(c, 32, 2.0, 0.5) == 4.0                              # never below: Nyquist
    c2 = ps.fsc_curve(a, rng.normal(size=a.shape), m)
    assert ps.crossing_a(c2, 32, 2.0, 0.5) > 16.0


def test_map_scores_mask_on_our_grid():
    """mask_on_ours: the deposited map (ours moved by a known 3-voxel shift) is aligned onto ours and the FSC taken in a
    mask on our grid: identical content -> FSC 0.5 at Nyquist in our hand, far coarser in the mirrored one."""
    n, apix = 16, 9.0          # (the orientation search of both hands x both searches costs minutes on a CPU at 40^3)
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(n, n, n)).astype(np.float32)
    ref *= ps.soft_sphere(n, apix, 54.0)
    ours = np.roll(ref, (3, 0, -2), axis=(0, 1, 2))
    mask = np.roll(ps.soft_sphere(n, apix, 45.0), (3, 0, -2), axis=(0, 1, 2))
    out = ps.map_scores(ours, apix, ref, apix, 90.0, mask=mask, mask_apix=apix, log=lambda *a: None,
                        mask_on_ours=True)
    assert out["better_hand"] == "as_is"
    assert out["as_is"]["fsc05_a"] <= 2 * apix + 1e-6
    assert out["flipped"]["fsc05_a"] > 4 * apix


def test_answer_of_part_of_the_particle_scored_in_its_own_mask():
    """A deposited map holding only the particle's shell (EMD-73070: the capsid, its interior flat) against a map of the
    whole particle (shell + a different interior): in the sphere the interior dominates and FSC 0.5 never comes
    (the Sf6 template itself read 605 A); answer_body scores it in the deposited map's own mask, where the two agree."""
    n, apix = 48, 6.0
    rng = np.random.default_rng(5)
    g = (np.arange(n) - n // 2) * apix
    r = np.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    tex = np.fft.ifftn(np.fft.fftn(rng.normal(size=(n, n, n))) * np.exp(-(np.fft.fftfreq(n)[:, None, None] ** 2 +
          np.fft.fftfreq(n)[None, :, None] ** 2 + np.fft.fftfreq(n)[None, None, :] ** 2) / (2 * 0.12 ** 2))).real
    tex = (tex - tex.mean()) / tex.std()
    shell = ((r > 90) & (r < 120)) * (2.0 + tex)
    inner = (r < 85) * 3.0 * np.roll(tex, 7, axis=0)
    answer = shell.astype(np.float32)
    ours = (shell + inner).astype(np.float32)
    same = lambda mov, ref, apix, **k: dict(aligned=mov, score=1.0, angle_deg=0.0)      # (the maps share a frame)
    body = ps.map_scores(ours, apix, answer, apix, 220.0, log=lambda *a: None, answer_body=True, align=same)
    sph = ps.soft_sphere(n, apix, 0.6 * 220.0)
    plain = ps.crossing_a(ps.fsc_curve(ours.astype(np.float64), answer.astype(np.float64), sph), n, apix, 0.5)
    assert body["better_hand"] == "as_is", body
    assert body["as_is"]["fsc05_a"] < 3 * apix, body
    assert plain > 2 * body["as_is"]["fsc05_a"], (plain, body)


def test_best_alignment_keeps_the_search_that_fits():
    """best_alignment tries the sphere search and the search without a mask and keeps the result that correlates
    better with the reference in the sphere (10988: the sphere search alone put an off-centre map 150 deg wrong)."""
    n, apix = 32, 4.0
    rng = np.random.default_rng(2)
    ref = (rng.normal(size=(n, n, n)) * ps.soft_sphere(n, apix, 40.0)).astype(np.float32)
    sph = ps.soft_sphere(n, apix, 40.0)
    calls = []

    def fake(mov, r, a, check_hand, mask, log):                  # the sphere search fails, the other finds it
        calls.append(mask is not None)
        al = np.roll(ref, 5, axis=0) if mask is not None else ref.copy()
        return dict(aligned=al, score=0.5, angle_deg=150.0 if mask is not None else 10.0)
    b = ps.best_alignment(ref, ref, apix, sph, align=fake)
    assert calls == [True, False] and b["search"] == "anywhere" and b["angle_deg"] == 10.0
    assert b["sphere_ncc"] == pytest.approx(1.0)

    def fake2(mov, r, a, check_hand, mask, log):                 # both right: the sphere's (first) is kept
        return dict(aligned=ref.copy(), score=0.9, angle_deg=0.0)
    assert ps.best_alignment(ref, ref, apix, sph, align=fake2)["search"] == "sphere"
    assert ps.sphere_ncc(ref, -ref, sph) == pytest.approx(-1.0)


def test_deposited_picks_only_in_series_we_reconstructed(tmp_path, monkeypatch):
    """The runner's deposited-picks arm (tomo_panel_run.Run.deposited_in_ours) leaves out a series of the tilt set that
    has no tomogram of ours (its movies were missing, so it was never aligned): its picks went to TomoExtract, which
    refused the whole job ("TS_01 is not aligned"; hiv, whose TS_01 / TS_03 have no movies on the cluster)."""
    import types
    import tomo_panel_run as pr
    from celeris import tomoview
    star = tmp_path / "picks.star"
    star.write_text("\ndata_particles\n\nloop_\n_rlnTomoName #1\n_rlnCenteredCoordinateXAngst #2\n"
                    "_rlnCenteredCoordinateYAngst #3\n_rlnCenteredCoordinateZAngst #4\n"
                    "TS_01 1 2 3\nTS_43 4 5 6\nTS_43 7 8 9\n", encoding="utf-8")
    R = pr.Run.__new__(pr.Run)
    R.entry = dict(truth=dict(format="relion_star", picks=str(star)))
    R.reg, R.res, R.prj = {}, {}, types.SimpleNamespace(store=None)
    R.jobs = dict(reconstruct=types.SimpleNamespace(id=4))
    monkeypatch.setattr(tomoview, "tilt_set", lambda P, j: (None, types.SimpleNamespace(
        series=[dict(name="TS_01"), dict(name="TS_43")])))
    monkeypatch.setattr(pr.Run, "_tomograms", lambda self, stage="reconstruct": {"TS_43": {}})
    out = R.deposited_in_ours()
    assert set(out) == {"TS_43"} and len(out["TS_43"]) == 2
    assert "not aligned" in R.res["deposited_picks"]["how"]["TS_01"]


def test_deposited_refinement_searches_every_orientation():
    """The deposited-picks arm's first refinement (drefine2) is the template arm's (same stacks role, preset,
    symmetry, reference) plus a whole-sphere global search: coordinate-only picks come in at identity orientations
    with a tilt prior of 0, and the local preset alone gave a wrong map (10988: 157 A against EMD-51648)."""
    import types
    import tomo_panel_run as pr
    R = pr.Run.__new__(pr.Run)
    R.entry = dict(particle=dict(sym="C1", diameter_a=300.0, template="t.map"))
    R.jobs = {k: types.SimpleNamespace(id=i) for i, k in enumerate(("extract2", "dextract2"), 5)}
    i2, s2, p2 = R.settings("refine2")
    i_d, s_d, p_d = R.settings("drefine2")
    assert i2 == dict(stacks=5) and i_d == dict(stacks=6) and p_d == p2
    assert {k: s_d[k] for k in s2} == s2 and s_d["global_iters"] > 0 and s_d["global_cone_deg"] == 180.0
    assert s_d["sigma_tilt_deg"] == 0.0 and "global_iters" not in s2
    assert set(R.jobs) == {"extract2", "dextract2"} and R.jobs["extract2"].id == 5


def test_pick_scores_leave_out_series_we_did_not_reconstruct(tmp_path, monkeypatch):
    """score_picks counts the deposited picks only of series with a tomogram of ours: hiv's TS_01 / TS_03 (no movies,
    never aligned) had put 11,284 deposited picks into the recall's denominator as misses."""
    import types
    import tomo_panel_run as pr
    from celeris import tomoview
    star = tmp_path / "picks.star"
    rows = "".join(f"TS_01 {x} 0 0\n" for x in range(0, 3000, 300)) + "".join(f"TS_43 {x} 0 0\n" for x in range(0, 1200, 300))
    star.write_text("\ndata_particles\n\nloop_\n_rlnTomoName #1\n_rlnCenteredCoordinateXAngst #2\n"
                    "_rlnCenteredCoordinateYAngst #3\n_rlnCenteredCoordinateZAngst #4\n" + rows, encoding="utf-8")
    xs = np.arange(0, 1200, 300, dtype=float)
    tab = dict(movie=np.ones(4, int), x_a=xs, y_a=np.zeros(4), z_a=np.zeros(4), score=np.ones(4), keep=np.ones(4, bool))
    R = pr.Run.__new__(pr.Run)
    R.entry = dict(truth=dict(format="relion_star", picks=str(star), radius_a=50.0), particle=dict(diameter_a=100.0))
    R.reg, R.res = {}, {}
    R.prj = types.SimpleNamespace(store=types.SimpleNamespace(table=lambda j, n: types.SimpleNamespace(read=lambda: tab)))
    R.jobs = dict(pick=types.SimpleNamespace(id=5), reconstruct=types.SimpleNamespace(id=4))
    monkeypatch.setattr(tomoview, "tilt_set", lambda P, j: (None, types.SimpleNamespace(
        series=[dict(name="TS_01"), dict(name="TS_43")])))
    monkeypatch.setattr(pr.Run, "_tomograms", lambda self, stage="reconstruct": {"TS_43": {}})
    out = R.score_picks()
    assert "not scored" in out["series"]["TS_01"]["note"]
    assert out["total"]["truth"] == 4 and out["total"]["recall"] == 1.0, out["total"]


def test_crossing_below_the_threshold_from_the_first_shell():
    """A curve below the threshold at shell 1 reads as the box, not an extrapolation past it (13069 had 5.6e11 Å)."""
    import tomo_panel_score as ps
    c = np.array([1.0, 0.3, 0.2, 0.1])
    assert ps.crossing_a(c, 100, 2.0, 0.5) == 200.0
    c = np.array([1.0, 0.9, 0.7, 0.3, 0.1])
    assert ps.crossing_a(c, 100, 2.0, 0.5) == round(200 / 2.5, 2)
    assert ps.crossing_a(np.ones(5), 100, 2.0, 0.5) == 4.0


def test_entry_boxes_reach_both_arms():
    """An entry's stated extract2 / extract1 boxes go over the presets in the Celeris arm (template and deposited
    stages) and into the RELION arm's Extract jobs; without them both use the presets' 2 / 256 / 128 and 1 / 384 / 192."""
    import types
    import tomo_panel_relion as tr
    import tomo_panel_run as pr
    e = dict(particle=dict(sym="I", diameter_a=660.0, template="t.map"), extract2=dict(bin=3, box=256, crop=128),
             extract1=dict(bin=2, box=384, crop=192))
    R = pr.Run.__new__(pr.Run)
    R.entry = e
    R.jobs = {k: types.SimpleNamespace(id=i) for i, k in enumerate(("pick", "dpick", "refine2", "polish", "drefine2",
                                                                       "dpolish"), 3)}
    assert R.settings("extract2")[1] == dict(bin=3, box=256, crop=128) == R.settings("dextract2")[1]
    assert R.settings("extract1")[1] == dict(bin=2, box=384, crop=192) == R.settings("dextract1")[1]
    assert R.settings("dextract2")[0] == dict(picks=4)
    b2, b1 = tr.entry_bins(e)
    assert b2 == dict(binning=3, box_size=256, crop_size=128) and b1 == dict(binning=2, box_size=384, crop_size=192)
    assert tr.entry_bins({}) == (tr.BIN2, tr.BIN1)


def test_relion_arm_states_the_images_tilt_axis(tmp_path, monkeypatch):
    """An entry's relion.tilt_axis_for_mdoc maps each mdoc axis to the one a user states at RELION's Import (10988:
    84.7 -> 174.7; 13735's two sessions -174.08 / -154.08 -> -95.92 / -115.92); the deviation is recorded."""
    import tomo_panel_relion as tr
    info = {"J-013": dict(axis=-174.08), "J-014": dict(axis=-174.08), "sllt0041": dict(axis=-154.08)}
    e = dict(relion=dict(tilt_axis_for_mdoc={"-174.08": -95.92, "-154.08": -115.92}))
    notes = []
    R = type("R", (), dict(note=lambda self, k, t: notes.append((k, t))))()
    tr.state_axes(R, e, info)
    assert [v["axis"] for v in info.values()] == [-95.92, -95.92, -115.92]
    assert notes and notes[0][0] == "deviation" and "Import tilt axis" in notes[0][1]
    info2 = {"TS_43": dict(axis=85.3)}
    tr.state_axes(R, {}, info2)
    assert info2["TS_43"]["axis"] == 85.3 and len(notes) == 1


def test_relion_align_job_with_empty_tilt_series_is_caught(tmp_path):
    """RELION 5.0.1's AlignTiltSeries ends "success" when AreTomo2 removed every tilt as dark (the site build without
    code for the GPU it ran on read every tilt as 0) and writes empty per-series stars; the RELION arm's harness
    (scripts/tomo_panel_relion.empty_tilt_series) names those series, so the step fails there and a rerun redoes it."""
    import tomo_panel_relion as tr
    job = tmp_path / "AlignTiltSeries" / "job004"
    (job / "tilt_series").mkdir(parents=True)
    rows = "".join(f"    {n} AlignTiltSeries/job004/tilt_series/{n}.star   300.0   2.7   0.1   3.37   -1   3.37   0.0\n"
                   for n in ("TS_1", "TS_2", "TS_3"))
    (job / "aligned_tilt_series.star").write_text(
        "# version 50001\n\ndata_global\n\nloop_ \n_rlnTomoName #1 \n_rlnTomoTiltSeriesStarFile #2 \n_rlnVoltage #3 \n"
        "_rlnSphericalAberration #4 \n_rlnAmplitudeContrast #5 \n_rlnMicrographOriginalPixelSize #6 \n_rlnTomoHand #7 \n"
        "_rlnTomoTiltSeriesPixelSize #8 \n" + rows + " \n", encoding="utf-8")
    (job / "tilt_series" / "TS_1.star").write_text("", encoding="utf-8")                                  # every tilt removed
    (job / "tilt_series" / "TS_2.star").write_text(
        "# version 50001\n\ndata_TS_2\n\nloop_ \n_rlnMicrographName #1 \n_rlnTomoNominalStageTiltAngle #2 \n"
        "MotionCorr/job002/a.mrc  0.0\nMotionCorr/job002/b.mrc  3.0\n", encoding="utf-8")
    (job / "tilt_series" / "TS_3.star").write_text("# version 50001\n\ndata_TS_3\n\nloop_ \n_rlnMicrographName #1 \n", encoding="utf-8")
    old = os.getcwd()
    os.chdir(tmp_path)                       # (RELION's paths are relative to its project folder)
    try:
        assert tr.empty_tilt_series("AlignTiltSeries/job004/") == ["TS_1", "TS_3"]
    finally:
        os.chdir(old)
    assert tr.empty_tilt_series(str(job)) == ["TS_1", "TS_3"]


def test_answer_placed_once_on_the_template():
    """answer_on_template puts a mirrored, shifted answer onto the template's grid and frame (searching both of the
    answer's hands), and a map in the template's frame then scores against it with no search of its own (10988: an
    arm's own search stopped at 147 deg, FSC 0.5 at 72 A, for a map that matched the answer at 11 A)."""
    n, apix = 16, 8.0          # (the search costs minutes on a CPU at 32^3; the box stays 128 A)
    rng = np.random.default_rng(3)
    tmpl = (rng.normal(size=(n, n, n)) * ps.soft_sphere(n, apix, 36.0)).astype(np.float32)
    k = np.fft.fftfreq(n)
    tmpl = np.fft.ifftn(np.fft.fftn(tmpl) * np.exp(-(k[:, None, None] ** 2 + k[None, :, None] ** 2
                                                      + k[None, None, :] ** 2) / (2 * 0.2 ** 2))).real.astype(np.float32)
    answer = np.ascontiguousarray(np.roll(tmpl[::-1], (2, -1, 0), axis=(0, 1, 2)))
    r = ps.answer_on_template(tmpl, answer, apix, apix, 150.0)
    assert r["answer_flipped"] and r["sphere_ncc"] > 0.9, {k_: v for k_, v in r.items() if k_ not in ("map", "aligned")}
    sph = ps.soft_sphere(n, apix, 0.6 * 150.0)
    s = ps.scores_against_placed(tmpl, r["map"], apix, sph, sph)
    assert s["ncc"] > 0.9 and s["fsc05_a"] <= 4 * apix, s


def test_panel_scripts_name_no_private_paths(monkeypatch):
    """The panel's scripts hold no machine's paths: earlier downloads and AreTomo2 are environment variables with no
    default, refused with what to set when unset (no ~/... paths)."""
    import tomo_panel_build as tb
    monkeypatch.delenv("TOMO_PANEL_HIV", raising=False)
    e = tb.ENTRIES["hiv"]
    with pytest.raises(SystemExit, match="set TOMO_PANEL_HIV"):
        tb.fill("{data}/x", e, "/d")
    monkeypatch.setenv("TOMO_PANEL_HIV", "/somewhere/hiv")
    assert tb.fill("{data}/{series}.mdoc", e, "/d", "TS_01") == "/somewhere/hiv/TS_01.mdoc"
    assert tb.fill("{data}/x", tb.ENTRIES["10045"], "/d") == "/d/data/10045/x"
    monkeypatch.delenv("TOMO_PANEL_CELERIS_RUN", raising=False)
    with pytest.raises(SystemExit, match="TOMO_PANEL_CELERIS_RUN"):
        tb.expand(e["relion"]["frame_via"], series="TS_01")
    import tomo_panel_relion as rl
    monkeypatch.setattr(rl, "ARETOMO2", "")
    with pytest.raises(SystemExit, match="set ARETOMO2"):
        rl.aretomo_wrapper(None)

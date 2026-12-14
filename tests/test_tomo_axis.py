# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The set-wide tilt-axis decision of TomoMotionCtf (tomo_axis; CPU, seconds).

Decision rules on synthetic evidence: a mirrored set (EMPIAR-11983: images at -84.4 deg, mdoc +84.4) is adopted after
two agreeing series, weak series follow it, a series fitted under the other hand is turned at the end, one that clearly
disagrees keeps its own; a set whose mdoc axis is right stays as it is; an anti-transposed set (EMPIAR-10988: -90 -
mdoc) is found; a nominal off by an angle no turn or mirror explains leaves every series its own decision.
Then the job on simulated tilt movies (tomo_sim, mdoc 85 deg, images at -85): the set's axis everywhere, the strips of
the series fitted before the decision fitted again, later series fitted along it from the start; and the CTF-only
rerun on that job (an earlier TomoMotionCtf as input): no movie read, the same axis, a TomoAlign input.

    pytest -q tests/test_tomo_axis.py
"""
import copy
import math

import mrcfile
import numpy as np
import pytest

from celeris import tomo_axis as tx


def ev(nominal, psi_true, lead=0.3, z=8.0, line=None, hand=-1):
    """Evidence of one series: the axis search's best line at psi_true's (or `line`), the candidate lines of the
    nominal scored so that the best leads the others by `lead` of the peak's height; the defocus gradient along
    psi_true at slope / se = z (positive: psi_true agrees with the hand)."""
    best = (psi_true if line is None else line) % 180
    cand = tx.candidate_lines(nominal)
    sc = [1.0 if tx.line_diff(c, best) < 1 else 1.0 - lead - 0.1 * k for k, c in enumerate(cand)]
    a = math.radians(psi_true)
    k = z if hand < 0 else -z                   # se = 1 (sxx 1, residuals 10 over n - 1 = 10)
    e = dict(nominal=nominal, hand=hand, line=best, peak=1.0, median=0.0, z=8.0, cand=[[c, v] for c, v in zip(cand, sc)],
             gradient=dict(gx=k * math.cos(a), gy=k * math.sin(a), rxx=10.0, rxy=0.0, ryy=10.0, sxx=1.0, n=11))
    b = int(np.argmin([tx.line_diff(best, c) for c in cand]))
    if tx.line_diff(best, cand[b]) <= tx.LINE_TOL_DEG and lead >= 0.1:
        e.update(vote=cand[b], weight=min(lead, 1.0))
    return e


def test_hand_z_matches_orient_axis():
    from celeris.tomo_align import orient_axis
    rng = np.random.default_rng(0)
    t = np.arange(-60, 61, 3.0)
    a = math.radians(-84.4)
    sl = np.tan(np.radians(t))[:, None] * np.array([math.cos(a), math.sin(a)]) * 0.8 + rng.normal(0, 0.05, (len(t), 2))
    e = dict(nominal=84.4, hand=-1, gradient=tx.gradient_stats(t, sl))
    assert tx.hand_z(e, -84.4) > 10 and tx.hand_z(e, 95.6) < -10
    psi, how = orient_axis(95.6, t, 84.4, sl, -1.0)
    assert abs(tx.wrap(psi + 84.4)) < 1e-6 and "defocus gradient" in how


def test_mirrored_set():
    n, true = 84.4, -84.4
    evs = [ev(n, true, 0.30, 20.0), ev(n, true, 0.0, 1.0)]           # clear, then weak: not yet adopted
    d = tx.decide(evs)
    assert d["line_known"] and not d["adopted"] and tuple(d["turn"]) == (-1, 0)
    evs.append(ev(n, true, 0.35, 6.0))
    d = tx.decide(evs)
    assert d["adopted"] and tuple(d["turn"]) == (-1, 0) and d["lines_for"] == 2
    assert tx.psi_of(d["turn"], n) == pytest.approx(-84.4)
    # TS_047's pattern: the line search at the nominal's line (a vote against), its gradient for the set's hand
    evs.append(ev(n, true, 0.2, 7.0, line=84.4))
    # TS_044's: the set's line, the gradient weak and for the other hand (z 4 < STRONG_Z)
    evs.append(ev(n, 95.6, 0.3, 4.0))
    d = tx.decide(evs, final=True)
    assert tuple(d["turn"]) == (-1, 0) and d["lines_against"] == 1 and d["hands_against"] == 1
    for e in evs:                                        # every series gets the set's axis, the weak ones too
        psi, how, own = tx.series_axis(e, d)
        assert psi == pytest.approx(-84.4) and not own, (e, psi, how)
    # before the set existed, the weak one had its own (the orientation nearer the nominal: 95.6, the other hand)
    assert tx.series_axis(ev(n, true, 0.3, 1.0), None)[0] == pytest.approx(95.6)
    # a series whose defocus gradient clearly says the other hand keeps its own, named
    psi, how, own = tx.series_axis(ev(n, 95.6, 0.3, 9.0), d)
    assert psi == pytest.approx(95.6) and "other hand" in own
    # ... and one whose images clearly show another line (a lead of 0.8 is not enough: one camera frame per session)
    assert tx.series_axis(ev(n, 5.0, 0.8, 9.0), d)[0] == pytest.approx(-84.4)
    psi, how, own = tx.series_axis(ev(n, 5.0, 1.2, 9.0), d)       # the set's line below the median in its images
    assert tx.line_diff(psi, 5.0) < 1 and own


def test_correct_axis_stays():
    n = 85.3
    evs = [ev(n, n, 0.2, 9.0), ev(n, n, 0.15, 7.0), ev(n, n, 0.0, 2.0)]
    d = tx.decide(evs, final=True)
    assert tuple(d["turn"]) == (1, 0) and d["adopted"]
    assert all(tx.series_axis(e, d)[0] == pytest.approx(n) for e in evs)
    # with no evidence at all the nominal is kept
    e = dict(nominal=n, hand=-1, gradient=None)
    assert tx.series_axis(e, tx.decide([e], final=True))[0] == pytest.approx(n)


def test_series_of_another_session_keeps_the_line_its_images_show():
    """EMPIAR-13735: four series of one session (mdoc -174.08, images at -95.92 = 90 - mdoc) set the turn; two of
    another session (mdoc -154.08) whose images show the same line (-94.3; no turn of their nominal, clear by the
    per-series rule but not against the set) got the turn's -115.92 and their tomograms did not register onto the
    deposited ones. They keep their own line now; a series of the deciding session with the same weak evidence, and an
    unclear one of the other session, still follow the set."""
    a, b, true = -174.08, -154.08, -95.92
    evs = [ev(a, true, 0.3, 8.0) for _ in range(4)]
    weak = ev(b, -94.3, 0.0, 8.0)                     # its best line, no vote (no candidate of its nominal near it),
    weak["cand"] = [[c, 0.4 - 0.05 * k] for k, (c, _) in enumerate(weak["cand"])]   # the candidates' lines well below
    evs.append(weak)
    d = tx.decide(evs, final=True)
    assert tx.psi_of(d["turn"], a) == pytest.approx(true) and d["nominals_for"] == [a]
    assert tx.psi_of(d["turn"], b) == pytest.approx(-115.92)
    assert tx.extrapolated(weak, d)
    psi, how, own = tx.series_axis(weak, d)
    assert psi == pytest.approx(-94.3) and "other mdoc axes" in own, (psi, how, own)
    same = ev(a, -94.3, 0.0, 8.0)                     # the same images under the deciding session's nominal: the set's
    assert not tx.extrapolated(same, d) and tx.series_axis(same, d)[0] == pytest.approx(true)
    flat = dict(weak, peak=1.0, median=0.0, cand=[[c, 1.0] for c, _ in weak["cand"]])   # its line no better than any
    assert tx.series_axis(flat, d)[0] == pytest.approx(-115.92)
    d.pop("nominals_for")                             # a decision recorded before: as it was
    assert not tx.extrapolated(weak, d) and tx.series_axis(weak, d)[0] == pytest.approx(-115.92)


# EMPIAR-13735's six series as TomoMotionCtf measured them (run of the tomography panel, axis_evidence): four of one
# session (mdoc -174.08) and two of another (mdoc -154.08)
_J = dict(nominal=-174.08, hand=-1.0)
EV_13735 = {
    "J-013": dict(_J, gradient=dict(gx=-0.0598, gy=-0.5972, rxx=0.0998, rxy=0.7576, ryy=10.4688, sxx=25.0087, n=40),
                  line=81.57, peak=0.0323, median=0.0194, z=8.9, vote=84.08, weight=0.475,
                  cand=[[5.92, 0.01922], [174.08, 0.01832], [95.92, 0.02503], [84.08, 0.03116]]),
    "J-014": dict(_J, gradient=dict(gx=-0.1124, gy=-0.671, rxx=0.1468, rxy=-0.664, ryy=6.9158, sxx=44.3953, n=45),
                  line=83.98, peak=0.0417, median=0.0217, z=8.7, vote=84.08, weight=0.568,
                  cand=[[5.92, 0.02051], [174.08, 0.02071], [95.92, 0.03037], [84.08, 0.04173]]),
    "J-016": dict(_J, gradient=dict(gx=-0.1092, gy=-0.6027, rxx=0.2349, rxy=0.084, ryy=6.9792, sxx=35.3526, n=38),
                  line=83.88, peak=0.0431, median=0.0204, z=13.3, vote=84.08, weight=0.608,
                  cand=[[5.92, 0.01977], [174.08, 0.01957], [95.92, 0.02917], [84.08, 0.04298]]),
    "J-017": dict(_J, gradient=dict(gx=-0.087, gy=-0.6463, rxx=0.1223, rxy=-0.274, ryy=6.492, sxx=44.3953, n=45),
                  line=82.51, peak=0.0351, median=0.0204, z=11.8, vote=84.08, weight=0.539,
                  cand=[[5.92, 0.01997], [174.08, 0.02055], [95.92, 0.02615], [84.08, 0.03408]]),
    "sllt0041": dict(nominal=-154.08, hand=-1.0, line=85.66, peak=0.0271, median=0.0173, z=12.4,
                     gradient=dict(gx=-0.1526, gy=-0.8385, rxx=0.5423, rxy=0.0826, ryy=4.593, sxx=13.0085, n=34),
                     cand=[[25.92, 0.0173], [154.08, 0.01731], [115.92, 0.01788], [64.08, 0.01828]]),
    "sllt0064": dict(nominal=-154.08, hand=-1.0, line=82.79, peak=0.0359, median=0.0206, z=16.8,
                     gradient=dict(gx=-0.2365, gy=-0.487, rxx=4.9294, rxy=-0.8832, ryy=3.6898, sxx=27.1654, n=39),
                     cand=[[25.92, 0.02062], [154.08, 0.02053], [115.92, 0.02002], [64.08, 0.02447]]),
}


def test_another_session_needs_a_clear_lead_over_the_sets_line():
    """A series of another session keeps its own line only when its images show it clearly over the set's line too
    (a peak at -94.3 beating the set's line by 1 % of its height took the series off the set's -115.92, which a
    z ~ 9 defocus-gradient vote supports). EMPIAR-13735's own two series lead the set's line by 0.90 / 0.75 of the peak
    height and keep their lines (their tomograms register onto the deposited ones at cc 0.39 / 0.51 with them, 0.02 /
    0.03 with the set's - though sllt0064's gradient points at the set's line)."""
    evs = [copy.deepcopy(v) for v in EV_13735.values()]
    d = tx.decide(evs, final=True)
    assert tx.psi_of(d["turn"], -154.08) == pytest.approx(-115.92) and d["nominals_for"] == [-174.08]
    got = {k: tx.series_axis(e, d) for k, e in zip(EV_13735, evs)}
    assert all(got[k][0] == pytest.approx(-95.92) and not got[k][2] for k in ("J-013", "J-014", "J-016", "J-017"))
    assert tx.line_diff(got["sllt0041"][0], 85.66) < 1.0 and tx.line_diff(got["sllt0064"][0], 82.79) < 1.0
    assert "other mdoc axes" in got["sllt0041"][2] and "other mdoc axes" in got["sllt0064"][2]
    weak = copy.deepcopy(EV_13735["sllt0064"])          # the same series, its line 1 % of the height over the set's
    h = weak["peak"] - weak["median"]
    weak["cand"] = [[c, (weak["peak"] - 0.01 * h) if c == 64.08 else v] for c, v in weak["cand"]]
    assert tx.gradient_line(weak)[0] == pytest.approx(64.1, abs=0.5)     # (its gradient votes the set's line)
    psi, how, own = tx.series_axis(weak, d)
    assert psi == pytest.approx(-115.92) and not own, (psi, how, own)
    snap = copy.deepcopy(EV_13735["sllt0064"])          # its images' vote a candidate line 0.11 of the
    s_set = dict(snap["cand"])[64.08]                    # height over the set's, the free peak elsewhere: the lead is
    snap.update(vote=115.92, weight=0.8)                 # that line's own, not the free peak's (0.75)
    snap["cand"] = [[c, s_set + 0.11 * h if c == 115.92 else v] for c, v in snap["cand"]]
    assert tx.own_axis(snap, lean=-115.92)[1].startswith("line its images")
    psi, how, own = tx.series_axis(snap, d)
    assert psi == pytest.approx(-115.92) and not own, (psi, how, own)


def test_anti_transposed_set():
    n = 84.7
    true = -90 - n                                       # EMPIAR-10988: 185.3 = -174.7
    evs = [ev(n, true, 0.4, 8.0), ev(n, true, 0.5, 5.0)]
    d = tx.decide(evs)
    assert d["adopted"] and tx.psi_of(d["turn"], n) == pytest.approx(tx.wrap(true))
    assert "mirrored" in tx.describe_turn(d["turn"])


def test_offset_no_turn_explains():
    n = 84.4
    evs = [ev(n, n + 20, 0.4, 8.0), ev(n, n + 20, 0.4, 8.0)]       # 20 deg off: no candidate line, no votes
    assert all("vote" not in e for e in evs)
    d = tx.decide(evs, final=True)
    assert not d["line_known"]
    for e in evs:                                        # each its own, as the per-series rule did
        assert tx.line_diff(tx.series_axis(e, d)[0], n + 20) < 0.5


# ------------------------------------------------------------------------------------------- the job
def _project(tmp_path, n_series=3, psi_true=-85.0, nominal=85.0):
    from tomo_sim import phantom, tilt_series

    from celeris import tomojobs
    from celeris.project import Project
    tilts = np.arange(-54, 55, 6.0)
    tilts = tilts[np.argsort(np.abs(tilts), kind="stable")]
    fdir = tmp_path / "frames"
    fdir.mkdir()
    mdocs = tmp_path / "mdoc"
    mdocs.mkdir()
    for k in range(n_series):
        vol, _ = phantom((40, 160, 160), n_beads=10, n_blobs=120, seed=10 + k)
        ims, _ = tilt_series(vol, 10.0, tilts, psi_true, np.zeros((len(tilts), 2)), (200, 200), noise=0.3)
        lines = ["PixelSpacing = 10.0", "", f"[T =     Tilt axis angle = {nominal}, binning = 1]", ""]
        for i, (a, im) in enumerate(zip(tilts, ims)):
            f = fdir / f"TS_{k:02d}_{i:03d}_{a:.1f}.mrc"
            with mrcfile.new(str(f)) as m:
                m.set_data(im[None].astype(np.float32))
                m.voxel_size = 10.0
            lines += [f"[ZValue = {i}]", f"TiltAngle = {a}", "ExposureDose = 3.0", f"SubFramePath = {f}",
                      "NumSubFrames = 1", "Defocus = -2.0", "TargetDefocus = -2.0", ""]
        (mdocs / f"TS_{k:02d}.mrc.mdoc").write_text("\n".join(lines), encoding="utf-8")
    P = Project(str(tmp_path / "proj"))
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(mdocs), apix=10.0))
    return P, j1


@pytest.fixture
def fake_ctf(monkeypatch):
    """fit_tilt replaced by a stand-in that records the axis it was asked for and returns a defocus plane rising with
    tan(tilt) along -85 deg (hand -1): the CTF itself is not what these tests check."""
    from celeris import tomo_preprocess as tp
    calls = []
    rng = np.random.default_rng(1)
    a = math.radians(-85.0)

    def fit(img, apix, optics, tilt, axis, s, df_range=None, log=None, **kw):
        calls.append((round(float(tilt), 1), round(float(axis), 2)))
        out = dict(defocus_u=20000.0, defocus_v=20000.0, defocus_angle=0.0, ctf_fit_res_a=8.0, ctf_score=0.1)
        if abs(tilt) >= 10:
            g = math.tan(math.radians(tilt)) * 0.8
            sx, sy = g * math.cos(a) + rng.normal(0, 0.05), g * math.sin(a) + rng.normal(0, 0.05)
            out.update(slope_x=sx, slope_y=sy, slope_perp=sx * math.cos(math.radians(axis)) +
                       sy * math.sin(math.radians(axis)), slope_perp_se=0.05)
        return out
    monkeypatch.setattr(tp, "fit_tilt", fit)
    return calls


def test_job_sets_one_axis_and_ctf_only_rerun(tmp_path, fake_ctf, monkeypatch):
    from celeris import preprocess as pp
    from celeris import tomo_align as ta
    from celeris import tomojobs
    from celeris.tomo_io import TiltSeriesSet
    monkeypatch.setattr(ta, "AXIS_STEP_DEG", 6.0)            # a coarser axis grid and fewer tilt pairs: CPU minutes
    monkeypatch.setattr(ta, "AXIS_PAIRS", 4)
    P, j1 = _project(tmp_path)
    reg = tomojobs.tomo_registry()
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(df_consistency_a=0.0))
    s2 = reg["TomoMotionCtf"].run(P, j2)
    ts = TiltSeriesSet.load(P, j2)
    ax = s2["axis"]
    print("\n[test]", ax["note"])
    assert tuple(ax["turn"]) == (-1, 0) and ax["adopted_deg"] == [-85.0] and not ax["own"]
    assert all(x["axis_deg"] == pytest.approx(-85.0) for x in ts.series)
    assert np.allclose(ts.tilts["axis_deg"], -85.0)
    assert ax["adopted_after"].startswith("2 series")
    n_t = len(ts.rows(0))
    first = [c[1] for c in fake_ctf[:n_t]]                    # series 0: fitted along the mdoc's axis first ...
    assert first[0] == pytest.approx(85.0)
    refit0 = [c[1] for c in fake_ctf[n_t:2 * n_t]]            # ... and again along the set's, before series 1
    assert all(a == pytest.approx(-85.0) for a in refit0)
    last = [c[1] for c in fake_ctf[-n_t:]]                    # series 2: along the set's axis from the start, once
    assert all(a == pytest.approx(-85.0) for a in last) and len(fake_ctf) == 5 * n_t
    sp = ts.column("slope_perp")
    assert np.nanmedian(sp[np.asarray(ts.tilts["tilt_deg"]) > 20]) > 0     # along the set's axis: rises with tilt

    # CTF only on that job: no movie read, the tilt images reused, the same axis, an input of TomoAlign
    monkeypatch.setattr(pp, "read_movie", lambda *a, **k: (_ for _ in ()).throw(AssertionError("movie read")))
    fake_ctf.clear()
    j3 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j2.id), dict(df_consistency_a=0.0))
    assert "ctf_of" in P.job(j3.id).name
    s3 = reg["TomoMotionCtf"].run(P, j3)
    ts3 = TiltSeriesSet.load(P, j3)
    assert s3["ctf_only_of"] == P.job(j2.id).name and s3["axis"]["adopted_deg"] == [-85.0]
    assert [x["files"]["micrograph"] for x in ts3.series] == [x["files"]["micrograph"] for x in ts.series]
    assert np.allclose(ts3.tilts["axis_deg"], -85.0)
    assert np.allclose(ts3.column("drift_a"), ts.column("drift_a"), equal_nan=True)
    assert len(fake_ctf) == 5 * n_t                           # series 0 and 1 fitted along the mdoc's axis, then again
    # a given axis: every series fitted along it (here the right one: nothing fitted twice)
    fake_ctf.clear()
    j4 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j2.id), dict(df_consistency_a=0.0, tilt_axis_deg=-85.0))
    reg["TomoMotionCtf"].run(P, j4)
    assert len(fake_ctf) == 3 * n_t and all(c[1] == pytest.approx(-85.0) for c in fake_ctf)
    j5 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j3.id), dict(apix=10.0))
    assert P.job(j5.id).params["tilts"] == j3.id


def test_tomo_align_takes_a_clear_other_orientation():
    """TomoAlign's own axis check (series without TomoMotionCtf's axis evidence): a nominal axis 180 deg off - the
    sign of the tilt, a z-mirrored tomogram - with a clear defocus gradient. psi and psi + 180 score the same as
    lines, so "the nominal's line is clearly worse" never held and the nominal was kept in 6 of 6 simulated series;
    the orientation the gradient decides is now taken, as TomoMotionCtf takes it on the same evidence."""
    from celeris import tomo_align as ta
    tilt = np.arange(-60.0, 61.0, 3.0)
    true_psi, hand = -94.3, -1.0
    rng = np.random.default_rng(0)
    a = math.radians(true_psi)
    k = np.tan(np.radians(tilt))                                  # hand -1: the slope across the axis rises with tan
    slopes = np.c_[k * math.cos(a), k * math.sin(a)] + rng.normal(0, 0.2, (len(tilt), 2))
    for nominal in (85.7, 86.9):                                  # 180 deg off (+ 1.2: inside psi_range_deg)
        psi, how = ta.orient_axis(true_psi % 180.0, tilt, nominal, slopes, hand)
        assert how.startswith("defocus gradient") and abs((psi - true_psi + 180) % 360 - 180) < 1e-6, (psi, how)
        off = abs((psi - nominal + 180) % 360 - 180)
        axis = dict(found=True, psi=psi, orientation=how, off_nominal_deg=off, nominal_worse=False)
        take = ta.axis_to_use(axis, nominal, 5.0)
        assert take is not None and abs((take[0] - (nominal + 180) + 180) % 360 - 180) < 1e-6, take
        assert "orientation" in take[1]
    # the right nominal stays; an orientation that is only "nearer the nominal" turns nothing
    psi, how = ta.orient_axis(true_psi % 180.0, tilt, true_psi + 1.0, slopes, hand)
    axis = dict(found=True, psi=psi, orientation=how, off_nominal_deg=abs(psi - true_psi - 1.0), nominal_worse=False)
    assert ta.axis_to_use(axis, true_psi + 1.0, 5.0) is None
    axis = dict(found=True, psi=85.7, orientation="nearer the nominal", off_nominal_deg=180.0, nominal_worse=False)
    assert ta.axis_to_use(axis, -94.3, 5.0) is None
    # another line, clearly better: as before
    axis = dict(found=True, psi=5.3, orientation="nearer the nominal", off_nominal_deg=80.4, nominal_worse=True)
    assert ta.axis_to_use(axis, 85.7, 5.0)[0] == 5.3
    assert ta.axis_to_use(dict(found=False), 85.7, 5.0) is None


def test_gradient_keeps_the_line_a_weak_image_vote_turns():
    """One series whose images weakly favour the nominal line turned by 90 deg (a truth series at 1.5 um: 0.220 vs
    0.185, median 0.178) while its defocus gradient is clearly across the nominal line: the nominal line stays, in
    the set's decision and in the series' own rule."""
    e = ev(85.3, 85.3, lead=0.5, z=8.0, line=175.3)
    assert e.get("vote") is not None and tx.line_diff(e["vote"], 175.3) < 1
    dec = tx.decide([e], final=True)
    psi, how, own = tx.series_axis(e, dec)
    assert tx.line_diff(psi, 85.3) < 1, (psi, how, dec)
    psi, how = tx.own_axis(e)
    assert tx.line_diff(psi, 85.3) < 1, (psi, how)
    assert tx.wrap(psi - 85.3) == pytest.approx(0, abs=1)          # and the hand from the gradient


def test_gradient_line_overrules_a_weak_off_candidate_image_line():
    """A series whose images favour a line 29 deg from the nominal (no turn or mirror explains it) while its defocus
    gradient puts the axis at the nominal line (z 12.9): the nominal line stays (a gold-free truth series)."""
    e = ev(85.3, 85.3, lead=0.0, z=12.9, line=56.3)
    e["peak"], e["median"] = 1.0, 0.0
    e["cand"] = [[c, 0.5] for c, _ in e["cand"]]          # the nominal's lines no better than the median direction
    psi, how = tx.own_axis(e)
    assert tx.line_diff(psi, 85.3) < 1, (psi, how)


def test_a_turn_needs_the_gradient_or_a_clear_image_lead():
    """A line 90 deg from the nominal's is taken from one series only with its defocus gradient for it or an image lead
    >= TURN_LEAD: a truth series at 1.5 um (lead 0.52 for the turned line, gradient z 2.0 for the nominal) keeps the
    nominal; a series that needs the turn (EMPIAR-10499: leads 0.11 - 0.79, gradient z 3.6 - 140 for the turn) takes it."""
    n = 85.3
    e = ev(n, n, lead=0.52, z=2.0, line=n + 90)
    assert tx.line_diff(e["vote"], n + 90) < 1
    for dec in (None, tx.decide([e], final=True)):
        psi, how, own = tx.series_axis(e, dec)
        assert tx.line_diff(psi, n) < 1, (psi, how, dec)
    e = ev(n, n + 90, lead=0.25, z=15.0)                       # weak image lead, the gradient for the turn
    dec = tx.decide([e], final=True)
    assert tx.line_diff(tx.series_axis(e, dec)[0], n + 90) < 1 and dec["gradient_lines_for"] == 1
    e = ev(n, n + 90, lead=0.8, z=1.0)                         # a clear image lead, no gradient
    assert tx.line_diff(tx.series_axis(e, tx.decide([e], final=True))[0], n + 90) < 1
    assert tx.line_diff(tx.own_axis(e)[0], n + 90) < 1
    evs = [ev(n, n + 90, lead=0.3, z=1.0) for _ in range(3)]   # several series' leads add up
    dec = tx.decide(evs, final=True)
    assert tx.line_diff(tx.psi_of(dec["turn"], n), n + 90) < 1 and dec["line_set"]

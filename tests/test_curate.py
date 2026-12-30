# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Curate: fixed limits, automatic drift limit (median + k MAD) only with motion_outliers, missing values never reject,
reasons named."""
import numpy as np
import pandas as pd

from celeris.curate import CurateSettings, judge, limits


def test_curate_limits():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(dict(movie_id=np.arange(n), stem=[f"m{i}" for i in range(n)],
                           ctf_fit_a=rng.uniform(3, 6, n), defocus_a=rng.uniform(8000, 25000, n),
                           astigmatism_a=rng.uniform(0, 500, n), ctf_score=np.full(n, np.nan),
                           ctf_tilt_deg=np.full(n, np.nan), drift_a=rng.normal(10, 1, n), local_rms_a=rng.normal(0.6, 0.05, n)))
    df.loc[0, "ctf_fit_a"] = 12.0                 # poor CTF fit
    df.loc[1, "defocus_a"] = 1500.0               # near focus
    df.loc[2, "drift_a"] = 60.0                   # drift outlier (automatic limit)
    df.loc[3, "astigmatism_a"] = 3000.0
    assert limits(CurateSettings(), df)["drift_a"] == [None, None]          # motion limits are opt-in
    lim = limits(CurateSettings(motion_outliers=True, max_astigmatism_a=2000, min_defocus_a=3000), df)
    assert 10 < lim["drift_a"][1] < 20 and lim["ctf_score"] == [None, None]
    ok, why = judge(df, lim)
    assert not ok[:4].any() and ok[4:].all()
    assert why[0] == "ctf_fit_a" and why[1] == "defocus_a" and why[2] == "drift_a" and why[3] == "astigmatism_a"
    lim2 = limits(CurateSettings(max_ctf_fit_a=0, max_drift_a=100), df)
    assert judge(df, lim2)[0][[0, 2]].all()        # no CTF-fit limit, a fixed drift limit


def test_curate_ice_thickness(tmp_path):
    """Ice from the MotionCtf statistics: thickness relative to the brightest micrographs (exposure, ice_mfp_a) and the
    water ring; limits on both, opt-in; micrographs without an exposure are never rejected for it."""
    from celeris import preprocess as pp
    from celeris.curate import micrograph_table
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    movies = []
    for i in range(12):
        f = tmp_path / "raw" / f"m{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * 64)
        movies.append(str(f))
    imp = p.import_movies(movies)
    mc = p.new_job("MotionCtf", {"ice_mfp_a": 2000.0}, [imp], "mc")
    exp = [40.0] * 10 + [40 * np.exp(-300 / 2000), None]      # 0 A (x 10) and 300 A above the thinnest; no counts
    ring = [2.0] * 10 + [5.0, 9.0]
    for k, mid in enumerate(p.movies()["id"]):
        p.add_micrograph(mc, int(mid), str(tmp_path / f"m{k}.mrc"), 1.0, (64, 64),
                         pp.CTFFit(15000, 15000, 0.0, 4.0, 1.0, {}), meta=dict(exposure_e_a2=exp[k], ice_ring=ring[k]))
    df = micrograph_table(p, mc)
    assert np.allclose(df["ice_a"][:11], [0] * 10 + [300], atol=1e-6) and np.isnan(df["ice_a"][11])
    assert limits(CurateSettings(), df)["ice_a"] == [None, None]                      # opt-in
    ok, why = judge(df, limits(CurateSettings(max_ice_a=200), df))
    assert ok[:10].all() and not ok[10] and ok[11] and why[10] == "ice_a"
    ok, why = judge(df, limits(CurateSettings(max_ice_ring=8), df))
    assert ok[:11].all() and not ok[11] and why[11] == "ice_ring"


def test_a_micrograph_not_written_yet_is_judged_as_its_catalog_row(tmp_path):
    """The movie chain judges a micrograph (a Curate job, the panel's limits through an Extract's Gate) before the I/O
    thread has written its catalog row: from the row noted in memory (curate.note_pending). The verdict must be the
    one its catalog row gives once written - on every statistic, the ice relative to the job's brightest micrographs
    (a new one may move that reference), and the user's verdicts (Curate decisions.json, the panel's hand stems)."""
    from celeris import curate as cu
    from celeris import miclimits as ml
    from celeris import preprocess as pp
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    raw = tmp_path / "raw"
    raw.mkdir()
    n_old, new = 6, [                                # (name, ctf (du, dv, fit_res) or None, meta changes)
        ("ok", (15000, 15000, 4.0), {}),
        ("fit", (15000, 15000, 9.0), {}),            # CTF fit worse than 6 A
        ("thick", (15000, 15000, 4.0), dict(exposure_e_a2=40 * np.exp(-400 / 2000))),   # 400 A above the thinnest
        ("near", (2000, 2000, 4.0), {}), ("astig", (16000, 14000, 4.0), {}),
        ("score", (15000, 15000, 4.0), dict(ctf_score=0.02)), ("tilt", (15000, 15000, 4.0), dict(ctf_tilt_deg=25.0)),
        ("drift", (15000, 15000, 4.0), dict(motion_path_a=90.0)), ("local", (15000, 15000, 4.0), dict(local_rms_a=3.0)),
        ("ring", (15000, 15000, 4.0), dict(ice_ring=9.0)),
        ("kept", (15000, 15000, 9.0), {}),           # outside the limits, kept by hand
        ("dropped", (15000, 15000, 4.0), {}),        # inside, left out by hand
        ("none", None, dict(exposure_e_a2=None)),    # no CTF, no exposure: nothing to reject it on
        ("bright", (15000, 15000, 4.0), dict(exposure_e_a2=60.0)),   # the brightest (thinner than min_ice_a): the
        ("after", (15000, 15000, 4.0), {}),          # reference moves, and "ok"'s exposure is now too thick ice
    ]
    names = [f"old{k}" for k in range(n_old)] + [n for n, _, _ in new]
    for n in names:
        (raw / f"{n}.tif").write_bytes(b"\0" * 64)
    imp = p.import_movies([str(raw / f"{n}.tif") for n in names])
    mc = p.new_job("MotionCtf", {"ice_mfp_a": 2000.0}, [imp], "mc")
    p.set_status(mc, "finished", {})
    ids = dict(zip(p.movies()["stem"].astype(str), p.movies()["id"].astype(int)))

    def meta(**kw):
        m = dict(exposure_e_a2=40.0 * np.exp(-50 / 2000), ice_ring=2.0, ctf_score=0.3, motion_path_a=10.0,
                 local_rms_a=0.5, ctf_tilt_deg=2.0, ctf_patch=dict(tilt_deg=2.0, regions_a=[[1.0, 2.0]]))
        m.update(kw)
        return m
    for k in range(n_old):                           # exposures 40 .. 30 counts / A^2
        p.add_micrograph(mc, ids[f"old{k}"], str(tmp_path / f"old{k}.mrc"), 1.0, (64, 64),
                         pp.CTFFit(15000, 15000, 0.0, 4.0, 1.0, {}), meta=meta(exposure_e_a2=40.0 - 2 * k))
    s = CurateSettings(mode="auto", max_ctf_fit_a=6, min_defocus_a=5000, max_defocus_a=30000, max_astigmatism_a=1000,
                       min_ctf_score=0.1, max_ctf_tilt_deg=20, max_drift_a=50, max_local_rms_a=2, min_ice_a=20,
                       max_ice_a=250, max_ice_ring=6)
    cur = cu.curate_job(p, mc, s, decisions={ids["kept"]: True, ids["dropped"]: False})
    cu.run_curate(p, cur, log=lambda *a: None)
    lim = p.summary_of(cur)["limits"]
    ml.save(p, mc, {c: lim.get(cc, [None, None]) for c, cc in ml.COLUMNS.items()}, hand={"kept": True, "dropped": False})
    ex = p.new_job("Extract", dict(micrographs=mc.id, micrograph_limits="panel"), [mc], "ex")

    def verdicts(i):
        cu._cache.clear()
        return cu.accepted(p, p.job(cur.id), i), ml.Gate(p, mc, ex).accepted(i)
    got = {}
    for n, ctf, kw in new:
        i = ids[n]
        fit = None if ctf is None else pp.CTFFit(ctf[0], ctf[1], 0.0, ctf[2], 1.0, {})
        m = meta(**kw)
        cu.note_pending(mc, i, n, fit, m)         # as process_movie_motion does, before the I/O thread writes it
        early = verdicts(i)
        p.add_micrograph(mc, i, str(tmp_path / f"{n}.mrc"), 1.0, (64, 64), fit, meta=m)
        cu.forget_pending(mc, i)
        late = verdicts(i)
        assert early == late, (n, early, late)
        assert early[0] == early[1], n               # the Gate's ice is the job's too (it was the one micrograph's)
        got[n] = early[0]
    assert got == dict(ok=True, fit=False, thick=False, near=False, astig=False, score=False, tilt=False, drift=False,
                       local=False, ring=False, kept=True, dropped=False, none=True, bright=False, after=False)
    assert cu.micrograph_table(p, mc, [ids["after"]])["ice_a"].iloc[0] > 250     # judged on the job's reference


def test_astigmatism_is_flagged_not_limited_by_default():
    """Astigmatism is a flag by default (curate.FLAGS): a micrograph over 2,000 A is kept and counted;
    a limit set on it (a Curate setting, the panel) leaves it out instead, and then it is not flagged. EMPIAR-10031: the
    old 2,000 A limit left out 51 of 100 micrographs, 52 % of the deposited filaments."""
    from celeris.curate import FLAGS, flag_counts, flag_limits, flag_text, flagged
    df = pd.DataFrame(dict(movie_id=[0, 1, 2], stem=["a", "b", "c"], ctf_fit_a=[4.0, 4.0, 4.0],
                           defocus_a=[20000.0, 20000.0, 20000.0], astigmatism_a=[300.0, 3000.0, np.nan]))
    assert CurateSettings().max_astigmatism_a == 0 and FLAGS["astigmatism_a"] == (None, 2000.0)
    lim = limits(CurateSettings(), df)
    assert lim["astigmatism_a"] == [None, None]
    ok, _ = judge(df, lim)
    assert ok.all()                                  # kept
    fl = flagged(df, lim)
    assert fl == ["", "astigmatism_a", ""]           # flagged; a missing value never is
    assert flag_counts(fl) == {"astigmatism_a": 1}
    assert flag_limits(lim) == {"astigmatism_a": [None, 2000.0], "defocus_a": [3000.0, None], "ctf_fit_a": [None, 8.0]}
    txt = flag_text(flag_counts(fl), lim, 3)
    assert txt.startswith("1 of 3 micrographs flagged and kept (astigmatism over 2,000 Å: 1)")
    lim2 = limits(CurateSettings(max_astigmatism_a=2000), df)     # the user's limit: left out, not flagged
    ok, why = judge(df, lim2)
    assert ok.tolist() == [True, False, True] and why[1] == "astigmatism_a"
    assert flagged(df, lim2) == ["", "", ""] and "astigmatism_a" not in flag_limits(lim2) and flag_text({}, lim2) == ""


def test_near_focus_and_ctf_fit_8_to_10_are_flagged_not_limited_by_default():
    """Settings version 3: defocus under 3,000 A is a flag (no lower limit), and a CTF fit between 8 A (the flag) and
    10 A (the limit) is flagged and kept; worse than 10 A is left out. The tilt floor raises both (a tilted micrograph
    within its floor is neither left out nor flagged).
    A limit at the flag or inside it replaces the flag; a looser one leaves the band between them flagged; no CTF-fit
    limit (negative stain) flags no fit."""
    from celeris.curate import FLAGS, flag_limits, flagged
    df = pd.DataFrame(dict(movie_id=range(6), stem=list("abcdef"),
                           ctf_fit_a=[4.0, 9.0, 11.0, 4.0, 4.0, 11.0], defocus_a=[20000.0, 20000.0, 20000.0, 2000.0,
                                                                                  45000.0, 20000.0],
                           astigmatism_a=[100.0] * 6, ctf_fit_floor_a=[np.nan] * 5 + [12.0]))
    s = CurateSettings()
    assert (s.min_defocus_a, s.max_defocus_a, s.max_ctf_fit_a) == (0.0, 40000.0, 10.0)
    assert FLAGS["defocus_a"] == (3000.0, None) and FLAGS["ctf_fit_a"] == (None, 8.0)
    lim = limits(s, df)
    ok, why = judge(df, lim)
    assert ok.tolist() == [True, True, False, True, False, True]          # fit 11 A out (tilted: its floor 12 A keeps it)
    assert why[2] == "ctf_fit_a" and why[4] == "defocus_a"                 # the maximum defocus stays a limit
    fl = flagged(df, lim)
    assert fl[1] == "ctf_fit_a" and fl[3] == "defocus_a" and fl[0] == ""
    assert fl[5] == ""                             # within its tilt floor: as good as a tilted micrograph fits, not flagged
    assert flag_limits(limits(CurateSettings(max_ctf_fit_a=8, min_defocus_a=3000), df)) == {
        "astigmatism_a": [None, 2000.0]}                                   # limits at the flags replace them
    assert flag_limits(limits(CurateSettings(max_ctf_fit_a=6, min_defocus_a=5000), df)) == {
        "astigmatism_a": [None, 2000.0]}                                   # ... and inside them
    assert flag_limits(limits(CurateSettings(max_ctf_fit_a=0, min_defocus_a=1000), df)) == {
        "astigmatism_a": [None, 2000.0], "defocus_a": [3000.0, None]}      # no fit limit: no fit flag; 1,000-3,000 A


def test_a_curate_job_made_before_the_flags_keeps_its_astigmatism_limit():
    """Settings version 1 (before the flags): a job's stored 2,000 A is used as it is, and one without the value
    (settings version 1) migrates to the limits it was made with (astigmatism 2,000 A, defocus 3,000 A, CTF fit 8 A);
    version 2 keeps defocus 3,000 A and CTF fit 8 A; a new job stores version 3."""
    from celeris.jobspec import params_of, settings_of

    class J:
        def __init__(self, params):
            self.params = params
    assert settings_of(J(dict(mode="auto", max_astigmatism_a=2000.0)), CurateSettings).max_astigmatism_a == 2000
    assert settings_of(J(dict(mode="auto")), CurateSettings).max_astigmatism_a == 2000          # version 1, missing
    old = settings_of(J(dict(mode="auto")), CurateSettings)
    assert (old.min_defocus_a, old.max_ctf_fit_a) == (3000, 8)
    v2 = settings_of(J(dict(mode="auto", settings_version=2)), CurateSettings)
    assert (v2.max_astigmatism_a, v2.min_defocus_a, v2.max_ctf_fit_a) == (0, 3000, 8)
    v2s = settings_of(J(dict(mode="auto", settings_version=2, max_ctf_fit_a=6.0, min_defocus_a=0.0)), CurateSettings)
    assert (v2s.min_defocus_a, v2s.max_ctf_fit_a) == (0, 6)                # stored values stay as they are
    p = params_of(CurateSettings())
    assert p["settings_version"] == 3 and p["max_astigmatism_a"] == 0 and p["min_defocus_a"] == 0
    assert settings_of(J({k: v for k, v in p.items() if k != "max_astigmatism_a"}), CurateSettings).max_astigmatism_a == 0


def test_a_failed_ctf_fit_at_the_search_bound_is_left_out_not_flagged_as_near_focus():
    """A fit at the defocus search's 1,000 A bound (pipeline.ctf_fit_failed; a probe: 1,010 A, 6 A fit) was
    left out by the old 3,000 A limit. With the defocus limit now a flag it must not come back as "defocus under
    3,000 A": settings version 3 leaves it out as a failed fit (drop_failed_ctf) and flags nothing on it. A real
    near-focus micrograph (2,500 A, trusted) is flagged and kept; a micrograph without a defocus (NaN) is not judged
    by the defocus limits. Version 2 left the failed fit out by the defocus limit (unchanged)."""
    from celeris.curate import default_limits, flagged
    df = pd.DataFrame(dict(movie_id=[0, 1, 2], stem=["fail", "near", "flip"], ctf_fit_a=[6.0, 6.0, 6.0],
                           defocus_a=[1010.0, 2500.0, np.nan], astigmatism_a=[20.0, 20.0, np.nan],
                           ctf_failed=[1.0, 0.0, 0.0]))
    lim = default_limits()
    assert lim["ctf_failed"] == [None, 0.5] and lim["defocus_a"] == [None, 40000.0]
    ok, why = judge(df, lim)
    assert ok.tolist() == [False, True, True] and why[0] == "ctf_failed"
    assert flagged(df, lim) == ["", "defocus_a", ""]
    ok2, why2 = judge(df, default_limits(version=2))
    assert ok2.tolist() == [False, False, True] and why2[0] == "defocus_a"
    assert default_limits(version=2)["ctf_failed"] == [None, None]
    assert CurateSettings().drop_failed_ctf and not limits(CurateSettings(drop_failed_ctf=False), df)["ctf_failed"][1]


def test_failed_ctf_codes():
    """pipeline.ctf_failed_code names ctf_fit_failed's reasons; drop_failed_ctf leaves out rings and bound only."""
    from celeris import preprocess as pp
    from celeris.pipeline import FAILED_DROPPED, ctf_failed_code, ctf_fit_failed
    fit = pp.CTFFit(1010.0, 1010.0, 0.0, 6.0, 1.0, {})
    assert ctf_failed_code(ctf_fit_failed(fit, 30.0, (1000.0, 50000.0))) == "bound"
    fit = pp.CTFFit(12000.0, 12000.0, 0.0, 30.0, 1.0, {})
    assert ctf_failed_code(ctf_fit_failed(fit, 30.0, (1000.0, 50000.0))) == "rings"
    fit = pp.CTFFit(15000.0, 15000.0, 0.0, 5.0, 1.0, {})
    fit.null = dict(passed=False, defocus=[14000.0, 16000.0])
    assert ctf_failed_code(ctf_fit_failed(fit, 30.0, (1000.0, 50000.0))) == "halves"
    assert FAILED_DROPPED == ("rings", "bound", "coarse") and ctf_failed_code("") == ""


def test_ctf_fit_on_micrographs_too_coarse_for_a_ctf_zero_fails_and_the_job_is_refused():
    """Micrographs of 1.5 um defocus at 12 A/px (Nyquist 24 A; the search to 2 um has its lowest first zero at 20 A):
    estimate_ctf returns a defocus all the same. ctf_fit_failed with the pixel, optics and band end marks the fit
    ("coarse", left out by Curate's drop_failed_ctf); a fit with a phase shift is not asked (the shift moves the
    zeros); MotionCtf refuses such a binning at make and says what to do."""
    import math
    import pytest
    import torch
    from celeris import preprocess as pp
    from celeris.curate import FAILED_WORDS, failed_drops
    from celeris.engine import Optics, ctf_2d
    from celeris.pipeline import FAILED_DROPPED, MotionSettings, check_motion, ctf_failed_code, ctf_fit_failed
    optics = Optics(300.0, 2.7, 0.07)
    n, apix, df_range = 512, 12.0, (5000.0, 20000.0)
    gen = torch.Generator().manual_seed(0)
    fy, fx = torch.fft.fftfreq(n, d=1.0 / n), torch.arange(n // 2 + 1, dtype=torch.float32)
    c = ctf_2d(torch.tensor([[15000.0, 15000.0, 0.0, 0.0, 0.0, 1.0]]), optics, fy, fx, n * apix, bfactor=False)[0]
    mic = torch.fft.irfft2(torch.fft.rfft2(torch.randn(n, n, generator=gen)) * c, s=(n, n)) \
        + 0.7 * torch.randn(n, n, generator=gen)
    fit = pp.estimate_ctf(mic, apix, optics, res_lo=60.0, res_hi=4.2, df_range=df_range, tile=256)
    assert math.isfinite(fit.defocus_u)                         # (a number comes back)
    why = ctf_fit_failed(fit, 60.0, df_range, (apix, optics, 4.2))
    assert "finer binning" in pp.ctf_unmeasurable_fix(why)
    assert why.startswith("the pixel is too coarse to measure defocus: no CTF zero below Nyquist (24.0 A at 12.00 A/px) "
                          "for defocus up to 2.00 um")
    assert ctf_failed_code(why) == "coarse" and "coarse" in FAILED_DROPPED and "coarse" in FAILED_WORDS
    assert failed_drops(dict(ctf_failed=why, ctf_failed_code="coarse"), 15000.0, (1030.0, 48543.0))
    good = pp.CTFFit(15000.0, 15000.0, 0.0, 5.0, 1.0, {})
    assert ctf_fit_failed(good, 30.0, (1000.0, 50000.0), (1.0, optics, 4.2)) == ""      # (an ordinary pixel)
    plate = pp.CTFFit(15000.0, 15000.0, 0.0, 30.0, 1.0, {}, phase_shift=90.0)
    assert ctf_failed_code(ctf_fit_failed(plate, 60.0, df_range, (apix, optics, 4.2))) != "coarse"
    with pytest.raises(ValueError, match=r"CTF fit at 24.00 A/px \(bin 8\): the CTF fit band is empty.*finer binning"
                                         ".*ctf none"):
        check_motion(MotionSettings(apix=3.0, bin=8.0, phase_shift="off"))
    with pytest.raises(ValueError, match="the pixel is too coarse to measure defocus.*finer binning.*ctf none"):
        check_motion(MotionSettings(apix=3.0, bin=4.0, phase_shift="off", defocus_max_a=20000.0, ctf_res_lo_a=60.0))
    # phase_shift auto (the default) / fit: a phase plate's shift moves the zeros and auto is decided per movie -
    # not refused when the job is made; each micrograph's fit is judged once it has or has no shift
    check_motion(MotionSettings(apix=3.0, bin=4.0, defocus_max_a=20000.0, ctf_res_lo_a=60.0))
    check_motion(MotionSettings(apix=3.0, bin=4.0, phase_shift="fit", defocus_max_a=20000.0, ctf_res_lo_a=60.0))
    check_motion(MotionSettings(apix=3.0, bin=8.0, phase_shift="off", ctf="none"))
    # the band the fit reads: a micrograph fit over 30 - 28 A at 7 um has no zero there (its first is at 37.5 A)
    narrow = ctf_fit_failed(good, 30.0, (60000.0, 70000.0), (5.0, optics, 28.0))
    assert narrow.startswith("the fit band's high-resolution cutoff") and ctf_failed_code(narrow) == "coarse"
    check_motion(MotionSettings(apix=1.0, bin=2.0))


def test_imported_micrographs_without_a_ctf_score_are_not_rejected_by_min_ctf_score(tmp_path):
    """An import without CTF scores stored them as 0 (importmics `or 0.0`, pipeline._given_fit), so any min_ctf_score
    rejected every imported micrograph. A missing score now stays missing (the given fit's ctf_score None); Curate
    reads an imported 0 as no score and notes the limit that judged none."""
    import json
    from celeris import jobs
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.curate import micrograph_table, run_curate
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    movies = []
    for i in range(10):
        f = tmp_path / "raw" / f"m{i}.mrc"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * 64)
        movies.append(str(f))
    imp = p.import_movies(movies)
    gpath = tmp_path / "given.json"
    gpath.write_text(json.dumps({str(int(m)): dict(defocus_u=15000.0, defocus_v=15000.0, angle=0.0,
                                                   fit_res_a=4.0, score=None) for m in p.movies()["id"]}), encoding="utf-8")
    mc = p.new_job("MotionCtf", {"given_ctf": str(gpath), "apix": 1.0}, [imp], "mc")    # score 0 in every row
    for k, mid in enumerate(p.movies()["id"]):
        p.add_micrograph(mc, int(mid), str(tmp_path / f"m{k}.mrc"), 1.0, (64, 64),
                         pp.CTFFit(15000, 15000, 0.0, 4.0, 0.0, {}), meta=dict(ctf_score=0.0))
    p.set_status(mc, "finished", {})
    assert np.isnan(micrograph_table(p, mc)["ctf_score"]).all()
    j = jobs.new_job(p, "Curate", {"micrographs": mc.id}, dict(mode="auto", min_ctf_score=0.05))
    s = run_curate(p, j, log=lambda *a: None)
    assert s["accepted"] == 10 and any("min_ctf_score" in w and "judged none" in w for w in s["warnings"])
    # the given fit of a file without scores (a new import): a fit (a number), but no ctf_score - not 0
    mic = type("Mic", (), dict(sum=np.zeros((64, 64), np.float32), apix=1.0, regions=None, exposure=None))()
    fit = pl._given_fit(p, p.job(mc.id), dict(id=int(p.movies()["id"][0]), stem="m0"), mic)
    assert fit.score is not None and fit.score_unknown and pl._ctf_stats(fit, mic)["ctf_score"] is None


def test_pending_rows_without_ctf_keep_the_numeric_columns_float():
    """A pending micrograph without a CTF (None) joined to the catalog's rows: float64 columns on pandas 2 and 3 (pandas
    3 no longer leaves an all-None column out of the joined type: defocus came back as object)."""
    from types import SimpleNamespace
    from celeris import curate as cu
    mi = pd.DataFrame(dict(movie_id=[1], stem=["a"], defocus_u=[1.2e4], defocus_v=[1.1e4], ctf_fit_res=[4.0],
                           meta=["{}"], path=["a.mrc"]))
    prj = SimpleNamespace(micrographs=lambda mc, movies=None: mi if movies is None else mi.iloc[:0])
    mc = SimpleNamespace(id=987654, root="/pending")
    cu.note_pending(mc, 2, "b", None, {})
    try:
        for got in (cu._with_pending(prj, mc), cu._with_pending(prj, mc, [2])):     # (beside rows; alone)
            assert all(got[c].dtype == np.float64 for c in ("defocus_u", "defocus_v", "ctf_fit_res"))
            assert got["movie_id"].dtype == np.int64 and np.isnan(got["defocus_u"].iloc[-1])
        assert cu._with_pending(prj, mc)["movie_id"].tolist() == [1, 2]
    finally:
        cu.forget_pending(mc)


def test_figure_without_statistics_and_flag_counts_of_kept_only(tmp_path):
    """curate._figure divided by zero when no statistic had a finite value (every column NaN: single images imported
    without CTF and motion), and its "flagged, kept" note counted flagged micrographs that were rejected (by a limit
    or by the user) too; the summary's flag_counts counts the kept ones only."""
    import matplotlib
    matplotlib.use("Agg")
    from celeris import curate as cu
    lim = {c: [None, None] for c in cu._LIMITS}
    empty = pd.DataFrame(dict(movie_id=[1, 2], defocus_a=[np.nan, np.nan], accepted=[True, True], reason=["", ""],
                              flag=["", ""]))
    cu._figure(str(tmp_path / "a.png"), empty, lim, "t")          # (no ZeroDivisionError; no figure to draw)
    df = pd.DataFrame(dict(movie_id=[1, 2, 3], astigmatism_a=[100.0, 900.0, 950.0], accepted=[True, True, False],
                           reason=["", "", ""], flag=["", "astigmatism_a", "astigmatism_a"]))
    notes = []
    orig = cu.note
    try:
        cu.note = lambda ax, text, *a, **k: notes.append(text)
        cu._figure(str(tmp_path / "b.png"), df, lim, "t")
    finally:
        cu.note = orig
    assert notes == ["1 flagged, kept"]


def test_accepted_survives_its_cache_emptied_by_another_thread(tmp_path, monkeypatch):
    """curate.accepted put its entry into the module cache and then read it back by key; another thread clearing the
    cache (more than 8 jobs) in between raised KeyError. It keeps its own reference to the entry."""
    from celeris import curate as cu
    from celeris import preprocess as pp
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    raw = tmp_path / "raw"
    raw.mkdir()
    for n in ("a", "b"):
        (raw / f"{n}.tif").write_bytes(b"\0" * 64)
    imp = p.import_movies([str(raw / f"{n}.tif") for n in ("a", "b")])
    mc = p.new_job("MotionCtf", {}, [imp], "mc")
    p.set_status(mc, "finished", {})
    ids = dict(zip(p.movies()["stem"].astype(str), p.movies()["id"].astype(int)))
    for n, res in (("a", 4.0), ("b", 9.0)):
        p.add_micrograph(mc, ids[n], str(tmp_path / f"{n}.mrc"), 1.0, (64, 64),
                         pp.CTFFit(15000, 15000, 0.0, res, 1.0, {}), meta=dict(ctf_score=0.3))
    cur = cu.curate_job(p, mc, CurateSettings(mode="auto", max_ctf_fit_a=6))
    cu.run_curate(p, cur, log=lambda *a: None)

    class Evicted(dict):                     # every entry gone again as soon as it is written (another thread)
        def __setitem__(self, k, v):
            pass
    monkeypatch.setattr(cu, "_cache", Evicted())
    assert cu.accepted(p, p.job(cur.id), ids["a"]) is True
    assert cu.accepted(p, p.job(cur.id), ids["b"]) is False


def test_a_finished_curates_review_shows_the_verdicts_its_users_get(tmp_path):
    """An automatic Curate with motion_outliers stores its data-dependent drift limit when it finishes; accepted()
    (what Pick / Extract take) judges later micrographs with it. The review page recomputed the limit from every
    micrograph now, so once more arrived it showed micrographs as kept that the gate rejects."""
    from celeris import curate as cu
    from celeris import preprocess as pp
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    raw = tmp_path / "raw"
    raw.mkdir()
    names = [f"m{k}" for k in range(40)]
    for n in names:
        (raw / f"{n}.tif").write_bytes(b"\0" * 64)
    imp = p.import_movies([str(raw / f"{n}.tif") for n in names])
    mc = p.new_job("MotionCtf", {}, [imp], "mc")
    p.set_status(mc, "finished", {})
    ids = dict(zip(p.movies()["stem"].astype(str), p.movies()["id"].astype(int)))

    def add(k, drift):
        p.add_micrograph(mc, ids[f"m{k}"], str(tmp_path / f"m{k}.mrc"), 1.0, (64, 64),
                         pp.CTFFit(15000, 15000, 0.0, 4.0, 1.0, {}), meta=dict(motion_path_a=drift))
    for k in range(20):
        add(k, 3.0 if k == 0 else 1.0)
    cur = cu.curate_job(p, mc, CurateSettings(mode="auto", motion_outliers=True))
    cu.run_curate(p, cur, log=lambda *a: None)
    assert not cu.accepted(p, p.job(cur.id), ids["m0"])
    for k in range(20, 40):
        add(k, 4.0)
    cu._cache.clear()
    rows = {r["stem"]: r["keep"] for r in cu.review(p, p.job(cur.id))["rows"]}
    for n in names:
        assert rows[n] == cu.accepted(p, p.job(cur.id), ids[n]), n


def test_live_gate_judges_a_pass_from_its_cache_and_follows_replacements(tmp_path):
    """A live Curate gate judges a pass of micrographs from cached verdicts (no micrograph table read when nothing
    changed) and still follows a replaced catalog row, also one elsewhere in the job that moves the ice reference
    (thickness above the job's thinnest ice), in a pass (rejected) and for one micrograph (accepted)."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_miclimits import _project
    from celeris import curate as cu
    from celeris import preprocess as pp
    from celeris.jobs import new_job
    p, mc = _project(tmp_path, 12)
    ids = p.movies()["id"].astype(int).tolist()
    gate = new_job(p, "Curate", {"micrographs": mc.id}, dict(mode="auto", max_ice_a=200., max_phase_shift_deg=60.,
                                                              min_ctf_score=0, max_drift_a=0, max_local_rms_a=0,
                                                              max_ctf_tilt_deg=0, max_ice_ring=0))
    cu.run_curate(p, gate, log=lambda *a: None)
    p.update_params(gate, live=True)
    gate = p.job(gate.id)
    assert cu.is_live(gate)
    read, rows = p.micrographs, []

    def counted(*a, **kw):
        df = read(*a, **kw)
        rows.append(len(df))
        return df
    p.micrographs = counted
    assert cu.rejected(p, gate, ids) == set()
    rows.clear()
    assert cu.rejected(p, gate, ids) == set() and all(cu.accepted(p, gate, i) for i in ids)
    assert rows == []                                   # (judged from the cache)

    def replace(mid, **meta):
        p.add_micrograph(mc, mid, str(tmp_path / f"r{mid}.mrc"), 1.0, (64, 64),
                         pp.CTFFit(15000, 15000, 0.0, 4.0, 1.0, {}),
                         meta=dict(dict(exposure_e_a2=40.0, ice_ring=2.0, ctf_score=0.3, motion_path_a=10.0), **meta))
    replace(ids[0], phase_shift_deg=80.0)
    assert cu.rejected(p, gate, ids) == {ids[0]}
    assert not cu.accepted(p, gate, ids[0])
    replace(ids[1], exposure_e_a2=4000.0)              # a much thinner ice: every other micrograph is now thick
    assert not cu.accepted(p, gate, ids[2])
    assert cu.rejected(p, gate, ids) == set(ids) - {ids[1]}

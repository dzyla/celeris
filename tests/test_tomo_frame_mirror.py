# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoMotionCtf's frame convention (flip_y): TIFF movies are read y-flipped by default (RELION's convention), older
jobs keep the switch they were made with, and a set-wide tilt axis that is a mirror of the .mdoc's is reported as a
mirrored tomogram. Why a warning is needed: a y-mirrored tilt series with the mirrored axis is exactly the projection
of the mirrored specimen with the same depths (the defocus gradient), so nothing in the images or the CTF tells.
EMPIAR-11983 (TIFF read as stored, axis -84.4 for the .mdoc's 84.4): template matching found 8 / 17 / 7 ribosomes on
TS_044 / TS_082 / TS_081 with EMD-13270 and 465 / 423 / 145 with its mirror; EMPIAR-10988 TS_026 (TIFF), positions
scoring >= 9 sd won by the mirrored EMD-14408: 94 % read as stored, 7 % read y-flipped."""
import numpy as np

from celeris.jobspec import settings_of
from celeris.tomo_io import project_points, tilt_matrices
from celeris.tomo_preprocess import (TomoMotionCtfSettings, frame_warning, frames_flipped, hand_turn_warning,
                                     mirror_warning)


class _Job:
    def __init__(self, params):
        self.params = params


def test_auto_flips_tiff_only():
    assert frames_flipped("auto", ["/a/TS_01_001_0.0.tif", "/a/TS_01_002_3.0.tif"])
    assert frames_flipped("auto", ["/a/x.TIFF"])
    assert not frames_flipped("auto", ["/a/x.mrc", "/a/y.mrcs"])
    assert not frames_flipped("auto", ["/a/x.eer"])            # RELION reads EER as stored
    assert not frames_flipped("auto", [])
    assert frames_flipped("yes", ["/a/x.mrc"]) and frames_flipped(True, [])
    assert not frames_flipped("no", ["/a/x.tif"]) and not frames_flipped(False, ["/a/x.tif"])
    assert TomoMotionCtfSettings().flip_y == "auto"


def test_old_jobs_keep_their_switch():
    """A job made before version 2 stored flip_y as a switch (default off): it runs as it was made."""
    for stored, want in ((False, "no"), (True, "yes")):
        s = settings_of(_Job(dict(flip_y=stored, settings_version=1)), TomoMotionCtfSettings)
        assert s.flip_y == want
        assert frames_flipped(s.flip_y, ["/a/x.tif"]) is stored
    s = settings_of(_Job(dict(settings_version=1)), TomoMotionCtfSettings)       # (never given: the earlier default)
    assert s.flip_y == "no"
    s = settings_of(_Job(dict(flip_y="auto", settings_version=2)), TomoMotionCtfSettings)
    assert s.flip_y == "auto"


def test_mirror_is_invisible_to_geometry_and_defocus():
    """Images mirrored in y with the axis mirrored (psi -> -psi) are the projections of the specimen mirrored in y,
    and every point keeps its depth: the same defocus plane, so the hand vote passes either way."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3)) * 500.0
    Xm = X * np.array([1.0, -1.0, 1.0])
    tilt = np.arange(-60.0, 61.0, 3.0)
    psi = 84.4
    A = tilt_matrices(np.zeros_like(tilt), tilt, np.full_like(tilt, psi))
    Am = tilt_matrices(np.zeros_like(tilt), tilt, np.full_like(tilt, -psi))
    sh = np.zeros((len(tilt), 2))
    img = project_points(A, sh, X)
    mirrored_img = img * np.array([1.0, -1.0])
    assert np.allclose(mirrored_img, project_points(Am, sh, Xm))
    depth = np.einsum("tj,mj->tm", A[:, 2], X)
    depth_m = np.einsum("tj,mj->tm", Am[:, 2], Xm)
    assert np.allclose(depth, depth_m)
    # ... while the specimen itself is the other hand: no rotation takes X to Xm (det -1)
    H = np.linalg.lstsq(X, Xm, rcond=None)[0]
    assert np.linalg.det(H) < 0


def test_mirror_warning_names_the_fix():
    rec = dict(turn=[-1, 0], turn_text="mirrored: psi = -mdoc")
    w = mirror_warning(rec, False)
    assert "MIRRORED" in w and "flip_y yes" in w
    assert "flip_y no" in mirror_warning(rec, True)


def test_hand_turn_warning_points_to_a_chiral_check():
    """An axis the defocus gradient turned 180 deg from the .mdoc's (same line, other hand): right when the tilt images
    are the camera's view, the mirror when they were stored mirrored - only a chiral reference tells. Public lamellae
    (scripts/tomo_align_bench.py, refinements from a ribosome map and from its mirror): of three series turned so, one
    was right (the deposited tomogram the mirror), one the mirror (the .mdoc's axis right), one undecided."""
    w = hand_turn_warning(dict(turn=[1, 180], turn_text="the mdoc's + 180 deg"))
    assert "180" in w and "mirror" in w and "chiral" in w
    assert "flip_y" not in w                       # not a frame mirror: flip_y would not change it


def test_auto_decides_on_the_movies_it_reads(tmp_path):
    """A series imported with its micrographs whose movie names are TIFF files not on disk (or with use_movies off):
    the job reads the imported micrographs as they are, so it records them as not flipped, says so, and a mirror
    warning would not offer flip_y (which does not touch them)."""
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_tomo_pick_extract import APIX, write_relion_series
    from celeris import tomojobs
    from celeris.project import Project
    tilts = np.arange(-30, 31, 10.0)
    ims = np.random.default_rng(0).normal(size=(len(tilts), 64, 64)).astype(np.float32)
    star = write_relion_series(str(tmp_path / "rel"), "TS_m", ims, tilts, np.zeros((len(tilts), 2)), 25000.0, APIX,
                               (64, 64, 20))
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    for use in (True, False):                                   # (movies named .tif, none on disk / not used)
        j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", axis_search=False,
                                                                          use_movies=use))
        s2 = reg["TomoMotionCtf"].run(P, j2)
        assert P.job(j2.id).params["frames_flipped"] is False and P.job(j2.id).params["movies_read"] is False
        assert "as imported" in s2["frames"] and "y-flipped" not in s2["frames"]
    w = mirror_warning(dict(turn=[-1, 0], turn_text="mirrored"), False, movies_read=False)
    assert "MIRRORED" in w and "Run again with flip_y" not in w


def _evidence(nominal, psi_true, vote=None, seed=0):
    """A series' axis evidence as tomo_axis.measure gives it: a clear defocus gradient along psi_true (hand -1), and
    a line vote only when the images' line is a candidate line of the nominal."""
    from celeris import tomo_axis as tx
    rng = np.random.default_rng(seed)
    tilt = np.arange(-60.0, 61.0, 3.0)
    u = np.array([np.cos(np.radians(psi_true)), np.sin(np.radians(psi_true))])
    slopes = np.tan(np.radians(tilt))[:, None] * u[None] + rng.normal(size=(len(tilt), 2)) * 0.6
    ev = dict(nominal=nominal, hand=-1.0, gradient=tx.gradient_stats(tilt, slopes), line=psi_true % 180.0, peak=0.04,
              median=0.01, z=8.0, cand=[[c, 0.012] for c in tx.candidate_lines(nominal)])
    if vote is not None:
        ev.update(vote=vote % 180.0, weight=0.8)
    return ev


def test_no_mirror_claim_without_a_line_vote():
    """EER movies whose axis in the images (-95 deg) is no turn or mirror of the mdoc's (-154.08: candidate lines
    25.9 / 64.1 / 115.9 / 154.1, the nearest 21 deg away): no series votes for a line, and the decision's turn is only
    the candidate direction the defocus gradient favours ((-1, 90), psi = 90 - mdoc = -115.9). The job warned that
    the tomograms would be mirrored; they have the hand of the deposited ones. No vote, no claim."""
    from celeris import tomo_axis as tx
    evs = [_evidence(-154.08, p, seed=k) for k, p in enumerate((-95.43, -95.57, -97.21, -94.71))]
    dec = tx.decide(evs, final=True)
    assert not dec["line_known"] and dec["lines_for"] == 0
    assert tuple(dec["turn"]) == (-1, 90)                          # (what a plain rule reads as "mirrored")
    rec = dict(dec, turn_text=tx.describe_turn(tuple(dec["turn"])))
    assert frame_warning(rec, "auto") is None
    assert frame_warning(None, "auto") is None
    # the mdoc's axis turned by 180 deg without a line vote: no claim either
    assert frame_warning(dict(turn=[1, 180], line_known=False, turn_text="the mdoc's + 180 deg"), "auto") is None


def test_mirror_claim_with_line_votes():
    """TIFF movies read as stored (EMPIAR-11983: the axis at -84.4 deg in the images for the mdoc's +84.4): every
    series votes for the mirrored line, and the warning names the mirror and the fix."""
    from celeris import tomo_axis as tx
    evs = [_evidence(84.4, -84.4, vote=-84.4, seed=k) for k in range(4)]
    dec = tx.decide(evs, final=True)
    assert dec["line_known"] and int(dec["turn"][0]) == -1
    rec = dict(dec, turn_text=tx.describe_turn(tuple(dec["turn"])))
    w = frame_warning(rec, False)
    assert w and "MIRRORED" in w and "flip_y yes" in w
    evs = [_evidence(84.4, -95.6, vote=84.4, seed=k) for k in range(4)]       # the same line, the other hand
    dec = tx.decide(evs, final=True)
    assert dec["line_known"] and tuple(dec["turn"]) == (1, 180)
    w = frame_warning(dict(dec, turn_text=tx.describe_turn(tuple(dec["turn"]))), "auto")
    assert w and "turned by 180 deg" in w and "MIRRORED" not in w


def test_a_series_of_tilts_at_different_pixel_sizes_is_refused():
    """Movies binned 2 (2 A/px) beside a tilt whose movie is missing and whose imported micrograph (1 A/px) is kept:
    the series' record took one pixel size for all, and alignment / extraction read some tilts at the wrong scale."""
    import pytest
    from celeris.tomo_preprocess import check_tilt_sampling
    assert check_tilt_sampling("TS_1", {0: 2.0, 1: 2.0, 3: 2.0000001}) == 2.0
    assert check_tilt_sampling("TS_1", {}) is None
    with pytest.raises(ValueError, match="pixel size"):
        check_tilt_sampling("TS_1", {0: 2.0, 1: 1.0, 2: 2.0})


def test_motion_job_refuses_movies_binned_beside_imported_tilts(tmp_path):
    """The job's defaults with bin 2: three tilts with their TIFF movies on disk (motion-corrected to 2 x the pixel),
    the others kept as imported (1 x). On main the job finished and recorded the last tilt's pixel size for all."""
    import sys, os
    import pytest
    import tifffile
    sys.path.insert(0, os.path.dirname(__file__))
    from test_tomo_pick_extract import APIX, write_relion_series
    from celeris import tomojobs
    from celeris.project import Project
    tilts = np.arange(-30, 31, 10.0)
    rng = np.random.default_rng(0)
    ims = rng.normal(size=(len(tilts), 64, 64)).astype(np.float32)
    star = write_relion_series(str(tmp_path / "rel"), "TS_m", ims, tilts, np.zeros((len(tilts), 2)), 25000.0, APIX,
                               (64, 64, 20))
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    from celeris.tomo_io import TiltSeriesSet
    names = TiltSeriesSet.load(P, P.job(j1.id)).tilt_files(P, 0, "movie")
    assert len(names) == len(tilts)
    for m in names[:3]:
        os.makedirs(os.path.dirname(m), exist_ok=True)
        tifffile.imwrite(m, (rng.poisson(5.0, size=(4, 128, 128))).astype(np.uint8))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", axis_search=False, bin=2.0))
    with pytest.raises(ValueError, match="pixel size"):
        reg["TomoMotionCtf"].run(P, j2)


def test_a_left_out_tilt_at_another_pixel_size_does_not_stop_the_job(tmp_path):
    """The same series with the tilt whose movie is missing excluded at import (TomoImport exclude): only enabled
    tilts are views of the series, so the job runs and records the movies' pixel size."""
    import sys, os
    import tifffile
    sys.path.insert(0, os.path.dirname(__file__))
    from test_tomo_pick_extract import APIX, write_relion_series
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet
    tilts = np.arange(-30, 31, 10.0)
    rng = np.random.default_rng(1)
    ims = rng.normal(size=(len(tilts), 64, 64)).astype(np.float32)
    star = write_relion_series(str(tmp_path / "rel"), "TS_m", ims, tilts, np.zeros((len(tilts), 2)), 25000.0, APIX,
                               (64, 64, 20))
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j0 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    ts0 = TiltSeriesSet.load(P, P.job(j0.id))
    names = ts0.tilt_files(P, 0, "movie")
    miss = 3
    zv = int(np.asarray(ts0.tilts["z_value"])[ts0.rows(0)][miss])
    for k, m in enumerate(names):
        if k != miss:
            os.makedirs(os.path.dirname(m), exist_ok=True)
            tifffile.imwrite(m, (rng.poisson(5.0, size=(4, 128, 128))).astype(np.uint8))
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star, exclude=(str(zv),)))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", axis_search=False, bin=2.0))
    reg["TomoMotionCtf"].run(P, j2)
    ser = TiltSeriesSet.load(P, P.job(j2.id)).series[0]
    assert abs(float(ser["mic_apix"]) - 2 * APIX) < 1e-3, ser["mic_apix"]


def test_the_series_records_the_shape_of_its_enabled_tilts(tmp_path):
    """Imported tilts at 64 px / APIX excluded at both ends beside movies motion-corrected at bin 2 (32 px / 2 APIX):
    the series recorded the enabled tilts' pixel size but the first (excluded) image's shape, doubling the field a
    reconstruction takes on each axis. Shape and pixel size now both come from the enabled tilts."""
    import sys, os
    import tifffile
    sys.path.insert(0, os.path.dirname(__file__))
    from test_tomo_pick_extract import APIX, write_relion_series
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet
    tilts = np.arange(-30, 31, 10.0)
    rng = np.random.default_rng(2)
    ims = rng.normal(size=(len(tilts), 64, 64)).astype(np.float32)
    star = write_relion_series(str(tmp_path / "rel"), "TS_m", ims, tilts, np.zeros((len(tilts), 2)), 25000.0, APIX,
                               (64, 64, 20))
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j0 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    ts0 = TiltSeriesSet.load(P, P.job(j0.id))
    names = ts0.tilt_files(P, 0, "movie")
    zv = np.asarray(ts0.tilts["z_value"])[ts0.rows(0)]
    ends = (0, len(names) - 1)
    for k, m in enumerate(names):
        if k not in ends:
            os.makedirs(os.path.dirname(m), exist_ok=True)
            tifffile.imwrite(m, (rng.poisson(5.0, size=(4, 64, 64))).astype(np.uint8))
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star, exclude=tuple(str(int(zv[k])) for k in ends)))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", axis_search=False, bin=2.0))
    reg["TomoMotionCtf"].run(P, j2)
    ser = TiltSeriesSet.load(P, P.job(j2.id)).series[0]
    assert abs(float(ser["mic_apix"]) - 2 * APIX) < 1e-3, ser["mic_apix"]
    assert list(ser["shape"]) == [32, 32], ser["shape"]

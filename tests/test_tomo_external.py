# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Alignments of other programs (tomo_external.py, TomoImport `alignments`), no GPU: each format's reader against a
projection model written out in this file (IMOD .xf / .tlt / tilt.com with the centres and signs measured from IMOD's
outputs, records/data/imod-centre-blackbox.json; AreTomo .aln and the same alignment as an IMOD
.xf), Warp's tilt-series .xml against celeris.warp_geometry and the black-box measurement record it was written from
(records/benchmarks/warp-blackbox-spec.md, records/data/warp-blackbox-fixtures.json), the writers' round
trips, row matching and the TomoImport job. The IMOD and AreTomo models and the Warp export are checked black-box on real data by scripts/tomo_external_eval.py: tomograms the other programs reconstruct (AreTomo2
from its .aln, a deposited tomogram with its IMOD .xf, WarpTools from our exported .xml) against ours after
registration, at tomogram resolution."""
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from celeris import tomo_external as te
from celeris import tomojobs
from celeris import warp_geometry as wg
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet, project_points, tilt_matrices

RNG = np.random.default_rng(3)
FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "records", "data",
                        "warp-blackbox-fixtures.json")
with open(FIXTURES, encoding="utf-8") as _f:
    WARP_CASES = json.load(_f)["cases"]                 # the measured cases of the Warp black-box record (spec 9)
TILTS = np.arange(-54.0, 55.0, 3.0)
NX, NY = 400, 380                                       # tilt images (x, y) px
APIX = 2.5


def _truth(T=len(TILTS)):
    z = 84.0 + RNG.normal(0, 0.4, T)
    sh = RNG.normal(0, 30, (T, 2))                      # Å
    return z, sh


def _points(n=40):
    return RNG.uniform(-300, 300, (n, 3)) * np.array([1, 1, 0.4])


def _celeris_px(y_tilt, z_rot, sh_a, X, x_tilt=None, warps=None):
    """Pixel positions (T, n, 2) of points X in the tilt images (centre n / 2), with image warps (fixed point)."""
    T = len(y_tilt)
    A = tilt_matrices(np.zeros(T) if x_tilt is None else x_tilt, y_tilt, z_rot)
    u = project_points(A, sh_a, X) / APIX + np.array([NX / 2, NY / 2])
    if warps is not None:
        from celeris.tomo_warp import evaluate
        base = u.copy()
        for _ in range(20):                              # x = p + s + w(x)
            for t, w in enumerate(warps):
                if w is not None:
                    u[t] = base[t] + evaluate(w, u[t], (NY, NX)) / APIX
    return u


def _table(tilts=TILTS, z=None):
    import pandas as pd
    return pd.DataFrame(dict(tilt_deg=tilts, z_value=np.arange(len(tilts)) if z is None else z))


def _imod_want(Mi, d, tilts, b, X, delxx=0.0, size=(NX, NY)):
    """IMOD's raw-image position (T, n, 2) of points X as measured (records/data/imod-centre-blackbox.json,
    summary.projection_model / tilt_axis_in_image): aligned view = c + [Ry(tilt) Rx(b) X]_xy / pixel + (DELXX, 0),
    b = XTILTFILE value - XAXISTILT; v_raw = M^-1 (v_ali - c_ali - d) + (n - 1) / 2."""
    T = len(tilts)
    b = np.radians(np.broadcast_to(np.asarray(b, float), (T,)))[:, None]
    t = np.radians(np.asarray(tilts, float))[:, None]
    x, y, z = X[:, 0][None], X[:, 1][None], X[:, 2][None]
    y, z = y * np.cos(b) - z * np.sin(b), y * np.sin(b) + z * np.cos(b)        # Rx(b), right-handed active
    x = x * np.cos(t) + z * np.sin(t)                                          # Ry(t): x' = x cos t + z sin t
    p = np.stack([x, y], -1) / APIX + np.array([delxx, 0.0])
    return np.einsum("tij,tnj->tni", Mi, p - d[:, None]) + np.array([(size[0] - 1) / 2, (size[1] - 1) / 2])


def _write_xf(path, M, d):
    with open(path, "w", encoding="utf-8") as f:
        for t in range(len(M)):
            f.write(" ".join(f"{v:.7f}" for v in M[t].ravel()) + f" {d[t, 0]:.3f} {d[t, 1]:.3f}\n")


def test_imod_reader_matches_imods_model(tmp_path):
    """.xf M (rotation x magnification / stretch) and shifts about IMOD's centre (n - 1) / 2: the imported tilts put
    every point where IMOD's v_raw = M^-1 ([Ry(tilt) Rx(b) X]_xy / pixel - d) does, warp included, with tilt.com
    XAXISTILT a giving b = -a (measured, records/data/imod-centre-blackbox.json tilt_options: views made
    with x tilt +6 are reconstructed consistently by XAXISTILT -6, 1.8 px off with +6; the reader took +a)."""
    T = len(TILTS)
    z, _ = _truth()
    K = np.eye(2) + RNG.normal(0, 0.004, (T, 2, 2))      # magnification / stretch near 1
    Mi = te._rot2(z) @ K
    M = np.linalg.inv(Mi)
    d = RNG.normal(0, 12, (T, 2))
    xt = 1.7
    with open(tmp_path / "TS_9.xf", "w", encoding="utf-8") as f:
        for t in range(T):
            f.write(" ".join(f"{v:.7f}" for v in M[t].ravel()) + f" {d[t, 0]:.3f} {d[t, 1]:.3f}\n")
    np.savetxt(tmp_path / "TS_9.tlt", TILTS + 0.3)
    # FULLIMAGE: the aligned stack's size, transposed by the .xf's turn near 84 deg
    (tmp_path / "tilt.com").write_text(f"$tilt -StandardInput\nXAXISTILT {xt}\nFULLIMAGE {NY} {NX}\nOFFSET 0.2\n"
                                       "EXCLUDELIST 1,3-4\n", encoding="utf-8")
    al = te.read_alignment(str(tmp_path / "TS_9.xf"))
    assert al.format == "imod" and al.image_px == (NX, NY)
    cols, info = te.to_columns(al, _table(), (NY, NX), APIX, by_section=True)
    assert np.allclose(cols["y_tilt"], TILTS + 0.5) and np.allclose(cols["x_tilt"], -xt)
    assert list(np.flatnonzero(~cols["enabled"])) == [0, 2, 3]
    assert info["mag_range"][0] < 1 < info["mag_range"][1]
    X = _points()
    want = _imod_want(Mi, d, TILTS + 0.5, -xt, X)
    got = _celeris_px(cols["y_tilt"], cols["z_rot"], np.c_[cols["x_shift_a"], cols["y_shift_a"]], X,
                      cols["x_tilt"], cols["warp"])
    assert np.abs(got - want).max() < 2e-3


def test_imod_writer_round_trip(tmp_path):
    z, sh = _truth()
    out = te.write_imod(str(tmp_path), "TS_2", TILTS, z, sh / APIX, x_tilt=np.full(len(TILTS), 0.8),
                        image_px=(NX, NY), exclude=[5])
    assert os.path.basename(out["xf"]) == "TS_2.xf"
    al = te.read_imod(out["xf"])
    cols, _ = te.to_columns(al, _table(), (NY, NX), APIX, by_section=True)
    assert np.allclose(cols["z_rot"], z, atol=1e-4) and np.allclose(cols["x_tilt"], 0.8)
    assert np.allclose(np.c_[cols["x_shift_a"], cols["y_shift_a"]], sh, atol=2e-3 * APIX)
    assert all(w is None for w in cols["warp"]) and list(np.flatnonzero(~cols["enabled"])) == [5]


@pytest.mark.parametrize("xfile, xaxis", [(None, 6.0), (None, -6.0), (6.0, 0.0), (6.0, 3.0), (6.0, -3.0), (-6.0, 6.0)])
def test_imod_x_tilt_is_the_xtilt_file_minus_xaxistilt(tmp_path, xfile, xaxis):
    """x_tilt = the XTILTFILE value (0 without one) - XAXISTILT, also when both are given (measured,
    records/data/imod-centre-blackbox.json tilt_options: views with x tilt +6 are consistent with
    XAXISTILT -6, XTILTFILE +6, or XTILTFILE +3 with XAXISTILT -3, within 0.042 px; XAXISTILT +6 is 1.8 px off). The
    reader took XAXISTILT as +b and dropped it when an .xtilt file was there."""
    T = len(TILTS)
    z, _ = _truth()
    Mi = te._rot2(z)
    d = RNG.normal(0, 12, (T, 2))
    _write_xf(tmp_path / "TS_5.xf", np.linalg.inv(Mi), d)
    np.savetxt(tmp_path / "TS_5.tlt", TILTS)
    com = f"$tilt -StandardInput\nFULLIMAGE {NY} {NX}\nXAXISTILT {xaxis}\n"
    per_view = np.zeros(T)
    if xfile is not None:
        per_view = xfile + RNG.normal(0, 0.3, T)
        np.savetxt(tmp_path / "views.xtilt", per_view)                # the file tilt.com names, not <name>.xtilt
        com += "XTILTFILE views.xtilt\n"
    (tmp_path / "tilt.com").write_text(com, encoding="utf-8")
    cols, _ = te.to_columns(te.read_imod(str(tmp_path / "TS_5.xf")), _table(), (NY, NX), APIX, by_section=True)
    b = per_view - xaxis
    assert np.allclose(cols["x_tilt"], b, atol=1e-6)
    X = _points()
    A = tilt_matrices(cols["x_tilt"], cols["y_tilt"], cols["z_rot"])
    got = project_points(A, np.c_[cols["x_shift_a"], cols["y_shift_a"]], X) / APIX + np.array([NX // 2, NY // 2])
    assert np.abs(got - _imod_want(Mi, d, TILTS, b, X)).max() < 2e-3
    # and written again: XTILTFILE = x_tilt with XAXISTILT 0, read back the same
    out = te.write_imod(str(tmp_path / "w"), "TS_5", cols["y_tilt"], cols["z_rot"],
                        np.c_[cols["x_shift_a"], cols["y_shift_a"]] / APIX, x_tilt=cols["x_tilt"], image_px=(NX, NY))
    com = open(out["tilt_com"], encoding="utf-8").read()
    assert "XAXISTILT 0.0" in com and "XTILTFILE TS_5.xtilt" in com
    back = te.read_imod(out["xf"])
    assert np.allclose(back.x_tilt, b, atol=0.006)


def test_imod_xtilt_file_only_when_tilt_com_names_it(tmp_path):
    """tilt uses an x-tilt file only when tilt.com names it (XTILTFILE): an .xtilt beside the .xf is read without a
    tilt.com, and ignored by a tilt.com that names none (a stale file of an earlier export with x tilts)."""
    T = len(TILTS)
    z, sh = _truth()
    te.write_imod(str(tmp_path), "TS_3", TILTS, z, sh / APIX, x_tilt=np.full(T, 6.0), image_px=(NX, NY))
    out = te.write_imod(str(tmp_path), "TS_3", TILTS, z, sh / APIX, image_px=(NX, NY))   # again, no x tilt
    assert os.path.isfile(tmp_path / "TS_3.xtilt") and "XTILTFILE" not in open(out["tilt_com"]).read()
    assert np.allclose(te.read_imod(out["xf"]).x_tilt, 0.0)
    os.remove(out["tilt_com"])
    assert np.allclose(te.read_imod(out["xf"]).x_tilt, 6.0)


@pytest.mark.parametrize("size", [(400, 380), (401, 381)])
@pytest.mark.parametrize("delang, delxx", [(0.0, 2.0), (0.4, -3.5), (-1.0, 0.0)])
def test_imod_offset_delxx_moves_the_tilt_axis(tmp_path, size, delang, delxx):
    """tilt.com OFFSET DELANG,DELXX: DELANG is added to every tilt angle and the tilt axis crosses the aligned views at
    x = (nx - 1) / 2 + DELXX (measured, records/data/imod-centre-blackbox.json axis: OFFSET 0,2 moves it
    from 31.50 to 33.50 px, even and odd nx, within 0.004 px). The reader ignored DELXX (and refused "OFFSET a,b")."""
    nx, ny = size
    T = len(TILTS)
    z, _ = _truth()
    Mi = te._rot2(z)
    d = RNG.normal(0, 12, (T, 2))
    _write_xf(tmp_path / "TS_6.xf", np.linalg.inv(Mi), d)
    np.savetxt(tmp_path / "TS_6.tlt", TILTS)
    (tmp_path / "tilt.com").write_text(f"$tilt -StandardInput\nFULLIMAGE {ny} {nx}\nOFFSET {delang},{delxx}\n",
                                       encoding="utf-8")
    al = te.read_imod(str(tmp_path / "TS_6.xf"))
    assert al.notes.get("delxx_px", 0.0) == delxx
    cols, _ = te.to_columns(al, _table(), (ny, nx), APIX, by_section=True)
    assert np.allclose(cols["y_tilt"], TILTS + delang)
    X = _points()
    A = tilt_matrices(cols["x_tilt"], cols["y_tilt"], cols["z_rot"])
    got = project_points(A, np.c_[cols["x_shift_a"], cols["y_shift_a"]], X) / APIX + np.array([nx // 2, ny // 2])
    want = _imod_want(Mi, d, TILTS + delang, 0.0, X, delxx=delxx, size=(nx, ny))
    assert np.abs(got - want).max() < 2e-3, np.abs(got - want).max()
    # the tomogram centre (on Celeris's tilt axis) lands at aligned x = (nx - 1) / 2 + DELXX in every view
    M = np.linalg.inv(Mi)
    centre = project_points(A, np.c_[cols["x_shift_a"], cols["y_shift_a"]], np.zeros((1, 3))) / APIX \
        + np.array([nx // 2, ny // 2]) - np.array([(nx - 1) / 2, (ny - 1) / 2])
    ali = np.einsum("tij,tnj->tni", M, centre) + d[:, None]
    assert np.abs(ali[:, 0, 0] - delxx).max() < 2e-3 and np.abs(ali[:, 0, 1]).max() < 2e-3


@pytest.mark.parametrize("binby, imagebinned", [(2, 1), (2, 2), (1, 1)])
def test_imod_delxx_and_fullimage_in_raw_pixels(tmp_path, binby, imagebinned):
    """OFFSET's DELXX and FULLIMAGE are in pixels of IMAGEBINNED x the aligned stack's (tilt's man page: IMAGEBINNED
    scales OFFSET and FULLIMAGE), the aligned stack newst.com BINBYFACTOR x the raw one, the .xf in raw pixels: both
    are read as raw pixels x BINBYFACTOR / IMAGEBINNED."""
    T = len(TILTS)
    z, _ = _truth()
    Mi = te._rot2(z)
    d = RNG.normal(0, 12, (T, 2))
    _write_xf(tmp_path / "TS_2.xf", np.linalg.inv(Mi), d)
    np.savetxt(tmp_path / "TS_2.tlt", TILTS)
    f = binby / imagebinned                                       # raw pixels per tilt.com pixel
    full = (int(NY / f), int(NX / f))                             # the aligned stack (turned), in tilt.com's pixels
    (tmp_path / "tilt.com").write_text(f"$tilt -StandardInput\nIMAGEBINNED {imagebinned}\nFULLIMAGE {full[0]} "
                                       f"{full[1]}\nOFFSET 0,1.5\n", encoding="utf-8")
    (tmp_path / "newst.com").write_text(f"$newstack -StandardInput\nBINBYFACTOR {binby}\n", encoding="utf-8")
    al = te.read_imod(str(tmp_path / "TS_2.xf"))
    assert al.image_px == (NX, NY) and al.notes["delxx_px"] == pytest.approx(1.5 * f)
    cols, _ = te.to_columns(al, _table(), (NY, NX), APIX, by_section=True)
    X = _points()
    A = tilt_matrices(cols["x_tilt"], cols["y_tilt"], cols["z_rot"])
    got = project_points(A, np.c_[cols["x_shift_a"], cols["y_shift_a"]], X) / APIX + np.array([NX // 2, NY // 2])
    assert np.abs(got - _imod_want(Mi, d, TILTS, 0.0, X, delxx=1.5 * f)).max() < 2e-3


COM_CASES = [   # (what, IMAGEBINNED, newst.com text or None, the raw stack beside the .xf, raw px per tilt.com px)
    ("the stack as it is", 1, "$newstack -StandardInput\n", False, 1.0),
    ("newstack binning, tilt told", 4, "BinByFactor\t4\n", False, 1.0),
    ("newstack binning, tilt not told", 1, "BinByFactor 2\n", False, 2.0),
    ("a stack binned before, tilt told", 4, "$newstack -StandardInput\n", False, 0.25),
    ("newstack binning and shrinking", 4, "BinByFactor 2\nShrinkByFactor 2\n", False, 1.0),
    ("newstack shrinking", 4, "ShrinkByFactor\t4\n", False, 1.0),
    ("no newst.com, no stack", 4, None, False, 1.0),
    ("no newst.com, a stack binned before beside the .xf", 4, None, True, 0.25),
    ("no newst.com, the raw stack beside the .xf", 4, None, True, 1.0),
]


@pytest.mark.parametrize("what, binned, newst, stack, f", COM_CASES, ids=[c[0] for c in COM_CASES])
def test_imod_com_pixel_factor_cases(tmp_path, what, binned, newst, stack, f):
    """tilt.com's FULLIMAGE and OFFSET in raw-stack pixels for every way the aligned stack is binned
    (tomo_external.com_pixel_factor's table), with etomo's tab between key and value: read as `Key value` only, every
    entry of a tab-separated tilt.com (OFFSET, EXCLUDELIST, FULLIMAGE, IMAGEBINNED, XAXISTILT) was dropped without a
    word. The reductions of BinByFactor and ShrinkByFactor multiply (one of them was lost); a newst.com that does not
    bin with IMAGEBINNED 4 is a stack binned before (factor 1 / 4); without a newst.com the factor is the stack's size
    over FULLIMAGE, and with neither IMAGEBINNED is taken as newstack's binning, with a note."""
    T = len(TILTS)
    z, _ = _truth()
    _write_xf(tmp_path / "TS_2.xf", np.linalg.inv(te._rot2(z)), RNG.normal(0, 12, (T, 2)))
    np.savetxt(tmp_path / "TS_2.tlt", TILTS)
    full = (int(round(NY / f)), int(round(NX / f)))               # the aligned stack (turned), in tilt.com's pixels
    (tmp_path / "tilt.com").write_text(f"$tilt -StandardInput\nIMAGEBINNED\t{binned}\nFULLIMAGE\t{full[0]} {full[1]}\n"
                                       "OFFSET\t3.0 8\nEXCLUDELIST\t2\nXAXISTILT\t1.5\n", encoding="utf-8")
    if newst:
        (tmp_path / "newst.com").write_text(newst, encoding="utf-8")
    if stack:
        import mrcfile
        with mrcfile.new(str(tmp_path / "TS_2.st")) as m:
            m.set_data(np.zeros((T, NY, NX), np.float32))
    al = te.read_imod(str(tmp_path / "TS_2.xf"))
    assert al.image_px == (NX, NY)
    assert al.notes["tilt_offset_deg"] == 3.0 and al.notes["delxx_px"] == pytest.approx(8.0 * f)
    assert np.allclose(al.tilt_deg, TILTS + 3.0)
    assert list(np.flatnonzero(~np.asarray(al.enabled, bool))) == [1]
    assert np.allclose(al.x_tilt, -1.5)
    assert ("com_pixels" in al.notes) == (newst is None)


@pytest.mark.parametrize("axis, swapped", [(85.3, True), (-92.0, True), (30.0, False), (135.0, False), (0.0, False)])
def test_imod_writer_fullimage_is_the_aligned_stacks_size(tmp_path, axis, swapped):
    """write_imod's FULLIMAGE is the aligned stack's size: newstack transposes the raw size when every .xf turn is
    nearer +-90 deg than 0 (its man page; measured, records/data/imod-centre-blackbox.json rotation: 90
    deg swaps a 64 x 47 image, 30 and 135 deg do not; real series turned by 85.3 deg: tilt with FULLIMAGE of the
    aligned size CC 0.823 with Celeris's reconstruction, of the raw size 0.259). It wrote the raw size; read back,
    the raw size again."""
    T = len(TILTS)
    z = axis + RNG.normal(0, 0.4, T) * (axis not in (135.0, 0.0))
    out = te.write_imod(str(tmp_path), "TS_8", TILTS, z, RNG.normal(0, 5, (T, 2)), image_px=(NX, NY))
    full = [ln for ln in open(out["tilt_com"], encoding="utf-8").read().splitlines() if ln.startswith("FULLIMAGE")]
    assert full == [f"FULLIMAGE {NY} {NX}" if swapped else f"FULLIMAGE {NX} {NY}"]
    assert te.aligned_size((NX, NY), z) == ((NY, NX) if swapped else (NX, NY))
    al = te.read_imod(out["xf"])
    assert al.image_px == (NX, NY)
    cols, info = te.to_columns(al, _table(), (NY, NX), APIX, by_section=True)
    assert info["alignment_apix"] == pytest.approx(APIX)
    # a turn near 90 deg on only some views: newstack keeps the size
    assert te.aligned_size((NX, NY), np.r_[np.full(T - 1, 85.0), 10.0]) == (NX, NY)


@pytest.mark.parametrize("axis", [45.0, 45.00004, 44.99996, 135.00004, 134.99996])
def test_imod_fullimage_round_trip_at_the_45_deg_tie(tmp_path, axis):
    """Turns at 45 deg from 90: written and read back by the same rule on the matrices as written (7 decimals), so the
    raw size comes back whichever side of the tie the written turn falls."""
    T = len(TILTS)
    out = te.write_imod(str(tmp_path), "TS_1", TILTS, np.full(T, axis), np.zeros((T, 2)), image_px=(NX, NY))
    assert te.read_imod(out["xf"]).image_px == (NX, NY)


def test_imod_raw_size_fullimage_still_reads_at_its_scale(tmp_path):
    """A tilt.com FULLIMAGE of the raw size with an .xf turned near 90 deg (not IMOD's rule, but such files exist):
    read as transposed, to_columns sees the transposition and keeps the scale (alignment pixel = tilt-image pixel)."""
    T = len(TILTS)
    z, _ = _truth()
    _write_xf(tmp_path / "TS_4.xf", te._rot2(-z), np.zeros((T, 2)))
    np.savetxt(tmp_path / "TS_4.tlt", TILTS)
    (tmp_path / "tilt.com").write_text(f"FULLIMAGE {NX} {NY}\n", encoding="utf-8")
    al = te.read_imod(str(tmp_path / "TS_4.xf"))
    assert al.image_px == (NY, NX)
    _, info = te.to_columns(al, _table(), (NY, NX), APIX, by_section=True)
    assert info["alignment_apix"] == pytest.approx(APIX) and "transposed" in info["scale"]
    # nearly square (both readings within 1 %): the reading whose x and y scales agree
    (tmp_path / "tilt.com").write_text("FULLIMAGE 400 399\n", encoding="utf-8")
    al = te.read_imod(str(tmp_path / "TS_4.xf"))
    assert al.image_px == (399, 400)
    _, info = te.to_columns(al, _table(), (399, 400), APIX, by_section=True)
    assert info["alignment_apix"] == pytest.approx(APIX)


def test_aretomo_reader_and_its_imod_export_agree(tmp_path):
    """.aln ROT / TX / TY / TILT (pixels of RawSize) = Celeris z_rot / shift / y_tilt; the same alignment written as an
    IMOD .xf (the inverse of the .aln's rotation and shift: M = R(-ROT), d = -M (TX, TY)) and read by the IMOD reader
    gives the same tilts (but for IMOD's half-pixel centre); dark sections and binning (alignment on 2x binned images)
    handled."""
    z, sh = _truth()
    T = len(TILTS)
    keep = np.array([t for t in range(T) if t not in (0, 7)])                 # sections 0, 7 dark
    raw = (NX // 2, NY // 2)                                                  # AreTomo saw the stack binned by 2
    sh_px = sh[keep] / (2 * APIX)
    te.write_aln(str(tmp_path / "TS_3.aln"), TILTS[keep], z[keep], sh_px, raw, sections=keep, n_raw=T)
    al = te.read_alignment(str(tmp_path / "TS_3.aln"))
    assert al.notes["dark_sections"] == [0, 7] and al.image_px == raw
    cols, info = te.to_columns(al, _table(), (NY, NX), APIX, by_section=True)
    assert info["alignment_apix"] == pytest.approx(2 * APIX) and info["matched"] == T - 2
    assert list(np.flatnonzero(~cols["enabled"])) == [0, 7]
    k = keep
    assert np.allclose(cols["z_rot"][k], z[k], atol=1e-4) and np.allclose(cols["y_tilt"][k], TILTS[k], atol=0.01)
    assert np.allclose(np.c_[cols["x_shift_a"], cols["y_shift_a"]][k], sh[k], atol=0.003 * 2 * APIX)
    M = te._rot2(-z[keep])
    d = np.einsum("tij,tj->ti", M, -sh_px)
    with open(tmp_path / "TS_4.xf", "w", encoding="utf-8") as f:
        for t in range(len(keep)):
            f.write(" ".join(f"{v:.7f}" for v in M[t].ravel()) + f" {d[t, 0]:.4f} {d[t, 1]:.4f}\n")
    np.savetxt(tmp_path / "TS_4.tlt", TILTS[keep])
    (tmp_path / "tilt.com").write_text(f"FULLIMAGE {raw[1]} {raw[0]}\n", encoding="utf-8")     # aligned (turned)
    ci, _ = te.to_columns(te.read_imod(str(tmp_path / "TS_4.xf")), _table(TILTS[keep]), (NY, NX), APIX,
                          by_section=True)
    assert np.allclose(ci["z_rot"], z[keep], atol=1e-4)
    assert np.allclose(np.c_[ci["x_shift_a"], ci["y_shift_a"]] + 0.5 * APIX, sh[keep], atol=0.01)


# ------------------------------------------------------------------------------------------------------------ Warp
# Warp's model in these tests is celeris.warp_geometry (written from the black-box specification
# records/benchmarks/warp-blackbox-spec.md, "spec") and its measurement record (FIXTURES), never re-derived here.
def _grid_xml(root, tag, arr, shuffle=None):
    """A grid element (spec 3.1) from [Depth][Height][Width] or, 4D, [Duration][Depth][Height][Width] node values;
    nodes written X fastest, then Y, Z, W, or in the order of the generator `shuffle`."""
    arr = np.asarray(arr, np.float64)
    volume = arr.ndim == 4
    a4 = arr if volume else arr[None]
    nw, nz, ny, nx = a4.shape
    att = dict(Width=str(nx), Height=str(ny), Depth=str(nz), MarginX="0", MarginY="0", MarginZ="0")
    if volume:
        att["Duration"] = str(nw)
    el = ET.SubElement(root, tag, att)
    idx = list(np.ndindex(nw, nz, ny, nx))
    for i in (shuffle.permutation(len(idx)) if shuffle is not None else range(len(idx))):
        w, z, y, x = idx[i]
        node = dict(X=str(x), Y=str(y), Z=str(z), Value=repr(float(a4[w, z, y, x])))
        if volume:
            node["W"] = str(w)
        ET.SubElement(el, "Node", node)
    return el


def _xml_of(path, xml: dict, shuffle=None) -> str:
    """A tilt-series .xml from the fixture layout (spec 9) in WarpTools' file layout (spec 3.1: UTF-8 with a byte-order
    mark, root attributes, one value per line); dimension attributes 0, 0 / 0, 0, 0 as ts_import writes them (spec 1);
    grid nodes in a shuffled order with `shuffle` (a generator)."""
    root = ET.Element("TiltSeries", dict(LevelAngleX=repr(float(xml.get("level_x", 0))),
                                          LevelAngleY=repr(float(xml.get("level_y", 0))),
                                          ImageDimensionsAngstrom="0, 0", VolumeDimensionsAngstrom="0, 0, 0"))
    for key, tag in wg.XML_ARRAYS.items():
        if key in xml:
            ET.SubElement(root, tag).text = "\n".join(str(bool(v)) if key == "use" else repr(float(v))
                                                      for v in xml[key])
    for key, tag in wg.XML_GRIDS.items():
        if key in xml:
            _grid_xml(root, tag, xml[key], shuffle)
    with open(path, "wb") as f:
        f.write(b'\xef\xbb\xbf<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="utf-8",
                                                                                    xml_declaration=False))
    return str(path)


def _warp_model(xml, image_a=(1.0, 1.0), volume_a=(1.0, 1.0, 1.0)):
    """warp_geometry's TiltSeries of a written .xml, read by warp_geometry's own reader (not read_warp). A per-tilt
    GridCTF (write_warp records one) is dropped first: that reader refuses a GridCTF that varies (spec 2.4, 8)."""
    root = ET.parse(xml).getroot()
    for tag in ("GridCTF", "GridCTFDefocusDelta", "GridCTFDefocusAngle"):
        for el in root.findall(tag):
            root.remove(el)
    return wg.read_tilt_series_xml(ET.tostring(root, encoding="unicode"), image_a, volume_a)


def _warp_pixels(model, X, image_px, apix):
    """(T, n, 2) pixels (column, row) of Celeris points X (Å from the tomogram centre) in Warp's model: warp_geometry
    .project at X_w = F X (spec 2.3), pixel_from_centered (spec 1.3: centre width_px / 2)."""
    xy = wg.project(model, np.asarray(X, np.float64) @ te.F_WARP)
    return np.moveaxis(wg.pixel_from_centered(xy, image_px, apix), 0, 1)


def _celeris_pixels(cols, X, image_px, apix):
    """(T, n, 2) pixels of points X in Celeris tilt columns (image centre n // 2)."""
    A = tilt_matrices(cols["x_tilt"], cols["y_tilt"], cols["z_rot"])
    return project_points(A, np.c_[cols["x_shift_a"], cols["y_shift_a"]], X) / apix + \
        np.array([image_px[0] // 2, image_px[1] // 2])


def test_warp_tilt_conversion_is_warp_geometrys_matrices():
    """celeris_from_warp_tilts: F M_k F = tomo_io's tilt matrix for warp_geometry's M_k (spec 2.2), level angles and
    per-tilt axes included; warp_from_celeris_tilts is its inverse (LevelAngleY folded into the angles); without the z
    mirror the columns are not Warp's matrices (the hand); warp_centre_a is half a pixel on odd axes only."""
    rng = np.random.default_rng(5)
    T = 30
    angles, axis = rng.uniform(-60, 60, T), rng.uniform(-180, 180, T)
    F = te.F_WARP
    for lx, ly in ((0.0, 0.0), (7.5, -4.0), (-12.0, 9.0)):
        x, y, z = te.celeris_from_warp_tilts(angles, axis, lx, ly)
        M = wg.tilt_matrices(angles, axis, lx, ly)
        assert np.allclose(F @ M @ F, tilt_matrices(x, y, z), atol=1e-12)
        w = te.warp_from_celeris_tilts(x, y, z)
        assert w["level_y"] == 0.0 and np.allclose(wg.tilt_matrices(w["angles"], w["axis"], w["level_x"]), M, atol=1e-12)
    x, y, z = te.celeris_from_warp_tilts(angles, axis)
    assert not np.allclose(wg.tilt_matrices(angles, axis)[:, :2], tilt_matrices(x, y, z)[:, :2], atol=1e-3)
    with pytest.raises(ValueError, match="one x tilt"):
        te.warp_from_celeris_tilts([0.0, 1.0], [0.0, 0.0], [0.0, 0.0])
    assert np.allclose(te.warp_centre_a((400, 380), 2.5), 0.0)
    assert np.allclose(te.warp_centre_a((401, 380), 2.5), [1.25, 0.0])
    assert np.allclose(te.warp_centre_a((401, 381), 2.0), [1.0, 1.0])


def test_warp_frame_agrees_with_warptools_imod_import(tmp_path):
    """The frame X_w = F X is the one in which an IMOD .xf + .tlt means the same through WarpTools' ts_import_alignments
    (spec 6.2, warp_geometry.import_imod_alignments) and through read_imod: every point lands on the same image
    position up to WarpTools' image centre (n / 2 against IMOD's (n - 1) / 2: half a pixel on both axes)."""
    T = len(TILTS)
    z, _ = _truth()
    M = te._rot2(-z)                                       # a pure rotation (spec 6.2 measured no magnification)
    d = RNG.normal(0, 12, (T, 2))
    with open(tmp_path / "TS_3.xf", "w", encoding="utf-8") as f:
        for t in range(T):
            f.write(" ".join(f"{v:.7f}" for v in M[t].ravel()) + f" {d[t, 0]:.3f} {d[t, 1]:.3f}\n")
    np.savetxt(tmp_path / "TS_3.tlt", TILTS)
    (tmp_path / "tilt.com").write_text(f"FULLIMAGE {NX} {NY}\n", encoding="utf-8")
    cols, _ = te.to_columns(te.read_imod(str(tmp_path / "TS_3.xf")), _table(), (NY, NX), APIX, by_section=True)
    lists = wg.import_imod_alignments(wg.read_xf((tmp_path / "TS_3.xf").read_text()),
                                      wg.read_tlt((tmp_path / "TS_3.tlt").read_text()), APIX)
    model = wg.TiltSeries(image_dims_a=(NX * APIX, NY * APIX), volume_dims_a=(1.0, 1.0, 1.0), **lists)
    X = _points()
    got = _celeris_pixels(cols, X, (NX, NY), APIX)
    assert np.abs(got + 0.5 - _warp_pixels(model, X, (NX, NY), APIX)).max() < 2e-3


@pytest.mark.parametrize("size", [(400, 380), (401, 381), (401, 380)])
def test_warp_reader_matches_warp_geometry(tmp_path, size):
    """write_warp -> read_warp / to_columns gives the same tilt columns back, and the imported tilts put every point where
    warp_geometry's model of the written .xml does, odd image sizes included (Warp's image centre is pixel n / 2, spec
    1.3; Celeris's n // 2: before, odd axes came in half a pixel off). LevelAngleY moves every angle (spec 2.2)."""
    nx, ny = size
    z, sh = _truth()
    T = len(TILTS)
    movies = [f"TS_5_{i:03d}_{a:.1f}.tif" for i, a in enumerate(TILTS)]
    df = np.c_[np.linspace(30000, 32000, T), np.linspace(29000, 31000, T), np.full(T, 40.0)]
    out = te.write_warp(str(tmp_path), "TS_5", TILTS, z, sh, movies, np.arange(T) * 3.0, x_tilt=np.full(T, 1.2),
                        image_a=(nx * APIX, ny * APIX), volume_a=(nx * APIX, ny * APIX, 1500.0), defocus=df, apix=APIX)
    for path in (out["xml"], out["tomostar"]):
        al = te.read_alignment(path)
        assert al.format == "warp" and al.path.endswith(".xml")     # (a .tomostar reads its .xml when there is one)
        cols, _ = te.to_columns(al, _table(TILTS), (ny, nx), APIX)
        assert np.allclose(cols["y_tilt"], TILTS) and np.allclose(cols["z_rot"], z) and np.allclose(cols["x_tilt"], 1.2)
        assert np.allclose(np.c_[cols["x_shift_a"], cols["y_shift_a"]], sh, rtol=0, atol=1e-9)
        assert np.allclose(cols["defocus_u"], df[:, 0], atol=0.5)
        assert np.allclose(cols["pre_exposure"], np.arange(T) * 3.0)
    model = _warp_model(out["xml"])
    assert np.allclose(model.angles, TILTS) and model.level_x == pytest.approx(-1.2)   # the stage tilt's sign
    assert np.allclose(np.c_[model.offset_x, model.offset_y], sh - te.warp_centre_a((nx, ny), APIX))
    X = _points()
    want = _warp_pixels(model, X, (nx, ny), APIX)
    assert np.abs(_celeris_pixels(cols, X, (nx, ny), APIX) - want).max() < 1e-6

    def level_y(root):                                     # the same geometry with LevelAngleY 2.5
        root.set("LevelAngleY", "2.5")
        root.find("Angles").text = "\n".join(repr(float(a) - 2.5) for a in TILTS)
    _edit_xml(out["xml"], level_y)
    c2, _ = te.to_columns(te.read_alignment(out["xml"]), _table(TILTS), (ny, nx), APIX)
    assert np.allclose(c2["y_tilt"], TILTS)
    assert np.abs(_warp_pixels(_warp_model(out["xml"]), X, (nx, ny), APIX) - want).max() < 1e-6
    R = tilt_matrices(np.array([10.0]), np.array([20.0]), np.array([30.0]))
    Xw, Rw = te.warp_frame(X[:1], R)
    assert np.allclose(Xw, X[:1] * [1, 1, -1]) and np.isclose(np.linalg.det(Rw[0]), 1)
    # Warp's own tilt angle (wrpAngleTilt) is the stage tilt: a series imported with nominal angles +a reads -a
    os.remove(out["xml"])
    al = te.read_alignment(out["tomostar"])
    cols, _ = te.to_columns(al, _table(TILTS[::-1]), (ny, nx), APIX)
    assert cols["enabled"].all() and np.allclose(cols["y_tilt"], TILTS[::-1])
    assert np.allclose(np.c_[cols["x_shift_a"], cols["y_shift_a"]], sh[::-1], rtol=0, atol=1e-4)   # (4 decimals)


@pytest.mark.parametrize("case", WARP_CASES, ids=[c["id"] for c in WARP_CASES])
def test_warp_import_reproduces_the_measured_positions(tmp_path, case):
    """Every measured case of the black-box record through Celeris's side: the .xml read by read_warp, its rigid tilts
    as Celeris columns at X = F P and its grids by grid_shifts reproduce the positions WarpTools printed, within the
    record's tolerance (Å from Warp's image centre: the shifts as read, before to_columns moves them to Celeris's)."""
    shuffle = np.random.default_rng(1) if case.get("node_order_in_file") == "shuffled" else None
    al = te.read_warp(_xml_of(tmp_path / "TS_1.xml", case["xml"], shuffle))
    P = np.asarray(case["points_a"], np.float64)
    X = P @ te.F_WARP
    xy = project_points(tilt_matrices(al.x_tilt, al.tilt_deg, al.z_rot), al.shifts, X)
    n = 0
    for k in range(len(al.tilt_deg)):
        d = te.grid_shifts(al, k, X, case["volume_dims_a"], case["image_dims_a"]) if al.grids else np.zeros((len(P), 2))
        for p in range(len(P)):
            e = case["expected_xy_a"][p][k]
            if e is None:
                assert not al.enabled[k]
                continue
            assert np.abs(xy[k, p] + d[p] - e).max() <= case["tolerance_a"], (k, p, xy[k, p] + d[p], e)
            n += 1
    assert n > 0


def test_warp_grid_shifts_on_celeris_tilts(tmp_path):
    """grid_shifts added to the imported Celeris tilts (to_columns) put every point where warp_geometry's full model
    does (spec 2.3, 3.2-3.4): odd image size, level angles, per-tilt axes and offsets, a GridMovement with 5 tilt nodes
    for 37 tilts, a volume warp over the dose, points outside the tomogram."""
    rng = np.random.default_rng(8)
    T = len(TILTS)
    nx, ny = 401, 381
    image_a, vol_a = (nx * APIX, ny * APIX), (1100.0, 1000.0, 400.0)
    xml = dict(angles=TILTS - 1.5, axis=84.0 + rng.normal(0, 0.5, T), offset_x=rng.normal(0, 30, T),
               offset_y=rng.normal(0, 30, T), level_x=4.0, level_y=1.5, dose=3.0 * rng.permutation(T),
               movement_x=rng.normal(0, 8, (5, 3, 4)), movement_y=rng.normal(0, 8, (5, 3, 4)),
               volume_x=rng.normal(0, 8, (3, 2, 2, 2)), volume_y=rng.normal(0, 8, (3, 2, 2, 2)),
               volume_z=rng.normal(0, 8, (3, 2, 2, 2)))
    al = te.read_warp(_xml_of(tmp_path / "TS_2.xml", xml))
    te.check_grids(al, image_a=image_a, volume_a=vol_a)
    cols, _ = te.to_columns(al, _table(TILTS), (ny, nx), APIX)
    k = te.match_rows(al, _table(TILTS), False)
    assert np.array_equal(k, np.arange(T))
    X = rng.uniform(-0.7, 0.7, (50, 3)) * np.array(vol_a)
    got = _celeris_pixels(cols, X, (nx, ny), APIX)
    for t in range(T):
        got[t] += te.grid_shifts(al, k[t], X, vol_a, image_a) / APIX
    want = _warp_pixels(wg.TiltSeries.from_dict(xml, image_a, vol_a), X, (nx, ny), APIX)
    assert np.abs(got - want).max() < 1e-6
    with pytest.raises(ValueError, match="Dose"):           # a volume warp over time needs a Dose list that varies
        al.dose = np.zeros(T)
        te.check_grids(al, image_a=image_a, volume_a=vol_a)


def test_find_alignments_and_matching(tmp_path):
    d = tmp_path / "al"
    (d / "TS_1").mkdir(parents=True)
    for n in ("TS_1/TS_1.xf", "TS_1/TS_1_fid.xf", "TS_1/TS_1.prexf", "TS_2_st.xf", "TS_2.aln", "TS_3.xml", "notes.xml"):
        (d / n).write_text("<TiltSeries>\n" if n.endswith(".xml") and n.startswith("TS") else "<Other/>\n", encoding="utf-8")
    f = te.find_alignments(str(d))
    assert set(f) == {"TS_1", "TS_2", "TS_3"}
    assert f["TS_1"].endswith("TS_1.xf") and f["TS_2"].endswith("TS_2.aln")
    # matching by angle: refined angles (+0.4) of the same tilts pair by rank; a missing tilt by nearest
    al = te.ExternalAlignment("x", "aretomo", "x.aln", tilt_deg=TILTS[1:] + 0.4, z_rot=np.zeros(len(TILTS) - 1),
                              x_tilt=np.zeros(len(TILTS) - 1), shifts=np.zeros((len(TILTS) - 1, 2)))
    k = te.match_rows(al, _table(TILTS[::-1]), by_section=False)
    assert k[-1] == -1 and np.allclose(al.tilt_deg[k[:-1]], TILTS[::-1][:-1] + 0.4)
    full = te.ExternalAlignment("x", "aretomo", "x.aln", tilt_deg=TILTS + 0.4, z_rot=np.zeros(len(TILTS)),
                                x_tilt=np.zeros(len(TILTS)), shifts=np.zeros((len(TILTS), 2)))
    assert np.allclose(full.tilt_deg[te.match_rows(full, _table(TILTS[::-1]), False)], TILTS[::-1] + 0.4)


def test_tomoimport_alignments_job(tmp_path):
    """A tilt stack with its .aln: aligned as imported (columns, record, summary); the same alignment given to an
    earlier import of the stack; a CTF-only motion job keeps it; a wrongly sized alignment is refused."""
    import mrcfile

    from celeris import tomo_preprocess as tp
    d = tmp_path / "st"
    d.mkdir()
    T = len(TILTS)
    with mrcfile.new(str(d / "TS_6.st")) as m:
        m.set_data(RNG.normal(0, 1, (T, NY, NX)).astype(np.float32))
        m.voxel_size = APIX
    np.savetxt(d / "TS_6.rawtlt", TILTS)
    z, sh = _truth()
    al = tmp_path / "aln"
    al.mkdir()
    te.write_aln(str(al / "TS_6.aln"), TILTS + 0.2, z, sh / APIX, (NX, NY))
    P = Project(str(tmp_path / "prj"))
    base = dict(stacks=str(d), tilt_axis_deg=84.0, dose_per_tilt=3.0)
    j = tomojobs.new_job(P, "TomoImport", {}, dict(base, alignments=str(al)))
    s = TiltSeriesSet.load(P, j)
    r = s.rows(0)
    zv = np.asarray(s.tilts["z_value"])[r]
    assert s.series[0]["aligned"] and s.series[0]["alignment"]["format"] == "aretomo"
    assert np.allclose(np.asarray(s.tilts["z_rot"])[r], z[zv], atol=1e-3)
    assert np.allclose(np.asarray(s.tilts["x_shift_a"])[r], sh[zv, 0], atol=0.01)
    summ = P.summary_of(j)
    assert summ["aligned"] and summ["alignments"][0]["matched"] == T
    j0 = tomojobs.new_job(P, "TomoImport", {}, base)
    j1 = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=str(al / "TS_6.aln")))
    s1 = TiltSeriesSet.load(P, j1)
    assert s1.series[0]["aligned"] and np.allclose(s1.tilts["y_shift_a"], s.tilts["y_shift_a"])
    m = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none"))
    tp.run_tomo_motion(P, m, log=lambda *a: None)
    sm = TiltSeriesSet.load(P, m)
    assert sm.series[0]["aligned"] and np.allclose(sm.tilts["z_rot"], s1.tilts["z_rot"])
    te.write_aln(str(al / "TS_6.aln"), TILTS, z, sh / APIX, (NY, NX))            # transposed images
    with pytest.raises(ValueError, match="transposed"):
        tomojobs.new_job(P, "TomoImport", {}, dict(base, alignments=str(al)))
    with pytest.raises(ValueError, match="either"):
        tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(base, alignments=str(al)))


def test_aretomo3_one_based_sections_and_negated_angles(tmp_path):
    """AreTomo3 numbers sections from 1 (its loader reads a file as 0-based only when a 0 appears): a stack import
    matches every tilt to its own row, the _CTF.txt (micrograph numbers 1-based) too; a file whose angles are the
    nominal ones negated pairs by -angle (and its series' hand is turned); a tomogram beside an .xf is not its stack."""
    import mrcfile
    T = len(TILTS)
    z, sh = _truth()
    lines = ["# AreTomo Alignment / Priims bprmMn", f"# RawSize = {NX} {NY} {T}", "# NumPatches = 0",
             "# AlphaOffset =     0.00", "# BetaOffset =     0.00",
             "# SEC     ROT         GMAG       TX          TY      SMEAN     SFIT    SCALE     BASE     TILT"]
    for i in range(T):
        lines.append(f"{i + 1:5d}  {z[i]:9.4f}  {1:9.5f}  {sh[i, 0] / APIX:9.3f}  {sh[i, 1] / APIX:9.3f}  1.00  1.00  "
                     f"1.00  0.00  {TILTS[i]:8.2f}")
    (tmp_path / "TS_7.aln").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df = 20000 + 100 * np.arange(T)
    np.savetxt(tmp_path / "TS_7_CTF.txt", np.c_[np.arange(1, T + 1), df, df - 500, np.full(T, 30.0)])
    al = te.read_aln(str(tmp_path / "TS_7.aln"))
    assert al.notes["section_base"] == 1 and list(al.section[:3]) == [0, 1, 2]
    cols, info = te.to_columns(al, _table(), (NY, NX), APIX, by_section=True)
    assert info["matched"] == T and np.allclose(cols["z_rot"], z, atol=1e-3)
    assert np.allclose(cols["x_shift_a"], sh[:, 0], atol=0.01) and np.allclose(cols["defocus_u"], df)
    # angles negated relative to the nominal ones, matched by angle (no sections)
    lop = np.arange(-48.0, 61.0, 3.0)                                       # (a lopsided range: the sign shows)
    neg = te.ExternalAlignment("x", "aretomo", "x.aln", tilt_deg=-lop[::-1] + 0.2, z_rot=np.zeros(len(lop)),
                               x_tilt=np.zeros(len(lop)), shifts=np.zeros((len(lop), 2)))
    k = te.match_rows(neg, _table(lop), by_section=False)
    assert (k >= 0).all() and np.allclose(-neg.tilt_deg[k], lop - 0.2) and neg.notes.get("angles_negated")
    # a tomogram TS_9.mrc beside TS_9.xf (nz != number of lines): FULLIMAGE is used, not the tomogram's size
    M = te._rot2(-z)
    with open(tmp_path / "TS_9.xf", "w", encoding="utf-8") as f:
        for t in range(T):
            f.write(" ".join(f"{v:.7f}" for v in M[t].ravel()) + " 0 0\n")
    np.savetxt(tmp_path / "TS_9.tlt", TILTS)
    (tmp_path / "tilt.com").write_text(f"FULLIMAGE {NY} {NX}\n", encoding="utf-8")          # aligned (turned)
    with mrcfile.new(str(tmp_path / "TS_9.mrc")) as m:
        m.set_data(np.zeros((5, 64, 48), np.float32))
    assert te.read_imod(str(tmp_path / "TS_9.xf")).image_px == (NX, NY)


def test_warptools_utf16_xml_beside_its_tomostar(tmp_path):
    """A <name>.mrc.xml in UTF-16 (byte-order mark) beside <name>.mrc.tomostar (WarpTools 2.0.0 writes UTF-8 with a
    byte-order mark, warp-blackbox-spec 3.1; the UTF-16 case stays covered): a folder of both takes
    the .xml (its per-tilt defocus, GridCTF), and the .tomostar finds it. Read as UTF-8, the .xml's root tag was not
    recognised, the .tomostar was imported and the defocus left out."""
    T = len(TILTS)
    z, sh = _truth()
    movies = [f"TS_7_{i:03d}_{a:.1f}.tif" for i, a in enumerate(TILTS)]
    df = np.c_[np.linspace(30000, 32000, T), np.linspace(29000, 31000, T), np.full(T, 40.0)]
    out = te.write_warp(str(tmp_path / "w"), "TS_7", TILTS, z, sh, movies, np.arange(T) * 3.0,
                        image_a=(NX * APIX, NY * APIX), volume_a=(NX * APIX, NY * APIX, 1500.0), defocus=df,
                        apix=APIX)
    d = tmp_path / "m_round1"
    d.mkdir()
    text = open(out["xml"], encoding="utf-8").read().replace("encoding='utf-8'", 'encoding="utf-16"')
    (d / "TS_7.mrc.xml").write_bytes(text.encode("utf-16"))         # BOM + UTF-16 LE, as WarpTools
    (d / "TS_7.mrc.tomostar").write_bytes(open(out["tomostar"], "rb").read())
    assert te._first_tag(str(d / "TS_7.mrc.xml")) == "TiltSeries"
    f = te.find_alignments(str(d))
    assert set(f) == {"TS_7"} and f["TS_7"].endswith("TS_7.mrc.xml")
    for path in (f["TS_7"], str(d / "TS_7.mrc.tomostar")):
        al = te.read_alignment(path)
        assert al.path.endswith("TS_7.mrc.xml") and al.defocus is not None
        cols, _ = te.to_columns(al, _table(TILTS), (NY, NX), APIX)
        assert np.allclose(cols["defocus_u"], df[:, 0], atol=0.5) and np.allclose(cols["z_rot"], z)


def test_warp_dose_is_the_pre_exposure(tmp_path):
    """A Warp .xml's Dose (per tilt, e/Å^2) is imported as the tilts' pre-exposure, also onto tilt series imported before with another dose (the alignment's
    acquisition order kept); keep / a given dose_per_tilt (which wins) / a job made before the setting do not take
    it. Before, the import parsed Dose and dropped it: a 3.5 e/Å^2-per-tilt series stayed at the 3.0 it was imported with."""
    import mrcfile

    from celeris.jobspec import settings_of
    from celeris.tomo_io import TomoImportSettings
    d = tmp_path / "st"
    d.mkdir()
    T = len(TILTS)
    with mrcfile.new(str(d / "TS_8.st")) as m:
        m.set_data(RNG.normal(0, 1, (T, NY, NX)).astype(np.float32))
        m.voxel_size = APIX
    np.savetxt(d / "TS_8.rawtlt", TILTS)
    P = Project(str(tmp_path / "prj"))
    j0 = tomojobs.new_job(P, "TomoImport", {}, dict(stacks=str(d), tilt_axis_deg=84.0, dose_per_tilt=3.0))
    s0 = TiltSeriesSet.load(P, j0)
    r = s0.rows(0)
    order = np.asarray(s0.tilts["order"])[r]
    tilt = np.asarray(s0.tilts["tilt_deg"])[r]
    assert np.allclose(np.asarray(s0.tilts["pre_exposure"])[r], 3.0 * order)
    z, sh = _truth()
    rank = np.empty(T, np.int64)                          # Warp's rows by angle, each with its tilt's dose
    by_angle = np.argsort(tilt)
    rank[:] = order[by_angle]
    warp_dose = 1.75 + 3.5 * rank                         # (i + 0.5) x 3.5: an offset of half a tilt's dose
    te.write_warp(str(tmp_path / "w"), "TS_8", tilt[by_angle], z, sh, [f"m{i}.tif" for i in range(T)], warp_dose)
    xml = str(tmp_path / "w" / "warp_tiltseries" / "TS_8.xml")
    j1 = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=xml))
    s1 = TiltSeriesSet.load(P, j1)
    pre = np.asarray(s1.tilts["pre_exposure"])[r]
    assert np.allclose(pre, 1.75 + 3.5 * order), (pre[:5], order[:5])
    assert np.allclose(np.asarray(s1.tilts["dose"])[r], 3.5) and s1.series[0]["dose_per_tilt"] == pytest.approx(3.5)
    a = P.summary_of(j1)["alignments"][0]
    assert a["dose"]["per_tilt"] == pytest.approx(3.5) and a["dose"]["before"] == pytest.approx(3.0)
    j2 = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=xml, alignment_dose="keep"))
    assert np.allclose(np.asarray(TiltSeriesSet.load(P, j2).tilts["pre_exposure"])[r], 3.0 * order)
    j3 = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=xml, dose_per_tilt=2.0))
    s3 = TiltSeriesSet.load(P, j3)
    assert np.allclose(np.asarray(s3.tilts["pre_exposure"])[r], 2.0 * order)
    assert s3.series[0]["dose_per_tilt"] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="alignment_dose"):
        tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=xml, alignment_dose="mdoc"))
    old = P.job(j1.id)                                     # a job made before the setting: as it ran then
    old.params.pop("alignment_dose")
    old.params.update(settings_version=1, dose_per_tilt=5.0)
    s = settings_of(old, TomoImportSettings)
    assert s.alignment_dose == "keep" and s.dose_per_tilt == 0.0


def _append_grids(xml, move=None, vol=None):
    """Adds GridMovementX/Y (move: (2, Depth, Height, Width) Å) and GridVolumeWarpX/Y/Z (vol: (3, Duration, Depth,
    Height, Width) Å) to a written .xml."""
    def add(root):
        for c, tag in enumerate(("GridMovementX", "GridMovementY")):
            if move is not None:
                _grid_xml(root, tag, move[c])
        for c, tag in enumerate(("GridVolumeWarpX", "GridVolumeWarpY", "GridVolumeWarpZ")):
            if vol is not None:
                _grid_xml(root, tag, vol[c])
    _edit_xml(xml, add)


def test_warp_local_grids_as_image_warp(tmp_path):
    """TomoImport alignment_grids "image": GridMovement and GridVolumeWarp, fitted as per-tilt image warps, put every
    point where warp_geometry's model of the .xml does, for a movement linear over the image and a volume warp that
    changes with dose only (both exact as a 3 x 3 field + shift). "off" (the default) leaves them out (3-7 Å rms on the
    reference tube set); alignment_volume_a needs three sizes, and without it the volume warp is left out and said."""
    import mrcfile
    from celeris.tomo_extract import project_px
    from celeris.tomo_warp import warp_shifts
    d = tmp_path / "st"
    d.mkdir()
    T = len(TILTS)
    with mrcfile.new(str(d / "TS_6.st")) as m:
        m.set_data(RNG.normal(0, 1, (T, NY, NX)).astype(np.float32))
        m.voxel_size = APIX
    np.savetxt(d / "TS_6.rawtlt", TILTS)
    P = Project(str(tmp_path / "prj"))
    j0 = tomojobs.new_job(P, "TomoImport", {}, dict(stacks=str(d), tilt_axis_deg=84.0, dose_per_tilt=3.0))
    s0 = TiltSeriesSet.load(P, j0)
    order = np.asarray(s0.tilts["order"])[s0.rows(0)]
    z, sh = _truth()
    dose = 3.0 * order                                     # rows in the series' own order (by angle)
    a, b, c = RNG.normal(0, 4, T), RNG.normal(0, 6, (T, 2)), RNG.normal(0, 6, (T, 2))
    u, v = np.meshgrid(np.arange(6) / 5, np.arange(4) / 3)  # node coordinates j / (n - 1) (spec 3.1)
    move = np.stack([a[:, None, None] + b[:, 0, None, None] * u + c[:, 0, None, None] * v,
                     -a[:, None, None] + b[:, 1, None, None] * u + c[:, 1, None, None] * v])     # (2, T, 4, 6)
    vel = np.array([5.0, -3.0, 2.0])                       # the sample drifts with dose (Å over the series)
    vol = vel[:, None, None, None, None] * (np.arange(3) / 2)[None, :, None, None, None] * np.ones((3, 3, 2, 2, 2))
    Vd = (NX * APIX, NY * APIX, 1200.0)
    out = te.write_warp(str(tmp_path / "w"), "TS_6", TILTS, z, sh, [f"m{i}.tif" for i in range(T)], dose,
                        image_a=(NX * APIX, NY * APIX), apix=APIX)
    _append_grids(out["xml"], move, vol)
    X = _points()
    want = _warp_pixels(_warp_model(out["xml"], (NX * APIX, NY * APIX), Vd), X, (NX, NY), APIX)
    got = {}
    for arm, kw in (("image", dict(alignment_grids="image", alignment_volume_a=",".join(map(str, Vd)))),
                    ("off", {})):
        j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], **kw))
        s = TiltSeriesSet.load(P, j)
        rows, A, shf = s.geometry(0)
        xy, _ = project_px(A, shf, X, APIX, (NY, NX))
        kk = [int(np.argmin(np.abs(TILTS - v))) for v in np.asarray(s.tilts["tilt_deg"])[rows]]
        got[arm] = np.empty_like(xy)
        got[arm][kk] = xy + warp_shifts(s, rows, xy, (NY, NX)) / APIX     # (rows by acquisition: to the xml's order)
        if arm == "image":
            g = P.summary_of(j)["alignments"][0]["grids"]
            assert g["volume_warp"] and g["left_rms_a"] < 0.05 * g["model_rms_a"], g
    assert np.abs(got["image"] - want).max() < 0.05, np.abs(got["image"] - want).max()
    assert np.abs(got["off"] - want).max() > 2.0
    with pytest.raises(ValueError, match="alignment_volume_a"):
        tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image",
                                                                  alignment_volume_a="100,200"))
    j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image"))
    assert any("GridVolumeWarp" in w for w in P.summary_of(j)["warnings"])      # no tomogram size: said, left out


def _stack_project(tmp_path, name="TS_4"):
    """A stack import (dose 3 e/A^2 per tilt) and its acquisition order (per row)."""
    import mrcfile
    d = tmp_path / "st"
    d.mkdir()
    T = len(TILTS)
    with mrcfile.new(str(d / f"{name}.st")) as m:
        m.set_data(RNG.normal(0, 1, (T, NY, NX)).astype(np.float32))
        m.voxel_size = APIX
    np.savetxt(d / f"{name}.rawtlt", TILTS)
    P = Project(str(tmp_path / "prj"))
    j0 = tomojobs.new_job(P, "TomoImport", {}, dict(stacks=str(d), tilt_axis_deg=84.0, dose_per_tilt=3.0))
    s0 = TiltSeriesSet.load(P, j0)
    return P, j0, s0, np.asarray(s0.tilts["order"])[s0.rows(0)]


def _edit_xml(xml, fn):
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml)
    fn(tree.getroot())
    tree.write(xml, encoding="utf-8", xml_declaration=True)


def test_warp_grids_take_the_tilt_images_size(tmp_path):
    """GridMovement is normalised by the tilt images' size (spec 1, 3.2), whatever the .xml's ImageDimensionsAngstrom
    says (0, 0 from ts_import, the image size from ts_import_alignments, or another value: WarpTools' positions do not
    depend on it, spec 1): the fitted field is the same in each case. Before, the size came from the .xml alone (or
    another element of it) and a WarpTools .xml with 0, 0 had its grids refused."""
    from celeris.tomo_warp import read_warp as read_fields
    P, j0, s0, order = _stack_project(tmp_path)
    T = len(TILTS)
    z, sh = _truth()
    out = te.write_warp(str(tmp_path / "w"), "TS_4", TILTS, z, sh, [f"m{i}.tif" for i in range(T)], 3.0 * np.arange(T))
    u, v = np.meshgrid(np.arange(2.0), np.arange(2.0))
    _append_grids(out["xml"], np.stack([np.broadcast_to(2.0 + 3 * u, (T, 2, 2)), np.broadcast_to(-1.0 + 2 * v, (T, 2, 2))]))
    got = []
    for dims in ("0, 0", f"{NX * APIX}, {NY * APIX}", f"{1.6 * NX * APIX}, {NY * APIX}"):
        _edit_xml(out["xml"], lambda root: root.set("ImageDimensionsAngstrom", dims))
        j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image"))
        g = P.summary_of(j)["alignments"][0]["grids"]
        assert g["model_rms_a"] > 1.0 and g["left_rms_a"] < 0.05 * g["model_rms_a"], (dims, g)
        s = TiltSeriesSet.load(P, j)
        rows = s.rows(0)
        got.append((np.c_[s.tilts["x_shift_a"], s.tilts["y_shift_a"]], read_fields(s, rows)))
    for sh_i, f_i in got[1:]:
        assert np.array_equal(got[0][0], sh_i)
        assert all((a is None and b is None) or (a is not None and b is not None and a[0] == b[0]
                                                 and np.array_equal(a[1], b[1])) for a, b in zip(got[0][1], f_i))


def test_alignment_dose_without_a_dose_is_not_taken(tmp_path):
    """A Warp xml whose Dose is all 0 (imported without a dose) or does not rise over the acquisition order carries no
    dose: alignment_dose auto keeps the series' pre-exposures and says so (before: every pre-exposure became 0, no
    warning, and the dose weighting was gone)."""
    P, j0, s0, order = _stack_project(tmp_path)
    r = s0.rows(0)
    tilt = np.asarray(s0.tilts["tilt_deg"])[r]
    by_angle = np.argsort(tilt)
    T = len(TILTS)
    z, sh = _truth()
    for label, dose in (("zero", np.zeros(T)), ("falling", 100.0 - 3.0 * order[by_angle])):
        out = te.write_warp(str(tmp_path / label), "TS_4", tilt[by_angle], z, sh, [f"m{i}.tif" for i in range(T)], dose)
        j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"]))
        s = TiltSeriesSet.load(P, j)
        assert np.allclose(np.asarray(s.tilts["pre_exposure"])[r], 3.0 * order), label
        assert any("dose is not used" in w for w in P.summary_of(j)["warnings"]), label


def test_odd_warp_grids_import_with_grids_off(tmp_path):
    """Grids outside the measured rules - a node past the grid's size, a sparse grid (Depth larger than its nodes),
    non-zero margins (spec 3.1, 8) - leave the global alignment importable with alignment_grids off (a warning) and are
    refused with a reason with it on. A dense GridMovement whose depth is not one node per tilt is evaluated (t = k /
    (T - 1), spec 3.2) and imports (before: refused, one node per tilt was required)."""
    P, j0, s0, order = _stack_project(tmp_path)
    T = len(TILTS)
    z, sh = _truth()

    def xml_with(fn, label, depth=T):
        out = te.write_warp(str(tmp_path / label), "TS_4", TILTS, z, sh, [f"m{i}.tif" for i in range(T)],
                            3.0 * np.arange(T), image_a=(NX * APIX, NY * APIX), apix=APIX)
        _append_grids(out["xml"], 1.0 + RNG.normal(0, 0.5, (2, depth, 4, 6)), np.ones((3, 3, 2, 2, 2)))
        _edit_xml(out["xml"], fn)
        return out["xml"]

    def past(root):
        ET.SubElement(root.find("GridMovementX"), "Node", dict(X="9", Y="0", Z="0", Value="1.0"))

    def depth(root):
        root.find("GridMovementY").set("Depth", str(T + 3))

    def margin(root):
        root.find("GridMovementX").set("MarginX", "0.08")

    for label, fn, why in (("past", past, "cannot be read"), ("depth", depth, "sparse"), ("margin", margin, "margins")):
        xml = xml_with(fn, label)
        j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=xml))
        s = TiltSeriesSet.load(P, j)
        assert s.series[0]["aligned"], label
        assert any("not imported" in w for w in P.summary_of(j)["warnings"]), label
        with pytest.raises(ValueError, match=why):
            tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=xml, alignment_grids="image"))
    xml = xml_with(lambda root: None, "depth5", depth=5)
    j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=xml, alignment_grids="image"))
    assert P.summary_of(j)["alignments"][0]["grids"]["model_rms_a"] > 0.5


def test_warp_grid_values_dose_and_writer_refusals(tmp_path):
    """A grid holding a value that is not finite is unreadable (before: the grid was dropped without a word); it blocks
    alignment_grids "image" only where it would be used (an unreadable GridVolumeWarp without alignment_volume_a leaves
    the GridMovement importable); a volume warp over time with a Dose that is not finite is refused (before: an
    IndexError in the evaluation); write_warp refuses image_a without apix (the pixel count sets Warp's centre)."""
    P, j0, s0, order = _stack_project(tmp_path)
    T = len(TILTS)
    z, sh = _truth()
    kw = dict(image_a=(NX * APIX, NY * APIX), apix=APIX)
    move, vol = 1.0 + RNG.normal(0, 0.5, (2, T, 4, 6)), np.ones((3, 3, 2, 2, 2))
    out = te.write_warp(str(tmp_path / "n"), "TS_4", TILTS, z, sh, [f"m{i}.tif" for i in range(T)], 3.0 * np.arange(T),
                        **kw)
    _append_grids(out["xml"], move, vol)
    _edit_xml(out["xml"], lambda root: root.find("GridVolumeWarpX").find("Node").set("Value", "nan"))
    assert "GridVolumeWarpX" in te.read_warp(out["xml"]).grids["unreadable"]
    j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image"))
    assert P.summary_of(j)["alignments"][0]["grids"]["model_rms_a"] > 0.5
    with pytest.raises(ValueError, match="not finite"):
        tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image",
                                                                  alignment_volume_a="1000,950,1200"))
    out = te.write_warp(str(tmp_path / "d"), "TS_4", TILTS, z, sh, [f"m{i}.tif" for i in range(T)], 3.0 * np.arange(T),
                        **kw)
    _append_grids(out["xml"], move, vol)
    al = te.read_warp(out["xml"])
    te.check_grids(al, image_a=kw["image_a"], volume_a=(1000.0, 950.0, 1200.0))
    al.dose[3] = np.nan
    with pytest.raises(ValueError, match="Dose"):
        te.check_grids(al, image_a=kw["image_a"], volume_a=(1000.0, 950.0, 1200.0))
    with pytest.raises(ValueError, match="apix"):
        te.write_warp(str(tmp_path / "a"), "TS_4", TILTS, z, sh, [f"m{i}.tif" for i in range(T)], 3.0 * np.arange(T),
                      image_a=(401 * APIX, NY * APIX))


def _grid_angle(root, T, value=lambda t: 0.5):
    import xml.etree.ElementTree as ET
    g = ET.SubElement(root, "GridAngleX", dict(Width="1", Height="1", Depth=str(T), MarginX="0", MarginY="0",
                                                MarginZ="0"))
    for t in range(T):
        ET.SubElement(g, "Node", dict(X="0", Y="0", Z=str(t), Value=str(value(t))))


def test_warp_grid_angle_alone_writes_no_image_warp(tmp_path):
    """A Warp xml whose only local grid is a GridAngle (readable or not) has nothing for alignment_grids "image" to
    fit: the tilts get no image warp (before: a zero-valued 3 x 3 warp on every tilt), and the GridAngle is said not
    to be imported."""
    P, j0, s0, order = _stack_project(tmp_path)
    T = len(TILTS)
    z, sh = _truth()
    for label, value in (("readable", lambda t: 0.3 + 0.01 * t), ("unreadable", lambda t: "abc" if t == 2 else 0.4)):
        out = te.write_warp(str(tmp_path / label), "TS_4", TILTS, z, sh, [f"m{i}.tif" for i in range(T)],
                            3.0 * np.arange(T), image_a=(NX * APIX, NY * APIX), apix=APIX)
        _edit_xml(out["xml"], lambda root: _grid_angle(root, T, value))
        j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image"))
        s = TiltSeriesSet.load(P, j)
        assert s.series[0]["aligned"], label
        assert "warp_n" not in s.tilts or not np.any(np.asarray(s.tilts["warp_n"])), label
        assert any("GridAngleX" in w and "not imported" in w for w in P.summary_of(j)["warnings"]), label



def test_warp_volume_grid_without_the_tomogram_size_writes_no_image_warp(tmp_path):
    """A GridVolumeWarp alone, without the Warp tomogram's size (alignment_volume_a: the settings' tomo_dimensions x pixel
    size, spec 1), cannot be evaluated: no image warp is written (before: zero-valued warps on every tilt, grid_shifts
    read 0) and the summary says it was left out; with the size given it is imported. An .xml's
    VolumeDimensionsAngstrom is not that size (WarpTools' positions do not depend on it, spec 1; before, it was used):
    alone the volume warp is left out, and with alignment_volume_a the same field results whatever the .xml says."""
    import xml.etree.ElementTree as ET
    P, j0, s0, order = _stack_project(tmp_path)
    T = len(TILTS)
    z, sh = _truth()
    out = te.write_warp(str(tmp_path / "v"), "TS_4", TILTS, z, sh, [f"m{i}.tif" for i in range(T)], 3.0 * np.arange(T),
                        image_a=(NX * APIX, NY * APIX), apix=APIX)

    def vol_only(root):
        for j, c in enumerate(("GridVolumeWarpX", "GridVolumeWarpY", "GridVolumeWarpZ")):
            g = ET.SubElement(root, c, dict(Width="2", Height="2", Depth="2", Duration="3"))
            for w in range(3):
                for zz in range(2):
                    for y in range(2):
                        for x in range(2):
                            ET.SubElement(g, "Node", dict(X=str(x), Y=str(y), Z=str(zz), W=str(w),
                                                          Value=repr(float([5.0, -3.0, 2.0][j] * w / 2 + x))))
    _edit_xml(out["xml"], vol_only)
    j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image"))
    s = TiltSeriesSet.load(P, j)
    assert s.series[0]["aligned"]
    assert "warp_n" not in s.tilts or not np.any(np.asarray(s.tilts["warp_n"]))
    assert any("GridVolumeWarp" in w and "left out" in w for w in P.summary_of(j)["warnings"])
    j2 = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image",
                                                                   alignment_volume_a="1600,1200,1200"))
    assert np.any(np.asarray(TiltSeriesSet.load(P, j2).tilts["warp_n"]))
    _edit_xml(out["xml"], lambda root: root.set("VolumeDimensionsAngstrom", "1600, 1200, 1200"))
    j3 = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image"))
    s3 = TiltSeriesSet.load(P, j3)
    assert "warp_n" not in s3.tilts or not np.any(np.asarray(s3.tilts["warp_n"]))
    assert any("GridVolumeWarp" in w and "left out" in w for w in P.summary_of(j3)["warnings"])
    _edit_xml(out["xml"], lambda root: root.set("VolumeDimensionsAngstrom", "3000, 2400, 1"))
    j4 = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image",
                                                                   alignment_volume_a="1600,1200,1200"))
    g2, g4 = (P.summary_of(j)["alignments"][0]["grids"] for j in (j2, j4))
    assert g4 == g2, (g2, g4)


def test_warp_grid_with_an_unreadable_margin_imports_with_grids_off(tmp_path):
    """A grid whose margin is not a number is an unreadable grid: the global alignment imports with alignment_grids
    off (before: ValueError from the reader whatever the setting) and alignment_grids "image" refuses it."""
    P, j0, s0, order = _stack_project(tmp_path)
    T = len(TILTS)
    z, sh = _truth()
    out = te.write_warp(str(tmp_path / "m"), "TS_4", TILTS, z, sh, [f"m{i}.tif" for i in range(T)], 3.0 * np.arange(T),
                        image_a=(NX * APIX, NY * APIX), apix=APIX)
    _append_grids(out["xml"], np.ones((2, T, 4, 6)), np.ones((3, 3, 2, 2, 2)))
    _edit_xml(out["xml"], lambda root: root.find("GridMovementX").set("MarginX", "n/a"))
    j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"]))
    assert TiltSeriesSet.load(P, j).series[0]["aligned"]
    assert any("not imported" in w for w in P.summary_of(j)["warnings"])
    with pytest.raises(ValueError, match="cannot be read"):
        tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image"))


def test_warp_movement_grid_on_its_own_nodes(tmp_path):
    """alignment_grid_nodes auto fits the GridMovement on its own node counts (6 x 4 here): a movement with a bend
    between every node, which no 3 x 3 field holds, puts every point where warp_geometry's model puts it; "3x3" (and
    every job made before the setting: migrate) keeps the 3 x 3 fit, which leaves pixels."""
    from celeris.tomo_extract import project_px
    from celeris.tomo_io import TomoImportSettings
    from celeris.tomo_warp import read_warp, warp_shifts
    P, j0, s0, order = _stack_project(tmp_path)
    T = len(TILTS)
    z, sh = _truth()
    out = te.write_warp(str(tmp_path / "w"), "TS_4", TILTS, z, sh, [f"m{i}.tif" for i in range(T)], 3.0 * np.arange(T),
                        image_a=(NX * APIX, NY * APIX), apix=APIX)
    _append_grids(out["xml"], RNG.normal(0, 6.0, (2, T, 4, 6)))         # node values (Å): GridMovement 6 x 4 per tilt
    X = _points()
    want = _warp_pixels(_warp_model(out["xml"], (NX * APIX, NY * APIX)), X, (NX, NY), APIX)
    err = {}
    for arm, kw in (("auto", {}), ("3x3", dict(alignment_grid_nodes="3x3"))):
        j = tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image", **kw))
        s = TiltSeriesSet.load(P, j)
        rows, A, shf = s.geometry(0)
        xy, _ = project_px(A, shf, X, APIX, (NY, NX))
        kk = [int(np.argmin(np.abs(TILTS - v))) for v in np.asarray(s.tilts["tilt_deg"])[rows]]
        got = np.empty_like(xy)
        got[kk] = xy + warp_shifts(s, rows, xy, (NY, NX)) / APIX
        err[arm] = float(np.abs(got - want).max())
        g = {f[0] for f in read_warp(s, rows) if f is not None}
        assert g == ({(6, 4)} if arm == "auto" else {3}), (arm, g)
        assert P.summary_of(j)["alignments"][0]["grids"]["grid"] == ("6x4" if arm == "auto" else "3x3")
    # (not exact: GridMovement's nodes span the image's n x apix (spec 3.2), tomo_warp's n - 1 pixels - 1 px in 400
    # here, 1 in 5760 on the tube set; the fit leaves 0.11 px at node values of 6 Å sd)
    assert err["auto"] < 0.2 and err["3x3"] > 2.0, err
    assert TomoImportSettings.migrate(dict(alignment_grids="image"), 2)["alignment_grid_nodes"] == "3x3"
    with pytest.raises(ValueError, match="nodes per axis"):
        tomojobs.new_job(P, "TomoImport", dict(tilts=j0.id), dict(alignments=out["xml"], alignment_grids="image",
                                                                  alignment_grid_nodes="12x4"))


def _aln_series(tmp_path, nom, offset, tag, drop=()):
    """An .aln whose TILT column is nom + offset (TX = the row's own number), minus the rows `drop`, and the tilts
    table of an mdoc / movie series in dose-symmetric acquisition order (matched by tilt angle)."""
    import pandas as pd
    keep = np.setdiff1d(np.arange(len(nom)), drop)
    shifts = np.c_[np.arange(len(nom), dtype=float), np.zeros(len(nom))]
    p = te.write_aln(str(tmp_path / f"TS_{tag}.aln"), (nom + offset)[keep], np.full(len(keep), 85.0), shifts[keep],
                     (1000, 1000))
    txt = open(p, encoding="utf-8").read().replace("# AlphaOffset =     0.00", f"# AlphaOffset = {offset:8.2f}")
    open(p, "w", encoding="utf-8").write(txt)
    acq = np.lexsort((nom, np.abs(nom)))
    table = pd.DataFrame(dict(tilt_deg=nom[acq], z_value=np.arange(len(nom))))
    return te.read_alignment(p), table, acq


@pytest.mark.parametrize("offset", [0.0, 0.4, 2.9, 3.2, 10.0, -10.0])
def test_a_common_tilt_offset_pairs_every_tilt_with_its_own_row(tmp_path, offset):
    """An alignment whose angles are the nominal ones plus a common offset (a lamella's pretilt as AreTomo's alpha
    offset or IMOD's OFFSET) pairs each tilt with its own row. Judged by the raw difference, an offset of 3 deg or
    more failed the rank pairing and each tilt took a neighbour's row (3.2 deg: 40 of 40 matched tilts)."""
    nom = np.arange(-60.0, 60.1, 3.0)
    al, table, acq = _aln_series(tmp_path, nom, offset, f"{offset:+.1f}")
    cols, _ = te.to_columns(al, table, (1000, 1000), 1.0, by_section=False)
    assert np.isfinite(cols["x_shift_a"]).all()
    assert np.array_equal(cols["x_shift_a"], np.argsort(np.argsort(nom[acq])).astype(float))     # TX = the row number
    assert np.allclose(cols["y_tilt"], nom[acq] + offset, atol=1e-3)
    assert not al.notes.get("angles_negated")
    # with two tilts the file left out (counts differ: nearest angle, the known offset taken out)
    al2, table, acq = _aln_series(tmp_path, nom, offset, f"d{offset:+.1f}", drop=(0, 40))
    cols, _ = te.to_columns(al2, table, (1000, 1000), 1.0, by_section=False)
    ok = np.isfinite(cols["x_shift_a"])
    assert ok.sum() == 39, ok.sum()
    assert np.array_equal(cols["x_shift_a"][ok], np.argsort(np.argsort(nom[acq]))[ok].astype(float))
    assert not al2.notes.get("angles_negated")


def test_a_small_offset_does_not_turn_the_sign_of_a_symmetric_scheme():
    """Stage angles as an mdoc records them (nominal + 0.02 deg noise) against a file's angles with a common offset
    below 3 deg: the plain pairing, never the negated one (the two tied to within the noise: 196 of 400 series were
    paired theta -> the row of -theta and had their hand turned). A file that is negated on an asymmetric range still
    pairs negated."""
    import pandas as pd
    rng = np.random.default_rng(0)
    nom = np.arange(-60.0, 60.1, 3.0)
    for _ in range(100):
        ours = nom + rng.normal(0, 0.02, len(nom))
        al = te.ExternalAlignment(name="t", format="aretomo", path="", tilt_deg=nom + rng.uniform(-2.5, 2.5),
                                  z_rot=np.zeros(len(nom)), x_tilt=np.zeros(len(nom)), shifts=np.zeros((len(nom), 2)),
                                  shift_unit="px", section=None, image_px=None)
        k = te.match_rows(al, pd.DataFrame(dict(tilt_deg=ours)), False)
        assert np.array_equal(k, np.arange(len(nom))) and not al.notes.get("angles_negated")
    asym = np.arange(-51.0, 60.1, 3.0)
    al = te.ExternalAlignment(name="t", format="aretomo", path="", tilt_deg=-asym, z_rot=np.zeros(len(asym)),
                              x_tilt=np.zeros(len(asym)), shifts=np.zeros((len(asym), 2)), shift_unit="px",
                              section=None, image_px=None)
    k = te.match_rows(al, pd.DataFrame(dict(tilt_deg=asym)), False)
    assert np.array_equal(k, np.arange(len(asym))) and al.notes.get("angles_negated")


@pytest.mark.parametrize("size", [(400, 380), (401, 381), (401, 380)])
def test_imod_centre_for_odd_and_even_images(tmp_path, size):
    """IMOD's image centre is (n - 1) / 2 (measured: newstack -xform turns and tilt's tilt axis on even and odd
    images, records/data/imod-centre-blackbox.json), the geometry's pixel n // 2: half a pixel apart for an
    even axis, the same pixel for an odd one. The reader subtracted (and the writer added) half a pixel whatever the size,
    so an .xf of odd-sized images came in half a pixel off on each odd axis."""
    nx, ny = size
    T = len(TILTS)
    z, _ = _truth()
    Mi = te._rot2(z)
    M = np.linalg.inv(Mi)
    d = RNG.normal(0, 12, (T, 2))
    with open(tmp_path / "TS_7.xf", "w", encoding="utf-8") as f:
        for t in range(T):
            f.write(" ".join(f"{v:.7f}" for v in M[t].ravel()) + f" {d[t, 0]:.3f} {d[t, 1]:.3f}\n")
    np.savetxt(tmp_path / "TS_7.tlt", TILTS)
    (tmp_path / "tilt.com").write_text(f"$tilt -StandardInput\nFULLIMAGE {ny} {nx}\n", encoding="utf-8")   # turned
    al = te.read_alignment(str(tmp_path / "TS_7.xf"))
    cols, _ = te.to_columns(al, _table(), (ny, nx), APIX, by_section=True)
    X = _points()
    A_imod = tilt_matrices(np.zeros(T), TILTS, np.zeros(T))
    p = np.einsum("tij,nj->tni", A_imod[:, :2], X) / APIX
    want = np.einsum("tij,tnj->tni", Mi, p - d[:, None]) + np.array([(nx - 1) / 2, (ny - 1) / 2])
    A = tilt_matrices(cols["x_tilt"], cols["y_tilt"], cols["z_rot"])
    got = project_points(A, np.c_[cols["x_shift_a"], cols["y_shift_a"]], X) / APIX + np.array([nx // 2, ny // 2])
    assert np.abs(got - want).max() < 2e-3, np.abs(got - want).max()
    # and written again: the same .xf
    out = te.write_imod(str(tmp_path / "w"), "TS_7", cols["y_tilt"], cols["z_rot"],
                        np.c_[cols["x_shift_a"], cols["y_shift_a"]] / APIX, image_px=(nx, ny))
    back = np.loadtxt(out["xf"])
    assert np.abs(back[:, 4:] - d).max() < 2e-3 and np.abs(back[:, :4] - M.reshape(T, 4)).max() < 1e-5


def test_relion_star_of_a_set_with_one_series_without_a_tomogram(tmp_path):
    """TomoReconstruct of a set with a series that is not aligned gives tomogram columns for the others only: the
    global table then holds the series with a tomogram, sizes as integers and no nan / None field, and reads back
    (rows of unlike keys wrote '400.000000' sizes for every series and 'nan ... None' for that one: refused by our
    own reader, and by any strict one)."""
    import mrcfile

    from celeris.star import read_star
    from celeris.tomo_io import read_relion_tilt_series, write_relion_tilt_series
    rng = np.random.default_rng(1)
    d = tmp_path / "st"
    d.mkdir()
    T = len(TILTS)
    for nm in ("TS_8", "TS_9"):
        with mrcfile.new(str(d / f"{nm}.st")) as m:
            m.set_data(rng.normal(0, 1, (T, NY, NX)).astype(np.float32))
            m.voxel_size = APIX
        np.savetxt(d / f"{nm}.rawtlt", TILTS)
    te.write_aln(str(d / "TS_8.aln"), TILTS + 0.3, np.full(T, 84.0), rng.normal(0, 5, (T, 2)), (NX, NY))
    P = Project(str(tmp_path / "prj"))
    imp = tomojobs.new_job(P, "TomoImport", {}, dict(stacks=str(d), tilt_axis_deg=84.0, dose_per_tilt=3.0,
                                                     alignments=str(d)))
    ts = TiltSeriesSet.load(P, imp)
    assert [bool(s.get("aligned")) for s in ts.series] == [True, False]
    tomos = {"TS_8": dict(binning=4.0, size_px=[NX, NY, 400.0], tomogram="/x/TS_8.mrc", half1="/x/h1.mrc",
                          half2="/x/h2.mrc")}
    out = write_relion_tilt_series(P, ts, str(tmp_path / "relion"), tomograms=tomos)
    text = open(out, encoding="utf-8").read()
    assert "nan" not in text.lower() and "None" not in text
    g = read_star(out)["global"]
    assert list(g["rlnTomoName"]) == ["TS_8"]
    assert [int(g[c].iloc[0]) for c in ("rlnTomoSizeX", "rlnTomoSizeY", "rlnTomoSizeZ")] == [NX, NY, 400]
    assert f" {NX}.0" not in text and " 400.0" not in text                    # (integers in the file)
    assert os.path.isfile(str(tmp_path / "relion" / "tilt_series" / "TS_9.star"))
    got = read_relion_tilt_series(out)
    assert [(s["name"], s.get("relion_tomo_size_px")) for s, _ in got] == [("TS_8", [NX, NY, 400])]
    # a star of another program with real-valued sizes and one series without a tomogram still reads
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text.replace(f" {NX} ", f" {NX}.000000 "))
    assert read_relion_tilt_series(out)[0][0]["relion_tomo_size_px"] == [NX, NY, 400]
    # no tomogram at all: every series stays (TomoAlign's export)
    out2 = write_relion_tilt_series(P, ts, str(tmp_path / "relion2"))
    assert list(read_star(out2)["global"]["rlnTomoName"]) == ["TS_8", "TS_9"]


def _aln_with_dark(tmp_path, name, dark=(3, 17), base=1, rows_reversed=False):
    """An AreTomo3 .aln (sections 1-based) of the TILTS stack with the raw sections `dark` (0-based) left out;
    rows_reversed: its rows in descending section order (an .aln of a stack in another order than its rows)."""
    T = len(TILTS)
    z, sh = _truth()
    kept = [i for i in range(T) if i not in dark][::-1 if rows_reversed else 1]
    lines = ["# AreTomo Alignment / Priims bprmMn", f"# RawSize = {NX} {NY} {T}", "# NumPatches = 0"]
    lines += [f"# DarkFrame =  {k:4d} {d + base:4d} {TILTS[d]:8.2f}" for k, d in enumerate(dark)]
    lines += ["# AlphaOffset =     0.00", "# BetaOffset =     0.00",
              "# SEC     ROT         GMAG       TX          TY      SMEAN     SFIT    SCALE     BASE     TILT"]
    for i in kept:
        lines.append(f"{i + base:5d}  {z[i]:9.4f}  {1:9.5f}  {sh[i, 0] / APIX:9.3f}  {sh[i, 1] / APIX:9.3f}  1.00  1.00  "
                     f"1.00  0.00  {TILTS[i]:8.2f}")
    (tmp_path / f"{name}.aln").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return kept


def _ctf_txt(path, numbers, df):
    """A _CTF.txt in CTFFIND's layout as AreTomo3 writes it: comment header, then micrograph number, defocus 1 and 2
    (A), azimuth (deg), phase shift (rad), correlation, fit resolution (A), dfHand."""
    head = ["# Columns: #1 micrograph number; #2 - defocus 1 [A]; #3 - defocus 2; #4 - azimuth of astigmatism; "
            "#5 - additional phase shift [radian]; #6 - cross correlation; #7 - spacing (in A) up to which CTF rings "
            "were fit successfully; #8 - dfHand"]
    rows = [f"{n:4d} {d:10.2f} {d - 500:10.2f} {30.0:8.2f} {0.0:8.2f} {0.05:8.4f} {8.0:8.4f} {1:3d}"
            for n, d in zip(numbers, df)]
    path.write_text("\n".join(head + rows) + "\n", encoding="utf-8")


def test_aretomo_ctf_rows_with_dark_frames(tmp_path):
    """A _CTF.txt beside an .aln with dark frames, in the two numberings a file can have: by the raw stack's section
    (gaps at the dark frames; a row for a dark section is not used) and 1 .. T over the kept tilts in the alignment's
    order (no gaps: read by section it gave every tilt after the first dark frame its neighbour's defocus and the last
    kept tilts none). Each tilt gets its own defocus in both."""
    T = len(TILTS)
    df_raw = 20000.0 + 100.0 * np.arange(T)                              # the defocus of raw section i
    tab = _table()
    # numbered by raw section (1-based), every section listed - also the dark ones
    kept = _aln_with_dark(tmp_path, "TS_3")
    _ctf_txt(tmp_path / "TS_3_CTF.txt", np.arange(1, T + 1), df_raw)
    al = te.read_aln(str(tmp_path / "TS_3.aln"))
    assert al.notes.get("ctf_rows", "section") == "section" and al.notes["dark_sections"] == [3, 17]
    assert np.allclose(al.defocus[:, 0], df_raw[kept]) and np.allclose(al.defocus[:, 1], df_raw[kept] - 500)
    cols, info = te.to_columns(al, tab, (NY, NX), APIX, by_section=True)
    assert info["matched"] == len(kept) and np.allclose(cols["defocus_u"][kept], df_raw[kept])
    # numbered by raw section, only the kept sections listed (gaps)
    kept = _aln_with_dark(tmp_path, "TS_4")
    _ctf_txt(tmp_path / "TS_4_CTF.txt", np.array(kept) + 1, df_raw[kept])
    al = te.read_aln(str(tmp_path / "TS_4.aln"))
    assert al.notes.get("ctf_rows", "section") == "section" and np.allclose(al.defocus[:, 0], df_raw[kept])
    # numbered 1 .. T over the kept tilts
    kept = _aln_with_dark(tmp_path, "TS_5")
    _ctf_txt(tmp_path / "TS_5_CTF.txt", np.arange(1, len(kept) + 1), df_raw[kept])
    al = te.read_aln(str(tmp_path / "TS_5.aln"))
    assert np.isfinite(al.defocus).all() and np.allclose(al.defocus[:, 0], df_raw[kept])
    assert al.notes["ctf_rows"] == "aligned"
    cols, info = te.to_columns(al, tab, (NY, NX), APIX, by_section=True)
    assert np.allclose(cols["defocus_u"][kept], df_raw[kept])
    # AreTomo2's 0-based sections, the CTF rows by section + 1
    kept = _aln_with_dark(tmp_path, "TS_6", dark=(0, 9), base=0)
    _ctf_txt(tmp_path / "TS_6_ctf.txt", np.array(kept) + 1, df_raw[kept])
    al = te.read_aln(str(tmp_path / "TS_6.aln"))
    assert al.notes["section_base"] == 0 and al.notes["ctf_rows"] == "section"
    assert np.allclose(al.defocus[:, 0], df_raw[kept])
    # numbered 1 .. T over the kept tilts beside an .aln whose rows are not in section order: the CTF file holds no
    # tilt angle, so whether its rows follow the stack's order or the alignment's is unknown - no defocus is read
    # (a guess gave every tilt another tilt's defocus), and the import says so
    kept = _aln_with_dark(tmp_path, "TS_7", rows_reversed=True)
    _ctf_txt(tmp_path / "TS_7_CTF.txt", np.arange(1, len(kept) + 1), df_raw[sorted(kept)])
    al = te.read_aln(str(tmp_path / "TS_7.aln"))
    assert al.notes["ctf_rows"] == "unmatched" and np.isnan(al.defocus).all()
    import mrcfile
    import shutil
    st, ald = tmp_path / "st7", tmp_path / "al7"
    st.mkdir()
    ald.mkdir()
    with mrcfile.new(str(st / "TS_7.st")) as m:
        m.set_data(RNG.normal(0, 1, (T, NY, NX)).astype(np.float32))
        m.voxel_size = APIX
    np.savetxt(st / "TS_7.rawtlt", TILTS)
    for f in ("TS_7.aln", "TS_7_CTF.txt"):
        shutil.copy(tmp_path / f, ald / f)
    P = Project(str(tmp_path / "prj7"))
    j = tomojobs.new_job(P, "TomoImport", {}, dict(stacks=str(st), tilt_axis_deg=84.0, dose_per_tilt=3.0,
                                                   alignments=str(ald)))
    s7 = TiltSeriesSet.load(P, j)
    assert s7.series[0]["aligned"] and not s7.series[0].get("ctf")
    assert any("TS_7: the rows of the alignment's CTF file cannot be matched" in w
               for w in P.summary_of(j)["warnings"]), P.summary_of(j)


def test_the_aretomo_and_imod_files_are_written_whole(tmp_path, monkeypatch):
    """.aln, .xf, .tlt, .rawtlt, .xtilt and tilt.com arrive by a rename of a finished temporary file, and a write
    that fails leaves the earlier file and no temporary one."""
    from celeris import pathmap
    T = len(TILTS)
    z, sh = np.full(T, 85.0), RNG.normal(0, 5, (T, 2))
    renamed, real = set(), pathmap.replace

    def spy(a, b):
        assert os.path.getsize(a) > 0
        renamed.add(os.path.abspath(str(b)))
        return real(a, b)
    monkeypatch.setattr(pathmap, "replace", spy)
    te.write_imod(str(tmp_path), "TS_9", TILTS, z, sh, x_tilt=np.full(T, 2.0), image_px=(NX, NY), raw_tilt_deg=TILTS,
                  thickness_px=300)
    te.write_aln(str(tmp_path / "TS_9.aln"), TILTS, z, sh, (NX, NY))
    files = sorted(os.path.abspath(os.path.join(tmp_path, f)) for f in os.listdir(tmp_path))
    assert files == sorted(renamed) and len(files) == 6, (files, renamed)
    before = {f: open(f, "rb").read() for f in files}

    def fail(a, b):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(pathmap, "replace", fail)
    with pytest.raises(OSError):
        te.write_aln(str(tmp_path / "TS_9.aln"), TILTS, z + 1, sh, (NX, NY))
    with pytest.raises(OSError):
        te.write_imod(str(tmp_path), "TS_9", TILTS, z + 1, sh, image_px=(NX, NY))
    assert {os.path.abspath(os.path.join(tmp_path, f)): open(os.path.join(tmp_path, f), "rb").read()
            for f in os.listdir(tmp_path)} == before


def test_a_file_being_written_is_not_found_as_an_alignment(tmp_path):
    """Our writers write a temporary file beside the final name (project._atomic: <stem>.tmp<pid>_<thread><ext>): a
    folder searched while an export writes is not read as holding another series."""
    (tmp_path / "TS_1.aln").write_text("x")
    (tmp_path / "TS_2.tmp123_456.aln").write_text("x")
    (tmp_path / "TS_3.tmp9_9.xf").write_text("x")
    assert set(te.find_alignments(str(tmp_path))) == {"TS_1"}

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoExportWarp (warp_export.py), no GPU: picks and poses of an aligned tilt series written for Warp / M and read
back (positions, poses), every particle projected by Warp's model of the written .xml / particles.star
(celeris.warp_geometry, written from the black-box specification records/benchmarks/warp-blackbox-spec.md) lands
where Celeris projects it, the tomogram's z offset included; the files M's tools read are there."""
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from celeris import tomo_external as te
from celeris import tomojobs
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet, tilt_matrices
from celeris import warp_geometry as wg
from test_tomo_external import APIX, NX, NY, TILTS, _warp_model

RNG = np.random.default_rng(7)


def _project(tmp_path):
    import mrcfile
    d = tmp_path / "st"
    d.mkdir()
    T = len(TILTS)
    with mrcfile.new(str(d / "TS_8.st")) as m:
        m.set_data(RNG.normal(0, 1, (T, NY, NX)).astype(np.float32))
        m.voxel_size = APIX
    np.savetxt(d / "TS_8.rawtlt", TILTS)
    z = 84.0 + RNG.normal(0, 0.3, T)
    sh = RNG.normal(0, 25, (T, 2))
    te.write_aln(str(d / "TS_8.aln"), TILTS + 0.3, z, sh / APIX, (NX, NY))
    P = Project(str(tmp_path / "prj"))
    imp = tomojobs.new_job(P, "TomoImport", {}, dict(stacks=str(d), tilt_axis_deg=84.0, dose_per_tilt=3.0,
                                                     alignments=str(d)))
    from celeris.tomo_pick import PICK_COLUMNS, euler, particle_uids
    pk = P.new_job("TomoPick", dict(tomograms=imp.id, mode="star"), [imp], "fake")
    ts = TiltSeriesSet.load(P, imp)
    ts.series[0]["tomogram"] = dict(z_offset_a=140.0, size_px=[NX, NY, 400], binning=1.0)
    ts.save(pk)
    n = 30
    X = RNG.uniform(-300, 300, (n, 3)) * [1, 1, 0.3] + [0, 0, 140.0]
    Ms = tilt_matrices(RNG.uniform(-90, 90, n), RNG.uniform(0, 90, n), RNG.uniform(-180, 180, n))
    Mp = tilt_matrices(np.zeros(n), np.zeros(n), RNG.uniform(-180, 180, n))
    es, ep = euler(Ms), euler(Mp)
    cols = dict(uid=particle_uids("TS_8", X), x_a=X[:, 0], y_a=X[:, 1], z_a=X[:, 2], score=np.ones(n),
                keep=np.ones(n, bool), sub_rot=es[:, 0], sub_tilt=es[:, 1], sub_psi=es[:, 2], rot=ep[:, 0],
                tilt=ep[:, 1], psi=ep[:, 2], tilt_prior=np.zeros(n), psi_prior=np.zeros(n),
                sphere=np.full(n, -1), subset=np.arange(n) % 2 + 1)
    assert set(PICK_COLUMNS) <= set(cols)
    P.table(pk, "picks").write({k: np.asarray(v) for k, v in cols.items()}, np.zeros(n, np.int32))
    P.set_status(pk, "finished", dict(picks=n))
    return P, pk, ts, X, Ms @ Mp


def test_export_round_trip_and_warps_projection(tmp_path):
    P, pk, ts, X, M = _project(tmp_path)
    j = tomojobs.new_job(P, "TomoExportWarp", dict(picks=pk.id), {})
    summ = tomojobs.tomo_registry()["TomoExportWarp"].run(P, j)
    out = os.path.join(P.job(j).path, "warp")
    assert summ["picks"] == len(X) and [w for w in summ["warnings"] if "half maps" not in w] == []
    for f in ("particles.star", "warp_tiltseries.settings", "tomostar/TS_8.tomostar", "warp_tiltseries/TS_8.xml"):
        assert os.path.isfile(os.path.join(out, f)), f
    assert len(os.listdir(os.path.join(out, "warp_frameseries", "average"))) == len(TILTS)
    root = ET.parse(os.path.join(out, "warp_tiltseries", "TS_8.xml")).getroot()
    assert os.path.isdir(root.get("DataDirectory"))
    back = __import__("celeris.warp_export", fromlist=["x"]).read_back(out)["TS_8"]
    assert np.allclose(back["X"] + [0, 0, 140.0], X, atol=1e-3) and np.allclose(back["M"], M, atol=1e-4)
    # Warp's projection of the written particles (spec 1.4: P = c a - D / 2; 2.3; 1.3) = Celeris's of the picks
    from celeris.star import read_star
    df = next(iter(read_star(os.path.join(out, "particles.star")).values()))
    vol = np.asarray(back["alignment"].tomogram_a)
    Pw = wg.centered_from_star(df[["rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"]].to_numpy(np.float64), APIX,
                               vol)
    model = _warp_model(os.path.join(out, "warp_tiltseries", "TS_8.xml"))
    warp = np.moveaxis(wg.pixel_from_centered(wg.project(model, Pw), (NX, NY), APIX), 0, 1)
    r, A, s = ts.geometry(0, enabled_only=False)
    cel = np.einsum("tij,nj->tni", A[:, :2], X) + s[:, None] + 0          # Å about the image centre
    cel = cel / APIX + np.array([NX / 2, NY / 2])
    assert np.abs(warp - cel).max() < 1e-3


def test_refusals(tmp_path):
    P, pk, ts, X, M = _project(tmp_path)
    with pytest.raises(ValueError, match="must be a"):
        tomojobs.new_job(P, "TomoExportWarp", dict(picks=1), {})
    with pytest.raises(ValueError):
        tomojobs.new_job(P, "TomoExportWarp", dict(picks=pk.id), dict(apix=-1))


def test_species_maps_hand_defocus_and_rerun(tmp_path):
    """The input's half maps / mask are written mirrored in z about voxel n // 2 (the poses are Warp's frame's); a hand
    of +1 is AreAnglesInverted True; each tilt's defocus moves by hand x A[2,2] x z0; a rerun keeps the user's files."""
    import mrcfile

    from celeris import warp_export as wx
    P, pk, ts, X, M = _project(tmp_path)
    ts.series[0]["hand"] = 1
    ts.series[0]["ctf"] = True
    T = len(ts.tilts["ts"])
    for c, v in (("defocus_u", 30000.0), ("defocus_v", 29000.0), ("defocus_angle", 10.0)):
        ts.set_column(c, np.full(T, v))
    ts.save(pk)
    os.makedirs(os.path.join(P.job(pk).path, "maps"), exist_ok=True)
    v = np.zeros((8, 8, 8), np.float32)
    v[5, 4, 4] = 1.0                                                         # z = +1 voxel from the centre
    for nm in ("j002_half1_unfil.mrc", "j002_half2_unfil.mrc", "j002_mask.mrc"):
        with mrcfile.new(os.path.join(P.job(pk).path, "maps", nm)) as m:
            m.set_data(v)
            m.voxel_size = 4.0
    j = tomojobs.new_job(P, "TomoExportWarp", dict(picks=pk.id), {})
    summ = tomojobs.tomo_registry()["TomoExportWarp"].run(P, j)
    out = os.path.join(P.job(j).path, "warp")
    with mrcfile.open(summ["species_maps"]["half1"]) as m:
        w = np.asarray(m.data)
    assert w[3, 4, 4] == 1.0 and w.sum() == 1.0                              # z = -1 voxel
    root = ET.parse(os.path.join(out, "warp_tiltseries", "TS_8.xml")).getroot()
    assert root.get("AreAnglesInverted") == "True"
    r, A, s = ts.geometry(0, enabled_only=False)
    al = te.read_warp(os.path.join(out, "warp_tiltseries", "TS_8.xml"))
    assert np.allclose(al.defocus[:, 0], 30000.0 + 1 * A[:, 2, 2] * 140.0, atol=0.5)
    keep = os.path.join(out, "warp_frameseries", "average", "user_added.mrc")
    open(keep, "w", encoding="utf-8").close()
    tomojobs.tomo_registry()["TomoExportWarp"].run(P, j)
    assert os.path.isfile(keep) and os.path.isfile(os.path.join(out, "particles.star"))
    tomojobs.tomo_registry()["TomoExportWarp"].run(P, j)                   # (the second run's manifest held it)
    assert os.path.isfile(keep) and os.path.isfile(os.path.join(out, "particles.star"))
    assert np.array_equal(wx.mirror_z(wx.mirror_z(v)), v)


def test_strip_fit_defocus_with_a_z_offset_matches_the_relion_export(tmp_path):
    """A series whose defocus is the image centre's (ctf_at image_centre: a strip fit) in a tomogram with a z offset:
    Warp's per-tilt defocus is the tomogram centre's, U + ctf_origin_offset(the series' own shifts) + hand x A[2,2] x
    z0 - the value the RELION 5 export writes. The shifts moved to z0 were passed (up to 158 A off at 54 deg here)."""
    from celeris.star import read_star
    from celeris.tomo_io import ctf_origin_offset, write_relion_tilt_series
    from celeris.tomo_pick import relion_tomograms
    P, pk, ts, X, M = _project(tmp_path)
    ser = ts.series[0]
    ser["hand"], ser["ctf"], ser["ctf_at"] = -1, True, "image_centre"
    T = len(ts.tilts["ts"])
    for c, v in (("defocus_u", 30000.0), ("defocus_v", 29000.0), ("defocus_angle", 10.0), ("ctf_fit_res_a", 8.0)):
        ts.set_column(c, np.full(T, v))
    ts.save(pk)
    j = tomojobs.new_job(P, "TomoExportWarp", dict(picks=pk.id), {})
    tomojobs.tomo_registry()["TomoExportWarp"].run(P, j)
    al = te.read_warp(os.path.join(P.job(j).path, "warp", "warp_tiltseries", "TS_8.xml"))
    r, A, s = ts.geometry(0, enabled_only=False)
    en = np.asarray(ts.tilts["enabled"])[r].astype(bool)
    want = 30000.0 + ctf_origin_offset(ser, A, s) + -1.0 * A[:, 2, 2] * 140.0
    assert np.abs(ctf_origin_offset(ser, A, s)[en]).max() > 20.0             # (the case has an offset to carry)
    assert np.allclose(al.defocus[en, 0], want[en], atol=0.5)
    folder = str(tmp_path / "rel")
    write_relion_tilt_series(P, ts, folder, tomograms=relion_tomograms(ts, P), angles="as_read")
    d = next(iter(read_star(os.path.join(folder, "tilt_series", "TS_8.star")).values()))
    assert np.allclose(d["rlnDefocusU"].to_numpy(float), al.defocus[en, 0], atol=0.5)


def test_the_ctf_position_override_reaches_the_relion_export(tmp_path, monkeypatch):
    """CELERIS_TOMO_CTF_AT=image_centre on a series recorded without ctf_at (evaluations): the engine and the Warp
    export carry the defocus to the tomogram centre; the RELION 5 export asked the record alone and wrote it as is."""
    from celeris.star import read_star
    from celeris.tomo_io import ctf_origin_offset, write_relion_tilt_series
    from celeris.tomo_pick import relion_tomograms
    P, pk, ts, X, M = _project(tmp_path)
    ser = ts.series[0]
    ser["hand"], ser["ctf"] = -1, True
    ser.pop("ctf_at", None)
    T = len(ts.tilts["ts"])
    for c, v in (("defocus_u", 30000.0), ("defocus_v", 29000.0), ("defocus_angle", 10.0), ("ctf_fit_res_a", 8.0)):
        ts.set_column(c, np.full(T, v))
    r, A, s = ts.geometry(0, enabled_only=False)
    en = np.asarray(ts.tilts["enabled"])[r].astype(bool)

    def star_u(name):
        folder = str(tmp_path / name)
        write_relion_tilt_series(P, ts, folder, tomograms=relion_tomograms(ts, P), angles="as_read")
        d = next(iter(read_star(os.path.join(folder, "tilt_series", "TS_8.star")).values()))
        return d["rlnDefocusU"].to_numpy(float)
    monkeypatch.delenv("CELERIS_TOMO_CTF_AT", raising=False)          # (the baseline: the record alone)
    plain = star_u("plain")
    monkeypatch.setenv("CELERIS_TOMO_CTF_AT", "image_centre")
    d0 = ctf_origin_offset(ser, A, s)[en]
    assert np.abs(d0).max() > 20.0
    assert np.allclose(star_u("over") - plain, d0, atol=0.5)


def test_every_file_of_the_export_is_written_whole(tmp_path, monkeypatch):
    """Each regular file of warp/ (settings, manifest, tilt-series XML, tomostar, particles, the stack's slices, the
    species maps) arrives by a rename of a finished temporary file, so Warp or a reader during an export never opens
    one being written; no temporary file is left."""
    import json

    import mrcfile

    from celeris import pathmap
    from celeris import warp_export as wx
    P, pk, ts, X, M = _project(tmp_path)
    os.makedirs(os.path.join(P.job(pk).path, "maps"), exist_ok=True)
    for nm in ("j002_half1_unfil.mrc", "j002_half2_unfil.mrc"):
        with mrcfile.new(os.path.join(P.job(pk).path, "maps", nm)) as m:
            m.set_data(np.zeros((8, 8, 8), np.float32))
            m.voxel_size = 4.0
    renamed, real = set(), pathmap.replace

    def replace(src, dst):
        assert os.path.getsize(src) > 0
        renamed.add(os.path.abspath(dst))
        real(src, dst)
    monkeypatch.setattr(pathmap, "replace", replace)
    j = tomojobs.new_job(P, "TomoExportWarp", dict(picks=pk.id), {})
    tomojobs.tomo_registry()["TomoExportWarp"].run(P, j)
    out = os.path.join(P.job(j).path, "warp")
    with open(os.path.join(out, wx.MANIFEST), encoding="utf-8") as fh:
        files = json.load(fh) + [wx.MANIFEST]
    regular = [os.path.join(out, f) for f in files if not os.path.islink(os.path.join(out, f))]
    assert len(regular) >= 6 and any(f.endswith(".xml") for f in regular) and any(f.endswith(".settings") for f in regular)
    assert any(f.endswith(".mrc") for f in regular)
    missing = [os.path.relpath(f, out) for f in regular if os.path.abspath(f) not in renamed]
    assert not missing, missing
    assert not [f for _, _, fs in os.walk(out) for f in fs if ".tmp" in f]


def test_mirror_z_keeps_the_centre_voxel_of_odd_and_even_boxes():
    """The z mirror is about the centre voxel n // 2: a plane one voxel above it lands one voxel below it, for an
    even box and for an odd one (an odd crop is a supported box; the roll that an even box needs moved an odd one a
    voxel off, so the species maps sat a voxel from the poses)."""
    from celeris import warp_export as wx
    from celeris.voltools import flip_hand
    for n in (8, 9):
        v = np.zeros((n, 4, 4), np.float32)
        v[n // 2 + 1] = 1.0
        w = wx.mirror_z(v)
        assert w[n // 2 - 1].min() == 1.0 and w.sum() == 16.0, n
        assert np.array_equal(w, flip_hand(v, 0))
        c = np.zeros((n, 4, 4), np.float32)
        c[n // 2] = 1.0
        assert np.array_equal(wx.mirror_z(c), c)                       # the centre plane stays

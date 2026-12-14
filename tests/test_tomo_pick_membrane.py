# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoPick mode membrane (spec D11) on a simulated tomogram (CPU-capable): particles sampled on the surfaces of a
MembraneSegment job's labels (side out / in / both by the label's filled cavity, offset along the normal, the normal as
the pose prior), open sheets without an inside, a TomoHandPick's contour surface as the surface, min_distance_a across
labels, half sets by object, refusals and the settings' migration."""
import os

import mrcfile
import numpy as np
import pytest

from celeris import tomojobs
from celeris import tomo_pick as tk
from celeris import tomohandpick as th
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet, tilt_matrices
from celeris.tomo_reconstruct import project_volume

from test_tomo_pick_extract import APIX, PSI, TILTS, write_relion_series

Z0 = 50.0                       # the TomoReconstruct's z offset (Å)
THICK = 1000.0                  # (a 740 Å vesicle fits in z)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tomo_membrane")
    rng = np.random.default_rng(7)
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    vol = np.zeros((40, 112, 128), np.float32)
    ims = -project_volume(vol, APIX, A, np.zeros((len(TILTS), 2)), (144, 160))
    ims += rng.normal(0, 1, ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp / "rel"), "TS_m", ims, TILTS, np.zeros((len(TILTS), 2)), 25000.0, APIX,
                               (128, 112, 100))
    P = Project(str(tmp / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=THICK, halves=False,
                                                                         size_a=(1280.0, 1120.0), z_offset_a=Z0))
    reg["TomoReconstruct"].run(P, j2)
    return P, j2


def _grid(P, j2):
    """(info, X (nz, ny, nx, 3) Å of every voxel) of the series' tomogram."""
    info = th.tomo_info(P, j2.id)["TS_m"]
    nz, ny, nx = info["shape"]
    o = np.asarray(info["origin_a"], float)
    iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    return info, np.stack([o[0] + ix * APIX, o[1] + iy * APIX, o[2] + iz * APIX], -1)


def _segment_job(P, j2, lab):
    """A MembraneSegment job whose labels are `lab` (written as its run writes them)."""
    mj = P.new_job("MembraneSegment", dict(tomograms=j2.id), [P.job(j2.id)], "seg")
    d = os.path.join(mj.data_path, "Membranes")
    os.makedirs(d, exist_ok=True)
    with mrcfile.new(os.path.join(d, "TS_m_labels.mrc"), overwrite=True) as m:
        m.set_data(np.ascontiguousarray(lab, np.int16))
        m.voxel_size = APIX
    P.set_status(mj, "finished", dict(membranes=int(lab.max())))
    return mj


def _shell(X, c, r, w=40.0):
    d = np.linalg.norm(X - np.asarray(c, float), axis=-1)
    return np.abs(d - r) <= w / 2


def _run(P, j2, **kw):
    j = tk.tomo_pick_job(P, j2.id, tk.TomoPickSettings(mode="membrane", ctf=False, **kw))
    tomojobs.tomo_registry()["TomoPick"].run(P, j)
    t = tk.load_picks(P, j, keep_only=True).get(0) or {k: np.zeros(0) for k in tk.PICK_COLUMNS}
    return P.summary_of(j), t


def _normals(t):
    return np.einsum("nij,njk,k->ni", tk.matrices(np.c_[t["sub_rot"], t["sub_tilt"], t["sub_psi"]]),
                     tk.matrices(np.c_[t["rot"], t["tilt"], t["psi"]]), [0.0, 0.0, 1.0])


@pytest.fixture(scope="module")
def vesicle(project):
    P, j2 = project
    info, X = _grid(P, j2)
    c = np.array([0.0, 0.0, Z0])
    return _segment_job(P, j2, _shell(X, c, 300.0).astype(np.int16)), c


def test_membrane_mode_on_a_synthetic_vesicle(project, vesicle):
    P, j2 = project
    mj, c = vesicle
    for side, r in (("out", 300 + 20 + 50), ("in", 300 - 20 - 50)):
        s, t = _run(P, j2, surfaces=str(mj.id), membrane_side=side, membrane_offset_a=50.0, spacing_a=60.0)
        X = np.c_[t["x_a"], t["y_a"], t["z_a"]] - c
        d = np.linalg.norm(X, axis=1)
        assert len(d) and np.all(np.abs(d - r) <= 10.0), (side, d.min(), d.max())
        radial = X / d[:, None]
        dots = np.sum(_normals(t) * radial, axis=1) * (1 if side == "out" else -1)
        assert np.all(dots > 0.95), (side, dots.min())
        expect = 4 * np.pi * r ** 2 / 60.0 ** 2
        assert abs(len(d) / expect - 1) <= 0.15, (side, len(d), expect)
        assert np.all(t["sphere"] == 1) and set(np.unique(t["subset"])) <= {1, 2}
        assert np.all(np.asarray(t["tilt_prior"]) == 90.0)
        assert s["labels_used"] == 1 and s["open_labels"] == 0 and s["mode"] == "membrane"
        assert s["per_label"][0]["label"] == 1 and s["per_label"][0]["picks"] == len(d)
    s, t = _run(P, j2, surfaces=str(mj.id), membrane_side="both", membrane_offset_a=50.0, spacing_a=60.0)
    d = np.linalg.norm(np.c_[t["x_a"], t["y_a"], t["z_a"]] - c, axis=1)
    assert (np.abs(d - 370) <= 10).sum() > 0 and (np.abs(d - 230) <= 10).sum() > 0
    assert np.all((np.abs(d - 370) <= 10) | (np.abs(d - 230) <= 10))


def test_membrane_labels_keep_their_own_frame_on_another_z_offset(project, vesicle):
    """Labels segmented on a reconstruction at z offset Z0 picked on a reconstruction of the same series
    at Z0 + 100 Å (same extent) were placed with the target's offset: every pick moved 100 Å in z."""
    P, j2 = project
    mj, c = vesicle
    j1 = P.job(j2.id).params["tilts"]
    j3 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1), dict(apix=APIX, thickness_a=THICK, halves=False,
                                                                     size_a=(1280.0, 1120.0), z_offset_a=Z0 + 100.0))
    tomojobs.tomo_registry()["TomoReconstruct"].run(P, j3)
    s, t = _run(P, j3, surfaces=str(mj.id), membrane_side="out", membrane_offset_a=50.0, spacing_a=60.0)
    X = np.c_[t["x_a"], t["y_a"], t["z_a"]] - c
    d = np.linalg.norm(X, axis=1)
    assert len(d) and np.all(np.abs(d - 370.0) <= 10.0), (d.min(), d.max(), float(np.mean(t["z_a"])))
    from celeris.membranes import label_z_offset
    assert label_z_offset(P, mj, "TS_m") == pytest.approx(Z0)
    # the Place molecules / Studio frame of the same labels
    from celeris import placeseg
    src = placeseg.sources(P, [str(mj.id)], ["TS_m"])[0]
    U = th.tomo_info(P, j3.id)["TS_m"]
    nz = th.tomo_info(P, j2.id)["TS_m"]["shape"][0]
    o = placeseg.frame(tuple(U["shape"]), APIX, dict(U, name="TS_m"), src["z_offset_a"]["TS_m"])
    assert o[2] == pytest.approx(-(nz // 2) * APIX + Z0)


def test_label_surface_samples_direct(project):
    from celeris.tomogeom import label_surface_samples
    P, j2 = project
    info, X = _grid(P, j2)
    lab = _shell(X, [0.0, 0.0, Z0], 300.0).astype(np.int16) * 4
    out = label_surface_samples(lab, APIX, info["origin_a"], [], "out", 0.0, 60.0, np.random.default_rng(0))
    assert set(out) >= {"X", "normals", "label", "side"}
    d = np.linalg.norm(out["X"] - [0.0, 0.0, Z0], axis=1)
    assert np.all(np.abs(d - 320) <= 10) and np.all(out["label"] == 4) and np.all(out["side"] == 1)
    none = label_surface_samples(lab, APIX, info["origin_a"], [3], "out", 0.0, 60.0, np.random.default_rng(0))
    assert len(none["X"]) == 0


def test_open_sheet_has_no_inside(project):
    P, j2 = project
    info, X = _grid(P, j2)
    slab = (np.abs(X[..., 1]) <= 20) & (np.abs(X[..., 0]) <= 400) & (np.abs(X[..., 2] - Z0) <= 250)
    mj = _segment_job(P, j2, slab.astype(np.int16) * 2)
    s, t = _run(P, j2, surfaces=str(mj.id), membrane_side="out", membrane_offset_a=50.0, spacing_a=60.0)
    n = _normals(t)
    face = (np.abs(t["x_a"]) < 300) & (np.abs(t["z_a"] - Z0) < 150)
    up, down = face & (t["y_a"] > 0), face & (t["y_a"] < 0)
    assert up.sum() > 10 and down.sum() > 10                                  # both faces of an open sheet
    assert np.all(np.abs(t["y_a"][face] - np.sign(t["y_a"][face]) * 70) <= 10)
    assert np.all(n[up][:, 1] > 0.95) and np.all(n[down][:, 1] < -0.95)
    assert s["open_labels"] == 1 and s["labels_used"] == 1
    s, t = _run(P, j2, surfaces=str(mj.id), membrane_side="in", membrane_offset_a=50.0, spacing_a=60.0)
    assert len(t["x_a"]) == 0 and s["picks"] == 0 and s["open_labels"] == 1
    assert any("open" in w for w in s.get("warnings", []))


def test_membrane_mode_from_hand_surface(project):
    P, j2 = project
    hj = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=60.0))
    cs = [dict(axis="z", at=z, closed=False, pts=[[-300.0, 0.0, z], [0.0, 0.0, z], [300.0, 0.0, z]])
          for z in (Z0 - 150, Z0 + 150)]
    m = th.put_model(P, hj, dict(kind="surface", ts="TS_m", contours=cs, side=[0.0, 200.0, Z0]))
    th.confirm(P, hj)
    for side, y in (("out", 30.0), ("in", -30.0)):
        s, t = _run(P, j2, surfaces=str(hj.id), membrane_side=side, membrane_offset_a=30.0, spacing_a=60.0)
        n = _normals(t)
        assert len(t["x_a"]) >= 15 and np.all(np.abs(t["y_a"] - y) < 1.0)
        assert np.all(n[:, 1] * np.sign(y) > 0.99) and np.all(t["sphere"] == m["id"])
        assert s["labels_used"] == 1


def test_membrane_min_distance(project):
    P, j2 = project
    info, X = _grid(P, j2)
    lab = (_shell(X, [-220.0, 0.0, Z0], 200.0) * 1 + _shell(X, [220.0, 0.0, Z0], 200.0) * 2).astype(np.int16)
    lab[lab > 2] = 1
    mj = _segment_job(P, j2, lab)
    s, t = _run(P, j2, surfaces=str(mj.id), membrane_side="out", spacing_a=60.0, min_distance_a=50.0)
    from scipy.spatial import cKDTree
    Xp = np.c_[t["x_a"], t["y_a"], t["z_a"]]
    d, _ = cKDTree(Xp).query(Xp, k=2)
    assert d[:, 1].min() >= 50.0 and set(np.unique(t["sphere"])) == {1, 2}
    # touching vesicles: one object. It is the job's only one, so it is cut in two for the half sets (one cut)
    assert s["objects_cut_for_halves"] and set(np.unique(t["subset"])) == {1, 2}
    n1, n2 = int((t["subset"] == 1).sum()), int((t["subset"] == 2).sum())
    assert abs(n1 - n2) <= 1
    assert s["labels_used"] == 2


def test_membrane_mode_refusals(project, vesicle):
    P, j2 = project
    mj, _ = vesicle
    blob = tk.tomo_pick_job(P, j2.id, tk.TomoPickSettings(mode="blob", diameter_a=60.0))
    with pytest.raises(ValueError, match="MembraneSegment.*TomoHandPick"):
        tk.tomo_pick_job(P, j2.id, tk.TomoPickSettings(mode="membrane", surfaces=str(blob.id)))
    with pytest.raises(ValueError, match="membrane_labels"):
        tk.tomo_pick_job(P, j2.id, tk.TomoPickSettings(mode="membrane", surfaces=str(mj.id), membrane_labels="3,x"))
    with pytest.raises(ValueError, match="surfaces"):
        tk.tomo_pick_job(P, j2.id, tk.TomoPickSettings(mode="membrane"))
    with pytest.raises(ValueError, match="membrane_side"):
        tk.tomo_pick_job(P, j2.id, tk.TomoPickSettings(mode="membrane", surfaces=str(mj.id), membrane_side="up"))
    with pytest.raises(ValueError, match="spacing_a"):
        tk.tomo_pick_job(P, j2.id, tk.TomoPickSettings(mode="membrane", surfaces=str(mj.id), spacing_a=0.0))


def test_settings_version_5_migrates():
    assert tk.TomoPickSettings.VERSION >= 5                 # (6: filament_arrays; this test is version 5's migration)
    p = tk.TomoPickSettings.migrate(dict(mode="spheres"), 4)
    assert p["surfaces"] == "" and p["membrane_labels"] == "" and p["membrane_side"] == "out"
    assert p["membrane_offset_a"] == 0.0
    assert "membrane" in tk.MODES

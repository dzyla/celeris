# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoExportDynamo (dynamo_export.py): picks and poses -> a Dynamo table, tomogram list, data folder and average.
Import -> export round trips (the table again, user columns, complex entries and the original angles kept exactly), a
table binned relative to its tomograms, the data folder's cubes, edges, and Dynamo's own average of the exported folder
(needs_dynamo). CPU.

    CELERIS_DEVICE=cpu pytest -q tests/test_dynamo_export.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from dynamo_ref import needs_dynamo, run  # noqa: E402
from dynamo_sim import make_grid_project, make_project  # noqa: E402

from celeris import dynamo_io as dio  # noqa: E402
from celeris import jobs, tomojobs  # noqa: E402
from celeris.project import Project  # noqa: E402
from celeris.subvolumes import crop_many  # noqa: E402
from celeris.tomo_pick import load_picks  # noqa: E402


def _job(P, kind, inputs, settings):
    j = jobs.new_job(P, kind, inputs, settings)
    lines = []
    out = jobs.registry()[kind].run(P, j, log=lines.append)
    return P.job(j.id), out, "\n".join(map(str, lines))


def _import(P, table, doc, **settings):
    j = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(dict(table=table, tomograms=doc), **settings))
    out = tomojobs.tomo_registry()["TomoImportDynamo"].run(P, j, log=lambda m: None)
    return P.job(j.id), out


def _picks(P, j):
    tabs = load_picks(P, j)
    c = {k: np.concatenate([np.asarray(t[k]) for t in tabs.values()]) for k in next(iter(tabs.values()))}
    o = np.argsort(c["tag"])
    return {k: v[o] for k, v in c.items()}


def _write_raw(path, df, imag=None, fmt="%.10g"):
    """A table as text with angles / positions at full precision (full precision)."""
    a = df.to_numpy(np.float64)
    with open(path, "w", encoding="utf-8") as f:
        for i, r in enumerate(a):
            f.write(" ".join((fmt % v + ("%+.10gi" % imag[i, j] if imag is not None and imag[i, j] else ""))
                             if j not in (0, 1, 2, 11, 12, 19, 20, 21, 22) else str(int(v))
                             for j, v in enumerate(r)) + "\n")


@pytest.fixture()
def table_project(tmp_path):
    """A synthetic Dynamo project whose table has 43 columns (two user columns), a complex entry in column 28 of
    three rows and angles at nine digits; imported into a Project."""
    truth = make_project(str(tmp_path / "dyn"), n=12, tomos=(1, 2))
    t = dio.read_tbl(truth["table"])
    ang = dio.dynamo_angles(truth["M"])
    for c, a in zip(("tdrot", "tilt", "narot"), ang):
        t[c] = np.round(a, 9)                                     # the exact angles, not %.6g's
    t["col42"] = np.arange(12) * 1.5
    t["col43"] = np.linspace(-1, 1, 12)
    imag = np.zeros((12, t.shape[1]))
    imag[[1, 4, 9], 27] = [1.2074e-06, -3.5e-05, 2.0]
    _write_raw(truth["table"], t, imag, fmt="%.10g")
    P = Project(str(tmp_path / "prj"))
    imp, _ = _import(P, truth["table"], truth["doc"])
    return truth, P, imp, tmp_path


def test_roundtrip_import_export(table_project):
    """import(export(import(tbl))) gives the table again: columns 1-36 within 1e-4 (in fact exactly, the original
    angles and positions are written back), user columns past 41 and the complex entries kept."""
    truth, P, imp, tmp = table_project
    ex, out, log = _job(P, "TomoExportDynamo", dict(picks=imp.id), {})
    assert ex.status == "finished" and out["picks"] == 12 and out["tomograms"] == 2
    assert out["carried"] == 12 and out["position_unchanged"] == 12 and out["pose_unchanged"] == 12
    f = os.path.join(ex.path, "dynamo")
    got, want = dio.read_tbl(os.path.join(f, "particles.tbl")), dio.read_tbl(truth["table"])
    assert got.shape == want.shape == (12, 43)
    assert np.abs(got.to_numpy()[:, :36] - want.to_numpy()[:, :36]).max() < 1e-4
    assert np.abs(got.to_numpy() - want.to_numpy()).max() < 1e-8           # written at ten digits
    assert np.array_equal(got["col42"], want["col42"]) and np.array_equal(got["col43"], want["col43"])
    im = dio.read_tbl_imag(os.path.join(f, "particles.tbl"))
    assert np.allclose(im, dio.read_tbl_imag(truth["table"]), rtol=1e-4) and im[[1, 4, 9], 27].tolist() != [0, 0, 0]
    assert dio.read_doc(os.path.join(f, "tomograms.doc")).keys() == {1, 2}
    # the second import of the exported files: the same picks
    imp2, _ = _import(P, os.path.join(f, "particles.tbl"), os.path.join(f, "tomograms.doc"))
    a, b = _picks(P, imp), _picks(P, imp2)
    for k in ("x_a", "y_a", "z_a", "rot", "tilt", "psi", "tag", "tomo", "dyn_class"):
        assert np.allclose(a[k], b[k], atol=1e-3), k
    ex2, _, _ = _job(P, "TomoExportDynamo", dict(picks=imp2.id), {})
    again = dio.read_tbl(os.path.join(ex2.path, "dynamo", "particles.tbl"))
    assert np.abs(again.to_numpy() - got.to_numpy()).max() < 1e-4


def test_original_angles_are_written_back(table_project):
    """Angles recomputed from the stored float32 matrices differ from the original by ~1e-5 degree; the export
    writes the original ones where the pose is unchanged (the table here has them at nine digits)."""
    truth, P, imp, _ = table_project
    c = _picks(P, imp)
    from celeris.tomo_pick import matrices
    M = matrices(np.stack([c["rot"], c["tilt"], c["psi"]], 1))
    td, tl, na = dio.dynamo_angles(M)
    orig = dio.read_tbl(truth["table"])
    drift = max(np.abs(td - orig["tdrot"]).max(), np.abs(tl - orig["tilt"]).max(), np.abs(na - orig["narot"]).max())
    ex, out, _ = _job(P, "TomoExportDynamo", dict(picks=imp.id), {})
    got = dio.read_tbl(os.path.join(ex.path, "dynamo", "particles.tbl"))
    err = max(np.abs(got[k] - orig[k]).max() for k in ("tdrot", "tilt", "narot"))
    print(f"recomputed angles drift {drift:.2e} deg, written back {err:.2e}")
    assert drift > 1e-7 and err < 1e-8          
    assert out["pose_unchanged"] == 12


def test_binned_table_apix(tmp_path):
    """A table at 2.7 A/px over 10.8 A tomograms: apix 2.7 writes its positions back exactly, apix 0 rescales them to
    the tomograms' pixels (and the second import places every particle where the first did)."""
    truth = make_project(str(tmp_path / "dyn"), n=12, apix=10.8, table_apix=2.7)
    P = Project(str(tmp_path / "prj"))
    imp, _ = _import(P, truth["table"], truth["doc"])
    orig = dio.read_tbl(truth["table"])
    e1, o1, _ = _job(P, "TomoExportDynamo", dict(picks=imp.id), dict(apix=2.7))
    t1 = dio.read_tbl(os.path.join(e1.path, "dynamo", "particles.tbl"))
    assert np.abs(t1[["x", "y", "z", "dx", "dy", "dz"]].to_numpy() - orig[["x", "y", "z", "dx", "dy", "dz"]].to_numpy()).max() < 1e-4
    assert np.allclose(t1["apix"], 2.7)
    e0, o0, _ = _job(P, "TomoExportDynamo", dict(picks=imp.id), dict(apix=0))
    t0 = dio.read_tbl(os.path.join(e0.path, "dynamo", "particles.tbl"))
    assert np.allclose(t0["apix"], 10.8)
    c = t0[["x", "y", "z"]].to_numpy() + t0[["dx", "dy", "dz"]].to_numpy()
    assert np.abs(c - (orig[["x", "y", "z"]].to_numpy() + orig[["dx", "dy", "dz"]].to_numpy()) / 4).max() < 1e-4
    assert o0["position_unchanged"] == 12
    # angles stay the table's
    assert np.abs(t0[["tdrot", "tilt", "narot"]].to_numpy() - orig[["tdrot", "tilt", "narot"]].to_numpy()).max() < 1e-6
    imp2, _ = _import(P, os.path.join(e0.path, "dynamo", "particles.tbl"), os.path.join(e0.path, "dynamo", "tomograms.doc"))
    a, b = _picks(P, imp), _picks(P, imp2)
    assert np.abs(np.stack([a[k] for k in ("x_a", "y_a", "z_a")]) - np.stack([b[k] for k in ("x_a", "y_a", "z_a")])).max() < 1e-3


def test_duplicate_tags_are_renumbered_and_defaults_written(tmp_path):
    """Picks whose tags are not unique get tags 1..n; with no original row the other columns are Dynamo's defaults
    (aligned, averaged 1, the picks' class and wedge columns)."""
    truth = make_project(str(tmp_path / "dyn"), n=6)
    t = dio.read_tbl(truth["table"])
    t["tag"] = 7
    dio.write_tbl(t, truth["table"])
    P = Project(str(tmp_path / "prj"))
    imp, _ = _import(P, truth["table"], truth["doc"])
    ex, out, _ = _job(P, "TomoExportDynamo", dict(picks=imp.id), {})
    g = dio.read_tbl(os.path.join(ex.path, "dynamo", "particles.tbl"))
    assert out["renumbered"] and out["carried"] == 0 and sorted(g["tag"]) == list(range(1, 7))
    assert (g["aligned"] == 1).all() and (g["averaged"] == 1).all() and set(g["class"]) <= {1, 2}
    assert (g["ftype"] == 1).all() and np.allclose(g["ymintilt"], -54) and np.allclose(g["ymaxtilt"], 66)
    # positions and angles are those of the picks (voxel centres within 1e-3 of the truth)
    v = dio.centre_voxel(g[["x", "y", "z"]].to_numpy(), g[["dx", "dy", "dz"]].to_numpy())
    o = np.argsort(_picks(P, imp)["x_a"])
    assert np.abs(np.sort(v[:, 0]) - np.sort(truth["voxel"][:, 0])).max() < 1e-3
    M = dio.dynamo_matrix(g["tdrot"], g["tilt"], g["narot"])
    assert any(np.abs(M[i] - truth["M"][j]).max() < 1e-4 for i in range(6) for j in range(6)) and len(o) == 6


def test_data_folder(tmp_path):
    """particles: one cube per particle cut about the voxel nearest to its centre (the tomogram's own, mean removed),
    the table's dx the residual, crop.tbl = particles.tbl; at twice the tomograms' pixel size Fourier-binned cubes
    and x = (c + 0.5) / 2; a particle at an edge is left out of both."""
    import mrcfile
    truth = make_project(str(tmp_path / "dyn"), n=12, tomos=(1, 2), shape=(56, 120, 136))
    t = dio.read_tbl(truth["table"])
    t.loc[0, "x"] = 3.5                              # (x + dx within a cube of the edge)
    t.loc[0, "dx"] = 0.0
    dio.write_tbl(t, truth["table"])
    P = Project(str(tmp_path / "prj"))
    imp, imp_out = _import(P, truth["table"], truth["doc"])
    assert imp_out["picks"] == 12
    box = 16
    ex, out, _ = _job(P, "TomoExportDynamo", dict(picks=imp.id), dict(particles=True, box_px=box))
    f = os.path.join(ex.path, "dynamo")
    assert out["skipped_edge"] >= 1
    tbl = dio.read_tbl(os.path.join(f, "particles.tbl"))
    assert len(tbl) == 12 - out["skipped_edge"] and dio.read_tbl(os.path.join(f, "crop.tbl")).equals(tbl)
    files = sorted(os.listdir(os.path.join(f, "data")))
    assert files == [f"particle_{int(g):06d}.em" for g in sorted(tbl["tag"])]
    for _, r in tbl.iterrows():
        vol = mrcfile.read(os.path.join(str(tmp_path / "dyn"), f"tomo_{int(r['tomo'])}.mrc"))
        c = np.array([r["x"], r["y"], r["z"]]) - 0.5                # integer: the cube's centre voxel
        assert np.abs(c - np.round(c)).max() < 1e-9
        want = crop_many(vol, c[None], box)[0][0].astype(np.float32)
        got = dio.read_em(os.path.join(f, "data", f"particle_{int(r['tag']):06d}.em"))[0]
        assert got.shape == (box,) * 3 and np.abs(got - want).max() < 1e-3
    assert np.abs(tbl[["dx", "dy", "dz"]].to_numpy()).max() <= 0.5 + 1e-6
    # binned by 2
    e2, o2, _ = _job(P, "TomoExportDynamo", dict(picks=imp.id), dict(particles=True, box_px=box, apix=21.6))
    t2 = dio.read_tbl(os.path.join(e2.path, "dynamo", "particles.tbl"))
    assert np.allclose(t2["apix"], 21.6) and np.abs(t2[["dx", "dy", "dz"]].to_numpy()).max() <= 0.25 + 1e-6
    r = t2.iloc[0]
    assert dio.read_em(os.path.join(e2.path, "dynamo", "data", f"particle_{int(r['tag']):06d}.em"))[0].shape == (box,) * 3
    # a table pixel size that is not a whole multiple: refused with a data folder, written without
    with pytest.raises(ValueError, match="whole multiple"):
        _job(P, "TomoExportDynamo", dict(picks=imp.id), dict(particles=True, box_px=box, apix=15.0))
    e3, o3, _ = _job(P, "TomoExportDynamo", dict(picks=imp.id), dict(apix=15.0))
    assert o3["picks"] == 12


def test_data_folder_mixed_pixel_sizes(tmp_path):
    """Tomograms of different pixel sizes with apix 0 (each tomogram's own): a data folder of one box would hold cubes
    of different sizes, so it is refused with what to set; a table pixel size that is a whole
    multiple of every tomogram's writes it."""
    import mrcfile
    truth = make_project(str(tmp_path / "dyn"), n=12, tomos=(1, 2), shape=(56, 120, 136))
    with mrcfile.open(os.path.join(str(tmp_path / "dyn"), "tomo_2.mrc"), mode="r+") as m:
        m.voxel_size = 21.6
    P = Project(str(tmp_path / "prj"))
    imp, _ = _import(P, truth["table"], truth["doc"])
    with pytest.raises(ValueError, match="pixel sizes differ"):
        _job(P, "TomoExportDynamo", dict(picks=imp.id), dict(particles=True, box_px=8))
    e, o, _ = _job(P, "TomoExportDynamo", dict(picks=imp.id), dict(particles=True, box_px=8, apix=21.6))
    assert np.allclose(dio.read_tbl(os.path.join(e.path, "dynamo", "particles.tbl"))["apix"], 21.6)


def test_bad_inputs(tmp_path):
    truth = make_project(str(tmp_path / "dyn"), n=4)
    P = Project(str(tmp_path / "prj"))
    imp, _ = _import(P, truth["table"], truth["doc"])
    with pytest.raises(ValueError, match="box_px"):
        _job(P, "TomoExportDynamo", dict(picks=imp.id), dict(particles=True))      # no map to take the box from
    with pytest.raises(ValueError, match="apix"):
        _job(P, "TomoExportDynamo", dict(picks=imp.id), dict(apix=-1))


def test_multireference_classes_without_tags(tmp_path):
    """A nref = 2 refinement of an imported table with no usable tags (every tag 0): the imported table cannot be the
    base, the refinement writes new rows with tags 1 .. n (in the import's tomogram numbers) and its picks carry
    them, so the export joins the refined table and the classes reach column 34 (Dynamo's ref = cls + 1)."""
    from test_sta3d import blobs, render
    truth = make_grid_project(str(tmp_path / "dyn"), n=64, snr=None, perturb_deg=0.0, seed=2, ref=render(blobs(), box=24))
    t = dio.read_tbl(truth["table"])
    t["tag"] = 0
    dio.write_tbl(t, truth["table"])
    P = Project(str(tmp_path / "prj"))
    imp, _ = _import(P, truth["table"], truth["doc"])
    crop, _, _ = _job(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=32))
    rounds = [dict(cone_range=0, cone_sampling=10, inplane_range=0, inplane_sampling=10, refine=0, iterations=1,
                   shift_limit_px=1, shift_modus=2)]
    ref, rout, _ = _job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(rounds), nref=2))
    cls = np.asarray(P.table(ref, "picks").read()["cls"])
    tags = np.asarray(P.table(ref, "picks").read()["tag"])
    ex, out, _ = _job(P, "TomoExportDynamo", dict(picks=ref.id), {})
    g = dio.read_tbl(os.path.join(ex.path, "dynamo", "particles.tbl"))
    # (the refinement gives its own tables' rows the tags 1 .. n and its picks carry them: the export joins that
    # table, in the import's tomogram numbers, and nothing is renumbered - before, the picks kept the tags 0)
    assert not out.get("renumbered") and sorted(tags) == list(range(1, 65)) and len(g) == 64 and out["carried"] == 64
    assert set(g["tomo"]) == set(dio.read_tbl(truth["table"])["tomo"])
    assert set(g["ref"]) == {1, 2} == set(cls + 1) and np.bincount(g["ref"])[1:].tolist() == np.bincount(cls + 1)[1:].tolist()
    o = np.argsort(tags)
    assert np.array_equal(g.set_index("tag").sort_index()["ref"].to_numpy(), cls[o] + 1)


def test_single_reference_run_keeps_the_imported_ref_column(tmp_path):
    """Dynamo's ref column (34) of an imported table survives a single-reference SubtomoRefine and its export (it is
    written from the picks' classes only after nref > 1)."""
    from test_sta3d import blobs, render
    truth = make_grid_project(str(tmp_path / "dyn"), n=32, snr=None, perturb_deg=0.0, seed=2, ref=render(blobs(), box=24))
    t = dio.read_tbl(truth["table"])
    t["ref"] = 3
    dio.write_tbl(t, truth["table"])
    P = Project(str(tmp_path / "prj"))
    imp, _ = _import(P, truth["table"], truth["doc"])
    crop, _, _ = _job(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=32))
    rounds = [dict(cone_range=0, cone_sampling=10, inplane_range=0, inplane_sampling=10, refine=0, iterations=1,
                   shift_limit_px=1, shift_modus=2)]
    one, _, _ = _job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(rounds), nref=1))
    ex, _, _ = _job(P, "TomoExportDynamo", dict(picks=one.id), {})
    g = dio.read_tbl(os.path.join(ex.path, "dynamo", "particles.tbl"))
    assert len(g) == 32 and set(g["ref"]) == {3}


# ------------------------------------------------------------------------------------------------ against Dynamo
@needs_dynamo
def test_dynamo_averages_our_export(tmp_path):
    """A refinement's export with particles: Dynamo's own average of the data folder at the table's poses agrees
    with this program's average of the same cubes at the same poses (cc > 0.99 inside the rotation sphere)."""
    import torch
    from celeris import sta3d
    from celeris.subvolumes import Wedge
    sys.path.insert(0, os.path.dirname(__file__))
    from test_sta3d import blobs, render  # noqa: E402
    truth = make_grid_project(str(tmp_path / "dyn"), n=120, snr=None, perturb_deg=0.0, seed=4, ref=render(blobs(), box=24))
    P = Project(str(tmp_path / "prj"))
    imp, _ = _import(P, truth["table"], truth["doc"])
    crop, _, _ = _job(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=32))
    rounds = [dict(cone_range=0, cone_sampling=10, inplane_range=0, inplane_sampling=10, refine=0, iterations=1,
                   shift_limit_px=1, shift_modus=2)]
    ref, rout, _ = _job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(rounds)))
    ex, out, _ = _job(P, "TomoExportDynamo", dict(picks=ref.id), dict(particles=True))
    f = os.path.join(ex.path, "dynamo")
    assert out["picks"] == 120 and out["box"] == 32 and os.path.isfile(os.path.join(f, "average.em"))
    run(["a=dynamo_average('data','table','particles.tbl')", "dwrite(a.average,'dyn_avg.em')"], f)
    d = dio.read_em(os.path.join(f, "dyn_avg.em"))[0]
    # this program's average of the same cubes at the same table poses and shifts (the wedge columns' wedges)
    tbl = dio.read_tbl(os.path.join(f, "particles.tbl"))
    cubes = torch.as_tensor(np.stack([dio.read_em(os.path.join(f, "data", f"particle_{int(g):06d}.em"))[0]
                                      for g in tbl["tag"]]))
    wedges = [Wedge(int(r.ftype), float(r.ymintilt), float(r.ymaxtilt), float(r.xmintilt), float(r.xmaxtilt))
              for r in tbl.itertuples()]
    M = dio.dynamo_matrix(tbl["tdrot"], tbl["tilt"], tbl["narot"])
    h1, _ = sta3d.average(cubes, wedges, M, tbl[["dx", "dy", "dz"]].to_numpy(), np.ones(len(tbl), int), "C1", "cpu")
    # inside the sphere of radius box / 2 - 2: dynamo_rot zeroes the corners of every rotated particle (r > box / 2 - 1.5,
    # tests/test_subvolumes.py), which is 0.990 over the whole box and 0.996 here; the same folder with identity
    # angles agrees to 0.9999 (the crop and the shifts), the transposed rotations to 0.86 (the angles)
    z = np.indices((32,) * 3) - 16
    sph = (z ** 2).sum(0) <= 14 ** 2
    a, b = d[sph], h1.numpy()[sph]
    cc = float(np.corrcoef(a, b)[0, 1])
    wrong, _ = sta3d.average(cubes, wedges, M.transpose(0, 2, 1), tbl[["dx", "dy", "dz"]].to_numpy(),
                             np.ones(len(tbl), int), "C1", "cpu")
    cc_wrong = float(np.corrcoef(a, wrong.numpy()[sph])[0, 1])
    job = dio.read_em(os.path.join(f, "average.em"))[0]
    cc_job = float(np.corrcoef(d.ravel(), job.ravel())[0, 1])
    print(f"Dynamo's average of the export vs ours at the same poses: cc {cc:.4f} in the sphere (transposed poses "
          f"{cc_wrong:.4f}; vs the job's filtered, masked map {cc_job:.4f} over the box)")
    assert cc > 0.99 and cc_wrong < cc - 0.05


@pytest.mark.parametrize("old_summary", [False, True])
def test_roundtrip_at_a_pixel_size_of_more_than_four_decimals(tmp_path, old_summary):
    """Import -> export gives the table again at a pixel size such as 1.33125 A. The import kept the table's pixel size
    at 4 decimals (1.3312) and the export scaled every position by it over the tomogram's exact one before its
    "position unchanged" test (1e-3 voxel): beyond voxel ~27 nothing was unchanged, and x / dx were split again (x
    moved by up to |dx|, here 2.9 voxels). old_summary: an import of an earlier version (4 decimals in its summary)."""
    truth = make_project(str(tmp_path / "dyn"), n=12, tomos=(1, 2), apix=1.33125, shape=(56, 120, 1400))
    P = Project(str(tmp_path / "prj"))
    j, _ = _import(P, truth["table"], truth["doc"])
    if old_summary:
        summ = dict(P.summary_of(j))
        for x in summ["per_tomogram"]:
            x["table_apix"] = round(x["table_apix"], 4)
        P.write_summary(j, summ)
    e, out, _ = _job(P, "TomoExportDynamo", dict(picks=j.id), {})
    assert out["position_unchanged"] == out["picks"] == 12, out
    a = dio.read_tbl(truth["table"])
    b = dio.read_tbl(os.path.join(e.path, "dynamo", "particles.tbl"))
    for c in ("x", "y", "z", "dx", "dy", "dz"):
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy()), c


# ------------------------------------------------------------------------------------------------ picks of a series
def _series_picks(P, truth, path):
    """A Reconstruct tomograms job whose one series has the synthetic tomogram, and a TomoPick job holding the truth's
    particles as picks (tests/test_subvol_job.py's fixture): picks that are not a Dynamo import."""
    from celeris.tomo_io import TiltSeriesSet
    from celeris.tomo_pick import euler, picks_table
    rec = P.new_job("TomoReconstruct", {}, [], "rec")
    tilt = np.arange(-54, 67, 3, dtype=np.float32)
    n = len(tilt)
    ser = [dict(name="tomo_1", tomogram=dict(path=path, apix=truth["apix"], shape=list(truth["shape"]), z_offset_a=0.0))]
    cols = dict(ts=np.zeros(n, np.int32), tilt_deg=tilt, enabled=np.ones(n, bool), x_tilt=np.zeros(n, np.float32),
                y_tilt=tilt, z_rot=np.full(n, 85.0, np.float32), x_shift_a=np.zeros(n, np.float32),
                y_shift_a=np.zeros(n, np.float32))
    ts = TiltSeriesSet(ser, cols)
    ts.save(rec)
    P.set_status(rec, "finished", {})
    pk = P.new_job("TomoPick", {}, [rec], "pick")
    P.table(pk, "picks").write(picks_table("tomo_1", truth["X"], np.ones(len(truth["X"])), part=euler(truth["M"])),
                               np.zeros(len(truth["X"]), np.int32))
    ts.save(pk)
    P.set_status(pk, "finished", {})
    return pk


def test_refined_tables_of_series_picks_number_tomograms_as_dynamo(tmp_path):
    """SubtomoRefine on picks that are not a Dynamo import (a TomoPick on a series): its refined tables number the
    tomograms from 1 (column 20 was the series' 0-based index, which no Dynamo catalogue holds), tomograms.doc beside
    them names the file of each number, and the picks carry the tables' tags - so TomoExportDynamo of the job joins
    the last table (every row carried) and both tables of one job agree in tomogram number, tag and tomogram list
    (the export wrote index + 1 and tags 1 .. n while the refined table had the index and its own tags, and carried
    nothing). A table written before this (no tomograms.doc beside it, the bare index in column 20) is still joined
    on the bare index and exported with index + 1."""
    from test_sta3d import blobs, render
    truth = make_grid_project(str(tmp_path / "dyn"), n=27, snr=None, perturb_deg=0.0, seed=2, ref=render(blobs(), box=24))
    path = os.path.join(os.path.dirname(truth["doc"]), "tomo_1.mrc")
    P = Project(str(tmp_path / "prj"))
    pk = _series_picks(P, truth, path)
    crop, cout, _ = _job(P, "TomoCropSubvolumes", dict(picks=pk.id), dict(box_px=32))
    n = cout["particles"]
    assert n >= 8
    rounds = [dict(cone_range=0, cone_sampling=10, inplane_range=0, inplane_sampling=10, refine=0, iterations=1,
                   shift_limit_px=1, shift_modus=2)]
    ref, _, _ = _job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(rounds)))
    d = os.path.join(ref.path, "dynamo")
    last = sorted(f for f in os.listdir(d) if f.startswith("refined_table_ref_001_ite_"))[-1]
    t = dio.read_tbl(os.path.join(d, last))
    assert len(t) == n and set(t["tomo"]) == {1}, sorted(set(t["tomo"]))
    doc = dio.read_doc(os.path.join(d, "tomograms.doc"))
    assert list(doc) == [1] and os.path.samefile(doc[1], path)
    tags = np.asarray(P.table(ref, "picks").read()["tag"])
    assert sorted(tags) == sorted(t["tag"]) == list(range(1, n + 1))

    ex, out, _ = _job(P, "TomoExportDynamo", dict(picks=ref.id), {})
    g = dio.read_tbl(os.path.join(ex.path, "dynamo", "particles.tbl"))
    assert out["carried"] == out["picks"] == n and not out.get("renumbered"), out
    a, b = t.set_index("tag").sort_index(), g.set_index("tag").sort_index()
    assert list(a.index) == list(b.index) and set(b["tomo"]) == {1}
    va = dio.centre_voxel(a[["x", "y", "z"]].to_numpy(), a[["dx", "dy", "dz"]].to_numpy())
    vb = dio.centre_voxel(b[["x", "y", "z"]].to_numpy(), b[["dx", "dy", "dz"]].to_numpy())
    assert np.abs(va - vb).max() < 2e-3
    assert dio.read_doc(os.path.join(ex.path, "dynamo", "tomograms.doc")) == {1: doc[1]}

    # the refined tables as Dynamo's own input: imported with their tomogram list, every particle is where it was
    P2 = Project(str(tmp_path / "prj2"))
    back, _ = _import(P2, os.path.join(d, last), os.path.join(d, "tomograms.doc"))
    c0, c1 = _picks(P, ref), _picks(P2, back)
    assert np.array_equal(c0["tag"], c1["tag"])
    for k in ("x_a", "y_a", "z_a"):
        assert np.abs(c0[k] - c1[k]).max() < 0.02 * truth["apix"], k

    # a table written before: the series' bare index, no tomogram list beside it
    from celeris.sta3d_job import DynamoTables
    assert DynamoTables.index_base(d) == 1
    os.remove(os.path.join(d, "tomograms.doc"))
    assert DynamoTables.index_base(d) == 0
    for f in os.listdir(d):
        o = dio.read_tbl(os.path.join(d, f))
        o["tomo"] = 0
        dio.write_tbl(o, os.path.join(d, f))
    ex0, out0, _ = _job(P, "TomoExportDynamo", dict(picks=ref.id), {})
    g0 = dio.read_tbl(os.path.join(ex0.path, "dynamo", "particles.tbl"))
    assert out0["carried"] == n and set(g0["tomo"]) == {1}

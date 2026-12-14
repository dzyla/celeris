# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoImportDynamo (dynamo_import.py): a Dynamo table and tomogram list -> tomography picks. Positions and poses
against a synthetic project with known ones, a table binned relative to its tomogram, a tomogram whose y and z are
swapped, rows of tomograms missing from the list or outside their tomogram, the link to a tilt-series set. CPU, a few
seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_dynamo_import.py
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from dynamo_sim import make_project  # noqa: E402

from celeris import dynamo_import as dim  # noqa: E402
from celeris import tomojobs  # noqa: E402
from celeris.project import Project  # noqa: E402
from celeris.tomo_pick import PICK_COLUMNS, load_picks, matrices  # noqa: E402

EXTRA = ("tomo", "tag", "dyn_class", "cc", "ftype", "ymin", "ymax", "xmin", "xmax")


def _run(tmp_path, truth, **settings):
    P = Project(str(tmp_path / "prj"))
    j = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(dict(table=truth["table"], tomograms=truth["doc"]),
                                                          **settings))
    lines = []
    out = tomojobs.tomo_registry()["TomoImportDynamo"].run(P, j, log=lines.append)
    return P, P.job(j.id), out, "\n".join(map(str, lines))


def _picks(P, j):
    """All kept picks of a job in tag order: X (n, 3) Å, M (n, 3, 3), the columns."""
    tabs = load_picks(P, j)
    c = {k: np.concatenate([np.asarray(t[k]) for t in tabs.values()]) for k in next(iter(tabs.values()))}
    o = np.argsort(c["tag"])
    c = {k: v[o] for k, v in c.items()}
    X = np.stack([c["x_a"], c["y_a"], c["z_a"]], 1).astype(np.float64)
    M = matrices(np.stack([c["rot"], c["tilt"], c["psi"]], 1))
    sub = matrices(np.stack([c["sub_rot"], c["sub_tilt"], c["sub_psi"]], 1))
    return X, sub @ M, c


def test_import_positions_and_poses(tmp_path):
    truth = make_project(str(tmp_path / "dyn"), n=12, tomos=(1, 2))
    P, j, out, _ = _run(tmp_path, truth)
    assert j.status == "finished" and out["picks"] == 12 and out["tomograms"] == 2
    assert out["missing_tomogram"] == 0 and out["outside"] == 0
    X, M, c = _picks(P, j)
    assert set(PICK_COLUMNS) | set(EXTRA) <= set(c)
    assert np.abs(X - truth["X"]).max() < 1e-3                       # Å
    assert np.abs(M - truth["M"]).max() < 1e-4
    assert (c["sub_rot"] == 0).all() and (c["sub_tilt"] == 0).all() and (c["sub_psi"] == 0).all()   # Ms = I
    assert np.array_equal(c["tomo"], truth["tomo"]) and np.allclose(c["cc"], truth["cc"], atol=1e-6)
    assert (c["ftype"] == 1).all() and np.allclose(c["ymin"], -54) and np.allclose(c["ymax"], 66)
    assert len(np.unique(c["uid"])) == 12
    tg = dim.tomograms_of(P, j)                                      # data/jNNN_tomograms.json
    assert sorted(tg) == [1, 2] and tg[1]["shape_zyx"] == list(truth["shape"]) and tg[1]["series"] is None
    assert tg[1]["apix"] == pytest.approx(10.8)
    assert os.path.samefile(tg[1]["path"], str(tmp_path / "dyn" / "tomo_1.mrc"))
    with open(j.find("tomograms.json"), encoding="utf-8") as f:
        assert set(json.load(f)) == {"1", "2"}
    # the voxel the particle sits on, from X and the tomogram frame (Task 5 crops there)
    from celeris.tomo_pick import Tomogram
    import torch
    t = Tomogram(torch.empty(truth["shape"], device="meta"), (10.8,) * 3, 0.0)
    assert np.abs(t.to_voxel(X)[:, ::-1] - truth["voxel"]).max() < 1e-4


def test_binned_table_is_rescaled(tmp_path):
    truth = make_project(str(tmp_path / "dyn"), n=12, apix=10.8, table_apix=2.7)
    P, j, out, log = _run(tmp_path, truth)
    X, _, _ = _picks(P, j)
    assert out["picks"] == 12 and np.abs(X - truth["X"]).max() < 1e-3      # positions divided by 4
    w = " ".join(out.get("warnings", []))
    assert "2.7" in w and "10.8" in w and "2.7" in log and "10.8" in log
    # the pixel size given by hand wins over column 36: here the wrong one, so every row lands outside
    with pytest.raises(ValueError, match=r"outside.*table at 2\.7 Å/px"):
        _run(tmp_path / "b", truth, apix=10.8)


def test_yz_swapped_tomogram_warns(tmp_path):
    truth = make_project(str(tmp_path / "dyn"), n=12, shape=(40, 120, 136), swap_yz_file=True)
    with pytest.raises(ValueError) as e:
        _run(tmp_path, truth)
    assert "flipyz" in str(e.value) and "rotx" in str(e.value)


def test_missing_tomogram_index(tmp_path):
    truth = make_project(str(tmp_path / "dyn"), n=12, tomos=(1, 2, 3), listed=(1, 3))
    P, j, out, log = _run(tmp_path, truth)
    assert out["missing_tomogram"] == int((truth["tomo"] == 2).sum()) == 4
    assert out["picks"] == 8 and sorted(load_picks(P, j)) == [1, 3]
    assert "missing_tomogram" in out and "2" in " ".join(out.get("warnings", [])) and "not in" in log


def test_rows_outside_are_skipped_and_counted(tmp_path):
    truth = make_project(str(tmp_path / "dyn"), n=12)
    import pandas as pd
    from celeris import dynamo_io as dio
    t = dio.read_tbl(truth["table"])
    t.loc[[2, 5], "x"] = 5000.0                                      # two rows beyond the tomogram's x
    t.loc[7, "aligned"] = 0
    dio.write_tbl(pd.DataFrame(t), truth["table"])
    P, j, out, log = _run(tmp_path, truth)
    assert out["outside"] == 2 and out["picks"] == 10 and "outside" in log
    _, _, c = _picks(P, j)
    assert 3 not in c["tag"] and 6 not in c["tag"]
    P2, j2, out2, _ = _run(tmp_path / "a", truth, only_aligned=True)
    assert out2["not_aligned"] == 1 and out2["picks"] == 9


def _set_header_apix(path, a):
    import mrcfile
    with mrcfile.open(path, "r+") as m:
        m.voxel_size = a


def _bin_from_corner(path_in, path_out, b, apix):
    """A tomogram binned by b as IMOD's binvol does: block means from the corner (voxel [0, 0, 0]'s outer corner kept),
    a remainder at the far end dropped."""
    import mrcfile
    with mrcfile.open(path_in) as m:
        v = np.asarray(m.data, np.float32)
    n = [s // b for s in v.shape]
    v = v[:n[0] * b, :n[1] * b, :n[2] * b].reshape(n[0], b, n[1], b, n[2], b).mean((1, 3, 5))
    with mrcfile.new(path_out, overwrite=True) as m:
        m.set_data(v)
        m.voxel_size = apix


def _series_job(P, shape, apix, z0, path):
    from celeris.tomo_io import TiltSeriesSet
    rec = P.new_job("TomoReconstruct", {}, [], "rec")
    ser = [dict(name="tomo_1", tomogram=dict(path=path, apix=apix, shape=list(shape), z_offset_a=z0)),
           dict(name="other", tomogram=dict(path="x.mrc", apix=apix, shape=[10, 10, 10], z_offset_a=0.0))]
    TiltSeriesSet(ser, dict(ts=np.array([0, 1]), tilt_deg=np.zeros(2, np.float32),
                            enabled=np.ones(2, bool))).save(rec)
    P.set_status(rec, "finished", {})
    return rec


def _run_series(P, truth, rec):
    j = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=truth["doc"], series=rec.id))
    return j, tomojobs.tomo_registry()["TomoImportDynamo"].run(P, j, log=lambda m: None)


def test_series_link(tmp_path):
    """The Dynamo tomogram a bin-2 copy of the series' tomogram made from the corner (IMOD binvol), the table at its
    pixel size: each particle lands in the series' alignment frame (z offset included) within 0.25 series voxel of the
    truth. Odd series sizes: the copy's centre voxel n // 2 is half a series voxel off the series' own (a centre-to-
    centre mapping would fail here); tomograms.json names the series."""
    shape = (59, 123, 139)
    truth = make_project(str(tmp_path / "dyn"), n=10, shape=shape, apix=10.8, table_apix=21.6, tomos=(1,))
    full = str(tmp_path / "dyn" / "tomo_1_full.mrc")
    os.replace(str(tmp_path / "dyn" / "tomo_1.mrc"), full)
    _bin_from_corner(full, str(tmp_path / "dyn" / "tomo_1.mrc"), 2, 21.6)      # (29, 61, 69) at 21.6 Å
    P = Project(str(tmp_path / "prj"))
    rec = _series_job(P, shape, 10.8, -150.0, full)
    j, out = _run_series(P, truth, rec)
    assert out["linked"] == 1 and out["outside"] == 0 and rec.id in [P.job(x).id for x in P.lineage(P.job(j.id))]
    X, _, _ = _picks(P, P.job(j.id))
    assert np.abs(X - (truth["X"] + [0, 0, -150.0])).max() < 0.25 * 10.8
    tg = dim.tomograms_of(P, j)[1]
    assert tg["series"] == 0 and tg["z_offset_a"] == -150.0


def test_series_link_refusals(tmp_path):
    """Same voxel size: the shapes must be equal; another binning: the extents within one series voxel per axis
    (the header rule; the series' tomogram file is absent here, so there is no content check and the job warns)."""
    truth = make_project(str(tmp_path / "dyn"), n=6, shape=(56, 120, 136), paste=False)
    tomo = str(tmp_path / "dyn" / "series_tomogram_not_on_disk.mrc")
    P = Project(str(tmp_path / "prj"))
    with pytest.raises(ValueError, match=r"136 x 120 x 56.*136 x 121 x 56"):
        _run_series(P, truth, _series_job(P, (56, 121, 136), 10.8, 0.0, tomo))
    with pytest.raises(ValueError, match="field of view"):
        _run_series(P, truth, _series_job(P, (28, 62, 68), 21.6, 0.0, tomo))      # y 1339 vs 1296 Å
    j, out = _run_series(P, truth, _series_job(P, (28, 60, 68), 21.6, 0.0, tomo))
    assert out["linked"] == 1 and any("by its header only" in w for w in out["warnings"])


def test_edge_row_on_near_cubic_tomogram_is_skipped(tmp_path):
    """One row just beyond z of a tomogram whose y and z sizes are close fits the y/z-swapped shape too: skipped and
    counted, not refused as a swap (more than half of the rows must be outside for that)."""
    import pandas as pd
    from celeris import dynamo_io as dio
    truth = make_project(str(tmp_path / "dyn"), n=12, shape=(100, 104, 136), paste=False)
    t = dio.read_tbl(truth["table"])
    t.loc[3, "z"], t.loc[3, "dz"] = 101.0, 0.0
    dio.write_tbl(pd.DataFrame(t), truth["table"])
    P, j, out, log = _run(tmp_path, truth)
    assert out["outside"] == 1 and out["picks"] == 11 and "outside" in log


def test_tomogram_apix_when_the_header_has_none(tmp_path):
    """Header 1.0 (no pixel size): tomogram_apix gives the tomogram's; without it the tomogram is taken at the table's
    pixel size and the job says so; a table that then does not fit is refused without a pixel size to try."""
    truth = make_project(str(tmp_path / "dyn"), n=12, apix=10.8, table_apix=2.7, paste=False)
    _set_header_apix(str(tmp_path / "dyn" / "tomo_1.mrc"), 1.0)
    P, j, out, log = _run(tmp_path, truth, tomogram_apix=10.8)
    X, _, _ = _picks(P, j)
    assert out["picks"] == 12 and np.abs(X - truth["X"]).max() < 1e-3          # positions divided by 4
    assert "2.7" in " ".join(out["warnings"]) and "10.8" in " ".join(out["warnings"])
    with pytest.raises(ValueError) as e:
        _run(tmp_path / "b", truth)
    m = str(e.value)
    assert "tomogram_apix" in m and "would" not in m and "assumed equal to the table's" in m
    same = make_project(str(tmp_path / "s"), n=12, apix=10.8, table_apix=10.8, paste=False)
    _set_header_apix(str(tmp_path / "s" / "tomo_1.mrc"), 0.0)
    P, j, out, log = _run(tmp_path / "c", same)
    X, _, _ = _picks(P, j)
    assert np.abs(X - same["X"]).max() < 1e-3
    assert "assumed equal to the table's" in " ".join(out["warnings"])


def test_tomogram_apix_wins_over_a_wrong_header(tmp_path):
    """A header with a wrong voxel size (EMPIAR-10045's tomogram 05 says 2.2764 Å; the entry, EMD-3228 and RELION
    use 2.17 Å): tomogram_apix given by hand is the tomogram's pixel size, the header's is named in a warning, and
    the positions (table at the tomogram's pixel size) are not rescaled."""
    truth = make_project(str(tmp_path / "dyn"), n=12, apix=10.8, paste=False)      # column 36 0: not given
    _set_header_apix(str(tmp_path / "dyn" / "tomo_1.mrc"), 11.3)
    P, j, out, log = _run(tmp_path, truth, tomogram_apix=10.8)
    X, _, _ = _picks(P, j)
    assert dim.tomograms_of(P, j)[1]["apix"] == pytest.approx(10.8)
    assert out["picks"] == 12 and np.abs(X - truth["X"]).max() < 1e-3
    w = " ".join(out["warnings"])
    assert "11.3" in w and "10.8" in w and "tomogram_apix" in w and "rescaled" not in w
    P, j, out, log = _run(tmp_path / "b", truth)                                   # without it: the header's
    assert dim.tomograms_of(P, j)[1]["apix"] == pytest.approx(11.3)


def test_missing_class_and_wedge_type(tmp_path):
    """NaN in class / ftype: class -1 (none), ftype 1 (a single-axis wedge, Dynamo's default)."""
    import pandas as pd
    from celeris import dynamo_io as dio
    truth = make_project(str(tmp_path / "dyn"), n=6, paste=False)
    t = dio.read_tbl(truth["table"])
    t.loc[1, "class"], t.loc[1, "ftype"] = np.nan, np.nan
    dio.write_tbl(pd.DataFrame(t), truth["table"])
    P, j, out, _ = _run(tmp_path, truth)
    _, _, c = _picks(P, j)
    assert c["dyn_class"][1] == -1 and c["ftype"][1] == 1 and c["dyn_class"][0] == 1


def test_make_refuses(tmp_path):
    truth = make_project(str(tmp_path / "dyn"), n=3, paste=False)
    P = Project(str(tmp_path / "prj"))
    with pytest.raises(ValueError, match="table"):
        tomojobs.new_job(P, "TomoImportDynamo", {}, dict(tomograms=truth["doc"]))
    with pytest.raises(ValueError, match="no such"):
        tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=str(tmp_path / "nope.doc")))
    mc = P.new_job("TomoImport", {}, [], "imp")
    with pytest.raises(ValueError, match="TomoReconstruct"):
        tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=truth["doc"], series=mc.id))

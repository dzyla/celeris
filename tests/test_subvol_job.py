# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoCropSubvolumes (subvol_job.py, "Crop subtomograms"): 3D subtomograms cut at picked positions with each
particle's missing wedge. Picks from an Import from Dynamo job (the synthetic Dynamo project of dynamo_sim) and from a
picks job on a Celeris tilt series; particles near an edge skipped and counted; the sub-voxel residual kept as the
starting shift; the box-edge normalisation. CPU, a few seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_subvol_job.py
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from dynamo_sim import PARTICLE_BOX, make_project, particle  # noqa: E402

from celeris import subvol_job as svj  # noqa: E402
from celeris import subvolumes as sv  # noqa: E402
from celeris import tomojobs  # noqa: E402
from celeris.dynamo_io import nearest_voxel  # noqa: E402
from celeris.project import Project  # noqa: E402
from celeris.tomo_pick import rotate  # noqa: E402
from celeris.voltools import window  # noqa: E402

SHAPE = (56, 120, 136)
APIX = 10.8


def _import(P, truth):
    j = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=truth["doc"]))
    tomojobs.tomo_registry()["TomoImportDynamo"].run(P, j, log=lambda m: None)
    return P.job(j.id)


def _crop(P, picks, **settings):
    lines = []
    j = tomojobs.new_job(P, "TomoCropSubvolumes", dict(picks=picks.id), settings)
    out = tomojobs.tomo_registry()["TomoCropSubvolumes"].run(P, j, log=lines.append)
    return P.job(j.id), out, "\n".join(map(str, lines))


def _in_wedge(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.fft.irfftn(torch.fft.rfftn(v) * w, s=v.shape)


def _cc(a, b, mask=None):
    a, b = a.double().flatten(), b.double().flatten()
    if mask is not None:
        m = mask.flatten() > 0
        a, b = a[m], b[m]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / torch.sqrt((a * a).sum() * (b * b).sum()))


def _edge(box, cent, big, shape=SHAPE):
    """Indices of centres (0-based x y z voxels) whose crop of `big` voxels leaves a tomogram of shape (z y x)."""
    lo = nearest_voxel(cent) - big // 2
    n = np.array(shape[::-1])
    return np.flatnonzero(~((lo >= 0).all(1) & (lo + big <= n).all(1)))


def test_crop_job_from_imported_dynamo(tmp_path):
    """Synthetic Dynamo project (8 particles, none overlapping another's box: seed 15; random poses, one tomogram) ->
    import -> crop at box 32: each crop turned
    back into the reference frame (tomo_pick.rotate(sub, M^T)) is the phantom, compared inside the particle's wedge
    (wedge_mask in the reference frame) and within the phantom's box; poses, positions, wedges and halves of the set."""
    truth = make_project(str(tmp_path / "dyn"), n=8, shape=(80, 120, 136), seed=15)
    P = Project(str(tmp_path / "prj"))
    imp = _import(P, truth)
    j, out, log = _crop(P, imp, box_px=32)
    edge = _edge(32, truth["voxel"], 32, shape=truth["shape"])          # (dynamo_sim keeps 13 voxels from an edge)
    kept = np.setdiff1d(np.arange(8), edge)
    assert j.status == "finished" and out["particles"] == len(kept) >= 5 and out["skipped_edge"] == len(edge)
    S = svj.load(P, j)
    assert S.n == len(kept) and S.box == 32 and S.apix == pytest.approx(APIX)
    M, X = S.poses()
    o = np.argsort(S.tag)
    assert np.array_equal(S.tag[o].astype(int), truth["tag"][kept].astype(int))
    assert np.abs(X[o] - truth["X"][kept]).max() < 1e-3 and np.abs(M[o] - truth["M"][kept]).max() < 1e-4
    assert np.abs(S.shift0()).max() < 1e-3                            # the synthetic centres are integer voxels
    ref = window(torch.as_tensor(particle()), 32)
    box_mask = window(torch.ones((PARTICLE_BOX,) * 3), 32)
    ccs = []
    for i in range(S.n):
        sub = S.get(i)
        assert sub.dtype == torch.float32 and tuple(sub.shape) == (32, 32, 32)
        w = S.wedge(i)
        assert (w.ftype, w.ymin, w.ymax, w.xmin, w.xmax) == (1, -54, 66, -60, 60) and w.normals is None
        Mi = torch.as_tensor(M[i], dtype=torch.float32)
        back = rotate(sub, Mi.T[None])[0]
        wm = sv.wedge_mask(w, 32, M[i]).float()
        ccs.append(_cc(_in_wedge(back, wm), _in_wedge(ref, wm), box_mask))
    print("cc in the wedge:", np.round(ccs, 3))
    assert min(ccs) > 0.95
    with open(j.find("wedges.json"), encoding="utf-8") as f:
        assert len(json.load(f)["wedges"]) == 1                      # one distinct wedge, stored once
    assert len(np.unique(S.uid)) == S.n
    # a whole batch at once, on the requested device
    allv = S.get(np.arange(S.n)[::-1])
    assert tuple(allv.shape) == (S.n, 32, 32, 32) and torch.allclose(allv[-4], S.get(3))


def test_edge_particles_counted(tmp_path):
    """Picks within half a box of an edge are skipped and counted (summary skipped_edge), never padded; bin 2 cuts
    box x bin voxels, so more of them are near an edge."""
    truth = make_project(str(tmp_path / "dyn"), n=16, shape=SHAPE)
    P = Project(str(tmp_path / "prj"))
    imp = _import(P, truth)
    for box, bin_ in ((32, 1), (24, 2)):
        edge = _edge(box, truth["voxel"], box * bin_)
        assert 0 < len(edge) < 16
        j, out, log = _crop(P, imp, box_px=box, bin=bin_)
        assert out["skipped_edge"] == len(edge) and out["particles"] == 16 - len(edge)
        assert "edge" in log and "edge" in " ".join(out.get("warnings", []))
        S = svj.load(P, j)
        assert S.n == 16 - len(edge) and S.box == box and S.apix == pytest.approx(APIX * bin_)
        kept_tags = set(np.asarray(truth["tag"])[np.setdiff1d(np.arange(16), edge)].astype(int))
        assert set(S.tag.astype(int)) == kept_tags
    j, out, log = _crop(P, imp, box_px=60)                      # thicker than the tomogram (56): none fits
    assert out["particles"] == 0 and out["skipped_edge"] == 16 and "no subvolume" in " ".join(out["warnings"])
    assert svj.load(P, j).n == 0


def test_residual_shift_and_normalisation(tmp_path):
    """A table centre moved by a fraction of a voxel: the crop stays on the nearest voxel and the residual (centre -
    crop centre, Å) is the starting shift; normalised crops have mean 0 and sd 1 in the box-edge shell."""
    import pandas as pd
    from celeris import dynamo_io as dio
    truth = make_project(str(tmp_path / "dyn"), n=6, shape=(80, 120, 136))
    t = dio.read_tbl(truth["table"])
    d = np.array([0.3, -0.2, 0.45])
    t.loc[:, ["dx", "dy", "dz"]] = t[["dx", "dy", "dz"]].to_numpy() + d
    dio.write_tbl(pd.DataFrame(t), truth["table"])
    P = Project(str(tmp_path / "prj"))
    j, out, _ = _crop(P, _import(P, truth), box_px=32)
    S = svj.load(P, j)
    assert np.abs(S.shift0() - d * APIX).max() < 1e-3
    shell = svj.edge_shell(32)
    for i in range(S.n):
        v = S.get(i)[shell]
        assert abs(float(v.mean())) < 1e-2 and float(v.std()) == pytest.approx(1.0, abs=1e-2)
    j2, _, _ = _crop(P, P.job(j.params["picks"]), box_px=32, normalise=False, invert=True)
    S2 = svj.load(P, j2)
    a, b = S.get(0), S2.get(0)
    assert _cc(a, -b) > 0.999                                       # inverted, not normalised: the same up to scale


def _series(P, truth, path, apart=False):
    """A Reconstruct tomograms job whose one series (tilts -54..66 about y) has the synthetic tomogram, and a TomoPick
    job on it holding the truth's particles as picks (apart: a TomoPick with no inputs whose series names no
    tomogram - the crop finds the Reconstruct job outside its lineage)."""
    from celeris.tomo_io import TiltSeriesSet
    from celeris.tomo_pick import euler, picks_table
    rec = P.new_job("TomoReconstruct", {}, [], "rec")
    tilt = np.arange(-54, 67, 3, dtype=np.float32)
    n = len(tilt)
    ser = [dict(name="tomo_1", tomogram=dict(path=path, apix=APIX, shape=list(truth["shape"]), z_offset_a=0.0))]
    cols = dict(ts=np.zeros(n, np.int32), tilt_deg=tilt, enabled=np.ones(n, bool), x_tilt=np.zeros(n, np.float32),
                y_tilt=tilt, z_rot=np.full(n, 85.0, np.float32), x_shift_a=np.zeros(n, np.float32),
                y_shift_a=np.zeros(n, np.float32))
    ts = TiltSeriesSet(ser, cols)
    ts.save(rec)
    P.set_status(rec, "finished", {})
    pk = P.new_job("TomoPick", {}, [] if apart else [rec], "pick")
    c = picks_table("tomo_1", truth["X"], np.ones(len(truth["X"])), part=euler(truth["M"]))
    P.table(pk, "picks").write(c, np.zeros(len(truth["X"]), np.int32))
    (TiltSeriesSet([dict(name="tomo_1")], cols) if apart else ts).save(pk)
    P.set_status(pk, "finished", {})
    return rec, pk, ts


def test_crop_from_celeris_picks(tmp_path):
    """Picks of a TomoPick job on a Celeris series: the series' tomogram, its measured beam directions as each
    particle's wedge (dewedge.series_normals), the same crops as from the Dynamo import of the same particles."""
    from celeris import dewedge
    truth = make_project(str(tmp_path / "dyn"), n=8, shape=(80, 120, 136))
    P = Project(str(tmp_path / "prj"))
    rec, pk, ts = _series(P, truth, str(tmp_path / "dyn" / "tomo_1.mrc"))
    j, out, text = _crop(P, pk, box_px=32)
    assert "weighting" not in text                                  # (a ramp tomogram: nothing said)
    P.update_params(P.job(rec.id), weighting="sirt_like", sirt_iterations=30)
    _, _, text = _crop(P, pk, box_px=32)                            # the subvolumes keep the SIRT-like filter: said
    assert "weighting sirt_like (30 iterations)" in text
    edge = _edge(32, truth["voxel"], 32, shape=truth["shape"])
    assert out["particles"] == 8 - len(edge) >= 5 and out["skipped_edge"] == len(edge)
    S = svj.load(P, j)
    w = S.wedge(0)
    assert w.normals is not None and np.allclose(w.normals, dewedge.series_normals(ts, 0))
    M, X = S.poses()
    jd, _, _ = _crop(P, _import(P, truth), box_px=32)
    D = svj.load(P, jd)
    Md, Xd = D.poses()
    for i in range(S.n):
        k = int(np.argmin(np.abs(Xd - X[i]).sum(1)))
        assert np.abs(Xd[k] - X[i]).max() < 1e-2 and np.abs(Md[k] - M[i]).max() < 1e-4
        assert torch.allclose(S.get(i), D.get(k), atol=2e-3)


def test_dynamo_tomogram_linked_to_a_series(tmp_path):
    """A Dynamo tomogram that is a bin-2 copy of a series' tomogram (positions imported into the series' frame, corner
    to corner): cropped from the Dynamo tomogram at the same voxels, with the same residuals, as an import of the same
    table without the link."""
    from test_dynamo_import import _bin_from_corner, _series_job
    shape = (59, 123, 139)
    truth = make_project(str(tmp_path / "dyn"), n=10, shape=shape, apix=10.8, table_apix=21.6, tomos=(1,))
    full = str(tmp_path / "dyn" / "tomo_1_full.mrc")
    os.replace(str(tmp_path / "dyn" / "tomo_1.mrc"), full)
    _bin_from_corner(full, str(tmp_path / "dyn" / "tomo_1.mrc"), 2, 21.6)      # (29, 61, 69) at 21.6 Å
    P = Project(str(tmp_path / "prj"))
    rec = _series_job(P, shape, 10.8, -150.0, full)
    lk = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=truth["doc"], series=rec.id))
    assert tomojobs.tomo_registry()["TomoImportDynamo"].run(P, lk, log=lambda m: None)["linked"] == 1
    j1, o1, _ = _crop(P, P.job(lk.id), box_px=12)
    j2, o2, _ = _crop(P, _import(P, truth), box_px=12)
    A, B = svj.load(P, j1), svj.load(P, j2)
    assert o1["particles"] == o2["particles"] > 0 and o1["skipped_edge"] == o2["skipped_edge"]
    assert A.apix == pytest.approx(21.6) and np.array_equal(A.tag, B.tag)
    assert np.abs(A.shift0() - B.shift0()).max() < 1e-2
    assert torch.equal(A.get(np.arange(A.n)), B.get(np.arange(B.n)))
    assert np.abs(A.poses()[1] - (B.poses()[1] + _offset(B, A))).max() < 1e-2


def _offset(B, A):
    """X of the linked import minus the unlinked one's: the series frame's centre and z offset (the same for all)."""
    return (A.poses()[1] - B.poses()[1]).mean(0)


def test_make_refuses(tmp_path):
    truth = make_project(str(tmp_path / "dyn"), n=3, paste=False)
    P = Project(str(tmp_path / "prj"))
    imp = _import(P, truth)
    with pytest.raises(ValueError, match="box_px"):
        tomojobs.new_job(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=3))
    with pytest.raises(ValueError, match="bin"):
        tomojobs.new_job(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(bin=0))
    other = P.new_job("TomoImport", {}, [], "imp")
    with pytest.raises(ValueError, match="TomoImportDynamo"):
        tomojobs.new_job(P, "TomoCropSubvolumes", dict(picks=other.id), {})


def test_integer_dynamo_coordinates_crop_as_dtcrop(tmp_path):
    """Integer Dynamo coordinates (dynamo_table_blank from a coordinate list) lie at v = x - 0.5 in the tomogram's
    voxels: exactly half way, where dtcrop takes voxel x (0-based). Through the import's Å positions (float32) at a
    voxel size with no short binary fraction the half came out a hair below for some rows and their cubes one voxel
    off (EMPIAR-10045 at 2.2764 Å: every one of 20 compared crops, cc 0.003 with dtcrop's). Each cube is the
    tomogram's region about voxel (x, y, z) and the starting shift is -half a voxel on every axis."""
    from dynamo_sim import write_mrc
    import pandas as pd
    from celeris import dynamo_io as dio
    apix, shape, b = 2.2763967514038086, (24, 24, 1024), 8
    rng = np.random.default_rng(4)
    vol = rng.standard_normal(shape).astype(np.float32)
    folder = tmp_path / "dyn"
    folder.mkdir()
    write_mrc(str(folder / "tomo_1.mrc"), vol, apix)
    x = np.arange(b // 2, shape[2] - b // 2)
    cols = np.zeros((len(x), 41))
    cols[:, 0] = np.arange(1, len(x) + 1)
    cols[:, 12] = 1
    cols[:, 13], cols[:, 14], cols[:, 15], cols[:, 16] = -60, 60, -60, 60
    cols[:, 19] = 1
    cols[:, 23], cols[:, 24], cols[:, 25] = x, 12, 12
    dio.write_tbl(pd.DataFrame(cols, columns=dio._names(41)), str(folder / "particles.tbl"))
    dio.write_doc(str(folder / "tomograms.doc"), {1: "tomo_1.mrc"})
    P = Project(str(tmp_path / "prj"))
    imp = _import(P, dict(table=str(folder / "particles.tbl"), doc=str(folder / "tomograms.doc")))
    j, out, _ = _crop(P, imp, box_px=b, normalise=False)
    assert out["particles"] == len(x) and out["skipped_edge"] == 0
    S = svj.load(P, j)
    o = np.argsort(S.tag)
    got = S.get(o).numpy()
    want = np.stack([vol[8:16, 8:16, xi - b // 2:xi + b // 2] for xi in x])
    want = want - want.mean(axis=(1, 2, 3), keepdims=True)
    off = np.flatnonzero(np.abs(got - want).max(axis=(1, 2, 3)) > 0.01)
    assert len(off) == 0, f"{len(off)} of {len(x)} cubes not at dtcrop's voxel, x = {x[off][:8]}"
    assert np.abs(S.shift0()[o] + apix / 2).max() < 1e-3


def test_tomogram_outside_the_lineage_warns(tmp_path):
    """Picks whose lineage holds no tomogram take the newest finished Reconstruct tomograms job of their series
    (tomoview.tomograms, other=True): the crop says so in the log and the summary, naming that job."""
    truth = make_project(str(tmp_path / "dyn"), n=8, shape=(80, 120, 136))
    P = Project(str(tmp_path / "prj"))
    rec, pk, _ = _series(P, truth, str(tmp_path / "dyn" / "tomo_1.mrc"), apart=True)
    j, out, log = _crop(P, pk, box_px=32)
    w = [m for m in out["warnings"] if "may differ" in m]
    assert len(w) == 1 and rec.name in w[0] and pk.name in w[0] and "may differ" in log
    assert out["particles"] >= 5
    rec2, pk2, _ = _series(P, truth, str(tmp_path / "dyn" / "tomo_1.mrc"))       # in its lineage: no warning
    assert not any("may differ" in m for m in _crop(P, pk2, box_px=32)[1].get("warnings", []))


def _rss_file_kb():
    """Resident pages of mapped files: RssFile, plus RssShmem - a file on tmpfs (a /tmp in RAM) is mapped as shmem."""
    kb = None
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith(("RssFile:", "RssShmem:")):
                kb = (kb or 0) + int(line.split()[1])
    return kb


@pytest.mark.skipif(not os.path.exists("/proc/self/status") or not hasattr(os, "posix_fadvise"),
                    reason="needs Linux /proc and posix_fadvise")
def test_crop_gives_back_mapped_pages(tmp_path, monkeypatch):
    """crop_many(release=True) on a memory-mapped tomogram: the same cubes, and the map's pages leave the resident
    set as it goes (release_pages: madvise + posix_fadvise DONTNEED) - without it every page a cube touched stays
    (a 34 GB tomogram held 42 GB resident at box 200). Into a memory-mapped output too, flushed and given back."""
    shape, b = (32, 1024, 1024), 16                                  # 128 MB, x fastest: a cube touches 256 pages
    path = str(tmp_path / "t.npy")
    t = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    for z in range(shape[0]):
        t[z] = np.random.default_rng(z).standard_normal(shape[1:], dtype=np.float32)
    t.flush()
    del t
    yy, zz = np.meshgrid(np.arange(8, 1016, 16), [8, 24])
    cent = np.stack([np.full(yy.size, 500.0), yy.ravel(), zz.ravel()], 1)     # 126 cubes over every y row
    res = {}
    for rel in (False, True):
        sv.release_pages(np.load(path, mmap_mode="r"))
        vol = np.load(path, mmap_mode="r")
        monkeypatch.setattr(sv, "RELEASE_BYTES", 1)                 # give back after every cube
        r0 = _rss_file_kb()
        out = np.lib.format.open_memmap(str(tmp_path / f"o{rel}.npy"), mode="w+", dtype=np.float16,
                                        shape=(len(cent), b, b, b))
        o, kept = sv.crop_many(vol, cent, b, out=out, batch=8, release=rel)
        res[rel] = (_rss_file_kb() - r0, np.array(o))
        del vol, out, o
    assert np.array_equal(res[False][1], res[True][1])
    assert res[False][0] > 20_000 and res[True][0] < 4_000, (res[False][0], res[True][0])


def test_storage_counts_subvolume_stacks(tmp_path):
    """The Storage card counts a crop job's Subvolumes/*.npy as its heavy files (project.HEAVY via tomojobs.HEAVY,
    _heavy_file); purge refuses it (rebuild could not cut them again: not REBUILDABLE)."""
    from celeris.project import _heavy_file
    truth = make_project(str(tmp_path / "dyn"), n=8, shape=(80, 120, 136))
    P = Project(str(tmp_path / "prj"))
    j, out, _ = _crop(P, _import(P, truth), box_px=32)
    row = P.disk().set_index("job").loc[j.name]
    stacks = sum(os.path.getsize(os.path.join(j.data_path, "Subvolumes", f))
                 for f in os.listdir(os.path.join(j.data_path, "Subvolumes")))
    assert stacks > 0 and row["purgeable_gb"] == pytest.approx(stacks / 1e9, abs=1e-3)
    assert _heavy_file("data/003/Subvolumes/tomo_1.npy", (".npy",))
    assert not _heavy_file("data/003/other/x.npy", (".npy",))
    with pytest.raises(ValueError, match="cannot be purged"):
        P.purge(j)


def test_host_batch_cap(tmp_path, monkeypatch):
    """A batch's float32 cubes on the host stay under HOST_BATCH_BYTES whatever the device's room."""
    truth = make_project(str(tmp_path / "dyn"), n=8, shape=(80, 120, 136))
    P = Project(str(tmp_path / "prj"))
    monkeypatch.setattr(svj, "HOST_BATCH_BYTES", 3 * 4 * 32 ** 3)
    _, out, log = _crop(P, _import(P, truth), box_px=32)
    assert "3 cubes at a time" in log and out["particles"] >= 5


def _series_with_old_ctf(P, truth, path):
    """_series with a CTF: a TomoMotionCtf made before tomo_io.CTF_ANGLE_MODEL 2 (no record, no parameter; strip
    fits' astigmatism angles in the strip's frame) under the Reconstruct tomograms job and the picks. (picks job, the
    stored angles, the strip-fitted rows)"""
    from celeris.tomo_io import TiltSeriesSet, strip_fitted, tilt_uids
    from celeris.tomo_pick import euler, picks_table
    tilt = np.arange(-54, 67, 3, dtype=np.float32)
    n = len(tilt)
    ang = np.linspace(5.0, 175.0, n).astype(np.float32)
    cols = dict(ts=np.zeros(n, np.int32), tilt_uid=tilt_uids("tomo_1", np.arange(n), tilt), z_value=np.arange(n),
                tilt_deg=tilt, enabled=np.ones(n, bool), x_tilt=np.zeros(n, np.float32), y_tilt=tilt,
                z_rot=np.full(n, 85.0, np.float32), axis_deg=np.full(n, 85.0, np.float32),
                x_shift_a=np.zeros(n, np.float32), y_shift_a=np.zeros(n, np.float32),
                defocus_u=np.full(n, 31000.0, np.float32), defocus_v=np.full(n, 29000.0, np.float32),
                defocus_angle=ang, pre_exposure=np.arange(n, dtype=np.float32) * 3.0)
    base = dict(name="tomo_1", ctf=True, shape=[1024, 1024], mic_apix=2.0, apix=2.0, axis_deg=85.0)
    imp = P.new_job("TomoImport", {}, [], "imp")
    TiltSeriesSet([dict(base, ctf=False)], {k: v for k, v in cols.items() if not k.startswith("defocus")}).save(imp)
    P.set_status(imp, "finished", {})
    mc = P.new_job("TomoMotionCtf", dict(tilts=imp.id, ctf="fit"), [P.job(imp.id)], "mc")
    TiltSeriesSet([dict(base)], cols).save(mc)
    P.set_status(mc, "finished", {})
    rec = P.new_job("TomoReconstruct", dict(tilts=mc.id, ctf_angle_read=1), [P.job(mc.id)], "rec")
    ts = TiltSeriesSet([dict(base, tomogram=dict(path=path, apix=APIX, shape=list(truth["shape"]), z_offset_a=0.0))],
                       cols)
    ts.save(rec)
    P.set_status(rec, "finished", {})
    pk = P.new_job("TomoPick", dict(tomograms=rec.id, ctf_angle_read=1), [P.job(rec.id)], "pick")
    c = picks_table("tomo_1", truth["X"], np.ones(len(truth["X"])), part=euler(truth["M"]))
    P.table(pk, "picks").write(c, np.zeros(len(truth["X"]), np.int32))
    ts.save(pk)
    P.set_status(pk, "finished", {})
    return P.job(pk.id), ang, strip_fitted(tilt, 2048.0, 1200.0)


def test_crop_and_subtomo_refine_read_old_angles_in_the_image_frame(tmp_path):
    """TomoCropSubvolumes copies the picks' tilt series for SubtomoRefine's 3D CTF; a crop made now turns an
    older TomoMotionCtf's strip-fitted astigmatism angles into the image frame before it saves them (and says so), and
    SubtomoRefine turns them when it reads a crop made before."""
    from celeris import sta3d_job
    from celeris.tomo_io import TiltSeriesSet
    truth = make_project(str(tmp_path / "dyn"), n=8, shape=(80, 120, 136))
    P = Project(str(tmp_path / "prj"))
    pk, ang, strip = _series_with_old_ctf(P, truth, str(tmp_path / "dyn" / "tomo_1.mrc"))
    assert strip.any() and not strip.all()
    want = np.where(strip, (ang + 85.0) % 180.0, ang)
    j, out, log = _crop(P, pk, box_px=32)
    assert np.allclose(TiltSeriesSet.load(P, j).tilts["defocus_angle"], want, atol=1e-3)
    assert out["ctf_angles_turned"]["tilts"] == int(strip.sum()) and "turned into the image frame" in log
    # a crop made before (it copied the angles as stored): SubtomoRefine made now turns them when it reads them
    old = tomojobs.new_job(P, "TomoCropSubvolumes", dict(picks=pk.id), dict(box_px=32))
    P.update_params(P.job(old.id), ctf_angle_read=1)
    tomojobs.tomo_registry()["TomoCropSubvolumes"].run(P, old, log=lambda m: None)
    assert np.allclose(TiltSeriesSet.load(P, old).tilts["defocus_angle"], ang)
    sr = P.new_job("SubtomoRefine", dict(subvolumes=old.id), [P.job(old.id)])
    assert sr.params["ctf_angle_read"] == 2
    ts, idx, angles = sta3d_job._tilt_series(P, svj.load(P, old), reader=sr)
    assert np.allclose(ts.tilts["defocus_angle"], want, atol=1e-3) and angles["tilts"] == int(strip.sum())
    ts1, _, a1 = sta3d_job._tilt_series(P, svj.load(P, old))                  # (no reader: as stored)
    assert np.allclose(ts1.tilts["defocus_angle"], ang) and a1 is None

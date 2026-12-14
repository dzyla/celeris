# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The tomography pages' data (tomoview.py, tomoview_api.py) on a simulated tilt series with balls at known places
(CPU-capable): tilt previews and CTF fits cached in the data folder, the tomogram's 8-bit view volume (binned, cached,
slices of every orientation the right way round), the 3D payload's header, picks placed on the tomogram's voxels
(the overlay's arithmetic), the score histogram and a threshold as a new pick job, through the HTTP endpoints."""
import io
import json
import os
import struct

import mrcfile
import numpy as np
import pytest
from PIL import Image

from celeris import tomojobs
from celeris import tomoview as tv
from celeris.project import Project
from celeris.tomo_io import tilt_matrices
from celeris.tomo_reconstruct import project_volume

from test_tomo_pick_extract import APIX, PSI, TILTS, ball, write_relion_series


@pytest.fixture(scope="module")
def tomo_project(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tomoview")
    rng = np.random.default_rng(3)
    shape = (40, 112, 128)
    vol = np.zeros(shape, np.float32)
    balls = []
    while len(balls) < 6:
        c = np.array([rng.uniform(16, 112), rng.uniform(16, 96), rng.uniform(14, 26)])
        if all(np.linalg.norm(c[:2] - b[:2]) > 16 for b in balls):
            balls.append(c)
            ball(vol, c, 3.0, 1.0)
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    shifts = rng.normal(0, 15, (len(TILTS), 2))
    ims = -project_volume(vol, APIX, A, shifts, (144, 160))
    ims += rng.normal(0, 0.2 * ims.std(), ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp / "rel"), "TS_v", ims, TILTS, shifts, 25000.0, APIX, (128, 112, 40))
    P = Project(str(tmp / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=400.0, halves=False,
                                                                         size_a=(1280.0, 1120.0)))
    reg["TomoReconstruct"].run(P, j2)
    j3 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=60.0, ctf=False))
    reg["TomoPick"].run(P, j3)
    return P, j1, j2, j3, np.array(balls)


def png_shape(b):
    return np.asarray(Image.open(io.BytesIO(b))).shape


def test_tilt_previews_ctf_and_overview(tomo_project):
    P, j1, j2, j3, _ = tomo_project
    o = tv.overview(P, j1)
    assert o["series"][0]["name"] == "TS_v" and o["series"][0]["micrographs"] and o["exclude_ok"]
    assert "defocus" in o["columns"] and o["series"][0]["tomogram"] is not None       # (the project's reconstruction)
    t = tv.tilts(P, j1, 0)
    assert len(t["rows"]) == len(TILTS) and t["shape"] == [144, 160]
    assert np.allclose(t["columns"]["defocus"], 25000.0, atol=1)
    row = t["rows"][3]
    b = tv.tilt_png(P, j1, 0, row)
    assert png_shape(b) == (144, 160)
    cache = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(P.root, "data")) for f in fs if f.endswith(".png")]
    assert cache and all("TiltPreview" in c for c in cache)
    m0 = os.path.getmtime(cache[0])
    assert tv.tilt_png(P, j1, 0, row) == b and os.path.getmtime(cache[0]) == m0    # read from the cache
    c = tv.tilt_ctf(P, j1, 0, row)
    json.dumps(c)                                    # made now (not from the cache): JSON-ready as the endpoint sends it
    assert len(c["res_a"]) == len(c["measured"]) == len(c["fit"]) and c["ctf"]["defocus_u"] == pytest.approx(25150, abs=1)
    assert png_shape(tv.tilt_ps_png(P, j1, 0, row))[:2] == (512, 512)
    # aligned: turned to put the tilt axis (PSI) vertical and the shifts taken out, so that neighbouring tilts agree
    order = np.argsort(t["columns"]["tilt_deg"])
    r0, r1 = t["rows"][order[len(order) // 2]], t["rows"][order[len(order) // 2 + 1]]
    al = [np.asarray(Image.open(io.BytesIO(tv.tilt_png(P, j1, 0, r, aligned=True))), float) for r in (r0, r1)]
    raw = [np.asarray(Image.open(io.BytesIO(tv.tilt_png(P, j1, 0, r))), float) for r in (r0, r1)]
    assert al[0].shape[0] > al[0].shape[1]                                   # PSI ~ 85 deg: the long side vertical
    cc = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
    assert cc(*al) > cc(*raw) + 0.1, (cc(*al), cc(*raw))
    # a job with the tilt series (the reconstruction) shows them too; the pick job: its picks counted
    o3 = tv.overview(P, j3)
    assert o3["pick_kind"] == "picks" and o3["series"][0]["picks"][0] > 0


def test_view_volume_slices_and_payload(tomo_project, monkeypatch):
    P, _, j2, _, _ = tomo_project
    info = tv.tomo_info(P, j2, 0)
    path = P.abs(info["path"])
    with mrcfile.open(path, permissive=True) as m:
        full = np.asarray(m.data, np.float32)
    nz, ny, nx = full.shape
    assert info["file_shape"] == [nz, ny, nx] and info["bin"] == 1
    v, head = tv.view_volume(P, info["path"])
    assert v.dtype == np.uint8 and v.shape == full.shape
    ref = np.clip(full, head["lo"], head["hi"])                  # (quantised between its 0.1 and 99.9 percentiles)
    assert np.corrcoef(v.ravel().astype(float), ref.ravel())[0, 1] > 0.999
    # binned: x, y <= VIEW_XY, the block means of the float tomogram; a cache of its own
    monkeypatch.setattr(tv, "VIEW_XY", 64)
    path2 = os.path.join(os.path.dirname(path), "copy_TS_v.mrc")
    with mrcfile.new(path2, overwrite=True) as m:
        m.set_data(full)
        m.voxel_size = APIX
    v2, h2 = tv.view_volume(P, path2)
    assert h2["bin"] == 2 and list(v2.shape) == [nz // 2, ny // 2, nx // 2] and h2["apix"] == pytest.approx(2 * APIX)
    blk = full[:nz // 2 * 2, :ny // 2 * 2, :nx // 2 * 2].reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).mean((1, 3, 5))
    assert np.corrcoef(v2.ravel().astype(float), np.clip(blk, h2["lo"], h2["hi"]).ravel())[0, 1] > 0.999
    assert os.path.exists(tv._tomo_cache(P, path2) + ".u8.npy")
    # slices: z planes (y rows, x columns), y planes (z rows, x columns), x planes (y rows, z columns)
    assert png_shape(tv.slice_png(P, info["path"], "z", nz // 2, 3)) == (ny, nx)
    assert png_shape(tv.slice_png(P, info["path"], "y", ny // 2, 1)) == (nz, nx)
    assert png_shape(tv.slice_png(P, info["path"], "x", nx // 2, 1)) == (ny, nz)
    a = np.asarray(Image.open(io.BytesIO(tv.slice_png(P, info["path"], "x", 40, 1))), float)
    assert np.corrcoef(a.ravel(), full[:, :, 40].T.ravel())[0, 1] > 0.98
    # the 3D payload: volume.js's header, inverted (dense = bright)
    pay = tv.payload3d(P, info["path"], 64)
    n = struct.unpack("<I", pay[:4])[0]
    hd = json.loads(pay[4:4 + n])
    data = np.frombuffer(pay[4 + n:], np.uint8).reshape(hd["shape"])
    assert max(hd["shape"]) <= 64 and hd["crop_size"] == [s * (nx // hd["shape"][2]) for s in hd["shape"]]
    assert hd["min"] < hd["level"] < hd["max"]
    assert data.size == np.prod(hd["shape"])


def test_view_volume_made_by_the_reconstruction_and_per_file(tomo_project, monkeypatch):
    """TomoReconstruct leaves the page's view volume made from the tomogram in memory (write_view), the same as one
    made from the file (the dashboard read the file back at the first view: 4-11 s for 148 MB on an NFS share); making one
    tomogram's view never waits for another's (one lock per file: the preview worker making a job's five made the
    page's request for one wait behind all of them)."""
    import threading
    import time
    P, _, j2, _, _ = tomo_project
    info = tv.tomo_info(P, j2, 0)
    path = P.abs(info["path"])
    base = tv._tomo_cache(P, path)
    assert os.path.exists(base + ".u8.npy")
    with open(base + ".u8.json", encoding="utf-8") as f:
        made = json.load(f)
    assert os.path.getmtime(base + ".u8.npy") >= os.path.getmtime(path)
    v_job = np.load(base + ".u8.npy").astype(int)
    os.remove(base + ".u8.npy")
    v_file, h_file = tv.view_volume(P, info["path"])
    assert v_file.shape == v_job.shape and made["bin"] == h_file["bin"] and made["file_shape"] == h_file["file_shape"]
    assert np.abs(v_file.astype(int) - v_job).max() <= 1        # (the file may hold float16)
    assert made["lo"] == pytest.approx(h_file["lo"], rel=1e-2, abs=1e-3)
    del v_file                                                   # (Windows removes no file that is mapped)
    # a slow view of one file does not hold up another's
    other = os.path.join(os.path.dirname(path), "slow_TS_v.mrc")
    with mrcfile.open(path, permissive=True) as m, mrcfile.new(other, overwrite=True) as o:
        o.set_data(np.asarray(m.data, np.float32))
        o.voxel_size = APIX
    os.remove(base + ".u8.npy")
    orig, started, release = tv._make_view, threading.Event(), threading.Event()

    def slow(v, apix, npy, p, t0):
        if p == other:
            started.set()
            release.wait(30)
        return orig(v, apix, npy, p, t0)
    monkeypatch.setattr(tv, "_make_view", slow)
    th = threading.Thread(target=tv.view_volume, args=(P, other))
    th.start()
    assert started.wait(30)
    t0 = time.perf_counter()
    tv.view_volume(P, info["path"])                 # (rebuilt from the file while the other one is held)
    assert time.perf_counter() - t0 < 10
    release.set()
    th.join(30)
    assert os.path.exists(tv._tomo_cache(P, other) + ".u8.npy")


def test_picks_land_on_the_balls(tomo_project):
    """The overlay's arithmetic: a pick's voxel = (position - origin_a) / apix, origin_a from the tomogram's header."""
    P, _, j2, j3, balls = tomo_project
    info = tv.tomo_info(P, j3, 0)
    pk = tv.picks(P, j3, 0)
    assert pk["n"] > 0 and pk["diameter_a"] == 60.0 and pk["threshold"] is not None
    X = np.asarray(pk["xyz"], float)[np.asarray(pk["keep"], bool)]
    vox = (X - np.asarray(info["origin_a"])) / info["apix_file"]
    # the balls are in the phantom's voxels (x, y, z); the tomogram (128 x 112 x 40) is centred like it
    d = np.linalg.norm(balls[:, None] - vox[None], axis=-1).min(1)
    assert (d < 1.6).all(), d
    v, _ = tv.view_volume(P, info["path"])
    for b in balls:                                  # dense = dark in the tomogram: the balls' voxels are dark
        z, y, x = (int(round(b[2])), int(round(b[1])), int(round(b[0])))
        assert v[z, y, x] < np.median(v)
    h = tv.histogram(P, j3, 0)
    assert sum(h["kept"]) + sum(h["other"]) == pk["n"] and sum(h["kept"]) == int(np.sum(pk["keep"]))


def test_endpoints(tomo_project):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.tomoview_api import router
    P, j1, j2, j3, balls = tomo_project
    app = FastAPI()
    app.include_router(router(lambda: P))
    c = TestClient(app)
    assert c.get("/api/project/tomo/overview", params=dict(job=j3.name)).json()["picks"]
    t = c.get("/api/project/tomo/tilts", params=dict(job=j1.name, ts=0)).json()
    r = c.get("/api/project/tomo/tilt.png", params=dict(job=j1.name, ts=0, row=t["rows"][0]))
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert c.get("/api/project/tomo/tomogram", params=dict(job=j2.name, ts=0)).json()["shape"] == [40, 112, 128]
    r = c.get("/api/project/tomo/slice.png", params=dict(job=j3.name, ts=0, axis="y", index=50, thick=5))
    assert r.status_code == 200 and png_shape(r.content) == (40, 128)
    assert c.get("/api/project/tomo/slice.png", params=dict(job=j3.name, ts=0, axis="q")).status_code == 400
    assert c.get("/api/project/tomo/slice.png", params=dict(job=j1.name, ts=0, axis="z")).status_code in (200, 404)
    assert c.get("/api/project/tomo/volume", params=dict(job=j2.name, ts=0, size=64)).status_code == 200
    pk = c.get("/api/project/tomo/picks", params=dict(job=j3.name, ts=0)).json()
    sc = np.sort(np.asarray(pk["score"], float))
    th = float(sc[-len(balls)]) - 5e-5               # (the endpoint rounds scores to 4 decimals)
    r = c.post("/api/project/tomo/rethreshold", json=dict(job=j3.name, threshold=th)).json()
    assert r["picks"] == len(balls)
    assert P.job(r["job"]).type == "TomoPick" and P.job(r["job"]).params["rethreshold_of"] == j3.id
    assert c.post("/api/project/tomo/rethreshold", json=dict(job=j2.name, threshold=1)).status_code == 400


def test_removal_of_tilts(tomo_project):
    """Tilts to remove: series imported aligned (a RELION star) are left out by importing them again; the page's
    numbers say which tilts are left out and why, which can be ticked, and what the checks suggest."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.tomoview_api import router
    P, j1, j2, j3, _ = tomo_project
    app = FastAPI()
    app.include_router(router(lambda: P))
    c = TestClient(app)
    o = c.get("/api/project/tomo/overview", params=dict(job=j2.name)).json()
    R = o["removal"]
    assert o["exclude_ok"] and R["type"] == "TomoImport" and R["job"] == j1.name and R["exclude"] == []
    assert R["params"]["star"] == j1.params["star"] and "exclude" not in R["params"]
    t = c.get("/api/project/tomo/tilts", params=dict(job=j2.name, ts=0)).json()
    assert all(t["removable"]) and not any(t["left_out"])
    ch = c.get("/api/project/tomo/tiltchecks", params=dict(job=j1.name, ts=0)).json()
    assert ch["checked"] == len(TILTS) and len(ch["suggest"]) == len(TILTS) and not any(ch["suggest"])
    assert c.get("/api/project/tomo/tiltchecks", params=dict(job=j1.name, ts=5)).status_code == 400
    # the page's Remove: the import made again with two tilts left out, one of them as a bare ZValue. R["params"] holds
    # the job's settings and its inputs (TomoImport's optional tilts: None here), split by the New job form as here
    z = t["z_value"]
    names = {i.name for i in tomojobs.tomo_registry()["TomoImport"].inputs}
    assert "tilts" in R["params"] and R["params"]["tilts"] is None
    given = {k: v for k, v in R["params"].items() if k in names and v not in (None, "", 0)}
    settings = {k: v for k, v in R["params"].items() if k not in names}
    imp = tomojobs.new_job(P, "TomoImport", given, dict(settings, exclude=[f"TS_v:{z[2]}", str(z[7])]))
    o2 = c.get("/api/project/tomo/overview", params=dict(job=imp.name)).json()
    assert o2["series"][0]["enabled"] == len(TILTS) - 2
    assert sorted(o2["removal"]["exclude"]) == sorted([f"TS_v:{z[2]}", f"TS_v:{z[7]}"])
    t2 = c.get("/api/project/tomo/tilts", params=dict(job=imp.name, ts=0)).json()
    gone = [k for k, w in enumerate(t2["left_out"]) if w]
    assert gone == [2, 7] and all(t2["left_out"][k] == f"removed in {imp.name}" for k in gone)
    assert all(t2["removable"])                               # (removed here: they can be brought back)
    rec = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=imp.id), dict(apix=APIX, thickness_a=400.0, halves=False,
                                                                         size_a=(1280.0, 1120.0)))
    reg = tomojobs.tomo_registry()
    reg["TomoReconstruct"].run(P, rec)
    t3 = tv.tilts(P, rec, 0)
    assert [k for k, w in enumerate(t3["left_out"]) if w] == [2, 7]
    assert tv.removal_target(P, rec)["job"] == imp.name



def test_removal_of_an_older_import_keeps_its_settings(tomo_project):
    """Import again without some tilts = the import as it was made: an older job's settings are migrated, not
    defaulted (a version-2 import with Warp grids "image" was fitted on 3 x 3 nodes, the version-3 default is auto =
    M's 6 x 4; a version-1 one kept the series' own pre-exposures)."""
    P, j1, *_ = tomo_project
    old = tomojobs.new_job(P, "TomoImport", {}, dict(star=j1.params["star"]))
    for k in ("alignment_grid_nodes", "alignment_dose"):
        old.params.pop(k, None)
    P.update_params(old, settings_version=1, alignment_grids="image")
    R = tv.removal_target(P, old)
    assert R["type"] == "TomoImport" and R["job"] == old.name
    assert R["params"]["alignment_grid_nodes"] == "3x3" and R["params"]["alignment_dose"] == "keep"
    assert R["params"]["alignment_grids"] == "image" and "settings_version" not in R["params"]

def test_slice_spectra_and_wedge(tomo_project):
    """The tomogram view's Spectrum mode: a slice's 2D spectrum, padded square; the used tilts' traces in the y plane's
    spectrum at their tilt angles (the x plane's collapse onto one line: the tilt axis is y), the range in tomo_info."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.tomoview_api import router
    P, j1, j2, j3, _ = tomo_project
    c = TestClient((lambda a: (a.include_router(router(lambda: P)), a)[1])(FastAPI()))
    r = c.get("/api/project/tomo/slicespec.png", params=dict(job=j2.name, ts=0, axis="y", index=50, thick=3))
    assert r.status_code == 200 and png_shape(r.content) == (128, 128)          # (y plane 40 x 128 -> 128 x 128)
    assert c.get("/api/project/tomo/slicespec.png", params=dict(job=j2.name, ts=0, axis="q")).status_code == 400
    w = c.get("/api/project/tomo/tomogram", params=dict(job=j2.name, ts=0)).json()["wedge"]
    t = np.asarray(TILTS, float)
    assert w["n"] == len(t) and w["tilt_min"] == pytest.approx(t.min()) and w["tilt_max"] == pytest.approx(t.max())
    assert w["wedge_deg"] == pytest.approx(180 - np.ptp(t))
    assert np.allclose(np.sort(np.abs(w["xz"])), np.sort(np.abs(t)), atol=0.01)   # y_tilt: kz / kx = -tan(tilt)
    yz = np.asarray(w["yz"]) % 180
    assert np.ptp(yz) < 1e-3 or np.ptp((yz + 90) % 180) < 1e-3                   # one line (the tilt axis's)

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Membrane segmentation (membranes.py, MembraneSegment) on a simulated tomogram (CPU-capable): a dark spherical shell
and a dark tilted plane in noise with a missing wedge are found as two membranes, a dense ball is not; the closed-form
eigen-analysis against torch's; surface nets give a closed, outward-wound mesh of the right area; the job writes labels
on the tomogram's grid, meshes and a table, and a new threshold re-labels from the stored response without computing
it again; the page's endpoints answer."""
import io
import os

import mrcfile
import numpy as np
import pytest
import torch
from PIL import Image

from celeris import membranes as mb
from celeris import tomojobs
from celeris.project import Project

from test_tomo_pick_extract import APIX, PSI, TILTS, write_relion_series

CPU = torch.device("cpu")


def phantom(shape=(64, 112, 112), apix=10.0, seed=0):
    """Dark shell (radius 280 A), dark tilted plane, dark ball (radius 120 A), sheets ~45 A thick; a +-60 deg missing
    wedge about y; noise. Returns the volume and boolean masks: the middle of the shell's sides and of the plane,
    the ball."""
    rng = np.random.default_rng(seed)
    z, y, x = np.meshgrid(*[(np.arange(n) - n // 2) * apix for n in shape], indexing="ij")
    v = np.zeros(shape, np.float32)
    r = np.sqrt((x + 250) ** 2 + y ** 2 + z ** 2)
    v -= np.exp(-((r - 280) ** 2) / (2 * 15 ** 2))
    d = (0.3 * x + 0.95 * y) / np.hypot(0.3, 0.95) - 330
    v -= np.exp(-(d ** 2) / (2 * 15 ** 2))
    rb = np.sqrt((x - 280) ** 2 + (y + 150) ** 2 + z ** 2)
    v -= 1.0 / (1 + np.exp((rb - 120) / 8))
    F = np.fft.fftn(v)
    kz, ky, kx = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")
    F[np.degrees(np.arctan2(np.abs(kz), np.abs(kx) + 1e-12)) > 60] = 0
    v = np.real(np.fft.ifftn(F)).astype(np.float32) + 0.35 * rng.standard_normal(shape).astype(np.float32)
    side = np.abs(z) < 0.5 * np.maximum(r, 1)           # the shell's sides (normals out of the missing wedge)
    return v, dict(shell=(np.abs(r - 280) < 10) & side, plane=np.abs(d) < 10, ball=rb < 160)


def test_eigen_closed_form_matches_torch():
    g = torch.Generator().manual_seed(1)
    M = torch.randn(500, 3, 3, generator=g, dtype=torch.float64)
    M = M + M.transpose(1, 2)
    a, b, c, d, e, f = M[:, 0, 0], M[:, 1, 1], M[:, 2, 2], M[:, 0, 1], M[:, 0, 2], M[:, 1, 2]
    l1, l2, l3, v = mb.eig_sym3(a, b, c, d, e, f)
    w, U = torch.linalg.eigh(M)
    assert torch.allclose(torch.stack([l3, l2, l1], 1), w, atol=1e-8)
    vec = torch.stack(v, 1)
    assert torch.allclose((vec * U[:, :, 0]).sum(1).abs(), torch.ones(500, dtype=torch.float64), atol=1e-6)


def test_surface_nets_sphere():
    n = 40
    z, y, x = np.meshgrid(*[np.arange(n) - n / 2 + 0.5] * 3, indexing="ij")
    f = (12.0 - np.sqrt(x * x + y * y + z * z)).astype(np.float32)        # inside > 0
    V, T = mb.surface_nets(f, 0.0)
    assert abs(mb.mesh_area(V, T) / (4 * np.pi * 144) - 1) < 0.05
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    vol = np.einsum("ij,ij->i", a - V.mean(0), np.cross(b - a, c - a)).sum() / 6
    assert abs(vol / (4 / 3 * np.pi * 12 ** 3) - 1) < 0.05            # positive: wound outwards
    e = np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], 1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    assert (cnt == 2).all()                                               # closed: every edge in two triangles


def test_shell_and_plane_found_ball_not():
    v, band = phantom()
    p = mb.ResponseParams()
    R = mb.sheet_response(v, 10.0, p, dev=CPU)
    thr = mb.null_threshold(v, 10.0, p, dev=CPU)
    lab, rows, meshes = mb.segment(R, 10.0, thr, 0.5 * thr, 500.0, margin=mb.border_margin(R.shape, 10.0, p))
    assert len(rows) == 2 and set(meshes) == {1, 2}
    ids = {}
    for name in ("shell", "plane"):
        k, c = np.unique(lab[band[name]], return_counts=True)
        top = k[np.argmax(np.where(k > 0, c, 0))]
        ids[name] = int(top)
        assert top > 0 and (lab[band[name]] == top).mean() > 0.6, name
    assert ids["shell"] != ids["plane"]
    assert (lab[band["ball"]] > 0).mean() < 0.01                          # a dense ball is no membrane
    shell = next(r for r in rows if r["membrane"] == ids["shell"])
    assert 0.6 < shell["area_nm2"] / (4 * np.pi * 28 ** 2) < 1.1          # the caps are in the wedge
    assert shell["normal_z_share"] < 0.2


@pytest.fixture(scope="module")
def mem_project(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("membranes")
    rng = np.random.default_rng(3)
    A_ = np.zeros(len(TILTS))
    from celeris.tomo_io import tilt_matrices
    from celeris.tomo_reconstruct import project_volume
    A = tilt_matrices(A_, TILTS, np.full(len(TILTS), PSI))
    vol = np.zeros((40, 112, 128), np.float32)
    ims = -project_volume(vol, APIX, A, np.zeros((len(TILTS), 2)), (144, 160))
    ims += rng.normal(0, 1, ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp / "rel"), "TS_m", ims, TILTS, np.zeros((len(TILTS), 2)), 25000.0, APIX,
                               (128, 112, 40))
    P = Project(str(tmp / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=400.0, halves=False,
                                                                         size_a=(1280.0, 1120.0)))
    reg["TomoReconstruct"].run(P, j2)
    from celeris.tomo_io import TiltSeriesSet
    path = P.abs(TiltSeriesSet.load(P, j2).series[0]["tomogram"]["path"])
    v, band = phantom()
    with mrcfile.new(path, overwrite=True) as m:                          # the simulated membranes as its tomogram
        m.set_data(v.astype(np.float16))
        m.voxel_size = 10.0
        m.header.origin.x, m.header.origin.y, m.header.origin.z = 5.0, -3.0, 2.0
    j3 = tomojobs.new_job(P, "MembraneSegment", dict(tomograms=j2.id), dict(min_area_nm2=500.0))
    reg["MembraneSegment"].run(P, j3)
    return P, j2, P.job(j3.id), band


def test_job_outputs_and_threshold_edit(mem_project):
    P, j2, j3, band = mem_project
    s = P.summary_of(j3)
    assert s["membranes"] == 2 and s["tomograms"] == 1 and s["series"][0]["auto_threshold"] > 0
    lab_p = os.path.join(j3.data_path, "Membranes", "TS_m_labels.mrc")
    resp_p = os.path.join(j3.data_path, "Membranes", "TS_m_response.mrc")
    with mrcfile.open(lab_p, permissive=True) as m:
        lab = np.asarray(m.data)
        assert lab.shape == (64, 112, 112) and float(m.voxel_size.x) == pytest.approx(10.0)
        assert (float(m.header.origin.x), float(m.header.origin.y), float(m.header.origin.z)) == (5.0, -3.0, 2.0)
    assert set(np.unique(lab)) == {0, 1, 2}
    meshes = sorted(os.listdir(os.path.join(j3.path, "meshes")))
    assert meshes == ["TS_m_m001.obj", "TS_m_m002.obj"]
    with open(os.path.join(j3.path, "meshes", meshes[0]), encoding="utf-8") as f:
        v = np.array([[float(x) for x in ln.split()[1:]] for ln in f if ln.startswith("v ")])
    # mesh in A of the map's frame: voxel i at origin + i apix
    zz, yy, xx = np.nonzero(lab == 1)
    assert np.allclose(v.mean(0), [5.0 + 10 * xx.mean(), -3.0 + 10 * yy.mean(), 2.0 + 10 * zz.mean()], atol=40)
    assert os.path.exists(j3.find("membranes.csv"))
    # a higher threshold: the stored response, not computed again
    m0 = os.path.getmtime(resp_p)
    auto = s["series"][0]["auto_threshold"]
    s2 = mb.set_threshold(P, j3, 50 * auto)
    assert s2["membranes"] == 0 and os.path.getmtime(resp_p) == m0
    j3 = P.job(j3.id)
    assert j3.params["thresholds"] == {"TS_m": 50 * auto} and j3.params["membranes_rev"] == 2
    s3 = mb.set_threshold(P, j3, None)                                    # back to automatic
    assert s3["membranes"] == 2 and P.job(j3.id).params["thresholds"] == {}


def test_page_data(mem_project):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.tomoview_api import router
    P, j2, j3, band = mem_project
    app = FastAPI()
    app.include_router(router(lambda: P))
    c = TestClient(app)
    ov = c.get("/api/project/tomo/overview", params=dict(job=j3.name)).json()
    assert ov["membranes"] is True and ov["series"][0]["tomogram"]
    info = c.get("/api/project/tomo/membranes", params=dict(job=j3.name, ts=0)).json()
    assert info["series"] == "TS_m" and len(info["membranes"]) == 2
    r = c.get("/api/project/tomo/membranes.png", params=dict(job=j3.name, ts=0, axis="z", index=32, rev=info["rev"]))
    im = np.asarray(Image.open(io.BytesIO(r.content)))
    sl = c.get("/api/project/tomo/slice.png", params=dict(job=j3.name, ts=0, axis="z", index=32))
    assert im.shape == np.asarray(Image.open(io.BytesIO(sl.content))).shape[:2] + (4,)
    assert (im[..., 3] > 0).sum() > 100
    pts = c.get("/api/project/tomo/membranes3d", params=dict(job=j3.name, ts=0)).json()
    assert pts["n"] > 1000 and set(pts["lab"]) == {1, 2}
    r = c.post("/api/project/tomo/membranes/threshold", json=dict(job=j3.name, ts=0, threshold=0))
    assert r.status_code == 200 and r.json()["membranes"] == 2


def test_gold_test_of_a_denoised_tomogram_keeps_its_membranes():
    """A Denoise job's tomogram is in units of one raw half's noise with little noise left, so its robust sd is the
    structure's spread: the gold-bead test (gold_sd x that sd) took the membranes for beads and none were found. With
    the known noise level (noise_sd, as the job passes for a Denoise input) the membranes are found and a bead is
    still left out."""
    v, band = phantom()
    shape = v.shape
    clean = v - 0.35 * np.random.default_rng(0).standard_normal(shape).astype(np.float32)   # (phantom's noise)
    den = clean / (0.35 * np.sqrt(2)) + 0.1 * np.random.default_rng(1).standard_normal(shape).astype(np.float32)
    z, y, x = np.meshgrid(*[(np.arange(n) - n // 2) * 10.0 for n in shape], indexing="ij")
    bead = np.sqrt((x - 300) ** 2 + (y - 380) ** 2 + z ** 2) < 40                          # a gold bead: 40 units
    den[bead] -= 40.0
    p = mb.ResponseParams()
    thr = mb.null_threshold(den, 10.0, p, dev=CPU)
    found = {}
    for unit in (None, mb.GOLD_UNIT_DENOISED):
        R = mb.sheet_response(den, 10.0, p, dev=CPU, noise_sd=unit)
        lab, rows, _ = mb.segment(R, 10.0, thr, 0.5 * thr, 500.0, margin=mb.border_margin(R.shape, 10.0, p))
        found[unit] = (len(rows), (lab[band["shell"]] > 0).mean(), (lab[band["plane"]] > 0).mean(), lab[bead].max())
    assert found[None][0] == 0                                     # (the robust sd alone: membranes masked as gold)
    n, shell, plane, at_bead = found[mb.GOLD_UNIT_DENOISED]
    assert n == 2 and shell > 0.6 and plane > 0.6 and at_bead == 0


def test_a_denoise_input_carries_its_noise_unit(mem_project):
    """The tomograms of a Denoise input come with noise_sd (the job's gold test is in raw-noise units); a
    TomoReconstruct input's do not (its robust sd is the noise: unchanged)."""
    P, j2, j3, band = mem_project
    assert all(t["noise_sd"] is None for t in mb.input_tomograms(P, j3))
    dj = P.new_job("Denoise", dict(tomograms=j2.id), [P.job(j2.id)], "tomos")
    v, _ = phantom()
    P.write_mrc(os.path.join(P.job(dj.id).data_path, "Tomograms", "TS_m.mrc"), v, 10.0)
    mj = P.new_job("MembraneSegment", dict(tomograms=dj.id), [P.job(dj.id)], "den")
    t, = mb.input_tomograms(P, mj)
    assert t["noise_sd"] == mb.GOLD_UNIT_DENOISED and t["path"].startswith(P.job(dj.id).data_path)


def test_response_in_blocks_sized_from_free_memory(monkeypatch):
    """With little memory the response is made in blocks cut in y and x too (the smallest slab, 8 planes + its
    halos, could not fit a small GPU), no block over the budget, the response as in one piece (to the voxels whose
    thinning flips, as with z slabs of another size); with room enough one block, the whole volume, as before."""
    from celeris import engine
    v, _ = phantom()
    p = mb.ResponseParams()                                       # (halos of 25 voxels, the voting padded by 12)
    R0 = mb.sheet_response(v, 10.0, p, dev=CPU)
    budget = 0.95 * 51 * (112 + 26) ** 2 * mb.BYTES_PER_VOXEL     # one plane + its halos does not fit
    monkeypatch.setattr(engine, "_host_available", lambda: 2 * budget)
    seen, hs = [], mb.hessian_sheet
    monkeypatch.setattr(mb, "hessian_sheet", lambda x, *a, **k: (seen.append(tuple(x.shape)), hs(x, *a, **k))[1])
    R1 = mb.sheet_response(v, 10.0, p, dev=CPU)
    assert len(seen) > 1 and all(y < v.shape[1] or x < v.shape[2] for _, y, x in seen)
    assert all(z * (y + 26) * (x + 26) * mb.BYTES_PER_VOXEL <= budget for z, y, x in seen)
    d = np.abs(R1 - R0)                    # (as z slabs of other sizes: a few voxels of the thinned ridges flip)
    assert (d > 1e-3 * R0.max()).mean() < 1e-4 and np.corrcoef(R0.ravel(), R1.ravel())[0, 1] > 0.99999
    zs, ys, xs = mb.response_blocks(v.shape, 25, 12, 1e12)
    assert (zs, ys, xs) == v.shape


def test_threshold_changes_one_at_a_time(mem_project, monkeypatch):
    """Two threshold changes at once (two tabs, the API beside the page): one after the other, none lost - if each read
    the table and wrote it back whole, both would write the same next revision."""
    import threading
    import time
    P, j2, j3, band = mem_project
    rev0 = int(P.job(j3.id).params.get("membranes_rev") or 1)
    auto = P.summary_of(j3)["series"][0]["auto_threshold"]
    real = mb._write_table

    def slow(*a, **k):
        time.sleep(0.4)
        return real(*a, **k)
    monkeypatch.setattr(mb, "_write_table", slow)
    errs = []

    def go(t):
        try:
            mb.set_threshold(P, j3.id, t)
        except Exception as e:                       # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=go, args=(f * auto,)) for f in (2.0, 3.0)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs
    j = P.job(j3.id)
    assert int(j.params["membranes_rev"]) == rev0 + 2
    mb.set_threshold(P, j3.id, None)


def test_zero_low_fraction_never_joins_the_background():
    """low_frac 0 made the hysteresis mask work >= 0, which joined one patch above the threshold to the
    zeroed border and every zero-response voxel: the whole tomogram one membrane. make refuses it; segment never joins
    zero response."""
    R = np.zeros((40, 80, 80), np.float32)
    R[18:22, 20:60, 20:60] = 5.0
    lab, rows, _ = mb.segment(R, 10.0, 1.0, 0.0, 1.0, margin=(7, 7, 7), with_meshes=False)
    assert 0 < (lab > 0).sum() < 0.1 * lab.size, (lab > 0).sum()
    with pytest.raises(ValueError, match="low_frac"):
        mb.check_settings(mb.MembraneSegmentSettings(low_frac=0.0))
    mb.check_settings(mb.MembraneSegmentSettings())


def test_an_edit_of_a_queued_job_is_checked_as_make(tmp_path):
    """An edit of a queued MembraneSegment (scheduler.change_settings) saved scales [] that make refuses,
    and the run then failed in max() on the empty list."""
    from celeris import scheduler
    P = Project(str(tmp_path / "prj"))
    src = P.new_job("TomoReconstruct", {}, [], "rec")
    P.set_status(src, "finished", {})
    from dataclasses import asdict
    j = P.new_job("MembraneSegment", dict(asdict(mb.MembraneSegmentSettings()), tomograms=src.id), [src], "seg")
    P.set_status(P.job(j.id), "queued", {})
    for bad in (dict(scales=[]), dict(low_frac=0.0)):
        with pytest.raises(ValueError, match="scales|low_frac"):
            scheduler.change_settings(P, j, bad)
        assert P.job(j.id).params["scales"] and P.job(j.id).params["low_frac"] == 0.5


def test_a_rethreshold_keeps_another_series_meshes(mem_project):
    """Series TS_m's clean-up matched TS_m_more_m001.obj by prefix and deleted another series' mesh."""
    P, j2, j3, band = mem_project
    other = os.path.join(j3.path, "meshes", "TS_m_more_m001.obj")
    with open(other, "w", encoding="utf-8") as f:
        f.write("v 0 0 0\n")
    mb.set_threshold(P, j3, 1e9)
    assert os.path.exists(other) and not os.path.exists(os.path.join(j3.path, "meshes", "TS_m_m001.obj"))


def test_a_series_name_beyond_ascii_writes_its_mesh(tmp_path):
    """The OBJ writer was ASCII, so a series named with an accented letter failed the default job."""
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    path = str(tmp_path / "s.obj")
    mb.write_obj(path, V, np.array([[0, 1, 2]]), "série1 membrane 1")
    assert "o série1 membrane 1" in open(path, encoding="utf-8").read()


def test_a_rethreshold_keeps_the_frame_the_labels_were_segmented_in(mem_project, monkeypatch):
    """A rethreshold whose input tomogram is no longer listed (an archived denoised copy) rebuilt the
    series record without its z offset, so the labels fell back to a consumer's own frame. The stored offset is kept."""
    import json
    P, j2, j3, band = mem_project
    z = mb.label_z_offset(P, j3, "TS_m")
    assert z is not None
    monkeypatch.setattr(mb, "input_tomograms", lambda *a, **k: [])
    mb.set_threshold(P, j3, None)
    d = json.load(open(P.job(j3.id).find("membranes.json"), encoding="utf-8"))
    assert [x.get("z_offset_a") for x in d["series"]] == [z]
    assert mb.label_z_offsets(P, j3, ["TS_m"]) == {"TS_m": z}

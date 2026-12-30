# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Place molecules (placemol.py): the pose convention against a synthetic tomogram made from known poses (the
placement check finds them, a transposed rotation or random rotations do not), the surfaces' levels of detail (same
enclosed volume, centred on the map's centre voxel), the exports (OBJ, glTF, RELION star, ChimeraX) and the job end to
end on the synthetic tilt series of test_tomoview (picks on balls, a ball map from a file): its copies sit on the balls,
its endpoints answer. CPU only."""
import json
import os
import struct

import numpy as np
import pytest

from celeris import jobs
from celeris import placemol as pm
from celeris.maputil import write_mrc
from celeris.tomo_pick import euler, matrices

from test_tomoview import tomo_project  # noqa: F401  (the fixture)


def asym_map(n=40, apix=4.0):
    """Three blobs of different sizes on three axes: no rotation maps it onto itself."""
    g = np.mgrid[:n, :n, :n].astype(np.float32) - n // 2           # z, y, x
    v = np.zeros((n, n, n), np.float32)
    for (z, y, x), s, a in (((0, 0, 13), 2.6, 1.0), ((0, 10, 0), 2.2, 0.8), ((7, 0, 0), 1.8, 0.6), ((0, 0, 0), 1.8, 0.5)):
        v += a * np.exp(-((g[0] - z) ** 2 + (g[1] - y) ** 2 + (g[2] - x) ** 2) / (2 * s * s))
    return v, apix


@pytest.fixture(scope="module")
def placed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("placemol")
    v, apix = asym_map()
    mp = str(tmp / "m.mrc")
    write_mrc(mp, v, apix)
    rng = np.random.default_rng(1)
    unit = dict(name="T", shape=[48, 96, 96], apix=8.0, origin_a=[-48 * 8.0, -48 * 8.0, -24 * 8.0])
    n = 12
    ext = np.array([96, 96, 48]) * 8.0
    xyz = np.asarray(unit["origin_a"])[None, :] + rng.uniform(0.2, 0.8, (n, 3)) * ext[None, :]
    M = matrices(np.c_[rng.uniform(-180, 180, n), rng.uniform(0, 180, n), rng.uniform(-180, 180, n)])
    t = dict(key="t1", map=mp)
    meshes = {"t1": dict(level=0.3, radius_a=75.0)}
    pm.paste_volume(None, unit, [t], {"t1": dict(xyz=xyz, M=M)}, meshes, str(tmp / "pasted.mrc"), str(tmp / "lab.mrc"))
    from celeris.maputil import read_mrc
    tomo, _ = read_mrc(str(tmp / "pasted.mrc"))
    lab, _ = read_mrc(str(tmp / "lab.mrc"))
    return dict(tmp=tmp, v=v, apix=apix, mp=mp, unit=unit, xyz=xyz, M=M, tomo=-tomo, lab=lab)


def test_poses_are_found_and_transposes_are_not(placed):
    """The tomogram is the map pasted at X + M r (dense dark, as tomograms are): the check's r at the poses is ~1, with
    M^T (the other convention) or random rotations it is not; the pasted labels are where the copies are."""
    p = placed
    vl = pm._lowpassed(p["v"], p["apix"], 8.0)
    r_true = pm.correlations(p["tomo"], p["unit"]["origin_a"], 8.0, vl, p["apix"], 70.0, p["xyz"], p["M"])
    r_t = pm.correlations(p["tomo"], p["unit"]["origin_a"], 8.0, vl, p["apix"], 70.0, p["xyz"], np.transpose(p["M"], (0, 2, 1)))
    r_rand = pm.correlations(p["tomo"], p["unit"]["origin_a"], 8.0, vl, p["apix"], 70.0, p["xyz"],
                             pm._rand_rot(len(p["xyz"]), np.random.default_rng(2)))
    assert np.nanmedian(r_true) > 0.95 and np.nanmin(r_true) > 0.8, r_true      # (a few copies overlap)
    assert np.nanmedian(r_t) < 0.75 and np.nanmedian(r_rand) < 0.75, (r_t, r_rand)
    assert np.nanmedian(r_true) - np.nanmedian(r_t) > 0.2
    # labels: at each copy's centre
    o, a = np.asarray(p["unit"]["origin_a"]), 8.0
    for X, M in zip(p["xyz"], p["M"]):
        i = np.round((X + M @ np.array([13 * 4.0, 0, 0]) - o) / a).astype(int)       # the big blob's centre
        assert p["lab"][i[2], i[1], i[0]] == 1


def test_surfaces_keep_their_volume_and_centre(placed):
    ms = pm.lod_meshes(placed["mp"], 0.3, grids=(32, 16))
    assert len(ms["lods"]) >= 2 and ms["level"] == 0.3
    vols = []
    for m in ms["lods"]:
        V, T = m["V"].astype(np.float64), m["T"]
        vols.append(abs(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum()) / 6)
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        c = V[T].mean(1) - V.mean(0)
        assert (np.einsum("ij,ij->i", n, c) > 0).mean() > 0.6           # wound outward
        assert np.allclose(np.linalg.norm(m["N"], axis=1), 1, atol=1e-3)
    assert max(vols) / min(vols) < 1.5, vols                # (surface nets round convex parts off on coarse grids)
    # the biggest blob (+x, 7 voxels) is on +x: the surface's x range reaches further on +x than -x
    V0 = ms["lods"][0]["V"]
    assert V0[:, 0].max() > -V0[:, 0].min() + 10
    b = pm.mesh_bytes(ms["lods"][0])
    n = struct.unpack("<I", b[:4])[0]
    head = json.loads(b[4:4 + n])
    assert head["nv"] == len(V0) and len(b) % 4 == 0


def test_exports_parse(placed):
    p, tmp = placed, placed["tmp"]
    ms = pm.lod_meshes(p["mp"], 0.3, grids=(32, 16))
    m = ms["lods"][0]
    pm.write_obj(str(tmp / "t.obj"), m, "t")
    obj = open(tmp / "t.obj", encoding="utf-8").read().splitlines()
    assert sum(x.startswith("v ") for x in obj) == len(m["V"]) and sum(x.startswith("f ") for x in obj) == len(m["T"])
    A = [np.eye(4) for _ in range(3)]
    for k, a in enumerate(A):
        a[:3, :3] = p["M"][k]
        a[:3, 3] = p["xyz"][k]
    pm.write_glb(str(tmp / "s.glb"), [dict(name="t", V=m["V"], N=m["N"], T=m["T"], color=(1, 0.5, 0))],
                 [(0, a, f"c{k}") for k, a in enumerate(A)])
    raw = open(tmp / "s.glb", "rb").read()
    magic, ver, total = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and ver == 2 and total == len(raw)
    jl = struct.unpack("<I", raw[12:16])[0]
    doc = json.loads(raw[20:20 + jl])
    assert len(doc["nodes"]) == 3 and all(n["mesh"] == 0 for n in doc["nodes"])
    got = np.array(doc["nodes"][1]["matrix"]).reshape(4, 4).T          # column-major
    assert np.allclose(got, A[1], atol=1e-6)
    d = dict(xyz=p["xyz"], M=p["M"], uid=np.arange(len(p["xyz"])), score=np.ones(len(p["xyz"])))
    pm.write_star(str(tmp / "p.star"), p["unit"], [(1, d, "m")])
    rows = [x.split() for x in open(tmp / "p.star", encoding="utf-8").read().splitlines() if x.startswith("T ")]
    assert len(rows) == len(p["xyz"])
    vox = np.array([[float(x) for x in r[1:4]] for r in rows])
    assert np.allclose(vox * 8.0 + np.asarray(p["unit"]["origin_a"]), p["xyz"], atol=0.05)      # (2 decimals of a voxel)
    ang = np.array([[float(x) for x in r[4:7]] for r in rows])
    assert np.allclose(matrices(ang), p["M"], atol=1e-3)
    # names with a space (a tomogram, a micrograph path, a type): one quoted value each, every row reads back
    from celeris import placespa
    from celeris.star import read_star
    unit = dict(p["unit"], name="TS 01 a", path="my data/mic 1.mrc")
    for mod, col, want in ((pm, "rlnTomoName", "TS 01 a"), (placespa, "rlnMicrographName", "my data/mic 1.mrc")):
        mod.write_star(str(tmp / "q.star"), unit, [(1, d, "my type")])
        tab = read_star(str(tmp / "q.star"))["particles"]
        assert len(tab) == len(p["xyz"]) and "malformed_rows" not in tab.attrs, mod.__name__
        assert set(tab[col]) == {want} and tab["rlnImageName"].tolist() == [f"my type/{k}" for k in range(len(tab))]
        assert np.allclose(matrices(tab[["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]].to_numpy(float)), p["M"], atol=1e-3)
    q = pm.quats(p["M"])
    assert np.allclose(np.linalg.norm(q, axis=1), 1) and (q[:, 0] >= 0).all()
    assert np.allclose(matrices(euler(p["M"])), p["M"], atol=1e-5)


def test_job_on_the_synthetic_tilt_series(tomo_project, tmp_path):  # noqa: F811
    P, j1, j2, j3, balls = tomo_project
    n = 24
    g = np.mgrid[:n, :n, :n].astype(np.float32) - n // 2
    ball = np.exp(-(g ** 2).sum(0) / (2 * 3.0 ** 2)).astype(np.float32)           # 3 voxels of 10 A
    mp = str(tmp_path / "ball.mrc")
    write_mrc(mp, ball, 10.0)
    j = jobs.new_job(P, "PlaceMolecules", {"particles": [j3.id]}, {"maps": [mp], "check": True})
    s = jobs.registry()["PlaceMolecules"].run(P, j)
    j = P.job(j.id)
    assert j.status == "finished" and s["copies"] > 0 and s["units"] == 1
    sc = pm.scene_of(P, j)
    u = sc["units"][0]
    ins = pm.instances_of(P, j, u["name"])["types"]["t1"]
    xyz = np.asarray(ins["xyz"]).reshape(-1, 3)
    # copies on the balls (the phantom's voxels x, y, z: the tomogram is centred like it, test_tomoview)
    vox = (xyz - np.asarray(u["origin_a"])[None, :]) / u["apix"]
    d = np.linalg.norm(vox[:, None, :] - balls[None, :, :], axis=2)
    assert (d.min(0) < 1.6).all(), d.min(0)                 # every ball has its copy (as tomoview's overlay: the picks)
    for f in ("scene.cxc", "scene_positions.py", "scene_positions.json", "t1.obj", f"{u['name']}.glb",
              f"{u['name']}_particles.star"):
        assert os.path.getsize(os.path.join(j.path, "exports", f)) > 0
    b = pm.mesh_of(P, j, "t1", 1)
    assert struct.unpack("<I", b[:4])[0] > 0
    r = pm.save_edits(P, j, {"levels": {"t1": 0.4}, "colors": {"t1": "#112233"}, "camera": {"q": [0, 0, 0, 1], "dist": 2,
                                                                                            "pan": [0, 0], "ctr": [0, 0, 0]}})
    assert r["reexported"] and pm.scene_of(P, j)["types"][0]["level"] == 0.4
    assert "#112233" in open(os.path.join(j.path, "exports", "scene.cxc"), encoding="utf-8").read()
    for bad in ("red; open /tmp/x.py", "#11223\nopen x", "blue"):        # a colour goes into scene.cxc: #rrggbb only
        with pytest.raises(ValueError, match="#rrggbb"):
            pm.save_edits(P, j, {"colors": {"t1": bad}})
    assert pm.scene_of(P, j)["types"][0]["color"] == "#112233"



def test_copies_count_only_series_with_a_tomogram(tomo_project, tmp_path, monkeypatch):  # noqa: F811
    """Copies on a tilt series without a tomogram are left out of the scene; the summary's copy count (per type and
    in total) was taken before that, so it counted copies the scene and exports do not hold. Now it counts what is
    shown and its warnings name the series left out. (A second series 'TS_gone' without a tomogram: the real
    series' copies under another name.)"""
    P, j1, j2, j3, balls = tomo_project
    real = pm.sta_instances

    def two(project, t, s, rng):
        out = real(project, t, s, rng)
        (nm, d), = out.items()
        out["TS_gone"] = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in d.items()}
        return out
    monkeypatch.setattr(pm, "sta_instances", two)
    n = 24
    g = np.mgrid[:n, :n, :n].astype(np.float32) - n // 2
    mp = str(tmp_path / "ball.mrc")
    write_mrc(mp, np.exp(-(g ** 2).sum(0) / (2 * 3.0 ** 2)).astype(np.float32), 10.0)
    j = jobs.new_job(P, "PlaceMolecules", {"particles": [j3.id]}, {"maps": [mp], "check": False})
    s = jobs.registry()["PlaceMolecules"].run(P, j)
    sc = pm.scene_of(P, P.job(j.id))
    shown = sum(sum(u["counts"].values()) for u in sc["units"])
    assert s["units"] == 1 and s["copies"] == shown == s["types"][0]["n"] > 0, (s["copies"], shown)
    assert s["left_out"] == ["TS_gone"] and any("TS_gone" in w and "no tomogram" in w for w in s["warnings"])

def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


def test_scene_api_and_render(tomo_project, tmp_path):  # noqa: F811
    """The Python scene (placerender.Scene): its keys are checked, describe() names the types and tomograms; with
    playwright's Chromium the page draws the scene headless (software renderer) and a 3-frame movie is encoded."""
    from celeris import placerender as pr
    from celeris import render
    P, j1, j2, j3, balls = tomo_project
    n = 24
    g = np.mgrid[:n, :n, :n].astype(np.float32) - n // 2
    mp = str(tmp_path / "ball.mrc")
    write_mrc(mp, np.exp(-(g ** 2).sum(0) / 18.0).astype(np.float32), 10.0)
    j = jobs.new_job(P, "PlaceMolecules", {"particles": [j3.id]}, {"maps": [mp], "check": False})
    jobs.registry()["PlaceMolecules"].run(P, j)
    d = pr.describe(P, j.id)
    assert [t["key"] for t in d["types"]] == ["t1"] and len(d["tomograms"]) == 1
    s = pr.Scene(P, j.id, browser="software")
    with pytest.raises(ValueError):
        s.camera(axes="z")
    with pytest.raises(ValueError):
        s.look(colour="x")
    with pytest.raises(ValueError):
        s.level("t9", 1.0)
    s.camera(axis="z", zoom=1.5).look(tomo="slab", color_by="depth")
    assert s.camera()["axis"] == "z" and s.look()["tomo"] == "slab"
    if not _chromium():
        pytest.skip("needs playwright and its Chromium")
    from PIL import Image
    try:
        p = s.render(str(tmp_path / "s.png"), width=320, height=240)
        img = np.asarray(Image.open(p).convert("RGB"))
        assert img.shape == (240, 320, 3) and s.info["software"] and not s.info["page_errors"]
        assert s.info["triangles"] > 0 and img.std() > 5
        s.look(graphics={"ambient": 0.25, "key": 0, "specular": 0, "azimuth": -70, "elevation": 25})
        p2 = s.render(str(tmp_path / "lighting.png"), width=320, height=240)
        changed = np.asarray(Image.open(p2).convert("RGB"))
        assert np.abs(img.astype(float) - changed.astype(float)).mean() > 0.1
        assert not s.info["page_errors"]
        s.look(graphics={"ambient": 1, "key": 1, "specular": 1})
        m = s.movie(str(tmp_path / "m.mp4"), seconds=0.1, fps=30, width=160, height=120)
        assert s.info["frames"] == 3 and os.path.exists(m)
    finally:
        render.close()


def test_segmentation_surfaces_and_distances(tmp_path):
    """A shell of radius 300 Å as a label map on a tomogram's grid (one label) and as a probability map (two pieces):
    the surfaces sit on the shell in the tomogram's frame at every level of detail, a point's distance is its distance
    to the shell, another extent is refused."""
    from celeris import placeseg as ps
    apix, n = 10.0, (60, 80, 80)                                    # z, y, x
    U = dict(name="TS_9", shape=list(n), apix=apix, origin_a=[-400.0, -400.0, -300.0 + 50.0])   # z offset 50 Å
    g = np.mgrid[:n[0], :n[1], :n[2]].astype(np.float64)
    pos = np.stack([g[2] * apix - 400, g[1] * apix - 400, g[0] * apix - 300 + 50], axis=0)   # x, y, z Å
    c = np.array([50.0, -20.0, 60.0])
    r = np.sqrt(((pos - c[:, None, None, None]) ** 2).sum(0))
    shell = 3 * (np.abs(r - 300) < 15).astype(np.int16)
    p = str(tmp_path / "TS_9_labels.mrc")
    write_mrc(p, shell.astype(np.float32), apix)
    lab, a, kind = ps.read_labels(p)
    assert kind == "labels" and a == apix and lab.max() == 3
    o = ps.frame(lab.shape, a, U)
    assert np.allclose(o, U["origin_a"])
    lods = ps.surfaces(lab, a, o)
    assert len(lods) == 2 and lods[0]["labels"] == 1 and set(np.unique(lods[0]["lab"])) == {4}   # (label 3: index 4)
    for b, m in zip(ps.SEG_BINS, lods):
        rv = np.linalg.norm(m["V"] - c, axis=1)
        assert abs(np.median(rv) - 300) < 15 + b * apix, (b, np.median(rv))     # (a 30 Å shell; binning by max widens it)
        assert np.linalg.norm(m["V"].mean(0) - c) < 0.25 * m["grid"] and np.linalg.norm(m["V"].mean(0) - c) < 12
        assert np.allclose(np.linalg.norm(m["N"], axis=1), 1, atol=1e-3)
    pts = np.array([c, c + [100, 0, 0], c + [0, 0, 150], c + [0, 0, 600]])
    d = ps.distances(lab, a, o, pts)
    assert np.allclose(d[:3], [300 - 15, 200 - 15, 150 - 15], atol=22) and np.isnan(d[3]), d   # (2x binned: 20 Å)
    # a probability map: two pieces of one shell cut apart
    prob = (np.exp(-((r - 300) / 12) ** 2) * (np.abs(pos[0] - c[0]) > 40)).astype(np.float32)
    q = str(tmp_path / "prob.mrc")
    write_mrc(q, prob, apix)
    lab2, _, kind2 = ps.read_labels(q, 0.5)
    assert kind2 == "probability" and lab2.max() == 2
    with pytest.raises(ValueError):
        ps.frame((60, 80, 40), apix, U)


@pytest.fixture(scope="module")
def spa_project(tmp_path_factory):
    """Two 4 Å micrographs with particles of asym_map at known poses (projections by api.projections - the particle
    centre at pick + shift -, the micrograph's CTF, dark protein, noise), an Extract job of every pick (dark) and a
    Refine3D job holding the poses of all but 4 particles per micrograph (the 'missed' ones), with the map."""
    from celeris import api
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("spa")
    prj = Project(str(tmp / "prj"))
    rng = np.random.default_rng(3)
    v, apix = asym_map()
    files = []
    for i in range(2):
        f = tmp / "mov" / f"m{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 512 + bytes([i]) * 64)
        files.append(str(f))
    imp = prj.import_movies(files)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies().set_index("path").loc[files]["id"]]
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=40, out_apix=apix, box_a_used=160.0, particle_a=120.0,
                                     dark=True, picks=0), [mc], "ex")
    ny = nx = 400
    grid = np.stack(np.meshgrid(np.arange(5), np.arange(5)), -1).reshape(-1, 2)
    truth, ctfp = [], dict(voltage=float(mc.params["kv"]), cs=float(mc.params["cs_mm"]),
                           amp_contrast=float(mc.params["amp_contrast"]))
    for k, mid in enumerate(mids):
        df = 15000.0 + 2000 * k
        mic = rng.normal(0, 1.0, (ny, nx)).astype(np.float32)
        pick_px = 40 + grid * 72 + rng.integers(-6, 7, grid.shape)
        n = len(pick_px)
        ang = np.c_[rng.uniform(-180, 180, n), rng.uniform(5, 175, n), rng.uniform(-180, 180, n)]
        sh = rng.uniform(-8, 8, (n, 2))
        imgs = api.projections(v, ang, apix, shifts_a=sh, ctf_params=dict(ctfp, defocus_u=df, defocus_v=df))
        b = imgs.shape[-1]
        for i in range(n):
            y0, x0 = pick_px[i, 1] - b // 2, pick_px[i, 0] - b // 2
            ys, xs = slice(max(y0, 0), min(y0 + b, ny)), slice(max(x0, 0), min(x0 + b, nx))
            mic[ys, xs] -= 0.6 * imgs[i][ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] / imgs.std()
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_mrc(path, mic, apix)
        prj.add_micrograph(mc, mid, path, apix, (ny, nx), pp.CTFFit(df, df, 0.0, 6.0, 1.0, {}))
        uid = prj.add_particles(ex, mid, pick_px * apix, rng.normal(size=(n, 8, 8)).astype(np.float32), apix)
        truth.append(dict(uid=uid, ang=ang, sh=sh, movie=mid))
    prj.set_status(mc, "finished", {})
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=50, box=40))
    r3 = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "r")
    keep = [np.arange(len(t["uid"])) >= 4 for t in truth]                   # 4 per micrograph left out: 'missed'
    cols = {c: np.concatenate([f(t)[m] for t, m in zip(truth, keep)]) for c, f in (
        ("uid", lambda t: t["uid"]), ("rot", lambda t: t["ang"][:, 0]), ("tilt", lambda t: t["ang"][:, 1]),
        ("psi", lambda t: t["ang"][:, 2]), ("shift_x_a", lambda t: t["sh"][:, 0]), ("shift_y_a", lambda t: t["sh"][:, 1]))}
    nk = len(cols["uid"])
    cols.update(half=np.arange(nk) % 2, fit=np.ones(nk, np.float32), used=np.ones(nk, bool))
    prj.table(r3, "particles").write(cols, np.concatenate([np.full(int(m.sum()), t["movie"]) for t, m in zip(truth, keep)]))
    prj.consolidate(r3)
    write_mrc(r3.out("map.mrc"), v, apix)
    prj.set_status(r3, "finished", dict(particles=nk))
    return dict(prj=prj, r3=r3, ex=ex, truth=truth, n=nk, mc=mc, mids=mids)


def test_spa_placement_check_and_residuals(spa_project):
    """On micrographs made from known poses: copies at pick + shift with the pose's rotation; the projections at the
    poses correlate with the micrograph above every control (shift negated, mirrored, transposed, other hand, random
    rotations); the residual removes the placed particles' power and keeps the 'missed' ones."""
    prj, r3 = spa_project["prj"], spa_project["r3"]
    j = jobs.new_job(prj, "PlaceMolecules", {"particles": [str(r3.id)]}, {"work_apix": 4.0, "residual_max": 5})
    summ = pm.run_place_molecules(prj, j, log=lambda *a: None)
    assert summ["kind"] == "spa" and summ["copies"] == spa_project["n"] and summ["units"] == 2
    c = summ["check"]["t1"]
    assert c["verdict"] == "placed" and c["r_pose"] > 0.3, c
    assert all(c["r_pose"] > v + 0.15 for k, v in c["controls"].items() if k != "hand_flipped"), c
    assert c["r_pose"] > c["controls"]["hand_flipped"] + 0.05, c       # (three blobs on axes: the mirror is close)
    r = summ["residual"]
    assert r["placed"]["ratio"] < 0.6 and r["missed"]["ratio"] > 0.85, r
    assert r["missed"]["power_residual"] > 2 * r["placed"]["power_residual"], r
    sc = pm.scene_of(prj, j)
    t0 = spa_project["truth"][0]
    ins = pm.instances_of(prj, j, sc["units"][0]["name"])["types"]["t1"]
    X = np.reshape(ins["xyz"], (-1, 3))
    q = {u: i for i, u in enumerate(ins["uid"])}
    i = q[str(int(t0["uid"][5]))]
    pick = prj.particles(spa_project["ex"]).set_index("uid").loc[int(t0["uid"][5])]
    assert np.allclose(X[i, :2], [pick["x_a"] + t0["sh"][5, 0], pick["y_a"] + t0["sh"][5, 1]], atol=0.15)
    from scipy.spatial.transform import Rotation
    Mq = Rotation.from_quat(np.r_[ins["q"][4 * i + 1:4 * i + 4], ins["q"][4 * i]]).as_matrix()
    assert np.allclose(Mq, matrices(t0["ang"][5][None])[0], atol=1e-3)
    from celeris import placespa as sp
    b = sp.payload(prj, sc["units"][0]["path"], sc["units"][0]["apix"], 256)
    hd = json.loads(b[4:4 + struct.unpack("<I", b[:4])[0]])
    assert hd["shape"][0] == 1 and abs(hd["crop_start"][0] + hd["crop_size"][0] / 2 - 0.5) < 1e-9
    assert os.path.exists(os.path.join(j.path, "exports", "scene.cxc"))
    star = open(os.path.join(j.path, "exports", f"{sc['units'][0]['name']}_particles.star"), encoding="utf-8").read()
    assert "rlnMicrographName" in star


def _stems(prj, j):
    sc = pm.scene_of(prj, j)
    return sorted(u["name"] for u in sc["units"])


def test_spa_subsets(spa_project):
    """Which micrographs a job touches: series N (the N with the most copies, ties by name), names, all; a Curate job
    as the micrographs input (only its accepted ones; stored as the MotionCtf + curate, as Pick's); a tilt-series-only
    input refused on micrographs. The scene, instances and exports hold only those."""
    from celeris import curate
    prj, r3, mc, mids = spa_project["prj"], spa_project["r3"], spa_project["mc"], spa_project["mids"]
    stems = sorted(prj.micrographs(mc)["stem"])
    fast = {"check": False, "residual": False}
    j = jobs.new_job(prj, "PlaceMolecules", {"particles": [str(r3.id)]}, dict(fast, series="1"))
    s = pm.run_place_molecules(prj, j, log=lambda *a: None)
    assert s["units"] == 1 and _stems(prj, j) == stems[:1]            # (21 copies each: the first name)
    assert s["copies"] == spa_project["n"] // 2
    j = jobs.new_job(prj, "PlaceMolecules", {"particles": [str(r3.id)]}, dict(fast, series=stems[1]))
    pm.run_place_molecules(prj, j, log=lambda *a: None)
    assert _stems(prj, j) == stems[1:]
    assert not any(stems[0] in f for f in os.listdir(os.path.join(j.path, "exports")))
    j = jobs.new_job(prj, "PlaceMolecules", {"particles": [str(r3.id)]}, dict(fast, series="all"))
    pm.run_place_molecules(prj, j, log=lambda *a: None)
    assert _stems(prj, j) == stems
    # a Curate job of these micrographs that rejects the first one
    cu = prj.new_job("Curate", dict(micrographs=mc.id), [mc], "cu")
    by = prj.micrographs(mc).set_index("stem")["movie_id"]
    curate._save_decisions(cu, {int(by[stems[0]]): False, int(by[stems[1]]): True})
    prj.set_status(cu, "finished", dict(limits={}))
    j = jobs.new_job(prj, "PlaceMolecules", {"particles": [str(r3.id)], "micrographs": str(cu.id)}, dict(fast))
    assert int(j.params["micrographs"]) == mc.id and int(j.params["curate"]) == cu.id
    s = pm.run_place_molecules(prj, j, log=lambda *a: None)
    assert _stems(prj, j) == stems[1:] and s["copies"] == spa_project["n"] // 2
    assert sorted(f[:-5] for f in os.listdir(os.path.join(j.data_path, "instances"))) == stems[1:]
    with pytest.raises(ValueError, match="curate"):
        pm.place_molecules_job(prj, None, None, pm.PlaceMoleculesSettings(particles=(str(r3.id),), curate=cu.id))



def test_spa_half_sets_are_one_and_two(spa_project):
    """SPA instances carry the particles' half sets as 1 / 2 (as the tomography tables and the page's half-set
    colours do: 2 = the second colour, 0 = not known). The particle tables hold 0 / 1, written unchanged, so both
    halves got the first colour and the hover label hid half 0."""
    prj, r3 = spa_project["prj"], spa_project["r3"]
    j = jobs.new_job(prj, "PlaceMolecules", {"particles": [str(r3.id)]}, {"check": False, "residual": False,
                                                                        "series": "all"})
    pm.run_place_molecules(prj, j, log=lambda *a: None)
    want = dict(zip(np.asarray(prj.table(r3, "particles").read()["uid"], np.int64).tolist(),
                    (np.arange(spa_project["n"]) % 2 + 1).tolist()))
    got = {}
    for u in pm.scene_of(prj, j)["units"]:
        ins = pm.instances_of(prj, j, u["name"])["types"]["t1"]
        got.update(zip((int(x) for x in ins["uid"]), ins["half"]))
    assert len(got) == spa_project["n"] and set(got.values()) == {1, 2}
    assert all(got[u] == want[u] for u in got)


def test_gpu_optional_scheduling():
    """A PlaceMolecules job is a light CPU job unless its gpus setting names a GPU."""
    from celeris import scheduler as sch
    from types import SimpleNamespace as NS
    assert sch.light(NS(type="PlaceMolecules", params={})) and sch.cpu_only(NS(type="PlaceMolecules", params={"gpus": "cpu"}))
    for g in ("auto", "0", "any:1"):
        j = NS(type="PlaceMolecules", params={"gpus": g})
        assert not sch.light(j) and not sch.cpu_only(j) and sch.wants_gpu(j)
    assert sch.light(NS(type="Sharpen", params={"gpus": "auto"}))


@pytest.mark.parametrize("stage", ["check", "residual"])
def test_spa_failure_leaves_no_reader_threads(spa_project, monkeypatch, stage):
    """A job that fails in its image work (an out-of-memory error in a projection) ends its micrograph readers and
    residual writers: none
    left running (or holding micrographs) in the process that ran it - an inline / MCP run, or a job process that would
    otherwise wait for every queued read before it exits."""
    import threading
    from celeris import placespa as sp
    prj, r3 = spa_project["prj"], spa_project["r3"]
    before = {t.ident for t in threading.enumerate()}

    class Boom(Exception):
        pass

    def fail(*a, **k):
        raise Boom("out of memory")
    monkeypatch.setattr(sp, "Projector", fail)
    j = jobs.new_job(prj, "PlaceMolecules", {"particles": [str(r3.id)]},
                     {"work_apix": 4.0, "check": stage == "check", "residual": stage == "residual", "residual_max": 5})
    with pytest.raises(Boom):
        pm.run_place_molecules(prj, j, log=lambda *a: None)
    left = [t for t in threading.enumerate() if t.ident not in before and t.is_alive()]
    assert not left, left


def test_export_names_stay_in_the_exports_folder(tmp_path):
    """/api/project/placemol/export takes a file name only: either separator refused (the check named os.sep alone, so
    on Windows "a/../../x" walked out of the job's exports folder)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.placemol_api import router
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("PlaceMolecules", {}, [], "x")
    os.makedirs(os.path.join(j.path, "exports"))
    with open(os.path.join(j.path, "exports", "scene.cxc"), "w", encoding="utf-8") as fh:
        fh.write("open x")
    app = FastAPI()
    app.include_router(router(lambda: prj))
    c = TestClient(app)
    assert c.get("/api/project/placemol/export", params=dict(job=j.name, name="scene.cxc")).text == "open x"
    for bad in ("a/../../job.json", "a\\..\\..\\job.json", "../job.json", "..\\job.json", ".hidden"):
        assert c.get("/api/project/placemol/export", params=dict(job=j.name, name=bad)).status_code == 400, bad


def test_placement_phase_shift():
    """At zero frequency and amplitude contrast 0, a 90 degree shift transmits DC and 0 degrees suppresses it."""
    import torch
    from celeris.engine import Optics
    from celeris.placespa import Projector
    v, apix = asym_map()
    pr = Projector(v, apix, apix, Optics(300., 2.7, 0.), sign=1.)
    rows = np.array([[8500., 8500., 0., 0.], [8500., 8500., 0., 90.]])
    inputs = torch.ones((2, pr.b, pr.b), device=pr.dev)
    images = pr.modulate(inputs, np.zeros((2, 2)), rows)
    legacy = pr.modulate(inputs, np.zeros((2, 2)), rows[:, :3])
    np.testing.assert_allclose(legacy, 0., atol=1e-6)
    np.testing.assert_allclose(images[0], 0., atol=1e-6)
    np.testing.assert_allclose(images[1], 1., atol=1e-6)

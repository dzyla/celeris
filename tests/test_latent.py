# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The volume explorer's server side (latent.py, latent_api.py) on a small synthetic project with known motion
(scripts/latent_demo_project.py: domain A slides with true_u, domain B present or not): the latent space and its
reproducibility, the browser's basis payload against the server's map at the same point, values, a Select (+ a
queued Reconstruct) of chosen particles, and a path saved as a ModeMaps series that runs and writes its frames and
.cxc; a ModeMaps clusters job as its own latent space. CPU only (CELERIS_DEVICE=cpu: ~15 s)."""
import base64
import importlib.util
import json
import os
import struct

import numpy as np
import pytest

from celeris import latent as lt
from celeris import project as pj

HERE = os.path.dirname(__file__)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("latent_demo", os.path.join(HERE, "..", "scripts", "latent_demo_project.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    root = str(tmp_path_factory.mktemp("latent") / "demo")
    out = m.build(root, n=600, iters=4, clusters=True, log=lambda *a: None)
    return pj.Project(root), out


@pytest.fixture(scope="module")
def client(demo):
    from fastapi import FastAPI
    from fastapi.responses import Response
    from fastapi.testclient import TestClient

    from celeris.latent_api import router
    prj, _ = demo
    app = FastAPI()
    app.include_router(router(lambda: prj, lambda p, fulls, opts, prefix, build: build(),
                              lambda data, ae: Response(data, media_type="application/octet-stream")))
    return TestClient(app)


def _f32(b):
    return np.frombuffer(base64.b64decode(b), np.float32)


def test_latent_space(demo, client):
    prj, out = demo
    d = client.get("/api/project/latent", params=dict(job=out["modes3d"][:3])).json()
    assert d["provider"] == "modes3d" and d["kind"] == "linear" and d["browser"] is True
    assert [a["key"] for a in d["axes"]] == ["mode_1", "mode_2", "mode_3"]
    for a, cc in zip(d["axes"], out["half_cc"]):
        assert a["half_cc"] == pytest.approx(cc, abs=1e-3) and a["reproducible"] == (cc >= 0.5)
    pts = {k: _f32(v) for k, v in d["points"].items()}
    assert {"mode_1", "scale", "half", "true_u", "true_b"} <= set(pts) and all(len(v) == 600 for v in pts.values())
    assert set(np.unique(pts["half"])) == {1.0, 2.0}
    # the coordinates follow the simulated motion: some mode tracks domain A's shift, some domain B's presence
    r_u = max(abs(np.corrcoef(pts[f"mode_{k}"], pts["true_u"])[0, 1]) for k in (1, 2, 3))
    r_b = max(abs(np.corrcoef(pts[f"mode_{k}"], pts["true_b"])[0, 1]) for k in (1, 2, 3))
    assert r_u > 0.4 and r_b > 0.4, (r_u, r_b)
    v = client.get("/api/project/latent/values", params=dict(job=out["modes3d"][:3], col="true_u")).json()
    assert np.allclose(_f32(v["values"]), pts["true_u"])
    assert client.get("/api/project/latent", params=dict(job=out["poses"][:3])).status_code == 400   # no latent space


def test_basis_is_the_map(demo, client):
    """The payload's channels combined as the browser does (latentgeom.weights) give the server's map(z)."""
    prj, out = demo
    data = client.get("/api/project/latent/basis", params=dict(job=out["modes3d"][:3], size=160)).content
    n = struct.unpack("<I", data[:4])[0]
    head = json.loads(data[4:4 + n])
    assert head["kind"] == "linear" and head["modes"] == 3 and head["n"] == 4
    shape = tuple(head["shape"])
    blk = np.frombuffer(data[4 + n:], np.uint8).reshape(-1, *shape, 4)
    ch = [head["lo"][c] + blk[c >> 2][..., c & 3] / 255 * (head["hi"][c] - head["lo"][c]) for c in range(head["n"])]
    z = [1.2, -0.8, 0.5]
    m = ch[0] + sum(zk * sd * u for zk, sd, u in zip(z, head["sd"], ch[1:]))
    r = client.get("/api/project/latent/volume", params=dict(job=out["modes3d"][:3], z=",".join(map(str, z)), file=1)).json()
    from celeris.maputil import read_mrc
    full, _ = read_mrc(os.path.join(prj.root, r["path"]))
    assert shape == tuple(head["crop_size"])                        # box 64 < 160: not downsampled
    cut = tuple(slice(s, s + k) for s, k in zip(head["crop_start"], head["crop_size"]))
    ref = full[cut]
    mean, _ = read_mrc(prj.job(out["modes3d"]).find("mean.mrc"))
    inside = (mean[cut] > head["lo"][0]) & (mean[cut] < head["hi"][0])     # the mean's channel clips its extreme 0.005 %
    err = np.abs(m - ref)[inside].max() / (head["hi"][0] - head["lo"][0])
    assert err < 0.03, err                                       # 8-bit channels: a few steps of 1/255 each
    assert np.corrcoef(m.ravel(), ref.ravel())[0, 1] > 0.999
    assert client.get("/api/project/latent/volume", params=dict(job=out["modes3d"][:3], z="1.2,-0.8,0.5")).status_code == 200


def test_select_and_reconstruct(demo, client):
    prj, out = demo
    d = client.get("/api/project/latent", params=dict(job=out["modes3d"][:3])).json()
    u = _f32(d["points"]["true_u"])
    rows = np.flatnonzero(u > 0.3).tolist()
    r = client.post("/api/project/latent/select", json=dict(job=out["modes3d"][:3], rows=rows, reconstruct=True)).json()
    assert r["particles"] == len(rows) and r["of"] == 600
    sel = prj.job(r["job"])
    assert sel.type == "Select" and len(prj.table(sel, "particles").read()["uid"]) == len(rows)
    rec = prj.job(r["reconstruct"])
    assert rec.type == "Reconstruct" and rec.status == "queued"
    p = rec.params
    assert p.get("particles") == sel.id and p.get("poses") == prj.job(out["poses"]).id
    assert client.post("/api/project/latent/select", json=dict(job=out["modes3d"][:3], rows=[600])).status_code == 400


def test_select_of_symmetry_copies_keeps_the_copies_chosen(tmp_path):
    """A latent job over symmetry-expanded rows (a Modes3D at a SymExpand's poses): a selection of points is a
    selection of copies. The Select records them (jobs.selected_copies), so a Reconstruct of it at the expanded poses
    uses these copies only. Before, the Select held the particles alone and every copy of a chosen particle came back,
    the copies in the other state too (as class selections of expanded copies did before write_selected_copies)."""
    from celeris import jobs, latent as lt
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    n = 40
    uid = np.arange(1, n + 1, dtype=np.int64) * 7919 + 3
    movie = (np.arange(n) // 10).astype(np.int64) + 1
    ex = prj.new_job("Extract", dict(note="uids only"), [], "test")
    prj.table(ex, "particles").write(dict(uid=uid), movie)
    prj.set_status(ex, "finished", dict(particles=n))
    se = prj.new_job("SymExpand", dict(particles=ex.id, sym="C2"), [ex], "c2")
    u2, c2, m2 = np.repeat(uid, 2), np.tile(np.arange(2), n).astype(np.int16), np.repeat(movie, 2)
    prj.table(se, "particles").write(dict(uid=u2, copy=c2), m2)
    prj.set_status(se, "finished", dict(particles=n, copies=2))
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=1, particles=ex.id, poses=se.id, mask=None), [ex, se], "test")
    z = np.where(c2 == 1, 1.0, -1.0).astype(np.float32)        # the state: copy 1 of every particle
    prj.table(mj, "particles").write(dict(uid=u2, copy=c2, mode_1=z), m2)
    prj.set_status(mj, "finished", dict(particles=2 * n, n_modes=1, modes=[dict(mode=1, sd=1.0, half_cc=0.9)]))
    pts = lt.points(prj, mj)
    rows = np.flatnonzero(pts["mode_1"] > 0)[:12]
    out = lt.select(prj, mj, rows=rows.tolist())
    sel = prj.job(out["job"])
    assert out["particles"] == 12 and out["copies"] == 12
    got = jobs.selected_copies(prj, sel)
    assert got is not None
    assert sorted(zip(got[0].tolist(), got[1].tolist())) == sorted(zip(pts["uid"][rows].tolist(), [1] * 12))
    # whole particles (no symmetry copies): a Select as before
    mj1 = prj.new_job("Modes3D", dict(method="covariance", n_modes=1, particles=ex.id, poses=se.id, mask=None), [ex, se], "plain")
    prj.table(mj1, "particles").write(dict(uid=uid, mode_1=np.linspace(-1, 1, n).astype(np.float32)), movie)
    prj.set_status(mj1, "finished", dict(particles=n, n_modes=1, modes=[dict(mode=1, sd=1.0, half_cc=0.9)]))
    out1 = lt.select(prj, mj1, rows=[0, 1, 2])
    assert "copies" not in out1 and jobs.selected_copies(prj, prj.job(out1["job"])) is None


def test_map_at_a_point_keeps_the_region_origin(tmp_path):
    """Modes3D in a re-centred region's frame writes its mean and series with the region's header origin; the
    explorer's map at a latent point (volume_file) carries the same origin, so it opens on them, not the region's
    offset away. A mean with origin 0 gives a file with origin 0. A file of the same point kept from before (origin 0,
    under the key without the origin) is not served for a region's job."""
    import hashlib
    import json
    import os
    from celeris import latent as lt
    from celeris.maputil import mrc_origin, write_mrc
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    rng = np.random.default_rng(0)
    for org in ((30.0, -12.0, 6.0), None):
        mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=1), [], "test")
        write_mrc(mj.out("mean.mrc"), rng.normal(size=(8, 8, 8)).astype(np.float32), 1.5, origin_a=org)
        write_mrc(mj.out("mode_01.mrc"), rng.normal(size=(8, 8, 8)).astype(np.float32), 1.5, origin_a=org)
        prj.set_status(mj, "finished", dict(n_modes=1, modes=[dict(mode=1, sd=1.0, half_cc=0.9)]))
        d = os.path.join(prj.root, "data", f"{mj.id:03d}", "latent")
        os.makedirs(d, exist_ok=True)
        stale = os.path.join(d, f"z_{hashlib.sha1(json.dumps([mj.id, [0.7]]).encode()).hexdigest()[:12]}.mrc")
        write_mrc(stale, np.zeros((8, 8, 8), np.float32), 1.5)
        path = lt.volume_file(prj, mj, [0.7])
        assert mrc_origin(path, 1.5) == pytest.approx(org or (0.0, 0.0, 0.0), abs=1e-3)


def test_path_series(demo, client):
    """A path drawn on the scatter: a queued ModeMaps (kind path) that writes the frames along it and a .cxc."""
    prj, out = demo
    path = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.5, 0.5, 0.2]]
    r = client.post("/api/project/latent/path", json=dict(job=out["modes3d"][:3], points=path, n_frames=5)).json()
    j = prj.job(r["job"])
    assert j.type == "ModeMaps" and j.status == "queued"
    from celeris.scheduler import run_job
    run_job(prj, j.name, log=lambda *a: None, auto_select=False)
    j = prj.job(j.name)
    s = prj.summary_of(j)
    assert j.status == "finished", s
    assert s["kind"] == "path" and s["n_frames"] == 5 and s["series"][0].endswith("path.cxc")
    assert np.allclose(s["frames_points"][0], path[0], atol=1e-3) and np.allclose(s["frames_points"][-1], path[-1], atol=1e-3)
    assert os.path.exists(os.path.join(prj.root, s["series"][0])) and all(j.find(f"path_f{f:02d}.mrc") for f in range(5))
    # the frame at a point = the server's map there
    from celeris.maputil import read_mrc
    f0, _ = read_mrc(j.find("path_f02.mrc"))
    v, _ = lt.provider_of(prj.job(out["modes3d"])).volume(prj, prj.job(out["modes3d"]), s["frames_points"][2])
    assert np.corrcoef(f0.ravel(), v.ravel())[0, 1] > 0.999
    # the path's own page: its points come back as the explorer's path
    d = client.get("/api/project/latent", params=dict(job=j.name[:3])).json()
    assert np.allclose(d["path"], path)


def test_clusters_page(demo, client):
    prj, out = demo
    d = client.get("/api/project/latent", params=dict(job=out["modemaps"][:3])).json()
    assert d["mode_maps"]["kind"] == "clusters"
    cls = _f32(d["points"]["cls"])
    assert set(np.unique(cls)) == {1.0, 2.0}
    assert [c["cls"] for c in d["classes"]] == [1, 2]
    assert sum(c["particles"] for c in d["classes"]) == 600
    assert [c["key"] for c in d["columns"] if c["kind"] == "category"] == ["cls", "half"]


def test_nonlinear_provider_without_modes_job(demo, monkeypatch):
    """A latent provider without modes_job (any model other than Modes3D / ModeMaps): the page's first request must
    not fail on the artefact check (it read prov.modes_job: a 500), and the check itself says no (400) instead of
    crashing."""
    from celeris import modecheck
    prj, out = demo
    job = prj.job(out["modes3d"])
    lin = lt.PROVIDERS[job.type]

    class NonLinear:                                  # the provider's interface without modes_job
        def info(self, project, j):
            return lin.info(project, j)

        def points(self, project, j):
            return lin.points(project, j)

    monkeypatch.setitem(lt.PROVIDERS, job.type, NonLinear())
    lt._points_cache.clear()
    d = lt.info(prj, job)
    assert d["n"] > 0 and d["artefact_check"] is None
    with pytest.raises(ValueError):
        modecheck.gather(prj, job)

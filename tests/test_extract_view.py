# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Extract page's micrograph viewer (extractview.py, /api/project/extracted): one micrograph's box centres in the
table's frame (A on the micrograph, the preview's binning), the picks of re-centred boxes, the picks not extracted and
why (duplicate / edge / not extracted), a running job's micrographs without a chunks row yet, one particle's image.

    pytest -q tests/test_extract_view.py
"""
import os

import numpy as np
import pytest

from celeris import extractview as xv
from celeris.project import Project, particle_uids

NX, NY, APIX = 3000, 2000, 2.0        # micrograph px: the preview is binned by ceil(3000 / 1024) = 3


@pytest.fixture
def chain(tmp_path):
    """Import -> MotionCtf -> Pick -> Extract over 3 movies. Movie 1: 6 kept picks, 5 extracted (1 left out); movie 2:
    extracted, 4 particles; movie 3: its rows in the table but no chunks row yet (the job is still writing it)."""
    p = Project(str(tmp_path / "p"))
    imp = p.new_job("Import", {}, [], "i")
    with p._db() as c:
        c.executemany("INSERT INTO movies VALUES (?,?,?,?,?,?,?)",
                      [(i, f"/m/m{i}.tif", f"m{i}", "", f"fp{i}", imp.id, 1.0) for i in (1, 2, 3)])
    p.set_status(imp, "finished", {})
    mc = p.new_job("MotionCtf", dict(apix=APIX, bin=1), [imp], "mc")
    with p._db() as c:
        c.executemany("INSERT INTO micrographs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      [(mc.id, i, f"data/{mc.id:03d}/Micrographs/m{i}.mrc", APIX, NY, NX, 2e4, 2.1e4, 0.0, 3.0, "{}", 1.0)
                       for i in (1, 2, 3)])
    p.set_status(mc, "finished", {})
    g = np.random.default_rng(3)
    xy = {i: np.round(g.uniform(100, 5000, (6 + i, 2)), 1) for i in (1, 2, 3)}
    pick = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=100.0), [mc], "pk")
    tp = p.table(pick, "picks")
    for i in (1, 2, 3):
        n = len(xy[i])
        tp.append(i, dict(x_a=xy[i][:, 0], y_a=xy[i][:, 1], keep=np.r_[np.ones(6, bool), np.zeros(n - 6, bool)],
                          score=np.linspace(1, 0, n).astype(np.float32)))
    with p._db() as c:
        c.executemany("INSERT INTO picks VALUES (?,?,?,?,?,?,?)", [(pick.id, i, "picks", len(xy[i]), 6, 0.5, 1.0) for i in (1, 2, 3)])
    p.set_status(pick, "finished", {})
    ex = p.new_job("Extract", dict(micrographs=mc.id, picks=pick.id, src_box=64, box=32, out_apix=4.0, recenter=0,
                                   select=0), [pick], "ex")
    ims = lambda k: g.standard_normal((k, 32, 32)).astype(np.float32)
    p.add_particles(ex, 1, xy[1][:5], ims(5), 4.0, columns=dict(score=np.arange(5, dtype=np.float32)))
    p.add_particles(ex, 2, xy[2][:4], ims(4), 4.0)
    p.table(ex, "particles").append(3, dict(uid=np.arange(3, dtype=np.int64), x_a=xy[3][:3, 0].astype(np.float32),
                                            y_a=xy[3][:3, 1].astype(np.float32), slice=np.arange(3, dtype=np.uint32)))
    return p, mc, pick, ex, xy


def test_positions_frame_and_partial_rows(chain):
    p, mc, pick, ex, xy = chain
    d = xv.extracted(p, ex, "m1", dropped=True)
    assert d["extracted"] and d["n"] == 5 and d["raw_box"] == 64 and d["box"] == 32
    assert d["apix"] == APIX and d["shape"] == [NY, NX] and d["preview_bin"] == 3     # micview._bin's factor
    assert np.allclose(d["xy"], np.round(xy[1][:5], 1), atol=0.051)                    # A on the micrograph, as stored
    assert d.get("pick") is None and not d["recentred"]                                 # centred on the picks
    assert d["uid"] == [str(u) for u in particle_uids("fp1", xy[1][:5])]               # strings: int64 uids
    assert d["score"] == [0.0, 1.0, 2.0, 3.0, 4.0]
    # the sixth kept pick was not cut: told apart, at its own position
    assert [q["reason"] for q in d["dropped"]] == ["not extracted"]
    assert np.allclose(d["dropped"][0]["xy"], xy[1][5], atol=0.051)
    # a box spans [x - raw / 2, x + raw / 2) micrograph px: on the preview (binned by 3) centred at x / (apix * 3)
    x0 = d["xy"][0][0] / (d["apix"] * d["preview_bin"]) - d["raw_box"] / (2 * d["preview_bin"])
    assert abs(x0 - (xy[1][0, 0] / 6 - 64 / 6)) < 0.02
    # movie 3: rows in the table, no chunks row yet (a running job): nothing of it, never a partial micrograph
    d3 = xv.extracted(p, ex, "m3", dropped=True)
    assert not d3["extracted"] and d3["n"] == 0 and d3["xy"] == [] and d3["dropped"] == []
    with pytest.raises(KeyError):
        xv.extracted(p, ex, "nope")


def test_recentred_duplicates_and_edges(chain, monkeypatch):
    """A re-centred job: boxes at the aligned centres with their picks, the aligned particles it dropped as duplicates
    (inside the micrograph) or edges (centre off it)."""
    p, mc, pick, ex, xy = chain
    al = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2")
    rc = p.new_job("Extract", dict(micrographs=mc.id, picks=pick.id, src_box=64, box=32, out_apix=4.0, recenter=al.id,
                                   select=0), [pick, al], "rc")
    pk = xy[2][:4]
    uid = particle_uids("fp2", pk)
    centre = pk + [[5.0, -3.0], [0.0, 0.0], [12.0, 1.0], [-2 * pk[3, 0], 0.0]]       # 3: moved off the micrograph
    for _mod in ("celeris.pipeline", "celeris.pipeline_jobs"):    # (split: patched where used)
        monkeypatch.setattr(f"{_mod}._aligned_centres", lambda project, rj: (
            uid, centre, pk, np.ones(4), {}, np.full(4, 2), ex.id))
    p.add_particles(rc, 2, centre[:2], np.zeros((2, 32, 32), np.float32), 4.0, uid=uid[:2], pick_xy_a=pk[:2])
    d = xv.extracted(p, rc, "m2", dropped=True)
    assert d["recentred"] and d["n"] == 2
    assert np.allclose(d["xy"], centre[:2], atol=0.051) and np.allclose(d["pick"], pk[:2], atol=0.051)
    assert np.allclose(d["dxy_a"], [np.hypot(5, 3), 0.0], atol=0.051)
    by = {q["reason"]: q["xy"] for q in d["dropped"]}
    assert set(by) == {"duplicate", "edge"}
    assert np.allclose(by["duplicate"], centre[2], atol=0.051) and np.allclose(by["edge"], centre[3], atol=0.051)


def test_endpoint_and_crop(chain, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from celeris import webapp
    p, mc, pick, ex, xy = chain
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    d = c.get("/api/project/extracted", params={"job": ex.name, "stem": "m2"}).json()
    assert d["n"] == 4 and "dropped" not in d
    d = c.get("/api/project/extracted", params={"job": ex.name, "stem": "m2", "dropped": 1}).json()
    assert len(d["dropped"]) == 2 and {q["reason"] for q in d["dropped"]} == {"not extracted"}
    r = c.get("/api/project/extracted/crop.png", params={"job": ex.name, "stem": "m2", "uid": d["uid"][1], "lowpass": 10})
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert c.get("/api/project/extracted/crop.png", params={"job": ex.name, "stem": "m2", "uid": "1"}).status_code == 404
    assert c.get("/api/project/extracted", params={"job": pick.name, "stem": "m2"}).status_code == 400
    # nothing was made in the job's folder by reading it (ShardedTable() makes an empty table)
    assert not os.path.exists(os.path.join(mc.path, "particles"))


def test_extract_queued_on_a_running_alignment(chain, monkeypatch):
    """An Extract on a refinement still running (the dashboard's "Schedule a job after this"): made at once from the
    refinement's parameters, re-centred on it and waiting for it; its shifts are read when the Extract runs. A running
    alignment of other picks' particles is still refused."""
    from celeris import jobs, pipeline as pl
    p, mc, pick, ex, xy = chain
    p.update_params(mc, kv=300, cs_mm=2.7, amp_contrast=0.1)
    r3 = p.new_job("Refine3D", dict(particles=ex.id), [ex], "r3")
    p.set_status(r3, "running")                                      # no particle table yet
    j = jobs.new_job(p, "Extract", {"picks": r3.id})
    assert j.params["picks"] == pick.id and j.params["recenter"] == r3.id and r3.id in j.inputs
    seen = []                                                        # the form's preview: at the picks, no error
    monkeypatch.setattr("celeris.jobview._sample", lambda project, picks, s, *a: seen.append(s.recenter) or
                        dict(tiles=[], n=0, avg_rc=None, avg_picks=None))
    pv = pl.extract_preview(p, r3, pl.ExtractSettings())
    assert pv["recenter"]["pending"] and pv["recenter"]["id"] == r3.id and not pv["box_error"] and seen == [0]
    other = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=100.0), [mc], "pk2")
    assert not pl._recenter_later(p, other, r3.id)
    with pytest.raises(ValueError, match="no aligned shifts"):
        pl.extract_job(p, other, pl.ExtractSettings(recenter=r3.id))
    p.set_status(r3, "finished", {})                                 # finished without shifts: refused as before
    with pytest.raises(ValueError, match="no aligned shifts"):
        pl.extract_job(p, pick, pl.ExtractSettings(recenter=r3.id))


def test_micrographs_per_hour():
    """The Extract page's micrographs / h: over the whole run and over the last 15 min (rows' creation times)."""
    import numpy as np
    from celeris.jobview import _rate
    t = np.concatenate([np.arange(0, 3600, 60.0), 3600 + np.arange(0, 900, 30.0)])     # 60 / h, then 120 / h
    r = _rate(t)
    assert abs(r["mics_per_hour_recent"] - 120) < 1 and 60 < r["mics_per_hour"] < 120
    assert _rate(np.arange(5.0)) == {}

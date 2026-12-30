# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's mask editor (maskedit.py, maskedit_api.py) on a synthetic refinement: its suggestion is the
automatic mask (masking.auto_mask, as the refinements make it), the preview at full size is the mask.mrc of the
Create mask job it saves, settings survive the round trip through that job, and the endpoints answer. CPU, seconds.

    pytest -q tests/test_maskedit.py
"""
import os
import struct
import json

import numpy as np
import pytest
import torch

from celeris import jobs, maskedit, masking
from celeris.maputil import read_mrc
from celeris.project import Project

N, APIX = 64, 2.0


def _refinement(p, seed=0):
    """A finished Refine3D job with half maps: two domains, a small detached blob and noise."""
    rng = np.random.default_rng(seed)
    r = (np.arange(N) + 0.5) * APIX
    z, y, x = np.meshgrid(r, r, r, indexing="ij")
    c = N * APIX / 2
    g = lambda dx, dy, dz, s: np.exp(-((x - c - dx) ** 2 + (y - c - dy) ** 2 + (z - c - dz) ** 2) / (2 * s * s))
    v = (g(-14, 0, 0, 7) + g(14, 0, 0, 7) + 0.4 * g(0, 32, 20, 4)).astype(np.float32)
    j = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    h1, h2 = (v + 0.04 * rng.standard_normal(v.shape).astype(np.float32) for _ in range(2))
    for name, m in (("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("map.mrc", 0.5 * (h1 + h2))):
        p.write_mrc(j.out(name), m, APIX)
    p.set_status(j, "finished", dict(resolution_a=8.0, sym="C1"))
    return j, h1, h2


@pytest.fixture
def prj(tmp_path):
    maskedit._editors.clear()
    p = Project(str(tmp_path / "prj"))
    return p, *_refinement(p)


def test_suggestion_is_the_automatic_mask(prj):
    p, j, h1, h2 = prj
    ed = maskedit.editor(p, j.id)
    sg = ed.suggest()
    assert sg["settings"]["sigma_level"] == 5.0 and sg["settings"]["extend_a"] == 3.0 and sg["settings"]["soft_a"] == 6.0
    assert abs(sg["settings"]["lowpass_a"] - 12.0) < 1e-6           # 1.5 x 8 A, within 8-15 A
    t1, t2 = torch.as_tensor(h1), torch.as_tensor(h2)
    info = {}
    auto = masking.auto_mask(0.5 * (t1 + t2), APIX, res_a=8.0, k_sigma=5.0, halves=(t1, t2), info=info)
    full = ed.full(sg["settings"])
    assert float((full - auto).abs().max()) < 1e-4
    assert abs(sg["threshold"] - info["threshold"]) < 1e-6 * max(abs(info["threshold"]), 1)
    assert "σ" in sg["text"] and "% of the box" in sg["text"]


def test_coarse_map_editor_and_job_agree(tmp_path):
    """A map at 20 A (coarser than 10 A): the editor's suggestion, the automatic mask and the saved Create mask job
    all low-pass at the map's own resolution (masking.lowpass_for: 1.5 x 20 = 30 A, not the old 15 A cap); the editor's
    mask is the saved job's, whose soft edge is built on a finer grid than the working one (masking.edge_grid), so it
    holds the automatic mask's full-weight core and reaches past it."""
    maskedit._editors.clear()
    p = Project(str(tmp_path / "prj20"))
    j, h1, h2 = _refinement(p)
    p.set_status(j, "finished", dict(resolution_a=20.0, sym="C1"))
    ed = maskedit.editor(p, j.id)
    sg = ed.suggest()
    assert abs(sg["settings"]["lowpass_a"] - 30.0) < 1e-6
    t1, t2 = torch.as_tensor(h1), torch.as_tensor(h2)
    auto = masking.auto_mask(0.5 * (t1 + t2), APIX, res_a=20.0, k_sigma=5.0, halves=(t1, t2))
    full = ed.full(sg["settings"])
    assert int(((auto >= 0.99) & (full < 0.5)).sum()) == 0 and float(full.sum()) >= float(auto.sum())
    job = maskedit.save(p, j.id, dict(sg["settings"]), label="t20")
    jobs.registry()["MaskCreate"].run(p, job, log=lambda *a: None)
    saved, _ = read_mrc(p.job(job.id).find("mask.mrc"))
    assert np.abs(saved - full.numpy()).max() < 1e-4


def test_preview_is_the_saved_job_and_round_trip(prj):
    p, j, h1, h2 = prj
    ed = maskedit.editor(p, j.id)
    s = dict(ed.suggest()["settings"], thr_mode="sigma", sigma_level=4.0, extend_a=5.0, soft_a=7.0, max_pieces=1,
             fill_holes=True, lowpass_a=10.0, within=[f"sphere {N} {N} {N} 50"], exclude=["box 0 0 0 20 20 20"])
    out = ed.preview(s, level=0.3)
    assert out["pieces"] >= 2 and out["pieces_kept"] == 1 and out["density_inside"] > 0.95
    job = maskedit.save(p, j.id, s, label="t")
    assert job.status == "queued" and job.type == "MaskCreate"
    jobs.registry()["MaskCreate"].run(p, job, log=lambda *a: None)
    saved, ap = read_mrc(p.job(job.id).find("mask.mrc"))
    full = ed.full(s).numpy()
    assert ap == pytest.approx(APIX) and np.abs(saved - full).max() < 1e-4
    # the viewer's grid here is the map's own (64 <= SHOW): the preview's bytes are the saved mask
    shown = np.frombuffer(out["mask"], np.uint8).reshape(N, N, N).astype(int)
    assert np.abs(shown - (saved * 255).astype(int)).max() <= 1
    # the job's settings back in the editor make the same mask
    back = maskedit.settings_of_params(p.job(job.id).params)
    assert back["thr_mode"] == "value" and back["within"] == s["within"] and back["max_pieces"] == 1
    assert np.abs(ed.full(back).numpy() - saved).max() < 1e-6
    assert ed.job_settings(back)["threshold"] == pytest.approx(ed.job_settings(s)["threshold"])
    summ = p.summary_of(p.job(job.id))
    assert summ["pieces_kept"] == 1 and summ["threshold_sigma"] == pytest.approx(4.0, abs=0.01)


def test_regions_and_warnings(prj):
    p, j, *_ = prj
    ed = maskedit.editor(p, j.id)
    s = ed.suggest()["settings"]
    cut = ed.preview(dict(s, exclude=[f"sphere {N + 14 * 1} {N} {N} 14"]), level=0.3)
    assert cut["density_cut"] > 0.05 and any("outside the mask" in w for w in cut["warnings"])
    sharp = ed.preview(dict(s, soft_a=2.0), level=0.3)
    assert any("soft edge" in w for w in sharp["warnings"])
    cyl = masking.parse_region("cylinder 64 64 10 0 128")
    m = masking._region(N, APIX, cyl, "cpu")
    assert bool(m[N // 2, N // 2, N // 2]) and not bool(m[N // 2, N // 2, 2])
    with pytest.raises(ValueError):
        masking.parse_region("cone 1 2 3")


def test_endpoints(prj):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    p, j, *_ = prj
    c = TestClient(create(os.path.join(p.root, "..", "web"), project_dir=p.root))
    d = c.get(f"/api/project/maskedit/open?ref={j.id}").json()
    assert d["box"] == N and d["halves"] and d["suggestion"]["settings"]["extend_a"] == 3.0
    r = c.get(f"/api/project/maskedit/map?ref={j.id}")
    assert r.status_code == 200
    n = struct.unpack("<I", r.content[:4])[0]
    head = json.loads(r.content[4:4 + n])
    assert head["crop_size"] == [N, N, N]                            # the whole box, not the particle's cube
    r = c.post("/api/project/maskedit/preview", json=dict(ref=str(j.id), settings=d["suggestion"]["settings"],
                                                          level=head["level"]))
    n = struct.unpack("<I", r.content[:4])[0]
    h = json.loads(r.content[4:4 + n])
    assert h["mask_bytes"] and len(r.content) == 4 + n + int(np.prod(head["shape"]))
    assert h["grid"]["hist"] and h["seconds"]["total"] < 5
    bad = c.post("/api/project/maskedit/preview", json=dict(ref=str(j.id), settings=dict(thr_mode="nope")))
    assert bad.status_code == 400
    s = c.post("/api/project/maskedit/save", json=dict(ref=str(j.id), settings=d["suggestion"]["settings"])).json()
    assert p.job(s["job"]).type == "MaskCreate" and p.job(s["job"]).params["map"] == j.id


def test_mask_chooser_lists_what_a_mask_setting_takes(prj):
    """/api/project/masks: a Create mask job and a refinement's own mask by job number, a class's mask by path (load_mask
    reads each), a queued Create mask too; /api/project/masksnapshot pictures them and reads only the catalog's masks."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    p, j, h1, h2 = prj
    m = (np.abs(h1 + h2) > 0.5).astype(np.float32)
    made = p.new_job("MaskCreate", dict(map=j.id), [j.id], "made")
    p.write_mrc(made.out("mask.mrc"), m, APIX)
    p.set_status(made, "finished", dict())
    cls = p.new_job("Class3D", dict(sym="C1"), [], "classes")
    p.write_mrc(cls.out("class02_mask.mrc"), m, APIX)
    p.set_status(cls, "finished", dict())
    queued = p.new_job("MaskCreate", dict(map=j.id), [j.id], "later")
    p.set_status(queued, "queued")
    c = TestClient(create(os.path.join(p.root, "..", "web"), project_dir=p.root))
    rows = c.get("/api/project/masks").json()
    by = {r["job_id"]: r for r in rows}
    assert by[made.id]["value"] == str(made.id) and by[made.id]["status"] == "finished"
    assert by[cls.id]["cls"] == 2 and by[cls.id]["value"].endswith("class02_mask.mrc")
    assert by[queued.id]["value"] == str(queued.id) and by[queued.id]["status"] == "queued" and by[queued.id]["path"] is None
    assert j.id not in by                                            # no mask written
    assert [r["job_id"] for r in rows] == sorted(by, reverse=True)
    for r in (by[made.id], by[cls.id]):
        got = jobs.load_mask(p, r["value"], N, APIX)
        assert got.shape == (N, N, N) and abs(got - m).max() < 1e-3
    r = c.get(f"/api/project/masksnapshot?ref={made.id}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    r = c.get(f"/api/project/masksnapshot", params=dict(ref=cls.id, path=by[cls.id]["path"]))
    assert r.status_code == 200
    assert c.get(f"/api/project/masksnapshot?ref={j.id}").status_code == 404           # this job has no mask
    other = p.rel(p.job(j.id).find("map.mrc"))
    assert c.get("/api/project/masksnapshot", params=dict(ref=made.id, path=other)).status_code == 404
    assert c.get("/api/project/masksnapshot", params=dict(ref=made.id, path="../../etc/passwd")).status_code == 404


def test_lowpass_down_to_4_angstrom(prj, monkeypatch):
    """The editor keeps the spectra to the grid a 4 A low-pass needs (up to SPEC_MAX), not only to SPEC_GRID: with
    SPEC_GRID 16 this 128 A box would stop at 32 A."""
    p, j, *_ = prj
    monkeypatch.setattr(maskedit, "SPEC_GRID", 16)
    ed = maskedit.Editor(p, j.id)
    assert ed.lp_min <= 4.0
    s = ed.suggest()["settings"]
    assert ed.preview({**s, "lowpass_a": 4.0}, None)["lowpass_a"] == 4.0
    monkeypatch.setattr(maskedit, "SPEC_MAX", 32)                 # a box too large for the floor: it rises
    assert maskedit.Editor(p, j.id).lp_min > 4.0

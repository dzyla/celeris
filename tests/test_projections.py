# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Generate projections (volproj.py): the convention, the asymmetric unit, masking, the job end to end. CPU or GPU,
~20 s.

    - projections of a synthetic asymmetric map match an independent real-space ray sum, image(x, y) = sum_z
      vol(A^T (x, y, z)) (RELION's image = A @ volume); the identity is the sum along z; cel.projections is the same
      projector (rotation matrices, shifts: +x moves the content right);
    - the even grid over the asymmetric unit has 1 / |G| of the sphere's directions (C2 half, D2 a quarter, ... I a
      sixtieth), its symmetry copies cover the sphere, hemisphere halves it again;
    - inside + outside = the unmasked projection (linearity), mask_mode none = no mask;
    - the job on a small map: the stack, the RELION .star read back by sources (angles and images), the figures, the
      atlas, a Pick job's templates from it (white protein, an inverted job turned back) and the Pick form's
      template chooser / preview / card picture (picktemplates, gallery.class_preview), the page's endpoints
      (volproj_api), the settings checked.

    pytest -q tests/test_projections.py
"""
import math
import os

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import jobs, volproj as vp
from celeris.maputil import write_mrc
from celeris.project import Project

B, APIX = 40, 3.0


def _blobs(b, pts, sig=2.2):
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for (px, py, pz), w in pts:
        v += w * torch.exp(-((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2) / (2 * sig * sig))
    return v


def _object(b=B, n=14, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = rng.uniform(-b / 4, b / 4, 3)
        if np.linalg.norm(p) < b / 4:
            pts.append((tuple(p), float(rng.uniform(0.5, 1.5))))
    return _blobs(b, pts)


def _ray_sum(v: torch.Tensor, A: torch.Tensor, up: int = 2) -> torch.Tensor:
    """image(x, y) = sum over z of vol(A^T (x, y, z)), sampled trilinearly on an up x finer z grid (vol[z, y, x],
    centre at b // 2) - no Fourier space, no Volume."""
    b = v.shape[0]
    c = torch.arange(b, dtype=torch.float32) - b // 2
    zz = (torch.arange(b * up, dtype=torch.float32) - b * up // 2) / up
    Y, X = torch.meshgrid(c, c, indexing="ij")
    out = []
    for a in A:
        p = torch.stack([X[None].expand(len(zz), b, b), Y[None].expand(len(zz), b, b),
                         zz[:, None, None].expand(len(zz), b, b)], -1)            # image frame (x, y, z)
        r = p @ a                                                                 # A^T p, as row vectors
        g = (r + b // 2 + 0.5) / b * 2 - 1                                        # grid_sample's (x, y, z) in [-1, 1]
        s = torch.nn.functional.grid_sample(v[None, None], g[None], mode="bilinear", align_corners=False)[0, 0]
        out.append(s.sum(0) / up)
    return torch.stack(out)


def _cc(a, b):
    a, b = np.ravel(a) - np.mean(a), np.ravel(b) - np.mean(b)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def test_convention_matches_a_real_space_ray_sum():
    v = _object()
    ang = np.array([[0, 0, 0], [30, 60, 10], [200, 120, 300], [90, 90, 0], [0, 90, 0], [10, 170, 45]], float)
    P = vp.project_map(v, ang, APIX, dev="cpu")
    A = ab.euler_to_matrix(*(torch.as_tensor(ang[:, i]) for i in range(3)))
    R = _ray_sum(v, A).numpy()
    for i in range(len(ang)):
        assert _cc(P[i], R[i]) > 0.995, (ang[i], _cc(P[i], R[i]))
        assert np.abs(P[i] - R[i]).max() < 0.05 * np.abs(R[i]).max(), ang[i]
    assert _cc(P[0], v.sum(0).numpy()) > 0.999                       # identity: the sum along z (image rows y)
    # on-grid views (signed permutations) are sampled without the gridding correction: exact
    assert np.allclose(P[0], v.sum(0).numpy(), atol=1e-4 * float(v.sum(0).max()))
    assert vp.on_grid(A.numpy()).tolist() == [True, False, False, True, True, False]
    # a wrong convention (A instead of A^T) would not match the tilted views
    wrong = _ray_sum(v, A.transpose(1, 2)).numpy()
    assert _cc(P[2], wrong[2]) < 0.95
    # cel.projections is the same projector: Euler angles or matrices, and its shifts
    from celeris import api
    assert np.allclose(api.projections(v.numpy(), ang, APIX), P, atol=1e-5 * np.abs(P).max())
    assert np.allclose(api.projections(v.numpy(), A.numpy(), APIX), P, atol=1e-5 * np.abs(P).max())
    sh = api.projections(v.numpy(), ang[:1], APIX, shifts_a=[[3 * APIX, 0]])[0]
    assert np.allclose(sh, np.roll(P[0], 3, axis=1), atol=1e-3 * np.abs(P[0]).max())


def test_accuracy_against_analytic_gaussians():
    """A 3D Gaussian projects to a 2D Gaussian of the same width at (A p)_xy: the gridding-corrected oblique views are
    within ~3 % rms (uncorrected: ~5 %), the on-grid ones exact."""
    rng = np.random.default_rng(4)
    b, sig = 48, 2.0
    pts = rng.uniform(-0.25 * b, 0.25 * b, (10, 3))
    c = np.arange(b) - b // 2
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    v = sum(np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * sig ** 2)) for p in pts)
    ang = np.array([[0, 0, 0], [90, 90, 180], [33, 71, 12], [250, 115, 300], [140, 40, 77]], float)
    A = ab.euler_to_matrix(*(torch.as_tensor(ang[:, i]) for i in range(3))).double().numpy()
    Y, X = np.meshgrid(c, c, indexing="ij")
    truth = np.array([sum(sig * math.sqrt(2 * math.pi) * np.exp(-((X - q[0]) ** 2 + (Y - q[1]) ** 2) / (2 * sig ** 2))
                          for q in pts @ a.T) for a in A])
    P = vp.project_map(v, ang, 1.0, dev="cpu")
    rms = np.sqrt(((P - truth) ** 2).mean((1, 2)) / (truth ** 2).mean((1, 2)))
    assert rms[:2].max() < 1e-3 and rms[2:].max() < 0.035, rms


@pytest.mark.parametrize("sym,order", [("C2", 2), ("C3", 3), ("C4", 4), ("D2", 4), ("D3", 6), ("T", 12), ("O", 24),
                                       ("I", 60)])
def test_asymmetric_unit_is_one_over_the_group_order(sym, order):
    step = 3.0
    n1 = len(vp.asu_directions(step, "C1")[0])
    rot, tilt = vp.asu_directions(step, sym)
    assert abs(len(rot) / (n1 / order) - 1) < 0.08, (sym, len(rot), n1 / order)
    # its symmetry copies cover the sphere: every direction within a step of one of them
    d = vp.direction(rot, tilt)
    ops = vp.direction_ops(sym)
    allc = np.einsum("sij,nj->sni", ops, d).reshape(-1, 3)
    rng = np.random.default_rng(1)
    q = rng.normal(size=(3000, 3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    worst = np.degrees(np.arccos(np.clip((q @ allc.T).max(1), -1, 1))).max()
    assert worst < 1.05 * step, (sym, worst)               # (C1: 0.7 step; the copies meet at the unit's edges)
    # no two kept directions are copies of each other
    near = np.einsum("sij,nj,mi->snm", ops, d, d)
    near[0][np.arange(len(d)), np.arange(len(d))] = -1
    assert near.max() < math.cos(math.radians(0.4 * step))
    # mirror views left out: half again
    assert abs(len(vp.asu_directions(step, sym, hemisphere=True)[0]) / (len(rot) / 2) - 1) < 0.1


def test_cn_unit_is_the_wedge():
    rot, tilt = vp.asu_directions(5.0, "C4")
    assert rot.min() >= 0 and rot.max() <= 90 + 1e-6 and tilt.max() > 170 and tilt.min() < 10
    s = vp.ProjectionsSettings(step_deg=10.0, psi_step_deg=90.0)
    a, lab = vp.orientations(s, "C1")
    assert lab is None and len(a) == 4 * len(vp.asu_directions(10.0, "C1")[0])
    a, lab = vp.orientations(vp.ProjectionsSettings(mode="views"))
    assert len(a) == 6 and lab[0].startswith("top")
    assert np.allclose(vp.direction(a[:, 0], a[:, 1])[[0, 1, 2, 4]], [[0, 0, 1], [0, 0, -1], [1, 0, 0], [0, 1, 0]],
                       atol=1e-9)


def test_angle_lists(tmp_path):
    assert vp.parse_angles("0 90 0; 45, 30, 10\n5 6").tolist() == [[0, 90, 0], [45, 30, 10], [5, 6, 0]]
    (tmp_path / "a.csv").write_text("rot,tilt,psi\n1,2,3\n4,5,6\n", encoding="utf-8")
    assert vp.parse_angles("a.csv", str(tmp_path)).tolist() == [[1, 2, 3], [4, 5, 6]]
    (tmp_path / "b.csv").write_text("1 2 3\n4 5 6\n", encoding="utf-8")
    assert vp.parse_angles(str(tmp_path / "b.csv")).tolist() == [[1, 2, 3], [4, 5, 6]]
    with pytest.raises(ValueError):
        vp.parse_angles("1 2 3 4")


def test_inside_plus_outside_is_the_whole_map():
    v = _object(seed=3)
    c = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    m = torch.clamp((8 - torch.sqrt((x - 4) ** 2 + y ** 2 + z ** 2)) / 3, 0, 1)        # a soft sphere off centre
    ang = np.array([[0, 0, 0], [40, 70, 20], [300, 130, 90]], float)
    P = vp.project_map(v, ang, APIX, lowpass_a=12.0, dev="cpu")
    Pin = vp.project_map(v * m, ang, APIX, lowpass_a=12.0, dev="cpu")
    Pout = vp.project_map(v * (1 - m), ang, APIX, lowpass_a=12.0, dev="cpu")
    assert np.abs(Pin + Pout - P).max() < 1e-4 * np.abs(P).max()
    assert np.abs(Pin).max() < 0.9 * np.abs(P).max() and _cc(Pin[0], P[0]) < 0.95


@pytest.fixture(scope="module")
def prj(tmp_path_factory):
    d = tmp_path_factory.mktemp("proj")
    p = Project(str(d / "prj"))
    v = _object(seed=5).numpy()
    write_mrc(str(d / "map.mrc"), v, APIX)
    c = np.arange(B) - B // 2
    zz, yy, xx = np.meshgrid(c, c, c, indexing="ij")
    m = np.clip((9 - np.sqrt((xx - 3) ** 2 + yy ** 2 + zz ** 2)) / 3, 0, 1).astype(np.float32)
    write_mrc(str(d / "mask.mrc"), m, APIX)
    reg = jobs.registry()
    im = jobs.new_job(p, "ImportMap", {}, dict(path=str(d / "map.mrc"), mask=str(d / "mask.mrc"), sym="C2"))
    reg["ImportMap"].run(p, im, log=lambda *a: None)
    return p, im, v, m, d


def _run(p, im, settings, mask=None):
    j = jobs.new_job(p, "Projections", {"map": im.id, **({"mask": mask} if mask is not None else {})}, settings)
    summ = jobs.registry()["Projections"].run(p, j, log=lambda *a: None)
    return p.job(j.id), summ


def _stack(j):
    import mrcfile
    with mrcfile.open(j.find("projections.mrcs"), permissive=True) as f:
        return np.array(f.data, np.float32), float(f.voxel_size.x)


def test_job_end_to_end(prj):
    from celeris.sources import open_source
    p, im, v, m, d = prj
    j, s = _run(p, im, dict(step_deg=20.0))
    assert s["sym"] == "C2"                                      # the map's own symmetry
    n_c2 = s["projections"]
    j1, s1 = _run(p, im, dict(step_deg=20.0, sym="C1"))
    assert abs(n_c2 / (s1["projections"] / 2) - 1) < 0.15
    imgs, ap = _stack(j)
    assert imgs.shape == (n_c2, B, B) and ap == pytest.approx(APIX)
    for f in ("projections.star", "projections.json", "projections.png", "sampling.png", "projections.plot.json"):
        assert j.find(f), f
    assert os.path.exists(os.path.join(vp.atlas_dir(j), "page_000.jpg"))
    # the .star read back: angles and images
    src = open_source(j.find("projections.star"))
    assert src.N == n_c2 and src.box == B and src.apix == pytest.approx(APIX) and src.optics.no_ctf
    ps = src.poses()
    import json
    with open(j.find("projections.json"), encoding="utf-8") as f:
        js = json.load(f)
    a = np.array(js["angles"])
    assert np.allclose(ps["rot"], a[:, 0], atol=1e-3) and np.allclose(ps["tilt"], a[:, 1], atol=1e-3)
    assert np.allclose(src.read_all(), imgs)
    # the images are the projections of the map at those angles
    ref = vp.project_map(torch.as_tensor(v), a[:3], APIX, dev="cpu")
    assert np.allclose(imgs[:3], ref, atol=1e-4 * np.abs(ref).max())
    # mask: none ignores it; inside + outside = the whole map
    jn, sn = _run(p, im, dict(mode="views"), mask=im.id)
    assert sn["warnings"] and sn["mask_mode"] == "none"
    ji_, si = _run(p, im, dict(mode="views", mask_mode="inside"), mask=im.id)
    jo = vp.projections_job(p, im.id, str(d / "mask.mrc"), vp.ProjectionsSettings(mode="views", mask_mode="outside"))
    so = jobs.registry()["Projections"].run(p, jo, log=lambda *a: None)          # (a mask file: make() takes it)
    assert so["mask_mode"] == "outside" and so["mask"].endswith("mask.mrc")
    jo = p.job(jo.id)
    full, ins, out = _stack(jn)[0], _stack(ji_)[0], _stack(jo)[0]
    assert np.abs(ins + out - full).max() < 1e-4 * np.abs(full).max()
    assert 0 < si["mask_share"] < 0.2
    # resampled, normalised, inverted, low-passed, with a CTF
    jr, sr = _run(p, im, dict(mode="list", angles="0 0 0; 10 80 30", apix=4.0, normalize=True, invert=True,
                              lowpass_a=15.0, ctf=True, defocus_um=1.0))
    r, ap = _stack(jr)
    assert ap == pytest.approx(4.0) and r.shape == (2, 30, 30) and sr["box"] == 30
    circ = (np.add.outer((np.arange(30) - 15) ** 2, (np.arange(30) - 15) ** 2) <= 15 ** 2)
    assert abs(r[0][circ].mean()) < 1e-3 and abs(r[0][circ].std() - 1) < 1e-2
    assert open_source(jr.find("projections.star")).ctf[0, 0] == pytest.approx(1e4)


def test_pick_templates(prj):
    from celeris import pipeline
    p, im, v, m, d = prj
    j, _ = _run(p, im, dict(mode="views"))
    ji_, _ = _run(p, im, dict(mode="views", invert=True))
    t, ta = pipeline.pick_templates(p, pipeline.PickSettings(diameter_a=60.0, templates=j.id))
    assert t.shape == (6, B, B) and ta == pytest.approx(APIX)
    assert np.allclose(t, _stack(j)[0])
    t2, _ = pipeline.pick_templates(p, pipeline.PickSettings(diameter_a=60.0, templates=ji_.id,
                                                             template_classes=(1, 3)))
    assert np.allclose(t2, _stack(j)[0][[0, 2]], atol=1e-6)          # turned back to white protein
    jc, _ = _run(p, im, dict(mode="views", ctf=True))
    with pytest.raises(ValueError, match="CTF"):
        pipeline.pick_templates(p, pipeline.PickSettings(diameter_a=60.0, templates=jc.id))
    # the Pick form: offered as templates (not the CTF-modulated one), previewed as numbered projections, a card picture
    from celeris import gallery, picktemplates as ptm
    got = {r["id"]: r for r in ptm.template_jobs(p)}
    assert got[j.id]["kind"] == "proj" and got[j.id]["projections"] == 6 and jc.id not in got
    pv = ptm.preview(p, ji_.id)
    assert pv["kind"] == "proj" and pv["total"] == 6 and [x["cls"] for x in pv["items"]] == [1, 2, 3, 4, 5, 6]
    assert pv["items"][0]["img"].startswith("data:image/png") and len(pv["items"][2]["angles"]) == 3
    png, path = gallery.class_preview(p, j.id)
    assert png[:4] == b"\x89PNG" and path.endswith("projections.mrcs")


def test_page_endpoints(prj, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import webapp
    p, im, *_ = prj
    j, _ = _run(p, im, dict(mode="views"))
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    c = TestClient(webapp.create(str(tmp_path / "work"), project_dir=p.root))
    q = {"project": p.root}
    r = c.get("/api/project/projections/atlas", params=dict(q, job=j.name, page=0))
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    r = c.get("/api/project/projections/image", params=dict(q, job=j.name, i=5))
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert c.get("/api/project/projections/image", params=dict(q, job=j.name, i=6)).status_code == 404
    assert c.get("/api/project/projections/atlas", params=dict(q, job=im.name)).status_code == 400
    r = c.get("/api/project/templates", params=dict(q, job=j.id))
    assert r.status_code == 200 and r.json()["kind"] == "proj"


def test_settings_checked(prj):
    p, im, *_ = prj
    for bad in (dict(mode="grid"), dict(mask_mode="inside"), dict(sym="X3"), dict(mode="list"), dict(step_deg=0.0)):
        with pytest.raises(ValueError):
            jobs.new_job(p, "Projections", {"map": im.id}, bad)

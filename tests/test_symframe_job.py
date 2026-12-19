# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D symmetry_check through the job (needs a GPU, or CELERIS_DEVICE=cpu and patience): simulated D4 particles,
C1 start jobs whose maps are turned and moved off the box centre (their poses consistent with them), each half map
its own (independent noise):
  - D4 from the off-centre start: centred (moved), framed, the group kept, the shifts back to the simulated ones;
  - subgroups of that particle (C4, D2): their axes hold (the control is not a turn the particle has);
  - a single-map start (no half maps), a fixed solvent mask (MaskCreate job) and a static mask, Ewald auto (resolves
    off: centred);
  - a start map without the 4-fold (random blobs) at the same poses: two C1 iterations, that map centred and framed,
    D4 kept, the reported pose change small (against the framed start poses);
  - C3 asked of these particles, and D2 asked of C2 particles: the group imposed with a warning.

    pytest -q tests/test_symframe_job.py
"""
import os
import sys

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu, particlestore
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

sys.path.insert(0, os.path.dirname(__file__))
from test_subtract import _volume  # noqa: E402

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE = 48, 4.0, 1200, 1.2
DEFOCUS = (10000.0, 15000.0, 20000.0)
OFFSET = np.array([3.0, -2.0, 2.0])                  # voxels (x, y, z): the start map's symmetry centre
_r = np.random.default_rng(5)
UNIT = [(_r.uniform(4, 11), _r.uniform(-6, 6), _r.uniform(-7, 7), _r.uniform(1.2, 1.8), _r.uniform(0.7, 1.2))
        for _ in range(9)]


def _d4(blobs):
    out = []
    for x, y, z, s, a in blobs:
        for k in range(4):
            c, sn = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
            out.append((c * x - sn * y, sn * x + c * y, z, s, a))
            out.append((c * x + sn * y, sn * x - c * y, -z, s, a))     # the 2-fold about x: (x, -y, -z), turned
    return out


def _axis_rot(axis, deg):
    a = torch.tensor(axis, dtype=torch.float32)
    from celeris.symalign import _rotmat
    return _rotmat((a / a.norm())[None], np.radians(deg))[0]


@pytest.fixture(scope="module")
def sim(tmp_path_factory, request):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    from celeris.symalign import _rotated, move_to_centre
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("symframe")
    g = torch.Generator().manual_seed(3)
    if getattr(request, "param", "D4") == "C2":
        rng = np.random.default_rng(9)
        pts = [(rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(1, 1.6), 1.)
               for _ in range(45)]
        vt = _volume(pts + [(-x, -y, z, s, a) for x, y, z, s, a in pts], BOX)
    else:
        vt = _volume(_d4(UNIT), BOX)                 # D4 (4-fold on z, 2-fold on x), centred
    V = ab.Volume(BOX, dev)
    V.set_real(vt.to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 4.0
    mic = torch.arange(N) % len(DEFOCUS)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 4], ctf_p[:, 5] = 100.0, 1
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)
    c = ctf_2d(ctf_p.to(dev), Optics(300.0, 2.7, 0.1), fy, fx, BOX * APIX)
    e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None].to(dev) + fy[None, :, None] * t[:, 1, None, None].to(dev)))
    x = torch.fft.irfft2(V.project(A.to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu()
    x = (x / float(x.std()) + NOISE * torch.randn(x.shape, generator=g)).numpy()

    prj = Project(str(tmp / "prj"))
    particlestore.set_project_format(prj, "mrcs")
    movies = []
    for i in range(len(DEFOCUS)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=90.0,
                                     dark=True), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 300.0 * (k % 40), 300.0 + 300.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    half = (torch.randperm(N, generator=g) % 2).numpy()
    R0 = _axis_rot([0.4, 1.0, 0.3], 50.0)

    def start_job(label, vol_true, halves=True):
        """A C1 start: the map turned by R0 (poses A R0) and moved to OFFSET (shifts t - (A R0 c)_xy); its half maps
        the map plus independent noise (none: halves False)."""
        vr = _rotated(vol_true.to(dev), R0.to(dev)).cpu()
        vm, _ = move_to_centre(vr, -torch.tensor(OFFSET * APIX, dtype=torch.float32), APIX)
        A1 = A @ R0
        c_a = torch.tensor(OFFSET * APIX, dtype=torch.float32)
        t1 = t - (A1 @ c_a)[:, :2]
        st = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], label)
        rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A1))
        prj.table(st, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t1[:, 0].numpy(),
                                              shift_y_a=t1[:, 1].numpy(), half=half.astype(np.uint8),
                                              fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic.numpy() + mids[0])
        for nm in ("map_nomask", "map"):
            ab._save_mrc(st.out(f"{nm}.mrc"), vm, APIX)
        if halves:
            gg = torch.Generator().manual_seed(hash(label) % 1000)
            for nm in ("half1_unfil", "half2_unfil"):
                ab._save_mrc(st.out(f"{nm}.mrc"), vm + 0.05 * float(vm.std()) * torch.randn(vm.shape, generator=gg),
                             APIX)
        prj.set_status(st, "finished", dict(resolution_a=12.0, sym="C1"))
        return st
    good = start_job("start_c1_offcentre", vt)
    r = np.random.default_rng(9)
    junk = _volume([(r.uniform(-12, 12), r.uniform(-12, 12), r.uniform(-9, 9), r.uniform(1.5, 2.5), 1.0)
                    for _ in range(25)], BOX)
    bad = start_job("start_no_fourfold", junk)
    single = start_job("start_single_map", vt, halves=False)
    mj = prj.new_job("MaskCreate", dict(map=good.id), [good], "fixed_mask")
    c = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    z_, y_, x_ = torch.meshgrid(c, c, c, indexing="ij")
    d = torch.sqrt((x_ - OFFSET[0]) ** 2 + (y_ - OFFSET[1]) ** 2 + (z_ - OFFSET[2]) ** 2)
    ab._save_mrc(mj.out("mask.mrc"), (0.5 - 0.5 * torch.cos(np.pi * torch.clamp((20.0 - d) / 3.0, 0, 1))).float(),
                 APIX)
    prj.set_status(mj, "finished", {})
    return dict(prj=prj, ex=ex, good=good, bad=bad, single=single, mask=mj, t=t, uid=uid)


def _run(sim, start, sym="D4", log=lambda *a: None, **kw):
    from celeris import jobs
    s = jobs.Refine3DSettings(sym=sym, n_iter=3, res_start_a=12.0, drop_frac=0.0, local_reg=False, **kw)
    r = jobs.refine3d_job(sim["prj"], sim["ex"], start, start, s)
    summ = jobs.run_refine3d(sim["prj"], r, log=log)
    return summ, r


def _shift_error(sim, r):
    """Median distance (A) of the refined shifts from the simulated ones (the particle centred on its symmetry centre,
    every symmetry copy shares it)."""
    t = sim["prj"].table(r, "particles").read(["uid", "shift_x_a", "shift_y_a"])
    o = np.argsort(sim["uid"])
    k = o[np.searchsorted(sim["uid"][o], np.asarray(t["uid"]))]
    d = np.hypot(np.asarray(t["shift_x_a"]) - sim["t"][k, 0].numpy(), np.asarray(t["shift_y_a"]) - sim["t"][k, 1].numpy())
    return float(np.median(d))


def test_off_centre_c1_start_is_centred_and_framed(sim):
    summ, r = _run(sim, sim["good"])
    f = summ["symmetry_frame"]
    assert f["centre"]["moved"] and f["holds"] and "after_c1" not in f, f
    assert summ.get("sym", "D4") == "D4" and summ["resolution_a"] < 16, summ["resolution_a"]
    assert _shift_error(sim, r) < 2.0 * APIX


@pytest.mark.parametrize("sym", ["C4", "D2"])
def test_subgroups_of_the_particle_hold(sim, sym):
    summ, _ = _run(sim, sim["good"], sym=sym)
    f = summ["symmetry_frame"]
    assert f["holds"] and "after_c1" not in f and summ["sym"] == sym, (sym, f.get("note"))
    assert not any(f"{sym} frame check" in w for w in summ.get("warnings", []))


@pytest.mark.parametrize("case", ["single_map", "fixed_mask", "static_mask", "ewald_auto"])
def test_start_variants_are_centred(sim, case):
    kw = dict(fixed_mask=dict(mask=str(sim["mask"].id)), static_mask=dict(mask="static"),
              ewald_auto=dict(ewald="auto")).get(case, {})
    start = sim["single"] if case == "single_map" else sim["good"]
    summ, r = _run(sim, start, **kw)
    f = summ["symmetry_frame"]
    assert f["centre"].get("moved") and f["holds"], (case, f)
    assert summ["resolution_a"] < 16 and _shift_error(sim, r) < 2.0 * APIX, case


def test_start_without_the_fourfold_falls_back_and_keeps_the_group(sim):
    summ, r = _run(sim, sim["bad"])
    f = summ["symmetry_frame"]
    assert not f["holds"], f.get("note")
    assert f["after_c1"]["holds"], f["after_c1"]
    assert f.get("applied") is None and summ.get("sym", "D4") == "D4"
    assert summ["resolution_a"] < 16, summ["resolution_a"]
    # the pose change against the framed start poses: the poses were right, only the map was wrong
    assert summ["orientation_change_deg_median"] < 10, summ["orientation_change_deg_median"]
    assert _shift_error(sim, r) < 2.0 * APIX


def test_weak_cyclic_frame_keeps_the_group_with_a_warning(sim):
    summ, _ = _run(sim, sim["good"], sym="C3")
    f = summ["symmetry_frame"]
    assert not f["holds"] and not f["after_c1"]["holds"], f
    assert summ["sym"] == f["applied"] == "C3"
    assert any("C3 frame check" in w for w in summ["warnings"])


@pytest.mark.parametrize("sim", ["C2"], indirect=True)
def test_weak_perpendicular_axis_still_produces_a_d2_map(sim):
    import mrcfile
    from celeris.symalign import failed_axes

    lines = []
    summ, job = _run(sim, sim["good"], sym="D2", log=lines.append)
    f = summ["symmetry_frame"]
    assert failed_axes(f) == failed_axes(f["after_c1"]) == ["2-fold"]
    with mrcfile.open(job.find("map.mrc")) as m:
        v = m.data.copy()
    # A half-turn about each box axis, around pixel n // 2.
    for axes in ((0, 1), (1, 2), (0, 2)):
        mate = np.roll(np.flip(v, axes), (1, 1), axes)
        assert np.linalg.norm(v - mate) < 0.01 * np.linalg.norm(v)
    assert summ["sym"] == f["applied"] == "D2"
    assert f["rotation_deg"] == f["after_c1"]["rotation_deg"] > 0
    warning = next(w for w in summ["warnings"] if "D2 frame check" in w)
    assert any(warning in line and "warning" in line.lower() for line in lines)
    scores = f["after_c1"]["scores"]
    for key in ("C2 about its axis", "control: 75 deg about it", "2-fold perpendicular",
                "2-fold perpendicular, median over directions"):
        assert str(scores[key]) in warning
    assert "ab initio" in warning and "C1" in warning


@pytest.mark.parametrize("sim", ["C2"], indirect=True)
def test_initial_model_reports_a_weak_frame_in_the_job_summary(sim, monkeypatch):
    """Use the saved C1 map for the particle route's first stage, then run the frame search and D2 refinement."""
    import json
    from celeris import jobs

    monkeypatch.setenv("CELERIS_SGD", json.dumps(dict(start_map=str(sim["good"].find("map.mrc")))))
    monkeypatch.setenv("CELERIS_ABINIT", json.dumps(dict(n_iter=2, global_iters=0)))
    s = jobs.InitialModelSettings(sym="D2", max_particles=240, sgd_rounds=8, sgd_batch_start=80, sgd_batch_end=120,
                                  sgd_res_end_a=14.0, sgd_starts=1)
    job = jobs.initial_model_job(sim["prj"], sim["ex"], s)
    lines = []
    summ = jobs.run_initial_model(sim["prj"], job, log=lines.append)
    assert summ["sym"] == "D2"
    warning = next(w for w in summ["warnings"] if "D2 frame check" in w)
    assert "control" in warning and "2-fold" in warning and any(warning in line for line in lines)

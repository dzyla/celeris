# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A CtfRefine of one class passes on only that class's particles (params class_output), so every
later job takes that class - also with poses from another job (a SymExpand's rows of these particles only):

  - on a 3D classification of symmetry copies (rows (uid, copy)) the class of a particle is that of its best-fitting
    copy, as in the fit, and each particle goes on once; the summary says how many went on and why the others did not;
  - Project.particles, selected_copies, _posed_particles (poses from a SymExpand, or the classification's own),
    export.aligned_rows and validation.carried read only these particles / the class;
  - a CtfRefine made before class_output (no param) still passes every particle on, and is read so.

Simulated particles at known poses, a few hundred, CPU or GPU.

    CELERIS_DEVICE=cpu pytest -q tests/test_ctfrefine_class_output.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris.engine import TWO_PI, Optics

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

B, APIX, N = 48, 2.0, 240
OPTICS = Optics(300.0, 2.7, 0.1)
DEFOCUS = (12000.0, 16000.0)
RES = 6.0
CLS = 2                                     # the class refined (1-based)


def _atoms(n=150, seed=3):
    g = np.random.default_rng(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (4 * n, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:n] * 10
    for cx, cy, cz in pts:
        v += torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * 1.0 ** 2))
    return v


def _images(V, A, t, ctfp, dev):
    from celeris import optics as op
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kx, ky = fx[None, :].expand(B, -1).reshape(-1), fy[:, None].expand(-1, B // 2 + 1).reshape(-1)
    chi, env = op.ctf_phase(ctfp.to(dev), OPTICS, kx, ky, box_a)
    X = env * torch.sin(chi) * V.project(A.to(dev)).reshape(len(A), -1)
    tt = t.to(dev)
    X = X * torch.exp(-1j * TWO_PI / box_a * (kx * tt[:, 0, None] + ky * tt[:, 1, None]))
    return X.reshape(len(A), B, -1)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    """An extraction, a Class3D of two symmetry copies per particle (copy 1 fits better for every third particle; each
    copy its own class), its class maps, and a SymExpand of the same particles."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("ctfclass")
    g = torch.Generator().manual_seed(4)
    vol = _atoms().to(dev)
    V = ab.Volume(B, dev)
    V.set_real(vol)
    A = ab.euler_to_matrix(torch.rand(N, generator=g) * 360,
                           torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1)),
                           torch.rand(N, generator=g) * 360)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 2 * APIX
    mic = torch.arange(N) % len(DEFOCUS)
    ctfp = torch.zeros(N, 6)
    base = torch.tensor(DEFOCUS)[mic]
    ctfp[:, 0], ctfp[:, 1], ctfp[:, 2], ctfp[:, 5] = base + 100, base - 100, 30.0, 1.0
    x = torch.fft.irfft2(_images(V, A, t, ctfp, dev), s=(B, B), norm="forward").cpu()
    x = (x / float(x.std()) + 0.5 * torch.randn(x.shape, generator=g)).numpy()
    prj = Project(str(tmp / "prj"))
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
                           pp.CTFFit(DEFOCUS[i] + 100, DEFOCUS[i] - 100, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=B, out_apix=APIX, box_a_used=B * APIX, particle_a=40.0,
                                     dark=False), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 200.0 * (k % 15), 300.0 + 200.0 * (k // 15)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=B))
    half = (np.arange(N) % 2).astype(np.uint8)
    rr, tt_, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    rng = np.random.default_rng(7)
    cls = rng.integers(0, 2, (2, N)).astype(np.int16)          # each copy's class (0-based)
    fit = np.ones((2, N), np.float32)
    fit[1, np.arange(N) % 3 == 0] = 2.0                         # copy 1 fits better for every third particle
    best = np.where(fit[1] > fit[0], 1, 0)
    truth = np.sort(uid[cls[best, np.arange(N)] == CLS - 1])    # the particles whose best copy is in class CLS
    from celeris import class3d
    from celeris import jobspec
    ref = prj.new_job("ImportMap", {}, [], "start")             # (one start map: the classes share its frame, so
    prj.set_status(ref, "finished", {})                         # their poses may be pooled - mapframe)
    c3 = prj.new_job("Class3D", jobspec.params_of(class3d.Class3DSettings()) | dict(particles=ex.id, n_classes=2,
                                                                                   sym="C1", reference=ref.id),
                     [ex, ref], "copies")
    rows = dict(uid=np.r_[uid, uid], copy=np.r_[np.zeros(N), np.ones(N)].astype(np.int16), rot=np.r_[rr, rr],
                tilt=np.r_[tt_, tt_], psi=np.r_[pp_, pp_], shift_x_a=np.r_[t[:, 0].numpy(), t[:, 0].numpy()],
                shift_y_a=np.r_[t[:, 1].numpy(), t[:, 1].numpy()], half=np.r_[half, half], fit=np.r_[fit[0], fit[1]],
                cls=np.r_[cls[0], cls[1]])
    prj.table(c3, "particles").write(rows, np.r_[mic.numpy(), mic.numpy()] + mids[0])
    r = torch.arange(B, dtype=torch.float32) - B // 2
    zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
    mask = (0.5 + 0.5 * torch.cos(math.pi * ((torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2) - 16) / 4).clamp(0, 1)))
    import json
    table = []
    for k in (1, 2):
        pre = f"class{k:02d}_"
        for nm, v in (("half1_unfil.mrc", vol), ("half2_unfil.mrc", vol), ("map.mrc", vol), ("map_nomask.mrc", vol),
                      ("mask.mrc", mask)):
            ab._save_mrc(c3.out(pre + nm), v.cpu(), APIX)
        with open(c3.out(pre + "fsc.json"), "w", encoding="utf-8") as f:
            json.dump(dict(box_a=B * APIX, resolution_a=RES, curves=dict(corrected=[1.0] * (B // 2 + 1))), f)
        table.append(dict(cls=k, particles=int((rows["cls"] == k - 1).sum()), resolution_a=RES,
                          validation=dict(status="verified" if k == CLS else "unknown", summary=f"class {k}",
                                          lineage="L1", reasons=[])))
    prj.set_status(c3, "finished", dict(particles=N, rows=2 * N, classes=2, class_table=table, box=B, apix=APIX,
                                        validation=dict(status="unknown", summary="the job", lineage="L1",
                                                        reasons=[])))
    sx = prj.new_job("SymExpand", dict(poses=c3.id, particles=ex.id, sym="C2"), [ex, c3], "sx")
    prj.table(sx, "particles").write({k: v for k, v in rows.items() if k not in ("cls", "fit")},
                                     np.r_[mic.numpy(), mic.numpy()] + mids[0])
    prj.set_status(sx, "finished", dict(particles=N, rows=2 * N, copies=2))
    return dict(prj=prj, ex=ex, c3=c3, sx=sx, uid=uid, truth=truth)


def _settings():
    from celeris import ctfrefine as cr
    return cr.CtfRefineSettings(range_a=400.0, step_a=40.0, shrink=False, fit_tilt=False, fit_trefoil=False,
                                fit_mag=False, ewald_check=False, cls=CLS, gpus="auto")


@pytest.fixture(scope="module")
def runs(sim):
    """A CtfRefine of class CLS made now, and one made as before class_output (the same job without the param)."""
    from celeris import ctfrefine as cr
    prj = sim["prj"]
    new = cr.ctf_refine_job(prj, sim["c3"], _settings(), label="cls_new")
    assert new.params.get("class_output") is True
    cr.run_ctf_refine(prj, new, log=lambda *a: None)
    old = prj.new_job("CtfRefine", {k: v for k, v in new.params.items() if k != "class_output"},
                      [sim["c3"]], "cls_old")
    cr.run_ctf_refine(prj, old, log=lambda *a: None)
    return prj.job(new.id), prj.job(old.id)


def _uids(prj, j):
    return np.sort(np.asarray(prj.table(j, "particles").read(["uid"])["uid"], np.int64))


def test_class_output_holds_only_the_class(sim, runs):
    prj, truth = sim["prj"], sim["truth"]
    new, _ = runs
    assert 0 < len(truth) < N
    assert np.array_equal(_uids(prj, new), truth)                 # each particle once, those whose best copy is CLS
    s = prj.summary_of(new)
    assert s["particles"] == s["refined"] == len(truth)
    co = s["class_output"]
    assert co["cls"] == CLS and co["particles"] == len(truth) and co["input_particles"] == N
    assert co["other_classes"] == N - len(truth) and co["without_pose"] == 0 and co["expanded"]
    assert any("only its" in w for w in s.get("warnings") or [])
    p = prj.particles(new)
    assert np.array_equal(np.sort(p["uid"].to_numpy(np.int64)), truth)
    assert np.isfinite(np.asarray(prj.table(new, "particles").read(["ctf_delta_a"])["ctf_delta_a"])).all()


def test_old_job_passes_every_particle(sim, runs):
    prj, truth = sim["prj"], sim["truth"]
    new, old = runs
    assert np.array_equal(_uids(prj, old), np.sort(sim["uid"]))
    s = prj.summary_of(old)
    assert s["particles"] == N and s["refined"] == len(truth) and "class_output" not in s
    d = np.asarray(prj.table(old, "particles").read(["ctf_delta_a"])["ctf_delta_a"])
    assert int(np.isfinite(d).sum()) == len(truth)                # the others keep their defocus (NaN offset)
    # the fitted particles' values are the same in both
    tn = prj.table(new, "particles").read(["uid", "defocus_u"])
    to = prj.table(old, "particles").read(["uid", "defocus_u"])
    o = np.argsort(to["uid"])
    k = o[np.searchsorted(np.asarray(to["uid"])[o], tn["uid"])]
    assert np.allclose(np.asarray(to["defocus_u"])[k], tn["defocus_u"], atol=0.5)


def test_selected_copies_and_poses_from_a_symexpand(sim, runs):
    from celeris.jobs import _posed_particles, selected_copies
    prj, truth = sim["prj"], sim["truth"]
    new, old = runs
    kc = selected_copies(prj, new)
    assert set(np.unique(kc[0])) == set(truth) and len(kc[0]) == 2 * len(truth)
    assert len(selected_copies(prj, old)[0]) == 2 * N                   # as before: every copy of the classification
    for pj, want in ((new, truth), (old, np.sort(sim["uid"]))):
        for qj in (sim["sx"], sim["c3"]):
            lr = prj.new_job("LocalRefine", dict(particles=pj.id, poses=qj.id, sym="C1"), [pj, qj], "lr")
            src, poses, t0, half, n_dup, dist, img = _posed_particles(prj, lr, pj, qj, log=lambda *a: None,
                                                                    expand=True)
            u = np.asarray(poses["uid"], np.int64)
            assert np.array_equal(np.unique(u), want), (pj.name, qj.name)
            assert len(u) == 2 * len(want) and src.N == len(want)          # every copy of these particles, images once


def test_export_rows_and_validation(sim, runs):
    from celeris import validation as vl
    from celeris.export import aligned_rows
    prj, truth = sim["prj"], sim["truth"]
    new, old = runs
    pj, t, kind = aligned_rows(prj, new)
    assert kind == "3d" and np.array_equal(np.sort(np.asarray(t["uid"], np.int64)), truth)
    assert (np.asarray(t["cls"]) == CLS - 1).all()                        # the poses of the copy fitted, in the class
    _, t_old, _ = aligned_rows(prj, old)
    assert len(t_old["uid"]) == N
    c = vl.carried(prj, new)
    assert c["status"] == "verified" and c.get("cls") == CLS               # the class's own record
    assert vl.carried(prj, old)["status"] == "unknown"                     # the job's record, as before


def test_polish_of_a_class_gives_the_copies_of_its_particles(sim):
    """A Polish of one class already holds only that class's particles (polish._particles); the copies it gives a
    later job taking a SymExpand's poses are those particles' too (selected_copies)."""
    from celeris.jobs import selected_copies
    prj, truth = sim["prj"], sim["truth"]
    pol = prj.new_job("Polish", dict(refine=sim["c3"].id, particles=sim["ex"].id, cls=CLS), [sim["c3"]], "pol")
    prj.table(pol, "particles").write(dict(uid=truth, x_a=np.zeros(len(truth), np.float32),
                                           y_a=np.zeros(len(truth), np.float32)), np.ones(len(truth), np.uint32))
    prj.set_status(pol, "finished", dict(particles=len(truth)))
    kc = selected_copies(prj, pol)
    assert set(np.unique(kc[0])) == set(truth) and len(kc[0]) == 2 * len(truth)


@pytest.fixture(scope="module")
def expanded(sim):
    """Images per symmetry copy (as an expanded Subtract writes them: rows (uid, copy) in any order, each image its own
    constant, with the poses it was made at) and a Class3D of them at other poses."""
    prj, uid = sim["prj"], sim["uid"][:40]
    rows0 = prj.particles(sim["ex"], ["uid", "x_a", "y_a"]).set_index("uid").loc[uid]
    sub = prj.new_job("Subtract", dict(particles=sim["ex"].id, refine=sim["c3"].id,
                                        micrographs=sim["ex"].params["micrographs"]), [sim["ex"]], "sub")
    rng = np.random.default_rng(2)
    for mid in np.unique(rows0["movie_id"]):
        r = rows0[rows0["movie_id"] == mid]
        u, c = np.tile(r.index.to_numpy(np.int64), 2), np.repeat([0, 1], len(r))
        o = rng.permutation(len(u))
        u, c = u[o], c[o]
        val = np.searchsorted(np.sort(uid), u) + 100.0 * c
        x = np.ones((len(u), B, B), np.float32) * val[:, None, None].astype(np.float32)
        xy = r.loc[u, ["x_a", "y_a"]].to_numpy()
        prj.add_particles(sub, int(mid), xy, x, APIX, uid=u, pick_xy_a=xy,
                          columns=dict(copy=c.astype(np.float32), **{k: np.full(len(u), 7.0, np.float32) for k in (
                              "rot", "tilt", "psi", "shift_x_a", "shift_y_a")}))
    prj.consolidate(sub)
    prj.set_status(sub, "finished", dict(particles=len(uid), box=B))
    return dict(prj=prj, sub=sub, uid=np.sort(uid))


def test_corrected_images_are_those_of_the_copy(expanded, monkeypatch):
    """optics_images stacks on images per symmetry copy: each row's corrected image is its own copy's."""
    from celeris import ctfrefine as cr
    from celeris import optics, particlestore
    prj, sub, uid = expanded["prj"], expanded["sub"], expanded["uid"]
    t = prj.table(sub, "particles").read()
    want = (np.asarray(t["uid"], np.int64) % 2).astype(np.int64)                # one copy per particle, 0 or 1
    keep = np.asarray(t["copy"], np.int64) == want
    assert set(np.unique(want)) == {0, 1}
    tab = {k: np.asarray(v)[keep] for k, v in t.items()}
    job = prj.new_job("CtfRefine", dict(particles=sub.id, micrographs=sub.params["micrographs"]), [sub], "stacks")
    monkeypatch.setattr(optics, "correct_images", lambda x, *a, **k: x)
    sl = cr._write_corrected(prj, job, sub, tab, None, np.zeros(len(tab["uid"]), np.int64), lambda *a: None)
    prj.table(job, "particles").write({k: v for k, v in dict(tab, slice=sl).items() if k != "movie"}, tab["movie"])
    p = prj.particles(job, ["uid", "copy", "slice"])
    x = particlestore.read_rows(p["stack"].to_numpy(), p["slice"].to_numpy(np.int64), np.ones(len(p), np.float32),
                                np.arange(len(p)), B, prj.abs)
    assert np.allclose(x[:, 5, 5], np.searchsorted(uid, p["uid"].to_numpy()) + 100.0 * p["copy"].to_numpy())


@pytest.mark.parametrize("class_output", [True, False])
def test_export_takes_the_refined_poses_not_the_images_own(expanded, class_output):
    """The images' table has the poses it was subtracted at; the export of a CtfRefine writes the refinement's."""
    from celeris.export import aligned_rows
    prj, sub = expanded["prj"], expanded["sub"]
    t = prj.table(sub, "particles").read()
    u, c = np.asarray(t["uid"], np.int64), np.asarray(t["copy"], np.int64)
    c3 = prj.new_job("Class3D", dict(particles=sub.id, n_classes=2), [sub], "new_poses")
    q = dict(uid=u, copy=c, fit=c.astype(np.float32), cls=np.ones(len(u), np.int16), half=(u % 2).astype(np.uint8),
             **{k: (10.0 * i + c).astype(np.float32) for i, k in enumerate(("rot", "tilt", "psi", "shift_x_a", "shift_y_a"))})
    o = np.random.default_rng(1).permutation(len(u))
    prj.table(c3, "particles").write({k: v[o] for k, v in q.items()}, np.asarray(t["movie"])[o])
    prj.set_status(c3, "finished", dict(classes=2))
    k = c == 1 if class_output else np.ones(len(u), bool)                        # (copy 1 fits best: the one passed on)
    cj = prj.new_job("CtfRefine", dict(particles=sub.id, refine=c3.id, cls=2, **({"class_output": True} if class_output else {})),
                     [c3], "poses")
    prj.table(cj, "particles").write({n: np.asarray(v)[k] for n, v in t.items() if n != "movie"}, np.asarray(t["movie"])[k])
    prj.set_status(cj, "finished", {})
    _, r, kind = aligned_rows(prj, cj)
    assert kind == "3d" and len(r["uid"]) == k.sum()
    for i, n in enumerate(("rot", "tilt", "psi", "shift_x_a", "shift_y_a")):
        assert np.allclose(r[n], 10.0 * i + np.asarray(r["copy"])), n

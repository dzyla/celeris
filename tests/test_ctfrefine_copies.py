# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine without a class on images that are symmetry copies, each its own image (rows (uid, copy): an expanded
Subtract, SubParticles), refined per copy (a Refine3D / LocalRefine / Reconstruct of those images):

  - every copy's image is fitted at ITS OWN pose (the refinement holds one per (uid, copy)), not at its particle's
    best copy's pose;
  - every row gets its own fitted delta and keeps its own starting defocus (a SubParticles row's height correction).

Simulated: an asymmetric map, 2 copies per particle, copy 1 = the map at the pose turned 90 deg about x (a different
image), every image 250 A more underfocus than its table says, copy 1's table defocus 600 A above copy 0's (a height).

    CELERIS_DEVICE=cpu pytest -q -s tests/test_ctfrefine_copies.py
"""
import json
import math

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris.engine import TWO_PI, Optics

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

B, APIX, N = 96, 1.5, 200           # (a box that holds the CTF-delocalised signal)
OPTICS = Optics(300.0, 2.7, 0.1)
DEFOCUS = (6000.0, 8000.0)
HEIGHT = 600.0                              # copy 1's table defocus above copy 0's (A)
ERR = 250.0                                 # every image's true defocus minus its table's (A)
RES = 3.5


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
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("ctfcopies")
    g = torch.Generator().manual_seed(4)
    vol = _atoms().to(dev)
    V = ab.Volume(B, dev)
    V.set_real(vol)
    A0 = ab.euler_to_matrix(torch.rand(N, generator=g) * 360,
                            torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1)),
                            torch.rand(N, generator=g) * 360)
    Rx = torch.tensor([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])       # 90 deg about x: not a symmetry of the map
    A = torch.cat([A0, A0 @ Rx])                                          # rows: copy 0 of every particle, then copy 1
    t = (torch.rand(N, 2, generator=g) - 0.5) * 2 * APIX
    t = torch.cat([t, t])
    mic = (torch.arange(N) % len(DEFOCUS)).repeat(2)
    copy = np.r_[np.zeros(N), np.ones(N)].astype(np.int64)
    base = torch.tensor(DEFOCUS)[mic] + torch.as_tensor(copy * HEIGHT, dtype=torch.float32)   # the table's defocus
    tab_du, tab_dv = base + 100, base - 100
    ctfp = torch.zeros(2 * N, 6)
    ctfp[:, 0], ctfp[:, 1], ctfp[:, 2], ctfp[:, 5] = tab_du + ERR, tab_dv + ERR, 30.0, 1.0      # the images' truth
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
    xy_all = np.zeros((N, 2))
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic[:N].numpy() == i)
        k = np.arange(len(sel))
        xy_all[sel] = np.stack([300.0 + 200.0 * (k % 15), 300.0 + 200.0 * (k // 15)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy_all[sel], x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=B))
    half = (np.arange(N) % 2).astype(np.uint8)
    rr, tt_, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    fit = np.r_[np.full(N, 2.0), np.ones(N)].astype(np.float32)         # copy 0 is every particle's best copy
    r = torch.arange(B, dtype=torch.float32) - B // 2
    zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
    mask = (0.5 + 0.5 * torch.cos(math.pi * ((torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2) - 16) / 4).clamp(0, 1)))
    out = dict(prj=prj, ex=ex, uid=uid, tab_du=tab_du.numpy(), copy=copy)
    for kind in ("Subtract", "SubParticles"):
        # the images job: rows (uid, copy), each copy its own image, defocus per row - an expanded Subtract (no
        # re-centring) or a SubParticles job (its rows' defocus holds their height)
        keep = {k: ex.params[k] for k in ("micrographs", "box", "out_apix", "box_a_used", "particle_a", "dark")}
        params = (dict(particles=ex.id, poses=ex.id, source=ex.id, sym_expand="C2", subtract=False, **keep)
                  if kind == "Subtract" else dict(particles=ex.id, poses=ex.id, images=ex.id, group="C2", sym="C1",
                                                  **keep))
        ij = prj.new_job(kind, params, [ex], f"copies_{kind}")
        for i, mid in enumerate(mids):
            r = np.flatnonzero(mic.numpy() == i)                    # both copies of this micrograph in one write
            p = r % N
            prj.add_particles(ij, mid, xy_all[p], x[r], APIX, uid=uid[p], pick_xy_a=xy_all[p],
                              columns=dict(copy=copy[r].astype(np.float32), score=np.ones(len(r), np.float32),
                                           fit=fit[r], half=half[p], rot=rr[r], tilt=tt_[r], psi=pp_[r],
                                           shift_x_a=t[r, 0].numpy(), shift_y_a=t[r, 1].numpy(),
                                           defocus_u=tab_du[r].numpy(), defocus_v=tab_dv[r].numpy(),
                                           defocus_angle=np.full(len(r), 30.0, np.float32)))
        prj.consolidate(ij)
        prj.set_status(ij, "finished", dict(particles=N, images=2 * N, rows=2 * N, copies=2))
        # its refinement: one pose per (uid, copy), the map as both half maps
        rf = prj.new_job("Refine3D", dict(particles=ij.id, poses=ij.id, sym="C1"), [ij], f"refined_{kind}")
        prj.table(rf, "particles").write(dict(uid=np.r_[uid, uid], copy=copy.astype(np.int16), rot=rr, tilt=tt_,
                                              psi=pp_, shift_x_a=t[:, 0].numpy(), shift_y_a=t[:, 1].numpy(),
                                              half=np.r_[half, half], fit=fit, used=np.ones(2 * N, bool)),
                                         mic.numpy() + mids[0])
        for nm, v in (("half1_unfil.mrc", vol), ("half2_unfil.mrc", vol), ("map.mrc", vol), ("map_nomask.mrc", vol),
                      ("mask.mrc", mask)):
            ab._save_mrc(rf.out(nm), v.cpu(), APIX)
        with open(rf.out("fsc.json"), "w", encoding="utf-8") as f:
            json.dump(dict(box_a=B * APIX, resolution_a=RES, curves=dict(corrected=[1.0] * (B // 2 + 1))), f)
        prj.set_status(rf, "finished", dict(particles=2 * N, resolution_a=RES, fsc_solvent=[1.0] * (B // 2 + 1),
                                            box=B, apix=APIX))
        out[kind] = rf
    return out


def _report(sim, j):
    prj = sim["prj"]
    t = prj.table(j, "particles").read()
    cp = np.asarray(t["copy"]).astype(int)
    d = np.asarray(t["ctf_delta_a"], np.float64)
    gain = np.asarray(t["ctf_cc_gain"], np.float64)
    o = np.lexsort((sim["copy"], np.r_[sim["uid"], sim["uid"]]))
    truth = {(int(u), int(c)): float(v) for u, c, v in zip(np.r_[sim["uid"], sim["uid"]][o], sim["copy"][o],
                                                           sim["tab_du"][o] + ERR)}
    du_true = np.array([truth[(int(u), int(c))] for u, c in zip(t["uid"], cp)])
    err = np.asarray(t["defocus_u"], np.float64) - du_true
    rep = {}
    for k in (0, 1):
        m = cp == k
        f = np.isfinite(d[m])
        rep[k] = dict(rows=int(m.sum()), fitted=int(f.sum()),
                      delta_median=float(np.median(d[m][f])) if f.any() else None,
                      delta_within_100=float(np.mean(np.abs(d[m][f] - ERR) < 100)) if f.any() else None,
                      gain_median=float(np.nanmedian(gain[m])) if f.any() else None,
                      defocus_error_median=float(np.median(err[m])))
    return len(cp), rep


def _settings(**kw):
    from celeris import ctfrefine as cr
    return cr.CtfRefineSettings(**dict(dict(range_a=500.0, step_a=25.0, shrink=False, fit_tilt=False,
                                            fit_trefoil=False, fit_mag=False, ewald_check=False, gpus="auto"), **kw))


@pytest.mark.parametrize("kind", ["Subtract", "SubParticles"])
def test_every_copy_fitted_at_its_own_pose_and_written_to_its_own_row(sim, kind):
    from celeris import ctfrefine as cr
    prj = sim["prj"]
    j = cr.ctf_refine_job(prj, sim[kind], _settings(), label=f"copies_{kind}")
    lines = []
    cr.run_ctf_refine(prj, j, log=lines.append)
    n, rep = _report(sim, j)
    print(f"\n[test] {kind}: rows {n}; per copy: {rep}")
    print("[test] log: " + " | ".join(x for x in lines if "symmetry" in x or "copy" in x))
    assert n == 2 * N
    assert any("each copy fitted at its own pose" in x for x in lines), lines
    for k in (0, 1):
        assert rep[k]["fitted"] == N, rep                                 # every row its own fit
        # (per copy at its own pose: median delta 185 / 175 A, rows -65 / -75 A off the truth; before, 104 / 96 rows
        # fitted with the delta of another copy's image at the best copy's pose, copy 1's rows at copy 0's defocus:
        # -850 A off)
        assert abs(rep[k]["delta_median"] - ERR) < 100, rep
        assert abs(rep[k]["defocus_error_median"]) < 100, rep             # its own starting defocus + its own delta


def test_optics_and_ewald_fits_at_the_copies_own_poses(sim):
    """The beam-tilt / magnification fits and the Ewald check take the same per-copy poses: images simulated without
    aberrations fit none (a wrong pose for half the images would read as an optics gain), every row fitted."""
    from celeris import ctfrefine as cr
    prj = sim["prj"]
    j = cr.ctf_refine_job(prj, sim["Subtract"], _settings(fit_tilt=True, fit_mag=True, ewald_check=True),
                          label="copies_optics")
    summ = cr.run_ctf_refine(prj, j, log=lambda *a: None)
    n, rep = _report(sim, j)
    print(f"\n[test] optics: gain {summ.get('optics_fit_gain_pct')} %, beam tilt {summ.get('beam_tilt_mrad')} mrad, "
          f"ewald {(summ.get('ewald') or {}).get('text')}; per copy: {rep}")
    assert all(rep[k]["fitted"] == N for k in (0, 1)), rep
    assert (summ.get("optics_fit_gain_pct") or 0.0) < 1.0, summ.get("optics")
    assert "ewald" in summ and (summ["ewald"].get("arms") or {}), summ.get("ewald")


def test_one_class_of_copies_passes_on_the_copies_of_the_class(sim):
    """class_output on images that are symmetry copies (rows (uid, copy)): each copy in the class is fitted at its own
    pose and goes on as its own row; copies in the other class are not fitted and do not go on."""
    import torch as _t

    from celeris import abinitio as ab
    from celeris import class3d, jobspec
    from celeris import ctfrefine as cr
    prj, uid, cp = sim["prj"], sim["uid"], sim["copy"]
    rf = sim["Subtract"]
    ij = prj.job(rf.params["particles"])
    q = prj.table(rf, "particles").read()
    qu, qc = np.asarray(q["uid"], np.int64), np.asarray(q["copy"], np.int64)
    cls = ((qu + qc) % 2).astype(np.int16)                               # each particle: one copy in each class
    c3 = prj.new_job("Class3D", jobspec.params_of(class3d.Class3DSettings()) | dict(particles=ij.id, n_classes=2,
                                                                                   sym="C1"), [ij], "copies_cls")
    rows = {k: np.asarray(v) for k, v in q.items() if k != "movie"}
    rows["cls"] = cls
    prj.table(c3, "particles").write(rows, np.asarray(q["movie"]))
    from celeris.maputil import read_mrc
    vol, _ = read_mrc(rf.out("half1_unfil.mrc"))
    mask, _ = read_mrc(rf.out("mask.mrc"))
    table = []
    for k in (1, 2):
        pre = f"class{k:02d}_"
        for nm, v in (("half1_unfil.mrc", vol), ("half2_unfil.mrc", vol), ("map.mrc", vol), ("map_nomask.mrc", vol),
                      ("mask.mrc", mask)):
            ab._save_mrc(c3.out(pre + nm), _t.as_tensor(v), APIX)
        with open(c3.out(pre + "fsc.json"), "w", encoding="utf-8") as f:
            json.dump(dict(box_a=B * APIX, resolution_a=RES, curves=dict(corrected=[1.0] * (B // 2 + 1))), f)
        table.append(dict(cls=k, particles=int((cls == k - 1).sum()), resolution_a=RES))
    prj.set_status(c3, "finished", dict(particles=len(np.unique(qu)), rows=len(qu), classes=2, class_table=table,
                                        box=B, apix=APIX))
    j = cr.ctf_refine_job(prj, c3, _settings(cls=2), label="copies_one_class")
    assert j.params.get("class_output") is True
    summ = cr.run_ctf_refine(prj, j, log=lambda *a: None)
    t = prj.table(j, "particles").read()
    tu, tc = np.asarray(t["uid"], np.int64), np.asarray(t["copy"], np.int64)
    want = set(zip(qu[cls == 1].tolist(), qc[cls == 1].tolist()))
    assert set(zip(tu.tolist(), tc.tolist())) == want                    # the class's copies, each once
    assert np.isfinite(np.asarray(t["ctf_delta_a"], np.float64)).all()  # every one fitted
    co = summ["class_output"]
    assert co["images"] == len(want) and co["particles"] == len(np.unique(tu))
    assert "each copy in class 2 is fitted at its own pose" in co["text"]
    o = np.lexsort((cp, np.r_[uid, uid]))
    truth = {(int(u), int(c)): float(v) for u, c, v in zip(np.r_[uid, uid][o], cp[o], sim["tab_du"][o] + ERR)}
    err = np.asarray(t["defocus_u"], np.float64) - np.array([truth[(int(u), int(c))] for u, c in zip(tu, tc)])
    assert abs(float(np.median(err))) < 100, float(np.median(err))

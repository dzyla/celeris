# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reconstruct (reconstruct.py): a map from particles at given poses, no refinement, on a simulated particle
(a known map, known poses, CTF, shifts, noise; needs a GPU or CELERIS_DEVICE=cpu, ~1 min).

    - at the true poses (a refinement-like job holding them with half sets): the map matches the truth (FSC against
      it, correlation), the poses' halves are kept, the FSC set and the refinement files are written, every map input
      takes the job (jobinputs.HOLDS) and a Refine3D continues from it (each half from its own half map);
    - at random poses the map does not match (the comparison discriminates);
    - "job:class" of a 3D classification: only that class's particles; min_fit and random halves;
    - TemplateMatch-style poses (a picks job's particles table, shift 0, per-pick defocus): matched through an
      Extract job's picks, the per-pick defocus used (5000 A off: the FSC against the truth falls);
    - symmetry: a C2 reconstruction of the C1-simulated object is worse against the truth than C1.

    pytest -q tests/test_reconstruct.py
"""
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE = 64, 3.0, 2400, 2.0
DEFOCUS = (9000.0, 14000.0, 19000.0, 24000.0)
Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log


def _object(b, n=40, seed=3):
    rng = np.random.default_rng(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    k = 0
    while k < n:
        p = rng.uniform(-17, 17, 3)
        if np.linalg.norm(p) > 17:
            continue
        s, a = rng.uniform(1.2, 2.2), rng.uniform(0.6, 1.2)
        v += a * torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
        k += 1
    return v


def _poses_table(prj, job, uid, mic, A, t, half, fit, extra=None):
    rr, tt, pp = (v.numpy() for v in ab.matrix_to_euler(A))
    cols = dict(uid=uid, rot=rr, tilt=tt, psi=pp, shift_x_a=t[:, 0].numpy(), shift_y_a=t[:, 1].numpy(),
                half=half.astype(np.uint8), fit=fit.astype(np.float32), used=np.ones(len(uid), bool), **(extra or {}))
    prj.table(job, "particles").write(cols, mic)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("reconstruct")
    g = torch.Generator().manual_seed(5)
    truth = _object(BOX)
    V = ab.Volume(BOX, dev)
    V.set_real(truth.to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 8.0
    mic = torch.arange(N) % len(DEFOCUS)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 4], ctf_p[:, 5] = 150.0, 1
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)
    c = ctf_2d(ctf_p.to(dev), Optics(300.0, 2.7, 0.1), fy, fx, BOX * APIX)
    e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None].to(dev) + fy[None, :, None] * t[:, 1, None, None].to(dev)))
    x = torch.fft.irfft2(V.project(A.to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu()
    x = x / float(x.std())
    x = (x + NOISE * torch.randn(x.shape, generator=g)).numpy()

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
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=140.0,
                                     dark=True), [mc], "sim")
    uid = np.zeros(N, np.int64)
    xy = np.zeros((N, 2))
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy[sel] = np.stack([300.0 + 300.0 * (k % 40), 300.0 + 300.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy[sel], x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    movie = mic.numpy() + mids[0]
    half = (torch.randperm(N, generator=g) % 2).numpy()
    fit = np.where(np.arange(N) % 3 == 0, 2.0, 1.0)                        # a third with fit 2 (min_fit)
    tj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    _poses_table(prj, tj, uid, movie, A, t, half, fit)
    ab._save_mrc(tj.out("map_nomask.mrc"), truth, APIX)
    prj.set_status(tj, "finished", dict(resolution_a=8.0, sym="C1"))
    # random poses: the control
    rj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "random")
    R = ab.euler_to_matrix(torch.rand(N, generator=g) * 360 - 180,
                           torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1)),
                           torch.rand(N, generator=g) * 360 - 180)
    _poses_table(prj, rj, uid, movie, R, t, half, fit)
    prj.set_status(rj, "finished", dict(resolution_a=30.0, sym="C1"))
    # a 3D classification: class 2 = the particles of half 1 (its poses the true ones)
    cj = prj.new_job("Class3D", dict(particles=ex.id, poses=tj.id, sym="C1"), [ex, tj], "k2")
    _poses_table(prj, cj, uid, movie, A, t, half, fit, dict(cls=half.astype(np.int16)))
    for k in (1, 2):
        ab._save_mrc(cj.out(f"class{k:02d}_map_nomask.mrc"), truth, APIX)
    prj.set_status(cj, "finished", dict(classes=2, class_table=[dict(cls=1, particles=int((half == 0).sum())),
                                                                dict(cls=2, particles=int((half == 1).sum()))]))
    # template-matching style: the picks job's particles table (centres, shift 0 at the true centre), per-pick defocus
    tm = prj.new_job("TemplateMatch", dict(micrographs=mc.id, sym="C1", diameter_a=140.0, min_dist_frac=0.4), [mc], "tm")
    rr, tt_, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    df = ctf_p[:, 0].numpy().astype(np.float32)
    prj.table(tm, "particles").write(dict(uid=uid, x_a=(xy[:, 0] + t[:, 0].numpy()).astype(np.float32),
                                          y_a=(xy[:, 1] + t[:, 1].numpy()).astype(np.float32), rot=rr, tilt=tt_, psi=pp_,
                                          shift_x_a=np.zeros(N, np.float32), shift_y_a=np.zeros(N, np.float32),
                                          fit=(8 + fit).astype(np.float32), keep=np.ones(N, bool), defocus_u=df,
                                          defocus_v=df, defocus_angle=np.zeros(N, np.float32)), movie)
    ab._save_mrc(tm.out("map.mrc"), truth, APIX)
    prj.set_status(tm, "finished", dict(picks=N))
    tm_bad = prj.new_job("TemplateMatch", dict(micrographs=mc.id, sym="C1", diameter_a=140.0), [mc], "tm_bad_df")
    z = prj.table(tm, "particles").read()                                      # (rows as read: by micrograph)
    mv = np.asarray(z["movie"])
    z = {k: np.asarray(v) for k, v in z.items() if k != "movie"}
    z["defocus_u"] = z["defocus_v"] = (z["defocus_u"] + np.where(np.arange(N) % 2, 5000.0, -5000.0)).astype(np.float32)
    prj.table(tm_bad, "particles").write(z, mv)
    prj.set_status(tm_bad, "finished", dict(picks=N))
    return dict(prj=prj, ex=ex, truth=tj, random=rj, cls=cj, tm=tm, tm_bad=tm_bad, uid=uid, half=half, fit=fit,
                truth_map=truth)


def _run(sim, inputs, **settings):
    from celeris import jobs
    from celeris.reconstruct import run_reconstruct
    prj = sim["prj"]
    j = jobs.new_job(prj, "Reconstruct", inputs, dict(dict(sharpen=False), **settings))
    run_reconstruct(prj, j, log=Q)
    return prj.job(j.id), prj.summary_of(j)


@pytest.fixture(scope="module")
def at_truth(sim):
    return _run(sim, {"particles": sim["ex"].id, "poses": sim["truth"].id, "compare": sim["truth"].id})


def test_true_poses_reconstruct_the_map(sim, at_truth):
    from celeris import jobinputs as ji
    from celeris.maputil import read_mrc
    prj = sim["prj"]
    j, s = at_truth
    assert s["particles"] == N and s["halves"] == "poses" and s["poses"] == sim["truth"].name
    c = s["compare"]
    assert c["fsc05_a"] is not None and c["fsc05_a"] < 12.0, c                 # Nyquist 6 A
    assert c["corr_in_mask"] > 0.9, c
    assert s["resolution_solvent_mask_a"] < 12.0, s["resolution_solvent_mask_a"]
    for k in ("resolution_loose_a", "resolution_tight_a", "resolution_spherical_a", "fsc_set"):
        assert k in s, k
    for f in ("map.mrc", "map_nomask.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc", "fsc.json", "fsc.png",
              "compare_fsc.png", "map_views.png"):
        assert j.find(f), f
    m, ap = read_mrc(j.find("map_nomask.mrc"))
    assert ap == pytest.approx(APIX) and m.shape == (BOX,) * 3
    tab = prj.table(j, "particles").read()                                   # the poses' halves kept, by uid
    o = np.argsort(sim["uid"])
    hp = sim["half"][o[np.searchsorted(sim["uid"][o], tab["uid"])]]
    assert (np.asarray(tab["half"]) == hp).all()
    assert {"poses", "map", "halves"} <= ji.holds(prj, j)                    # a map / poses holder for every input
    for t, n in (("Refine3D", "reference"), ("Sharpen", "refine"), ("MaskCreate", "map"), ("CtfRefine", "refine")):
        assert j.id in {x["id"] for x in ji.candidates(prj, t, n)}, (t, n)


def test_sphere_resolution_is_the_soft_sphere_curves(sim, monkeypatch):
    """The summary's resolution_sphere_a is the 0.143 resolution of the job's soft-sphere curve (jobs.sphere_fsc:
    corrected, 1.2 x the particle radius). It was the uncorrected FSC in a sphere at the particle radius - the control
    the automatic mask is made at, which reads noisy maps too fine - reported next to that curve."""
    from celeris import jobs
    from celeris.maputil import resolution_from_fsc
    seen = []
    real = jobs.sphere_fsc

    def keep(h1, h2, diameter_a, apix):
        f = real(h1, h2, diameter_a, apix).clone()
        f[5:] = 0.0                     # a marked curve: it ends at shell 4, whatever the half maps hold
        seen.append((f.detach().cpu().numpy().copy(), int(h1.shape[-1]) * apix))
        return f

    from celeris import jobs_refine3d  # (split: patched where used)
    for _mod in (jobs, jobs_refine3d):
        monkeypatch.setattr(_mod, "sphere_fsc", keep)
    _, s = _run(sim, {"particles": sim["ex"].id, "poses": sim["truth"].id})
    assert seen
    f, box_a = seen[-1]
    assert round(float(resolution_from_fsc(f, box_a)), 2) == pytest.approx(round(box_a / 4, 2))
    assert s["resolution_sphere_a"] == pytest.approx(round(box_a / 4, 2))      # the curve's, not another sphere's
    assert s["resolution_solvent_mask_a"] < 0.5 * s["resolution_sphere_a"]     # (the maps resolve far finer)


def test_random_poses_do_not(sim, at_truth):
    j, s = _run(sim, {"particles": sim["ex"].id, "poses": sim["random"].id, "compare": sim["truth"].id})
    assert s["compare"]["corr_in_mask"] < 0.5 * at_truth[1]["compare"]["corr_in_mask"], s["compare"]
    assert s["resolution_solvent_mask_a"] > at_truth[1]["resolution_solvent_mask_a"] + 4


def test_class_subset_and_random_halves(sim, at_truth):
    j, s = _run(sim, {"particles": f"{sim['cls'].id}:2"})
    assert s["poses"] == sim["cls"].name and s["classes"] == [2]
    assert s["particles"] == int((sim["half"] == 1).sum())
    j2, s2 = _run(sim, {"particles": sim["ex"].id, "poses": sim["truth"].id}, min_fit=1.5, halves="random", seed=4)
    n = int((sim["fit"] >= 1.5).sum())
    assert s2["particles"] == n and s2["halves"] == "random"
    h = np.asarray(sim["prj"].table(j2, "particles").read(["half"])["half"])
    assert abs(int((h == 0).sum()) - n / 2) <= 1                              # a fresh split, balanced


def test_template_matching_poses_and_their_defocus(sim, at_truth):
    from celeris.reconstruct import default_poses
    prj = sim["prj"]
    j, s = _run(sim, {"particles": sim["ex"].id, "poses": sim["tm"].id, "compare": sim["truth"].id})
    assert s["particles"] == N and s["halves"] == "random"                   # (template matches carry no half sets)
    assert s["pose_defocus"]["abs_median_a"] == pytest.approx(0, abs=1)
    assert s["compare"]["corr_in_mask"] > at_truth[1]["compare"]["corr_in_mask"] - 0.03, s["compare"]
    jb, sb = _run(sim, {"particles": sim["ex"].id, "poses": sim["tm_bad"].id, "compare": sim["truth"].id})
    assert sb["pose_defocus"]["abs_median_a"] == pytest.approx(5000, abs=1)
    assert sb["compare"]["fsc05_a"] > s["compare"]["fsc05_a"] + 1.0, (sb["compare"], s["compare"])
    _, s0 = _run(sim, {"particles": sim["ex"].id, "poses": sim["tm_bad"].id, "compare": sim["truth"].id},
                 pose_defocus=False)                                         # the images' own (right) CTF
    assert s0["pose_defocus"] is None and s0["compare"]["fsc05_a"] < sb["compare"]["fsc05_a"] - 1.0
    prj.update_params(sim["ex"], picks=sim["tm"].id)                          # an Extract of template matches:
    try:                                                                      # its TemplateMatch job by default
        assert default_poses(prj, prj.job(sim["ex"].id)).id == sim["tm"].id
    finally:
        prj.update_params(sim["ex"], picks=None)


def test_symmetry_and_refine_from_it(sim, at_truth):
    from celeris import jobs
    _, s = _run(sim, {"particles": sim["ex"].id, "poses": sim["truth"].id, "compare": sim["truth"].id}, sym="C2")
    assert s["sym"] == "C2" and s["compare"]["corr_in_mask"] < at_truth[1]["compare"]["corr_in_mask"] - 0.1
    prj, rj = sim["prj"], at_truth[0]
    r = jobs.new_job(prj, "Refine3D", {"particles": rj.id}, dict(n_iter=1, sharpen=False, rescue_frac=0.0))
    assert r.params["poses"] == rj.id and r.params["particles"] == sim["ex"].id
    jobs.run_refine3d(prj, r, log=Q)
    sr = prj.summary_of(r)
    assert sr["start"] == "half maps" and sr["particles"] == N
    assert sr["orientation_change_deg_median"] < 3.0, sr["orientation_change_deg_median"]


def test_local_reg_halves(sim, at_truth, monkeypatch):
    """local_reg: each half regularised from its own map alone (the regulariser sees one half map per call, never the
    other), half1_lr / half2_lr closer to the truth than the plain halves, the FSC and map.mrc unchanged, and a
    Refine3D continued from the job starts each half set from its regularised half map and records local_reg."""
    from celeris import fscset, jobs, localreg
    from celeris.maputil import read_mrc
    seen = []
    lr0 = localreg.local_regularise

    def lr(x, *a, **k):
        seen.append((x, k.get("h")))
        return lr0(x, *a, **k)
    monkeypatch.setattr(localreg, "local_regularise", lr)
    prj = sim["prj"]
    j, s = _run(sim, {"particles": sim["ex"].id, "poses": sim["truth"].id, "compare": sim["truth"].id},
                local_reg=True, local_reg_power=1.0, local_reg_kappa=2.0, local_reg_noise="fsc")
    monkeypatch.undo()
    # local_reg's two calls, then the secondary regularised-halves FSC's two (fscset.regularised_halves): one half each
    assert len(seen) == 2 + 2 * fscset.regularised_on(), len(seen)
    assert all(seen[i][0] is not seen[i + 1][0] for i in range(0, len(seen), 2))
    assert s["local_reg"]["p05_a"] <= s["local_reg"]["p95_a"] and s["local_reg"]["noise"] == "fsc", s["local_reg"]
    for f in ("half1_lr.mrc", "half2_lr.mrc", "local_reg_res.mrc", "half1_unfil.mrc"):
        assert j.find(f), f
    p_, ps = at_truth
    assert s["resolution_solvent_mask_a"] == ps["resolution_solvent_mask_a"]
    truth = sim["truth_map"].numpy()

    def cc(a):
        a, b = a - a.mean(), truth - truth.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    for h in (1, 2):
        reg, plain = read_mrc(j.find(f"half{h}_lr.mrc"))[0], read_mrc(j.find(f"half{h}_unfil.mrc"))[0]
        assert cc(reg) > cc(plain) + 0.01, (h, cc(reg), cc(plain))
    assert jobs.start_half_files(j) == (j.find("half1_lr.mrc"), j.find("half2_lr.mrc"))
    assert jobs.regularised_halves(j) == "locally regularised "
    r = jobs.new_job(prj, "Refine3D", {"particles": j.id},
                     dict(n_iter=3, sharpen=False, rescue_frac=0.0, local_reg=True, local_reg_noise="fsc",
                          noise_groups="micrograph", local_reg_gain="hard", local_reg_mask_floor=0.5))
    jobs.run_refine3d(prj, r, log=Q)
    sr = prj.summary_of(r)
    assert sr["start"] == "half maps"
    assert sr["validation"]["status"] != "compromised", sr["validation"]
    assert sr["orientation_change_deg_median"] < 3.0, sr["orientation_change_deg_median"]
    assert sr["local_reg"]["iterations"] and sr["local_reg"]["noise"] == "fsc", sr["local_reg"]
    old = jobs.new_job(prj, "Refine3D", {"particles": j.id}, dict(nu=True, nu_shift=1))    # a script written before
    assert old.params["local_reg"] is True and not any(k == "nu" or k.startswith("nu_") for k in old.params)


def test_soft_final_iteration(sim, at_truth):
    """soft_final 1: one soft-insertion iteration from the hard reconstruction's half maps; the map stays as good, the
    poses written are the input's."""
    prj = sim["prj"]
    j, s = _run(sim, {"particles": sim["ex"].id, "poses": sim["truth"].id, "compare": sim["truth"].id}, soft_final=1)
    assert s["soft_final"]["iterations"] == 1 and s["soft_final"]["mass"] > 0.9, s.get("soft_final")
    assert s["compare"]["corr_in_mask"] > 0.9, s["compare"]
    assert s["resolution_solvent_mask_a"] < 12.0
    t0 = prj.table(at_truth[0], "particles").read()
    t1 = prj.table(j, "particles").read()
    assert np.allclose(np.asarray(t0["rot"]), np.asarray(t1["rot"])) and np.allclose(np.asarray(t0["psi"]), np.asarray(t1["psi"]))
    from celeris import jobs                       # what the run switched off silently: refused when made
    with pytest.raises(ValueError, match="soft_final cannot run with wiener"):
        jobs.new_job(prj, "Reconstruct", {"particles": sim["ex"].id, "poses": sim["truth"].id},
                     dict(soft_final=1, wiener=0.5))


def test_refinement_map_nomask_is_unmasked(sim, at_truth):
    """A dynamic-mask Refine3D's map_nomask.mrc is the final map before its solvent mask (refine_particles'
    last_maps_nomask: density outside the mask kept, only the particle sphere's window), and map.mrc is that map x
    mask.mrc - masked once, not the map x the refinement's mask x the mask again (squared edges, zeros outside)."""
    from celeris import jobs
    from celeris.maputil import read_mrc
    prj, rj = sim["prj"], at_truth[0]
    r = jobs.new_job(prj, "Refine3D", {"particles": rj.id}, dict(n_iter=2, sharpen=False, rescue_frac=0.0, mask="auto"))
    jobs.run_refine3d(prj, r, log=Q)
    r = prj.job(r.id)
    nm, mk, mp = (read_mrc(r.find(f))[0] for f in ("map_nomask.mrc", "mask.mrc", "map.mrc"))
    out = mk <= 1e-6
    assert 0.2 < out.mean() < 0.99, out.mean()                        # a solvent mask, not the box
    assert (np.abs(nm[out]) > 0).mean() > 0.2, (np.abs(nm[out]) > 0).mean()   # density / noise outside it kept
    np.testing.assert_allclose(mp, nm * mk, rtol=1e-5, atol=1e-6 * float(np.abs(nm).max()))


def test_particle_weights_end_to_end(sim, at_truth):
    """Reconstruct particle_weights at the true poses: a fit per half set (quarter maps in the poses job's mask or the
    sphere), the B column in the table, the summary's distribution, no defocus columns for the weights alone, and a
    map as good as the plain one on these alike particles."""
    prj = sim["prj"]
    j, s = _run(sim, {"particles": sim["ex"].id, "poses": sim["truth"].id, "compare": sim["truth"].id},
                particle_weights=True)
    pw = s["particle_weights"]
    assert "applied" not in pw, pw
    assert pw["n"] == N and len(pw["halves"]) == 2 and pw["mask"], pw
    assert pw["w_range"][0] <= pw["w_quantiles"][0] <= pw["w_quantiles"][2] <= pw["w_range"][1] <= pw["w_cap"] + 1e-6
    tab = prj.table(j, "particles").read()
    assert "weight_b" in tab and np.isfinite(np.asarray(tab["weight_b"])).all()
    assert "defocus_u" not in tab
    assert s["compare"]["corr_in_mask"] > at_truth[1]["compare"]["corr_in_mask"] - 0.02, s["compare"]


def _capped_session(monkeypatch, seen):
    """jobs.session_3d as it is, the footprint it was given recorded and its Classifier2D marked as if the loader had
    lowered the working box to fit the GPU (engine.fit_working_box acts only on a GPU)."""
    from celeris import jobs
    s3 = jobs.session_3d

    def wrapped(*a, **k):
        seen.append(k.get("footprint"))
        ses, clf, info = s3(*a, **k)
        clf.box_capped = (clf.bmax + 8, clf.bmax, 1.5)
        return ses, clf, info
    from celeris import jobs_initial, jobs_hetero  # (split: patched where used)
    for _mod in (jobs, jobs_initial, jobs_hetero):
        monkeypatch.setattr(_mod, "session_3d", wrapped)


def test_box_capped_in_the_summaries(sim, at_truth, monkeypatch):
    """A working box lowered to fit the GPU is in the job's summary (key box_capped and a warning): Reconstruct had it
    only in its log, Refine3D lost it (its Classifier2D was let go before the summary read it: EMPIAR-10216 Refine3D
    046 worked at 546 of 640 px with no warning). Reconstruct asks for its own memory footprint, not a refinement's
    with local regularisation, and records its GPU peak beside refine_peak's estimate."""
    from celeris import jobs
    seen = []
    _capped_session(monkeypatch, seen)
    j, s = _run(sim, {"particles": sim["ex"].id, "poses": sim["truth"].id})
    assert seen[-1] == dict(local_reg=False), seen
    assert s["box_capped"] == dict(box=BOX + 8, working_box=BOX, gpu_gb=1.5, nyquist_a=round(2 * APIX, 3)), s["box_capped"]
    assert any(f"{BOX} px instead of the particles' {BOX + 8} px" in w for w in s["warnings"]), s["warnings"]
    assert s["gpu_peak_gb"] >= 0 and s["gpu_peak_estimate_gb"] > 0
    prj, rj = sim["prj"], at_truth[0]
    r = jobs.new_job(prj, "Refine3D", {"particles": rj.id}, dict(n_iter=1, sharpen=False, rescue_frac=0.0))
    jobs.run_refine3d(prj, r, log=Q)
    assert seen[-1] is None                       # (a refinement: the default footprint, local regularisation counted)
    sr = prj.summary_of(r)
    assert sr["box_capped"]["working_box"] == BOX and any("instead of the particles'" in w for w in sr["warnings"])


def test_fixed_pose_footprint_keeps_the_box():
    """The footprint session_3d plans the working box with: a fixed-pose job's own (Reconstruct, ParticleCurve: one
    model at pad 1 without local regularisation; Sieve: SIEVE_SHARE of it) - EMPIAR-10216's 640 px particles at 0.7755
    A/px keep their box in the 27 GB a 32 GB card plans with, where a refinement's footprint lowers it to 604 px."""
    from types import SimpleNamespace
    from celeris import jobs
    from celeris.abinitio import REFINE_FIXED, REFINE_PADS, SIEVE_SHARE, refine_peak
    from celeris.engine import fit_working_box
    got = {}

    def fake(project, job, src, d, r, g, log, **k):
        got.update(k)
        clf = SimpleNamespace(_wait_loaded=lambda n: None, N=1)
        return SimpleNamespace(clf=clf), {}
    mp = pytest.MonkeyPatch()
    from celeris import jobs_sources, jobs_class2d, jobs_initial  # (split: patched where used)
    for _mod in (jobs, jobs_sources, jobs_class2d, jobs_initial):
        mp.setattr(_mod, "_session", fake)
    from celeris import jobs_sources  # (split: patched where used)
    for _mod in (jobs, jobs_sources):
        mp.setattr(_mod, "decide_contrast", lambda *a, **k: False)
    job = SimpleNamespace(params={})
    per = {}
    try:
        for name, fp in (("refine", None), ("reconstruct", dict(local_reg=False)),
                         ("sieve", dict(local_reg=False, share=SIEVE_SHARE))):
            jobs.session_3d(None, job, None, 100.0, 2.0, "auto", print, footprint=fp)
            per[name] = got["fit_box_b3"]
            assert got["fit_box_gb"] == REFINE_FIXED / 1e9
        jobs.session_3d(None, job, None, 100.0, 2.0, "auto", print, footprint=dict(local_reg=False, min_b3=500.0))
        per["floor"] = got["fit_box_b3"]
    finally:
        mp.undo()
    from celeris.pweights import PEAK_B3
    from celeris.reconstruct import ReconstructSettings, _footprint
    assert per["floor"] == 500.0                     # another phase's larger peak (min_b3) sets the plan
    assert _footprint(ReconstructSettings()) == dict(local_reg=False)
    assert _footprint(ReconstructSettings(particle_weights=True)) == dict(local_reg=False, min_b3=PEAK_B3)
    assert per["refine"] == pytest.approx((refine_peak(256, 1, REFINE_PADS[-1], local_reg=True) - REFINE_FIXED) / 256 ** 3)
    assert per["reconstruct"] < per["refine"] < per["sieve"]
    free = 27.0e9
    assert fit_working_box(640, per["refine"], REFINE_FIXED / 1e9, free) == 604
    assert fit_working_box(640, per["reconstruct"], REFINE_FIXED / 1e9, free) == 640
    assert refine_peak(640, 1, REFINE_PADS[-1]) < free                       # its own pad rule agrees: pad 1 fits


@pytest.mark.parametrize("bp", [56, 57])
def test_box_px_is_the_working_box(sim, at_truth, bp):
    """box_px is the maps' box itself (EMPIAR-10216: box_px 546 gave 550 px, the loader's 4 px margin added)."""
    j, s = _run(sim, {"particles": sim["ex"].id, "poses": sim["truth"].id}, box_px=bp)
    assert s["box"] == 56 and s["apix"] == pytest.approx(BOX * APIX / 56, abs=1e-4), (s["box"], s["apix"])


def test_out_of_memory_at_pad_2_reconstructs_at_pad_1_without_its_shells_grid(sim, at_truth, monkeypatch):
    """Out of GPU memory back-projecting at pad 2: reconstructed again at pad 1 (summary memory_fallback), and the
    pad-2 attempt's cached int32 shells grid (abinitio._shells: 4 GiB at box 512) is not held into the retry."""
    from celeris import reconstruct as rc
    real, seen = rc.backproject, []

    def backproject(*a, pad=2, **k):
        if pad == 2 and not seen:
            ab._shells(32, 2, "cpu")                    # (the grid a pad-2 attempt caches)
            seen.append("pad 2")
            raise gpu.OutOfMemoryError("CUDA out of memory (injected at pad 2)")
        if pad == 1 and len(seen) == 1:
            seen.append((32, 2, "cpu") in ab._SHELLS)
        return real(*a, pad=pad, **k)
    monkeypatch.setattr(rc, "backproject", backproject)
    j, s = _run(sim, {"particles": sim["ex"].id, "poses": sim["truth"].id})
    assert seen == ["pad 2", False], seen
    assert [f["step"] for f in s["memory_fallback"]] == ["pad 1"], s.get("memory_fallback")
    assert s["resolution_solvent_mask_a"] < 12.0


def test_scales_of_the_poses_are_kept_in_its_table(sim, at_truth):
    """The poses job's per-particle contrast scale (particle_scale) enters the reconstruction; the job's particle table
    holds the scales it used, so a Reconstruct at its poses remakes its map. They were left out: the second
    reconstruction ran at scale 1 and gave another map."""
    from celeris.maputil import read_mrc
    prj = sim["prj"]
    z = prj.table(sim["truth"], "particles").read()
    mv = np.asarray(z["movie"])
    z = {k: np.asarray(v) for k, v in z.items() if k != "movie"}
    z["scale"] = np.where(np.arange(len(mv)) % 2, 0.6, 1.6).astype(np.float32)
    sj = prj.new_job("Refine3D", dict(particles=sim["ex"].id, sym="C1"), [sim["ex"]], "scaled")
    prj.table(sj, "particles").write(z, mv)
    prj.set_status(sj, "finished", dict(resolution_a=8.0, sym="C1"))
    j1, _ = _run(sim, {"particles": sim["ex"].id, "poses": sj.id})
    t1 = prj.table(j1, "particles").read()
    o = {u: s for u, s in zip(z["uid"], z["scale"])}
    assert "scale" in t1 and np.allclose(np.asarray(t1["scale"]), [o[u] for u in np.asarray(t1["uid"])])
    j2, _ = _run(sim, {"particles": sim["ex"].id, "poses": j1.id})
    m1, _ = read_mrc(j1.find("half1_unfil.mrc"))
    m2, _ = read_mrc(j2.find("half1_unfil.mrc"))
    assert np.allclose(m1, m2, rtol=1e-4, atol=1e-5 * float(np.abs(m1).max()))


def test_soft_pass_releases_the_hard_volumes_before_refining(monkeypatch):
    """soft_final: _soft_pass set its own name for the hard reconstruction's volumes to None, but the caller's list
    still held both spectra and accumulators while refine_particles allocated its own (~224 b^3 bytes at pad 2: 10 GB
    at box 360). They are released before the refinement starts."""
    import gc
    import types
    import weakref

    from celeris import reconstruct as rc
    dev = torch.device("cpu")
    vols = [ab.Volume(16, dev), ab.Volume(16, dev)]
    for v in vols:
        v.set_real(torch.randn(16, 16, 16))
    del v
    refs = [weakref.ref(v) for v in vols]
    seen = {}

    def fake_refine(*a, **kw):
        gc.collect()
        seen["alive"] = [r() is not None for r in refs]
        return None, None, None, None, None, None, [(ab.Volume(16, dev), ab.Volume(16, dev))]
    monkeypatch.setattr(ab, "refine_particles", fake_refine)
    s = types.SimpleNamespace(soft_step_deg=0.5, particle_scale=False, regulariser="fixed")
    out, _ = rc._soft_pass(None, torch.arange(4), torch.eye(3).repeat(4, 1, 1), torch.zeros(4, 2), np.zeros(4),
                           "C1", 16, 2, vols, lambda h1, h2: (torch.ones(16, 16, 16), None), 32.0, s, lambda *a: None)
    assert seen["alive"] == [False, False] and vols == []

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Symmetry expansion as a job (SymExpand) on a simulated C2 particle with flexible subunits (needs a CUDA GPU).

A small rigid core on the 2-fold axis carries two copies of one subunit, related by the 2-fold; each subunit turns
about its own hinge by an independent random rotation in every particle (up to 25 deg), so the C2 consensus blurs
both. Then:
  - SymExpand C2 of the consensus: one row per (uid, copy), copy k at A S_k, the particle's shift and half; RELION
    export like relion_particle_symmetry_expand; C1 refused;
  - LocalRefine on the expansion (no subtraction), focused on subunit 0: copy 0 looks at subunit 0, copy 1 at
    subunit 1 (both in the mask's frame) - each image loaded once, the subunit better than in the consensus;
  - Subtract on the SymExpand job = Subtract with its own sym_expand (same images); Class3D on the SymExpand job =
    Class3D with sym_expand (same rows and classes); Refine3D takes the expansion too.

    pytest -q tests/test_symexpand.py
"""
import os
import sys

import numpy as np
import pytest
from celeris import particlestore
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

sys.path.insert(0, os.path.dirname(__file__))
from test_subtract import _rand_rot, _rel_err, _volume  # noqa: E402

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, N, NOISE = 64, 3.0, 1600, 1.5
C_U, HINGE = np.array([14.0, 0, 0]), np.array([4.0, 0, 0])              # subunit 0 centre, its hinge (voxels x y z)
_r = np.random.default_rng(11)
BLOBS_U = [tuple(C_U + _r.uniform(-5.0, 5.0, 3)) + (_r.uniform(0.7, 1.1), _r.uniform(0.8, 1.3)) for _ in range(16)]
CORE = [tuple(_r.uniform(-3.5, 3.5, 3)) + (_r.uniform(0.9, 1.3), _r.uniform(0.6, 1.0)) for _ in range(5)]
MAX_TURN, ENVELOPE_B = 25.0, 200.0
DEFOCUS = (9000.0, 14000.0, 19000.0, 24000.0)
S1 = ab.symmetry_ops("C2")[1]                                             # the 2-fold (about z)


def _rot_blobs(blobs, R):
    out = []
    for x, y, z, s, a in blobs:
        p = R @ torch.tensor([x, y, z], dtype=torch.float32)
        out.append((float(p[0]), float(p[1]), float(p[2]), s, a))
    return out


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import jobs
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("symexpand")
    g = torch.Generator().manual_seed(9)
    core = CORE + _rot_blobs(CORE, S1)                                   # C2-symmetric core
    VU, VC = ab.Volume(BOX, dev), ab.Volume(BOX, dev)
    VU.set_real(_volume(BLOBS_U).to(dev))
    VC.set_real(_volume(core).to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 6.0
    h = torch.tensor(HINGE, dtype=torch.float32) * APIX
    Rk = [_rand_rot(N, MAX_TURN, g), _rand_rot(N, MAX_TURN, g)]          # subunit k about its hinge
    Sk = [torch.eye(3), S1]
    # subunit k at rest is S_k U; turned: S_k (R x + h - R h) -> pose A S_k R, shift t + (A S_k (h - R h))_xy
    A_true = [A @ Sk[k] @ Rk[k] for k in (0, 1)]
    t_true = [t + (A @ Sk[k] @ (h[None, :, None] - Rk[k] @ h[None, :, None]))[:, :2, 0] for k in (0, 1)]
    mic = torch.arange(N) % len(DEFOCUS)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 4], ctf_p[:, 5] = ENVELOPE_B, 1
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)

    def img(V, A_, t_):
        c = ctf_2d(ctf_p.to(dev), optics, fy, fx, BOX * APIX)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t_[:, 0, None, None].to(dev) + fy[None, :, None] * t_[:, 1, None, None].to(dev)))
        return torch.fft.irfft2(V.project(A_.to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu()
    x = img(VC, A, t) + img(VU, A_true[0], t_true[0]) + img(VU, A_true[1], t_true[1])
    x = x / float(x.std())
    x = (x + NOISE * torch.randn(x.shape, generator=g)).numpy()

    prj = Project(str(tmp / "prj"))
    particlestore.set_project_format(prj, "mrcs")      # (the images are read back with mrcfile below)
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
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=120.0,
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
    st = prj.new_job("Refine3D", dict(particles=ex.id, sym="C2"), [ex], "truth_rest")
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(st, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic.numpy() + mids[0])
    rest = _volume(core) + _volume(BLOBS_U) + _volume(_rot_blobs(BLOBS_U, S1))
    ab._save_mrc(st.out("map_nomask.mrc"), rest, APIX)
    prj.set_status(st, "finished", dict(resolution_a=12.0))
    cons = jobs.refine3d_job(prj, ex, st, st, jobs.Refine3DSettings(sym="C2", n_iter=4, res_start_a=12.0, drop_frac=0.0))
    jobs.run_refine3d(prj, cons, log=lambda *a: None)
    mj = prj.new_job("MaskCreate", dict(map=cons.id), [cons], "subunit0")
    rgrid = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    z_, y_, x_ = torch.meshgrid(rgrid, rgrid, rgrid, indexing="ij")
    d = torch.sqrt((x_ - C_U[0]) ** 2 + y_ ** 2 + z_ ** 2)
    mask = torch.clamp((10.5 - d) / 2.5, 0, 1)
    mask = 0.5 - 0.5 * torch.cos(np.pi * mask)
    ab._save_mrc(mj.out("mask.mrc"), mask, APIX)
    prj.set_status(mj, "finished", {})
    return dict(prj=prj, ex=ex, cons=cons, mask=mj, mask_vol=mask, uid=uid, half=half, A_true=A_true)


def _by_uid(uid_all, uids):
    o = np.argsort(uid_all)
    return o[np.searchsorted(uid_all[o], uids)]


def _A(t):
    return ab.euler_to_matrix(torch.tensor(t["rot"]), torch.tensor(t["tilt"]), torch.tensor(t["psi"]))


def test_symexpand_rows_and_export(sim):
    import pandas as pd
    from celeris import export, jobs
    from celeris.star import read_star
    from celeris.symexpand import SymExpandSettings, run_symexpand, symexpand_job
    prj, cons = sim["prj"], sim["cons"]
    with pytest.raises(ValueError, match="nothing to expand"):
        symexpand_job(prj, cons, None, SymExpandSettings(sym="C1"))
    with pytest.raises(ValueError, match="applied only when you state it"):
        symexpand_job(prj, cons, None, SymExpandSettings())
    se = jobs.new_job(prj, "SymExpand", {"poses": cons.id}, {"sym": "C2"})
    summ = run_symexpand(prj, se, log=lambda *a: None)
    sim["se"] = se
    assert summ["particles"] == N and summ["copies"] == 2 and summ["rows"] == 2 * N and se.find("symexpand.png")
    assert prj.aligned_particles(se).id == sim["ex"].id
    t = prj.table(se, "particles").read()
    c = prj.table(cons, "particles").read()
    assert sorted(set(t["copy"].astype(int))) == [0, 1] and len(np.unique(t["uid"])) == N
    i = _by_uid(c["uid"], t["uid"])
    A_c = _A(c)[i]
    S = ab.symmetry_ops("C2")[torch.as_tensor(t["copy"].astype(np.int64))]
    assert torch.allclose(_A(t), A_c @ S, atol=1e-4)                     # copy k at A S_k
    assert np.allclose(t["shift_x_a"], c["shift_x_a"][i]) and np.array_equal(t["half"], c["half"][i])
    # RELION export: a row per copy, the particle's image, the expanded angles, origin = -shift, subset = half + 1
    path = export.export(prj, se, "relion")
    b = read_star(path)
    df = b["particles"] if isinstance(b, dict) else b
    assert len(df) == 2 * N and set(df["celCopy"].astype(int)) == {0, 1}
    names = df.groupby(df.index // 2)["rlnImageName"].nunique()
    assert (names == 1).all()                                            # copies of a particle share its image
    o = np.lexsort((t["copy"], i))
    assert np.allclose(df["rlnAngleTilt"].astype(float), t["tilt"][o], atol=1e-3)
    assert np.allclose(df["rlnOriginXAngst"].astype(float), -t["shift_x_a"][o], atol=1e-3)
    assert set(df["rlnRandomSubset"].astype(int)) == {1, 2}
    assert isinstance(df, pd.DataFrame)


def test_local_refine_on_expansion(sim):
    from celeris.subtract import LocalRefineSettings, local_refine_job, run_local_refine
    prj = sim["prj"]
    if "se" not in sim:
        pytest.skip("needs the SymExpand job")
    lj = local_refine_job(prj, sim["ex"], sim["se"], sim["mask"], None,
                          LocalRefineSettings(n_iter=8, drop_frac=0.0, max_angle_deg=30.0, prior_angle_deg=10.0,
                                              prior_shift_a=3.3))      # subunits turn up to 25 deg
    summ = run_local_refine(prj, lj, log=lambda *a: None)
    n_used = summ["particles"] // 2
    assert summ["images"] == n_used and summ["particles"] == 2 * n_used >= 2 * N - 20     # n images, 2n rows
    t = prj.table(lj, "particles").read()
    assert sorted(set(t["copy"].astype(int))) == [0, 1]
    i = _by_uid(sim["uid"], t["uid"])
    assert np.array_equal(t["half"].astype(int), sim["half"][i])
    k = t["copy"].astype(np.int64)
    A_true = torch.stack([sim["A_true"][0], sim["A_true"][1]])[torch.as_tensor(k), torch.as_tensor(i)]
    se = prj.table(sim["se"], "particles").read()
    j = np.lexsort((se["copy"], se["uid"]))
    o = np.lexsort((t["copy"], t["uid"]))
    e_loc = _rel_err(_A(t)[o], A_true[o])
    e_cons = _rel_err(_A(se)[j], A_true[o])
    print(f"\n[test] expanded C2 subunit: focused resolution {summ['resolution_a']} A vs consensus "
          f"{summ['consensus_region_resolution_a']} A (same mask); pose error median {e_loc:.2f} vs {e_cons:.2f} deg; "
          f"{summ['images']:,} images for {summ['particles']:,} rows, GPU peak {summ['gpu_peak_gb']} GB, "
          f"{summ['wall_seconds']} s")
    assert summ["resolution_a"] <= summ["consensus_region_resolution_a"], summ
    assert e_loc < 0.7 * e_cons, (e_loc, e_cons)


def test_subtract_on_symexpand_is_own_expansion(sim):
    import mrcfile
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = sim["prj"]
    if "se" not in sim:
        pytest.skip("needs the SymExpand job")
    with pytest.raises(ValueError, match="already symmetry-expanded"):
        subtract_job(prj, sim["se"], sim["se"], sim["mask"], SubtractSettings(sym_expand="C2"))
    out = {}
    for nm, (p, q, x) in dict(chain=(sim["se"], sim["se"], "C1"), own=(sim["ex"], sim["cons"], "C2")).items():
        sj = subtract_job(prj, p, q, sim["mask"], SubtractSettings(sym_expand=x, box=40))
        summ = run_subtract(prj, sj, log=lambda *a: None)
        assert summ["images"] == 2 * N and summ["copies"] == 2 and summ["sym_expand"] == "C2", summ
        P = prj.particles(sj)
        stacks = {}
        for s_ in P["stack"].unique():                  # each stack opened once (one per image: 1024 open files)
            with mrcfile.open(prj.abs(s_), permissive=True) as m:
                stacks[s_] = np.array(m.data)
        imgs = np.stack([stacks[s_][k_] for s_, k_ in zip(P["stack"], P["slice"])])
        o = np.lexsort((P["copy"].to_numpy(), P["uid"].to_numpy()))
        out[nm] = (imgs[o].astype(np.float32), P.iloc[o])
    (a, Pa), (b, Pb) = out["chain"], out["own"]
    assert np.array_equal(Pa["uid"].to_numpy(), Pb["uid"].to_numpy())
    assert np.allclose(Pa["rot"].to_numpy(), Pb["rot"].to_numpy(), atol=1e-3)
    assert np.abs(a - b).max() < 1e-3 * np.abs(b).max(), np.abs(a - b).max()


def test_class3d_on_symexpand_is_own_expansion(sim):
    from celeris import jobs
    from celeris.class3d import run_class3d
    prj = sim["prj"]
    if "se" not in sim:
        pytest.skip("needs the SymExpand job")
    with pytest.raises(ValueError, match="already symmetry-expanded"):
        jobs.new_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": sim["se"].id}, {"sym_expand": "C2"})
    z = {}
    for nm, (q, x) in dict(chain=(sim["se"], ""), own=(sim["cons"], "C2")).items():
        cj = jobs.new_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": q.id},
                          {"n_classes": 2, "sym_expand": x, "n_iter": 4, "res_a": 12.0, "mask": str(sim["mask"].id)})
        run_class3d(prj, cj, log=lambda *a: None)
        t = prj.table(cj, "particles").read()
        o = np.lexsort((t["copy"], t["uid"]))
        z[nm] = (t["uid"][o], t["copy"][o], t["cls"][o], t["rot"][o])
    assert np.array_equal(z["chain"][0], z["own"][0]) and np.array_equal(z["chain"][1], z["own"][1])
    assert np.allclose(z["chain"][3], z["own"][3], atol=1e-3)
    # class numbers are arbitrary (two near-equal classes can come out in either order): compare up to a relabelling
    from scipy.optimize import linear_sum_assignment
    a_, b_ = z["chain"][2], z["own"][2]
    k_ = int(max(a_.max(), b_.max())) + 1
    cm_ = np.zeros((k_, k_))
    np.add.at(cm_, (a_, b_), 1)
    r_, c_ = linear_sum_assignment(-cm_)
    agree = float(cm_[r_, c_].sum() / len(a_))
    print(f"\n[test] Class3D: SymExpand input vs its own sym_expand: {agree * 100:.2f}% of copies in the same class")
    # (the two runs' variability coordinates differ in the 3rd digit: row order). How many copies then change class
    # depends on how near the two classes are, and it moves with any change upstream: on one code this simulation read
    # 92.9-99.7 % over Class3D seeds 0-6 (93.3 % on the code before the per-half scale medians), eight simulations
    # 96.5-99.9 %; copies paired with the wrong particle would agree near 50 %
    assert agree > 0.90, agree


def test_class3d_on_expanded_subtract_starts_from_first_components(sim):
    """Images that are symmetry copies (a C2-expanding Subtract: one image per copy, the copies share the particle's
    noise) start like copies as rows: K 2 clusters the first variability component only, no later one is computed;
    the particles' own images (one per particle) still compute all of them."""
    from celeris import jobs
    from celeris.class3d import VAR_COMPONENTS, run_class3d
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = sim["prj"]
    sj = subtract_job(prj, sim["ex"], sim["cons"], sim["mask"], SubtractSettings(sym_expand="C2", subtract=False,
                                                                                    box=40), label="c2copies")
    run_subtract(prj, sj, log=lambda *a: None)
    for parts, poses, n_comp in ((sj, sj, 1), (sim["ex"], sim["cons"], VAR_COMPONENTS)):
        cj = jobs.new_job(prj, "Class3D", {"particles": parts.id, "poses": poses.id},
                          {"n_classes": 2, "n_iter": 1, "res_a": 12.0, "check_halves": False, "sharpen": False,
                           "local_res": False})
        lines = []
        run_class3d(prj, cj, log=lines.append)
        made = [x for x in map(str, lines) if "coefficient spread" in x]
        assert len(made) == n_comp, (parts.name, len(made))


def test_class3d_job_relax_sym(sim):
    """A Class3D job with relax_sym C2 on its defaults (held-out folds, difference filter, check_halves): one row per
    particle, each returned pose one of the C2 copies of the consensus pose, the half-set reproducibility not assessed
    (said in the summary and a warning); copies as poses (SymExpand), images (a symmetry-expanding Subtract) or the
    poses of a classification that expands them (queued or finished) are refused before anything loads, in check_job
    as in new_job and on an edit."""
    from celeris import jobs
    from celeris.class3d import Class3DSettings, relax_input_refusal, run_class3d
    from celeris.subtract import SubtractSettings, subtract_job
    prj = sim["prj"]
    cj = jobs.new_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": sim["cons"].id},
                      {"n_classes": 2, "n_iter": 3, "res_a": 12.0, "relax_sym": "c2", "sharpen": False,
                       "local_res": False})
    summ = run_class3d(prj, cj, log=lambda *a: None)
    assert summ["relax_sym"] == "C2" and summ["rows"] == N, summ
    rp = summ["reproducibility"]
    assert rp["not_assessed"] and rp["reproduced"] is None and rp["pairs"] == [], rp
    assert any("not assessed with relax_sym" in w for w in summ["warnings"]), summ["warnings"]
    # not assessed whatever check_halves and K say
    k1 = jobs.new_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": sim["cons"].id},
                      {"n_classes": 1, "n_iter": 1, "res_a": 12.0, "relax_sym": "C2", "check_halves": False,
                       "sharpen": False, "local_res": False})
    s1 = run_class3d(prj, k1, log=lambda *a: None)
    assert s1["reproducibility"]["not_assessed"] and "reproducibility_not_run" not in s1, s1.get("reproducibility")
    t = prj.table(cj, "particles").read()
    q = prj.table(sim["cons"], "particles").read()
    o, oq = np.argsort(t["uid"]), np.argsort(q["uid"])
    assert np.array_equal(np.asarray(t["uid"])[o], np.asarray(q["uid"])[oq])
    A_out = _A({k: np.asarray(t[k])[o] for k in ("rot", "tilt", "psi")})
    A_in = _A({k: np.asarray(q[k])[oq] for k in ("rot", "tilt", "psi")})
    X = ab.symmetry_ops("C2")
    rel = A_in.transpose(1, 2) @ A_out
    err = torch.stack([(rel - X_).abs().amax((1, 2)) for X_ in X], 1).min(1).values
    assert float(err.max()) < 1e-3, float(err.max())
    s = Class3DSettings(n_classes=2, relax_sym="C2")
    sj = subtract_job(prj, sim["ex"], sim["cons"], sim["mask"], SubtractSettings(sym_expand="C2", subtract=False,
                                                                                    box=40), label="relax_refusal")
    assert relax_input_refusal(prj, sj.id, sj.id, s)
    assert relax_input_refusal(prj, sim["ex"].id, sim["cons"].id, s) is None
    from celeris.symexpand import run_symexpand
    se = sim.get("se")
    if se is None:
        se = jobs.new_job(prj, "SymExpand", {"poses": sim["cons"].id}, {"sym": "C2"})
        run_symexpand(prj, se, log=lambda *a: None)
    assert relax_input_refusal(prj, sim["ex"].id, se.id, s)
    ck = jobs.check_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": se.id}, {"relax_sym": "C2"})
    assert not ck["ok"] and "relax_sym" in ck["error"], ck
    ck = jobs.check_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": sim["cons"].id},
                        {"relax_sym": "C2", "sym_expand": "C2"})
    assert not ck["ok"] and "relax_sym" in ck["error"], ck
    # derived copies: the poses of a Class3D that expanded them itself (a copy column), refused at make / check
    xj = jobs.new_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": sim["cons"].id},
                      {"n_classes": 2, "n_iter": 1, "res_a": 12.0, "sym_expand": "C2", "check_halves": False,
                       "sharpen": False, "local_res": False})
    assert relax_input_refusal(prj, sim["ex"].id, xj.id, s)        # (queued, no table yet: its own sym_expand)
    run_class3d(prj, xj, log=lambda *a: None)
    assert relax_input_refusal(prj, sim["ex"].id, xj.id, s)
    ck = jobs.check_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": xj.id}, {"relax_sym": "C2"})
    assert not ck["ok"] and "relax_sym" in ck["error"], ck
    # an edit of a queued job (scheduler._settings_checks): relax_sym with sym_expand, or on copies, refused
    from celeris.scheduler import _settings_checks
    with pytest.raises(ValueError):
        _settings_checks(prj, cj, "Class3D", Class3DSettings(relax_sym="C2", sym_expand="C2"))
    qj_ = jobs.new_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": se.id}, {"n_classes": 2})
    with pytest.raises(ValueError, match="relax_sym"):
        _settings_checks(prj, qj_, "Class3D", Class3DSettings(n_classes=2, relax_sym="C2"))
    # check_job on a join whose first input is a re-centring Subtract: the join is not judged by its first member
    # (the join job new_job makes holds no such evidence; its rows are warned about at run time) - in either order
    import celeris.jobinputs as ji
    rc = subtract_job(prj, sim["ex"], sim["cons"], sim["mask"], SubtractSettings(subtract=False, box=40),
                      label="relax_join_recentred")
    assert relax_input_refusal(prj, rc.id, sim["cons"].id, s)                  # (alone: refused)

    def plan(project, spec, i, L, settings, reg):
        return dict(kind="images", refs=list(L), box=None, apix=None, particles=None, overlap=None, text="")
    orig = ji.plan_join
    try:
        ji.plan_join = plan
        for L in ([rc.id, sim["ex"].id], [sim["ex"].id, rc.id]):
            ck = jobs.check_job(prj, "Class3D", {"particles": L, "poses": sim["cons"].id}, {"relax_sym": "C2"})
            assert "relax_sym" not in (ck.get("error") or ""), (L, ck)
    finally:
        ji.plan_join = orig


def test_relax_sym_imported_copies_and_ancestry_warning(sim, monkeypatch):
    """A symmetry-expanding Subtract exported to RELION and imported: the import counts the copy numbers (celCopy) in
    its particle job's params and warns, and relax_sym refuses those particles. A warning about the chain behind the
    inputs (relax_ancestry_warning) reaches the run log and the summary's warnings, and the job runs."""
    from celeris import class3d as c3
    from celeris import export, jobs
    from celeris.importparticles import import_particles
    from celeris.subtract import SubtractSettings, run_subtract, subtract_job
    prj = sim["prj"]
    sj = subtract_job(prj, sim["ex"], sim["cons"], sim["mask"], SubtractSettings(sym_expand="C2", subtract=False,
                                                                                    box=40), label="c2export")
    run_subtract(prj, sj, log=lambda *a: None)
    path = export.export(prj, sj, "relion")
    star = path if str(path).endswith(".star") else [p_ for p_ in path if str(p_).endswith(".star")][0]
    imp = prj.job(import_particles(prj, str(star), particle_a=40, log=lambda *a: None))
    ex = imp if imp.type == "Extract" else next(j for j in prj.jobs() if j.type == "Extract" and j.id > imp.id)
    assert int(ex.params.get("imported_copies") or 0) > 0, ex.params
    s = c3.Class3DSettings(n_classes=2, relax_sym="C2")
    assert "symmetry copies" in c3.relax_input_refusal(prj, ex.id, ex.id, s)
    assert "symmetry copies" in c3.relax_input_refusal(prj, ex, ex, s)                # (Job objects too)
    # only copy 0 kept (a valid copy number): still marked
    from celeris.star import read_star, write_star
    b_ = read_star(str(star))
    b_["particles"] = b_["particles"][b_["particles"]["celCopy"] == 0].reset_index(drop=True)
    star0 = os.path.join(os.path.dirname(str(star)), "copy0_only.star")
    write_star(star0, b_)
    ex0 = prj.job(import_particles(prj, star0, particle_a=40, log=lambda *a: None))
    ex0 = ex0 if ex0.type == "Extract" else next(j for j in prj.jobs() if j.type == "Extract" and j.id > ex0.id)
    assert int(ex0.params.get("imported_copies") or 0) == len(b_["particles"]), ex0.params
    assert "symmetry copies" in c3.relax_input_refusal(prj, ex0.id, sim["cons"].id, s)
    monkeypatch.setattr(c3, "relax_ancestry_warning", lambda *a: "an ancestor was re-centred / symmetry-expanded (X)")
    cj = jobs.new_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": sim["cons"].id},
                      {"n_classes": 2, "n_iter": 1, "res_a": 12.0, "relax_sym": "C2", "check_halves": False,
                       "sharpen": False, "local_res": False})
    lines = []
    summ = c3.run_class3d(prj, cj, log=lines.append)
    assert any("ancestor was re-centred" in w for w in summ["warnings"]), summ["warnings"]
    assert any("ancestor was re-centred" in str(x) for x in lines)


def test_class3d_job_half_reproducibility(sim):
    """A Class3D job without symmetry expansion also classifies each half set on its own (check_halves) and records
    it in its summary. This set has continuous motion and no discrete states: K 2 ends with one populated class (the
    variability start finds no second state), and the job says so - a warning for the class that ended empty or
    under max(20, 1 %), the half-set record lists it, and the half sets on their own keep one class each, so no class
    difference is compared."""
    from celeris import jobs
    from celeris.class3d import run_class3d
    prj = sim["prj"]
    cj = jobs.new_job(prj, "Class3D", {"particles": sim["ex"].id, "poses": sim["cons"].id},
                      {"n_classes": 2, "n_iter": 4, "res_a": 12.0})
    summ = run_class3d(prj, cj, log=lambda *a: None)
    rp = summ["reproducibility"]
    sizes = [row["particles"] for row in summ["class_table"]]
    lim = max(20, int(np.ceil(0.01 * summ["rows"])))
    ended = [k + 1 for k, nk in enumerate(sizes) if nk < lim]
    assert len(ended) == 1, sizes                       # one populated class, the other empty or nearly so
    assert summ["classes_ended_empty"] == ended == rp["ended_empty"], (summ.get("classes_ended_empty"), rp)
    assert any(w.startswith(f"class {ended[0]} ended ") and "no second state found in these particles" in w
               for w in summ["warnings"]), summ["warnings"]
    assert "ended empty or without a consistently assigned core" in rp["ended_empty_note"]
    assert rp["pairs"] == [] and rp["reproduced"] == 0, rp
    assert rp["classes_half1"] <= 1 and rp["classes_half2"] <= 1, rp


def test_particles_without_expanded_poses_are_counted(sim):
    """Expanded poses that cover part of the particles: the join takes the covered ones and says how many were left
    out (the path that grows copies dropped them without a line)."""
    from celeris import jobs
    prj = sim["prj"]
    if "se" not in sim:
        pytest.skip("needs the SymExpand job")
    se = prj.table(sim["se"], "particles").read()
    u = np.unique(se["uid"])
    keep = np.isin(se["uid"], u[: len(u) // 2])
    part = prj.new_job("SymExpand", dict(sim["se"].params), [prj.job(i) for i in sim["se"].inputs], "half_of_them")
    prj.table(part, "particles").write({k: np.asarray(v)[keep] for k, v in se.items() if k != "movie"},
                                       np.asarray(se["movie"])[keep])
    prj.set_status(part, "finished", dict(prj.summary_of(sim["se"])))
    lines = []
    src, poses, *_ = jobs._posed_particles(prj, sim["cons"], sim["ex"], prj.job(part.id), log=lines.append, expand=True)
    n_all = len(prj.table(sim["ex"], "particles").read(["uid"])["uid"])
    assert src.N == len(u) // 2 < n_all
    assert any("have poses in" in str(x) and "are left out" in str(x) for x in lines), lines


def test_refine3d_on_symexpand(sim):
    from celeris import jobs
    prj = sim["prj"]
    if "se" not in sim:
        pytest.skip("needs the SymExpand job")
    with pytest.raises(ValueError, match="symmetry-expanded poses"):     # (e.g. HeteroRefine: refused)
        jobs._posed_particles(prj, sim["cons"], sim["ex"], sim["se"])
    r = jobs.new_job(prj, "Refine3D", {"particles": sim["ex"].id, "poses": sim["se"].id}, {"n_iter": 1, "drop_frac": 0.0})
    summ = jobs.run_refine3d(prj, r, log=lambda *a: None)
    assert summ["particles"] == 2 * summ["images"] and summ["images"] >= N - 10, summ
    t = prj.table(r, "particles").read()
    assert sorted(set(t["copy"].astype(int))) == [0, 1]


def test_refinement_poses_best_copy_of_expanded_poses(tmp_path):
    """CtfRefine / Polish of a LocalRefine of symmetry-expanded poses (several copies per particle) failed ("holds
    symmetry-expanded poses"): they take each particle's best-fitting copy."""
    from celeris.jobs import refinement_poses
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    particlestore.set_project_format(prj, "mrcs")      # (the images are read back with mrcfile below)
    j = prj.new_job("LocalRefine", {}, [], "x")
    uid = np.array([7, 7, 7, 9, 9], np.int64)
    copy = np.array([0, 1, 2, 0, 1], np.uint8)
    fit = np.array([0.1, 0.9, 0.5, 0.3, 0.3], np.float32)              # uid 9: a tie -> copy 0
    z = np.zeros(5, np.float32)
    prj.table(j, "particles").write(dict(uid=uid, copy=copy, fit=fit, rot=z + copy, tilt=z, psi=z,
                                         shift_x_a=z, shift_y_a=z, half=np.zeros(5, np.uint8)), np.zeros(5, np.int64))
    seen = []
    p = refinement_poses(prj, j, log=seen.append)
    o = np.argsort(p["uid"])
    assert list(p["uid"][o]) == [7, 9] and list(p["copy"][o]) == [1, 0] and seen


def test_statepathway_over_symmetry_copies(sim):
    """Modes3D at the SymExpand job's poses with the mask on subunit 0 (each copy's subunit seen through it), then a
    StatePathway over the copies (refused before: "holds symmetry copies of its particles"): one landscape point and
    one table row per (uid, copy) at the copy's expanded pose, each image loaded once, the states' cores reconstructed
    from the copies, a particle's copies in its own half set; a Select of a state keeps its copies, and a job that
    expands poses (LocalRefine, Class3D: _posed_particles(expand=True)) takes exactly those copies from it."""
    from celeris import jobs
    from celeris import statepath as sp
    from celeris.modes import Modes3DSettings, modes3d_job, run_modes3d
    prj = sim["prj"]
    if "se" not in sim:
        pytest.skip("needs the SymExpand job")
    mj = modes3d_job(prj, sim["ex"], sim["se"], sim["mask"], Modes3DSettings(n_modes=2, filter_res_a=12.0, n_iter=8))
    run_modes3d(prj, mj, log=lambda *a: None)
    s = sp.StatePathwaySettings(bootstrap=4, modes="1", allow_unreproducible=True, state_res_a=8.0)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    summ = sp.run_state_pathway(prj, j, log=lambda *a: None)
    cp = summ["copies"]
    print(f"\n[test] StatePathway over C2 copies: {summ['states']} state(s), "
          + ", ".join(f"{r['population']:.3f}" for r in summ["class_table"]) + f"; mask overlap {cp['mask_overlap']}; "
          + "; ".join(f"state {r['cls']} {r.get('resolution_a')} A" for r in summ["class_table"]))
    assert cp["group"] == "C2" and cp["shared_image"] and cp["focused"] is True, cp
    t = prj.table(j, "particles").read()
    m = prj.table(mj, "particles").read()
    assert len(t["uid"]) == summ["particles"] == cp["rows"] == len(m["uid"]) > cp["particles"] == len(np.unique(t["uid"]))
    assert sorted(zip(t["uid"].tolist(), t["copy"].tolist())) == sorted(zip(m["uid"].tolist(), m["copy"].tolist()))
    i = _by_uid(sim["uid"], t["uid"])
    assert np.array_equal(t["half"].astype(int), sim["half"][i])            # the particle's half, every copy
    se = prj.table(sim["se"], "particles").read()
    r = jobs.match_rows(se["uid"], se["copy"], t["uid"], t["copy"])         # copy k at the SymExpand's pose A S_k
    assert (r >= 0).all() and torch.allclose(_A(t), _A(se)[torch.as_tensor(r)], atol=1e-3)
    assert any(r_ for r_ in summ["state_maps"]) and j.find("class01_map.mrc")
    assert summ["validation"]["status"] != "compromised", summ["validation"]
    prj.set_status(j, "finished", summ)
    sel = jobs.select_classes(prj, j, [1])
    got = jobs.selected_copies(prj, sel)
    want = np.asarray(t["cls"]) == 0
    pairs = sorted(zip(t["uid"][want].tolist(), t["copy"][want].tolist()))
    assert got is not None and sorted(zip(got[0].tolist(), got[1].tolist())) == pairs
    src, poses, _, half, _, _, img = jobs._posed_particles(prj, j, sel, j, expand=True)
    assert sorted(zip(src.parts["celUid"].to_numpy()[img].tolist(), np.asarray(poses["copy"]).tolist())) == pairs
    # the expanded-pathway shape: the states of an expanded pathway as a Model along a motion's frames (state_frames on copies:
    # each state's own reconstruction and half maps, route order) and the chains' presence measured with one docked
    # placement in those reconstructions (state_presence; the docking itself is FitModel's, replaced here)
    from celeris import modelmorph as mm
    from celeris import modelval as mv
    from celeris.maputil import read_mrc
    from test_statepath import _two_chains
    S = prj.summary_of(prj.job(j.id))
    rec = [r_ for r_ in S["state_maps"]]
    nb = int(S["states"])
    mean, mapix = read_mrc(mj.find("mean.mrc"))
    m2, _thin, _w = _two_chains()
    m2.xyz = m2.xyz - m2.xyz.mean(0) + (np.asarray(mean.shape[::-1]) // 2) * mapix + C_U * APIX
    pres_mp = pytest.MonkeyPatch()
    pres_mp.setattr(sp, "dock_model", lambda *a, **k: dict(
        placed=m2, flipped=False, names={}, mean_t=mean, warnings=[],
        out=dict(model="two.pdb", atoms=len(m2), frames_res_a=12.0, placement=dict(how="test"))))
    try:
        P = sp.state_presence(prj, prj.job(j.id), sp.StatePathwaySettings(model="two.pdb"),
                              dict(kind="nonlinear", axes=S["axes"]), dict(basins=[{}] * nb), mapix, np.zeros(3),
                              mean, [mean] * nb, rec, log=lambda *a, **k: None)
    finally:
        pres_mp.undo()
    assert set(P["occupancy"]) == {"B", "C"} and P["occupancy_source"].startswith("the states' reconstructions")
    for c, v in P["occupancy"].items():                         # measured in every reconstructed state
        assert all((x is not None) == bool(r_) for x, r_ in zip(v["level"], rec)), (c, v)
        assert all((x is not None) == bool(r_) for x, r_ in zip(v["inclusion"], rec)), (c, v)
    if len(S["route"]) >= 2:
        mp_ = os.path.join(prj.root, "two_chains.pdb")
        mv.write_pdb(mp_, m2)
        mj2 = mm.model_morph_job(prj, j.id, None, mm.ModelMorphSettings(model=mp_))
        assert mj2.params["frames"] == j.id
        F = mm.frames_of(prj, j.id, mm.ModelMorphSettings())
        assert F["kind"] == "states" and len(F["maps"]) == len(S["route"]) == len(F["labels"])
        assert [x["state"] for x in F["states"]] == [int(k_) for k_ in S["route"]]
        assert F["halves"] is not None and all(len(h_) == 2 for h_ in F["halves"]) and F["z"].shape[0] == len(S["route"])
        assert mm.fit_work_half("auto", True) == 1 and F["halves"][0][0][0].shape == F["maps"][0][0].shape
        print(f"[test] states as frames on C2 copies: {[x['state'] for x in F['states']]}, res {F['res_a']} A, "
              f"labels {F['labels']}")
    else:
        print(f"[test] one state on the route: no frames to make (presence measured on {nb} state)")


def test_a_second_symexpand_on_expanded_images_is_refused_in_a_sentence(tmp_path):
    """Particles that are already one row per (uid, copy) (a SymExpand, or a Subtract that expanded) with a
    refinement's poses would give every (uid, copy) twice: refused at make and at run, not written."""
    from celeris.project import Project
    from celeris.symexpand import SymExpandSettings, already_expanded, run_symexpand, symexpand_job
    from test_particle_sets import _extract, _movies
    prj = Project(str(tmp_path / "p"))
    mc, mids = _movies(prj, tmp_path, "m", 4)
    ex, uid, _ = _extract(prj, mc, mids, "ex", 100. + 60 * np.arange(50), np.random.default_rng(4))
    z = np.zeros(len(uid), np.float32)
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C2"), [ex], "ref")
    prj.table(ref, "particles").write(dict(uid=uid, rot=z, tilt=z, psi=z, shift_x_a=z, shift_y_a=z,
                                           half=(np.arange(len(uid)) % 2).astype(np.uint8)), np.repeat(mids, len(uid) // len(mids)))
    prj.set_status(ref, "finished", dict(resolution_a=8.0))
    sub = prj.new_job("Subtract", dict(ex.params, particles=ex.id, poses=ref.id, sym_expand="C2"), [ex, ref], "sub")
    z2 = np.zeros(2 * len(uid), np.float32)
    prj.table(sub, "particles").write(dict(uid=np.repeat(uid, 2), copy=np.tile([0, 1], len(uid)), rot=z2, tilt=z2,
                                           psi=z2, shift_x_a=z2, shift_y_a=z2,
                                           half=np.repeat(np.arange(len(uid)) % 2, 2).astype(np.uint8)),
                                      np.repeat(mids, 2 * len(uid) // len(mids)))
    prj.set_status(sub, "finished", dict(images=2 * len(uid), copies=2))
    assert already_expanded(prj, sub) and not already_expanded(prj, ref) and not already_expanded(prj, ex)
    with pytest.raises(ValueError, match="already symmetry-expanded"):
        symexpand_job(prj, ref, sub, SymExpandSettings(sym="C2"))
    # a job queued before the check (or made by hand) refuses at run, before any row is written
    se = prj.new_job("SymExpand", dict(sym="C2", poses=ref.id, particles=sub.id, classes=(), seed=0), [sub, ref], "se")
    with pytest.raises(ValueError, match="already symmetry-expanded"):
        run_symexpand(prj, se, log=lambda *a: None)
    ok = symexpand_job(prj, ref, ex, SymExpandSettings(sym="C2"))      # the refinement's own particles: made
    assert ok.params["particles"] == ex.id


def test_a_select_of_copies_and_a_table_of_one_copy_count_as_expanded(tmp_path):
    """A Select that kept chosen copies (copies.npz) and a table whose rows are all copy 0 are symmetry copies too."""
    from celeris.jobs_class2d import write_selected_copies
    from celeris.project import Project
    from celeris.symexpand import already_expanded
    from test_particle_sets import _extract, _movies
    prj = Project(str(tmp_path / "p"))
    mc, mids = _movies(prj, tmp_path, "m", 4)
    ex, uid, _ = _extract(prj, mc, mids, "ex", 100. + 60 * np.arange(50), np.random.default_rng(4))
    sel = prj.new_job("Select", dict(), [ex], "sel")
    prj.set_status(sel, "finished", {})
    assert not already_expanded(prj, sel)
    write_selected_copies(prj, sel, uid[:10], np.zeros(10, np.int16))
    assert already_expanded(prj, sel)
    z = np.zeros(len(uid), np.float32)
    one = prj.new_job("LocalRefine", dict(particles=ex.id), [ex], "one")
    prj.table(one, "particles").write(dict(uid=uid, copy=np.zeros(len(uid), np.int16), rot=z, tilt=z, psi=z,
                                           shift_x_a=z, shift_y_a=z, half=np.zeros(len(uid), np.uint8)),
                                      np.repeat(mids, len(uid) // len(mids)))
    prj.set_status(one, "finished", {})
    assert already_expanded(prj, one)

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Multi-body refinement on simulated two-body particles with a known answer (needs a CUDA GPU; ~15 s).

Body A (larger) is rigid; body B turns about a hinge axis through the joint by a known angle per particle (uniform
-20 .. 20 deg), so a consensus at A's poses blurs B. The particles (CTF from four defoci, noise) are written into a
project (Extract job; a Refine3D job holding A's true poses as the consensus; one MaskCreate job per body), and the
MultiBody job runs on them. It must find:
  - B's turn about the hinge for each particle: the recovered angle (rotation vector . axis) correlates with the truth,
    A's turn stays small;
  - the first principal motion is the hinge: its scores correlate with the angle;
  - B's map closer to the true B (at rest) than the consensus map is, in a mask on B: FSC with the truth at 12-8 A.
Measured: r 0.990, slope 0.94, median error 1.03 deg; A left at the consensus poses by the held-out test; PC1 97 %,
|r| 0.992, split-frequency r 0.98 (the second motion 0.13: noise); FSC with the true B 0.960 (consensus 0.479).

    pytest -q tests/test_wph_multibody.py
"""
import os

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX, NOISE = 64, 3.0, 1.2
N = int(os.environ.get("WPH_MULTIBODY_N", 2000))      # fewer for a quick check of the code (not of the numbers)
C_A, C_B, HINGE = np.array([-8.0, 0, 0]), np.array([13.0, 0, 0]), np.array([3.0, 0, 0])   # voxels (x, y, z)
AXIS = np.array([0.2, 0.9, 0.4]) / np.linalg.norm([0.2, 0.9, 0.4])
MAX_TURN = 20.0
_r = np.random.default_rng(3)
BLOBS_A = [tuple(C_A + _r.uniform(-7.0, 7.0, 3)) + (_r.uniform(0.9, 1.6), _r.uniform(0.6, 1.2)) for _ in range(22)]
BLOBS_B = [tuple(_r.uniform(-5.0, 5.0, 3)) + (_r.uniform(0.8, 1.2), _r.uniform(0.8, 1.3)) for _ in range(16)]  # B-centred
DEFOCUS = (9000.0, 14000.0, 19000.0, 24000.0)


def _volume(blobs, b=BOX):
    r = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(b, b, b)
    for cx, cy, cz, s, a in blobs:
        v += a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    return v


def _axis_rot(theta_deg):
    from celeris.multibody import from_rotvec
    v = torch.as_tensor(AXIS, dtype=torch.float64)[None] * torch.deg2rad(torch.as_tensor(theta_deg, dtype=torch.float64))[:, None]
    return from_rotvec(v).float()


def _sphere(centre, radius, edge=2.5):
    rgrid = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    z_, y_, x_ = torch.meshgrid(rgrid, rgrid, rgrid, indexing="ij")
    d = torch.sqrt((x_ - centre[0]) ** 2 + (y_ - centre[1]) ** 2 + (z_ - centre[2]) ** 2)
    m = torch.clamp((radius + edge - d) / edge, 0, 1)
    return 0.5 - 0.5 * torch.cos(np.pi * m)


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("multibody"))


@pytest.fixture(scope="module")
def sim_wide(tmp_path_factory):
    """Body B turning +-40 deg and fainter: the consensus map hardly holds it."""
    return _build(tmp_path_factory.mktemp("multibody_wide"), max_turn=40.0, weight_b=0.7)


def _build(tmp, max_turn=MAX_TURN, weight_b=1.0):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris import project as pr
    from celeris.project import Project
    if "MultiBody" not in pr.JOB_TYPES:              # until project.JOB_TYPES lists it
        pr.JOB_TYPES = pr.JOB_TYPES + ("MultiBody",)
    dev = gpu.default()
    g = torch.Generator().manual_seed(5)
    VA, VB = ab.Volume(BOX, dev), ab.Volume(BOX, dev)
    VA.set_real(_volume(BLOBS_A).to(dev))
    VB.set_real(weight_b * _volume(BLOBS_B).to(dev))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1))
    A = ab.euler_to_matrix(rot, tilt, psi)
    theta = (torch.rand(N, generator=g) * 2 - 1) * max_turn
    R = _axis_rot(theta)                                        # B about the hinge, per particle (map frame)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 6.0
    h, cB = torch.tensor(HINGE, dtype=torch.float32) * APIX, torch.tensor(C_B, dtype=torch.float32) * APIX
    A_B = A @ R
    t_B = t + (A @ (h[None, :, None] + R @ (cB - h)[None, :, None]))[:, :2, 0]
    mic = torch.arange(N) % len(DEFOCUS)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 5] = 1
    ctf_p[:, 4] = 150.0
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)

    def img(V, A_, t_):
        c = ctf_2d(ctf_p.to(dev), optics, fy, fx, BOX * APIX)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t_[:, 0, None, None].to(dev) + fy[None, :, None] * t_[:, 1, None, None].to(dev)))
        return torch.fft.irfft2(V.project(A_.to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu()
    a, b_ = img(VA, A, t), img(VB, A_B, t_B)
    sc = float((a + b_).std())
    x = ((a + b_) / sc + NOISE * torch.randn(a.shape, generator=g)).numpy()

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
    st = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "consensus_A")
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(st, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic.numpy() + mids[0])
    ab._save_mrc(st.out("map_nomask.mrc"), _volume(BLOBS_A), APIX)
    prj.set_status(st, "finished", dict(resolution_a=10.0))
    masks = []
    for nm, c, rad in (("A", C_A, 13.0), ("B", C_B, 10.0)):
        mj = prj.new_job("MaskCreate", dict(map=st.id), [st], nm)
        ab._save_mrc(mj.out("mask.mrc"), _sphere(c, rad), APIX)
        prj.set_status(mj, "finished", {})
        masks.append(mj)
    return dict(prj=prj, ex=ex, st=st, masks=masks, uid=uid, theta=theta.numpy(), half=half,
                movie=mic.numpy() + mids[0])


def test_multibody_recovers_hinge(sim):
    from celeris.multibody import MultiBodySettings, multibody_job, run_multibody
    prj = sim["prj"]
    j = multibody_job(prj, sim["ex"], sim["st"], MultiBodySettings(body_masks=tuple(m.id for m in sim["masks"]),
                                                                    n_iter=6, res_start_a=12.0, n_modes=2, n_frames=3))
    summ = run_multibody(prj, j, log=print)
    for f in ("body01_map.mrc", "body02_half1_unfil.mrc", "composite_map.mrc", "half1_unfil.mrc",
              "motion01_frame01.mrc", "multibody.png", "fsc.png"):
        assert j.find(f), f
    tab = prj.table(j, "particles").read()
    o = np.argsort(sim["uid"])
    i = o[np.searchsorted(sim["uid"][o], tab["uid"])]
    truth = sim["theta"][i]
    rv_b = np.stack([tab[f"body2_rotvec_{a}"] for a in "xyz"], 1)
    rec = rv_b @ AXIS                                       # B's turn about the hinge axis (deg)
    cc = float(np.corrcoef(rec, truth)[0, 1])
    slope = float(np.polyfit(truth, rec, 1)[0])
    err = float(np.median(np.abs(rec - truth)))
    off_axis = float(np.median(np.linalg.norm(rv_b - rec[:, None] * AXIS[None], axis=1)))
    turn_a = float(np.median(tab["body1_turn_deg"]))
    pc1 = float(abs(np.corrcoef(tab["motion1"], truth)[0, 1]))
    assert np.array_equal(tab["half"].astype(int), sim["half"][i])
    print(f"\n[multibody] B's hinge angle: r = {cc:.3f}, slope {slope:.2f}, median error {err:.2f} deg (off-axis "
          f"{off_axis:.2f} deg); A's median turn {turn_a:.2f} deg; PC1 {summ['motion_share'][0] * 100:.0f}% of the "
          f"variance, |r| with the angle {pc1:.3f}; resolution A / B {summ['body_resolution_a']} vs consensus "
          f"{summ['consensus_body_resolution_a']} A; {summ['wall_seconds']} s")
    assert cc > 0.9 and 0.8 < slope < 1.2 and err < 4.0, (cc, slope, err)
    assert turn_a < 3.0, turn_a
    assert pc1 > 0.85, pc1
    # the motion check: the hinge is a motion, the next one is not
    print(f"[multibody] split-frequency score correlation {summ['motion_split_r']} (threshold "
          f"{summ['motion_split_threshold']}): {summ['motion_status']}")
    r_sq = float(abs(np.corrcoef(tab["motion2"], truth ** 2)[0, 1]))   # a turn about an off-centre hinge: its
    print(f"[multibody] motion 2 vs the angle squared: |r| {r_sq:.3f}")    # centre's path bends (cos term)
    assert summ["motion_status"][0] == "reproducible", summ["motion_split_r"]
    # one simulated motion: the second component is noise. It read r 0.84 ("reproducible", 1.9 % of the variance)
    # while the PCA's features held each displacement's unmeasured part - along the particle's viewing direction - as
    # 0: the view-dependent rest of the hinge's own displacement, the same in both estimates. With that part filled
    # (multibody._fill_unseen): r 0.13, the first motion 97 % of the variance (92 %)
    assert summ["motion_status"][1] == "noise", (summ["motion_split_r"], r_sq, summ["motion_share"])
    assert summ["motion_share"][0] > 0.94, summ["motion_share"]
    # B's map vs the truth (B at rest), in a mask on B clear of A, against the consensus map (B blurred by the turns)
    import mrcfile
    truth_b = _volume([(x + C_B[0], y, z, s, w) for x, y, z, s, w in BLOBS_B])
    mb = _sphere(C_B, 7.0, 2.0)
    fs = {}
    for nm, f in (("body", "body02_map.mrc"), ("consensus", "consensus_map.mrc")):
        with mrcfile.open(j.find(f), permissive=True) as fh:
            v = torch.as_tensor(np.array(fh.data, np.float32))
        c = ab.fsc_maps(v * mb, truth_b * mb).numpy()
        fs[nm] = float(c[int(BOX * APIX / 12):int(BOX * APIX / 8) + 1].mean())
    print(f"[multibody] FSC with the true B at 12-8 A: body map {fs['body']:.3f}, consensus {fs['consensus']:.3f}")
    assert fs["body"] > fs["consensus"] + 0.1, fs


def test_multibody_overlapping_masks(sim):
    """Masks overlapping by ~4 A at the joint (A radius 17, B 14 voxels): the start references are cut with partition-
    of-unity weights, so the shared density is not subtracted twice, and the composite adds the bodies' shares there.
    Measured: r 0.974, median error 1.65 deg, B's map vs the truth 0.942, composite about the hinge vs the truth 0.965
    (plain masks and an averaged composite: 0.971, 2.19 deg, 0.893, 0.877)."""
    from celeris.multibody import MultiBodySettings, multibody_job, run_multibody
    import mrcfile
    prj = sim["prj"]
    masks = []
    for nm, c, rad in (("A", C_A, 17.0), ("B", C_B, 14.0)):
        mj = prj.new_job("MaskCreate", dict(map=sim["st"].id), [sim["st"]], nm + "_wide")
        ab._save_mrc(mj.out("mask.mrc"), _sphere(c, rad), APIX)
        prj.set_status(mj, "finished", {})
        masks.append(mj)
    j = multibody_job(prj, sim["ex"], sim["st"], MultiBodySettings(body_masks=tuple(m.id for m in masks), n_iter=6,
                                                                    res_start_a=12.0, n_modes=2, n_frames=3), "wide")
    run_multibody(prj, j, log=print)
    tab = prj.table(j, "particles").read()
    o = np.argsort(sim["uid"])
    truth = sim["theta"][o[np.searchsorted(sim["uid"][o], tab["uid"])]]
    rec = np.stack([tab[f"body2_rotvec_{a}"] for a in "xyz"], 1) @ AXIS
    cc, err = float(np.corrcoef(rec, truth)[0, 1]), float(np.median(np.abs(rec - truth)))

    def read(f):
        with mrcfile.open(j.find(f), permissive=True) as fh:
            return torch.as_tensor(np.array(fh.data, np.float32))
    truth_b = _volume([(x + C_B[0], y, z, s, w) for x, y, z, s, w in BLOBS_B])
    lo, hi = int(BOX * APIX / 12), int(BOX * APIX / 8) + 1
    mb = _sphere(C_B, 7.0, 2.0)
    f_b = float(ab.fsc_maps(read("body02_map.mrc") * mb, truth_b * mb).numpy()[lo:hi].mean())
    mh = _sphere(HINGE, 6.0, 2.0)
    f_h = float(ab.fsc_maps(read("composite_map.mrc") * mh, (truth_b + _volume(BLOBS_A)) * mh).numpy()[lo:hi].mean())
    print(f"\n[multibody] overlapping masks: r = {cc:.3f}, median error {err:.2f} deg; B's map vs the truth {f_b:.3f}; "
          f"composite about the hinge vs the truth {f_h:.3f}")
    assert cc > 0.95 and err < 2.0, (cc, err)
    assert f_b > 0.92, f_b
    # (0.93 when an overlap's density was split between the bodies and the composite added the
    # shares: 0.965. With each body holding all the density in its mask - what keeps the half maps of overlapping
    # bodies consistent on real data - the composite takes each overlap voxel from the body whose mask is strongest
    # there: 0.93 here, while B's own map and the hinge angles are better)
    assert f_h > 0.91, f_h


# (ref_denmod acts below 6 A - the phantom's bodies stop at ~8 A, so here it only has to leave the run alone. Forced
# on at 12 A it broke the hinge on these blobs, r 0.98 -> 0.49: its prior is made for protein density at high
# resolution; its effect on real bodies is measured on real data)
@pytest.mark.parametrize("opts", [dict(local_reg=True), dict(particle_scale=True),
                                  dict(local_reg=True, ref_denmod=True, particle_scale=True)],
                         ids=["local_reg", "particle_scale", "all"])
def test_multibody_core_reference_options(sim, opts):
    """The refinement core's reference options and the per-particle scale inside MultiBody's joint search
    (refinecore.py): the job runs with each and still finds the hinge."""
    from celeris.multibody import MultiBodySettings, multibody_job, run_multibody
    prj = sim["prj"]
    j = multibody_job(prj, sim["ex"], sim["st"], MultiBodySettings(body_masks=tuple(m.id for m in sim["masks"]),
                                                                    n_iter=6, res_start_a=12.0, n_modes=2, n_frames=3,
                                                                    motion_check=False, accept="always", **opts))
    # (accept always: the default held_out rule is made from motion_check's two estimates, and the settings audit
    # refuses it without them - this test, outside CI, had failed at make since)
    summ = run_multibody(prj, j, log=lambda *a: None)
    tab = prj.table(j, "particles").read()
    o = np.argsort(sim["uid"])
    truth = sim["theta"][o[np.searchsorted(sim["uid"][o], tab["uid"])]]
    rec = np.stack([tab[f"body2_rotvec_{a}"] for a in "xyz"], 1) @ AXIS
    cc = float(np.corrcoef(rec, truth)[0, 1])
    err = float(np.median(np.abs(rec - truth)))
    print(f"\n[multibody] {opts}: hinge r = {cc:.3f}, median error {err:.2f} deg, body resolutions {summ.get('body_resolution_a') or summ.get('resolution_a')}")
    assert cc > 0.95 and err < 2.5


def test_multibody_class_seeded_start(sim_wide):
    """A body turning +-40 deg (uniform) about the hinge, fainter than in the other tests: its consensus density is
    smeared over the range and the search from the consensus poses (priors learned from 1.5 deg, at most 10 deg) does
    not reach the far particles. With the class-seeded start - groups from a latent job's coordinate (here a Modes3D
    stand-in whose one mode is the true angle with 4 deg of noise), the body fitted into each group's map - every
    particle starts near its angle and the search finishes it. Measured (2,000 particles, 3 groups): unseeded r 0.902,
    median error 16.8 deg (27.6 deg for the particles beyond 25 deg); seeded r 0.994, 1.9 deg (3.5 deg)."""
    from celeris.multibody import MultiBodySettings, multibody_job, run_multibody
    prj, uid, theta = sim_wide["prj"], sim_wide["uid"], sim_wide["theta"]
    lat = prj.new_job("Modes3D", dict(method="covariance", particles=sim_wide["ex"].id, poses=sim_wide["st"].id), [sim_wide["ex"], sim_wide["st"]],
                      "stand_in")
    z = theta / theta.std() + np.random.default_rng(2).normal(0, 4.0 / theta.std(), len(theta))
    prj.table(lat, "particles").write(dict(uid=uid, mode_1=z.astype(np.float32),
                                           half=sim_wide["half"].astype(np.uint8)), sim_wide["movie"])
    prj.set_status(lat, "finished", dict(modes=[dict(mode=1, sd=1.0, half_cc=0.9, status="reproducible")]))
    out = {}
    for name, extra, latent in (("unseeded", {}, None), ("seeded", dict(seed="latent", seed_groups=8), lat)):
        j = multibody_job(prj, sim_wide["ex"], sim_wide["st"], latent,
                          MultiBodySettings(body_masks=tuple(m.id for m in sim_wide["masks"]), n_iter=6,
                                            res_start_a=12.0, n_modes=2, n_frames=3, motion_check=False,
                                            accept="always", **extra))
        summ = run_multibody(prj, j, log=print)
        tab = prj.table(j, "particles").read()
        oo = np.argsort(uid)
        truth = theta[oo[np.searchsorted(uid[oo], tab["uid"])]]
        rec = np.stack([tab[f"body2_rotvec_{a}"] for a in "xyz"], 1) @ AXIS
        out[name] = dict(r=float(np.corrcoef(rec, truth)[0, 1]), err=float(np.median(np.abs(rec - truth))),
                         far=float(np.median(np.abs(rec - truth)[np.abs(truth) > 25])),
                         turn_a=float(np.median(tab["body1_turn_deg"])), seed=summ.get("seed"),
                         validation=summ["validation"]["status"])
        print(f"\n[multibody] {name}: hinge r = {out[name]['r']:.3f}, median error {out[name]['err']:.2f} deg "
              f"(particles beyond 25 deg: {out[name]['far']:.2f} deg); A's median turn {out[name]['turn_a']:.2f} deg")
    assert out["seeded"]["seed"] and out["seeded"]["seed"]["groups"] == 3     # (2,000 particles: 600 a group at least)
    assert out["seeded"]["validation"] == "unknown"             # the grouping uses both half sets: said in the record
    assert out["seeded"]["r"] > 0.95 and out["seeded"]["err"] < 4.0, out["seeded"]
    assert out["seeded"]["far"] < 0.5 * out["unseeded"]["far"], out

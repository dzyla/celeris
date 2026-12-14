# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""High-resolution 2D template matching (tm2d.py) on a simulated micrograph: a pseudo-atomic object projected with its
CTF at known poses (and two defocus offsets) into white noise is found at the threshold for ~1 false positive per
micrograph, with its positions, orientations and defocus; the asymmetric-unit search grid covers SO(3); the threshold
follows the number of trials. Runs on the CPU in well under a minute."""
import dataclasses
import math

import numpy as np
import pytest
import torch

from celeris import gpu, tm2d, tm2d_search
from celeris.abinitio import Volume, euler_to_matrix, symmetry_ops
from celeris.engine import Optics, ctf_2d, freqs
from celeris.picking import match


def atoms_map(b=56, apix=1.5, n=400, seed=0):
    """Gaussian 'atoms' (sigma 1.4 A) filling an asymmetric ellipsoid of semi-axes 26 x 20 x 16 A: detail at 4-5 A,
    so wrong orientations correlate little (the z-score needs that)."""
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(4 * n, 3)) * np.array([13.0, 10.0, 8.0])
    p = p[np.sum((p / [26.0, 20.0, 16.0]) ** 2, 1) < 1][:n] + np.array([3.0, -2.0, 1.0])
    c = (torch.arange(b, dtype=torch.float32) - b // 2) * apix
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for q in p:
        v += torch.exp(-((x - q[0]) ** 2 + (y - q[1]) ** 2 + (z - q[2]) ** 2) / (2 * 1.4 ** 2))
    return v.numpy()


SIM_PAD = 256                                        # simulate(): the box each projection gets its CTF in (px)


def simulate(vol, apix, A, xy_px, dz, H, W, optics, df, noise, seed=1, pad=SIM_PAD):
    """-(CTF x projection) at integer positions (dark protein) + white noise of `noise` x the projections' std (their
    std in the map's own box). Each projection is zero-padded to a `pad` px box before its CTF, so the signal the CTF
    spreads beyond the map's box (lambda x defocus / resolution: 47 A per side at 5 A and 1.2 um) lies where it does in
    a micrograph. With the CTF applied in the map's own box (pad 0, as this helper did) that signal re-enters at the
    opposite edge of the box, and a template cut to a box of the same size reproduces the wrap: comparisons of search
    modes or template boxes made on such particles are biased (the box-cut statistic 0.5 above the
    micrograph-grid one on wrapped particles, 0.7 below on unwrapped ones)."""
    dev = gpu.default()
    b = vol.shape[0]
    P = max(int(pad), b)
    V = Volume(b, dev, pad=2, grid_correct=True)
    V.set_real(torch.as_tensor(vol))
    pr = torch.fft.irfft2(V.project(A.to(dev)), s=(b, b), norm="forward")
    big = torch.zeros(len(pr), P, P, device=dev)
    o = P // 2 - b // 2
    big[:, o:o + b, o:o + b] = pr
    fy, fx = freqs(P, dev)
    p = torch.tensor([[df + d, df + d, 0.0, 0.0, 0.0, 1.0] for d in dz], dtype=torch.float32, device=dev)
    im = torch.fft.irfft2(torch.fft.rfft2(big, norm="forward") * ctf_2d(p, optics, fy, fx, P * apix), s=(P, P),
                          norm="forward")
    sd = float(im[:, o:o + b, o:o + b].std())
    mic = torch.zeros(H + 2 * P, W + 2 * P, device=dev)                 # (a margin: tails cut at the micrograph's edge)
    for (x, y), t in zip(xy_px, im):
        mic[P + y - P // 2:P + y - P // 2 + P, P + x - P // 2:P + x - P // 2 + P] += t
    mic = mic[P:P + H, P:P + W]
    g = torch.Generator().manual_seed(seed)
    return -mic + noise * sd * torch.randn(H, W, generator=g).to(dev)


def ang_err(A, B, ops=None):
    ops = torch.eye(3)[None] if ops is None else ops
    tr = torch.einsum("nij,nsij->ns", A.double(), (B[:, None] @ ops[None]).double())
    return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1))).min(1).values.numpy()


@pytest.mark.parametrize("mode", ["fast", "fast_basis", "exhaustive"])
def test_tm2d_finds_poses_and_defocus(mode):
    apix, H, W = 1.5, 480, 480
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    rng = np.random.default_rng(3)
    xy = [(x, y) for y in (90, 240, 390) for x in (90, 240, 390)]
    n = len(xy)
    rot, psi = rng.uniform(-180, 180, n), rng.uniform(-180, 180, n)
    tilt = np.degrees(np.arccos(rng.uniform(-1, 1, n)))
    A = euler_to_matrix(torch.tensor(rot), torch.tensor(tilt), torch.tensor(psi))
    dz = np.where(np.arange(n) % 2 == 0, -400.0, 400.0)        # particles above / below the fitted defocus
    df = 12000.0
    mic = simulate(vol, apix, A, xy, dz, H, W, optics, df, noise=0.6)
    exh = mode == "exhaustive"
    basis = mode == "fast_basis"                               # the sieve through a low-rank basis (search_svd)
    mode = "fast" if basis else mode
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=12.0 if exh else 8.0, psi_step=12.0 if exh else 8.0,
                                   defocus_range_a=400.0, defocus_step_a=400.0, mode=mode, sieve_res_a=6.0,
                                   sieve_energy=0.98 if basis else 0.0,
                                   sieve_step=10.0, sieve_z=3.0, diameter_a=60.0, template_box_a=80.0,
                                   min_dist_frac=1.5, site_radius=3, false_positives=0.01, prescreen_z=0.0)
    S = tm2d.Search(vol, apix, s, (H, W), apix, optics, 60.0, gpu.default())
    r = S.run(mic, apix, df, df, 0.0)
    truth = np.array(xy, float) * apix
    kept = r["z"] >= r["threshold"]
    mp, mr = match(r["xy_a"][kept], truth, 5.0)
    assert mr.mean() >= 8 / 9, (mode, mr.mean(), r["z"], r["threshold"])
    assert mp.mean() >= 0.9, (mode, mp.mean(), r["z"][kept])
    from scipy.spatial import cKDTree
    d, j = cKDTree(truth).query(r["xy_a"][kept][mp])
    assert np.median(d) < 1.0, d                               # A: sub-pixel at 2.5 A/px
    Af = euler_to_matrix(torch.tensor(r["rot"][kept][mp]), torch.tensor(r["tilt"][kept][mp]),
                         torch.tensor(r["psi"][kept][mp]))
    e = ang_err(Af, A[j])
    assert np.median(e) < 4.0, e                               # refined to a quarter of the step
    dzf = r["dz"][kept][mp]
    assert (np.sign(dzf) == np.sign(dz[j])).mean() >= 0.75, (dzf, dz[j])


def test_asymmetric_unit_covers_so3():
    """Every random orientation has a grid orientation (the asymmetric unit x all psi) within ~the step, up to D2."""
    A = tm2d.orientations(10.0, 10.0, "D2")
    n_c1 = len(tm2d.orientations(10.0, 10.0, "C1"))
    assert abs(len(A) / n_c1 - 0.25) < 0.02
    g = torch.Generator().manual_seed(0)
    q = torch.randn(200, 4, generator=g)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    R = torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)
    ops = symmetry_ops("D2")
    best = np.full(len(R), 180.0)
    for i in range(0, len(A), 4096):
        tr = torch.einsum("nij,msij->nms", R.double(), (A[i:i + 4096, None] @ ops[None]).double())
        e = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1))).amin((1, 2)).numpy()
        best = np.minimum(best, e)
    assert best.max() < 10.0, best.max()


def test_threshold_follows_trials():
    """cisTEM's 7.75 - 7.8: a 4k x 4k micrograph and ~1.6 million orientations (C1, 2.5 / 1.5 deg) x 8 defocus planes;
    one expected false positive among pixels x trials of N(0, 1)."""
    t = tm2d.threshold_for(4096 * 4096, 1.6e6 * 8)
    assert 7.7 < t < 7.85, t
    assert tm2d.threshold_for(1e6, 1e5) < tm2d.threshold_for(1e6, 1e7)
    assert math.isclose(0.5 * math.erfc(t / math.sqrt(2)) * 4096 * 4096 * 1.6e6 * 8, 1.0, rel_tol=1e-3)
    assert tm2d.threshold_for(4096 * 4096, 1.6e6 * 8, 10.0) < t


def test_templatematch_job_feeds_extract_and_refine3d(tmp_path):
    """As a job: picks in the picks table (Extract reads them), poses by uid in its particles table; an Extract of the
    picks gets the poses through jobs._posed_particles (shift 0) and a Refine3D can be made on them (its map.mrc)."""
    import mrcfile
    from celeris import jobs
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project, particle_uids
    apix, H, W = 1.5, 480, 480
    vol = atoms_map()
    mp = str(tmp_path / "template.mrc")
    with mrcfile.new(mp) as f:
        f.set_data(vol.astype(np.float32))
        f.voxel_size = apix
    rng = np.random.default_rng(4)
    f = tmp_path / "raw" / "mov_000.tif"
    f.parent.mkdir(parents=True)
    f.write_bytes(rng.bytes(4096))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, dose_total=40, kv=300.0, cs_mm=2.7, amp_contrast=0.07,
                                                   figures="none"))
    xy = [(x, y) for y in (90, 240, 390) for x in (90, 240, 390)]
    A = euler_to_matrix(torch.tensor(rng.uniform(-180, 180, 9)), torch.tensor(np.degrees(np.arccos(rng.uniform(-1, 1, 9)))),
                        torch.tensor(rng.uniform(-180, 180, 9)))
    df = 12000.0
    img = simulate(vol, apix, A, xy, np.zeros(9), H, W, Optics(300.0, 2.7, 0.07), df, noise=0.6).cpu().numpy()
    mid = int(prj.movies()["id"].iloc[0])
    path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
    prj.write_mrc(path, img, apix, "float32")
    prj.add_micrograph(mc, mid, path, apix, img.shape, pp.CTFFit(df, df, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    s = tm2d.TemplateMatchSettings(template_file=mp, res_a=5.0, angle_step=8.0, psi_step=8.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, sieve_res_a=6.0, sieve_step=10.0, sieve_z=3.0,
                                   diameter_a=60.0, template_box_a=80.0, min_dist_frac=1.5, site_radius=3,
                                   false_positives=0.01, prescreen_z=0.0, figures="none",
                                   threshold_by="z", decoy_share=0.0)    # (z mechanics: no decoys)
    tj = tm2d.templatematch_job(prj, mc, None, s)
    summ = tm2d.run_templatematch(prj, tj)
    # 7-8 of the 9: the 8th site sits at the threshold (z 7.03 vs 6.99 with the template 1.2 % off in pixel size
    # (map_to_box rounding its box to an even size), 6.98 at the exact pixel size)
    assert summ["picks"] >= 7 and prj.job(tj.id).status == "finished"
    z = prj.picks(tj, mid)
    k = np.asarray(z["keep"], bool)
    got, hit = match(z["xy_a"][k], np.array(xy, float) * apix, 5.0)
    assert hit.mean() >= 7 / 9 and got.mean() >= 0.9
    poses = prj.table(tj, "particles").read()
    assert set(poses["uid"]) == set(particle_uids(prj.movie(mid)["fingerprint"], z["xy_a"]))
    assert jobs.pose_particles(prj, prj.job(tj.id)).id == tj.id
    ex = pl.extract_job(prj, prj.job(tj.id), pl.ExtractSettings(raw_box=64))
    pl.run(prj, [ex])
    assert len(prj.particles(ex)) == int(k.sum())
    src, ps, t_start, half, n_dup, dist = jobs._posed_particles(prj, prj.job(ex.id), prj.job(ex.id), prj.job(tj.id))
    assert src.N == int(k.sum()) and n_dup == 0 and np.abs(t_start).max() < 0.06    # boxes centred at the picks
    assert np.allclose(np.sort(ps["fit"]), np.sort(z["score"][k]), atol=1e-4)
    rj = jobs.refine3d_job(prj, ex, prj.job(tj.id), None, jobs.Refine3DSettings(sym="C1"))
    assert rj.params["reference"] == tj.id and jobs._reference_map(prj.job(tj.id))[0].shape == vol.shape
    # the page's numbers: one line per micrograph, the live snapshot; a new threshold is a new TemplateMatch job
    import json
    import os
    rec = tm2d.mic_records(prj.job(tj.id))
    assert list(rec) == [prj.movie(mid)["stem"]] and rec[prj.movie(mid)["stem"]]["picks"] == int(k.sum())
    with open(os.path.join(prj.job(tj.id).path, "live.json"), encoding="utf-8") as fh:
        lv = json.load(fh)
    assert lv["done"] == lv["total"] == 1 and lv["picks"] == int(k.sum()) and sum(lv["z_kept"]) == int(k.sum())
    th2 = float(np.sort(z["score"][k])[2]) + 1e-4                  # drops the three weakest picks
    nj = tm2d.rethreshold(prj, prj.job(tj.id), th2)
    assert nj.type == "TemplateMatch" and nj.status == "finished"
    assert prj.summary_of(nj)["picks"] == int(k.sum()) - 3
    z2 = prj.picks(nj, mid)
    assert np.array_equal(np.asarray(z2["keep"], bool), np.asarray(z["score"]) >= th2)
    p2 = prj.table(nj, "particles").read()
    assert int(np.sum(p2["keep"])) == int(k.sum()) - 3 and jobs.pose_particles(prj, nj).id == nj.id
    assert tm2d.mic_records(nj)[prj.movie(mid)["stem"]]["picks"] == int(k.sum()) - 3
    # the sieve's basis size M and its template energy: in the micrograph's line where the low-rank sieve ran (a GPU
    # with Triton), kept when a new threshold writes the line again
    stem = prj.movie(mid)["stem"]
    b0 = rec[stem].get("sieve_basis")
    assert (b0 is not None) == tm2d_search.svd_fused(gpu.default())
    if b0 is not None:
        assert b0 > 0 and 0.9 < rec[stem]["sieve_share"] <= 1.0
    assert tm2d.mic_records(nj)[stem].get("sieve_basis") == b0


def test_low_memory_batching_same_picks():
    """A tiny working budget (one site per block, small template chunks and FFT batches, refinement a few sites at a
    time) finds the same picks with the same z, poses and depths as the default one."""
    apix, H, W = 1.5, 360, 360
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    rng = np.random.default_rng(5)
    xy = [(x, y) for y in (90, 270) for x in (90, 270)]
    A = euler_to_matrix(torch.tensor(rng.uniform(-180, 180, 4)), torch.tensor(np.degrees(np.arccos(rng.uniform(-1, 1, 4)))),
                        torch.tensor(rng.uniform(-180, 180, 4)))
    df = 12000.0
    mic = simulate(vol, apix, A, xy, np.array([-400.0, 400.0, 0.0, 400.0]), H, W, optics, df, noise=0.6)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=10.0, psi_step=10.0, defocus_range_a=400.0, defocus_step_a=400.0,
                                   sieve_res_a=6.0, sieve_step=12.0, sieve_z=3.0, diameter_a=60.0, template_box_a=80.0,
                                   min_dist_frac=1.5, site_radius=2, false_positives=0.01, prescreen_z=2.0)
    S = tm2d.Search(vol, apix, s, (H, W), apix, optics, 60.0, gpu.default())
    big = S.run(mic, apix, df, df, 0.0)
    S.work = 200_000                 # bytes: blocks of one site, 64 templates, 4 sites refined at a time
    small = S.run(mic, apix, df, df, 0.0)
    assert len(big["z"]) == len(small["z"]) and len(big["z"]) >= 4
    assert np.allclose(big["xy_a"], small["xy_a"], atol=1e-3)
    assert np.allclose(big["z"], small["z"], rtol=1e-4)
    assert np.allclose(big["dz"], small["dz"], atol=1e-2)
    assert np.allclose(big["rot"], small["rot"], atol=1e-3) and np.allclose(big["psi"], small["psi"], atol=1e-3)


def test_fast_mode_finds_deep_particles():
    """Thick ice / lamellae: particles 1200-1600 A above and below the micrograph's fitted defocus. With the sieve and
    the pre-screen at the central plane only (depth_planes=1, the legacy sieve mode) the high-resolution pre-screen
    sees them at the wrong defocus (phase error ~3 rad at 5 A) and drops most; with the depth planes (0: auto, 3
    planes over +-1600 A at 5 A) they are found, with their defocus - in the cascade too (sieve and middle stage)."""
    apix, H, W = 1.5, 480, 480
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    rng = np.random.default_rng(7)
    xy = [(x, y) for y in (90, 240, 390) for x in (90, 240, 390)]
    n = len(xy)
    A = euler_to_matrix(torch.tensor(rng.uniform(-180, 180, n)), torch.tensor(np.degrees(np.arccos(rng.uniform(-1, 1, n)))),
                        torch.tensor(rng.uniform(-180, 180, n)))
    dz = np.array([-1600.0, -1400.0, -1200.0, 1200.0, 0.0, 1400.0, 1600.0, -1500.0, 1500.0])
    df = 12000.0
    mic = simulate(vol, apix, A, xy, dz, H, W, optics, df, noise=0.6)
    truth = np.array(xy, float) * apix
    rec = {}
    for mode, planes in (("sieve", 1), ("sieve", 0), ("fast", 0)):
        s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=8.0, psi_step=8.0, defocus_range_a=1600.0,
                                       defocus_step_a=200.0, sieve_res_a=6.0, sieve_step=10.0, sieve_z=3.0,
                                       diameter_a=60.0, template_box_a=90.0, min_dist_frac=1.5, site_radius=3,
                                       false_positives=0.01, prescreen_z=5.0, depth_planes=planes, mode=mode)
        S = tm2d.Search(vol, apix, s, (H, W), apix, optics, 60.0, gpu.default())
        r = S.run(mic, apix, df, df, 0.0)
        kept = r["z"] >= r["threshold"]
        mp, mr = match(r["xy_a"][kept], truth, 5.0)
        rec[mode, planes] = (mr, r, kept, mp)
    assert len(tm2d.depth_grid(1600.0, 5.0, optics.wavelength)) == 3
    assert rec["sieve", 1][0].mean() <= 0.5, rec["sieve", 1][0]   # the central plane alone misses most of them
    from scipy.spatial import cKDTree
    for key in (("sieve", 0), ("fast", 0)):                     # the cascade: sieve planes, middle-stage planes
        mr, r, kept, mp = rec[key]
        assert mr.mean() >= 8 / 9, (key, mr, r["z"], r["threshold"])
        _, j = cKDTree(truth).query(r["xy_a"][kept][mp])
        assert np.median(np.abs(r["dz"][kept][mp] - dz[j])) < 150, (key, r["dz"][kept][mp], dz[j])


def test_depth_stats_plane():
    """The ice plane from the picks' depths: tilt, its direction, the spread about it; robust to a few outliers."""
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 3000, (2000, 2))
    a, b = math.tan(math.radians(4.0)) * math.cos(math.radians(30)), math.tan(math.radians(4.0)) * math.sin(math.radians(30))
    dz = a * xy[:, 0] + b * xy[:, 1] - 150 + rng.uniform(-100, 100, 2000)
    dz[:30] = 1200.0
    d = tm2d.depth_stats(xy, dz)
    assert abs(d["ice_tilt_deg"] - 4.0) < 0.3 and abs(d["ice_tilt_dir_deg"] - 30.0) < 5
    assert 160 < d["depth_spread_a"] < 200                    # 90 % of a 200 A wide uniform layer
    assert tm2d.depth_stats(xy[:5], dz[:5])["ice_tilt_deg"] is None


def test_templatematch_curate_input(tmp_path):
    """A TemplateMatch job with a Curate job (as a Pick job's curate) waits for it and keeps it in its parameters,
    where its run and the Extract job read it."""
    from celeris.project import Project
    from celeris.tm2d import TemplateMatchSettings, templatematch_job
    p = Project(str(tmp_path / "prj"))
    mc = p.new_job("MotionCtf", {}, [], "mc")
    cur = p.new_job("Curate", {"micrographs": mc.id}, [mc], "cur")
    s = TemplateMatchSettings(template_file=str(tmp_path / "none.mrc"), diameter_a=120.0, curate=cur.id)
    j = templatematch_job(p, mc, None, s)
    assert cur.id in p.job(j.id).inputs and p.job(j.id).params["curate"] == cur.id


def test_fourier_site_search_matches_real_space():
    """search_sites_f (correlations on the band in Fourier space, planes as CTF products, no inverse transforms) gives
    search_sites' per-pixel statistics."""
    apix = 1.5
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=15.0, psi_step=15.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, mode="exhaustive", diameter_a=60.0, template_box_a=80.0)
    S = tm2d.Search(vol, apix, s, (240, 240), apix, optics, 60.0, gpu.default())
    g = torch.Generator().manual_seed(0)
    wh = tm2d.whiten(torch.randn(240, 240, generator=g).to(gpu.default()), apix, S.wa, True)
    tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh)
    yx = np.array([[40, 50], [72, 72], [100, 60]])                      # on the 2.5 A grid (144 px)
    ctf = tm2d.ctf_rows(12000.0, 12000.0, 0.0, S.dz)
    a = tm2d.search_sites(wh, tm, S.A[:600], ctf, yx, 1)
    b = tm2d.search_sites_f(wh, tm, S.A[:600], ctf, yx, 1)
    tol = 2e-2 if gpu.is_gpu(gpu.default()) else 1e-3                 # fp16 on a GPU
    assert (a["z"] - b["z"]).abs().max().item() < tol
    assert ((a["std"] - b["std"]).abs() / a["std"]).max().item() < 1e-2


def test_orient_peaks_and_final_picks_keep_overlapping_particles():
    """Two maxima close together: one site when they have the same orientation (a particle's shoulder), two when the
    orientations differ (particles overlapping in projection); the final picks the same, with a hard limit at md / 2."""
    dev = gpu.default()
    z = torch.zeros(64, 64, device=dev)
    z[30, 30], z[30, 36] = 9.0, 8.0
    A = tm2d.orientations(30.0, 30.0, "C1")
    far = int(torch.nonzero(torch.einsum("nij,ij->n", A, A[0]) < 0)[0])     # an orientation > 90 deg from A[0]
    for other, n_exp in ((0, 1), (far, 2)):
        idx = torch.zeros(64, 64, dtype=torch.long, device=dev)
        idx[30, 36] = other
        q = tm2d.quaternions(A)[idx.cpu()].to(dev)
        yx = tm2d.orient_peaks(z, q, 10.0, 15.0, 5.0, (0, 64, 0, 64))
        assert len(yx) == n_exp, (other, yx)
    xy = np.array([[0.0, 0.0], [60.0, 0.0], [30.0, 0.0]])
    zz = np.array([9.0, 8.0, 7.0])
    same = A[[0, 0, far]]
    keep = tm2d.final_picks(xy, same, zz, 100.0)
    assert keep.tolist() == [True, False, False]                   # 60 A: same orientation; 30 A: within md / 2
    keep = tm2d.final_picks(xy, A[[0, far, far]], zz, 100.0)
    assert keep.tolist() == [True, True, False]


def test_final_picks_keep_close_picks_at_other_depths():
    """Within md / 2 of a better pick: dropped at a similar depth, kept when the depths (defocus offsets) differ by
    more than depth_a - two particles overlapping in projection."""
    A = tm2d.orientations(30.0, 30.0, "C1")
    far = int(torch.nonzero(torch.einsum("nij,ij->n", A, A[0]) < 0)[0])
    xy = np.array([[0.0, 0.0], [30.0, 0.0], [0.0, 35.0]])
    zz = np.array([9.0, 8.0, 7.5])
    dz = np.array([0.0, 500.0, 40.0])
    AA = A[[0, far, far]]
    assert tm2d.final_picks(xy, AA, zz, 100.0).tolist() == [True, False, False]
    assert tm2d.final_picks(xy, AA, zz, 100.0, dz=dz, depth_a=150.0).tolist() == [True, True, False]


def test_fft_grid_sizes():
    """The padded grid: 2-3-5-7-smooth even sizes at least as large as the image (1084 = 4 x 271 is not)."""
    for n in (1084, 1526, 97, 2480):
        sz = tm2d.smooth_sizes(n)
        assert sz and all(v >= n and v % 2 == 0 for v in sz)
        for v in sz:
            r = v
            for p in (2, 3, 5, 7):
                while r % p == 0:
                    r //= p
            assert r == 1
    Ny, Nx = tm2d.fft_grid(1084, 1526, gpu.default())
    assert Ny in tm2d.smooth_sizes(1084) and Nx in tm2d.smooth_sizes(1526)


def test_fused_reduction_matches_torch():
    """_reduce (the fused kernel on a GPU) gives torch's per-pixel max / argmax / sums and second-best trial."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(1)
    A = tm2d.orientations(30.0, 30.0, "C1")
    Q = tm2d.quaternions(A).float().contiguous().to(dev)
    my, mx, Ny, Nx = 37, 45, 40, 48
    ca2 = math.cos(math.radians(20.0) / 2)
    out = []
    for red in (None, False):
        tm2d_search._REDUCE = red
        st = dict(mxv=torch.full((my, mx), -1e30, device=dev), arg=torch.zeros((my, mx), dtype=torch.int32, device=dev),
                  mx2=torch.full((my, mx), -1e30, device=dev), arg2=torch.zeros((my, mx), dtype=torch.int32, device=dev),
                  a1=torch.zeros((my, mx), device=dev), a2=torch.zeros((my, mx), device=dev))
        gg = torch.Generator().manual_seed(1)
        for off in range(0, 40, 8):
            cc = torch.randn(8, Ny, Nx, generator=gg).to(dev)
            tm2d._reduce(cc, my, mx, st["mxv"], st["arg"], off, st["a1"], st["a2"], True,
                         (st["mx2"], st["arg2"], Q, 1, ca2))
        out.append(st)
    tm2d_search._REDUCE = None
    a, b = out
    for k in ("mxv", "mx2", "a1", "a2"):
        assert torch.allclose(a[k], b[k], atol=1e-4), k
    assert torch.equal(a["arg"], b["arg"]) and torch.equal(a["arg2"], b["arg2"])
    del g


def test_fast_mode_with_many_defocus_planes():
    """More than 64 defocus planes (a thick lamella searched finely: +-2000 A in 50 A steps) in the fast cascade: every
    plane's correlation at the best pixel is what the defocus parabola reads, kept whatever the number of planes."""
    apix, H, W = 1.5, 240, 240
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    A = euler_to_matrix(torch.tensor([20.0]), torch.tensor([70.0]), torch.tensor([-40.0]))
    df = 12000.0
    mic = simulate(vol, apix, A, [(120, 120)], [300.0], H, W, optics, df, noise=0.3)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=10.0, psi_step=10.0, defocus_range_a=2000.0,
                                   defocus_step_a=50.0, sieve_res_a=6.0, sieve_step=12.0, sieve_z=3.0, diameter_a=60.0,
                                   template_box_a=80.0, min_dist_frac=1.5, false_positives=0.01, mode="fast")
    S = tm2d.Search(vol, apix, s, (H, W), apix, optics, 60.0, gpu.default())
    assert len(S.dz) > 64
    r = S.run(mic, apix, df, df, 0.0)
    k = np.argmin(np.hypot(*(r["xy_a"] - [120 * apix, 120 * apix]).T))
    assert np.hypot(*(r["xy_a"][k] - [120 * apix, 120 * apix])) < 3.0, r["xy_a"]
    assert abs(r["dz"][k] - 300.0) < 150.0, r["dz"][k]


def test_positions_on_a_rectangular_micrograph():
    """x and y are binned by different factors when the sizes do not round alike (480 x 1502 px of 1 A at 2 A/px: 240
    and 752 px, 2 and 1.997 A/px; K3 5760 x 4092 at 0.5 A/px binned to 1.75 A/px: 1.6 A at the far edge): positions in
    A far along x use x's own pixel size (with y's: 2 A off at x = 1450 A here)."""
    apix, H, W = 1.0, 480, 1502
    vol = atoms_map(apix=1.0, b=84)
    optics = Optics(300.0, 2.7, 0.07)
    xy = [(100, 240), (1450, 240)]
    A = euler_to_matrix(torch.tensor([20.0, 110.0]), torch.tensor([70.0, 40.0]), torch.tensor([-40.0, 60.0]))
    df = 12000.0
    mic = simulate(vol, apix, A, xy, [0.0, 0.0], H, W, optics, df, noise=0.3)
    s = tm2d.TemplateMatchSettings(res_a=4.0, angle_step=12.0, psi_step=12.0, defocus_range_a=0.0, sieve_res_a=6.0,
                                   sieve_step=12.0, sieve_z=3.0, diameter_a=60.0, template_box_a=90.0,
                                   min_dist_frac=1.5, false_positives=0.01, mode="fast")
    S = tm2d.Search(vol, apix, s, (H, W), apix, optics, 60.0, gpu.default())
    r = S.run(mic, apix, df, df, 0.0)
    truth = np.array(xy, float) * apix
    from scipy.spatial import cKDTree
    d, _ = cKDTree(r["xy_a"]).query(truth)
    assert d.max() < 1.0, (d, r["xy_a"])


def test_template_bias_warning_inside_the_search_band():
    """A map at TemplateMatch poses whose FSC crosses inside the search band is flagged (picks on noise reach a masked
    FSC 0.143 at ~1.06 x the search resolution: records/benchmarks/tm2d-audit.md); one past the band is not."""
    from celeris.reconstruct import template_bias_warning
    assert template_bias_warning(3.82, 3.5)                       # a lamella reconstruction at a 3.5 A search
    assert template_bias_warning(3.5, 3.5)
    assert template_bias_warning(3.26, 3.5) is None               # beta-gal: the crossing lies past the band
    assert template_bias_warning(float("nan"), 3.5) is None
    assert template_bias_warning(4.0, 0.0) is None


def test_final_picks_depth_rule_is_a_3d_distance():
    """Two picks 60 A apart in the image are both kept only when their centres are > depth_a apart in 3D: 150 A in
    depth (3D 162 A) is too close for depth_a 205 A (two particles cannot overlap like that), 250 A (3D 257 A) is not."""
    A = tm2d.orientations(30.0, 30.0, "C1")
    far = int(torch.nonzero(torch.einsum("nij,ij->n", A, A[0]) < 0)[0])
    xy = np.array([[0.0, 0.0], [60.0, 0.0]])
    zz = np.array([9.0, 8.0])
    AA = A[[0, far]]
    assert tm2d.final_picks(xy, AA, zz, 137.0, dz=np.array([0.0, 150.0]), depth_a=205.0).tolist() == [True, False]
    assert tm2d.final_picks(xy, AA, zz, 137.0, dz=np.array([0.0, 250.0]), depth_a=205.0).tolist() == [True, True]


def test_final_picks_depth_rule_stays_within_half_the_minimum_distance():
    """The 3D rule applies within md / 2 only: two picks 72 A apart in the image (md 137 A) with unrelated poses both
    stay whatever their depths (extended to md, the rule dropped picks at deposited peaks: recall 0.923 -> 0.898 on 30
    lamella images, record tm2d-depth-duplicates); 50 A apart and 150 A in depth (3D 158 A < depth_a 205 A) only the
    best; 50 A apart and 300 A in depth (3D 304 A) both."""
    A = tm2d.orientations(30.0, 30.0, "C1")
    far = int(torch.nonzero(torch.einsum("nij,ij->n", A, A[0]) < 0)[0])
    zz = np.array([9.0, 8.0])
    AA = A[[0, far]]
    at = lambda x: np.array([[0.0, 0.0], [x, 0.0]])
    assert tm2d.final_picks(at(72.0), AA, zz, 137.0, dz=np.array([0.0, 150.0]), depth_a=205.0).tolist() == [True, True]
    assert tm2d.final_picks(at(50.0), AA, zz, 137.0, dz=np.array([0.0, 150.0]), depth_a=205.0).tolist() == [True, False]
    assert tm2d.final_picks(at(50.0), AA, zz, 137.0, dz=np.array([0.0, 300.0]), depth_a=205.0).tolist() == [True, True]
    assert tm2d.final_picks(at(50.0), AA, zz, 137.0).tolist() == [True, False]          # no depths: md / 2 in the image


def test_orient_peaks_best_first_blocks_match_the_full_list():
    """orient_peaks(max_peaks=k) judged best first in blocks gives the first k of the full computation: a noise-like
    z-map whose 3 x 3 maxima above the floor are tens of thousands (an exhaustive search's z-map above min_z)."""
    g = torch.Generator().manual_seed(0)
    z = torch.randn(600, 600, generator=g) + 5.4
    q = torch.nn.functional.normalize(torch.randn(600, 600, 4, generator=g), dim=-1)
    full = tm2d.orient_peaks(z, q, 3.0, 15.0, 5.0, (0, 600, 0, 600))
    assert len(full) > 20000                                     # more than one block of 4 x 5000
    part = tm2d.orient_peaks(z, q, 3.0, 15.0, 5.0, (0, 600, 0, 600), max_peaks=5000)
    assert np.array_equal(part, full[:5000])


def test_svd_max_matches_matrix_products():
    """_svd_max (the fused GEMM + running max kernel on a GPU) gives the per-pixel max / argmax / second-best trial of
    the coefficients' products (_svd_max_torch: matrix products reduced by _reduce in tiles of SVD_BT trials)."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(2)
    A = tm2d.orientations(20.0, 20.0, "C1")
    T, Kp, P = len(A), 2 * tm2d.SVD_BK, 1000
    dt = torch.float16 if gpu.is_gpu(dev) else torch.float32
    Tp = tm2d.triton_cdiv(T, tm2d.SVD_BT) * tm2d.SVD_BT
    Acf = torch.zeros(Tp, Kp, dtype=dt, device=dev)
    Acf[:T] = (torch.randn(T, Kp, generator=g) / math.sqrt(Kp)).to(dev, dt)
    U = torch.zeros(Kp, tm2d.triton_cdiv(P, tm2d.SVD_BP) * tm2d.SVD_BP, dtype=dt, device=dev)
    U[:, :P] = torch.randn(Kp, P, generator=g).to(dev, dt)
    Q = tm2d.quaternions(A).float().contiguous().to(dev)
    ca2 = math.cos(math.radians(20.0) / 2)
    out = []
    for fused in (True, False):
        mxv, mx2 = torch.empty(P, device=dev), torch.empty(P, device=dev)
        arg, arg2 = (torch.empty(P, dtype=torch.int32, device=dev) for _ in range(2))
        sec = (mx2, arg2, Q, 1, ca2)
        if fused:
            tm2d._SVD_CONFIG.clear()
            tm2d._svd_max(Acf, U, P, T, mxv, arg, sec)
            if gpu.is_gpu(dev) and tm2d_search._TRITON:              # the kernel ran (no silent fallback)
                assert tm2d._SVD_CONFIG
        else:
            tm2d._svd_max_torch(Acf, U, P, T, mxv, arg, sec, int(1e6))      # (several pixel blocks)
        out.append((mxv, arg, mx2, arg2))
    (m1, a1, s1, b1), (m0, a0, s0, b0) = out
    ref = (Acf[:T].float() @ U[:, :P].float()).max(0)
    assert torch.allclose(m0, ref.values, atol=1e-5) and torch.equal(a0.long(), ref.indices)
    tol = 5e-3 if gpu.is_gpu(dev) else 1e-5                    # fp16 sums of each block of components
    assert (m1 - m0).abs().max().item() < tol
    assert (a1 == a0).float().mean().item() >= 0.99            # near-ties may swap
    same = a1 == a0
    assert (s1 - s0)[same].abs().max().item() < 2 * tol and (b1 == b0)[same].float().mean().item() >= 0.97


def test_svd_sieve_matches_full_search():
    """search_svd (the templates through a basis of their leading eigenvectors, maps in strips) gives search_full's
    per-pixel max, trial and z with (nearly) every component, and at a share of 0.98 z about sqrt(0.98) of it at the
    particles; strips of a few rows give the same maps as one strip."""
    apix = 1.5
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    rng = np.random.default_rng(5)
    xy = [(x, y) for y in (60, 150) for x in (60, 160)]
    A0 = euler_to_matrix(torch.tensor(rng.uniform(-180, 180, 4)), torch.tensor(rng.uniform(20, 160, 4)),
                         torch.tensor(rng.uniform(-180, 180, 4)))
    mic = simulate(vol, apix, A0, xy, np.zeros(4), 210, 230, optics, 12000.0, noise=0.4)
    s = tm2d.TemplateMatchSettings(res_a=6.0, angle_step=12.0, psi_step=12.0, defocus_range_a=0.0, mode="exhaustive",
                                   diameter_a=60.0, template_box_a=72.0)
    S = tm2d.Search(vol, apix, s, tuple(mic.shape), apix, optics, 60.0, gpu.default())
    wh = tm2d.whiten(mic, apix, S.wa, True)
    tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh)
    ctf = tm2d.ctf_rows(12000.0, 12000.0, 0.0, np.zeros(1))
    full = tm2d.search_full(wh, tm, S.A, ctf, second_deg=20.0)
    x0, x1, y0, y1 = wh.inside
    tol = 6e-2 if gpu.is_gpu(gpu.default()) else 2e-3     # (RTX 5090: max 0.026-0.031 from run to run, same input;
                                                          # RTX 2080 Ti with simulate()'s unwrapped particles: 0.046)
    info = {}
    one = tm2d.search_svd(wh, tm, S.A, ctf, second_deg=20.0, energy=1.0, info=info)
    if info.get("fallback") and torch.device(gpu.default()).type == "mps":
        pytest.skip("MPS has no fused low-rank kernel (Triton, CUDA): search_svd searches plainly")
    assert info["captured"] > 0.9999
    rel = 2e-3 if gpu.is_gpu(gpu.default()) else 0.0                 # fp16 maps and coefficients: relative error
    for k in ("max", "z", "mean"):
        d = (one[k] - full[k]).abs() - rel * full[k].abs()
        assert d[y0:y1, x0:x1].max().item() < tol * (4 if k == "z" else 1), k
    assert ((one["std"] - full["std"]).abs() / full["std"])[y0:y1, x0:x1].max().item() < 1e-2
    assert (one["arg"] == full["arg"])[y0:y1, x0:x1].float().mean().item() > 0.97
    # the second-best trial is tracked per batch of trials (search_full: its FFT batches, here tiles of SVD_BT)
    assert ((one["max2"] - full["max2"]).abs() < tol)[y0:y1, x0:x1].float().mean().item() > 0.9
    info2 = {}
    strips = tm2d.search_svd(wh, tm, S.A, ctf, second_deg=20.0, energy=1.0, info=info2,
                             work=int(6e7 if gpu.is_gpu(gpu.default()) else 1.2e8))     # (fp16 coefficients: half)
    assert info2["strips"] >= 2
    for k in ("max", "z", "mean", "std"):                      # (the basis summed in other chunks)
        assert ((strips[k] - one[k]).abs() - rel * one[k].abs()).max().item() < tol * (4 if k == "z" else 2), k
    assert ((strips["max2"] - one["max2"]).abs() < tol).float().mean().item() > 0.99
    fb = {}                                                  # a basis too large for the budget: search_full
    plain = tm2d.search_svd(wh, tm, S.A, ctf, energy=1.0, work=int(1e5), info=fb)
    assert fb.get("fallback") == "search_full" and torch.equal(plain["arg"], tm2d.search_full(wh, tm, S.A, ctf,
                                                                                               work=int(1e5))["arg"])
    part = tm2d.search_svd(wh, tm, S.A, ctf, energy=0.98)
    assert 0.97 < part["captured"] < 0.99
    pk = torch.tensor([[round(y * apix / wh.apix), round(x * apix / wh.apix)] for x, y in xy])
    zf = torch.stack([full["z"][y - 1:y + 2, x - 1:x + 2].max() for y, x in pk.tolist()])
    zp = torch.stack([part["z"][y - 1:y + 2, x - 1:x + 2].max() for y, x in pk.tolist()])
    assert (zf > 5).all(), zf
    assert ((zp / zf - math.sqrt(part["captured"])).abs() < 0.03).all(), (zp / zf, part["captured"])


def test_dedup_orient_rounds_match_the_sequential_greedy():
    """_dedup_orient's suppression in rounds over the pairs (_greedy_keep) keeps the sites the sequential best-first
    loop keeps, on a crowded set with chains of suppression."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(4)
    n = 4000
    xy = rng.uniform(0, 400, (n, 2))
    z = rng.normal(size=n)
    A = tm2d.orientations(30.0, 30.0, "C1")
    A = A[torch.as_tensor(rng.integers(0, len(A), n))]
    keep = tm2d._dedup_orient(xy, A, z, 12.0, 40.0)
    o = np.argsort(-z)
    q = tm2d.quaternions(A[torch.as_tensor(o)]).numpy()
    xs = xy[o]
    alive = np.ones(n, bool)
    ca = math.cos(math.radians(40.0) / 2)
    for i, js in enumerate(cKDTree(xs).query_ball_point(xs, 12.0)):
        if not alive[i] or len(js) < 2:
            continue
        js = np.asarray(js)
        js = js[js > i]
        if len(js):
            alive[js[np.abs(q[js] @ q[i]) >= ca]] = False
    ref = np.sort(o[alive])
    assert 0.2 * n < len(ref) < 0.95 * n
    assert np.array_equal(keep, ref)



def test_failed_sieve_kernel_leaves_the_other_kernels_on(monkeypatch):
    """When every launch config of the low-rank sieve kernel fails, only that kernel is turned off (_SVD_OFF): the
    result comes from matrix products, and _TRITON (the reduce / slice / vectors kernels) stays as it was."""
    from celeris import gpu as gpu_
    from celeris import tm2d_search as tm_

    def broken(*a, **k):
        raise RuntimeError("out of shared memory")

    class Kern:
        def __getitem__(self, grid):
            return broken
    monkeypatch.setattr(tm_, "_TRITON", True)
    monkeypatch.setattr(tm_, "_SVD_OFF", False, raising=False)
    monkeypatch.setattr(tm_, "_svd_max_kernel", lambda second, acc16: Kern())
    monkeypatch.setattr(tm_, "_reduce_kernel", lambda: None)
    monkeypatch.setattr(gpu_, "is_gpu", lambda d: True)
    g = torch.Generator().manual_seed(0)
    T, Kp, P = 2 * tm_.SVD_BT, tm_.SVD_BK, 300
    A = torch.randn(T, Kp, generator=g).half()
    U = torch.randn(Kp, P, generator=g).half()
    mxv, arg = torch.empty(P), torch.empty(P, dtype=torch.int32)
    tm_._svd_max(A, U, P, T, mxv, arg, None, work=int(1e8))
    want = (A.float() @ U.float()).max(0)
    assert torch.allclose(mxv, want.values, atol=1e-4) and torch.equal(arg.long(), want.indices)
    assert tm_._TRITON is True and tm_._SVD_OFF is True


def test_svd_basis_eigh_falls_back_to_float64(monkeypatch):
    """A rod-shaped template's Gram matrix has many near-zero eigenvalues; float32 eigh on a GPU failed on one ("the
    algorithm failed to converge ... ill-conditioned", a TemplateMatch job at 8 A). That failure (raised here by a
    patched eigh, as it cannot be produced on demand) now falls back to float64 on the CPU, with the same basis."""
    apix = 1.5
    b = 56
    c = (torch.arange(b, dtype=torch.float32) - b // 2) * apix
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    vol = torch.zeros(b, b, b)
    for q in np.linspace(-30.0, 30.0, 25):                                  # a 60 A rod of Gaussian atoms along z
        for dx, dy in ((2.0, 0.0), (-1.0, 1.7), (-1.0, -1.7)):
            vol += torch.exp(-((x - dx) ** 2 + (y - dy) ** 2 + (z - q) ** 2) / (2 * 1.4 ** 2))
    vol = vol.numpy()
    optics = Optics(300.0, 2.7, 0.07)
    mic = torch.randn(160, 160, device=gpu.default())
    s = tm2d.TemplateMatchSettings(res_a=8.0, angle_step=15.0, psi_step=15.0, defocus_range_a=0.0, mode="exhaustive",
                                   diameter_a=66.0, template_box_a=72.0)
    S = tm2d.Search(vol, apix, s, tuple(mic.shape), apix, optics, 66.0, gpu.default())
    wh = tm2d.whiten(mic, apix, S.wa, True)
    tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh)
    band = tm2d.Band(tm)
    C = band.ctf(tm2d.ctf_rows(12000.0, 12000.0, 0.0, np.zeros(1)))
    work = int(2e8)
    ref = tm2d.svd_basis(band, S.A, C, 0.98, work)
    eigh = torch.linalg.eigh
    seen = []

    def failing(G):
        seen.append((G.device.type, G.dtype))
        if len(seen) == 1:
            raise torch.linalg.LinAlgError("linalg.eigh: The algorithm failed to converge because the input matrix is "
                                           "ill-conditioned or has too many repeated eigenvalues (error code: 1).")
        return eigh(G)
    monkeypatch.setattr(torch.linalg, "eigh", failing)
    fb = tm2d.svd_basis(band, S.A, C, 0.98, work)
    assert seen[1:] == [("cpu", torch.float64)]
    assert abs(fb["K"] - ref["K"]) <= 1 and abs(fb["captured"] - ref["captured"]) < 1e-3
    assert fb["E"].device == band.w.device
    E = gpu.exact(fb["E"])
    assert torch.allclose(E.T @ E, torch.eye(E.shape[1], dtype=E.dtype, device=E.device), atol=1e-4)
    k = min(fb["K"], ref["K"]) - 1                                          # (the last one may sit in a degenerate pair)
    Pr, Pf = gpu.exact(ref["E"][:, :k]), E[:, :k]
    assert (Pr.T @ Pf).square().sum() / k > 0.99                            # the same leading subspace
    rel = abs(float(fb["lam"].sum()) - float(ref["lam"].sum())) / float(ref["lam"].sum())
    assert rel < 0.02, rel


def test_membrane_constrained_search_finds_what_the_whole_grid_misses():
    """membrane "edge": sites in a band at membrane_offset_a outward from a traced vesicle, poses with the template's +z
    within membrane_cone_deg of the outward normal. Six particles standing on the vesicle (axis along the normal) at a
    signal where their z (5.2-6.6) lies under the whole micrograph's threshold (6.4) are all found above the
    constrained one (~5.1), in place and with the axis along the normal; the vesicle alone gives at most one pick."""
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_membranes2d import vesicle_image
    from celeris import membranes2d as m2
    apix, n, df = 2.0, 1024, 12000.0
    vol = atoms_map(b=48, apix=apix)
    optics = Optics(300.0, 2.7, 0.07)
    cx, cy, R, off = 1000.0, 1100.0, 500.0, 60.0
    phis = np.arange(6) * 60.0 + 15
    xy = [(int(round((cx + (R + off) * math.cos(math.radians(p))) / apix)),
           int(round((cy + (R + off) * math.sin(math.radians(p))) / apix))) for p in phis]
    spin = np.random.default_rng(2).uniform(0, 360, 6)
    # (spin, 90, 180 - phi): the map's +z drawn along image direction phi, the outward normal there
    A = euler_to_matrix(torch.tensor(spin), torch.full((6,), 90.0, dtype=torch.float64), torch.tensor((180.0 - phis) % 360))
    part = simulate(vol, apix, A, xy, np.zeros(6), n, n, optics, df, noise=0.0).cpu()
    ves = vesicle_image(n=n, apix=apix, cx=cx, cy=cy, r_a=R, noise=1.0, seed=3)
    hb = vol.shape[0] // 2                           # (the signal's sd in the particles' own boxes: the CTF's tails
    sd = torch.cat([part[y - hb:y + hb, x - hb:x + hb].reshape(-1) for x, y in xy]).std()   # reach beyond them)
    img = ves + 4.0 * part / float(sd)
    mm = m2.trace(ves, apix)
    s = tm2d.TemplateMatchSettings(res_a=6.0, angle_step=8.0, psi_step=8.0, defocus_range_a=0.0, sym="C1", diameter_a=60.0,
                                   template_box_a=80.0, mode="exhaustive", membrane="edge", membrane_offset_a=off,
                                   membrane_band_a=20.0, stats_orientations=0, min_dist_frac=1.0)
    dev = gpu.default()
    S = tm2d.Search(vol, apix, s, (n, n), apix, optics, 60.0, dev)
    r = S.run(img.to(dev), apix, df, df, 0.0, membranes=mm)
    x0, x1, y0, y1 = tm2d.whiten(img.to(dev), apix, S.wa, True).inside
    full_thr = tm2d.threshold_for((x1 - x0) * (y1 - y0), S.n_trials)
    assert r["threshold"] < full_thr - 1.0 and r["n_trials"] < S.n_trials / 20, (r["threshold"], full_thr)
    keep = r["z"] >= r["threshold"]
    got, hit = match(r["xy_a"][keep], np.array(xy, float) * apix, 4.0)
    assert hit.all() and got.all(), (r["z"], hit, got)
    assert (r["z"][keep] < full_thr).sum() >= 4                  # most of them: below the whole grid's threshold
    Ap = euler_to_matrix(torch.tensor(r["rot"]), torch.tensor(r["tilt"]), torch.tensor(r["psi"])).numpy()
    for p, a in zip(r["xy_a"][keep], Ap[keep]):
        normal = np.array([p[0] - cx, p[1] - cy, 0.0])
        assert np.degrees(np.arccos(a[:, 2] @ normal / np.linalg.norm(normal))) < s.membrane_cone_deg + 5
    r0 = S.run(ves.to(dev), apix, df, df, 0.0, membranes=mm)
    assert int((r0["z"] >= r0["threshold"]).sum()) <= 1


def test_slice_points_cache_is_bounded():
    """The slice kernel's per-Volume cache of band points keeps a few masks only: every micrograph makes new band
    masks (one per stage of the cascade), and a job of thousands of micrographs kept the points of every one on the
    GPU. The entries left are the newest, with their own points."""
    V = Volume(16, torch.device("cpu"), pad=2)
    V.set_real(torch.randn(16, 16, 16))
    pts = {}
    whole = tm2d._slice_points(V, pts, None)
    masks = []
    for i in range(5 * tm2d.SLICE_POINTS):
        keep = torch.zeros((16, 9), dtype=torch.bool)
        keep.view(-1)[i:i + 20] = True
        masks.append(keep)
        got = tm2d._slice_points(V, pts, keep)
        assert got[3] is keep and len(got[0]) == 20
        assert torch.equal(got[0], V._masked(keep)[1].float())
        assert len(pts) <= tm2d.SLICE_POINTS, len(pts)
    assert tm2d._slice_points(V, pts, None) is whole                       # the whole half plane stays
    assert tm2d._slice_points(V, pts, masks[-1])[3] is masks[-1]           # the newest mask: still its own entry
    assert all(v[3] is None or any(v[3] is m for m in masks[-tm2d.SLICE_POINTS:]) for v in pts.values())


def test_simulated_particles_do_not_wrap_their_ctf():
    """simulate() spreads a particle's signal beyond the map's box as a micrograph does: with a CTF at 1.2 um the
    power outside the map's 84 A box is 2 % of the particle's (the high-resolution part), and the image
    does not depend on the padded box's size - with the CTF applied in the map's own box (pad 0) nothing lies
    outside the box, and the image inside it differs (the tails wrapped back in)."""
    apix, H, W = 1.5, 512, 512
    vol = atoms_map()
    b = vol.shape[0]
    optics = Optics(300.0, 2.7, 0.07)
    A = euler_to_matrix(torch.tensor([20.0]), torch.tensor([70.0]), torch.tensor([-40.0]))
    xy = [(256, 256)]
    img = {p: -simulate(vol, apix, A, xy, [0.0], H, W, optics, 12000.0, noise=0.0, pad=p).cpu() for p in (0, 256, 384)}
    box = (slice(256 - b // 2, 256 - b // 2 + b),) * 2
    def outside(im):
        tot = float((im ** 2).sum())
        return (tot - float((im[box] ** 2).sum())) / tot
    assert outside(img[0]) < 1e-4
    assert outside(img[256]) > 0.01, outside(img[256])
    core = (slice(256 - 100, 256 + 100),) * 2                       # (well inside both padded boxes)
    d = float((img[256][core] - img[384][core]).norm() / img[384][core].norm())
    assert d < 0.02, d
    w = float((img[0][box] - img[256][box]).norm() / img[256][box].norm())
    assert w > 0.1, w                                               # the wrapped box is another image


def test_search_planes_in_groups_within_the_budget():
    """The exhaustive search with planes on the micrograph's grid holds per-plane tables of 24 bytes per frequency;
    more planes than fit PLANES_SHARE of the working budget are searched in groups (plane_group), with the same
    maximum, trial at every pixel and mean / sd as the search holding every plane at once."""
    apix, H, W = 1.5, 160, 200
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    A = euler_to_matrix(torch.tensor([10.0, 200.0]), torch.tensor([60.0, 120.0]), torch.tensor([30.0, -70.0]))
    mic = simulate(vol, apix, A, [(60, 70), (140, 90)], [-400.0, 400.0], H, W, optics, 12000.0, noise=0.6)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=30.0, psi_step=30.0, defocus_range_a=800.0,
                                   defocus_step_a=200.0, mode="exhaustive", diameter_a=60.0, template_box_a=80.0)
    S = tm2d.Search(vol, apix, s, (H, W), apix, optics, 60.0, gpu.default())
    wh = tm2d.whiten(mic.to(S.dev), apix, S.wa, True)
    tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh)
    ctf = tm2d.ctf_rows(12000.0, 12000.0, 0.0, S.dz)
    n_df = len(S.dz)
    assert n_df == 9
    my, mx = wh.image.shape
    Ny, Nx = tm2d.fft_grid(my, mx, S.dev)
    Nh = Nx // 2 + 1
    per = 24 * Ny * Nh
    assert tm2d.plane_group(n_df, Ny, Nh, int(1e9)) == n_df                 # everything at once
    small = int(4 * per / tm2d.PLANES_SHARE) + 1                             # room for 4 planes
    assert tm2d.plane_group(n_df, Ny, Nh, small) == 4
    assert tm2d.plane_group(n_df, Ny, Nh, 1000) == 1                         # never none
    Asub = S.A[::7]
    one = tm2d.search_planes(wh, tm, Asub, ctf, work=int(1e9), chunk=8)
    seen = []
    grp = tm2d.search_planes(wh, tm, Asub, ctf, work=small, chunk=8, progress=seen.append)
    assert torch.allclose(one["max"], grp["max"], atol=1e-5)
    assert float((one["arg"] == grp["arg"]).float().mean()) > 0.999
    assert torch.allclose(one["mean"], grp["mean"], atol=1e-5) and torch.allclose(one["std"], grp["std"], atol=1e-5)
    assert one["n_trials"] == grp["n_trials"] == len(Asub) * n_df
    assert seen == sorted(seen) and abs(seen[-1] - 1.0) < 1e-9 and seen[0] < 0.4      # progress over the groups
    if torch.device(S.dev).type == "cuda":                         # the tables' share on a GPU (CUDA's peak-memory counters)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated(S.dev)
        torch.cuda.reset_peak_memory_stats(S.dev)
        tm2d.search_planes(wh, tm, Asub[:4], ctf, work=small, chunk=1)
        peak_small = torch.cuda.max_memory_allocated(S.dev) - base
        torch.cuda.reset_peak_memory_stats(S.dev)
        tm2d.search_planes(wh, tm, Asub[:4], ctf, work=int(1e9), chunk=1)
        peak_all = torch.cuda.max_memory_allocated(S.dev) - base
        assert peak_small < peak_all - 3 * per, (peak_small, peak_all, per)


def test_cufft_plans_match_torch():
    """cufft.r2c / c2r / c2r_inplace (cuFFT's 2D plans through ctypes; torch.fft elsewhere) give torch.fft's
    transforms; on a CUDA build the plans are used (no silent fallback)."""
    from celeris import cufft
    dev = gpu.default()
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn((3, 50, 64), generator=g).to(dev)
    X = torch.fft.rfft2(x)
    want = torch.fft.irfft2(X, s=(50, 64), norm="forward")
    assert torch.allclose(cufft.r2c(x), X, rtol=1e-4, atol=1e-3)
    assert torch.allclose(cufft.c2r(X.clone(), 50, 64), want, rtol=1e-4, atol=1e-4)
    v = cufft.c2r_inplace(X.clone(), 50, 64)
    assert v.shape == (3, 50, 66) and torch.allclose(v[..., :64], want, rtol=1e-4, atol=1e-4)
    if x.device.type == "cuda" and torch.version.cuda and not torch.version.hip:
        assert cufft.available(x)


def test_search_planes_and_full_same_without_cufft(monkeypatch):
    """The exhaustive search (search_planes) and the sieve's search_full give the same maps with cuFFT's plans (one
    map at a time in place, the norm in the reduction) as with torch.fft's batched transforms."""
    from celeris import cufft
    apix, H, W = 1.5, 160, 200
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    A = euler_to_matrix(torch.tensor([10.0, 200.0]), torch.tensor([60.0, 120.0]), torch.tensor([30.0, -70.0]))
    mic = simulate(vol, apix, A, [(60, 70), (140, 90)], [-400.0, 400.0], H, W, optics, 12000.0, noise=0.6)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=30.0, psi_step=30.0, defocus_range_a=800.0,
                                   defocus_step_a=200.0, mode="exhaustive", diameter_a=60.0, template_box_a=80.0)
    S = tm2d.Search(vol, apix, s, (H, W), apix, optics, 60.0, gpu.default())
    wh = tm2d.whiten(mic.to(S.dev), apix, S.wa, True)
    tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh)
    ctf = tm2d.ctf_rows(12000.0, 12000.0, 0.0, S.dz)
    Asub = S.A[::5]
    on = [tm2d.search_planes(wh, tm, Asub, ctf, chunk=8), tm2d.search_full(wh, tm, Asub, ctf, second_deg=20.0),
          tm2d.search_full(wh, tm, Asub, ctf, gemm_fwd=True)]
    monkeypatch.setattr(cufft, "available", lambda t: False)
    off = [tm2d.search_planes(wh, tm, Asub, ctf, chunk=8), tm2d.search_full(wh, tm, Asub, ctf, second_deg=20.0),
           tm2d.search_full(wh, tm, Asub, ctf, gemm_fwd=True)]
    for a, b in zip(on, off):
        for k in ("max", "mean", "std", "z"):
            assert torch.allclose(a[k], b[k], atol=1e-4, rtol=1e-4), (k, (a[k] - b[k]).abs().max())
        assert float((a["arg"] == b["arg"]).float().mean()) > 0.999
    assert torch.allclose(on[1]["max2"], off[1]["max2"], atol=1e-4)


def _planted(noise, seed=3, H=300, W=300, n_side=2):
    apix = 1.5
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    rng = np.random.default_rng(seed)
    step = (H - 180) // (n_side - 1)
    xy = [(90 + i * step, 90 + j * step) for j in range(n_side) for i in range(n_side)]
    n = len(xy)
    A = euler_to_matrix(torch.tensor(rng.uniform(-180, 180, n)), torch.tensor(np.degrees(np.arccos(rng.uniform(-1, 1, n)))),
                        torch.tensor(rng.uniform(-180, 180, n)))
    dz = rng.uniform(-400, 400, n)
    mic = simulate(vol, apix, A, xy, dz, H, W, optics, 12000.0, noise=noise, seed=seed)
    return vol, apix, optics, mic, np.array(xy, float) * apix


def _z_at(r, truth, radius=8.0):
    from scipy.spatial import cKDTree
    z = np.full(len(truth), np.nan)
    if len(r["xy_a"]):
        for i, js in enumerate(cKDTree(np.asarray(r["xy_a"], float)).query_ball_point(truth, radius)):
            if js:
                z[i] = float(np.max(r["z"][js]))
    return z


def test_unwrapped_scores_in_the_template_box_are_the_box_cut_ones():
    """unwrapped_scores with the template box as its box is Templates.make's correlation (the same product, periodic
    in that box); in a box holding the CTF's spread the template is another one, and unwrapped_box grows with the
    defocus up to its cap."""
    vol, apix, optics, mic, truth = _planted(0.3)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, mode="exhaustive", diameter_a=60.0, template_box_a=80.0)
    S = tm2d.Search(vol, apix, s, mic.shape, apix, optics, 60.0, gpu.default())
    wh = tm2d.whiten(mic.to(S.dev), apix, S.wa, True)
    tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh)
    yx = np.round(truth[:4, ::-1] / np.array([wh.apix, wh.apix_x])).astype(np.int64)
    A = S.A[[5, 50, 500, 900]]
    rows = tm2d.ctf_rows(12000.0, 12000.0, 0.0, np.array([0.0, 400.0, -400.0, 0.0]))
    got = tm2d.unwrapped_scores(wh, tm, yx, A, rows, tm.b)
    C = tm.ctf(rows)
    t = torch.stack([tm.make(A[i:i + 1], C[i:i + 1])[0, 0] for i in range(4)]).reshape(4, -1)
    X = tm2d._patches(wh.image, yx, tm.b, 1, torch.float32)
    want = torch.bmm(X, t[:, :, None])[:, :, 0]
    assert torch.allclose(got, want, atol=2e-4), (got - want).abs().max()
    B = tm2d.unwrapped_box(tm, 60.0, 12400.0)
    assert tm.b < B <= tm2d.nice_up(3 * tm.b) and B % 2 == 0
    assert tm2d.unwrapped_box(tm, 60.0, 0.0) == tm.b and tm2d.unwrapped_box(tm, 60.0, 5e5) == tm2d.nice_up(3 * tm.b)
    big = tm2d.unwrapped_scores(wh, tm, yx, A, rows, B)
    assert float((big - got).abs().max()) > 1e-3


def test_fast_mode_scores_as_the_exhaustive_mode():
    """One threshold, one statistic: the exhaustive mode's templates carry the signal the CTF spreads beyond the
    template box (search_planes, also with one plane), the cascade's are cut to the box. With unwrapped_score the
    cascade's final score is its best trial's with the template made the exhaustive way, and planted particles get the
    exhaustive mode's z; without it (jobs before settings version 6) they read lower."""
    assert tm2d.TemplateMatchSettings.migrate({}, 5)["unwrapped_score"] is False
    vol, apix, optics, mic, truth = _planted(0.5, seed=4)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, diameter_a=60.0, min_dist_frac=1.5, sieve_energy=0.0)
    dev = gpu.default()
    re = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(mode="exhaustive", **kw), mic.shape, apix, optics, 60.0,
                     dev).run(mic, apix, 12000.0, 12000.0, 0.0)
    ze = _z_at(re, truth)
    z = {}
    for u in (True, False):
        r = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(unwrapped_score=u, **kw), mic.shape, apix, optics, 60.0,
                        dev).run(mic, apix, 12000.0, 12000.0, 0.0)
        z[u] = _z_at(r, truth)
    ok = np.isfinite(ze) & np.isfinite(z[True]) & np.isfinite(z[False])
    assert ok.sum() >= 3, (ze, z)
    d_new, d_old = np.median((z[True] - ze)[ok] / ze[ok]), np.median((z[False] - ze)[ok] / ze[ok])
    assert abs(d_new) < 0.07, (d_new, d_old)                    # the same score (relative; +0.02 on a GPU, +0.04 CPU)
    assert d_old < -0.04 and d_old < d_new - 0.05, (d_new, d_old)   # the box-cut score: lower
    # one plane: the exhaustive mode still scores with templates on the micrograph's grid
    k1 = dict(kw, defocus_range_a=0.0)
    S1 = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(mode="exhaustive", **k1), mic.shape, apix, optics, 60.0, dev)
    assert len(S1.dz) == 1
    z1 = _z_at(S1.run(mic, apix, 12000.0, 12000.0, 0.0), truth)
    wh = tm2d.whiten(mic.to(dev), apix, S1.wa, True)
    tm = tm2d.Templates(S1.vol, wh.apix, 5.0, optics, wh)
    ctf0 = tm2d.ctf_rows(12000.0, 12000.0, 0.0, np.zeros(1))
    zp = tm2d.search_planes(wh, tm, S1.A, ctf0)["z"]
    zf = tm2d.search_full(wh, tm, S1.A, ctf0)["z"]
    yx = np.round(truth[:, ::-1] / np.array([wh.apix, wh.apix_x])).astype(np.int64)
    near = lambda zm: np.array([float(zm[y - 2:y + 3, x - 2:x + 3].max()) for y, x in yx])   # noqa: E731
    good = np.isfinite(z1) & (near(zp) > 8)
    assert good.sum() >= 2, (z1, near(zp))
    assert np.abs(z1[good] - near(zp)[good]).max() < 0.05, (z1, near(zp))       # the planes' statistic
    assert np.median((near(zf) - near(zp))[good] / near(zp)[good]) < -0.03       # the box-cut one reads lower


def test_sieve_mode_scores_by_the_grid_statistic():
    """Sieve mode without its pre-screen scored a site by its refined maximum (finer than the grid, every plane) over
    the mean / sd of one plane's grid trials: on noise that passes the threshold more often than the threshold's rate
    (40 picks on 24 white-noise micrographs, the exhaustive search 11). sieve_score "grid" (the
    default) is the cascade's last stage, the exhaustive statistic at the site: every candidate's z is at most its
    refined z here, noise picks fall, planted particles keep theirs; jobs before settings version 6 keep "refined"."""
    assert tm2d.TemplateMatchSettings.migrate({}, 5)["sieve_score"] == "refined"
    assert "sieve_score" not in tm2d.TemplateMatchSettings.migrate({}, 6)
    apix, H, W = 1.5, 300, 300
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, mode="sieve",
              sieve_res_a=6.0, sieve_step=12.0, diameter_a=60.0, template_box_a=80.0, prescreen_z=0.0, min_z=5.0)
    dev = gpu.default()
    S = {k: tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(sieve_score=k, **kw), (H, W), apix, optics, 60.0, dev)
         for k in ("grid", "refined")}
    g = torch.Generator().manual_seed(21)
    n = {k: 0 for k in S}
    top = {k: [] for k in S}
    for _ in range(5):
        mic = torch.randn(H, W, generator=g).to(dev)
        for k in S:
            r = S[k].run(mic, apix, 12000.0, 12000.0, 0.0)
            n[k] += int((r["z"] >= r["threshold"]).sum())
            top[k].append(float(r["z"].max()) if len(r["z"]) else 0.0)
    assert n["grid"] <= n["refined"] and n["grid"] <= 5, n                # at most the stated one per micrograph
    assert np.mean(top["grid"]) < np.mean(top["refined"]) - 0.1, top      # the refined maximum reads higher on noise
    vol, apix, optics, mic, truth = _planted(0.5, seed=4)
    rg = S["grid"].run(mic, apix, 12000.0, 12000.0, 0.0)
    zg = _z_at(rg, truth)
    assert np.isfinite(zg).sum() >= 3 and np.nanmin(zg) > rg["threshold"] + 1, zg


def test_stage_cuts_scale_with_the_search():
    """The cascade's site_z / screen_z / mid_z were tuned on a 342 A particle at a threshold of 7.72. Scaled
    (stage_cuts scaled; auto, the default, for small particles) they are the settings times (band share x threshold) /
    (the reference's), never above the settings nor below STAGE_FLOOR: a small particle at a lower threshold passes the stages that dropped it."""
    s = tm2d.TemplateMatchSettings()
    ref = dict(sieve=6.0, mid=7.0)
    same = tm2d.scaled_cuts(s, 6.0, 7.0, ref)
    assert same == dict(site_z=4.5, screen_z=5.0, mid_z=6.25)
    assert tm2d.scaled_cuts(s, 9.0, 9.0, ref) == same                    # never raised
    low = tm2d.scaled_cuts(s, 4.8, 6.3, ref)
    assert abs(low["site_z"] - 4.5 * 0.8) < 1e-6 and abs(low["screen_z"] - 5.0 * 0.8) < 1e-6
    assert abs(low["mid_z"] - 6.25 * 0.9) < 1e-6
    floor = tm2d.scaled_cuts(s, 1.0, 1.0, ref)
    assert floor == dict(site_z=tm2d.STAGE_FLOOR, screen_z=tm2d.STAGE_FLOOR, mid_z=tm2d.STAGE_FLOOR)
    assert 0 < tm2d.STAGE_REF["sieve"] < tm2d.STAGE_REF["mid"]
    assert tm2d.TemplateMatchSettings.migrate({}, 5)["stage_cuts"] == "fixed"
    # band shares of a template: more of the score at finer resolution, all of it at the search's; the z expected
    # of an at-threshold particle at a stage is below the threshold and rises with the stage's resolution
    vol, apix, optics, mic, truth = _planted(1.0, seed=4)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, diameter_a=60.0, min_dist_frac=1.5, sieve_energy=0.0, min_z=-50.0)
    dev = gpu.default()
    Sf = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(stage_cuts="fixed", **kw), mic.shape, apix, optics, 60.0, dev)
    wh = tm2d.whiten(mic.to(dev), apix, Sf.wa, True)
    tm = tm2d.Templates(Sf.vol, wh.apix, 5.0, optics, wh)
    c0 = tm2d.ctf_rows(12000.0, 12000.0, 0.0, np.zeros(1))
    r = tm2d.band_ratios(tm, c0, (12.0, 8.0, 6.0, 5.0))
    assert 0 < r[0] < r[1] < r[2] < r[3] and abs(r[3] - 1.0) < 0.02, r
    ex = tm2d.stage_expect(tm, c0, (12.0, 8.0, 6.0, 5.0), 6.5)
    zs = [e["z"] for e in ex]
    assert 0 < zs[0] < zs[1] < zs[2] <= zs[3] + 1e-6 and abs(zs[3] - 6.5) < 0.1, zs
    assert ex[0]["rho"] > ex[3]["rho"] > 0 and abs(ex[2]["share"] - r[2]) < 0.02, ex   # alike at low resolution
    # the search: scaled cuts are lower for this 60 A particle, more sites reach the last stage, no pick is lost
    rf = Sf.run(mic, apix, 12000.0, 12000.0, 0.0)
    n_fixed = len(Sf.last_stages["mid"])
    Ss = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(stage_cuts="scaled", **kw), mic.shape, apix, optics, 60.0, dev)
    rs = Ss.run(mic, apix, 12000.0, 12000.0, 0.0)
    c = rs["stage_cuts"]
    assert rf["stage_cuts"]["mid_z"] == 6.25 and c["mid_z"] < 6.25 and c["screen_z"] <= 5.0 and c["site_z"] <= 4.5, c
    assert len(Ss.last_stages["mid"]) > n_fixed, (len(Ss.last_stages["mid"]), n_fixed)
    zf, zs = _z_at(rf, truth), _z_at(rs, truth)
    thr = rf["threshold"]
    assert ((zs >= thr) | ~(zf >= thr)).all(), (zf, zs)                  # every particle found before is found
    assert np.nansum(zs >= thr) >= np.nansum(zf >= thr)


def test_stage_cuts_stay_fixed_below_the_automatic_threshold():
    """Scaled to a user threshold below the automatic one, the stage cuts fell to STAGE_FLOOR and the cascade kept
    near-duplicates of one particle (threshold 4: 1,753 stored candidates vs 71 with the fixed cuts). Below the
    automatic threshold the cuts stay the fixed ones; at the automatic threshold they are scaled as before."""
    vol, apix, optics, mic, truth = _planted(1.0, seed=4)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, diameter_a=60.0, min_dist_frac=1.5, sieve_energy=0.0, min_z=-50.0)
    dev = gpu.default()
    Sa = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(stage_cuts="scaled", **kw), mic.shape, apix, optics, 60.0, dev)
    ca = Sa.run(mic, apix, 12000.0, 12000.0, 0.0)["stage_cuts"]
    assert ca["mid_z"] < 6.25, ca                                         # the automatic threshold: scaled
    Sl = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(stage_cuts="scaled", threshold=4.0, **kw), mic.shape, apix,
                     optics, 60.0, dev)
    cl = Sl.run(mic, apix, 12000.0, 12000.0, 0.0)["stage_cuts"]
    s0 = tm2d.TemplateMatchSettings()
    assert (cl["site_z"], cl["screen_z"], cl["mid_z"]) == (s0.site_z, s0.screen_z, s0.mid_z), cl


def test_stage_cuts_auto_scales_only_small_particles(monkeypatch):
    """stage_cuts auto (the default since settings version 8): scaled cuts for templates spanning up to
    SCALED_MAX_DIAMETER_A, fixed for larger ones (on a 205 A particle scaled cuts took 4.3x the search time for +0.4 %
    recall); jobs made at versions 6 - 7 keep scaled, before 6 fixed; only the literal "auto" decides by size (a
    stored "" ran fixed and stays fixed). A 60 A search under auto lowers its cuts exactly as scaled does; the same
    template under a lower size limit keeps the fixed cuts, and the result names the rule applied."""
    assert tm2d.TemplateMatchSettings().stage_cuts == "auto"
    assert tm2d.stage_cuts_rule("auto", 60.0) == "scaled"
    assert tm2d.stage_cuts_rule("auto", tm2d.SCALED_MAX_DIAMETER_A) == "scaled"
    assert tm2d.stage_cuts_rule("auto", tm2d.SCALED_MAX_DIAMETER_A + 1) == "fixed"
    assert tm2d.stage_cuts_rule("auto", 0.0) == "fixed" and tm2d.stage_cuts_rule("auto", None) == "fixed"
    assert tm2d.stage_cuts_rule("scaled", 300.0) == "scaled" and tm2d.stage_cuts_rule("fixed", 50.0) == "fixed"
    assert tm2d.stage_cuts_rule("", 60.0) == "fixed" and tm2d.stage_cuts_rule("Auto", 60.0) == "fixed"
    mig = tm2d.TemplateMatchSettings.migrate
    assert mig({}, 7)["stage_cuts"] == "scaled" and mig({}, 6)["stage_cuts"] == "scaled"
    assert mig({}, 5)["stage_cuts"] == "fixed" and "stage_cuts" not in mig({}, 8)
    assert mig({"stage_cuts": "fixed"}, 7)["stage_cuts"] == "fixed"
    vol, apix, optics, mic, truth = _planted(1.0, seed=4)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, min_dist_frac=1.5, sieve_energy=0.0, min_z=-50.0, diameter_a=60.0)
    dev = gpu.default()

    def run(cuts, **extra):
        S = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(stage_cuts=cuts, **kw, **extra), mic.shape, apix, optics,
                        60.0, dev)
        return S, S.run(mic, apix, 12000.0, 12000.0, 0.0)
    S, r = run("auto")
    small, scaled = r["stage_cuts"], run("scaled")[1]["stage_cuts"]
    assert S.cut_rule == "scaled" and 0 < S.cut_span_a <= tm2d.SCALED_MAX_DIAMETER_A, S.cut_span_a
    assert small["rule"] == "scaled" and small["mid_z"] < 6.25, small
    assert all(abs(small[k] - scaled[k]) < 1e-6 for k in ("site_z", "screen_z", "mid_z")), (small, scaled)
    s0 = tm2d.TemplateMatchSettings()
    monkeypatch.setattr(tm2d, "SCALED_MAX_DIAMETER_A", 20.0)
    big = run("auto")[1]["stage_cuts"]
    assert big["rule"] == "fixed" and (big["site_z"], big["screen_z"], big["mid_z"]) == (s0.site_z, s0.screen_z, s0.mid_z)
    # the rule APPLIED: scaled below the automatic threshold falls back to the fixed cuts, and says so
    low = run("scaled", threshold=4.0)[1]["stage_cuts"]
    assert low["rule"] == "fixed" and low["mid_z"] == s0.mid_z, low
    # the micrograph record carries the applied rule, also through a re-flag that rebuilds it from the record
    keep = np.asarray(r["z"]) >= r["threshold"]
    rec = tm2d.mic_record("m1", r, keep, 1.0)
    assert rec["stage_cuts"] == "scaled"
    again = dict(xy_a=r["xy_a"], z=r["z"], dz=r["dz"], threshold=r["threshold"],
                 **{g: rec.get(g) for g in tm2d.GHOST_KEYS + tm2d.BASIS_KEYS + tm2d.RULE_KEYS})
    assert tm2d.mic_record("m1", again, keep, 1.0)["stage_cuts"] == "scaled"
    # a micrograph without candidates reports it too
    e = S._empty(r["threshold"], {}, None, 0.0, 1)
    assert e["stage_cuts"]["rule"] == "scaled" and tm2d.mic_record("m2", e, np.zeros(0, bool), 0.0)["stage_cuts"] == "scaled"


def test_template_span_is_translation_invariant():
    """auto decides by the template's span about its own centroid: the same 60 A density moved in its box gives the same
    span (measure_diameter, from the box centre, changed from 76.5 to 120.4 A), and an empty map has no span (fixed)."""
    v = atoms_map(b=96, apix=1.5)
    a = tm2d.template_span(v, 1.5, 5.0)
    b = tm2d.template_span(np.roll(v, (14, -11, 9), axis=(0, 1, 2)), 1.5, 5.0)
    assert a is not None and 40.0 < a < 100.0 and abs(a - b) <= 2 * 1.5, (a, b)
    assert tm2d.stage_cuts_rule("auto", a) == tm2d.stage_cuts_rule("auto", b) == "scaled"
    assert tm2d.template_span(np.zeros((32, 32, 32), np.float32), 1.5, 5.0) is None
    assert tm2d.stage_cuts_rule("auto", tm2d.template_span(np.zeros((32, 32, 32), np.float32), 1.5, 5.0)) == "fixed"


class _CutsJob:
    def __init__(self, params):
        self.params = dict(params)


class _CutsPrj:
    def update_params(self, job, **kw):
        job.params.update(kw)


def test_job_stage_cuts_decided_once_and_kept_on_resume(monkeypatch):
    """A fast-mode job decides its stage-cut rule on its first run and stores it with what it was decided from; a
    resumed run uses the stored rule even if a new measurement would now decide otherwise (100.04 A stored as 100.0
    flipped fixed -> scaled); a change of template, resolution or setting decides again."""
    s = tm2d.TemplateMatchSettings(stage_cuts="auto", template_file="/x/t.mrc", res_a=3.5)
    job, prj, vol = _CutsJob({}), _CutsPrj(), np.zeros((8, 8, 8), np.float32)
    monkeypatch.setattr(tm2d, "template_span", lambda *a: 100.04)
    assert tm2d.job_stage_cuts(prj, job, s, vol, 1.0, log=lambda *a: None) == "fixed"
    st = job.params["stage_cuts_rule"]
    assert st["rule"] == "fixed" and st["span_a"] == 100.04
    monkeypatch.setattr(tm2d, "template_span", lambda *a: 99.0)                 # resume: no new decision
    assert tm2d.job_stage_cuts(prj, job, s, vol, 1.0, log=lambda *a: None) == "fixed"
    s2 = dataclasses.replace(s, res_a=5.0)                                       # settings changed: decided again
    assert tm2d.job_stage_cuts(prj, job, s2, vol, 1.0, log=lambda *a: None) == "scaled"
    assert tm2d.job_stage_cuts(prj, _CutsJob({}), dataclasses.replace(s, stage_cuts=""), vol, 1.0) == "fixed"


def test_legacy_presets_and_workflows_keep_scaled_cuts(monkeypatch):
    """A TemplateMatch preset or workflow row saved before settings version 8 that leaves stage_cuts unset, null or
    blank ran with scaled cuts (a preset is a layer over the defaults of the code running it, and every version before 8
    defaulted to scaled - a version-5 preset included): it keeps scaled; a value it names stays; a version-8 one gets
    auto. In a workflow row, a value its preset gives (named, or kept the same way) wins over the row's kept default."""
    from celeris import jobpresets as jp, jobworkflows as wf
    for v, vals in ((7, {"res_a": 4.0}), (7, {"stage_cuts": None}), (7, {"stage_cuts": ""}), (6, {}), (5, {"res_a": 4.0})):
        c = jp.check(dict(type="TemplateMatch", name="p", version=v, values=vals))
        assert c["values"].get("stage_cuts") == "scaled" and c["kept_old_default"] == ["stage_cuts"], (v, vals, c)
    named = jp.check(dict(type="TemplateMatch", name="p", version=7, values={"stage_cuts": "fixed"}))
    assert named["values"]["stage_cuts"] == "fixed" and "kept_old_default" not in named
    assert "stage_cuts" not in jp.check(dict(type="TemplateMatch", name="p", version=8, values={}))["values"]
    w = dict(name="w", slots=[], jobs=[dict(key="tm", type="TemplateMatch", version=7, preset="mine",
                                             values={"res_a": 4.0})])

    def row(preset):
        monkeypatch.setattr(jp, "get", lambda t, name, project=None: jp.check(dict(preset, type=t, name=name)))
        job = [j for j in wf.check(w)["jobs"] if j["key"] == "tm"][0]
        return job["values"].get("stage_cuts") or job.get("preset_values", {}).get("stage_cuts")
    assert row(dict(version=5, values={"res_a": 3.5})) == "scaled"          # a partial v5 preset under a v7 row
    assert row(dict(version=8, values={"stage_cuts": "fixed"})) == "fixed"   # the preset names it
    assert row(dict(version=8, values={"res_a": 3.5})) == "scaled"          # the preset leaves it unset


def test_stage_cuts_auto_on_a_rectangular_template_and_a_moved_particle():
    """auto on a template whose box is not a cube: a given diameter decides without measuring (32 x 48 x 48, 40 A:
    scaled; this crashed in auto_mask), and the span of such a map is measured on its cube; the span of one sphere moved
    21 voxels in a 96^3 box (2 A/voxel, 100 A across) stays within a voxel of where it was."""
    vol = atoms_map(b=48, apix=1.5)[8:40]                                  # 32 x 48 x 48
    s = tm2d.TemplateMatchSettings(stage_cuts="auto", diameter_a=40.0, res_a=5.0, angle_step=15.0, psi_step=15.0,
                                   defocus_range_a=0.0, sieve_res_a=8.0, sieve_step=15.0)
    S = tm2d.Search(vol, 1.5, s, (200, 200), 1.5, Optics(300.0, 2.7, 0.07), 40.0, gpu.default())
    assert S.cut_rule == "scaled" and S.cut_span_a == 40.0
    span = tm2d.template_span(vol, 1.5, 5.0)
    assert span is not None and 20.0 < span < 80.0, span
    n, apix, r = 96, 2.0, 50.0
    g = (np.arange(n) - n // 2) * apix
    zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
    sphere = (np.sqrt(xx ** 2 + yy ** 2 + zz ** 2) <= r).astype(np.float32)
    a = tm2d.template_span(sphere, apix, 8.0)
    b = tm2d.template_span(np.roll(sphere, 21, axis=2), apix, 8.0)
    assert a is not None and abs(a - b) <= apix, (a, b)


def test_job_stage_cuts_uses_a_given_diameter_not_a_measured_one(monkeypatch):
    """A diameter the user gave decides auto without measuring; one Celeris measured (params diameter_measured) does not:
    the template's span does."""
    monkeypatch.setattr(tm2d, "template_span", lambda *a: 300.0)
    vol = np.zeros((8, 8, 8), np.float32)
    s = tm2d.TemplateMatchSettings(stage_cuts="auto", template_file="/x/t.mrc", res_a=3.5, diameter_a=60.0)
    assert tm2d.job_stage_cuts(_CutsPrj(), _CutsJob({}), s, vol, 1.0, log=lambda *a: None) == "scaled"
    j = _CutsJob({"diameter_measured": 60.0})
    assert tm2d.job_stage_cuts(_CutsPrj(), j, s, vol, 1.0, log=lambda *a: None) == "fixed"
    assert j.params["stage_cuts_rule"]["span_a"] == 300.0

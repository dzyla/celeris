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


def test_site_statistics_in_fourier_space_keep_float32_products():
    """search_sites_f's correlations are the float32 products of its fp16 band vectors (torch.mm out_dtype): with fp16
    results each one rounds to 1 / 2048 of its size and the maximum depended on the batching - z of a site 3e-3 apart
    between the default and a tiny budget on an RTX 2080 Ti (test_low_memory_batching_same_picks)."""
    vol, apix, optics, mic, truth = _planted(0.5, seed=4)
    dev = gpu.default()
    if not gpu.is_gpu(dev):
        pytest.skip("fp16 products on a GPU only")
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, diameter_a=60.0)
    S = tm2d.Search(vol, apix, s, mic.shape, apix, optics, 60.0, dev)
    wh = tm2d.whiten(mic.to(dev), apix, S.wa, s.dark)
    tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh, s.bfactor)
    band = tm2d.Band(tm)
    yx = np.round(truth[:, ::-1] / np.array([wh.apix, wh.apix_x])).astype(np.int64)
    A = S.A[:4096]
    rows = tm2d.ctf_rows(12000.0, 12000.0, 0.0, np.array([0.0]))
    r = tm2d_search.search_sites_f(wh, tm, A, rows, yx, 1, band=band)
    dt = torch.float32 if torch.device(dev).type == "mps" else torch.float16     # (MPS: float32 vectors, _mm32)
    X = band.patches(wh.image, yx, 1, dt).float()
    T = band.templates(A, band.ctf(rows), dt).float()
    ref = (X @ T.T).max(1).values.reshape(len(yx), -1)
    assert ref.abs().max().item() > 2.0                        # (fp16 results: steps of 2e-3 here)
    assert (r["max"] - ref).abs().max().item() < 2e-4, (r["max"] - ref).abs().max().item()
    small = tm2d_search.search_sites_f(wh, tm, A, rows, yx, 1, band=band, work=200_000)
    assert (small["max"] - r["max"]).abs().max().item() < 2e-4
    assert torch.allclose(small["std"], r["std"], rtol=1e-4) and torch.allclose(small["mean"], r["mean"], atol=1e-5)


def test_low_memory_batching_same_picks():
    """A tiny working budget (one site per block, small template chunks and FFT batches, refinement a few sites at a
    time) finds the same picks with the same z, poses and depths as the default one, the near-miss step included (on
    here: off by default; its candidate replacement once depended on rounding between budgets)."""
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
                                   min_dist_frac=1.5, site_radius=2, false_positives=0.01, prescreen_z=2.0,
                                   near_misses=True)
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
    lamella images; record retired: no rerun script); 50 A apart and 150 A in depth (3D 158 A < depth_a 205 A) only the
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
    # fp16 sums of each block of components (ACC16): an error of a few fp16 roundings at the values' size, more on
    # cards whose tensor-core step is shorter (more roundings per block). Max |diff| at values up to 5.7: RTX PRO 4500
    # Blackwell 0.0028, RTX 2080 Ti 0.0096 (median 0.0005 / 0.0016); fp32 sums (CELERIS_TM_SVD_ACC16=0) within 1e-5 on both
    ulp = 2.0 ** -10 * m0.abs().max().item()                   # an fp16 ulp at the largest value
    tol = (8 * ulp if tm2d_search._SVD_ACC16 else 1e-4) if gpu.is_gpu(dev) else 1e-5
    assert (m1 - m0).abs().max().item() < tol, ((m1 - m0).abs().max().item(), tol)
    assert (m1 - m0).abs().median().item() < tol / 4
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
    if info.get("fallback") and torch.device(gpu.default()).type in ("mps", "xpu"):
        pytest.skip("MPS and XPU have no fused low-rank kernel (Triton, CUDA): search_svd searches plainly")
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


def test_slice_kernel_paired_loads_are_the_two_loads():
    """The slice kernel read each corner's re and im as two fp16 loads; it now reads them as one 32-bit word (fewer
    gathers). The projections must be the same bits as the two-load reading, on the whole half plane and on a band."""
    dev = gpu.default()
    if not (gpu.is_gpu(dev) and tm2d_search._TRITON and tm2d_search._slice_kernel() is not None):
        pytest.skip("needs a GPU with Triton")
    g = torch.Generator().manual_seed(0)
    V = Volume(40, dev, pad=2, grid_correct=True)
    V.set_real(torch.randn((40, 40, 40), generator=g).to(dev))
    A = euler_to_matrix(torch.rand(300, generator=g) * 360, torch.rand(300, generator=g) * 180,
                        torch.rand(300, generator=g) * 360).float()
    fy, fx = freqs(40, dev)
    band = (torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) < 15) & ((fy[:, None] != 0) | (fx[None, :] != 0))
    for keep in (None, band):
        got = tm2d_search.project(V, A, keep)
        _, il, pts = V._tm_slice
        assert il.dtype == torch.float16
        kx, ky, chk, _ = tm2d_search._slice_points(V, pts, keep)
        out = torch.empty((len(A), len(kx), 2), device=dev)
        kern = tm2d_search._slice_kernel()
        gpu.launch(kern, (len(A), tm2d_search.triton_cdiv(len(kx), 256)), dev)(
            il, A.to(dev).contiguous(), kx, ky, chk, chk, out, len(kx), V.G, V.G // 2, float(V.pad), BLOCK=256,
            PAIRED=False, SCALED=False)
        two = torch.view_as_complex(out)
        assert torch.equal(got.reshape(len(A), -1), two.reshape(len(A), -1))
        # a real filter applied inside the kernel: the products of multiplying the projections afterwards
        f = torch.rand(got.shape[1:], generator=g).to(dev) - 0.3
        assert torch.equal(tm2d_search.project(V, A, keep, scale=f), got * f)


def test_whitening_is_repeatable():
    """whiten summed the power per shell by index_add_, whose float atomics on a GPU add in another order every run:
    the whitened image differed run to run (lamella image: by up to 2e-6), and so did every score after it (the
    cascade kept 2,328 or 2,330 candidates on one image). The same micrograph must whiten to the same bits."""
    g = torch.Generator().manual_seed(5)
    mic = torch.randn((1536, 1280), generator=g).to(gpu.default()) * 3 + 10
    imgs = [tm2d.whiten(mic, 1.0, 1.5, True).image for _ in range(4)]
    assert all(torch.equal(imgs[0], im) for im in imgs[1:])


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


def test_fp16_templates_are_the_float32_ones_scaled_in_one_pass():
    """Templates.make(dtype=float16) is the float32 template (zero mean, unit norm) at half precision: the filter has
    no DC, so the mean it no longer subtracts is zero to rounding, and the norm and conversion are one pass."""
    vol, apix, optics, mic, truth = _planted(0.3)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, mode="exhaustive", diameter_a=60.0, template_box_a=80.0)
    S = tm2d.Search(vol, apix, s, mic.shape, apix, optics, 60.0, gpu.default())
    wh = tm2d.whiten(mic.to(S.dev), apix, S.wa, True)
    tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh)
    C = tm.ctf(tm2d.ctf_rows(12000.0, 12000.0, 0.0, np.array([-400.0, 0.0, 400.0])))
    A = S.A[::97]
    t32 = tm.make(A, C)
    t16 = tm.make(A, C, torch.float16)
    assert t16.dtype == torch.float16 and t16.shape == t32.shape
    assert float(t32.mean((-2, -1)).abs().max()) < 1e-6
    assert torch.allclose(t16.float(), t32, atol=2e-3, rtol=2e-3), (t16.float() - t32).abs().max()
    assert torch.allclose(t16.float().norm(dim=(-2, -1)), torch.ones(t32.shape[:2], device=t32.device), atol=2e-3)


def test_padded_band_is_the_unwrapped_template():
    """PaddedBand's correlations are unwrapped_scores': the projection zero-padded to the larger box before the CTF
    and the filter; on the template's own box it is the plain Band."""
    vol, apix, optics, mic, truth = _planted(0.3)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, mode="exhaustive", diameter_a=60.0, template_box_a=80.0)
    S = tm2d.Search(vol, apix, s, mic.shape, apix, optics, 60.0, gpu.default())
    wh = tm2d.whiten(mic.to(S.dev), apix, S.wa, True)
    tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh)
    yx = np.round(truth[:4, ::-1] / np.array([wh.apix, wh.apix_x])).astype(np.int64)
    A = S.A[[5, 50, 500, 900]]
    rows = tm2d.ctf_rows(12000.0, 12000.0, 0.0, np.zeros(1))
    B = tm2d.unwrapped_box(tm, 60.0, 12000.0)
    assert B > tm.b
    want = tm2d.unwrapped_scores(wh, tm, yx, A, rows.repeat(4, 1), B)[:, 4]          # the centre pixel
    pb = tm2d_search.PaddedBand(tm, B)
    T = pb.templates(A, pb.ctf(rows), torch.float32)                                   # (4, 2K)
    X = pb.patches(wh.image, yx, 0, torch.float32)                                    # (4, 2K)
    got = (X * T).sum(1)
    assert torch.allclose(got, want, atol=2e-3), (got, want)
    same = tm2d_search.PaddedBand(tm, tm.b)
    band = tm2d.Band(tm)
    assert torch.allclose(same.templates(A, same.ctf(rows), torch.float32), band.templates(A, band.ctf(rows),
                                                                                         torch.float32), atol=1e-4)


def test_fast_mode_statistic_is_the_exhaustive_one_with_the_ctf_spread(monkeypatch):
    """The cascade's last stage takes the mean / sd at each place from templates on the box that holds the CTF's
    spread (PaddedBand), as the exhaustive mode's: planted particles at 1.2 um defocus get the exhaustive z. With the
    template box's mean / sd (the earlier statistic) they read lower: the CTF's spread wraps around a small box."""
    vol, apix, optics, mic, truth = _planted(0.5, seed=4)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, diameter_a=60.0, min_dist_frac=1.5, sieve_energy=0.0)
    dev = gpu.default()
    ze = _z_at(tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(mode="exhaustive", **kw), mic.shape, apix, optics,
                           60.0, dev).run(mic, apix, 12000.0, 12000.0, 0.0), truth)
    z = {}
    for on in (True, False):
        monkeypatch.setattr(tm2d, "_UNWRAPPED_STATS", on)
        z[on] = _z_at(tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(**kw), mic.shape, apix, optics, 60.0,
                                  dev).run(mic, apix, 12000.0, 12000.0, 0.0), truth)
    ok = np.isfinite(ze) & np.isfinite(z[True]) & np.isfinite(z[False])
    assert ok.sum() >= 3, (ze, z)
    d_on, d_off = (np.median(np.abs(z[k] - ze)[ok]) for k in (True, False))
    assert d_on < 0.6 * d_off, (d_on, d_off, ze[ok], z[True][ok], z[False][ok])


def test_near_misses_are_the_exhaustive_search_at_the_place():
    """Search.near_misses searches the full grid x every plane at the 3 x 3 pixels about a site, on the box that holds
    the CTF's spread: at planted particles it gives the exhaustive z there, from the particle's pixel or one pixel off,
    and the pixel it reports is the particle's."""
    vol, apix, optics, mic, truth = _planted(0.5, seed=4)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, diameter_a=60.0, min_dist_frac=1.5, sieve_energy=0.0)
    dev = gpu.default()
    ze = _z_at(tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(mode="exhaustive", **kw), mic.shape, apix, optics,
                           60.0, dev).run(mic, apix, 12000.0, 12000.0, 0.0), truth)
    S = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(**kw), mic.shape, apix, optics, 60.0, dev)
    wh = tm2d.whiten(mic.to(dev), apix, S.wa, S.s.dark)
    tm = tm2d.Templates(S.vol, wh.apix, S.s.res_a, optics, wh, S.s.bfactor)
    band = tm2d.Band(tm)
    yx0 = np.round(truth[:, ::-1] / np.array([wh.apix, wh.apix_x])).astype(np.int64)
    r0 = S.near_misses(wh, tm, band, yx0, 12000.0, 12000.0, 0.0)
    r1 = S.near_misses(wh, tm, band, yx0 + np.array([1, 0]), 12000.0, 12000.0, 0.0)
    ok = np.isfinite(ze)
    assert ok.sum() >= 3, ze
    assert np.median(np.abs(r0["z"] - ze)[ok]) < 0.15, (r0["z"], ze)
    assert np.abs(r1["z"] - r0["z"])[ok].max() < 0.5, (r1["z"], r0["z"])
    assert np.abs(wh.xy_a(r0["yx"]) - truth).max() <= 1.5 * wh.apix, (wh.xy_a(r0["yx"]), truth)
    assert r0["A"].shape == (len(truth), 3, 3) and len(r0["dz"]) == len(truth)


def test_fast_mode_searches_near_misses_again_only_with_scaled_cuts(monkeypatch):
    """With near_misses on (off by default): candidates within NEAR_MARGIN below the threshold on a micrograph with
    scaled cuts take near_misses' result where it scores higher (here a stand-in that adds 10 to every z), with its
    pixel; with fixed cuts, or CELERIS_TM_NEAR 0, it is not called."""
    vol, apix, optics, mic, truth = _planted(1.2, seed=5)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, diameter_a=60.0, min_dist_frac=1.5, sieve_energy=0.0, min_z=4.0, near_misses=True)
    dev = gpu.default()
    calls = []

    def fake(self, wh, tm, band, yx, du, dv, angle):
        calls.append(len(yx))
        n = len(yx)
        return dict(z=np.full(n, 20.0), yx=np.asarray(yx), A=torch.eye(3, device=dev).expand(n, 3, 3).clone(),
                    dz=torch.zeros(n, device=dev), cc=torch.full((n,), 1.0, device=dev),
                    mean=torch.zeros(n, device=dev), std=torch.full((n,), 0.05, device=dev))
    monkeypatch.setattr(tm2d.Search, "near_misses", fake)
    out = {}
    for cuts in ("scaled", "fixed"):
        S = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(stage_cuts=cuts, **kw), mic.shape, apix, optics, 60.0,
                        dev)
        out[cuts] = (S.run(mic, apix, 12000.0, 12000.0, 0.0), list(calls))
        calls.clear()
    r, c = out["scaled"]
    assert c and r["stage_cuts"]["rule"] == "scaled" and r["stage_cuts"]["near"] == sum(c) \
        == r["stage_cuts"]["near_band"], (c, r["stage_cuts"])       # (every gain reaches the threshold: every block)
    up = r["z"] == 20.0
    assert up.sum() >= 1, r["z"]
    # the replaced candidates carry near_misses' pose, defocus and statistics with their score, the others their own
    assert np.allclose(r["tilt"][up], 0.0, atol=1e-3) and np.allclose(r["std"][up], 0.05) and np.allclose(r["dz"][up], 0)
    assert np.allclose(r["mean"][up], 0.0) and np.allclose(r["cc"][up], 1.0) and not np.any(r["std"][~up] == 0.05)
    assert out["fixed"][1] == [] and "near" not in out["fixed"][0]["stage_cuts"]
    monkeypatch.setattr(tm2d, "_NEAR", "0")
    S = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(stage_cuts="scaled", **kw), mic.shape, apix, optics, 60.0,
                    dev)
    S.run(mic, apix, 12000.0, 12000.0, 0.0)
    assert calls == []


def test_near_misses_never_take_a_pixel_outside_the_real_area():
    """A site on the border of the micrograph's real area (wh.inside) gets the best of its 3 x 3 pixels inside it."""
    vol, apix, optics, mic, truth = _planted(0.5, seed=4)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, diameter_a=60.0, sieve_energy=0.0)
    dev = gpu.default()
    S = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(**kw), mic.shape, apix, optics, 60.0, dev)
    wh = tm2d.whiten(mic.to(dev), apix, S.wa, S.s.dark, (20, 280, 30, 270))
    tm = tm2d.Templates(S.vol, wh.apix, S.s.res_a, optics, wh, S.s.bfactor)
    x0, x1, y0, y1 = wh.inside
    yx = np.array([[y0, x0], [y1 - 1, x1 - 1], [y0, (x0 + x1) // 2]])
    r = S.near_misses(wh, tm, tm2d.Band(tm), yx, 12000.0, 12000.0, 0.0)
    assert ((r["yx"][:, 0] >= y0) & (r["yx"][:, 0] < y1) & (r["yx"][:, 1] >= x0) & (r["yx"][:, 1] < x1)).all(), \
        (r["yx"], wh.inside)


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
    assert tm2d.stage_cuts_rule("auto", tm2d.SCALED_MAX_DIAMETER_A + 1) == "expect"
    assert tm2d.stage_cuts_rule("auto", 0.0) == "expect" and tm2d.stage_cuts_rule("auto", None) == "expect"
    assert tm2d.stage_cuts_rule("expect", 300.0) == "expect"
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
    # above the size limit auto is "expect": each micrograph scaled when its particle at the threshold is expected to
    # score below EXPECT_SCALED_SHARE of the reference at the sieve (a featureless particle), fixed otherwise
    monkeypatch.setattr(tm2d, "SCALED_MAX_DIAMETER_A", 20.0)
    S2, r2 = run("auto")
    exp = r2["stage_cuts"]
    assert S2.cut_rule == "expect"
    assert exp["rule"] == ("scaled" if exp["z_sieve"] < tm2d.EXPECT_SCALED_SHARE * tm2d.STAGE_REF["sieve"] else "fixed")
    monkeypatch.setattr(tm2d, "EXPECT_SCALED_SHARE", 10.0)
    low = run("auto")[1]["stage_cuts"]
    assert low["rule"] == "scaled" and all(abs(low[k] - scaled[k]) < 1e-6 for k in ("site_z", "screen_z", "mid_z"))
    monkeypatch.setattr(tm2d, "EXPECT_SCALED_SHARE", 0.0)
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
    assert tm2d.stage_cuts_rule("auto", tm2d.template_span(np.zeros((32, 32, 32), np.float32), 1.5, 5.0)) == "expect"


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
    assert tm2d.job_stage_cuts(prj, job, s, vol, 1.0, log=lambda *a: None) == "expect"
    st = job.params["stage_cuts_rule"]
    assert st["rule"] == "expect" and st["span_a"] == 100.04
    monkeypatch.setattr(tm2d, "template_span", lambda *a: 99.0)                 # resume: no new decision
    assert tm2d.job_stage_cuts(prj, job, s, vol, 1.0, log=lambda *a: None) == "expect"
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
    assert tm2d.job_stage_cuts(_CutsPrj(), j, s, vol, 1.0, log=lambda *a: None) == "expect"
    assert j.params["stage_cuts_rule"]["span_a"] == 300.0


def test_band_patches_temporaries_stay_within_the_work_budget():
    """Band.patches makes its patches in passes whose temporaries (float32 patches, their spectra, the band's values)
    fit the budget it is given, and search_sites_f gives it a share of its own: before, every pass held ~1 GB of
    float32 patches (and their spectra) whatever the budget, so a small budget was exceeded several times over. The
    vectors are the same whatever the passes, to the float32 rounding of a pass (one fp16 step)."""
    vol, apix, optics, mic, truth = _planted(0.5, seed=4)
    dev = gpu.default()
    if not gpu.is_gpu(dev):
        pytest.skip("GPU memory is measured on a GPU only")
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, diameter_a=60.0)
    S = tm2d.Search(vol, apix, s, mic.shape, apix, optics, 60.0, dev)
    wh = tm2d.whiten(mic.to(dev), apix, S.wa, s.dark)
    tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh, s.bfactor)
    band = tm2d.Band(tm)
    g = np.random.default_rng(0)
    ny, nx = wh.image.shape
    yx = np.stack([g.integers(2, ny - 2, 2000), g.integers(2, nx - 2, 2000)], 1)   # (fits a shared 11 GB card)
    per = band.patch_bytes() * 9
    work = 64 * per                                      # 64 sites' temporaries per pass
    ref = band.patches(wh.image, yx, 1, torch.float16)
    out_bytes = ref.numel() * ref.element_size()
    del ref
    gpu.synchronize(dev)
    base = gpu.memory_allocated(dev)
    gpu.reset_peak_memory_stats(dev)
    X = band.patches(wh.image, yx, 1, torch.float16, work=work)
    gpu.synchronize(dev)
    extra = gpu.max_memory_allocated(dev) - base - out_bytes
    assert extra <= 1.5 * work, (extra, work, len(yx) * per)
    # (to one fp16 step: the float32 values of a pass depend on its size in their last bits on some backends - Intel
    # XPU: 0.4 % of them by <= 2e-6 at values ~1 - and 64 of 14.8 M then round to the neighbouring fp16 value; the
    # same call twice gives the same bits there too)
    ref = band.patches(wh.image, yx, 1, torch.float16)
    assert torch.equal(ref, band.patches(wh.image, yx, 1, torch.float16))
    assert torch.allclose(X.float(), ref.float(), rtol=2.0 ** -10, atol=1e-5), float((X.float() - ref.float()).abs().max())
    assert float((X != ref).float().mean()) < 1e-4
    del X, ref
    # search_sites_f at a small budget stays near it (its patches' passes included)
    A = S.A[:256]
    rows = tm2d.ctf_rows(12000.0, 12000.0, 0.0, np.array([0.0]))
    wk = 48_000_000
    gpu.synchronize(dev)
    base = gpu.memory_allocated(dev)
    gpu.reset_peak_memory_stats(dev)
    r = tm2d_search.search_sites_f(wh, tm, A, rows, yx, 1, band=band, work=wk)
    gpu.synchronize(dev)
    used = gpu.max_memory_allocated(dev) - base
    assert used <= 2.0 * wk, (used, wk)
    assert r["max"].shape == (len(yx), 9)


def test_expect_rule_scales_micrographs_below_the_share(monkeypatch):
    """stage_cuts "expect" (auto above SCALED_MAX_DIAMETER_A): a micrograph whose particle at the threshold is expected
    to score below EXPECT_SCALED_SHARE (0.75) of the reference at the sieve gets scaled gates; from that share up it
    keeps the fixed gates and the fixed rule (no near-miss step). A D7 proteasome 160 A across reads 0.88 - 0.90 and so
    keeps the fixed gates: scaled ones there switched the near-miss step on, which cost a D2 particle at 3.5 A 197 s
    against 3.4 s per micrograph for 0.982 against 0.977 of its reference particles."""
    vol, apix, optics, mic, truth = _planted(1.0, seed=4)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, min_dist_frac=1.5, sieve_energy=0.0, min_z=-50.0, diameter_a=60.0)
    dev = gpu.default()
    orig, share = tm2d.stage_expect, {}

    def fake(tm, ctf, res, thr, *a, **k):
        ex = orig(tm, ctf, res, thr, *a, **k)
        return [dict(ex[0], z=share["v"] * tm2d.STAGE_REF["sieve"]), dict(ex[1], z=share["v"] * tm2d.STAGE_REF["mid"])]
    monkeypatch.setattr(tm2d, "stage_expect", fake)
    monkeypatch.setattr(tm2d, "SCALED_MAX_DIAMETER_A", 20.0)
    s0 = tm2d.TemplateMatchSettings()
    out = {}
    assert tm2d.EXPECT_SCALED_SHARE == 0.75
    for v in (0.70, 0.89, 1.02):
        share["v"] = v
        S = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(**kw), mic.shape, apix, optics, 60.0, dev)
        out[v] = S.run(mic, apix, 12000.0, 12000.0, 0.0)["stage_cuts"]
        assert S.cut_rule == "expect"
    assert out[0.70]["rule"] == "scaled" and out[0.70]["site_z"] < s0.site_z and out[0.70]["mid_z"] < s0.mid_z, out
    assert out[0.89]["rule"] == "fixed" and out[0.89]["mid_z"] == s0.mid_z, out
    assert out[1.02]["rule"] == "fixed" and out[1.02]["mid_z"] == s0.mid_z, out


def test_template_bfactor_auto_is_recorded_and_the_stage_rule_reads_the_map_as_it_is():
    """bfactor < 0: the search resolves the B per micrograph and returns it (template_b, envelope); a fixed bfactor
    is returned as it is. The stage-cut rule and its expected sieve score are those of the map as it is (B 0) for any
    template B-factor: with the blurred template the band share read higher and an apoferritin-like particle got the
    fixed cuts (a fifth of its picks lost)."""
    vol, apix, optics, mic, _ = _planted(1.0, seed=4)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, diameter_a=60.0, min_dist_frac=1.5, sieve_energy=0.0, min_z=-50.0, stage_cuts="scaled")
    dev = gpu.default()
    out = {}
    for b in (0.0, 300.0, -1.0):
        S = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(bfactor=b, **kw), mic.shape, apix, optics, 60.0, dev)
        out[b] = S.run(mic, apix, 12000.0, 12000.0, 0.0)
    assert out[0.0]["template_b"] == 0.0 and out[300.0]["template_b"] == 300.0 and "envelope" not in out[300.0]
    e = out[-1.0]["envelope"]
    assert out[-1.0]["template_b"] == e["b"] >= 0.0 and set(e) >= {"fit", "ddf", "t", "dll_rings", "dll_t"}, e
    for b in (300.0, -1.0):
        assert out[b]["stage_cuts"]["rule"] == out[0.0]["stage_cuts"]["rule"], (b, out[b]["stage_cuts"], out[0.0]["stage_cuts"])
        for k in ("z_sieve", "z_mid", "share_sieve", "site_z", "screen_z", "mid_z"):    # (the same numbers to float32
            # rounding: a GPU's reductions need not repeat bit for bit - an RTX PRO 4500 Blackwell differed by 3e-8)
            assert out[b]["stage_cuts"][k] == pytest.approx(out[0.0]["stage_cuts"][k], rel=1e-6), (b, k, out[b]["stage_cuts"],
                                                                                                out[0.0]["stage_cuts"])
    rec = tm2d.mic_record("m", out[-1.0], np.ones(len(out[-1.0]["z"]), bool), 1.0)
    assert rec["template_b"] == round(e["b"], 1) and tm2d._valid_record(rec)
    # a negative B given to Templates directly is none (never a sharpening)
    wh = tm2d.whiten(mic.to(dev), apix, 2.5, True)
    S = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(**kw), mic.shape, apix, optics, 60.0, dev)
    assert torch.equal(tm2d.Templates(S.vol, wh.apix, 5.0, optics, wh, -1.0).filt,
                       tm2d.Templates(S.vol, wh.apix, 5.0, optics, wh, 0.0).filt)


def test_site_statistic_reports_the_pose_of_the_trial_that_scored(monkeypatch):
    """When the sampled grid trials' maximum at a site beats the grid trial nearest the refined orientation, the score
    is that sampled trial's, and so are the orientation and plane site_statistic reports (sampled True); the cascade
    reports such a pick at that pose, defocus and pixel. Here the refined orientation given is 90 deg off the planted
    particle's and the sample is the whole grid: the reported pose is the particle's (or its near-180 deg alias, which
    this ellipsoid-like test object has), not the one given."""
    vol, apix, optics, mic, truth = _planted(0.3, seed=4)
    dev = gpu.default()
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, diameter_a=60.0, min_dist_frac=1.5, sieve_energy=0.0, stats_orientations=0)
    S = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(**kw), mic.shape, apix, optics, 60.0, dev)
    wh = tm2d.whiten(mic.to(dev), apix, S.wa, S.s.dark)
    tm = tm2d.Templates(S.vol, wh.apix, S.s.res_a, optics, wh, S.s.bfactor)
    band = tm2d.Band(tm)
    Cc = band.ctf(S._ctf(12000.0, 12000.0, 0.0, S.dz))
    yx = np.round(truth[:, ::-1] / np.array([wh.apix, wh.apix_x])).astype(np.int64)
    n = len(truth)
    rng = np.random.default_rng(4)                      # (_planted's poses: the same draws)
    At = euler_to_matrix(torch.tensor(rng.uniform(-180, 180, n)), torch.tensor(np.degrees(np.arccos(rng.uniform(-1, 1, n)))),
                         torch.tensor(rng.uniform(-180, 180, n))).float()
    off = euler_to_matrix(torch.tensor([0.0]), torch.tensor([90.0]), torch.tensor([0.0])).float()
    wrong = off @ At
    # the sample in another order than the grid: the winner's pose is read from the sample, not from the grid
    S.A_stats = S.A_stats[torch.randperm(len(S.A_stats), generator=torch.Generator().manual_seed(1)).to(dev)]
    st = S.site_statistic(wh, tm, band, Cc, yx, wrong.to(dev), 12000.0, 12000.0, 0.0)
    err = ang_err(st["A"].cpu().float(), At)
    assert bool(st["sampled"].all()), st["sampled"]
    assert (err < 15.0).sum() >= 3, err                 # (one particle's best trial may be its ~180 deg alias)
    # a template box that already holds the CTF's spread (no padded box): the sampled winner still scores
    monkeypatch.setattr(tm2d, "unwrapped_box", lambda tm_, *a: tm_.b)
    same = S.site_statistic(wh, tm, band, Cc, yx, wrong.to(dev), 12000.0, 12000.0, 0.0)
    assert bool(same["sampled"].all()), same["sampled"]
    assert (ang_err(same["A"].cpu().float(), At) < 15.0).sum() >= 3
    monkeypatch.undo()
    right = S.site_statistic(wh, tm, band, Cc, yx, At.to(dev), 12000.0, 12000.0, 0.0)
    assert np.median(ang_err(right["A"].cpu().float(), At)) < 12.0
    # the cascade takes the pose, plane and pixel of a sampled winner
    orig = tm2d.Search.site_statistic
    seen = {}

    def forced(self, wh, tm, band, Cc, yx, A, du, dv, angle):
        o = orig(self, wh, tm, band, Cc, yx, A, du, dv, angle)
        m = len(yx)
        o["sampled"] = torch.ones(m, dtype=torch.bool, device=o["cc"].device)
        o["A"] = torch.eye(3, device=o["cc"].device).expand(m, 3, 3).clone()
        o["plane"] = torch.zeros(m, dtype=torch.long, device=o["cc"].device)
        o["yx"] = np.asarray(yx) + np.array([1, 0])     # (the winner one pixel off the site given)
        seen["yx"] = o["yx"].copy()
        return o
    centres = []

    def near(self, wh, tm, band, yx, du, dv, angle):
        centres.append(np.asarray(yx).copy())
        n = len(yx)
        return dict(z=np.full(n, -1.0), yx=np.asarray(yx), A=torch.eye(3, device=dev).expand(n, 3, 3).clone(),
                    dz=torch.zeros(n, device=dev), cc=torch.zeros(n, device=dev), mean=torch.zeros(n, device=dev),
                    std=torch.ones(n, device=dev))
    monkeypatch.setattr(tm2d.Search, "site_statistic", forced)
    monkeypatch.setattr(tm2d.Search, "near_misses", near)
    monkeypatch.setattr(tm2d, "_NEAR", "all")
    monkeypatch.setattr(tm2d, "NEAR_MARGIN", 1e9)        # (every site below the threshold searched again)
    r = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(**dict(kw, stats_orientations=4000, near_misses=True)),
                    mic.shape, apix, optics, 60.0, dev).run(mic, apix, 12000.0, 12000.0, 0.0)
    assert len(r["z"]) >= 1
    assert np.allclose(r["tilt"], 0.0, atol=1e-3) and np.allclose(r["dz"], S.dz[0]), (r["tilt"], r["dz"])
    px = r["xy_a"] / np.array([wh.apix_x, wh.apix])
    assert np.allclose(px, np.round(px), atol=1e-3), px        # (the sampled trial's integer pixel: no sub-pixel)
    won = {tuple(v) for v in np.asarray(seen["yx"]).astype(np.int64)}
    assert all((int(round(y)), int(round(x))) in won for x, y in px), px     # (at the winner's pixel)
    assert centres and all(tuple(v) in won for c in centres for v in np.asarray(c).astype(np.int64)), centres


def test_stage_cuts_by_size_and_near_misses_off_make_the_fast_choice(monkeypatch):
    """stage_cuts "size": scaled for a template spanning up to SCALED_MAX_DIAMETER_A, fixed above it and when its span
    is unknown, on every micrograph (no per-micrograph expectation); near_misses False: no near-miss search even on a
    micrograph with scaled cuts (the default; on: searched). The preset Fast search sets both; Full search is the
    exhaustive mode."""
    assert tm2d.stage_cuts_rule("size", 60.0) == "scaled"
    assert tm2d.stage_cuts_rule("size", tm2d.SCALED_MAX_DIAMETER_A + 1) == "fixed"
    assert tm2d.stage_cuts_rule("size", None) == "fixed" and tm2d.stage_cuts_rule("size", 0.0) == "fixed"
    assert tm2d.TemplateMatchSettings().near_misses is False
    vol, apix, optics, mic, truth = _planted(1.2, seed=5)
    kw = dict(res_a=5.0, angle_step=12.0, psi_step=12.0, defocus_range_a=400.0, defocus_step_a=400.0, sieve_res_a=6.0,
              sieve_step=12.0, diameter_a=60.0, min_dist_frac=1.5, sieve_energy=0.0, min_z=4.0)
    dev = gpu.default()
    calls = []

    def fake(self, wh, tm, band, yx, du, dv, angle):
        calls.append(len(yx))
        n = len(yx)
        return dict(z=np.full(n, -1.0), yx=np.asarray(yx), A=torch.eye(3, device=dev).expand(n, 3, 3).clone(),
                    dz=torch.zeros(n, device=dev), cc=torch.zeros(n, device=dev), mean=torch.zeros(n, device=dev),
                    std=torch.ones(n, device=dev))
    monkeypatch.setattr(tm2d.Search, "near_misses", fake)

    def run(**extra):
        S = tm2d.Search(vol, apix, tm2d.TemplateMatchSettings(**dict(kw, **extra)), mic.shape, apix, optics, 60.0, dev)
        r = S.run(mic, apix, 12000.0, 12000.0, 0.0)
        c = list(calls)
        calls.clear()
        return S, r, c
    S, r, c = run(stage_cuts="size", near_misses=True)
    assert S.cut_rule == "scaled" and r["stage_cuts"]["rule"] == "scaled" and c, (S.cut_rule, r["stage_cuts"], c)
    for extra in (dict(near_misses=False), {}):                  # (off, given or by default)
        S, r, c = run(stage_cuts="size", **extra)
        assert r["stage_cuts"]["rule"] == "scaled" and c == [] and "near" not in r["stage_cuts"]
    monkeypatch.setattr(tm2d, "SCALED_MAX_DIAMETER_A", 20.0)
    S, r, c = run(stage_cuts="size", near_misses=True)
    assert S.cut_rule == "fixed" and r["stage_cuts"]["rule"] == "fixed" and c == []
    s0 = tm2d.TemplateMatchSettings()
    assert (r["stage_cuts"]["site_z"], r["stage_cuts"]["mid_z"]) == (s0.site_z, s0.mid_z)
    # a job decides "size" once from the template's span, as auto
    monkeypatch.setattr(tm2d, "template_span", lambda *a: 150.0)
    s = tm2d.TemplateMatchSettings(stage_cuts="size", template_file="/x/t.mrc", res_a=3.5)
    job = _CutsJob({})
    assert tm2d.job_stage_cuts(_CutsPrj(), job, s, np.zeros((8, 8, 8), np.float32), 1.0, log=lambda *a: None) == "fixed"
    assert job.params["stage_cuts_rule"]["span_a"] == 150.0
    # the presets: fast = size + no near misses; full = exhaustive
    from celeris import jobpresets as jp
    fast, full = jp.get("TemplateMatch", "Fast search"), jp.get("TemplateMatch", "Full search (exhaustive)")
    assert fast["values"] == dict(stage_cuts="size", near_misses=False), fast["values"]
    assert full["values"] == dict(mode="exhaustive"), full["values"]


def test_near_misses_off_wins_over_the_comparison_switch(monkeypatch):
    """near_misses False (the Fast search preset) turns the near-miss search off whatever CELERIS_TM_NEAR says; the
    switch only widens it ("all") or turns it off ("0") for a search that has it on."""
    for env in ("all", "1", "0"):
        monkeypatch.setattr(tm2d, "_NEAR", env)
        assert not tm2d._near_on("scaled", False) and not tm2d._near_on("fixed", False)
    monkeypatch.setattr(tm2d, "_NEAR", "all")
    assert tm2d._near_on("fixed", True) and tm2d._near_on("scaled", True)
    monkeypatch.setattr(tm2d, "_NEAR", "1")
    assert tm2d._near_on("scaled", True) and not tm2d._near_on("fixed", True)

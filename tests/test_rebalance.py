# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RebalanceViews (rebalance.py): view bins, the cap, the halves, and the effect on a map with a preferred view (CPU,
~2 min; CELERIS_DEVICE=cpu or a GPU).

    - bins: a direction, its opposite and its symmetry copies share a bin;
    - the cap: no bin above it, bins under it untouched, each half set capped in proportion, keep best = the highest
      fits, a seed gives the same choice again;
    - the job on a simulated particle with 80 % of the particles within 12 deg of one view: the Select it makes holds
      the kept particles with their poses and halves; Reconstruct at fixed poses from all particles, the rebalanced
      ones and a random subset of the same size: the rebalanced map's directional FSC to the truth is more even than
      either's, and its half maps' more even than the random subset's (cFAR, and the cones' band-mean FSC).

    pytest -q tests/test_rebalance.py
"""
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import abinitio as ab
from celeris import rebalance as rb
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs

BOX, APIX, N, NOISE = 64, 3.0, 6000, 2.0
DEFOCUS = (10000.0, 15000.0, 20000.0, 25000.0)
TOP = 0.8                                     # share of the particles near one view
Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log


def test_bins_share_equivalent_views():
    g = np.random.default_rng(0)
    d = g.normal(size=(500, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    b, nb = rb.view_bins(d, 10.0, "C1")
    assert nb > 300 and (rb.view_bins(-d, 10.0, "C1")[0] == b).all()
    ops = ab.symmetry_ops("C4").numpy()
    b4, _ = rb.view_bins(d, 10.0, "C4")
    for S in ops:
        assert (rb.view_bins(d @ S, 10.0, "C4")[0] == b4).all()
    assert len(np.unique(b4)) < len(np.unique(b))


def test_continuous_orientation_weights():
    # 1000 particles: 900 near pole (0, 0, 1), 100 random over sphere
    g = np.random.default_rng(42)
    rot_cluster = g.uniform(-180, 180, 900)
    tilt_cluster = g.normal(0, 5, 900) % 180
    rot_rand = g.uniform(-180, 180, 100)
    tilt_rand = g.uniform(0, 180, 100)
    rot = np.concatenate([rot_cluster, rot_rand])
    tilt = np.concatenate([tilt_cluster, tilt_rand])

    w0 = rb.orientation_weights(rot, tilt, gamma=0.0)
    assert np.allclose(w0, 1.0)

    w = rb.orientation_weights(rot, tilt, gamma=0.5, smooth_deg=10.0)
    assert len(w) == 1000
    assert abs(w.mean() - 1.0) < 1e-4
    # Overrepresented cluster should have lower weights than rare random orientations
    assert w[:900].mean() < w[900:].mean()
    # Ratios should be significantly different
    assert w[900:].mean() / w[:900].mean() > 2.0


def test_orientation_prior():
    g = np.random.default_rng(42)
    rot_cluster = g.uniform(-180, 180, 900)
    tilt_cluster = g.normal(0, 5, 900) % 180
    rot_rand = g.uniform(-180, 180, 100)
    tilt_rand = g.uniform(0, 180, 100)
    rot = np.concatenate([rot_cluster, rot_rand])
    tilt = np.concatenate([tilt_cluster, tilt_rand])

    prior = rb.OrientationPrior(rot, tilt, sym="C1", alpha=1.5)
    # Pole view matrix: viewing direction is (0, 0, 1) -> row 2 is [0, 0, 1]
    A_pole = torch.eye(3).unsqueeze(0)
    # Side view matrix: viewing direction is (1, 0, 0)
    A_side = torch.tensor([[[0., 0., 1.], [0., 1., 0.], [1., 0., 0.]]])

    lp_pole = prior(A_pole)
    lp_side = prior(A_side)
    # Pole view is crowded, should have negative log prior
    assert lp_pole.item() < 0.0
    # Side view is rare, should have positive log prior
    assert lp_side.item() > 0.0
    # Difference should favor the rare side view by several log units
    assert lp_side.item() - lp_pole.item() > 1.0


def test_cap_halves_best_and_seed():
    g = np.random.default_rng(1)
    bins = np.r_[np.zeros(1000, int), np.ones(40, int), np.full(7, 2)]
    half = g.integers(0, 2, len(bins))
    half[:1000] = (np.arange(1000) < 700)                 # bin 0: 700 in half 1, 300 in half 0
    score = g.random(len(bins))
    k = rb.rebalance(bins, half, score, 50, seed=3, keep="best")
    c = np.bincount(bins[k], minlength=3)
    assert c.tolist() == [50, 40, 7]
    k0 = k[bins[k] == 0]
    assert (half[k0] == 1).sum() == 35 and (half[k0] == 0).sum() == 15
    for h in (0, 1):                                      # the best fits of each half in the full bin
        inb = np.flatnonzero((bins == 0) & (half == h))
        top = inb[np.argsort(-score[inb])][: (half[k0] == h).sum()]
        assert set(top) == set(k0[half[k0] == h])
    r1 = rb.rebalance(bins, half, score, 50, seed=3, keep="random")
    assert (rb.rebalance(bins, half, score, 50, seed=3, keep="random") == r1).all()
    assert not (rb.rebalance(bins, half, score, 50, seed=4, keep="random") == r1).all()
    assert np.bincount(bins[r1], minlength=3).tolist() == [50, 40, 7]


# --------------------------------------------------------------------------------- the job, on a preferred view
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


@pytest.fixture(scope="module")
def preferred(tmp_path_factory):
    """A simulated particle seen TOP of the time within 12 deg of the z axis, the rest from everywhere."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    if not gpu.count():
        pytest.skip("needs a GPU (or CELERIS_DEVICE=cpu)")
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("rebalance")
    g = torch.Generator().manual_seed(7)
    truth = _object(BOX)
    V = ab.Volume(BOX, dev)
    V.set_real(truth.to(dev))
    top = torch.rand(N, generator=g) < TOP
    ct = torch.where(top, 1 - torch.rand(N, generator=g) * (1 - np.cos(np.radians(12))), torch.rand(N, generator=g) * 2 - 1)
    tilt = torch.rad2deg(torch.arccos(ct))
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 6.0
    mic = torch.arange(N) % len(DEFOCUS)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 4], ctf_p[:, 5] = 150.0, 1
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)
    xs = []
    for i in range(0, N, 1000):
        sl = slice(i, i + 1000)
        c = ctf_2d(ctf_p[sl].to(dev), Optics(300.0, 2.7, 0.1), fy, fx, BOX * APIX)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t[sl, 0, None, None].to(dev) + fy[None, :, None] * t[sl, 1, None, None].to(dev)))
        xs.append(torch.fft.irfft2(V.project(A[sl].to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu())
    x = torch.cat(xs)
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
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (8192, 8192),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=140.0,
                                     dark=True), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 200.0 * (k % 40), 300.0 + 200.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    half = (torch.randperm(N, generator=g) % 2).numpy()
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    tj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    prj.table(tj, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic.numpy() + mids[0])
    ab._save_mrc(tj.out("map_nomask.mrc"), truth, APIX)
    prj.set_status(tj, "finished", dict(resolution_a=8.0, sym="C1"))
    return dict(prj=prj, ex=ex, truth=tj, uid=uid, half=half, top=top.numpy(), vol=truth.numpy())


def _band_even(curves, directions, lo: int, hi: int) -> tuple:
    """Per cone the mean FSC over shells lo..hi: (cones within 30 deg of z - the directions only the side views fill -
    over the rest, the lowest cone over the highest)."""
    m = np.asarray(curves, float)[:, lo:hi + 1].mean(1)
    near = np.abs(np.asarray(directions)[:, 2]) >= np.cos(np.radians(30))
    return float(m[near].mean() / m[~near].mean()), float(m.min() / m.max())


def _reconstruct(prj, particles, truth, vol):
    import json
    from celeris import jobs
    from celeris.diagnostics import directional_fsc_3d
    from celeris.maputil import fsc_crossing
    from celeris.reconstruct import run_reconstruct
    j = jobs.new_job(prj, "Reconstruct", {"particles": particles, "compare": truth.id}, dict(sharpen=False, seed=1))
    run_reconstruct(prj, j, log=Q)
    s = prj.summary_of(j)
    d = s.get("directional_fsc") or {}
    with open(j.find("fsc_directional.json"), encoding="utf-8") as f:                # the half maps' cones
        dj = json.load(f)
    kc = fsc_crossing(np.asarray(dj["fsc_global"], float), 0.143)
    halves = _band_even(dj["fsc_per_cone"], dj["directions"], int(kc / 2), int(kc))
    h1, h2 = jobs.refinement_halves(j)[:2]                           # the map's cones against the truth, 20 - 8 A
    dt = directional_fsc_3d(0.5 * (h1 + h2), vol, APIX, None, thresholds=(0.5,), device="cpu", correct=False)
    truth_even = _band_even(dt["fsc"], dt["directions"], int(BOX * APIX / 20), int(BOX * APIX / 8))
    return dict(particles=s["particles"], res=s.get("resolution_a"), cfar=d.get("cfar"), sph=d.get("sphericity"),
                corr=s["compare"]["corr_in_mask"], fsc05=s["compare"]["fsc05_a"], halves_even=halves,
                truth_even=truth_even)


def test_rebalanced_map_is_more_even(preferred):
    from celeris import jobs
    from celeris.jobinputs import poses_of
    prj, tj = preferred["prj"], preferred["truth"]
    j = jobs.new_job(prj, "RebalanceViews", {"particles": tj.id}, dict(cap="percentile", cap_percentile=60.0))
    rb.run_rebalance(prj, j, log=Q)
    s = prj.summary_of(j)
    sel = prj.job(s["select_id"])
    kept = np.asarray(prj.selected_uids(sel))
    assert s["kept"] == len(kept) < N and s["bin_max_after"] <= s["cap"] < s["bin_max_before"]
    assert s["scf_after"] > s["scf_before"]
    # the top view thinned, the rest kept
    o = np.argsort(preferred["uid"])
    idx = o[np.searchsorted(preferred["uid"][o], kept)]
    assert preferred["top"][idx].mean() < TOP - 0.2
    assert (~preferred["top"][idx]).sum() > 0.75 * (~preferred["top"]).sum()
    # halves: each kept particle in its own half, the two about as balanced as before
    h = preferred["half"][idx]
    assert abs(h.mean() - 0.5) < 0.05
    assert poses_of(prj, sel).id == tj.id
    # fixed poses: all, rebalanced, a random subset of the same size
    rnd = np.random.default_rng(5).choice(preferred["uid"], len(kept), replace=False)
    rs = prj.select(tj, rnd, label="random_same_size")
    a, b, c = (_reconstruct(prj, p, tj, preferred["vol"]) for p in (tj.id, sel.id, rs.id))
    print("\nall", a, "\nrebalanced", b, "\nrandom", c)
    assert b["particles"] == len(kept) and c["particles"] == len(kept)
    # Against the truth the rebalanced map is the most even: the thin directions about z keep up with the rest, and its
    # worst cone is closest to its best (12 noise seeds: near-z / rest 0.93 / 0.99 / 0.88, lowest / highest cone
    # 0.74 / 0.84 / 0.56 for all / rebalanced / random; the rebalanced highest in every seed) ...
    for i in (0, 1):
        assert b["truth_even"][i] > a["truth_even"][i] and b["truth_even"][i] > c["truth_even"][i], (i, a, b, c)
    # ... and its half maps are more even than a random subset's of the same size (lowest / highest cone of the band-mean
    # FSC 0.79 vs 0.58 over the 12 seeds, cFAR 0.51 vs 0.33), and the map closer to the truth.
    assert b["halves_even"][1] > c["halves_even"][1], (b, c)
    if b["cfar"] is not None and c["cfar"] is not None:
        assert b["cfar"] > c["cfar"], (b, c)
    assert b["corr"] > c["corr"], (b, c)
    # At 1,028 particles each cone's FSC near the crossing is noisier than diagnostics.CONE_SD_MAX: the directional
    # FSC reports "not measured" there (cFAR None) and the band-mean evenness above is the measure.
    # Not asserted: the half maps' cFAR against all particles'. cFAR (cryoSPARC's: r^2-weighted area to each cone's
    # 0.143 crossing, diagnostics.cfar_of) is set by the extreme cones' crossings, and at box 64 near 11 A a 20 deg
    # cone's FSC is a noisy number: isotropic half maps at these shells read 0.45 (diagnostics.isotropic_null), all
    # particles 0.49 and the rebalanced 0.51 on average, the rebalanced higher in 7 of 12 seeds. The unweighted area to
    # Nyquist sums the mid-band FSC and ranks them (10 of 12).


@pytest.mark.parametrize("sym", ["C1", "C4", "D2", "D7", "O"])
def test_uniform_views_are_kept_evenly(sym):
    """Uniform poses: the 70th-percentile cap thins only the Poisson noise of the bins, by the same share all over
    the sphere. The lowest-index-copy bins removed 7 - 9 % in D2 / D7 / O, unevenly by view."""
    q = torch.randn(200000, 4, generator=torch.Generator().manual_seed(1))
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    A = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    rot, tilt, _ = (v.numpy() for v in ab.matrix_to_euler(A))
    rv = rb.rebalance_views(rot, tilt, None, None, rb.RebalanceSettings(cap_percentile=70.0), sym)
    kept = np.zeros(len(rot), bool)
    kept[rv["keep"]] = True
    assert kept.mean() > 0.97, (sym, kept.mean())
    pole = np.abs(np.cos(np.radians(tilt))) > 0.5
    assert abs(kept[pole].mean() - kept[~pole].mean()) < 0.02, sym


def test_rebalance_of_a_selection_keeps_poses(preferred):
    """RebalanceViews on a Select of a refinement: its Select still holds the refinement's poses and halves (it was
    made from the input, a selection of a selection, which held images only)."""
    from celeris import jobs
    from celeris.jobinputs import poses_of
    prj, tj = preferred["prj"], preferred["truth"]
    sub = prj.select(tj, preferred["uid"][::2], label="every_other")
    j = jobs.new_job(prj, "RebalanceViews", {"particles": sub.id}, dict(cap="percentile", cap_percentile=60.0))
    rb.run_rebalance(prj, j, log=Q)
    sel = prj.job(prj.summary_of(j)["select_id"])
    assert poses_of(prj, sel) is not None and poses_of(prj, sel).id == tj.id
    kept = np.asarray(prj.selected_uids(sel))
    assert np.isin(kept, preferred["uid"][::2]).all() and 0 < len(kept) < len(preferred["uid"][::2])


def test_view_weights_cap():
    """refine_particles' rebalance (abinitio._view_weights, AbinitioParams.rebalance) is a cap: no ~10 deg view bin counts
    more than cap x the median occupied bin, particles in bins under it keep weight 1 (not a density power
    renormalised to mean 1: weights above 1, a cap of 2 meaning full equalisation)."""
    g = torch.Generator().manual_seed(0)
    n = 20000
    top = torch.rand(n, generator=g) < 0.7
    ct = torch.where(top, 1 - torch.rand(n, generator=g) * (1 - np.cos(np.radians(8))), torch.rand(n, generator=g) * 2 - 1)
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360 - 180, torch.rad2deg(torch.arccos(ct)),
                           torch.rand(n, generator=g) * 360 - 180)
    rot, tilt = ab.sphere_directions(10.0)
    th, ph = torch.deg2rad(tilt), torch.deg2rad(rot)
    bins = torch.stack([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()], -1)
    k = (A[:, 2, :] @ bins.T).argmax(1)
    cnt = torch.bincount(k, minlength=len(bins)).float()
    med = cnt[cnt > 0].median()
    for cap in (1.0, 2.0):
        w = ab._view_weights(A, cap)
        assert float(w.max()) <= 1.0 + 1e-6
        per_bin = torch.zeros(len(bins)).index_add_(0, k, w)
        assert float(per_bin.max()) <= cap * float(med) + 1e-3
        under = cnt[k] <= cap * med
        assert bool((w[under] == 1).all()) and float(w[~under].max()) < 1



def _cone_dfsc(axis=(0.0, 0.0, 1.0), half_deg=30.0, n=300, good=19.0, bad=11.0, seed=0, worse=None, jitter=0.3):
    """A directional FSC with the cones within half_deg of axis (or the cones `worse`) falling off at shell `bad`, the
    others at `good` (33 shells)."""
    g = np.random.default_rng(seed)
    u = g.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    u[u[:, 2] < 0] *= -1                                   # a hemisphere, as diagnostics' cones
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    inside = (np.abs(u @ a) >= np.cos(np.radians(half_deg))) if worse is None else worse(u)
    k = np.arange(33)
    kc = np.where(inside, bad, good)[:, None] + g.normal(0, jitter, (n, 1))
    F = 1 / (1 + np.exp((k[None] - kc) / 1.5))
    return dict(directions=u, fsc=F, fsc_global=1 / (1 + np.exp((k - good) / 1.5))), inside


def test_missing_cone_found_or_refused():
    """missing_cone finds a real cone's axis and size, and refuses when no direction is worse or the worse ones are not
    one cone (taking every cone worse than 1.3 x the best and the smallest |cos| of any gives, on a 30 deg cone about
    z, a threshold of 0.003, nearly the whole sphere)."""
    for axis in ((0, 0, 1), (1, 0, 1)):
        d, inside = _cone_dfsc(axis, 30.0)
        ax, half, note = rb.missing_cone(d, cone_angle_deg=0.0)
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        assert abs(ax @ a) > 0.98 and 20 <= half <= 32, (ax, half)
        assert rb.missing_cone(d, cone_angle_deg=25.0)[1] == 25.0
    flat, _ = _cone_dfsc(half_deg=0.0, jitter=0.0)        # every direction alike
    with pytest.raises(ValueError, match="no viewing direction is clearly worse"):
        rb.missing_cone(flat)
    ring, _ = _cone_dfsc(worse=lambda u: np.abs(u[:, 2]) < 0.3)   # worse directions in a ring about z
    with pytest.raises(ValueError, match="not one cone"):
        rb.missing_cone(ring)


def test_rot180_z_about_the_centre():
    """POCS's C2 step turns about voxel n // 2 (a plain flip of y, x turns about (n - 1) / 2: one voxel off for even
    boxes, max error 0.49 on a unit blob)."""
    for n in (32, 33):
        c = n // 2
        z, y, x = np.meshgrid(*(np.arange(n),) * 3, indexing="ij")
        blob = lambda dy, dx: np.exp(-((z - c) ** 2 + (y - c - dy) ** 2 + (x - c - dx) ** 2) / 4.0)  # noqa: E731
        got = rb.rot180_z(torch.as_tensor(blob(5, 3), dtype=torch.float32)).numpy()
        assert np.abs(got - blob(-5, -3)).max() < 1e-5
        sym = torch.as_tensor(blob(5, 3) + blob(-5, -3), dtype=torch.float32)
        assert float((rb.rot180_z(sym) - sym).abs().max()) < 1e-5


def test_view_density_counts_every_copy():
    """Uniform viewing directions get weights ~1 (orientation_weights) and a ~0 prior (OrientationPrior) in every point
    group: each particle is counted at all its equivalent directions before the smoothing. Counting only the
    lowest-index copy and smoothing over the empty copies gave uniform poses weights 0.86 - 3.04 (C1), 0.60 - 3.65 (D2)."""
    g = np.random.default_rng(0)
    n = 60000
    rot = g.uniform(-180, 180, n)
    tilt = np.degrees(np.arccos(g.uniform(-1, 1, n)))
    for sym in ("C1", "C4", "D2"):
        w = rb.orientation_weights(rot, tilt, sym=sym, gamma=1.0)
        assert 0.85 < w.min() and w.max() < 1.15, (sym, w.min(), w.max())
        lp = rb.OrientationPrior(rot, tilt, sym=sym, alpha=1.0).log_w
        assert float(lp.abs().max()) < 0.15, (sym, float(lp.abs().max()))


def test_pocs_refuses_without_a_cone():
    """POCS refuses (instead of filling a guessed region) when the halves' directional FSC shows no missing cone."""
    b = 32
    g = np.random.default_rng(42)
    x = np.zeros((b, b, b), dtype=np.float32)
    x[b // 4: 3 * b // 4, b // 4: 3 * b // 4, b // 4: 3 * b // 4] = 1.0
    mask = (x > 0.5).astype(np.float32)
    h1 = x + g.normal(0, 0.1, x.shape).astype(np.float32)
    h2 = x + g.normal(0, 0.1, x.shape).astype(np.float32)
    with pytest.raises(ValueError, match="POCS"):
        rb.pocs_inpaint_halves(h1, h2, mask, apix=3.0, sym="C1", iters=3, cone_angle_deg=30.0)

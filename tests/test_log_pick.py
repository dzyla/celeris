# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Laplacian-of-Gaussian picker (picking.log_candidates, Pick blob_shape "log"): synthetic, CPU."""
import numpy as np
import torch

from celeris import picking as pk


def _mic(rng, ny=600, nx=1100, apix=4.0, diams=(120.0, 180.0), n_each=25, noise=1.0):
    """A non-square micrograph (dark Gaussian blobs of two sizes in white noise): image, apix, positions (A), sizes."""
    yy, xx = np.mgrid[:ny, :nx].astype(np.float32)
    img, pts, size = np.zeros((ny, nx), np.float32), [], []
    for d in diams:
        k = 0
        while k < n_each:
            c = rng.uniform(1.2 * max(diams) / apix, [nx - 1.2 * max(diams) / apix, ny - 1.2 * max(diams) / apix])
            if all(np.hypot(*(c - q)) * apix > 0.75 * (d + s) for q, s in zip(pts, size)):
                pts.append(c)
                size.append(d)
                k += 1
    for (x, y), d in zip(pts, size):
        img += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (d / 2 / apix / 1.4) ** 2))
    mic = torch.as_tensor(-img + rng.normal(0, noise, img.shape).astype(np.float32))
    return mic, apix, np.array(pts) * apix, np.array(size)


def test_log_finds_both_sizes_on_a_non_square_micrograph():
    rng = np.random.default_rng(0)
    mic, apix, pts, size = _mic(rng)
    c = pk.log_candidates(mic, apix, 110.0, 200.0)
    keep = c.score >= 5.0                                      # (white noise peaks: z <= ~5; the default 2 is for real
    mp, found = pk.match(c.xy_a[keep], pts, 20.0)              # micrographs) 20 A: positions right in x (non-square) and y
    assert found.mean() > 0.9 and keep.sum() < 1.3 * len(pts), (found.mean(), keep.sum())
    assert (c.score >= c.default_threshold).sum() >= keep.sum()
    # the picks' own match error, x and y apart: both axes on the micrograph's scale
    j = np.array([np.argmin(np.hypot(*(pts - q).T)) for q in c.xy_a[keep][mp]])
    err = c.xy_a[keep][mp] - pts[j]
    # x on y's pixel size (the non-square bug) moves the median x error to 5.6 - 8 A on these micrographs (seeds 0 - 3,
    # two shapes); right, |median| <= 1.3 A on both axes
    assert np.abs(np.median(err, 0)).max() < 3.0 and np.sqrt((err ** 2).mean(0)).max() < 10.0, err
    # the best scale follows the blob: the larger blobs answer at larger diameters
    small, large = size[j] < 150, size[j] > 150
    assert np.median(c.size_a[keep][mp][large]) > np.median(c.size_a[keep][mp][small])
    # an upper threshold drops the strongest blobs (RELION's upper threshold)
    hi = np.quantile(c.score[keep], 0.5)
    k2 = pk.select(c, c.default_threshold, 99.0, 99.0, upper=hi)
    assert len(k2) and c.score[k2].max() <= hi and len(k2) < keep.sum()


def test_log_noise_scores_below_particles():
    """A fixed threshold in robust sd (as RELION's) picks noise on empty ice; its peaks still score below particles'."""
    rng = np.random.default_rng(1)
    mic, apix, pts, size = _mic(rng)
    c = pk.log_candidates(mic, apix, 110.0, 200.0)
    empty = torch.as_tensor(rng.normal(0, 1.0, mic.shape).astype(np.float32))
    c0 = pk.log_candidates(empty, apix, 110.0, 200.0)
    assert c0.score.max() < np.quantile(np.sort(c.score)[::-1][:len(pts)], 0.1)
    assert c0.default_threshold == pk.LOG_THRESHOLD


def test_log_one_scale():
    rng = np.random.default_rng(2)
    mic, apix, pts, size = _mic(rng, diams=(150.0,), n_each=30)
    c = pk.log_candidates(mic, apix, 150.0, 150.0)
    assert set(np.unique(c.size_a)) == {150.0}
    _, found = pk.match(c.xy_a[c.score >= 5.0], pts, 20.0)
    assert found.mean() > 0.9


def test_pick_job_log(tmp_path):
    """A Pick job with blob_shape log runs through process_movie_pick and rethreshold keeps its upper threshold."""
    import mrcfile
    from celeris import pipeline as pl
    from celeris.project import Project
    rng = np.random.default_rng(3)
    mic, apix, pts, size = _mic(rng)
    path = str(tmp_path / "m.mrc")
    with mrcfile.new(path) as f:
        f.set_data(mic.numpy())
        f.voxel_size = apix
    p = Project(str(tmp_path / "prj"))
    imp = p.import_movies([path], fingerprint="path")
    p.set_status(imp, "finished", dict(movies=1))
    from celeris import preprocess as pp
    mc = p.new_job("MotionCtf", dict(imported=True, kv=300.0, cs_mm=2.7, amp_contrast=0.1, apix=apix, bin=1.0, figures="none",
                                     dose_total=0, ctf="none"), [imp], "mc")
    mid = int(p.movies()["id"].iloc[0])
    p.add_micrographs(mc, [(mid, path, apix, tuple(mic.shape), pp.CTFFit(0.0, 0.0, 0.0, None, 0.0, {}), {})])
    p.set_status(mc, "finished", dict(micrographs=1))
    j = pl.pick_job(p, mc, pl.PickSettings(diameter_a=110.0, diameter_max_a=200.0, blob_shape="log", region_filter=False,
                                           figures="none", max_std=99.0, max_mean=99.0, threshold=5.0))
    pl.run(p, [j], log=lambda *a, **k: None)
    t = p.table(j, "picks").read()
    keep = t["keep"].astype(bool)
    xy = np.stack([t["x_a"], t["y_a"]], 1)
    _, found = pk.match(xy[keep], pts, 20.0)
    assert found.mean() > 0.9 and keep.sum() < 1.3 * len(pts)
    hi = float(np.quantile(t["score"][keep], 0.5))
    p.update_params(j, upper_threshold=hi)
    r = pl.rethreshold(p, p.job(j.id))
    t2 = p.table(r, "picks").read()
    k2 = t2["keep"].astype(bool)
    assert 0 < k2.sum() < keep.sum() and t2["score"][k2].max() <= hi

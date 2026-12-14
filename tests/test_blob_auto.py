# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The automatic blob picker (picking.blob_auto_candidates, pipeline's shape vote) and the region column's limit: synthetic, CPU."""
import numpy as np
import torch

from celeris import picking as pk


def _mic(rng, shape="ring", n=50, size=1024, apix=4.0, d=160.0, noise=1.5):
    yy, xx = np.mgrid[:size, :size]
    r = d / 2 / apix
    img, pts = np.zeros((size, size), np.float32), []
    while len(pts) < n:
        c = rng.uniform(2 * r, size - 2 * r, 2)
        if all(np.hypot(*(c - q)) > 2.3 * r for q in pts):
            pts.append(c)
    for x, y in pts:
        rho = np.hypot(xx - x, yy - y)
        img += np.exp(-((rho - 0.75 * r) / (0.2 * r)) ** 2) if shape == "ring" else np.exp(-(rho / (0.5 * r)) ** 4)
    return torch.as_tensor(-img + rng.normal(0, noise, img.shape).astype(np.float32)), apix, np.array(pts) * apix, d


def test_fdr_threshold():
    real, null = np.r_[np.linspace(5, 9, 40), np.linspace(1, 3, 100)], np.linspace(1, 3, 100)
    th, n = pk.fdr_threshold(real, null, 0.1)
    assert 2.5 < th <= 5 and 40 <= n <= 45     # a tenth of false peaks allowed
    assert pk.fdr_threshold(np.array([1.0, 2.0]), np.array([5.0, 6.0]), 0.1) == (float("inf"), 0)


def test_blob_auto_finds_rings_and_nothing_in_noise():
    rng = np.random.default_rng(0)
    mic, apix, pts, d = _mic(rng)
    c = pk.blob_auto_candidates(mic, apix, d)
    keep = c.score >= c.default_threshold
    _, found = pk.match(c.xy_a[keep], pts, 0.25 * d)
    # (BLOB_KEEP x the peaks above where the real ones outnumber the null's: ~2 x the particles here)
    assert found.mean() > 0.8 and keep.sum() <= (pk.BLOB_KEEP + 0.5) * len(pts), (found.mean(), keep.sum())
    empty = torch.as_tensor(rng.normal(0, 1.5, mic.shape).astype(np.float32))
    c0 = pk.blob_auto_candidates(empty, apix, d)
    # noise only: no shape's peaks stand significantly above the copies' (the micrographs with particles: 6.6 - 7.0
    # for the two shapes that find them), and few pass. A micrograph alone takes the shape with the largest chance
    # excess (here ring 0.75: 19 picks; the disk the count rule fell back to: 8) - in a job the sums of the first
    # micrographs choose, and they are the ones with particles
    assert max(c0.shape_counts.values()) < pk.BLOB_EXCESS_Z < max(c.shape_counts.values())
    assert (c0.score >= c0.default_threshold).sum() < 0.5 * len(pts)


def test_excess_threshold():
    """The real peaks outnumber the null's by ~60 (the particles): keep x 60; nothing when the excess is never 3 sigma
    (empty). As on a micrograph, particles take the place of noise peaks (as many peaks in both)."""
    rng = np.random.default_rng(3)
    null = rng.normal(2, 1, 400)
    real = np.r_[rng.normal(2, 1, 340), rng.normal(7, 0.5, 60)]
    th = pk.excess_threshold(real, null, keep=1.0)
    assert 3.5 < th < 6.5 and 50 <= (real >= th).sum() <= 80, (th, (real >= th).sum())
    assert 100 <= (real >= pk.excess_threshold(real, null, keep=2.0)).sum() <= 160
    assert pk.excess_threshold(rng.normal(2, 1, 400), null) == float("inf")
    assert pk.excess_threshold(real, null, keep=0) == float("inf")


def test_one_shape_given():
    rng = np.random.default_rng(1)
    mic, apix, pts, d = _mic(rng, "disk")
    c = pk.blob_auto_candidates(mic, apix, d, shapes={"disk 0.8": pk.BLOB_SHAPES["disk 0.8"]})
    assert c.shape == "disk 0.8"


def test_rethreshold_label_and_region_limit(tmp_path):
    """A re-threshold of a learned pick says so in its name (it must not read as blob...); the limit reaches keep."""
    from celeris import pipeline as pl
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    (tmp_path / "a.mrc").write_bytes(b"x")
    imp = p.import_movies([str(tmp_path / "a.mrc")], fingerprint="path")
    mc = p.new_job("MotionCtf", {}, [imp], "mc")
    mid = int(p.movies()["id"].iloc[0])
    j = p.new_job("DeepPick", dict(micrographs=mc.id, diameter_a=100.0, region_filter=False), [mc], "from1")
    n = 10
    p.add_picks(j, mid, dict(xy_a=np.arange(2.0 * n).reshape(n, 2), score=np.linspace(0, 0.9, n), local_std=np.ones(n), local_mean=np.zeros(n),
                           inside=np.ones(n), region=np.linspace(0, 1, n)), np.ones(n, bool), 0.5)
    p.table(j, "picks").close()
    p.set_status(j, "finished", {})
    a = pl.rethreshold(p, j, 0.0)
    assert "learned" in a.label and "blob" not in a.label
    assert int(p.pick_table(a)["n_kept"].sum()) == n                     # the column does not limit by itself
    b = pl.rethreshold(p, j, 0.0, min_ice=0.5)
    assert int(p.pick_table(b)["n_kept"].sum()) == 5 and "ice0.5" in b.label
    assert p.job(b.id).params["region_filter"] is True


def test_noise_copies_warn_and_never_change_the_picks(tmp_path):
    """picking.BLOB_NOISE_COPIES: a micrograph with particles has candidates above every copy's highest peak, noise alone
    (mostly) none - a warning: the threshold and the candidates are those of noise_copies=0. pipeline.noise_picks_warning
    reads the Pick job's per-micrograph lines (the last one per micrograph)."""
    import json
    from celeris import pipeline as pl
    rng = np.random.default_rng(0)
    mic, apix, pts, d = _mic(rng)
    c, c0 = pk.blob_auto_candidates(mic, apix, d), pk.blob_auto_candidates(mic, apix, d, noise_copies=0)
    assert c0.null is None and len(c.null["tops"]) == pk.BLOB_NOISE_COPIES
    assert c.null["above"] >= 0.5 * len(pts), c.null
    assert c.default_threshold == c0.default_threshold and np.array_equal(c.score, c0.score)
    flagged = sum(pk.blob_auto_candidates(torch.as_tensor(rng.normal(0, 1.5, (512, 512)).astype(np.float32)), apix, d)
                  .null["above"] == 0 for _ in range(5))
    assert flagged >= 3, flagged                         # chance 1 - 1 / (copies + 1) = 0.8 each

    class J:
        def find(self, name):
            p = tmp_path / name
            return str(p) if p.exists() else None
    assert pl.noise_picks_warning(J()) == (0, "")
    with open(tmp_path / pl.NOISE_PICKS, "w", encoding="utf-8") as fh:
        for st, a in (("a", 0), ("b", 5), ("c", 0), ("c", 2)):      # c picked again: its last line counts
            fh.write(json.dumps(dict(stem=st, above=a, tops=[1.0] * 4, kept=10)) + "\n")
    n, warn = pl.noise_picks_warning(J())
    assert n == 1 and "1 of 3 micrographs" in warn and "(e.g. a)" in warn


def test_pooled_null_counts_per_copy():
    """picking.BLOB_NULL_COPIES: the copies' peaks pooled count per copy - K copies of the same null give one copy's
    thresholds (fdr_threshold, excess_threshold)."""
    rng = np.random.default_rng(3)
    null = rng.normal(2, 1, 400)
    real = np.r_[rng.normal(2, 1, 340), rng.normal(7, 0.5, 60)]
    for k in (2, 4, 8):
        pooled = np.tile(null, k)
        assert pk.fdr_threshold(real, pooled, 0.25, k) == pk.fdr_threshold(real, null, 0.25)
        assert pk.excess_threshold(real, pooled, copies=k) == pk.excess_threshold(real, null)
    # one copy's count read as K copies' would allow K x the false peaks: a lower threshold
    assert pk.fdr_threshold(real, null, 0.25, 4)[0] <= pk.fdr_threshold(real, null, 0.25)[0]


def test_pooled_copies_steady_the_threshold():
    """The automatic threshold over 8 seeds of the noise draw: pooling BLOB_NULL_COPIES copies spreads it less than one
    copy, the micrograph's own seed gives its own draws (and the same ones again), and pipeline.noise_seed is a
    stable per-micrograph seed."""
    from celeris import pipeline as pl
    rng = np.random.default_rng(5)
    mic, apix, pts, d = _mic(rng, "disk", size=768)
    one = {"disk 0.8": pk.BLOB_SHAPES["disk 0.8"]}
    th = {K: np.array([pk.blob_auto_candidates(mic, apix, d, shapes=one, null_copies=K, noise_copies=0,
                                               seed=1000 * s).default_threshold for s in range(8)])
          for K in (1, pk.BLOB_NULL_COPIES)}
    assert pk.BLOB_NULL_COPIES > 1 and th[pk.BLOB_NULL_COPIES].std() < th[1].std(), th
    c = pk.blob_auto_candidates(mic, apix, d, shapes=one, noise_copies=0)
    assert c.null_copies == pk.BLOB_NULL_COPIES and len(c.null_raw) == len(c.null_score)
    a, b = (pk.blob_auto_candidates(mic, apix, d, shapes=one, noise_copies=0, seed=s) for s in (7, 7))
    assert np.array_equal(a.null_score, b.null_score) and a.default_threshold == b.default_threshold
    assert not np.array_equal(a.null_score, c.null_score)
    assert pl.noise_seed("mic_0001") == pl.noise_seed("mic_0001") != pl.noise_seed("mic_0002")
    assert 0 <= pl.noise_seed("mic_0001") < 2 ** 32

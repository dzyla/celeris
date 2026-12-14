# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's region mask (StructorSettings mask / mask_margin_a; structor.Region): the detector runs on the map as it
is, C-alpha (and P) candidates outside the mask grown by the margin are dropped before tracing, and detector tiles whose
central part lies outside the mask grown further are not run. On the CPU with the tiny weight file of
tests/test_structor.py and small synthetic maps:

  - no mask: the detector's candidates as before (the same arrays);
  - a mask removes the candidates outside it (counted in the stats and the job's summary);
  - skipping tiles leaves every candidate inside the mask as it is without the skip;
  - a build in the map's mirror image uses the mirrored mask (also in the hand search's second pass);
  - a mask on another grid is resampled onto the map's; a mask that cannot be put there is refused.

    CELERIS_DEVICE=cpu pytest -q tests/test_structor_mask.py
"""
import numpy as np
import pytest
import torch

from celeris import structor as so
from celeris import structor_nets as sn
from celeris.maputil import read_mrc, write_mrc
from celeris.voltools import flip_hand

from test_modelrefine import SILENT
from test_structor import _run, _seq, _weights_env, candidates_of, session, wfile, _truth  # noqa: F401 (fixtures)

torch.set_num_threads(2)


def _sphere(n, centre, r, apix=1.0):
    z, y, x = np.mgrid[:n, :n, :n].astype(np.float32) * apix
    c = np.asarray(centre, np.float32)                     # x, y, z A
    return (((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) <= r * r).astype(np.float32)


def _noise_map(n=64, seed=1):
    from scipy.ndimage import gaussian_filter
    g = np.random.default_rng(seed)
    return gaussian_filter(g.normal(size=(n, n, n)).astype(np.float32), 1.5)


@pytest.fixture
def small_tiles(monkeypatch):
    """Detector tiles of 32 voxels (halo 8: a 16-voxel step), so a 64^3 map has 64 tiles."""
    monkeypatch.setattr(sn, "TILE", 32)


def _same(a, b):
    assert len(a["ca"]) == len(b["ca"])
    o, p = np.lexsort(a["ca"].T), np.lexsort(b["ca"].T)
    for k in ("ca", "n", "c", "nxt", "prv", "score", "aa_prob"):
        assert np.array_equal(np.asarray(a[k])[o], np.asarray(b[k])[p]), k


# ------------------------------------------------------------------------------------------------- the region
def test_region_is_the_mask_grown_by_the_margin():
    m = _sphere(40, (20, 20, 20), 6.0)
    R = so.Region(m, 1.0, margin_a=3.0)
    pts = np.array([[20 + 8.6, 20, 20], [20 + 9.6, 20, 20], [20, 20, 20], [20, 20 + 30, 20], [-5, 20, 20]])
    assert R.inside(pts).tolist() == [True, False, True, False, False]
    assert R.share > 0 and R.grown_share > R.share
    with pytest.raises(ValueError, match="no voxel"):
        so.Region(np.zeros((8, 8, 8), np.float32), 1.0)


# ------------------------------------------------------------------------------------------------- the detector
def test_no_mask_gives_the_candidates_as_before(wfile, small_tiles):
    W = so.load_weights(wfile, "cpu", log=SILENT)
    v = _noise_map()
    info = {}
    c = so.detect(v, 1.0, W, "cpu", log=SILENT, info=info)
    vv, sp = sn.prepare(v, (1.0, 1.0, 1.0), "cpu")                   # what detect did before the mask existed
    c0 = sn.candidates(vv, sp, W.detector, W.settings["thr"], "cpu", W.settings["halo"])
    assert len(c0["ca"]) > 50
    for k in c0:
        assert np.array_equal(c[k], c0[k]), k
    assert info.get("masked_out", 0) == 0 and info.get("tiles_skipped", 0) == 0


def test_mask_removes_the_candidates_outside_it(wfile):
    m = _truth()
    c = candidates_of(m, stray=True)                    # the fragment + 2 stray candidates 12 A beyond its far corner
    n = len(c["ca"]) - 2
    W = so.load_weights(wfile, "cpu", log=SILENT)
    box = int(np.ceil(c["ca"].max() + 10))
    mask = np.zeros((box,) * 3, np.float32)
    for p in c["ca"][:n]:                               # a mask around the fragment's C-alphas only
        mask = np.maximum(mask, _sphere(box, p, 2.0))
    R = so.Region(mask, 1.0, margin_a=3.0)
    r0 = so.trace_map(None, 1.0, None, W, "cpu", candidates=c, log=SILENT)
    r1 = so.trace_map(None, 1.0, None, W, "cpu", candidates=c, log=SILENT, region=R)
    assert r0["stats"]["fragments_pruned"] == 1 and r0["stats"]["mask"] is None
    assert r1["stats"]["mask"]["masked_out"] == 2 and r1["stats"]["candidates"] == n
    assert r1["stats"]["fragments_pruned"] == 0 and r1["stats"]["residues"] == r0["stats"]["residues"]


def test_tile_skip_leaves_the_candidates_inside_the_mask(wfile, small_tiles):
    W = so.load_weights(wfile, "cpu", log=SILENT)
    v = _noise_map()
    R = so.Region(_sphere(64, (14, 16, 18), 7.0), 1.0, margin_a=3.0)
    full = so.detect(v, 1.0, W, "cpu", log=SILENT)
    k = R.inside(full["ca"])
    inside = {q: x[k] for q, x in full.items()}
    info = {}
    got = so.detect(v, 1.0, W, "cpu", log=SILENT, region=R, info=info)
    assert info["tiles_skipped"] > 0 and info["tiles"] == 64
    assert info["masked_out"] >= 0 and len(inside["ca"]) > 5
    _same(got, inside)


# ------------------------------------------------------------------------------------------------- nucleic acid
def test_p_candidates_outside_the_mask_are_dropped():
    from celeris import structor_nucleic as sna
    pp = np.zeros((32, 32, 32), np.float32)
    for z, y, x in ((5, 5, 5), (5, 5, 25), (25, 25, 25)):
        pp[z, y, x] = 0.9
    v = np.zeros_like(pp)
    na = sna.build_na(v, np.array([1.0, 1.0, 1.0]), pp, "cpu", log=SILENT, keep=lambda p: p[:, 0] < 15)
    assert na["stats"]["p_peaks"] == 1 and na["stats"]["p_masked_out"] == 2


# ------------------------------------------------------------------------------------------------- the hand
def test_hand_search_mirrors_the_mask(monkeypatch, wfile):
    from test_structor import _helix_candidates
    W = so.load_weights(wfile, "cpu")
    v = np.zeros((16, 16, 16), np.float32)
    seen = []

    def detect(vol, *a, region=None, **k):
        seen.append(region)
        return _helix_candidates(n=8)
    monkeypatch.setattr(so, "detect", detect)
    monkeypatch.setattr(so, "HAND_MIN", 100)                        # too few helices: the mirror image searched too
    m = np.zeros((16, 16, 16), np.float32)
    m[2:6, 3:9, 4:7] = 1.0
    R = so.Region(m, 1.0, margin_a=1.0)
    so.choose_hand(v, 1.0, W, "cpu", log=SILENT, region=R)
    assert len(seen) == 2 and seen[0] is R
    assert np.array_equal(seen[1].core, np.asarray(flip_hand(R.core))) and not np.array_equal(seen[1].core, R.core)


# ------------------------------------------------------------------------------------------------- grids
def test_mask_on_another_grid_is_resampled(tmp_path):
    n, apix = 48, 1.0
    m = _sphere(n, (24, 24, 24), 8.0, apix)
    write_mrc(str(tmp_path / "same.mrc"), m, apix)
    coarse = _sphere(32, (32, 32, 32), 8.0, 2.0)                   # 2 A / px, a 64 A box: centre voxel 16 on 24
    write_mrc(str(tmp_path / "coarse.mrc"), coarse, 2.0)
    a = so.mask_on_grid(None, str(tmp_path / "same.mrc"), n, apix)
    b = so.mask_on_grid(None, str(tmp_path / "coarse.mrc"), n, apix)
    A, B = a >= 0.5, b >= 0.5
    assert (A & B).sum() / (A | B).sum() > 0.9                       # the same sphere on the map's grid
    write_mrc(str(tmp_path / "flat.mrc"), np.ones((1, 48, 48), np.float32), apix)
    with pytest.raises(ValueError, match="3D"):
        so.mask_on_grid(None, str(tmp_path / "flat.mrc"), n, apix)
    write_mrc(str(tmp_path / "empty.mrc"), np.zeros((n, n, n), np.float32), apix)
    with pytest.raises(ValueError, match="no voxel"):
        so.mask_on_grid(None, str(tmp_path / "empty.mrc"), n, apix)
    far = _sphere(128, (90, 64, 64), 8.0, apix)          # 26 A off the centre of a 128 A box: a third in the 48 A one
    write_mrc(str(tmp_path / "far.mrc"), far, apix)
    with pytest.raises(ValueError, match="outside the map"):
        so.mask_on_grid(None, str(tmp_path / "far.mrc"), n, apix)


# ------------------------------------------------------------------------------------------------- the job
def _mask_file(session, tmp_path, keep_fraction=0.5):
    """A mask over the first part of the fragment's C-alphas (the map's grid), written as an .mrc."""
    from celeris.voltools import job_maps
    p, j = session["p"], session["j"]
    jm = job_maps(p, j.params["map"], 0)
    n, apix = jm["map"].shape[0], float(jm["apix"])
    y = session["model"]
    ca = np.asarray(y.xyz)[np.char.strip(y.name.astype(str)) == "CA"]
    k = max(3, int(len(ca) * keep_fraction))
    m = np.zeros((n, n, n), np.float32)
    for q in ca[:k]:
        m = np.maximum(m, _sphere(n, q, 2.0, apix))
    f = str(tmp_path / "part.mrc")
    write_mrc(f, m, apix)
    return f, m, apix


def test_job_with_a_mask(session, tmp_path):
    from celeris import jobs
    p = session["p"]
    f, m, apix = _mask_file(session, tmp_path)
    nj = _run(p, jobs.new_job(p, "Structor", {"map": session["j"].params["map"]},
                              dict(weights=session["w"], iters=3, side_chains=False, refine=False, validate=False,
                                   mask=f, mask_margin_a=2.0)))
    S = p.summary_of(nj)
    n = len(_seq(session["model"]))
    assert S["mask"]["masked_out"] > 0 and S["candidates_masked_out"] == S["mask"]["masked_out"]
    assert 0 < S["residues_built"] < n
    n0 = _run(p, jobs.new_job(p, "Structor", {"map": session["j"].params["map"]},
                              dict(weights=session["w"], iters=3, side_chains=False, refine=False, validate=False)))
    S0 = p.summary_of(n0)
    assert S0["residues_built"] == n and "mask" not in S0 and S0.get("candidates_masked_out") is None
    with pytest.raises(ValueError, match="9999"):
        jobs.new_job(p, "Structor", {"map": session["j"].params["map"]}, dict(mask="9999"))
    with pytest.raises(ValueError, match="mask"):          # a job that holds no mask (the map job: an ImportMap without one)
        jobs.new_job(p, "Structor", {"map": session["j"].params["map"]}, dict(mask=str(session["j"].params["map"])))
    with pytest.raises(ValueError, match="mask"):
        jobs.new_job(p, "Structor", {"map": session["j"].params["map"]}, dict(mask=str(tmp_path / "nope.mrc")))
    with pytest.raises(ValueError, match="mask_margin_a"):
        jobs.new_job(p, "Structor", {"map": session["j"].params["map"]}, dict(mask=f, mask_margin_a=-1.0))


def test_job_in_the_mirror_image_mirrors_the_mask(session, tmp_path, monkeypatch):
    from celeris import jobs
    p = session["p"]
    f, m, apix = _mask_file(session, tmp_path)
    seen = {}
    real = so.build

    def spy(*a, region=None, **k):
        seen["region"] = region
        return real(*a, region=region, **k)
    monkeypatch.setattr(so, "build", spy)
    _run(p, jobs.new_job(p, "Structor", {"map": session["j"].params["map"]},
                         dict(weights=session["w"], iters=3, side_chains=False, refine=False, validate=False,
                              mask=f, mask_margin_a=2.0, hand="mirrored")))
    R = so.Region(read_mrc(f)[0], apix, margin_a=2.0)
    assert np.array_equal(seen["region"].core, np.asarray(flip_hand(R.core)))
    _run(p, jobs.new_job(p, "Structor", {"map": session["j"].params["map"]},
                         dict(weights=session["w"], iters=3, side_chains=False, refine=False, validate=False,
                              mask=f, mask_margin_a=2.0, hand="given")))
    assert np.array_equal(seen["region"].core, R.core)


def test_registered():
    from celeris import uimeta
    f = uimeta.TYPES["Structor"]["fields"]
    assert "mask" in f and "mask_margin_a" in f
    s = so.StructorSettings()
    assert s.mask == "" and s.mask_margin_a == so.MASK_MARGIN_A

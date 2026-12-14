# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Junk masking outside picking (MotionCtf / Extract junk_mask; regions.py, preprocess.tile_keep, picking.extract ice=):
the region map MotionCtf keeps stands in for the map Pick / Extract would compute (from_compact), the CTF fit leaves the
spectrum tiles that are mostly not ice out (and falls back to every tile when too few are ice), Extract's per-particle
columns junk_box / junk_dist_a read the map, and its ice-only background statistics ignore a bright film in the ring.
End to end: a MotionCtf -> Pick -> Extract chain on synthetic movies stores the maps, reuses them and writes the columns;
a job made before the setting runs as it did. Seconds on the CPU (CELERIS_DEVICE=cpu) or a GPU.

    CELERIS_DEVICE=cpu pytest -q tests/test_junk_mask.py
"""
import os

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import picking as pk
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris import regions as rg
from celeris.engine import Optics

from test_regions import synthetic


def _map(h=64, w=96, junk_cols=0):
    """A P(ice) map: 1 everywhere but the first junk_cols columns (0)."""
    m = torch.ones(h, w)
    m[:, :junk_cols] = 0
    return m


def test_tile_keep_and_power_spectrum():
    dev = gpu.default()
    rng = np.random.default_rng(0)
    mic = torch.as_tensor(rng.standard_normal((1024, 1536)).astype(np.float32), device=dev)
    ps = pp.power_spectrum(mic, 1.0, 256)
    keep, share = pp.tile_keep(_map().to(dev), mic.shape, 256)
    assert share == 1.0 and bool(keep.all())
    assert torch.allclose(pp.power_spectrum(mic, 1.0, 256, keep), ps)            # every tile kept: the same spectrum
    # the left third not ice: tiles there dropped (rows x cols = 7 x 11 half-overlapping tiles)
    keep, share = pp.tile_keep(_map(junk_cols=32).to(dev), mic.shape, 256)
    k = keep.view(7, 11).cpu().numpy()
    assert not k[:, :3].any() and k[:, 5:].all() and 0.5 < share < 0.75, (k, share)
    sub = pp.power_spectrum(mic[:, 512:], 1.0, 256)                              # the kept tiles' own spectrum
    got = pp.power_spectrum(mic, 1.0, 256, keep)
    assert torch.isfinite(got).all() and float((got - sub).abs().mean() / sub.mean()) < 0.1
    # nearly all junk: too few ice tiles, every tile used (None) as without a map
    assert pp.tile_keep(_map(junk_cols=90).to(dev), mic.shape, 256) == (None, None)
    assert pp.tile_keep(None, mic.shape, 256) == (None, None)


def _ctf_micrograph(n=1024, apix=1.5, df=15000.0, seed=0, junk=False):
    """Thon rings (white noise through a CTF) at defocus df; junk: the left 40 % replaced by a bright, ringless film with
    a sharp step (carbon-like edge) - what a fit should not need."""
    rng = np.random.default_rng(seed)
    o = Optics(300.0, 2.7, 0.1)
    from celeris.engine import ctf_2d, freqs
    fy, fx = freqs(n, "cpu")
    p = torch.zeros(1, 6)
    p[0, 0], p[0, 1], p[0, 5] = df, df, 1.0
    c = ctf_2d(p, o, fy, fx, n * apix, bfactor=False)[0]
    k = torch.sqrt((fy[:, None] / (n * apix)) ** 2 + (fx[None, :] / (n * apix)) ** 2)
    env = torch.exp(-80 * k ** 2)
    noise = torch.fft.rfft2(torch.as_tensor(rng.standard_normal((n, n)).astype(np.float32)))
    img = torch.fft.irfft2(noise * c * env, s=(n, n)).numpy() + 0.3 * rng.standard_normal((n, n)).astype(np.float32)
    img = 100 + 5 * img / img.std()
    if junk:
        img[:, : int(0.4 * n)] = 140 + 2 * rng.standard_normal((n, int(0.4 * n))).astype(np.float32)
    return torch.as_tensor(img.astype(np.float32), device=gpu.default()), o


def test_estimate_ctf_with_an_ice_map():
    mic, o = _ctf_micrograph(junk=True)
    a = pp.estimate_ctf(mic, 1.5, o, df_range=(5000, 30000), tile=256)
    assert a.ice_share is None
    ice = torch.ones(32, 32, device=mic.device)
    ice[:, :13] = 0                                    # the film's columns (40 % of 32)
    b = pp.estimate_ctf(mic, 1.5, o, df_range=(5000, 30000), tile=256, ice=ice)
    assert b.ice_share is not None and 0.4 < b.ice_share < 0.7
    assert abs(0.5 * (b.defocus_u + b.defocus_v) - 15000) < 300, (b.defocus_u, b.defocus_v)
    pz = pp.patch_defocus(mic, 1.5, o, b, grid=2, tile=256, ice=ice)
    assert len(pz["offsets_a"]) >= 1 and all(c[0] > -0.1 * 1024 * 1.5 for c in pz["centres_a"])   # the film's regions out
    full = torch.ones_like(ice)                        # an all-ice map: the same fit as without one
    c = pp.estimate_ctf(mic, 1.5, o, df_range=(5000, 30000), tile=256, ice=full)
    assert c.ice_share == 1.0 and (c.defocus_u, c.defocus_v) == (a.defocus_u, a.defocus_v)
    assert pp.exposure(mic, 1.5, ice) > pp.exposure(mic, 1.5) * 0.7          # ice-only mean: the darker side
    assert pp.exposure(mic, 1.5, ice) < pp.exposure(mic, 1.5)


def test_compact_stands_in_for_the_map():
    dev = gpu.default()
    mic, pos, blobs = synthetic()
    rm = rg.region_map(torch.as_tensor(mic, device=dev), 1.5)
    c = rm.compact(full=True, dark=True)
    assert c["prob"].dtype == np.uint8 and c["prob"].shape[0] == len(rg.CLASSES) and bool(c["dark"])
    back = rg.from_compact(c, dev)
    a = rm.ice_margin(pos, 70.0)
    b = back.ice_margin(pos, 70.0)
    assert np.abs(a - b).max() <= 1.5 / 255, np.abs(a - b).max()          # uint8 rounding only
    assert np.array_equal(back.classes(), rm.classes()) or (back.classes() != rm.classes()).mean() < 0.002
    with pytest.raises(KeyError):
        rg.from_compact(rm.compact(), dev)            # an older Pick job's compact map: no probabilities kept
    # junk columns: a contamination blob's centre is junk at distance 0; the flat film (not junk: JUNK_CLASSES) far
    # from the rim keeps its boxes clear and its distances large; at the rim the box is half junk
    film = np.array([[x * 1.5, y * 1.5] for x in (150, 300, 450) for y in (400, 1000, 1600)])
    rim = np.array([[0.45 * 2048 * 1.5, y * 1.5] for y in (600, 1200)])
    jc = rm.junk_columns(np.vstack([blobs[:1], film, rim]), 200.0)
    assert jc["junk_dist_a"][0] == 0 and jc["junk_box"][0] > 0.5
    assert (jc["junk_dist_a"][1:10] > 300).all() and (jc["junk_box"][1:10] < 0.05).all(), jc
    assert (jc["junk_dist_a"][10:] == 0).all() and (jc["junk_box"][10:] > 0.3).all(), jc
    e = rm.junk_columns(np.zeros((0, 2)), 200.0)
    assert e["junk_box"].shape == (0,) and e["junk_dist_a"].dtype == np.float32


def test_extract_background_from_ice():
    dev = gpu.default()
    rng = np.random.default_rng(1)
    n, apix = 512, 2.0
    img = rng.standard_normal((n, n)).astype(np.float32)
    img[:, : n // 2] += 3.0                            # a bright film on the left half
    mic = torch.as_tensor(img, device=dev)
    xy = np.array([[n // 2 * apix + 20.0, 256 * apix]])     # a particle 20 A right of the film's edge
    plain = pk.extract(mic, apix, xy, 64, dark=False, diameter_a=60.0)
    ice = torch.ones(32, 32, device=dev)
    ice[:, :16] = 0
    shape_a = (n * apix, n * apix)
    with_ice = pk.extract(mic, apix, xy, 64, dark=False, diameter_a=60.0, ice=(ice, shape_a))
    right = with_ice[0][:, 40:]                        # the ice side of the box: mean ~0, sd ~1 on its own statistics
    assert abs(float(right.mean())) < 0.2 and 0.8 < float(right.std()) < 1.2, (right.mean(), right.std())
    assert float(plain[0][:, 40:].mean()) < -0.5       # the plain one: the film pulled the ice side below 0
    all_ice = pk.extract(mic, apix, xy, 64, dark=False, diameter_a=60.0, ice=(torch.ones_like(ice), shape_a))
    assert np.allclose(all_ice, plain, atol=1e-4)      # an all-ice map: the plain normalisation


# ---------------------------------------------------------------------------------------------------- end to end
def _movies(root, n=2, size=384, apix=2.0, diam=100.0, seed=0):
    tifffile = pytest.importorskip("tifffile")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    out = []
    for k in range(n):
        base = np.full((size, size), 6.0)
        for x, y in rng.uniform(diam / apix, size - diam / apix, (10, 2)):
            base -= 3.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (diam / apix / 4) ** 2))
        fr = np.stack([rng.poisson(base.clip(0.1)) for _ in range(3)]).astype(np.uint8)
        f = os.path.join(root, "raw", f"mov{k}.tif")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tifffile.imwrite(f, fr, photometric="minisblack")
        out.append(f)
    return out


def _chain(root, paths, mc_extra=None, ex_extra=None, drop=()):
    from celeris.project import Project
    prj = Project(str(root))
    imp = prj.import_movies(paths)
    ms = pl.MotionSettings(apix=2.0, dose_total=40, patches=0, figures="none", ctf="none", **(mc_extra or {}))
    mc = pl.motion_job(prj, imp, ms)
    pkj = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=100.0, figures="none", blob_shape="disk"))
    ex = pl.extract_job(prj, pkj, pl.ExtractSettings(particle_a=130.0, box_px=48, **(ex_extra or {})))
    for j in (mc, ex):                                 # a job made before the setting: none (read as "off")
        if j.type in drop:
            prj.update_params(j, junk_mask=None)
    return prj, [mc, pkj, ex]


def test_chain_stores_and_reuses_the_map(tmp_path, monkeypatch):
    prj, jobs = _chain(tmp_path, _movies(tmp_path), ex_extra=dict(junk_mask="on"))
    made = []
    orig = rg.region_map
    monkeypatch.setattr(rg, "region_map", lambda *a, **k: made.append(1) or orig(*a, **k))
    pl.run(prj, jobs, log=lambda *a: None)
    mc, pkj, ex = (prj.job(j.id) for j in jobs)
    assert pl.junk_mode(mc.params) == "map" and pl.extract_junk_mode(prj, ex) == "on"
    assert len(made) == 2                              # once per micrograph, in MotionCtf: Pick and Extract reused it
    mv = prj.movies().iloc[0]
    f = os.path.join(mc.data_path, "Regions", mv["subdir"] or "", mv["stem"] + ".npz")
    c = rg.load_compact(f)
    assert "prob" in c and bool(c["dark"])
    mi = prj.micrographs(mc)
    import json
    meta = json.loads(mi["meta"].iloc[0])
    assert 0 <= meta["ice_share"] <= 1 and "ctf_ice_share" not in meta      # map only: the CTF is not masked
    parts = prj.particles(ex)
    assert {"junk_box", "junk_dist_a"} <= set(parts.columns) and len(parts) > 0
    if rg.from_compact(c, "cpu").trusted():
        assert parts["junk_box"].between(0, 1).all() and (parts["junk_dist_a"] <= rg.JUNK_DIST_CAP_A).all()
    else:                                              # (a map calling nearly all of the micrograph junk is not
        assert parts["junk_box"].isna().all() and parts["junk_dist_a"].isna().all()    # believed: no values)
    from celeris.filtersel import Values
    v = Values(prj, ex)
    assert len(v["junk_box"]) == len(parts)
    from celeris.regionview import compact_of
    assert "cls" in compact_of(prj, pkj, mv["stem"])   # the Pick page's overlay: the map Pick or MotionCtf kept


def test_old_jobs_run_as_before(tmp_path):
    prj, jobs = _chain(tmp_path, _movies(tmp_path, n=1), drop=("MotionCtf", "Extract"))
    pl.run(prj, jobs, log=lambda *a: None)
    mc, pkj, ex = (prj.job(j.id) for j in jobs)
    assert pl.junk_mode(mc.params) == "off" and pl.extract_junk_mode(prj, ex) == "off"
    assert not os.path.isdir(os.path.join(mc.data_path, "Regions"))
    parts = prj.particles(ex)
    assert "junk_box" not in parts.columns
    stain = dict(junk_mask="auto", stain=True)
    assert pl.junk_mode(stain) == "off" and pl.junk_mode(dict(junk_mask="on")) == "on"
    with pytest.raises(ValueError):
        pl.junk_mode(dict(junk_mask="sometimes"))


def test_values_read_a_flagged_micrograph(tmp_path):
    """filtersel.Values (Live gate, ParticleSets rules, dashboard histograms) on particles whose micrograph has an
    untrusted CTF fit: Stats ctf_failed holds the reason in words, read as 1 (0 for the others), not float()'d."""
    import json
    import sqlite3
    from celeris.filtersel import Values, histograms, values
    prj, jobs = _chain(tmp_path, _movies(tmp_path))
    pl.run(prj, jobs, log=lambda *a: None)
    mc, pkj, ex = (prj.job(j.id) for j in jobs)
    mi = prj.micrographs(mc)
    flagged = int(mi["movie_id"].iloc[0])
    meta = json.loads(mi["meta"].iloc[0])
    meta.update(ctf_failed="no Thon ring window of the fit (23653 A) holds against decoy defoci", ctf_failed_code="no_window")
    with sqlite3.connect(os.path.join(prj.root, "project.db")) as con:
        con.execute("update micrographs set meta=? where job_id=? and movie_id=?", (json.dumps(meta), mc.id, flagged))
    parts = prj.particles(ex)
    v = Values(prj, ex)
    f = np.asarray(v["ctf_failed"], float)
    on = parts["movie_id"].to_numpy(int) == flagged
    assert on.any() and (~on).any()
    assert (f[on] == 1.0).all() and (f[~on] == 0.0).all()
    assert histograms(values(prj, ex))                 # the dashboard's histograms of every column

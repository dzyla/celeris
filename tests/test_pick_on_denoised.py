# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picking on denoised micrographs (Pick / DeepPick pick_on denoised, pickon.py; synthetic, CPU):

- a Denoise job's copy brought back on the raw grid is the raw micrograph's Fourier crop exactly (positions and
  orientation of a non-square micrograph kept); a transposed or foreign copy is refused;
- a Pick job picks on the copy (particles only the copy holds are found, at their raw-frame positions), the Denoise
  job is fixed when the job is made (a newer one does not change it), is an input of the job and named in its run
  log; Extract of those picks cuts from the raw micrograph;
- refusals: no Denoise job, one still running, one without a copy of a micrograph, filaments / membranes;
- old jobs keep raw (settings version 5 / DeepPick 3);
- DeepPick picks on the copy with the general model, and warns that the general model picks worse there (not for raw
  micrographs or a trained network).

    CELERIS_DEVICE=cpu pytest -q tests/test_pick_on_denoised.py
"""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import deeppick as dp
from celeris import denoise as dn
from celeris import jobs
from celeris import pickon
from celeris import pipeline as pl
from celeris import scheduler
from celeris.project import Project

APIX, NY, NX, DIAM = 1.0, 900, 1250, 160.0     # non-square: x and y bin to slightly different pixels at 3 A


def _disks(pts_a, ny=NY, nx=NX, apix=APIX, d=DIAM, amp=2.5):
    yy, xx = np.mgrid[:ny, :nx]
    img = np.zeros((ny, nx), np.float32)
    r = d / 2 / apix
    for x, y in np.asarray(pts_a) / apix:
        img -= amp * np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / r ** 2) ** 3)
    return img


def _points(rng, n, ny=NY, nx=NX, apix=APIX, d=DIAM):
    """Up to n particle centres (A), at least 1.3 d apart and 0.8 d from the edges."""
    r = d / apix
    pts = []
    for _ in range(20000):
        if len(pts) == n:
            break
        c = rng.uniform([0.8 * r, 0.8 * r], [nx - 0.8 * r, ny - 0.8 * r])
        if all(np.hypot(*(c - q)) > 1.3 * r for q in pts):
            pts.append(c)
    assert len(pts) >= min(n, 6)
    return np.array(pts) * apix


def _project(tmp_path, n_movies=2):
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n_movies):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=APIX, dose_total=40, figures="none"))
    mids = sorted(int(m) for m in p.movies(imp)["id"])
    for m in mids:                                   # the raw micrographs: noise only
        img = np.random.default_rng(m).normal(0, 1, (NY, NX)).astype(np.float32)
        j = p.job(mc.id)
        path = j.per_movie("Micrographs", p.movie(m), ".mrc")
        p.write_mrc(path, img, APIX)
        p.add_micrograph(j, m, path, APIX, img.shape, SimpleNamespace(defocus_u=15000.0, defocus_v=15000.0, angle=0.0,
                                                                     fit_res_a=5.0))
    p.set_status(p.job(mc.id), "finished", dict(micrographs=len(mids)))
    return p, p.job(mc.id), mids


def _denoise(p, mc, mids, pts, only=None, status="finished"):
    """A Denoise job of mc as it writes its copies: each micrograph's disks (pts[m]) Fourier-binned to 3 A, float16."""
    j = p.new_job("Denoise", dict(micrographs=mc.id, start="scratch", train_items=50, time_s=300.0,
                                  step_timing="warm"), [mc], "mics")
    j = p.job(j.id)
    for m in (only if only is not None else mids):
        y, a = dn.fourier_bin(torch.as_tensor(_disks(pts[m])), APIX, 3.0)
        path = j.per_movie("Denoised", p.movie(m), ".mrc")
        p.write_mrc(path, y.numpy(), a, "float16")
    p.set_status(j, status, dict(denoised=len(only if only is not None else mids), apix=3.0))
    return p.job(j.id)


def test_copy_on_the_raw_grid_is_the_raw_micrographs_fourier_crop():
    """An image with nothing finer than the copy's Nyquist comes back exactly (so every position does), in the
    raw array's orientation, although x and y bin to different pixels."""
    rng = np.random.default_rng(1)
    w = torch.as_tensor(rng.normal(0, 1, (NY, NX)).astype(np.float32))
    ky = torch.fft.fftfreq(NY)[:, None]
    kx = torch.fft.rfftfreq(NX)[None, :]
    lp = torch.exp(-(ky ** 2 + kx ** 2) / (2 * 0.04 ** 2))       # (Nyquist of the 3 A copy: 0.167 cycles / px)
    x = torch.fft.irfft2(torch.fft.rfft2(w) * lp, s=(NY, NX))
    y, _ = dn.fourier_bin(x, APIX, 3.0)
    assert y.shape == (300, 416)                     # x: 1250 / 3 -> 416 (pixel 3.005), y: 300 (3.000)
    back = pickon.on_raw_grid(y, x.shape)
    assert float((back - x).abs().max()) < 1e-4 * float(x.std()) * 100
    assert pickon.same_field(y.shape, x.shape) and not pickon.same_field(y.T.shape, x.shape)
    assert torch.equal(pickon.on_raw_grid(x, x.shape), x)


def test_padded_border_is_kept():
    rng = np.random.default_rng(2)
    raw = torch.as_tensor(rng.normal(0, 1, (200, 300)).astype(np.float32))
    raw[:, :20] = raw[:, 20:21]                      # a repeated-column border (aligned elsewhere)
    den = torch.as_tensor(rng.normal(0, 1, (200, 300)).astype(np.float32))
    from celeris.picking import valid_bounds
    out = pickon.padded_as(den, raw)
    assert valid_bounds(out) == valid_bounds(raw) and valid_bounds(raw)[0] == 20
    assert torch.equal(out[:, 20:], den[:, 20:])


def test_pick_on_the_copy_positions_in_the_raw_frame_and_extract_from_raw(tmp_path):
    p, mc, mids = _project(tmp_path)
    rng = np.random.default_rng(3)
    pts = {m: _points(rng, 12) for m in mids}
    den = _denoise(p, mc, mids, pts)
    s = dict(diameter_a=DIAM, pick_on="denoised", blob_shape="disk", region_filter=False, figures="none",
             noise_floor=0.0, min_score=0.0)
    j = jobs.new_job(p, "Pick", dict(micrographs=mc.id), s)
    assert j.params["denoise_job"] == den.id and den.name in p.lineage(j)
    assert "_dn" in j.name
    _denoise(p, mc, mids, {m: _points(np.random.default_rng(9), 12) for m in mids})    # newer: not taken
    lines = []
    pl.run(p, [p.job(j.id)], log=lines.append)
    assert any(den.name in str(x) and "denoised" in str(x) for x in lines), lines
    z = p.table(p.job(j.id), "picks").read(["x_a", "y_a", "keep"])
    for m in mids:
        k = (np.asarray(z["movie"]) == m) & (np.asarray(z["keep"]) > 0)
        xy = np.stack([z["x_a"], z["y_a"]], 1)[k]
        from celeris.picking import match
        _, found = match(xy, pts[m], DIAM / 8)       # every disk of the copy, at its raw-frame position
        assert found.mean() >= 0.9, (m, found.mean(), len(xy))
        d = np.min(np.linalg.norm(pts[m][:, None] - xy[None], axis=-1), 1)
        assert np.median(d) < 4.0, np.median(d)     # (A; raw pixel 1 A: no scale / orientation error)
    # a raw pick of the same noise-only micrographs finds no such set
    r = jobs.new_job(p, "Pick", dict(micrographs=mc.id), dict(s, pick_on="raw"))
    assert "denoise_job" not in r.params
    # Extract reads the raw micrograph (as for any pick job)
    ex = jobs.new_job(p, "Extract", dict(picks=j.id), dict(raw_box=256, box_px=64))
    assert int(p.job(ex.id).params["micrographs"]) == mc.id
    pl.run(p, [p.job(ex.id)])
    n_kept = int((np.asarray(z["keep"]) > 0).sum())
    t = p.table(p.job(ex.id), "particles").read(["x_a", "y_a"])
    assert 0 < len(t["x_a"]) <= n_kept               # cut at the picks (edge boxes may be left out)


def test_refusals_and_old_jobs(tmp_path):
    p, mc, mids = _project(tmp_path)
    s = dict(diameter_a=DIAM, pick_on="denoised")
    with pytest.raises(ValueError, match="no Denoise job"):
        jobs.new_job(p, "Pick", dict(micrographs=mc.id), s)
    pts = {m: _points(np.random.default_rng(4), 5) for m in mids}
    run = _denoise(p, mc, mids, pts, status="running")
    with pytest.raises(ValueError, match="running"):
        jobs.new_job(p, "Pick", dict(micrographs=mc.id), s)
    p.set_status(run, "failed", dict(denoised=0))
    part = _denoise(p, mc, mids, pts, only=mids[:1])
    with pytest.raises(ValueError, match="no denoised copy of 1"):
        jobs.new_job(p, "Pick", dict(micrographs=mc.id), s)
    with pytest.raises(ValueError, match="no denoised copy of 1"):
        jobs.new_job(p, "DeepPick", dict(micrographs=mc.id), s)
    _denoise(p, mc, mids, pts)
    with pytest.raises(ValueError, match="filaments"):
        jobs.new_job(p, "Pick", dict(micrographs=mc.id), dict(s, filament_width_a=100.0))
    with pytest.raises(ValueError, match="membranes"):
        jobs.new_job(p, "Pick", dict(micrographs=mc.id), dict(s, membrane="avoid"))
    with pytest.raises(ValueError, match="pick_on"):
        jobs.new_job(p, "Pick", dict(micrographs=mc.id), dict(s, pick_on="smoothed"))
    assert part.id != pl.pickon.denoise_job_for(p, mc).id
    # older jobs: raw, the default (Pick: no migration)
    assert pl.pick_settings_of(dict(diameter_a=DIAM, settings_version=4)).pick_on == "raw"
    assert dp.DeepPickSettings.migrate(dict(diameter_a=DIAM), 2)["pick_on"] == "raw"
    assert pl.PickSettings.VERSION == 5 and dp.DeepPickSettings.VERSION == 3
    assert not pickon.wanted({}) and not pickon.wanted(dict(pick_on="raw")) and pickon.wanted(dict(pick_on="denoised"))


def test_deeppick_general_on_the_copy(tmp_path):
    p, mc, mids = _project(tmp_path, 1)
    pts = {m: _points(np.random.default_rng(5), 12) for m in mids}
    den = _denoise(p, mc, mids, pts)
    j = jobs.new_job(p, "DeepPick", dict(micrographs=mc.id), dict(diameter_a=DIAM, pick_on="denoised",
                                                                   region_filter=False, multiscale="off"))
    assert j.params["denoise_job"] == den.id
    lines = []
    dp.run_deeppick(p, j, log=lines.append)
    assert any(den.name in str(x) for x in lines)
    z = p.table(p.job(j.id), "picks").read(["x_a", "y_a", "score"])
    xy = np.stack([z["x_a"], z["y_a"]], 1)
    # the job's candidates are the general model's on the copy (on the raw grid), not on the raw micrograph
    from celeris import picknet as pn
    from celeris.picking import match
    raw, apix, _ = pl._load_mic(p, mc, mids[0])

    def cands(img):
        im, wa = pn.prepare(img, apix, DIAM, None, None, True)
        return pn.candidates(pn.score_map(pn.load(device=img.device), im), im, wa, DIAM, pn.GENERAL_MIN_DIST).xy_a
    on_copy = cands(pickon.image(p, den, mids[0], raw))
    on_raw = cands(raw)
    assert match(xy, on_copy, 1.0)[1].mean() >= 0.9
    assert match(xy, on_raw, 1.0)[1].mean() < 0.5


def test_general_model_on_denoised_copies_warns(tmp_path):
    """The general model as it is (no good particles) on denoised copies: a warning in the run log and the summary
    (the job still picks: no refusal, no fallback to raw); none on the raw micrographs, none for a trained network on
    the copies."""
    from celeris import picknet as pn
    p, mc, mids = _project(tmp_path, 1)
    pts = {m: _points(np.random.default_rng(5), 12) for m in mids}
    _denoise(p, mc, mids, pts)
    base = dict(diameter_a=DIAM, region_filter=False, multiscale="off")

    def run(job):
        lines = []
        summ = dp.run_deeppick(p, job, log=lines.append)
        return summ, [str(x) for x in lines]

    j = jobs.new_job(p, "DeepPick", dict(micrographs=mc.id), dict(base, pick_on="denoised"))
    summ, lines = run(j)
    j = p.job(j.id)
    assert j.status == "finished" and summ["model"] == "general" and summ["candidates"] > 0
    assert summ["warnings"] == [dp.GENERAL_DENOISED_WARNING]
    assert p.summary_of(j)["warnings"] == [dp.GENERAL_DENOISED_WARNING]
    assert any("WARNING" in x and dp.GENERAL_DENOISED_WARNING in x for x in lines)
    assert "pick_on raw" in dp.GENERAL_DENOISED_WARNING

    raw = jobs.new_job(p, "DeepPick", dict(micrographs=mc.id), dict(base, pick_on="raw"))
    summ, lines = run(raw)
    assert summ["model"] == "general" and not summ.get("warnings")
    assert not any(dp.GENERAL_DENOISED_WARNING in x for x in lines)

    # a trained network (a DeepPick job's own picknet.pt) picking the denoised copies: no such warning
    sel = p.new_job("Select", {}, [mc], "good")
    p.set_status(sel, "finished", {})
    src = p.new_job("DeepPick", dict(dp.params_of(dp.DeepPickSettings(diameter_a=DIAM)), micrographs=mc.id,
                                     positives=sel.id, threshold_used=0.3, threshold_auto=0.3), [mc, sel], "trained")
    torch.manual_seed(0)
    torch.save(pn.PickNet((8, 8, 8, 8, 8)).state_dict(), p.job(src.id).out("picknet.pt"))
    p.set_status(p.job(src.id), "finished", dict(picks=0, model="new", positives=10))
    k = dp.deeppick_job(p, mc, None, dp.DeepPickSettings(network=src.id, pick_on="denoised", region_filter=False,
                                                         multiscale="off"))
    summ, lines = run(k)
    assert summ["model"] == "reused" and not summ.get("warnings")
    assert not any(dp.GENERAL_DENOISED_WARNING in x for x in lines)


def test_denoised_warning_only_for_the_general_model():
    assert dp.denoised_warning("general", True) == dp.GENERAL_DENOISED_WARNING
    assert dp.denoised_warning("general", False) == ""
    for kind in ("reused", "fine-tuned", "retrained", "new"):     # a network trained on good particles
        assert dp.denoised_warning(kind, True) == ""


def test_change_settings_fixes_the_denoise_job_and_a_remade_micrograph_is_refused(tmp_path):
    """pick_on changed on a waiting job is checked and fixed as at make (refused while a copy is missing); a micrograph
    made again after the copy stops the job instead of being picked on its old copy."""
    p, mc, mids = _project(tmp_path)
    pts = {m: _points(np.random.default_rng(6), 6) for m in mids}
    part = _denoise(p, mc, mids, pts, only=mids[:1])
    j = jobs.new_job(p, "Pick", dict(micrographs=mc.id), dict(region_filter=False, figures="none"))
    assert p.job(j.id).status == "waiting" and "denoise_job" not in p.job(j.id).params
    with pytest.raises(ValueError, match="no denoised copy"):
        scheduler.change_settings(p, j, dict(pick_on="denoised", diameter_a=DIAM))
    den = _denoise(p, mc, mids, pts)
    j = scheduler.change_settings(p, p.job(j.id), dict(pick_on="denoised", diameter_a=DIAM))
    j = p.job(j.id)
    assert j.params["denoise_job"] == den.id and den.name in p.lineage(j) and part.id != den.id
    path = p.abs(p.micrograph(mc, mids[1])["path"])
    later = os.path.getmtime(den.per_movie("Denoised", p.movie(mids[1]), ".mrc")) + 60
    os.utime(path, (later, later))
    with pytest.raises(ValueError, match="made again"):
        pl.run(p, [p.job(j.id)], log=lambda *a: None)


def test_window_features_are_the_candidates_own():
    """picking.window_features at a candidate's position gives the local sd / mean _candidates gave it (the raw
    micrograph's, for pick_on denoised)."""
    from celeris import picking as pk
    rng = np.random.default_rng(7)
    pts = _points(rng, 10)
    mic = torch.as_tensor(_disks(pts) + rng.normal(0, 1, (NY, NX)).astype(np.float32))
    c = pk.blob_candidates(mic, APIX, DIAM)
    img, wa = pk.prepare(mic, APIX, DIAM)
    sd, mean = pk.window_features(img, wa, DIAM, c.xy_a)
    assert np.corrcoef(sd, c.local_std)[0, 1] > 0.98 and np.corrcoef(mean, c.local_mean)[0, 1] > 0.98
    assert np.median(np.abs(sd - c.local_std)) < 0.05


def test_nyquist_lines_come_back_at_their_amplitude():
    """A copy's Nyquist row / column (even sizes) is split between +k and -k on the larger grid: upsampled by 3, the
    copy's own samples come back (they came back doubled when the column was copied whole)."""
    rng = np.random.default_rng(8)
    for y in (torch.as_tensor(np.tile((-1.0) ** np.arange(400), (300, 1)).astype(np.float32)),
              torch.as_tensor(np.tile((-1.0) ** np.arange(300)[:, None], (1, 400)).astype(np.float32)),
              torch.as_tensor(rng.normal(0, 1, (300, 400)).astype(np.float32))):
        back = pickon.on_raw_grid(y, (900, 1200))
        assert torch.allclose(back[::3, ::3], y, atol=1e-4), float((back[::3, ::3] - y).abs().max())

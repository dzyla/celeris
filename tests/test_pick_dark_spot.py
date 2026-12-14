# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A dark artefact (an ice crystal, an ethane drop) on a micrograph must not change the automatic blob picker's picks
elsewhere (picking.artefact_mask: recall and counts of the particles away from it); old Pick jobs run the current picker
and re-threshold by what each row was picked with. Synthetic, CPU."""
import numpy as np
import pytest
import torch

from celeris import picking as pk

SIZE, APIX, D = 768, 4.0, 160.0
SHAPE = {"disk 0.4": pk.BLOB_SHAPES["disk 0.4"]}


def _field(seed=3, n=60, noise=1.5):
    """Disk-like particles over the whole micrograph (dark, protein = -1) in white noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    r = D / 2 / APIX
    img, pts = np.zeros((SIZE, SIZE), np.float32), []
    for _ in range(100000):
        if len(pts) >= n:
            break
        c = rng.uniform([1.5 * r, 1.5 * r], [SIZE - 1.5 * r, SIZE - 1.5 * r])
        if all(np.hypot(*(c - q)) > 2.3 * r for q in pts):
            pts.append(c)
    for x, y in pts:
        img += np.exp(-(np.hypot(xx - x, yy - y) / (0.5 * r)) ** 4)
    return -img + rng.normal(0, noise, img.shape).astype(np.float32), np.array(pts) * APIX, noise


def _blob(radius_px, depth, noise, at=(520, 230)):
    yy, xx = np.mgrid[:SIZE, :SIZE]
    rr = np.hypot(xx - at[0], yy - at[1])
    return (depth * noise / (1 + np.exp(np.clip(rr - radius_px, -50, 50)))).astype(np.float32), np.array(at) * APIX


def _kept(mic):
    c = pk.blob_auto_candidates(torch.as_tensor(mic), APIX, D, shapes=SHAPE, noise_floor=pk.BLOB_NOISE_FLOOR,
                                min_score=pk.BLOB_MIN_SCORE, seed=1)
    return c, c.xy_a[(c.score >= c.default_threshold) & c.noise_ok]


@pytest.mark.parametrize("radius_a,depth", [(48, 40), (120, 15), (300, 10), (160, 40)])
def test_dark_blob_leaves_the_rest_picked(radius_a, depth):
    mic, pts, noise = _field()
    _, clean = _kept(mic)
    blob, centre = _blob(radius_a / APIX, depth, noise)
    c, spot = _kept(mic - blob)
    far = np.hypot(*(pts - centre).T) > radius_a + D                   # particles clear of the blob
    _, found_clean = pk.match(clean, pts, 0.25 * D)
    _, found = pk.match(spot, pts, 0.25 * D)
    assert found_clean[far].mean() > 0.95
    assert found[far].mean() >= found_clean[far].mean() - 0.02, (found[far].mean(), found_clean[far].mean())
    away = lambda p: p[np.hypot(*(p - centre).T) > radius_a + D]        # noqa: E731
    assert abs(len(away(spot)) - len(away(clean))) <= 0.1 * len(away(clean)), (len(away(spot)), len(away(clean)))


def test_artefact_mask_none_without_an_artefact():
    mic, _, noise = _field(n=40)
    img, wa = pk.prepare(torch.as_tensor(mic), APIX, D)
    assert pk.artefact_mask(img, wa, D) is None                         # particles and noise alone: nothing masked
    blob, centre = _blob(12, 40, noise)
    img, wa = pk.prepare(torch.as_tensor(mic - blob), APIX, D)
    m = pk.artefact_mask(img, wa, D)
    assert m is not None
    yx = torch.nonzero(m).float().mean(0).numpy()
    assert np.hypot(yx[1] * float(wa.x) - centre[0], yx[0] * float(wa) - centre[1]) < D / 2
    assert float(m.float().mean()) < 0.03                                # the blob, not the micrograph



def test_extreme_spot_masks_itself_not_the_field():
    """A spot at 1e5 noise sd: its squared z in a float32 FFT spread roundoff over the whole field (local rms >= 8:
    67 % masked, half the particles lost). Its band-pass halo is masked, the rest picked."""
    mic, pts, noise = _field()
    blob, centre = _blob(10, 1e5, noise)
    img, wa = pk.prepare(torch.as_tensor(mic - blob), APIX, D)
    assert float(pk.artefact_mask(img, wa, D).float().mean()) < 0.15
    _, spot = _kept(mic - blob)
    far = np.hypot(*(pts - centre).T) > 40 + 3 * D
    assert pk.match(spot, pts, 0.25 * D)[1][far].mean() > 0.95


def test_no_candidates_inside_a_masked_artefact():
    """The artefact set to the background scores flat: no grid of candidates on it (23 here before)."""
    mic, _, noise = _field()
    blob, _ = _blob(300 / APIX, 40, noise)
    img, wa = pk.prepare(torch.as_tensor(mic - blob), APIX, D)
    m = pk.artefact_mask(img, wa, D).cpu().numpy()
    c, _ = _kept(mic - blob)
    px = np.rint(pk.xy_to_px(c.xy_a, wa)).astype(int)
    assert not m[px[:, 1], px[:, 0]].any()


def test_pick_job_without_the_picker_settings_runs_the_current_picker(tmp_path, monkeypatch):
    """No legacy level: a Pick job recorded before blob_shape / noise_floor / min_score (settings version 3, keys
    absent) picks its micrographs with the automatic blob and its floors, not the plain disk and the histogram's highest
    mode. Tested through pipeline.run, which run, rerun, continue and Live share (process_movie_pick)."""
    from types import SimpleNamespace
    from celeris import jobs, pipeline as pl, scheduler
    from celeris.moviejobs import ImportSettings, import_job
    from celeris.project import Project
    folder = tmp_path / "movies"
    folder.mkdir()
    (folder / "m0.tif").write_bytes(np.random.default_rng(0).bytes(2048))
    p = Project(str(tmp_path / "prj"))
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=APIX, dose_total=40, figures="none"))
    mic, _, _ = _field(n=30)
    for m in sorted(int(x) for x in p.movies(imp)["id"]):
        j = p.job(mc.id)
        path = j.per_movie("Micrographs", p.movie(m), ".mrc")
        p.write_mrc(path, mic, APIX)
        p.add_micrograph(j, m, path, APIX, mic.shape, SimpleNamespace(defocus_u=0.0, defocus_v=0.0, angle=0.0,
                                                                     fit_res_a=5.0))
    p.set_status(p.job(mc.id), "finished", dict(micrographs=1))
    j = p.job(jobs.new_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=D, region_filter=False,
                                                                     figures="none")).id)
    for k in ("blob_shape", "noise_floor", "min_score"):                 # the record of an older job
        j.params.pop(k, None)
    p.update_params(j, settings_version=3)
    assert "blob_shape" not in p.job(j.id).params and p.job(j.id).params["settings_version"] == 3
    calls = []
    auto, disk = pk.blob_auto_candidates, pk.blob_candidates
    monkeypatch.setattr(pk, "blob_auto_candidates", lambda *a, **k: calls.append(("auto", k)) or auto(*a, **k))
    monkeypatch.setattr(pk, "blob_candidates", lambda *a, **k: calls.append(("disk", k)) or disk(*a, **k))
    pl.run(p, [p.job(j.id)], log=lambda *a: None)
    assert calls and all(c == "auto" for c, _ in calls), [c for c, _ in calls]
    k = calls[0][1]
    assert k["noise_floor"] == pk.BLOB_NOISE_FLOOR and k["min_score"] == pk.BLOB_MIN_SCORE
    assert len(p.picks(p.job(j.id), int(p.movies(imp)["id"][0]))["score"]) > 0


def test_rethreshold_of_a_continued_old_job_keeps_each_rows_own_threshold(tmp_path, monkeypatch):
    """A Pick job made before blob_shape (settings version 3) with a threshold the user set: its first micrograph was
    picked by the plain disk route before auto_th was stored (no column), a further one by the automatic blob on
    continuing, which then chose its shape (blob_shape written: SHAPE_VOTES at 1 here). Re-thresholded to automatic,
    the old rows take their own disk rule's threshold (the score histogram's mode) and the new rows the auto_th stored
    with them - never the catalog's threshold (the user's cutoff)."""
    from test_follow_resume import DIAM, _add_mic, _project
    from celeris import pipeline as pl, pipeline_jobs
    rng = np.random.default_rng(4)
    prj, mc, (old_m, new_m) = _project(tmp_path, 2)
    for m in (old_m, new_m):
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    user = 7.5                                                          # the user's cutoff, over every score here
    j = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False, threshold=user))
    j = prj.job(j.id)
    for k in ("blob_shape", "noise_floor", "min_score"):                # the record of an older job
        j.params.pop(k, None)
    prj.update_params(j, settings_version=3)
    n = 40                                                              # the old micrograph's rows, as the disk route
    xy = np.stack(np.meshgrid(np.linspace(100, 900, 8), np.linspace(100, 900, 5)), -1).reshape(-1, 2)  # wrote them
    score = np.concatenate([rng.normal(1.0, 0.3, 30), rng.normal(4.0, 0.3, 10)])
    prj.add_picks(prj.job(j.id), old_m, dict(xy_a=xy, score=score, local_std=np.ones(n), local_mean=np.zeros(n),
                                             inside=np.ones(n)), score >= user, user)
    monkeypatch.setattr(pipeline_jobs, "SHAPE_VOTES", 1)               # the shape chosen on this one micrograph
    pl.run(prj, [prj.job(j.id)], log=lambda *a: None)                   # continued: the further micrograph
    j = prj.job(j.id)
    assert j.params.get("blob_shape") in pk.BLOB_SHAPES, j.params      # a shape chosen: no longer the disk default
    z_new = prj.picks(j, new_m)
    assert len(z_new["score"]) and float(z_new["threshold"]) == pytest.approx(user)
    auto_new = float(z_new["auto_th"][0])
    assert np.isfinite(auto_new) and abs(auto_new - user) > 0.5
    disk = float(pk.auto_threshold(score.astype(np.float32)))          # the old rows' own automatic threshold
    assert abs(disk - user) > 0.5
    re = pl.rethreshold(prj, j, threshold=None)
    th = prj.pick_table(re).set_index("movie_id")["threshold"]
    assert float(th[old_m]) == pytest.approx(disk, abs=1e-3), (float(th[old_m]), disk, user)
    assert float(th[new_m]) == pytest.approx(auto_new, abs=1e-3), (float(th[new_m]), auto_new, user)
    c = pk.Candidates(xy.astype(np.float32), score.astype(np.float32), np.ones(n, np.float32), np.zeros(n, np.float32))
    want = np.zeros(n, bool)
    want[pk.select(c, disk, 2.0, 3.0)] = True
    assert want.any() and np.array_equal(np.asarray(prj.picks(re, old_m)["keep"], bool), want)


def test_rethreshold_keeps_a_continued_log_jobs_old_rows_at_the_catalogs_threshold(tmp_path):
    """A LoG Pick job whose first micrograph was picked before auto_th was stored, continued since (rows with auto_th):
    re-thresholded to automatic, the old rows keep the catalog's threshold (LoG's own), not the histogram's mode
    (the disk route's rule for rows without auto_th applies to blob jobs, not LoG ones)."""
    from test_follow_resume import DIAM, _add_mic, _project
    from celeris import pipeline as pl
    rng = np.random.default_rng(6)
    prj, mc, (old_m, new_m) = _project(tmp_path, 2)
    for m in (old_m, new_m):
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    j = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False, blob_shape="log"))
    n = 40
    xy = np.stack(np.meshgrid(np.linspace(100, 900, 8), np.linspace(100, 900, 5)), -1).reshape(-1, 2)
    score = np.concatenate([rng.normal(0.6, 0.2, 30), rng.normal(4.0, 0.3, 10)]).astype(np.float32)
    base = dict(xy_a=xy, score=score, local_std=np.ones(n), local_mean=np.zeros(n), inside=np.ones(n))
    prj.add_picks(j, old_m, base, score >= pk.LOG_THRESHOLD, pk.LOG_THRESHOLD)          # before auto_th
    prj.add_picks(j, new_m, dict(base, auto_th=np.full(n, pk.LOG_THRESHOLD)), score >= pk.LOG_THRESHOLD,
                  pk.LOG_THRESHOLD)
    pl.finish(prj, prj.job(j.id))
    assert abs(float(pk.auto_threshold(score)) - pk.LOG_THRESHOLD) > 0.5
    re = pl.rethreshold(prj, prj.job(j.id), threshold=None)
    th = prj.pick_table(re).set_index("movie_id")["threshold"]
    assert float(th[old_m]) == pytest.approx(pk.LOG_THRESHOLD) and float(th[new_m]) == pytest.approx(pk.LOG_THRESHOLD)
    assert int(np.asarray(prj.picks(re, old_m)["keep"], bool).sum()) == int((score >= pk.LOG_THRESHOLD).sum())


def test_pick_figure_of_a_micrograph_without_stored_candidates(tmp_path):
    """The figure of a Pick job's micrograph it has not picked yet (no rows: Project.picks gives no score column) is
    drawn with no candidates, not a KeyError."""
    import os
    from test_follow_resume import DIAM, _add_mic, _project
    from celeris import pipeline as pl
    rng = np.random.default_rng(7)
    prj, mc, (m,) = _project(tmp_path, 1)
    _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    j = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    assert "score" not in prj.picks(j, m)
    assert os.path.exists(pl.draw_figure(prj, j, m))


def test_noise_copies_take_peaks_where_the_micrograph_does(monkeypatch):
    """The noise copies' peaks are taken over the area the micrograph's own are (outside the artefact mask): counted
    inside it, they were false positives the micrograph cannot have there, and the null threshold rose with the masked
    share (a dark disk over 18 % of a sparse field: 2.73 -> 2.47 with the copies' peaks outside it too)."""
    mic, _, noise = _field(seed=11, n=8)
    blob, _ = _blob(1000 / APIX, 20, noise, at=(384, 384))
    seen, real = [], pk._candidates

    def spy(*a, **k):
        seen.append(k.get("exclude", a[10] if len(a) > 10 else None))
        return real(*a, **k)
    monkeypatch.setattr(pk, "_candidates", spy)
    c = pk.blob_auto_candidates(torch.as_tensor(mic - blob), APIX, D, shapes=SHAPE, seed=1)
    assert len(seen) == 2 + pk.BLOB_NULL_COPIES                         # the micrograph twice, each copy once
    assert all(m is not None for m in seen) and all(m is seen[0] for m in seen)
    assert float(seen[0].float().mean()) > 0.1
    seen.clear()
    pk.blob_auto_candidates(torch.as_tensor(mic), APIX, D, shapes=SHAPE, seed=1)
    assert seen and all(m is None for m in seen)                        # no artefact: nothing excluded anywhere
    assert np.isfinite(c.default_threshold)

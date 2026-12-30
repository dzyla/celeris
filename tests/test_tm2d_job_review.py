# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TemplateMatch: each test failed on an earlier version of the code, for the reason its docstring gives (CPU).

    CELERIS_DEVICE=cpu pytest -q tests/test_tm2d_job_review.py
"""
import numpy as np
import pytest

from celeris import tm2d
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import Project


def _tm_project(tmp_path, apix=1.0, H=480, W=480, n_mics=1, params=None):
    rng = np.random.default_rng(3)
    prj = Project(str(tmp_path / "prj"))
    files = []
    for i in range(n_mics):
        f = tmp_path / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(rng.bytes(4096))
        files.append(str(f))
    imp = prj.import_movies(files)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, dose_total=40, kv=300.0, cs_mm=2.7, amp_contrast=0.07,
                                                   figures="none"))
    mids = [int(m) for m in prj.movies()["id"]]
    for mid in mids:
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, rng.normal(size=(H, W)).astype(np.float32), apix, "float32")
        prj.add_micrograph(mc, mid, path, apix, (H, W), pp.CTFFit(12000.0, 12000.0, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    tj = prj.new_job("TemplateMatch", dict(dict(micrographs=mc.id, sym="C1", diameter_a=60.0, min_dist_frac=0.4),
                                           **(params or {})), [mc], "tm")
    return prj, mc, tj, mids


def _result(xy, z, threshold=8.0, dz=None):
    n = len(xy)
    return dict(xy_a=np.asarray(xy, np.float64), z=np.asarray(z, np.float64), local_std=np.ones(n), mean=np.zeros(n),
                cc=np.ones(n), rot=np.zeros(n), tilt=np.zeros(n), psi=np.zeros(n),
                dz=np.zeros(n) if dz is None else np.asarray(dz, np.float64), ctf=(12000.0, 12000.0, 0.0),
                threshold=threshold)


def _finished(prj, tj, mids, results):
    """The job's micrographs written as its run writes them (automatic threshold: r["threshold"] is each one's own)."""
    for mid, r in zip(mids, results):
        tm2d.write_micrograph(prj, prj.job(tj.id), mid, r)
    tm2d.close_tables(prj, prj.job(tj.id))
    prj.set_status(tj, "finished", dict(picks=0, threshold=8.0))
    return prj.job(tj.id)


# ------------------------------------------------------------------------------- run_templatematch with a stand-in search
def _template(tmp_path, shape=(24, 24, 24), apix=4.0):
    import mrcfile
    z, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    v = np.exp(-(x ** 2 + y ** 2 + z ** 2) / 12.0).astype(np.float32)
    p = str(tmp_path / "template.mrc")
    with mrcfile.new(p, overwrite=True) as f:
        f.set_data(v)
        f.voxel_size = apix
    return p


COARSE = dict(angle_step=30.0, psi_step=30.0, res_a=8.0, sieve_res_a=12.0, mid_res_a=10.0, defocus_range_a=200.0,
              defocus_step_a=200.0, stats_orientations=50)


def _search_result(xy, z, threshold=8.0, **kw):
    r = _result(xy, z, threshold)
    r.update(n_pixels=100000, n_trials=1000, hist=np.zeros(len(tm2d.Z_BINS) - 1), n_sites=len(z),
             seconds=dict(total=0.1), apix=4.0, **kw)
    return r


def _run_with(monkeypatch, prj, tj, results):
    """run_templatematch with Search.run returning results[stem order] (the search itself is not under test)."""
    it = iter(results)
    monkeypatch.setattr(tm2d.Search, "run", lambda self, *a, **k: next(it))
    tm2d.run_templatematch(prj, prj.job(tj.id), log=lambda *a: None)
    return prj.job(tj.id)


def test_micrograph_figure_circles_the_picks_kept(tmp_path, monkeypatch):
    """The sampled micrograph figure circled every candidate with z >= threshold, also one the job's rules
    reject (keep False in the picks and poses tables). Now it draws the keep that was written."""
    from celeris import plots_preprocess
    prj, mc, tj, (mid,) = _tm_project(tmp_path, apix=4.0, H=128, W=128,
                                      params=dict(COARSE, template_file=_template(tmp_path),
                                                  rules=[dict(col="snr", min=1e9, max=None)]))
    drawn = []
    monkeypatch.setattr(plots_preprocess, "picks_figure", lambda path, c, keep, *a, **k: drawn.append(np.asarray(keep)))
    j = _run_with(monkeypatch, prj, tj, [_search_result([(100.0, 100.0), (300.0, 300.0)], [9.0, 10.0])])
    assert not np.asarray(prj.picks(j, mid)["keep"], bool).any()       # the rule (snr >= 1e9) keeps none
    assert len(drawn) == 1 and len(drawn[0]) == 0, drawn


@pytest.mark.parametrize("mode, none", [("fast", dict(site_z=100.0)), ("sieve", dict(sieve_z=100.0)),
                                        ("exhaustive", dict(min_z=100.0, threshold=100.0))])
def test_score_map_written_for_a_micrograph_without_candidates(tmp_path, mode, none):
    """With save_zmaps, a micrograph where no site passed returned _empty without its z-map (computed): no
    data/NNN/zmaps/<stem>.mrc, though the form says every micrograph's map is written. Real search (CPU, coarse)."""
    import os
    prj, mc, tj, (mid,) = _tm_project(tmp_path, apix=4.0, H=96, W=96,
                                      params=dict(COARSE, template_file=_template(tmp_path), mode=mode,
                                                  save_zmaps=True, figures="none", **none))
    tm2d.run_templatematch(prj, prj.job(tj.id), log=lambda *a: None)
    j = prj.job(tj.id)
    assert len(prj.picks(j, mid)["keep"]) == 0
    assert os.path.exists(os.path.join(j.data_path, "zmaps", prj.movie(mid)["stem"] + ".mrc"))


def test_fast_mode_without_the_second_orientation(tmp_path):
    """sieve_second_deg 0 (no second orientation per pixel) made the sieve return no z2 / arg2 and the cascade
    raised KeyError 'z2' on every micrograph. Now the sites start from the best orientation alone. Real search (CPU)."""
    prj, mc, tj, (mid,) = _tm_project(tmp_path, apix=4.0, H=96, W=96,
                                      params=dict(COARSE, template_file=_template(tmp_path), sieve_second_deg=0.0,
                                                  site_z=2.0, screen_z=2.0, mid_z=2.0, stage_cuts="fixed",
                                                  figures="none"))
    tm2d.run_templatematch(prj, prj.job(tj.id), log=lambda *a: None)
    j = prj.job(tj.id)
    assert j.status == "finished" and prj.done(j, mid)


@pytest.mark.parametrize("H, W", [(96, 95), (95, 96), (96, 96)])
def test_odd_width_micrograph_searched_at_its_own_sampling(tmp_path, H, W):
    """At its own sampling (res_a / 2 at or below the pixel size: 8 A at 4 A/px) whiten rounded an odd width up
    (95 -> 96) and built a frequency grid one column wider than the cropped spectrum: index_add_ size error on every
    micrograph. The width is now held at the input's; every size that ran before (an odd height rounded up too) is
    whitened on the same grid as before. Real search (CPU)."""
    import torch
    prj, mc, tj, (mid,) = _tm_project(tmp_path, apix=4.0, H=H, W=W,
                                      params=dict(COARSE, template_file=_template(tmp_path), figures="none"))
    tm2d.run_templatematch(prj, prj.job(tj.id), log=lambda *a: None)
    assert prj.job(tj.id).status == "finished" and prj.done(prj.job(tj.id), mid)
    wh = tm2d.whiten(torch.randn(H, W), 4.0, 4.0)
    assert wh.image.shape == (H + H % 2, W - W % 2)                     # (the earlier rows; columns never past the input)
    wh = tm2d.whiten(torch.randn(95, 96), 5.0, 4.0)                     # (the reported case: sampling as before)
    assert wh.image.shape == (96, 96) and wh.apix == pytest.approx(5.0 * 95 / 96)


def test_page_payloads_carry_every_value_a_rule_names(tmp_path):
    """The server takes rules on defocus_offset (and local_mean / local_std, or any picks-table column), but
    the two page payloads sent only cc + PICK_COLUMNS as values; pickrules.js counts a pick whose rule column is
    missing as out, so `defocus_offset >= 200` (given through MCP) showed zero picks on the page while the job kept
    one. Both payloads now carry the search's values and every column the rules name."""
    from celeris import jobview, micview
    prj, mc, tj, (mid,) = _tm_project(tmp_path)
    j = _finished(prj, tj, [mid], [_result([(100.0, 100.0), (300.0, 300.0)], [9.0, 9.5], dz=[300.0, -100.0])])
    prj.update_params(j, rules=[dict(col="defocus_offset", min=200.0), dict(col="rot", max=10.0)])
    j = prj.job(tj.id)
    for out in (jobview.pick_stats(prj, j), micview.picks_of(prj, j, prj.movie(mid)["stem"])):
        V = out["values"]
        assert {"defocus_offset", "local_mean", "local_std", "rot"} <= set(V), sorted(V)
        assert sorted(V["defocus_offset"]) == [-100.0, 300.0]


def test_next_micrograph_is_read_while_one_is_searched(tmp_path, monkeypatch):
    """Each micrograph was read from disk only when a GPU worker took it, the GPU waiting for the file. Now the next
    one is read ahead (pipeline.read_ahead) while one is searched, _load_mic takes that read, the searches get the
    same images, and nothing read ahead is held after the job."""
    from celeris import pipeline_movie as pm
    prj, mc, tj, mids = _tm_project(tmp_path, apix=4.0, H=128, W=128, n_mics=3,
                                    params=dict(COARSE, template_file=_template(tmp_path)))
    asked, seen = [], []
    real = pm.read_ahead

    def spy(pool, project, mic_job, movie_id):
        asked.append(int(movie_id))
        real(pool, project, mic_job, movie_id)
    monkeypatch.setattr(pl, "read_ahead", spy)
    res = iter([_search_result([(100.0, 100.0)], [9.0]) for _ in mids])

    def run(self, img, *a, **k):
        seen.append(float(img.sum()))
        return next(res)
    monkeypatch.setattr(tm2d.Search, "run", run)
    tm2d.run_templatematch(prj, prj.job(tj.id), log=lambda *a: None)
    assert sorted(set(asked)) == sorted(mids[1:])           # every micrograph after the first was read ahead
    want = sorted(float(pm._load_mic(prj, mc, m)[0].sum()) for m in mids)
    assert sorted(seen) == want                              # the searches got the micrographs' own pixels
    assert not [k for k in pm._ahead if k[1] == int(mc.id)]  # none left held

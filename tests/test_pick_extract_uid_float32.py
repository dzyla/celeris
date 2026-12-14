# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An Extract run in its Pick job's own run cuts the picks the picking worker still holds in memory
(pipeline_movie.picks_for_extract). Those must be the picks as the table holds them (project.stored_picks: float32
positions): a uid is hashed from the position rounded to 0.1 A, and at a position on a rounding edge the float64 value
and the stored float32 one give two uids. The particle then had another uid than every reader of the picks table
gives the pick (pick_uids, a re-centring Extract's filament columns, a selection by uid). Seen on a GPU run of
tests/test_filament_junk.py::test_recentring_takes_the_filament_from_the_new_picks: one segment of 58, the KeyError
at its d1.loc[d2.index]. Here every pick is put on the 1.35 A pixel grid (the case of tests/test_tm2d_uid_float32.py),
where ~38 % of positions are on such an edge.

    CELERIS_DEVICE=cpu pytest -q tests/test_pick_extract_uid_float32.py
"""
import numpy as np
import pytest

from celeris import pipeline as pl
from celeris import pipeline_movie as pm
from celeris import preprocess as pp
from celeris.project import Project, particle_uids, stored_picks


def test_stored_picks_is_the_table_form():
    cols = dict(xy_a=np.array([[1.35 * 93, 1.35 * 241]]), score=np.array([2.5]), filament_id=np.array([3]))
    z = stored_picks(cols, np.array([1]))
    assert z["xy_a"].dtype == np.float32 and z["xy_a"].shape == (1, 2) and z["keep"].dtype == bool
    assert z["score"].dtype == np.float32 and z["filament_id"].dtype == np.float32 and "keep" not in cols


def test_extract_in_the_pick_run_gives_the_picks_uids(tmp_path, monkeypatch):
    apix, H, W = 1.35, 480, 480
    rng = np.random.default_rng(4)
    f = tmp_path / "raw" / "mov_000.tif"
    f.parent.mkdir(parents=True)
    f.write_bytes(rng.bytes(4096))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, dose_total=40, kv=300.0, cs_mm=2.7, amp_contrast=0.07,
                                                   figures="none"))
    mid = int(prj.movies()["id"].iloc[0])
    path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
    img = rng.normal(size=(H, W)).astype(np.float32)
    yy, xx = np.mgrid[:H, :W]
    for y, x in [(y, x) for y in (91, 243, 389) for x in (93, 241, 387)]:     # nine dark blobs to pick
        img -= 4.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 8.0 ** 2))
    prj.write_mrc(path, img, apix, "float32")
    prj.add_micrograph(mc, mid, path, apix, (H, W), pp.CTFFit(12000.0, 12000.0, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    fp = prj.movie(mid)["fingerprint"]
    seen = []
    orig = pm.pick_candidates

    def on_grid(*a, **k):                                 # the picker's positions on the pixel grid, in float64
        c = orig(*a, **k)
        c.xy_a = np.round(np.asarray(c.xy_a, np.float64) / apix) * apix
        seen.append(c.xy_a.copy())
        return c
    monkeypatch.setattr(pm, "pick_candidates", on_grid)
    pj = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=60.0, figures="none", region_filter=False, threshold=-100.0))
    ex = pl.extract_job(prj, pj, pl.ExtractSettings(raw_box=48))
    pl.run(prj, [pj, ex], log=lambda *a: None)
    xy = np.concatenate(seen)
    assert (particle_uids(fp, xy) != particle_uids(fp, xy.astype(np.float32))).any()   # the case this test is about
    z = prj.picks(prj.job(pj.id), mid)
    kept = particle_uids(fp, z["xy_a"][np.asarray(z["keep"], bool)])
    got = prj.particles(prj.job(ex.id))
    assert len(got) >= 9 and np.isin(got["uid"].to_numpy(), kept).all()
    later = pl.extract_job(prj, prj.job(pj.id), pl.ExtractSettings(raw_box=48), label="later")
    pl.run(prj, [later], log=lambda *a: None)            # (an Extract in a run of its own reads the table)
    assert sorted(prj.particles(prj.job(later.id))["uid"]) == sorted(got["uid"])

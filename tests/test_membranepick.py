# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A Pick job's membrane values changed on the job itself (membranepick.py): the picks made again from the stored
curves are the picks a fresh Pick job with those values makes; per-micrograph values, Undo, the choice when an Extract
used the picks, a running job's write of a micrograph read at an older rev; membranes2d.select replays trace()."""
import math

import numpy as np
import pytest
import torch

from celeris import membranes2d as m2
from test_membranes2d import _project, vesicle_image

QUIET = dict(log=lambda *a: None)


def _picks(prj, job):
    out = {}
    for m in prj.movies()["id"]:
        p = prj.picks(job, int(m))
        o = np.lexsort((p["xy_a"][:, 1], p["xy_a"][:, 0]))
        out[int(m)] = {k: np.asarray(v)[o] for k, v in p.items() if k not in ("threshold", "mrev")}
        out[int(m)]["threshold"] = float(p["threshold"])
    return out


def _same(a, b, cols=("xy_a", "score", "keep", "membrane_dist_a", "membrane_normal_deg", "membrane_curve",
                      "membrane_decided", "membrane_ok", "inside", "region")):
    assert a.keys() == b.keys()
    for m in a:
        for c in cols:
            if c in a[m] or c in b[m]:
                np.testing.assert_allclose(np.asarray(a[m][c], np.float64), np.asarray(b[m][c], np.float64),
                                           atol=1e-4, rtol=0, equal_nan=True, err_msg=f"{m} {c}")
        assert (a[m]["threshold"] == b[m]["threshold"]) or (np.isnan(a[m]["threshold"]) and np.isnan(b[m]["threshold"]))


def _pick(prj, mc, label, mics=None, **kw):
    from celeris import pipeline as pl
    base = dict(diameter_a=80.0, figures="none", blob_shape="disk", region_filter=False)
    base.update(kw)
    j = pl.pick_job(prj, mc, pl.PickSettings(**base), label=label)
    if mics:
        prj.set_params(j, membrane_mics=mics)
    pl.run(prj, [prj.job(j.id)], **QUIET)
    return prj.job(j.id)


@pytest.fixture(scope="module")
def proj(tmp_path_factory):
    return _project(tmp_path_factory.mktemp("mp"), n=2)


def test_select_replays_trace():
    """select(full, factor, length) is what trace() gives with those values; the full map keeps the weaker curves."""
    img = vesicle_image(noise=1.2, seed=11)
    for f, L in ((1.0, 300.0), (0.6, 120.0), (1.6, 300.0), (1.0, 800.0)):
        mm = m2.trace(img, 2.0, p=m2.TraceParams(select=f, min_length_a=L))
        again = m2.select(mm.full, f, L)
        assert len(again.curves) == len(mm.curves)
        np.testing.assert_array_equal(again.xy_a, mm.xy_a)
        np.testing.assert_array_equal(again.curve, mm.curve)
    full = m2.trace(img, 2.0).full
    n = [len(m2.select(full, f, 100.0).curves) for f in (0.5, 1.0, 2.0)]
    assert n[0] >= n[1] >= n[2]
    assert all(c["peak"] >= c["saliency"] for c in full.curves)


def test_along_offset_changed_in_place_equals_a_fresh_pick(proj):
    from celeris import membranepick as mp
    prj, mc, _ = proj
    a = _pick(prj, mc, "along0", membrane="along", region_filter=True)
    assert mp.rev(a.params) == 0
    r = mp.set_values(prj, a, dict(membrane_offset_a=58.5, membrane_step_a=60.0, membrane_threshold=0.8), start=False)
    assert r["changed"] and r["pending"]
    mp.apply_now(prj, a, log=lambda *x: None)
    a = prj.job(a.id)
    assert not mp.pending(a) and a.params["membrane_applied"]["rev"] == 1
    fresh = _pick(prj, mc, "along58", membrane="along", region_filter=True, membrane_offset_a=58.5,
                  membrane_step_a=60.0, membrane_threshold=0.8)
    got, want = _picks(prj, a), _picks(prj, fresh)
    _same(got, want)
    m0 = int(prj.movies()["id"][0])
    r_ = np.hypot(got[m0]["xy_a"][:, 0] - 1000, got[m0]["xy_a"][:, 1] - 1100)
    assert np.median(np.abs(r_ - 550)) < 15                     # 58.5 A outside the ~492 A traced radius
    # the catalog's numbers follow
    cat = prj.pick_table(a).set_index("movie_id")
    assert int(cat.loc[m0, "n_kept"]) == int(got[m0]["keep"].sum())
    # Undo: back to offset 75, the same picks as the job made first
    mp.set_values(prj, a, undo=True, start=False)
    mp.apply_now(prj, a, log=lambda *x: None)
    a = prj.job(a.id)
    assert mp.job_values(a.params)["membrane_offset_a"] == 75.0
    first = _pick(prj, mc, "along0b", membrane="along", region_filter=True)
    _same(_picks(prj, a), _picks(prj, first))


def test_outside_band_threshold_and_one_micrograph(proj):
    from celeris import membranepick as mp
    prj, mc, _ = proj
    o = _pick(prj, mc, "out", membrane="outside")
    stems = list(prj.movies()["stem"])
    mp.set_values(prj, o, dict(membrane_min_a=30.0, membrane_max_a=140.0), start=False)
    mp.set_values(prj, o, dict(membrane_max_a=90.0), stem=stems[1], start=False)
    mp.apply_now(prj, o, log=lambda *x: None)
    o = prj.job(o.id)
    assert o.params["membrane_mics"] == {stems[1]: {"membrane_max_a": 90.0}}
    assert mp.values(o.params, stems[1])["membrane_max_a"] == 90.0 and mp.values(o.params, stems[0])["membrane_max_a"] == 140.0
    fresh = _pick(prj, mc, "out2", mics={stems[1]: {"membrane_max_a": 90.0}}, membrane="outside",
                  membrane_min_a=30.0, membrane_max_a=140.0)
    _same(_picks(prj, o), _picks(prj, fresh))
    got = _picks(prj, o)
    m1 = int(prj.movies()["id"][1])
    d = got[m1]["membrane_dist_a"][got[m1]["keep"]]
    assert len(d) and np.all((d >= 30 - 1e-3) & (d <= 90 + 1e-3))
    # the mode among trace / avoid / outside / inside, never to along
    with pytest.raises(ValueError):
        mp.set_values(prj, o, dict(membrane="along"), start=False)
    with pytest.raises(ValueError):
        mp.set_values(prj, o, dict(membrane_bilayer_a=40.0), start=False)


def test_extract_used_asks_and_running_write(proj):
    from celeris import membranepick as mp
    from celeris import pickthreshold as pt
    from celeris import pipeline as pl
    prj, mc, _ = proj
    o = _pick(prj, mc, "out3", membrane="outside")
    ex = pl.extract_job(prj, o, pl.ExtractSettings(raw_box=96, box_px=48))
    pl.run(prj, [ex], **QUIET)
    r = mp.set_values(prj, o, dict(membrane_max_a=100.0), start=False)
    assert r["needs_choice"] and not r["changed"]
    r = mp.set_values(prj, o, dict(membrane_max_a=100.0), choice="here", start=False)
    assert r["changed"]
    # a running job's write of a micrograph read at the older rev: made again with the values now
    m0 = int(prj.movies()["id"][0])
    p = prj.picks(o, m0)
    cols = {k: v for k, v in p.items() if k not in ("keep", "threshold")}
    assert int(cols["mrev"][0]) == 0
    keep, th = pt.job_write(prj, prj.job(o.id), m0, cols, p["keep"], float(p["threshold"]), 0)
    assert int(cols["mrev"][0]) == 1
    d = np.asarray(cols["membrane_dist_a"])[keep]
    assert np.all(d <= 100 + 1e-3)
    mp.apply_now(prj, o, log=lambda *x: None)
    assert not mp.pending(prj.job(o.id))


def test_payload_and_manualpick_source(proj):
    from celeris import membranepick as mp
    prj, mc, _ = proj
    o = _pick(prj, mc, "trace", membrane="trace")
    stem = prj.movies()["stem"][0]
    d = mp.payload(prj, o, stem)
    assert d["own"] and d["curves"] and d["mode"] == "trace"
    c = max(d["curves"], key=lambda c: c["length_a"])
    assert c["decided"] and len(c["xy"]) == len(c["n"]) == len(c["s"]) and c["peak"] >= 1.0
    mpj = prj.new_job("ManualPick", dict(micrographs=mc.id, diameter_a=80.0), [mc], "hand")
    d2 = mp.payload(prj, mpj, stem)
    assert d2["source"] and not d2["own"] and d2["curves"]


def test_grouped_curve_wins_over_the_weak_plain_curve_under_it():
    """A grouped curve (a vesicle's pieces joined) and a weak plain curve along part of it (stored below the
    threshold): at a lower threshold the vesicle is shown once - the grouped curve; when the grouped curve is not kept
    (shorter than the least length) the plain one is."""
    t = np.radians(np.arange(0, 300, 1.0))
    ring = np.c_[1000 + 400 * np.cos(t), 1000 + 400 * np.sin(t)]
    arc = ring[40:200] + 1.0                                  # (the plain curve's pixels: part of the same rim)
    far = np.c_[np.linspace(100, 700, 300), np.full(300, 1900.0)]   # an unrelated straight membrane
    pts = [arc, far, ring]
    curves = [dict(length_a=320.0, saliency=0.6, peak=0.75, sides="concave", grouped=0),
              dict(length_a=600.0, saliency=1.4, peak=2.0, sides="density", grouped=0),
              dict(length_a=2090.0, saliency=0.45, peak=1.12, sides="circle", grouped=1)]
    lobes = m2._side_lobe_pairs(pts, curves, 37.0)
    assert [0, 2] in lobes.tolist()
    nrm = [np.zeros(len(q), np.float32) for q in pts]
    mm = m2.MembraneMap(2.0, 2.0, (1024, 1024), np.concatenate(pts).astype(np.float32), np.concatenate(nrm),
                        np.concatenate([np.full(len(q), k, np.int32) for k, q in enumerate(pts)]),
                        np.ones(sum(len(q) for q in pts), np.float32), curves, 1.0, lobes=lobes, floor=0.5,
                        floor_length_a=100.0)
    assert m2.select(mm, 1.0, 300.0).full_index.tolist() == [1, 2]
    assert m2.select(mm, 0.6, 300.0).full_index.tolist() == [1, 2]          # not 0 and 2: the rim once
    assert m2.select(mm, 0.6, 2500.0).full_index.tolist() == []
    curves[2]["length_a"] = 250.0                              # the group too short for the least length
    assert m2.select(mm, 0.6, 300.0).full_index.tolist() == [0, 1]


def test_several_gpus_extract_after_a_membrane_change(proj):
    """Several GPUs: the writer wrote a micrograph, then a membrane change was saved (not applied yet: the running job
    applies it at its next write). The worker's Extract (process_movie_extract -> picks_for_extract) read the table
    then - the picks before the change. It cuts the micrograph as the change makes it: what Extract cuts after the
    change is applied."""
    from concurrent.futures import Future
    from celeris import membranepick as mp
    from celeris import pipeline as pl
    from celeris import pipeline_movie as pm
    prj, mc, _ = proj
    o = _pick(prj, mc, "out4", membrane="outside")
    m0 = int(prj.movies()["id"][0])
    p = prj.picks(o, m0)
    cols = {k: v for k, v in p.items() if k not in ("keep", "threshold")}
    before = int(np.asarray(p["keep"], bool).sum())
    f = Future()
    f.set_result(pm._write_picks(prj, prj.job(o.id), m0, dict(cols), np.asarray(p["keep"], bool),
                                 float(p["threshold"]), pt_rev(prj, o), lambda *a: None))
    mp.set_values(prj, o, dict(membrane_max_a=100.0), start=False)
    assert mp.pending(prj.job(o.id))
    ex = pl.extract_job(prj, prj.job(o.id), pl.ExtractSettings(raw_box=96, box_px=48), label="ex4")
    pm._pick_writes[(o.id, m0)] = (f, pt_rev(prj, o), 0)
    got = pm.process_movie_extract(prj, prj.job(ex.id), m0)
    mp.apply_now(prj, o, log=lambda *x: None)
    after = int(np.asarray(prj.picks(o, m0)["keep"], bool).sum())
    ex2 = pl.extract_job(prj, prj.job(o.id), pl.ExtractSettings(raw_box=96, box_px=48), label="ex5")
    want = pm.process_movie_extract(prj, prj.job(ex2.id), m0)
    assert after > 0 and after != before and got["particles"] == want["particles"], (before, after, got, want)


def pt_rev(prj, job):
    from celeris import pickthreshold as pt
    return pt._rev(prj.job(job.id).params)


def test_threshold_preview_keeps_the_membrane_veto(proj):
    """pickthreshold.preview read the candidates' columns for keep_for without membrane_ok: a Pick job with membrane
    "outside" previewed every vetoed candidate as kept - the preview of its own values counted more picks than the job
    keeps. With the column it equals them."""
    from celeris import pickthreshold as pt
    prj, mc, _ = proj
    o = _pick(prj, mc, "out6", membrane="outside")
    z = prj.table(o, "picks").read(["keep", "membrane_ok"])
    assert (np.asarray(z["membrane_ok"]) == 0).any()
    r = pt.preview(prj, o)
    assert r["new"]["picks"] == r["now"]["picks"], r

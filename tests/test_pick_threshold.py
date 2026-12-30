# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picking thresholds changed on the same job (pickthreshold.py; CPU, ~1 min): a finished Pick no started job used is
re-flagged in place (same job, its catalog rows, summary, Undo back to automatic per micrograph exactly); one an
Extract used refuses until a choice ("here": the Extract keeps its particles; "new": a new Pick job); a running Pick
(following a running MotionCtf, with its Extract in the same process) picks the change up before its next micrograph -
the micrographs before re-flagged, the ones after picked and extracted at the new threshold; a running Extract needs
no choice; a stale update_params of a running job does not put the old threshold back; a table rewrite never shows a
reader fewer rows.

    CELERIS_DEVICE=cpu pytest -q tests/test_pick_threshold.py
"""
import threading
import time

import numpy as np
import pytest

from celeris import gpu
from celeris import pickthreshold as pt
from celeris import pipeline as pl
from celeris.tables import ShardedTable
from test_follow_resume import DIAM, _add_mic, _project, _rows, _running_here, _wait, elsewhere  # noqa: F401

needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


def _picked(tmp_path, n=3, extract=False):
    """A project with n micrographs, a finished MotionCtf and a Pick (blob, automatic threshold) run on them."""
    rng = np.random.default_rng(3)
    prj, mc, ids = _project(tmp_path, n)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    jobs = [pk]
    if extract:
        jobs.append(pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90)))
    pl.run(prj, jobs, log=lambda *a: None)
    return prj, mc, ids, [prj.job(j.id) for j in jobs]


def _kept(prj, pk):
    z = prj.table(pk, "picks").read(["score", "keep"])
    return np.asarray(z["keep"], bool), np.asarray(z["score"]), np.asarray(z["movie"])


def test_update_params_keeps_the_threshold_keys(tmp_path):
    """A job object read before set_params writing its other parameters keeps the newer threshold."""
    prj, mc, ids = _project(tmp_path, 1)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none"))
    stale = prj.job(pk.id)
    prj.update_params(stale, blob_shape="disk")                 # no threshold_rev yet: written whole, as before
    prj.set_params(prj.job(pk.id), threshold=0.4, threshold_rev=1, threshold_history=[{"threshold": None}])
    prj.update_params(stale, figures="all")                     # its old threshold (None) must not come back
    j = prj.job(pk.id)
    assert j.params["threshold"] == 0.4 and j.params["threshold_rev"] == 1 and j.params["figures"] == "all"
    assert stale.params["threshold"] == 0.4                     # (the object is the catalog's now)
    prj.update_params(stale, threshold=0.5)                     # named: written
    assert prj.job(pk.id).params["threshold"] == 0.5 and prj.job(pk.id).params["threshold_rev"] == 1


@needs_device
def test_finished_unused_pick_changes_in_place_and_undo(tmp_path):
    prj, mc, ids, (pk,) = _picked(tmp_path)
    n_jobs = len(prj.jobs())
    keep0, score, mv = _kept(prj, pk)
    assert keep0.any() and "auto_th" in prj.table(pk, "picks").columns
    st = pt.state(prj, pk)
    assert st["mode"] == "here" and st["threshold"] is None and st["previous"] is None
    # about half the picks, and at least every micrograph's own automatic threshold: one threshold over all micrographs
    # keeps fewer only then (a micrograph whose automatic threshold lies above the pooled median gains picks under it)
    auto = np.asarray(prj.table(pk, "picks").read(["auto_th"])["auto_th"], float)
    th = max(float(np.quantile(score[keep0], 0.5)), float(np.nanmax(auto)) + 1e-6)
    r = pt.set_threshold(prj, pk, th)
    assert r["in_place"] and not r["pending"] and r["job"] == pk.name and len(prj.jobs()) == n_jobs
    keep1, _, _ = _kept(prj, pk)
    elig = pt.eligible(prj.job(pk.id), prj.table(pk, "picks").read())
    assert np.array_equal(keep1, elig & (score >= th)) and keep1.sum() < keep0.sum()
    tab = prj.pick_table(pk)
    assert int(tab["n_kept"].sum()) == int(keep1.sum()) and np.allclose(tab["threshold"], th)
    assert prj.summary_of(pk)["picks"] == int(keep1.sum())
    j = prj.job(pk.id)
    assert j.params["threshold"] == th and j.params["threshold_rev"] == 1 and j.params["threshold_applied"]["rev"] == 1
    st = pt.state(prj, j)
    assert st["previous"] == dict(threshold=None, min_ice=0.0) and not st["pending"]
    r = pt.undo(prj, pk)                                        # back to automatic: each micrograph's own again
    keep2, _, _ = _kept(prj, pk)
    assert np.array_equal(keep2, keep0) and prj.job(pk.id).params["threshold"] is None
    assert pt.state(prj, pk)["previous"] is None
    assert int(prj.pick_table(pk)["n_kept"].sum()) == int(keep0.sum())


@needs_device
def test_finished_used_pick_asks_first(tmp_path):
    prj, mc, ids, (pk, ex) = _picked(tmp_path, extract=True)
    n_ptcl = len(prj.particles(ex))
    keep0, score, _ = _kept(prj, pk)
    th = float(np.quantile(score[keep0], 0.7))
    r = pt.set_threshold(prj, pk, th)
    assert r["needs_choice"] and not r["changed"] and [u["name"] for u in r["users"]] == [ex.name]
    assert np.array_equal(_kept(prj, pk)[0], keep0)             # nothing changed yet
    r = pt.set_threshold(prj, pk, th, choice="new")              # on request: a new Pick job
    assert r["new"] and r["job"] != pk.name and prj.job(r["job"]).params["rethreshold_of"] == pk.id
    assert "threshold_rev" not in prj.job(r["job"]).params
    r = pt.set_threshold(prj, pk, th, choice="here")
    assert r["in_place"] and _kept(prj, pk)[0].sum() < keep0.sum()
    assert len(prj.particles(ex)) == n_ptcl                     # the Extract keeps what it cut
    from celeris.jobview import extract_stats
    note = extract_stats(prj, ex)["threshold_note"]
    assert note and "keep the particles" in note


@needs_device
def test_running_extract_needs_no_choice(tmp_path, elsewhere):  # noqa: F811
    prj, mc, ids, (pk, ex) = _picked(tmp_path, extract=True)
    _running_here(prj, ex, elsewhere)                           # (as one following the Pick)
    st = pt.state(prj, pk)
    assert st["mode"] == "here" and st["users"][0]["running"]


@needs_device
def test_running_pick_takes_the_new_threshold(tmp_path, monkeypatch, elsewhere):  # noqa: F811
    """A Pick (and its Extract, one process) beside a MotionCtf running elsewhere; the threshold changed on the page
    after 2 micrographs: the job re-flags those before its next one and picks / extracts the rest at it."""
    monkeypatch.setattr(pl, "FOLLOW_POLL_S", 0.2)
    rng = np.random.default_rng(4)
    prj, mc, ids = _project(tmp_path, 4)
    _running_here(prj, mc, elsewhere)
    for m in ids[:2]:
        _add_mic(prj, mc, m, rng)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    # run_started: as the queue starts it (set_status at its end once wrote back the params it started with)
    prj.update_params(prj.job(pk.id), follow=True, run_started=time.time())
    err = []

    def work():
        try:
            pl.run(prj, [prj.job(pk.id), ex], log=lambda *a: None)
        except Exception as e:                   # noqa: BLE001 - raised in the test's thread below
            err.append(e)
    th_ = threading.Thread(target=work, daemon=True)
    th_.start()
    _wait(lambda: len(_rows(prj, "chunks", ex)) == 2)
    assert prj.job(pk.id).status == "running"
    keep0, score, mv = _kept(prj, pk)
    th = float(np.quantile(score[keep0], 0.5))
    r = pt.set_threshold(prj, pk, th)
    assert r["pending"] and r["in_place"] and pt.state(prj, pk)["mode"] == "running"
    assert np.array_equal(_kept(prj, pk)[0], keep0)             # the running job applies it, not the dashboard
    for m in ids[2:]:
        _add_mic(prj, mc, m, rng)
    _wait(lambda: len(_rows(prj, "chunks", ex)) == 4)
    prj.set_status(prj.job(mc.id), "finished")
    th_.join(60)
    assert not th_.is_alive() and not err, err
    j = prj.job(pk.id)
    assert j.status == "finished" and j.params["threshold_applied"]["rev"] == 1
    assert j.params["threshold_rev"] == 1 and abs(j.params["threshold"] - th) < 1e-9 and pt.state(prj, j)["previous"]
    keep, score, mv = _kept(prj, pk)
    elig = pt.eligible(j, prj.table(pk, "picks").read())
    assert np.array_equal(keep, elig & (score >= th))           # all four micrographs at the new threshold
    tab = prj.pick_table(pk).set_index("movie_id")
    assert np.allclose(tab["threshold"], th)
    for m in ids[2:]:                                           # extracted after the change: the new picks
        with prj._db() as c:
            n = c.execute("SELECT n FROM chunks WHERE job_id=? AND movie_id=?", (ex.id, m)).fetchone()[0]
        assert n == int(tab.loc[m, "n_kept"])
    assert len(prj.jobs("Pick")) == 1


def test_rewrite_is_one_swap_for_a_reader(tmp_path):
    """rewrite replaced each staged micrograph's file in place and swapped the
    shards in with one index save at the end; a reader between the two (its index stamp unchanged) got the staged
    micrographs at the new threshold and the shards' at the old, and a writer killed there left the table that way.
    The staged micrographs go into shards first, so the whole table changes with the one index save."""
    path = str(tmp_path / "t")
    t = ShardedTable(path, shard_size=3)
    for m in range(8):                                           # 2 shards + 2 staged micrographs
        t.append(m, dict(keep=np.ones(10, bool), score=np.arange(10, dtype=np.float32)))
    seen = []

    def fn(cols, mv):
        if not seen and int(mv[0]) == 3:                         # (the second shard: the first part is written)
            seen.append(ShardedTable(path, shard_size=3).read(["keep"])["keep"])
        return dict(cols, keep=np.zeros(len(mv), bool))
    t.rewrite(fn)
    assert seen and len(seen[0]) == 80
    assert seen[0].all() or not seen[0].any(), f"a reader saw {int(seen[0].sum())} of 80 rows at the old keep"
    assert not ShardedTable(path, shard_size=3).read(["keep"])["keep"].any()


def test_rewrite_never_shows_fewer_rows(tmp_path):
    t = ShardedTable(str(tmp_path / "t"), shard_size=3)
    for m in range(8):                                           # 2 shards + 2 staged micrographs
        t.append(m, dict(keep=np.ones(10, bool), score=np.arange(10, dtype=np.float32)))
    seen, stop = [], threading.Event()

    def reader():
        r = ShardedTable(str(tmp_path / "t"), shard_size=3)
        while not stop.is_set():
            seen.append(len(r.read(["keep"])["keep"]))
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    for k in range(20):
        t.rewrite(lambda cols, mv, k=k: dict(cols, keep=np.asarray(cols["score"]) >= k % 10,
                                             auto_th=np.full(len(mv), 1.0, np.float32)))
        time.sleep(0.005)
    stop.set()
    th.join(10)
    assert seen and min(seen) == 80
    z = t.read()
    assert len(z["keep"]) == 80 and np.all(z["auto_th"] == 1.0) and int(z["keep"].sum()) == 8 * 1


@needs_device
def test_reflag_summary_counts_every_micrograph_and_clears_a_manual_threshold(tmp_path):
    """reflag counted micrographs from the picks table's segments, so a micrograph picked with no candidate (a catalog
    row, no table rows) left the summary's micrographs short and picks_per_micrograph high; and back to automatic it
    left a summary threshold (TemplateMatch's key: the micrographs' median) at the last manual value."""
    prj, mc, ids, (pk,) = _picked(tmp_path, n=3)
    m0 = int(prj.pick_table(pk)["movie_id"].iloc[0])
    prj.table(pk, "picks").drop([m0])                          # picked, no candidate: a catalog row alone
    with prj._db() as c:
        c.execute("UPDATE picks SET n_candidates=0, n_kept=0 WHERE job_id=? AND movie_id=?", (pk.id, m0))
    s = dict(prj.summary_of(pk), threshold=0.123)
    prj.write_summary(pk, s)
    keep0, score, _ = _kept(prj, pk)
    pt.set_threshold(prj, pk, float(np.quantile(score, 0.5)))
    s = prj.summary_of(pk)
    assert s["micrographs"] == 3 and s["picks_per_micrograph"] == round(s["picks"] / 3, 1)
    assert s["threshold"] == pytest.approx(float(np.quantile(score, 0.5)))
    pt.undo(prj, pk)
    s = prj.summary_of(pk)
    auto = prj.pick_table(pk)["threshold"].to_numpy(float)
    assert s["micrographs"] == 3
    assert s["threshold"] == pytest.approx(round(float(np.nanmedian(auto[np.isfinite(auto)])), 3), abs=1e-3)


@needs_device
def test_rethreshold_keeps_the_membrane_rule(tmp_path):
    """A new Pick job re-thresholded from one picked with a membrane rule (membrane_ok column: 0 = on a membrane / the
    wrong side) kept those candidates again: pipeline.rethreshold applied inside, noise and region but not
    membrane_ok, which process_movie_pick and pickthreshold.keep_for both apply."""
    prj, mc, ids, (pk,) = _picked(tmp_path, n=2)
    tab = prj.table(pk, "picks")

    def fn(cols, mv):
        out = dict(cols)
        out["membrane_ok"] = (np.arange(len(cols["score"])) % 2).astype(np.float32)
        return out
    tab.rewrite(fn)
    new = pl.rethreshold(prj, pk, threshold=-1e9)
    z = prj.table(new, "picks").read(["keep", "membrane_ok"])
    keep, mok = np.asarray(z["keep"], bool), np.asarray(z["membrane_ok"])
    assert keep.any() and not (keep & (mok <= 0)).any()


@needs_device
def test_several_gpus_extract_cuts_what_the_real_writer_wrote(tmp_path, monkeypatch):
    """With several GPUs a Pick's candidates are written on the writer thread (_write_picks -> job_write, which
    re-flags every micrograph when a change waits). The worker's Extract cut the keep the writer first made: a P(ice)
    limit set while candidates picked without the region column were queued is applied by the re-flag (region values
    computed then), so the table kept fewer picks than Extract cut; a write already done skipped the revision check.
    The real writer runs here; Extract gets the micrograph as the table holds it after the write, and a threshold
    saved after the write is applied to it."""
    from celeris import pipeline_movie as pm
    from celeris import regionview
    from celeris.pipeline_movie import _Writer

    def column_for(project, job, movie_ids, xy_a, diameter_a):   # P(ice) by position (the synthetic micrographs
        return (np.asarray(xy_a)[:, 0] % 997.0 / 997.0).astype(np.float32)   # read 0 everywhere)
    monkeypatch.setattr(regionview, "column_for", column_for)
    prj, mc, ids, (pk,) = _picked(tmp_path)
    m = int(ids[0])
    z = prj.picks(pk, m)
    assert "region" not in z and len(z["score"]) > 5
    cols = {k: v for k, v in z.items() if k not in ("keep", "threshold")}
    keep0 = np.asarray(z["keep"], bool)
    reg = column_for(prj, pk, np.full(len(keep0), m), cols["xy_a"], DIAM)
    lim = float(np.median(reg[keep0]))
    rev0 = pt._rev(prj.job(pk.id).params)
    prj.set_params(prj.job(pk.id), region_filter=True, region_min=lim, threshold_rev=rev0 + 1)   # saved on the page
    key = (pk.id, m)

    def handoff(rev):
        pm._mem_picks.clear()
        pm._pick_writes.clear()
        pm._mem_picks[key] = dict(cols, keep=keep0)
        w = _Writer()
        try:
            f = w.submit(pm._write_picks, prj, prj.job(pk.id), m, dict(cols), keep0, float(z["threshold"]), rev,
                         lambda *a: None)
            pm._pick_writes[key] = (f, rev, None)
            got = pm.picks_for_extract(prj, prj.job(pk.id), m)
            f.result()
        finally:
            w.shutdown()
        return got, np.asarray(prj.picks(pk, m)["keep"], bool)
    got, table = handoff(rev0)                       # the picks made before the limit
    assert table.sum() < keep0.sum() and np.array_equal(got["keep"], table)
    # the write done, then a threshold saved: the handoff applies it to the written micrograph
    th = float(np.quantile(z["score"][table], 0.5))
    rev1 = pt._rev(prj.job(pk.id).params)
    pm._mem_picks.clear()
    pm._pick_writes.clear()
    w = _Writer()
    cols1 = dict(cols, region=reg.astype(np.float32))   # (picked at the new limit: the worker's keep has it)
    f = w.submit(pm._write_picks, prj, prj.job(pk.id), m, dict(cols1), table, float(z["threshold"]), rev1,
                 lambda *a: None)
    f.result()
    w.shutdown()
    prj.set_params(prj.job(pk.id), threshold=th, threshold_rev=rev1 + 1)
    pm._mem_picks[key] = dict(cols1, keep=table)
    pm._pick_writes[key] = (f, rev1, None)
    got = pm.picks_for_extract(prj, prj.job(pk.id), m)
    with pt.lock(prj.job(pk.id)):                     # what the job's next write re-flags the table to
        pt.reflag(prj, prj.job(pk.id))
    want = np.asarray(prj.picks(pk, m)["keep"], bool)
    assert want.any() and not np.array_equal(want, table) and np.array_equal(got["keep"], want)


def test_new_job_route_keeps_the_limits_asked_for(tmp_path):
    """set_threshold(choice="new") resolved max_std / max_mean (the values asked for, else the job's) but called
    pipeline.rethreshold without them: the new Pick job ran at its defaults 2 / 3 - a requested max_std 4 dropped, a
    job's own non-default limits reset."""
    prj, mc, ids, (pk,) = _picked(tmp_path)
    keep0, score, _ = _kept(prj, pk)
    th = float(np.quantile(score[keep0], 0.5))
    r = pt.set_threshold(prj, pk, th, choice="new", max_std=4.0, max_mean=5.0)
    p = prj.job(r["job"]).params
    assert (p["max_std"], p["max_mean"]) == (4.0, 5.0), (p["max_std"], p["max_mean"])
    r = pt.set_threshold(prj, prj.job(r["job"]), th, choice="new")      # (its own limits carried on)
    p = prj.job(r["job"]).params
    assert (p["max_std"], p["max_mean"]) == (4.0, 5.0), (p["max_std"], p["max_mean"])


@needs_device
def test_running_pick_applies_a_saved_rule_to_later_micrographs(tmp_path, monkeypatch, elsewhere):  # noqa: F811
    """A rule (local_std <= q) set on a running Pick: once its revision is applied, the micrographs picked after it
    keep only candidates inside the rule, as the re-flagged ones do (the first keep left the rules out and the
    writer made it again only on a revision change)."""
    monkeypatch.setattr(pl, "FOLLOW_POLL_S", 0.2)
    rng = np.random.default_rng(4)
    prj, mc, ids = _project(tmp_path, 5)
    _running_here(prj, mc, elsewhere)
    for m in ids[:2]:
        _add_mic(prj, mc, m, rng)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    prj.update_params(prj.job(pk.id), follow=True, run_started=time.time())
    err = []

    def work():
        try:
            pl.run(prj, [prj.job(pk.id)], log=lambda *a: None)
        except Exception as e:                   # noqa: BLE001 - raised in the test's thread below
            err.append(e)
    th_ = threading.Thread(target=work, daemon=True)
    th_.start()
    _wait(lambda: len(prj.pick_table(pk)) == 2)
    z = prj.table(pk, "picks").read(["local_std", "keep"])
    q = float(np.quantile(np.asarray(z["local_std"])[np.asarray(z["keep"], bool)], 0.5))
    pt.set_threshold(prj, pk, None, rules=[f"local_std <= {q}"])
    _add_mic(prj, mc, ids[2], rng)                  # the revision is applied with this micrograph
    _wait(lambda: len(prj.pick_table(pk)) == 3)
    _wait(lambda: pt._applied(prj.job(pk.id).params) == 1)
    for m in ids[3:]:                               # picked at the applied revision
        _add_mic(prj, mc, m, rng)
    _wait(lambda: len(prj.pick_table(pk)) == 5)
    prj.set_status(prj.job(mc.id), "finished")
    th_.join(60)
    assert not th_.is_alive() and not err, err
    t = prj.table(pk, "picks").read(["local_std", "keep", "score"])
    keep, std, mv = np.asarray(t["keep"], bool), np.asarray(t["local_std"]), np.asarray(t["movie"])
    later = np.isin(mv, ids[3:])
    assert later.any() and (std[later] > q).any()   # (the rule has candidates to remove there)
    assert not (keep & (std > q)).any()             # every micrograph inside the rule


@needs_device
def test_a_rethreshold_of_a_learned_picker_does_not_pick_new_micrographs_with_blobs(tmp_path):
    """A Pick made by re-thresholding a DeepPick (params learned) holds the network's candidates; Continue with new
    movies ran ordinary Pick on the new micrographs - blob picking (no blob_shape: disk) mixed with learned scores
    under one threshold. It is refused now, and its runner refuses new micrographs."""
    from celeris.scheduler import queue_rerun
    rng = np.random.default_rng(3)
    prj, mc, ids = _project(tmp_path, 3)
    for m in ids[:2]:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    src = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    pl.run(prj, [src], log=lambda *a: None)
    prj.update_params(prj.job(src.id), learned=True)    # (a re-threshold of a DeepPick job is such a Pick)
    new = pl.rethreshold(prj, prj.job(src.id))
    assert prj.job(new.id).params["learned"]
    _add_mic(prj, mc, ids[2], rng)
    with pytest.raises(ValueError, match="learned"):
        queue_rerun(prj, new.id)
    assert prj.job(new.id).status == "finished"
    with pytest.raises(ValueError, match="learned"):
        pl.process_movie_pick(prj, prj.job(new.id), ids[2])
    assert ids[2] not in set(prj.pick_table(prj.job(new.id))["movie_id"])


@needs_device
def test_a_rethreshold_of_a_deeppick_with_automatic_spacing_gets_a_number(tmp_path):
    """A DeepPick's min_dist_frac None (automatic) becomes the spacing it ran with (min_dist_used) in the Pick a
    re-threshold makes: PickSettings needs a number (the Pick's figure on demand computed None x the diameter)."""
    rng = np.random.default_rng(3)
    prj, mc, ids = _project(tmp_path, 2)
    for m in ids:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    src = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    pl.run(prj, [src], log=lambda *a: None)
    prj.update_params(prj.job(src.id), learned=True, min_dist_frac=None, min_dist_used=0.35)   # (as a DeepPick's)
    new = pl.rethreshold(prj, prj.job(src.id))
    p = prj.job(new.id).params
    assert p["min_dist_frac"] == pytest.approx(0.35)
    assert pl.pick_settings_of(p).min_dist_frac == pytest.approx(0.35)


def test_a_queued_extracts_settings_change_keeps_the_box_refusal(tmp_path):
    """change_settings on a queued Extract never calls make: a raw box under the particle (make refuses it) was
    stored, and the job cut boxes clipping every particle. The edit is refused as make refuses it, and so is
    refocus with export."""
    from celeris.scheduler import change_settings
    prj, mc, ids = _project(tmp_path, 1)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM))
    small = 32                                      # (64 A at 2 A/px for a 120 A particle)
    with pytest.raises(ValueError, match="smaller than the particle"):
        pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=small))
    prj.set_status(ex, "queued")
    with pytest.raises(ValueError, match="smaller than the particle"):
        change_settings(prj, ex.id, {"raw_box": str(small)})
    assert prj.job(ex.id).params["raw_box"] != small
    change_settings(prj, ex.id, {"raw_box": "90"})                 # (a box that holds it: changed)
    assert prj.job(ex.id).params["raw_box"] == 90


@needs_device
def test_an_in_place_threshold_redraws_the_finished_jobs_micrographs_csv(tmp_path):
    """reflag rewrote the table, catalog and summary of a finished Pick but left micrographs.csv / overview.png as
    the run wrote them (the numbers of the old threshold)."""
    import pandas as pd
    prj, mc, ids, (pk,) = _picked(tmp_path)
    keep0, score, _ = _kept(prj, pk)
    pt.set_threshold(prj, pk, float(score.max()) + 1.0)          # nothing kept
    csv = pd.read_csv(prj.job(pk.id).find("micrographs.csv"))
    assert keep0.sum() > 0 and int(csv["picks"].sum()) == 0 == int(prj.pick_table(pk)["n_kept"].sum())


@needs_device
def test_a_saved_template_rule_keeps_that_templates_picks_on_later_micrographs(tmp_path):
    """A rule on the template column (template <= 1) saved on a template Pick: the first keep of a later micrograph
    evaluated the rules before the template column was added, so the missing column dropped every candidate. Its keep
    is now the stored-table evaluator's (keep_for) on the same candidates."""
    import mrcfile
    rng = np.random.default_rng(5)
    prj, mc, ids = _project(tmp_path, 3)
    for m in ids[:2]:
        _add_mic(prj, mc, m, rng)
    pl.finish(prj, mc)
    f = str(tmp_path / "classes.mrcs")
    yy, xx = np.mgrid[-16:16, -16:16]
    disk = (xx ** 2 + yy ** 2 < 100).astype(np.float32)
    with mrcfile.new(f) as m:
        m.set_data(np.stack([disk, np.roll(disk, 3, 1)]))
        m.voxel_size = 2 * 2.0
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False, template_file=f))
    pl.run(prj, [pk], log=lambda *a: None)
    pt.set_threshold(prj, prj.job(pk.id), None, rules=["template <= 1"])
    _add_mic(prj, mc, ids[2], rng)
    pl.process_movie_pick(prj, prj.job(pk.id), ids[2])
    z = prj.picks(prj.job(pk.id), ids[2])
    want, _ = pt.keep_for(prj.job(pk.id), prj.job(pk.id).params, pt.rule_values(prj, prj.job(pk.id), dict(
        {k: v for k, v in z.items()}, movie=np.full(len(z["score"]), ids[2])), prj.job(pk.id).params),
        float(np.asarray(z["auto_th"])[0]))
    assert want.any() and np.array_equal(np.asarray(z["keep"], bool), want)
    assert (np.asarray(z["template"])[np.asarray(z["keep"], bool)] <= 1).all()


def test_a_filamentnet_threshold_change_recounts_its_filaments(tmp_path):
    """A FilamentNet's summary counts its kept filaments (the job list: "N segments · M filaments"). A threshold
    raised above its only filament's score re-flagged the segments and micrographs and left the filament count:
    "0 segments · 1 filaments". The count is made again from the kept (micrograph, filament) pairs."""
    from celeris import filamentnet
    rng = np.random.default_rng(4)
    prj, mc, ids = _project(tmp_path, 1)
    _add_mic(prj, mc, ids[0], rng)
    pl.finish(prj, mc)
    fn = prj.new_job("FilamentNet", dict(micrographs=mc.id, threshold=0.3), [prj.job(mc.id)], "fn")
    xy = np.array([[200.0, 200.0], [230.0, 200.0], [260.0, 200.0]])
    prj.add_picks(fn, ids[0], dict(xy_a=xy, score=np.full(3, 0.4), filament_id=np.zeros(3)), np.ones(3, bool), 0.3)
    prj.table(fn, "picks").close()
    prj.set_status(fn, "finished", dict(micrographs=1, candidates=3, picks=3, filaments=1))
    assert filamentnet.key(prj.summary_of(prj.job(fn.id))) == "3 segments · 1 filaments"
    pt.set_threshold(prj, fn, 0.5)
    s = prj.summary_of(prj.job(fn.id))
    assert s["picks"] == 0 and s["filaments"] == 0, s


def test_a_new_job_threshold_keeps_a_filamentnet_contamination_limit(tmp_path):
    """A FilamentNet run with max_mean 0.5 keeps a filament with |local mean| 1 out, also after Apply here. Apply as a
    new job called the copy with its default max_mean 3 and brought it back. The copy now carries the job's limit."""
    rng = np.random.default_rng(5)
    prj, mc, ids = _project(tmp_path, 1)
    _add_mic(prj, mc, ids[0], rng)
    pl.finish(prj, mc)
    fn = prj.new_job("FilamentNet", dict(micrographs=mc.id, threshold=0.3, max_mean=0.5, filament_width_a=100.0,
                                         filament_step_a=50.0, diameter_a=100.0), [prj.job(mc.id)], "fn")
    xy = np.array([[200.0, 200.0], [250.0, 200.0], [200.0, 600.0], [250.0, 600.0]])
    prj.add_picks(fn, ids[0], dict(xy_a=xy, score=np.full(4, 0.4), filament_id=np.array([0, 0, 1, 1]),
                                   local_std=np.ones(4), local_mean=np.array([0.1, 0.1, 1.0, 1.0])),
                  np.array([True, True, False, False]), 0.3)
    prj.table(fn, "picks").close()
    prj.set_status(fn, "finished", dict(micrographs=1, candidates=4, picks=2, filaments=1))
    out = pt.set_threshold(prj, fn, 0.35, choice="new")
    nj = prj.job(out["job"])
    kept = np.asarray(prj.table(nj, "picks").read(["keep"])["keep"], bool)
    assert nj.params["max_mean"] == 0.5 and kept.tolist() == [True, True, False, False], (nj.params["max_mean"], kept)

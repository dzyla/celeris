# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data-safety regression tests, TemplateMatch's tables:
- final_picks keeps two picks at one pixel at other depths (ghost_any_xy_a 0: jobs of settings version < 5, or
  set so); both were written with one uid (the position to 0.1 A), and wherever poses are matched by uid (match_rows:
  Reconstruct, Refine3D at the TemplateMatch poses) the second took the first's pose and defocus. A
  micrograph's picks sharing a uid keep only the best (tm2d.write_micrograph / one_per_uid).
- ShardedTable.rewrite (the dashboard's re-flag after a threshold change) saves an index built when it started;
  a TemplateMatch micrograph written meanwhile (its append merging staged micrographs into a shard) was dropped from
  the index and its staged files removed: the micrograph's picks were gone. TemplateMatch now writes each micrograph
  and closes its tables under pickthreshold.lock, as Pick / DeepPick / FilamentNet do.

    CELERIS_DEVICE=cpu pytest -q tests/test_datasafety_tm_uids.py
"""
import os
import threading

import numpy as np
import pytest

from celeris import pickthreshold, tm2d
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris import project as project_mod
from celeris.project import Project, particle_uids
from celeris.tables import ShardedTable


def _tm_project(tmp_path, apix=1.0, H=480, W=480, n_mics=1):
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
    tj = prj.new_job("TemplateMatch", dict(micrographs=mc.id, sym="C1", diameter_a=60.0, min_dist_frac=0.4,
                                           ghost_any_xy_a=0.0), [mc], "tm")
    return prj, mc, tj, mids


def _result(xy, z, rot, dz):
    n = len(xy)
    return dict(xy_a=np.asarray(xy, np.float64), z=np.asarray(z, np.float64), local_std=np.ones(n), mean=np.zeros(n),
                cc=np.ones(n), rot=np.asarray(rot, np.float64), tilt=np.zeros(n), psi=np.zeros(n),
                dz=np.asarray(dz, np.float64), ctf=(12000.0, 12000.0, 0.0), threshold=7.0)


@pytest.mark.parametrize("basis, old_tail", [
    ({"sieve_basis": 42, "sieve_share": 0.98006}, ""),
    ({"sieve_basis": 42, "sieve_share": 0.98006}, '{"stem":"mov_000",'),
    ({}, '{"stem":"mov_000","sieve_basis":99,"sieve_share":0.99}\n'),
], ids=["first-write", "partial-record", "retry-without-basis"])
def test_resume_preserves_sieve_basis_after_picks_are_written(tmp_path, monkeypatch, basis, old_tail):
    prj, mc, _, (mid,) = _tm_project(tmp_path, H=64, W=64)
    mp = str(tmp_path / "template.mrc")
    vol = np.zeros((24, 24, 24), np.float32)
    vol[10:13, 8:15, 7:17] = 1.0
    prj.write_mrc(mp, vol, 1.0, "float32")
    s = tm2d.TemplateMatchSettings(template_file=mp, diameter_a=20.0, angle_step=30.0, psi_step=30.0,
                                   sieve_step=30.0, defocus_range_a=0.0, figures="none",
                                   threshold_by="z", decoy_share=0.0)
    job = tm2d.templatematch_job(prj, mc, None, s)
    if old_tail:
        with open(job.out("tm_mics.jsonl"), "w", encoding="utf-8") as fh:
            fh.write(old_tail)
    searches = []

    def search(self, *args, **kwargs):
        searches.append(mid)
        return dict(_result([(25.0, 25.0)], [9.0], [0.0], [0.0]), n_sites=1, seconds={"total": 0.5},
                    **basis)

    write = tm2d.write_micrograph

    def stop_after_picks(project, job, movie, result, **kwargs):
        write(project, job, movie, result, **kwargs)
        raise RuntimeError("interrupted after writing the picks")

    monkeypatch.setattr(tm2d.Search, "run", search)
    with monkeypatch.context() as interrupted:
        interrupted.setattr(tm2d, "write_micrograph", stop_after_picks)
        with pytest.raises(RuntimeError, match="interrupted after writing the picks"):
            tm2d.run_templatematch(prj, job)
    assert prj.done(job, mid)

    tm2d.run_templatematch(prj, job)
    assert searches == [mid]
    copy = tm2d.rethreshold(prj, job, 10.0)
    stem = prj.movie(mid)["stem"]
    for result_job, n_kept in [(job, 1), (copy, 0)]:
        row = tm2d.mic_records(result_job).get(stem, {})
        assert {k: row[k] for k in ("sieve_basis", "sieve_share") if k in row} == basis
        assert row["picks"] == n_kept


@pytest.mark.parametrize("after_poses", [False, True])
def test_interrupted_pose_write_leaves_no_completed_micrograph(tmp_path, monkeypatch, after_poses):
    prj, _, job, (mid,) = _tm_project(tmp_path, H=64, W=64)
    result = _result([(25., 25.)], [9.], [12.], [0.])
    append = ShardedTable.append

    def interrupt(table, movie, cols, **kwargs):
        if os.path.basename(table.path) != "particles":
            return append(table, movie, cols, **kwargs)
        if after_poses:
            append(table, movie, cols, **kwargs)
        raise OSError("interrupted pose write")

    with monkeypatch.context() as patch:
        patch.setattr(ShardedTable, "append", interrupt)
        with pytest.raises(OSError, match="interrupted pose write"):
            tm2d.write_micrograph(prj, job, mid, result)
    assert not prj.done(job, mid)
    assert pl.verify_tail(prj, job)["orphans"] == 1
    assert not prj.table(job, "picks").movies() and not prj.table(job, "particles").movies()
    tm2d.write_micrograph(prj, job, mid, result)
    assert prj.done(job, mid) and pl.verify_tail(prj, job)["kept"] == 1
    assert prj.table(job, "particles").read()["rot"].tolist() == [12.]


@pytest.mark.parametrize("missing", ["picks", "particles"])
def test_resume_forgets_both_tables_if_one_is_incomplete(tmp_path, missing):
    prj, _, job, (mid,) = _tm_project(tmp_path, H=64, W=64)
    tm2d.write_micrograph(prj, job, mid, _result([(25., 25.)], [9.], [12.], [0.]))
    prj.table(job, missing).drop([mid])
    assert pl.verify_tail(prj, job, dry=True)["redone_ids"] == [mid]
    assert prj.done(job, mid)
    assert pl.verify_tail(prj, job)["redone_ids"] == [mid]
    assert not prj.done(job, mid)
    assert not prj.table(job, "picks").movies() and not prj.table(job, "particles").movies()


def test_two_picks_at_one_pixel_do_not_share_a_uid(tmp_path):
    prj, mc, tj, (mid,) = _tm_project(tmp_path)
    xy = [(100.0, 100.0), (240.0, 240.0), (240.02, 239.98), (380.0, 380.0)]     # picks 1 and 2: one pixel, 2 depths
    r = _result(xy, z=[9.0, 8.5, 9.5, 8.0], rot=[10.0, 20.0, 170.0, 40.0], dz=[0.0, -300.0, 400.0, 0.0])
    fp = prj.movie(mid)["fingerprint"]
    u = particle_uids(fp, np.asarray(xy, np.float32))
    assert u[1] == u[2]                                     # the case this test is about
    keep = tm2d.write_micrograph(prj, prj.job(tj.id), mid, r)
    tm2d.close_tables(prj, prj.job(tj.id))
    prj.set_status(tj, "finished", dict(picks=int(keep.sum())))
    t = prj.table(tj, "particles").read()
    assert len(np.unique(t["uid"])) == len(t["uid"]), f"uids {t['uid']}: one uid for two picks"
    assert len(keep) == len(r["z"]) == 3 and r["ghosts_uid"] == 1     # r cut to what was written (the caller's arrays)
    assert tm2d.mic_record("m", r, keep, 1.0)["ghosts_uid"] == 1         # in tm_mics.jsonl's line (the page)
    assert "sieve_basis" not in tm2d.mic_record("m", r, keep, 1.0)              # no low-rank sieve: no basis numbers
    rb = dict(r, sieve_basis=1428, sieve_share=0.98006)
    assert {k: tm2d.mic_record("m", rb, keep, 1.0)[k] for k in tm2d.BASIS_KEYS} == dict(sieve_basis=1428,
                                                                                        sieve_share=0.98006)
    i = int(np.flatnonzero(t["uid"] == u[1])[0])
    assert np.isclose(t["rot"][i], 170.0) and np.isclose(t["defocus_u"][i], 12400.0)   # the better pick's pose / depth
    picks = prj.table(tj, "picks").read()
    assert len(picks["score"]) == 3 and len(t["uid"]) == 3          # the picks and poses tables row for row
    ex = pl.extract_job(prj, prj.job(tj.id), pl.ExtractSettings(raw_box=64))
    pl.run(prj, [ex])
    p = prj.particles(ex)
    assert len(p) == 3 and p["uid"].is_unique
    assert set(p["uid"]) == set(t["uid"])                   # Extract hashes the same uids from the same positions


def test_a_reflag_meanwhile_does_not_lose_a_written_micrograph(tmp_path, monkeypatch):
    """The dashboard re-flags the job's tables (rewrite, under the job's threshold lock) while the job writes its next
    micrograph, whose append merges the staged micrographs into a shard (shard size 1 here: every append)."""
    monkeypatch.setattr(project_mod, "ShardedTable", lambda path, shard_size=1: ShardedTable(path, shard_size))
    prj, mc, tj, mids = _tm_project(tmp_path, n_mics=2)
    job = prj.job(tj.id)
    tm2d.write_micrograph(prj, job, mids[0], _result([(100.0, 100.0), (300.0, 300.0)], [9.0, 8.0], [0.0, 0.0],
                                                     [0.0, 0.0]))
    in_rewrite, written = threading.Event(), threading.Event()

    def reflag():                                           # (pickthreshold.reflag's table rewrite, as the dashboard)
        def fn(cols, mv):
            in_rewrite.set()
            written.wait(2.0)                               # the job's write happens here (unguarded) or waits (guarded)
            return dict(cols)
        with pickthreshold.lock(prj.job(tj.id)):
            prj.table(tj, "picks").rewrite(fn)
    a = threading.Thread(target=reflag)
    a.start()
    assert in_rewrite.wait(10)

    def write():
        tm2d.write_micrograph(prj, prj.job(tj.id), mids[1], _result([(200.0, 200.0)], [9.0], [0.0], [0.0]))
        written.set()
    b = threading.Thread(target=write)
    b.start()
    a.join(20)
    b.join(20)
    assert not a.is_alive() and not b.is_alive()
    got = prj.table(tj, "picks").read(["score"])
    assert sorted(set(int(m) for m in got["movie"])) == sorted(mids), \
        f"micrograph {mids[1]} lost: the table holds movies {sorted(set(int(m) for m in got['movie']))}"
    assert len(got["score"]) == 3


def test_a_threshold_changed_while_it_runs_holds_for_every_later_micrograph(tmp_path):
    """write_micrograph re-flagged when a change was pending (marking it applied), but the
    micrographs after that were written at the search's threshold, and the end's catch_up found nothing pending:
    micrograph 3 kept its z = 8 pick at threshold 9 for good. Now each micrograph searched before a change is kept
    under the parameters at its write (pickthreshold.keep_for), as Pick's job_write does."""
    from celeris import pickthreshold as pt
    prj, mc, tj, mids = _tm_project(tmp_path, n_mics=3)
    prj.set_status(prj.job(tj.id), "running")
    res = lambda: dict(_result([(100.0, 100.0), (300.0, 300.0)], [9.5, 8.0], [0.0, 0.0], [0.0, 0.0]), threshold_rev=0)
    tm2d.write_micrograph(prj, prj.job(tj.id), mids[0], res())
    j = prj.job(tj.id)
    prj.set_params(j, threshold=9.0, threshold_rev=pt._rev(j.params) + 1)          # the page, while it runs
    k2 = tm2d.write_micrograph(prj, prj.job(tj.id), mids[1], res())
    k3 = tm2d.write_micrograph(prj, prj.job(tj.id), mids[2], res())
    assert list(k2) == list(k3) == [True, False]
    tm2d.close_tables(prj, prj.job(tj.id))
    pt.catch_up(prj, prj.job(tj.id))
    for m in mids:
        assert list(np.asarray(prj.picks(prj.job(tj.id), m)["keep"], bool)) == [True, False], m
    pp = prj.table(tj, "particles").read(["keep"])
    assert list(np.asarray(pp["keep"], bool)) == [True, False] * 3
    assert list(prj.pick_table(tj)["n_kept"]) == [1, 1, 1] and np.allclose(prj.pick_table(tj)["threshold"], 9.0)
    prj.set_status(tj, "finished", dict(picks=3))
    ex = pl.extract_job(prj, prj.job(tj.id), pl.ExtractSettings(raw_box=64))
    pl.run(prj, [ex])
    assert len(prj.particles(ex)) == 3


def test_a_p_ice_limit_and_rules_set_while_it_runs_hold_for_later_micrographs(tmp_path, monkeypatch):
    """write_micrograph gave keep_for its columns without "region", and keep_for applies
    a P(ice) limit only where that column is: a region limit set on the page during a run left every later
    micrograph's picks kept for good (nothing pending; a later re-flag dropped them). The values now come from
    pickthreshold.rule_values, as reflag reads them. Here P(ice) is 1 left of x = 250 A, 0.5 right of it; the page
    sets threshold 7, P(ice) >= 0.99 and the rule score <= 9 after micrograph 1."""
    from celeris import pickthreshold as pt
    from celeris import regionview

    def ice(project, job, movie_ids, xy_a, diameter_a):
        return np.where(np.asarray(xy_a)[:, 0] < 250.0, 1.0, 0.5).astype(np.float32)
    monkeypatch.setattr(regionview, "column_for", ice)
    prj, mc, tj, mids = _tm_project(tmp_path, n_mics=3)
    prj.set_status(prj.job(tj.id), "running")
    xy, zs = [(100.0, 100.0), (150.0, 300.0), (300.0, 100.0), (350.0, 300.0)], [9.5, 8.0, 8.0, 7.5]
    res = lambda: dict(_result(xy, zs, [0.0] * 4, [0.0] * 4), threshold_rev=0)
    tm2d.write_micrograph(prj, prj.job(tj.id), mids[0], res())
    j = prj.job(tj.id)
    prj.set_params(j, threshold=7.0, region_filter=True, region_min=0.99, rules=["score <= 9"],
                   threshold_rev=pt._rev(j.params) + 1)
    want = [False, True, False, False]
    for m in mids[1:]:
        assert list(tm2d.write_micrograph(prj, prj.job(tj.id), m, res())) == want
    tm2d.close_tables(prj, prj.job(tj.id))
    assert not pt.pending(prj.job(tj.id))
    for m in mids:
        assert list(np.asarray(prj.picks(prj.job(tj.id), m)["keep"], bool)) == want, m
    assert list(np.asarray(prj.table(tj, "particles").read(["keep"])["keep"], bool)) == want * 3
    j = prj.job(tj.id)                                  # a re-flag now agrees with what was written
    prj.set_params(j, threshold_rev=pt._rev(j.params) + 1)
    with pt.lock(prj.job(tj.id)):
        pt.reflag(prj, prj.job(tj.id))
    for m in mids:
        assert list(np.asarray(prj.picks(prj.job(tj.id), m)["keep"], bool)) == want, m
    prj.set_status(tj, "finished", dict(picks=3))
    ex = pl.extract_job(prj, prj.job(tj.id), pl.ExtractSettings(raw_box=64))
    pl.run(prj, [ex])
    assert len(prj.particles(ex)) == 3


def test_a_reflag_error_does_not_end_the_run(tmp_path, monkeypatch):
    """The in-run re-flag fails (a catalog busy past BUSY_S, say): the micrograph is written, the error logged, and
    the change stays pending for the end's catch_up."""
    from celeris import pickthreshold as pt
    prj, mc, tj, mids = _tm_project(tmp_path, n_mics=2)
    tm2d.write_micrograph(prj, prj.job(tj.id), mids[0], _result([(100.0, 100.0)], [8.0], [0.0], [0.0]))
    j = prj.job(tj.id)
    prj.set_params(j, threshold=9.0, threshold_rev=pt._rev(j.params) + 1)

    def broken(*a, **k):
        raise RuntimeError("catalog busy")
    monkeypatch.setattr(pt, "reflag", broken)
    said = []
    k = tm2d.write_micrograph(prj, prj.job(tj.id), mids[1], _result([(100.0, 100.0)], [8.0], [0.0], [0.0]),
                              log=said.append)
    assert list(k) == [False] and said and "catalog busy" in said[0] and pt.pending(prj.job(tj.id))
    monkeypatch.undo()
    tm2d.close_tables(prj, prj.job(tj.id))
    pt.catch_up(prj, prj.job(tj.id))
    assert not np.asarray(prj.picks(prj.job(tj.id), mids[0])["keep"], bool).any()


def test_a_run_follows_a_threshold_changed_after_its_first_micrograph(tmp_path, monkeypatch):
    """The whole job (run_templatematch on three copies of one simulated micrograph): the threshold is raised on the
    page after the first micrograph is written, between the weakest and the strongest pick. The picks and poses
    tables, the summary, live.json, tm_mics.jsonl and an Extract all hold the new threshold on every micrograph."""
    import json
    import mrcfile
    import torch
    from celeris import pickthreshold as pt
    from celeris.abinitio import euler_to_matrix
    from celeris.engine import Optics
    from test_tm2d import atoms_map, simulate
    apix, H, W = 1.5, 480, 480
    vol = atoms_map()
    mp = str(tmp_path / "template.mrc")
    with mrcfile.new(mp) as f:
        f.set_data(vol.astype(np.float32))
        f.voxel_size = apix
    rng = np.random.default_rng(4)
    prj = Project(str(tmp_path / "prj"))
    files = []
    for i in range(3):
        f = tmp_path / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(rng.bytes(4096))
        files.append(str(f))
    imp = prj.import_movies(files)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, dose_total=40, kv=300.0, cs_mm=2.7, amp_contrast=0.07,
                                                   figures="none"))
    xy = [(x, y) for y in (90, 240, 390) for x in (90, 240, 390)]
    A = euler_to_matrix(torch.tensor(rng.uniform(-180, 180, 9)),
                        torch.tensor(np.degrees(np.arccos(rng.uniform(-1, 1, 9)))), torch.tensor(rng.uniform(-180, 180, 9)))
    img = simulate(vol, apix, A, xy, np.zeros(9), H, W, Optics(300.0, 2.7, 0.07), 12000.0, noise=0.6).cpu().numpy()
    mids = [int(m) for m in prj.movies()["id"]]
    for mid in mids:
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, img, apix, "float32")
        prj.add_micrograph(mc, mid, path, apix, img.shape, pp.CTFFit(12000.0, 12000.0, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    s = tm2d.TemplateMatchSettings(template_file=mp, res_a=5.0, angle_step=8.0, psi_step=8.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, sieve_res_a=6.0, sieve_step=10.0, sieve_z=3.0,
                                   diameter_a=60.0, template_box_a=80.0, min_dist_frac=1.5, site_radius=3,
                                   false_positives=0.01, prescreen_z=0.0, figures="none",
                                   threshold_by="z", decoy_share=0.0)    # (z mechanics: no decoys)
    tj = tm2d.templatematch_job(prj, mc, None, s)
    real, new = tm2d.write_micrograph, {}

    def write(project, job, m, r, **kw):
        keep = real(project, job, m, r, **kw)
        if not new:                                  # after the first micrograph: the page raises the threshold
            zk = np.sort(np.asarray(r["z"])[keep])
            assert len(zk) >= 3
            new["th"] = float(zk[len(zk) // 2]) - 1e-4
            j = project.job(job.id)
            project.set_params(j, threshold=new["th"], threshold_rev=pt._rev(j.params) + 1)
        return keep
    monkeypatch.setattr(tm2d, "write_micrograph", write)
    summ = tm2d.run_templatematch(prj, tj)
    th = new["th"]
    n_each = []
    for m in mids:
        z = prj.picks(tj, m)
        k = np.asarray(z["keep"], bool)
        assert np.array_equal(k, np.asarray(z["score"]) >= th), (m, z["score"], k)
        n_each.append(int(k.sum()))
    assert len(set(n_each)) == 1 and 0 < n_each[0]
    pt_ = prj.table(tj, "particles").read(["keep", "fit"])
    assert np.array_equal(np.asarray(pt_["keep"], bool), np.asarray(pt_["fit"]) >= th)
    summ = prj.summary_of(tj)
    assert summ["picks"] == sum(n_each) and not pt.pending(prj.job(tj.id))
    recs = tm2d.mic_records(prj.job(tj.id))
    assert [recs[prj.movie(m)["stem"]]["picks"] for m in mids] == n_each
    assert all(abs(recs[prj.movie(m)["stem"]]["threshold"] - th) < 2e-3 for m in mids)
    # made visible: same-uid drops counted per micrograph (kept through the re-flag's rewrite) and in total
    assert all(recs[prj.movie(m)["stem"]].get("ghosts_uid") == 0 for m in mids)
    assert summ.get("same_uid_dropped") == 0
    with open(os.path.join(prj.job(tj.id).path, "live.json"), encoding="utf-8") as fh:
        lv = json.load(fh)
    assert lv["picks"] == sum(n_each) and sum(lv["z_kept"]) == sum(n_each) and abs(lv["threshold"] - th) < 2e-3
    ex = pl.extract_job(prj, prj.job(tj.id), pl.ExtractSettings(raw_box=64))
    pl.run(prj, [ex])
    assert len(prj.particles(ex)) == sum(n_each)


def test_compressed_tm_saves_poses_and_sieve_basis_when_diagnostic_is_unwritable(tmp_path):
    from celeris import micview

    prj, _, job, (mid,) = _tm_project(tmp_path, H=64, W=64)
    result = dict(_result([(25., 25.)], [9.], [12.], [0.]), n_sites=1, seconds={"total": 0.5},
                  sieve_basis=42, sieve_share=0.98006)
    os.mkdir(job.out("tm_mics.jsonl"))
    keep = tm2d.write_micrograph(prj, job, mid, result, record_before_done=True)

    assert keep.tolist() == [True]
    assert prj.done(job, mid)
    assert prj.table(job, "particles").read()["rot"].tolist() == [12.]
    stem = prj.movie(mid)["stem"]
    record = micview._tm_records(job)[stem]
    assert (record["sieve_basis"], record["sieve_share"]) == (42, 0.98006)
    prj.set_status(job, "finished", {"picks": 1})
    assert pickthreshold.set_threshold(prj, job, 10.0)["applied"]["picks"] == 0
    record = micview._tm_records(job)[stem]
    assert record["picks"] == 0 and record["sieve_basis"] == 42


def test_an_unreadable_micrograph_sidecar_keeps_the_jsonl_record(tmp_path):
    """One empty or broken per-micrograph result file must not stop resume or finalisation: its jsonl record stands,
    the other sidecars are read."""
    import json
    from types import SimpleNamespace
    root = tmp_path / "job"
    folder = root / tm2d.MIC_RESULT_DIR
    folder.mkdir(parents=True)
    (root / "tm_mics.jsonl").write_text(json.dumps({"stem": "a", "n": 3}) + "\n")
    (folder / "1.json").write_text("")                                      # cut short
    (folder / "2.json").write_text(json.dumps({"stem": "b", "n": 5}))
    (folder / "3.json").write_text(json.dumps({"no_stem": 1}))

    def find(name):
        p = root / name
        return str(p) if p.exists() else None
    recs = tm2d.mic_records(SimpleNamespace(find=find, path=str(root)))
    assert recs == {"a": {"stem": "a", "n": 3}, "b": {"stem": "b", "n": 5}}


def test_a_sidecar_with_a_bad_field_does_not_replace_the_jsonl_record(tmp_path):
    """A parseable sidecar whose counts are not integers (ghosts "x", picks -1) keeps the jsonl record, and the
    summary's int() over the records cannot fail on it."""
    import json
    from types import SimpleNamespace
    root = tmp_path / "job"
    folder = root / tm2d.MIC_RESULT_DIR
    folder.mkdir(parents=True)
    (root / "tm_mics.jsonl").write_text(json.dumps({"stem": "a", "picks": 3, "ghosts": 1}) + "\n"
                                        + json.dumps({"stem": "c", "picks": 2, "ghosts": "2"}) + "\n")
    (folder / "1.json").write_text(json.dumps({"stem": "a", "picks": 4, "ghosts": "x"}))
    (folder / "2.json").write_text(json.dumps({"stem": "b", "picks": -1}))
    (folder / "3.json").write_text(json.dumps({"stem": "d", "picks": 5, "ghosts": 0, "threshold": 7.5}))

    def find(name):
        p = root / name
        return str(p) if p.exists() else None
    recs = tm2d.mic_records(SimpleNamespace(find=find, path=str(root)))
    assert recs == {"a": {"stem": "a", "picks": 3, "ghosts": 1}, "d": {"stem": "d", "picks": 5, "ghosts": 0, "threshold": 7.5}}
    assert sum(int(r.get("ghosts") or 0) for r in recs.values()) == 1


def test_statistics_rebuilt_from_saved_picks_when_both_records_are_unusable(tmp_path):
    """A micrograph whose sidecar and jsonl line are both unusable keeps the statistics its saved picks hold (picks,
    candidates, threshold, z median, depth plane), marked rebuilt; a usable record is kept as it is."""
    import json
    from types import SimpleNamespace
    import pandas as pd
    root = tmp_path / "job"
    folder = root / tm2d.MIC_RESULT_DIR
    folder.mkdir(parents=True)
    (root / "tm_mics.jsonl").write_text(json.dumps({"stem": "a", "picks": 3}) + "\n" + "{cut short\n")
    (folder / "2.json").write_text("")
    rng = np.random.default_rng(0)
    n = 30
    xy = rng.uniform(0, 2000, (n, 2))
    dz = 0.05 * xy[:, 0] + rng.normal(0, 5, n)
    keep = np.arange(n) < 20
    picks = {2: dict(xy_a=xy, score=np.linspace(8, 12, n), defocus_offset=dz, keep=keep)}
    prj = SimpleNamespace(
        pick_table=lambda job: pd.DataFrame(dict(movie_id=[1, 2], stem=["a", "b"], threshold=[7.5, 7.7])),
        picks=lambda job, m: picks[m])

    def find(name):
        p = root / name
        return str(p) if p.exists() else None
    recs = tm2d.records_rebuilt(prj, SimpleNamespace(find=find, path=str(root)))
    assert recs["a"] == {"stem": "a", "picks": 3}
    b = recs["b"]
    assert b["rebuilt"] and b["picks"] == 20 and b["candidates"] == n and b["threshold"] == 7.7
    assert b["z_median"] == pytest.approx(float(np.median(np.linspace(8, 12, n)[keep])), abs=0.01)
    assert b["ice_tilt_deg"] is not None and b["depth_spread_a"] is not None
    assert "ghosts" not in b and "seconds" not in b


def test_rebuilt_statistics_skip_non_finite_picks_and_keep_the_counts(tmp_path):
    """One kept pick with a non-finite coordinate or depth among 12: the depth fit uses the finite ones, the counts
    stay those saved."""
    from types import SimpleNamespace
    import pandas as pd
    root = tmp_path / "job"
    root.mkdir()
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 2000, (14, 2))
    dz = 0.05 * xy[:, 0] + rng.normal(0, 5, 14)
    xy[3, 0] = np.nan
    dz[5] = np.inf
    keep = np.arange(14) < 12
    prj = SimpleNamespace(pick_table=lambda job: pd.DataFrame(dict(movie_id=[1], stem=["a"], threshold=[7.0])),
                          picks=lambda job, m: dict(xy_a=xy, score=np.linspace(8, 9, 14), defocus_offset=dz, keep=keep))
    recs = tm2d.records_rebuilt(prj, SimpleNamespace(find=lambda name: None, path=str(root)))
    a = recs["a"]
    assert a["picks"] == 12 and a["candidates"] == 14 and a["rebuilt"]
    assert all(v is None or np.isfinite(v) for k, v in a.items() if isinstance(v, float))

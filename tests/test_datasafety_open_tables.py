# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data safety: a ShardedTable column that only some parts hold read as ZEROS in the others
(tables.py _iter / flush: np.zeros of the column's dtype). For a float column whose "not known" value is NaN that is a
wrong value, not a missing one. A Pick job made before `auto_th` existed (each micrograph's automatic threshold, kept
per candidate) and resumed / continued Live with today's code: the new micrographs add the column, the
old ones read auto_th = 0.0, and the next re-flag with an automatic threshold (Undo back to automatic, or a change of
the P(ice) limit only) kept every candidate scoring >= 0 on the old micrographs - and wrote those zeros into the
table for good. The same held for `region` (old micrographs read P(ice) 0: every candidate dropped under a P(ice)
limit). A missing float column reads NaN (integers and booleans 0 / False: tables._missing), in staged
parts, in shards and after a flush merges them; such a micrograph has no stored automatic threshold, and the re-flag
keeps it by the job's own automatic rule (a blob's: the score histogram's mode) - never by the catalog's threshold,
which may be a fixed one applied since (pickthreshold module docstring).
Readers of such columns: Project.particles gives a row without its own CTF its micrograph's, pipeline.rethreshold
reads NaN noise_ok as no floor and makes NaN region values (as pickthreshold.keep_for / reflag), and the pages' JSON
sends NaN as null (Starlette refuses NaN). The tests failed on the code as it was reviewed. CPU only.

    pytest -q tests/test_datasafety_open_tables.py
"""
import os
import pytest
import sys
import numpy as np

from celeris import pickthreshold
from celeris.project import Project


def _mic(rng, n=200):
    sc = np.concatenate([rng.normal(0.2, 0.05, n - 20), rng.normal(0.8, 0.05, 20)]).astype(np.float32)
    return dict(xy_a=rng.uniform(0, 4000, (n, 2)), score=sc, local_std=np.zeros(n, np.float32),
                local_mean=np.zeros(n, np.float32), inside=np.ones(n, np.float32))


def test_an_old_micrograph_without_auto_th_keeps_its_own_automatic_rule(tmp_path):
    from celeris import picking as pk
    rng = np.random.default_rng(0)
    prj = Project(str(tmp_path / "P"))
    pick = prj.new_job("Pick", dict(threshold=None, diameter_a=150.0), [], "old")
    with prj._db() as c:
        for m in (1, 2):
            c.execute("INSERT INTO movies (id, path, stem, subdir, fingerprint, import_job, added) VALUES (?,?,?,?,?,?,?)",
                      (m, f"movies/m{m}.tiff", f"m{m}", "", f"f{m}", None, 0.0))
    old = _mic(rng)                                        # picked before auto_th existed: automatic, kept >= 0.6
    keep_old = old["score"] >= 0.6
    prj.add_picks(pick, 1, old, keep_old, 0.6)
    new = _mic(rng)                                        # picked after a resume with today's code: auto_th stored
    new["auto_th"] = np.full(len(new["score"]), 0.6, np.float32)
    prj.add_picks(pick, 2, new, new["score"] >= 0.6, 0.6)
    prj.set_status(pick, "finished", {})
    prj.update_params(prj.job(pick.id), threshold_rev=1, threshold_applied=dict(rev=0, n=0, t=None),
                      threshold_history=[dict(threshold=None, min_ice=0.0, rev=0)])
    with pickthreshold.lock(prj.job(pick.id)):
        pickthreshold.reflag(prj, prj.job(pick.id))          # e.g. Undo back to "automatic"
    z = prj.table(pick, "picks").read(["keep", "auto_th", "score"], movies=[1])
    sc = np.asarray(z["score"], np.float64)
    rule = sc >= pk.auto_threshold(sc)                     # the blob's own automatic rule (keep_for)
    assert np.isnan(z["auto_th"]).all(), z["auto_th"][:3]            # (missing reads NaN: never 0, never written)
    assert np.array_equal(np.asarray(z["keep"], bool), rule), \
        f"micrograph 1 keeps {int(np.sum(z['keep']))}, its automatic rule {int(rule.sum())}"


def test_a_column_some_parts_lack_reads_nan_for_floats_and_zero_for_integers(tmp_path):
    from celeris.tables import ShardedTable
    t = ShardedTable(str(tmp_path / "t"), shard_size=2)
    t.append(1, dict(x=np.ones(3, np.float32)))                       # (staged, then merged by the third append)
    t.append(2, dict(x=np.ones(2, np.float32), f=np.full(2, 0.5), i=np.array([7, 8], np.int32),
                     b=np.ones(2, bool)))
    t.append(3, dict(x=np.ones(1, np.float32)))                       # staged: lacks f / i / b
    for z in (t.read(), t.read(movies=[1]), t.read(movies=[3])):
        old = z["movie"] != 2
        assert np.isnan(z["f"][old]).all() and (z["i"][old] == 0).all() and not z["b"][old].any()
        assert z["f"].dtype == np.float64 and z["i"].dtype == np.int32 and z["b"].dtype == bool
    t.close()                                                         # merged into a shard: the same
    z = t.read()
    assert np.isnan(z["f"][z["movie"] != 2]).all() and np.allclose(z["f"][z["movie"] == 2], 0.5)
    assert list(z["i"]) == [0, 0, 0, 7, 8, 0]


def _chain(tmp_path, n_mics=2):
    """A project with n_mics micrographs of one MotionCtf (CTF per micrograph), finished."""
    from celeris import particlestore, pipeline as pl, preprocess as pp
    prj = Project(str(tmp_path / "P"))
    particlestore.set_project_format(prj, "mrcs")
    movies = []
    for i in range(n_mics):
        f = tmp_path / "raw" / f"mov_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 4096)
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies()["id"]]
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), 1.0, (4096, 4096),
                           pp.CTFFit(15000.0 + 1000 * i, 14000.0 + 1000 * i, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    return prj, mc, mids


def test_particles_without_their_own_defocus_take_the_micrographs(tmp_path):
    """Project.particles: per-particle CTF columns the first micrograph's rows lack (NaN there) are that micrograph's
    CTF, never NaN; rows that have them keep their own."""
    prj, mc, mids = _chain(tmp_path)
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=16, out_apix=1.0, particle_a=10.0, dark=False), [mc], "x")
    g = np.random.default_rng(0)
    xy = np.stack([100.0 + 40 * np.arange(3), np.full(3, 200.0)], 1)
    img = g.normal(size=(3, 16, 16)).astype(np.float32)
    prj.add_particles(ex, mids[0], xy, img, 1.0, columns=dict(score=np.ones(3)))
    prj.add_particles(ex, mids[1], xy, img, 1.0, columns=dict(score=np.ones(3), defocus_u=np.full(3, 20000.0),
                                                              defocus_v=np.full(3, 19000.0),
                                                              defocus_angle=np.full(3, 45.0)))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=6))
    df = prj.particles(ex).sort_values("movie_id")
    first, second = df[df["movie_id"] == mids[0]], df[df["movie_id"] == mids[1]]
    assert np.allclose(first["defocus_u"], 15000.0) and np.allclose(first["defocus_v"], 14000.0)
    assert np.allclose(first["defocus_angle"], 30.0)
    assert np.allclose(second["defocus_u"], 20000.0) and np.allclose(second["defocus_angle"], 45.0)
    assert not any(c.startswith("_mic_") for c in df.columns)


def test_the_pages_json_has_no_nan_where_older_micrographs_lack_a_column(tmp_path):
    """The micrograph panel's picks (micview.picks_of: /api/project/micpicks), the Pick page's numbers
    (jobview.pick_stats) and the Extract page's micrograph (extractview.extracted): a float column that only the
    second micrograph's rows have (region, dx_a) reads NaN on the first's and is sent as null."""
    import json
    from celeris import extractview, jobview
    from celeris.micview import picks_of
    prj, mc, mids = _chain(tmp_path)
    rng = np.random.default_rng(1)
    pick = prj.new_job("Pick", dict(micrographs=mc.id, threshold=None, diameter_a=150.0, region_filter=True,
                                    region_min=0.05), [mc], "p")
    a = _mic(rng, 50)
    prj.add_picks(pick, mids[0], a, a["score"] >= 0.6, 0.6)
    b = _mic(rng, 50)
    b["region"] = np.full(50, 0.9, np.float32)
    prj.add_picks(pick, mids[1], b, b["score"] >= 0.6, 0.6)
    prj.set_status(pick, "finished", {})
    stem0 = str(prj.movie(mids[0])["stem"])
    out = picks_of(prj, prj.job(pick.id), stem0)
    assert out["region"][0] is None
    json.dumps(out, allow_nan=False)
    st = jobview.pick_stats(prj, prj.job(pick.id))
    assert None in st["region"]
    json.dumps(st, allow_nan=False)
    ex = prj.new_job("Extract", dict(micrographs=mc.id, picks=pick.id, box=16, out_apix=1.0, particle_a=10.0,
                                     dark=False, recenter=None), [mc, pick], "x")
    xy = np.stack([100.0 + 40 * np.arange(3), np.full(3, 200.0)], 1)
    img = rng.normal(size=(3, 16, 16)).astype(np.float32)
    prj.add_particles(ex, mids[0], xy, img, 1.0, columns=dict(score=np.ones(3)))
    prj.add_particles(ex, mids[1], xy, img, 1.0, columns=dict(score=np.ones(3), dx_a=np.ones(3), dy_a=np.ones(3)))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=6))
    e = extractview.extracted(prj, prj.job(ex.id), stem0)
    assert e["n"] == 3 and e["dxy_a"][0] is None
    json.dumps(e, allow_nan=False)


def test_rethreshold_keeps_a_micrograph_picked_without_the_noise_floor(tmp_path):
    """pipeline.rethreshold (a new Pick job on the same candidates) as pickthreshold.keep_for: noise_ok NaN (the
    first micrograph was picked without the floor) is no floor, not a floor nothing passes."""
    from celeris import pipeline as pl
    prj, mc, mids = _chain(tmp_path)
    rng = np.random.default_rng(2)
    pick = prj.new_job("Pick", dict(micrographs=mc.id, threshold=None, diameter_a=150.0, region_filter=False),
                       [mc], "p")
    a = _mic(rng)
    prj.add_picks(pick, mids[0], a, a["score"] >= 0.6, 0.6)
    b = _mic(rng)
    b["noise_ok"] = np.ones(len(b["score"]), np.float32)
    prj.add_picks(pick, mids[1], b, b["score"] >= 0.6, 0.6)
    prj.set_status(pick, "finished", {})
    new = pl.rethreshold(prj, prj.job(pick.id), threshold=None, min_ice=0.0)
    z = prj.table(new, "picks").read(["keep"], movies=[mids[0]])
    assert int(np.sum(z["keep"])) >= 15, int(np.sum(z["keep"]))


def test_a_write_cut_short_leaves_the_old_table_whole(tmp_path, monkeypatch):
    """A ShardedTable.write() that saved an empty index first, then wrote the new shards, would leave an empty table
    when the writer is killed in between. The old table (shards and a staged micrograph) reads whole until one
    index save swaps the new one in; a write that completes replaces it exactly and leaves no old file."""
    import os
    from celeris import tables
    from celeris.tables import ShardedTable
    t = ShardedTable(str(tmp_path / "t"), shard_size=2)
    for m in range(1, 6):
        t.append(m, dict(x=np.full(3, float(m), np.float32)))
    t.close()
    t.append(6, dict(x=np.full(3, 6.0, np.float32)))                     # (staged)
    before = ShardedTable(t.path).read()
    real, calls = tables._atomic_npz, []

    def dies(path, cols, **kw):                                             # the writer killed at its 3rd file
        calls.append(path)
        if len(calls) == 3:
            raise KeyboardInterrupt("killed")
        return real(path, cols, **kw)
    monkeypatch.setattr(tables, "_atomic_npz", dies)
    new = dict(x=np.arange(12, dtype=np.float64), y=np.ones(12, np.int32))
    mv = np.repeat(np.arange(10, 16), 2)
    try:
        ShardedTable(t.path, shard_size=2).write(new, mv)
    except KeyboardInterrupt:
        pass
    after = ShardedTable(t.path).read()
    assert len(after["x"]) == len(before["x"]) == 18, f"{len(after['x'])} rows after the cut-short write"
    assert np.array_equal(after["x"], before["x"]) and np.array_equal(after["movie"], before["movie"])
    monkeypatch.setattr(tables, "_atomic_npz", real)
    ShardedTable(t.path, shard_size=2).write(new, mv)                    # done again, whole
    z = ShardedTable(t.path).read()
    assert np.array_equal(z["x"], new["x"]) and list(z["movie"]) == list(mv) and set(z) == {"x", "y", "movie"}
    idx = ShardedTable(t.path).index
    on_disk = {f for f in os.listdir(t.path) if f.endswith(".npz")}
    assert on_disk >= {s["file"] for s in idx["shards"]} and not os.listdir(os.path.join(t.path, "staging"))
    old = {f"shard_{k:05d}.npz" for k in range(4)}                     # the old table's shards (3 + the staged
    assert not on_disk & old                                            # micrograph merged first): removed


def _named(t):
    return {s["file"] for s in t.index["shards"]}


def test_shard_files_no_index_names_go_once_an_hour_old(tmp_path):
    """A writer killed after its new shards and before the index swap left them on disk for
    good. write() and a final flush now remove shard files no index entry names once they are over an hour old;
    younger ones (another writer's shards before its swap) stay."""
    import os
    import time
    from celeris.tables import ShardedTable
    t = ShardedTable(str(tmp_path / "t"), shard_size=2)
    t.write(dict(a=np.arange(10, dtype=np.float32)), np.repeat(np.arange(5), 2))
    old_orphan, new_orphan = str(tmp_path / "t" / "shard_00090.npz"), str(tmp_path / "t" / "shard_00091.npz")
    for f in (old_orphan, new_orphan):
        np.savez(f, a=np.zeros(3, np.float32))
    os.utime(old_orphan, (time.time() - 7200, time.time() - 7200))
    t.write(dict(a=np.arange(10, dtype=np.float32) + 1), np.repeat(np.arange(5), 2))
    assert not os.path.exists(old_orphan) and os.path.exists(new_orphan)
    assert np.allclose(np.sort(ShardedTable(str(tmp_path / "t")).read(["a"])["a"]), np.arange(10) + 1)
    os.utime(new_orphan, (time.time() - 7200, time.time() - 7200))
    t.append(7, dict(a=np.ones(2, np.float32)), flush=False)
    t.flush(final=True)                                     # (a job's end: close)
    assert not os.path.exists(new_orphan)
    on_disk = {f for f in os.listdir(tmp_path / "t") if f.startswith("shard_")}
    assert on_disk == _named(ShardedTable(str(tmp_path / "t")))


@pytest.mark.skipif(sys.platform == "win32", reason="the synced files are named by /proc")
def test_shards_and_the_index_are_on_the_disk_before_their_rename(tmp_path, monkeypatch):
    """The new shard files and the index were renamed into place unsynced - after a power cut
    the rename may survive and the data not (an empty index or shard). Each is fsync'ed before os.replace."""
    import os
    from celeris import tables
    synced, events = set(), []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        synced.add(os.readlink(f"/proc/self/fd/{fd}"))
        return real_fsync(fd)

    def replace(a, b):
        events.append((str(a), str(b), str(a) in synced or os.path.realpath(str(a)) in synced))
        return real_replace(a, b)
    monkeypatch.setattr(tables.os, "fsync", fsync)
    monkeypatch.setattr(tables.os, "replace", replace)
    t = tables.ShardedTable(str(tmp_path / "t"), shard_size=2)
    t.write(dict(a=np.arange(10, dtype=np.float32)), np.repeat(np.arange(5), 2))
    for m in range(5, 9):
        t.append(m, dict(a=np.ones(2, np.float32)))
    t.rewrite(lambda cols, mv: dict(cols, a=cols["a"] * 2))
    shard_or_index = [e for e in events if os.path.basename(e[1]).startswith("shard_") or e[1].endswith("index.json")]
    assert shard_or_index and all(ok for _, _, ok in shard_or_index), [e for e in shard_or_index if not e[2]]


def test_a_removal_refused_after_the_swap_is_said_not_raised(tmp_path, monkeypatch, capsys):
    """On Windows a reader holding an old shard open makes os.remove raise PermissionError -
    after the new index is saved, so write() raised though the new table was in place. Now it is said; the file goes
    with a later sweep."""
    import os
    import time
    from celeris import tables
    t = tables.ShardedTable(str(tmp_path / "t"), shard_size=2)
    t.write(dict(a=np.zeros(10, np.float32)), np.repeat(np.arange(5), 2))
    held = sorted(_named(t))
    real_remove = os.remove

    def remove(p):
        if os.path.basename(str(p)) in held:
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return real_remove(p)
    monkeypatch.setattr(tables.os, "remove", remove)
    t.write(dict(a=np.ones(10, np.float32)), np.repeat(np.arange(5), 2))          # no error
    assert "not removed" in capsys.readouterr().err
    assert np.allclose(tables.ShardedTable(str(tmp_path / "t")).read(["a"])["a"], 1.0)
    monkeypatch.undo()
    for f in held:
        os.utime(tmp_path / "t" / f, (time.time() - 7200, time.time() - 7200))
    t.write(dict(a=np.full(10, 2, np.float32)), np.repeat(np.arange(5), 2))
    assert not any(os.path.exists(tmp_path / "t" / f) for f in held)


@pytest.mark.skipif(sys.platform != "win32", reason="elsewhere an open file can be removed")
def test_a_staged_part_held_open_is_merged_but_not_replaced_around(tmp_path):
    """Windows: a merge cannot remove a staged part that someone reads. Its rows count once; a whole new table, in which
    the old part would stand for its micrograph, is refused and changes nothing."""
    from celeris import tables
    t = tables.ShardedTable(str(tmp_path / "t"), shard_size=2)
    t.append(1, dict(a=np.ones(3, np.float32)))
    part = t._staged()[0][1]
    with open(part, "rb"):
        t.flush(final=True)
        assert os.path.exists(part)
        assert t.read(["a"])["a"].tolist() == [1, 1, 1] and len(t) == 3
        with pytest.raises(PermissionError, match="Nothing was changed"):
            t.write(dict(a=np.zeros(2, np.float32)), np.array([2, 2]))
        assert tables.ShardedTable(str(tmp_path / "t")).read(["a"])["a"].tolist() == [1, 1, 1]
    t.write(dict(a=np.zeros(2, np.float32)), np.array([2, 2]))
    assert t.movies() == [2] and not os.path.exists(part)

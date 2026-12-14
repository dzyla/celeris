# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Project store and sharded tables (CPU, instant): movie stems of dotted file names, temporary files of threads,
catalog connections, whole-table writes, micrographs written again, and readers of a table that is being flushed.

    pytest -q tests/test_wpd_store.py
"""
import pytest
import sys
import gc
import json
import os
import threading

import numpy as np

from celeris.project import Project
from celeris.tables import ShardedTable


def _files(folder, names, rng):
    out = []
    for n in names:
        f = folder / n
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rng.bytes(2048))
        out.append(str(f))
    return out


def test_movie_stems_keep_dots_and_stay_unique(tmp_path):
    """Stems were cut at the first dot: grid1.0001.tif and grid1.0002.tif were both "grid1", so their micrographs and
    particle stacks (data/NNN/<kind>/<stem>.mrc) overwrote each other."""
    from celeris.project import movie_stem
    assert movie_stem("/a/grid1.0001.tif") == "grid1.0001"
    assert movie_stem("/a/FoilHole_123.45_Data_6789.mrc") == "FoilHole_123.45_Data_6789"
    assert movie_stem("/a/mov.tiff.bz2") == "mov" and movie_stem("/a/m.eer") == "m"
    rng = np.random.default_rng(0)
    p = Project(str(tmp_path / "prj"))
    imp = p.import_movies(_files(tmp_path / "raw", ["grid1.0001.tif", "grid1.0002.tif", "FoilHole_1.5_Data.tif"], rng))
    mv = p.movies(imp)
    assert sorted(mv["stem"]) == ["FoilHole_1.5_Data", "grid1.0001", "grid1.0002"]
    paths = {p.job(imp.id).per_movie("Micrographs", p.movie(int(i)), ".mrc") for i in mv["id"]}
    assert len(paths) == 3                                       # one file each
    # a project made before: its stored stems stay; a new movie whose stem is taken gets a suffix
    with p._db() as c:
        c.execute("UPDATE movies SET stem='grid2' WHERE path LIKE '%grid1.0001.tif'")
    more = _files(tmp_path / "raw", ["grid2.tif", "sub/grid1.0002.mrc"], rng)
    p.import_movies(more, job=imp, live=True)
    st = p.movies()["stem"].tolist()
    assert st[0] == "grid2" and len(set(st)) == len(st) == 5, st
    assert {"grid2_2", "grid1.0002_2"} <= set(st)


def test_threads_writing_the_same_file(tmp_path):
    """Temporary names held only the process id: two threads writing one summary (or JOBS.md) at once shared the
    temporary file (one renamed the other's half-written file, the other's rename failed)."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Sharpen", {}, label="x")
    errors = []

    def work(k):
        try:
            for i in range(60):
                p.write_summary(j, dict(writer=k, i=i, pad="x" * 20000))
                p.write_index()
        except Exception as e:                          # noqa: BLE001
            errors.append(repr(e))
    ts = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors[:3]
    with open(os.path.join(j.path, "summary.json"), encoding="utf-8") as f:
        assert json.load(f)["i"] == 59
    assert not [f for f in os.listdir(j.path) if ".tmp" in f]


@pytest.mark.skipif(sys.platform == "win32", reason="open files are counted in /proc")
def test_catalog_connections_are_closed(tmp_path):
    """`with sqlite3.connect() as c` commits but does not close: pandas' readers keep the connection in a reference
    cycle, so every query left a file descriptor open until the garbage collector ran."""
    p = Project(str(tmp_path / "prj"))
    p.new_job("Sharpen", {}, label="x")
    gc.collect()
    gc.disable()
    try:
        n0 = len(os.listdir("/proc/self/fd"))
        for _ in range(200):
            p.jobs()
            p.movies()
            p.job(1)
        assert len(os.listdir("/proc/self/fd")) - n0 < 5
    finally:
        gc.enable()


def test_whole_table_written_again_replaces_it(tmp_path):
    t = ShardedTable(str(tmp_path / "t"), shard_size=2)
    movie = np.array([3, 1, 1, 2, 3])
    t.write(dict(uid=np.arange(5)), movie)
    t.write(dict(uid=np.arange(5) + 10), movie)                   # e.g. a job run again in place
    r = ShardedTable(str(tmp_path / "t")).read()
    assert len(t) == 5 and sorted(r["uid"].tolist()) == [10, 11, 12, 13, 14]
    assert len([f for f in os.listdir(tmp_path / "t") if f.startswith("shard_")]) == len(t.index["shards"])


def test_micrograph_written_again_replaces_its_rows(tmp_path):
    """A micrograph appended again (a rebuild, a forgotten movie made again) after it went into a shard: its new rows
    were ignored for ever (staging files of movies in shards were taken for leftovers of a crash)."""
    t = ShardedTable(str(tmp_path / "t"), shard_size=2)
    t.append(1, dict(uid=np.array([1, 2])))
    t.append(2, dict(uid=np.array([3])))                         # a full shard: movies 1, 2
    t.append(1, dict(uid=np.array([7, 8, 9])))                   # movie 1 again
    r = t.read()
    assert sorted(r["uid"].tolist()) == [3, 7, 8, 9] and len(t) == 4
    t.close()
    t2 = ShardedTable(str(tmp_path / "t"))
    assert sorted(t2.read()["uid"].tolist()) == [3, 7, 8, 9] and len(t2) == 4 and t2.movies().count(1) == 1
    assert t2.read(movies=[1])["uid"].tolist() == [7, 8, 9]
    t2.drop([2])
    assert ShardedTable(str(tmp_path / "t")).read()["uid"].tolist() == [7, 8, 9]


def test_forget_drops_the_rows_of_the_table(tmp_path):
    rng = np.random.default_rng(1)
    p = Project(str(tmp_path / "prj"))
    imp = p.import_movies(_files(tmp_path / "raw", ["a.tif", "b.tif"], rng))
    pk = p.new_job("Pick", dict(micrographs=imp.id), [imp])
    ids = p.movies()["id"].tolist()
    for m in ids:
        p.add_picks(pk, m, dict(xy_a=np.zeros((3, 2)), score=np.ones(3)), np.ones(3, bool), 0.1)
    p.consolidate(pk)
    p.forget(pk, [ids[0]])
    assert not p.done(pk, ids[0]) and p.done(pk, ids[1])
    assert set(p.table(pk, "picks").read()["movie"].tolist()) == {ids[1]}


def test_reader_of_a_table_being_flushed(tmp_path):
    """A reader opened before a flush (its index in memory) read the staging folder after the flush emptied it: the
    flushed micrographs were missing from what it read."""
    w = ShardedTable(str(tmp_path / "t"), shard_size=3)
    for m in range(2):
        w.append(m, dict(uid=np.array([m])))
    r = ShardedTable(str(tmp_path / "t"))                        # e.g. the dashboard, or a Select of a live extraction
    w.append(2, dict(uid=np.array([2])))                         # flushes: staging moves into a shard
    assert sorted(r.read()["uid"].tolist()) == [0, 1, 2] and len(r) == 3


def test_index_cut_short_by_a_network_mount_is_read_again(tmp_path, monkeypatch):
    """An index.json replaced on another machine and read through a network mount (sshfs) can come back cut short for
    up to the mount's attribute timeout (a live re-extraction failed with JSONDecodeError reading a picks index the
    cluster had just rewritten): the reader reads it again."""
    w = ShardedTable(str(tmp_path / "t"), shard_size=2)
    w.append(1, dict(uid=np.arange(3, dtype=np.int64)))
    import celeris.tables as tables
    real, calls = tables.json.load, []

    def flaky(f, *a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise json.JSONDecodeError("Unterminated string starting at", "{\"columns\": {\"u", 14)
        return real(f, *a, **k)
    monkeypatch.setattr(tables.time, "sleep", lambda s: None)
    monkeypatch.setattr(tables.json, "load", flaky)
    assert ShardedTable(str(tmp_path / "t")).read()["uid"].tolist() == [0, 1, 2] and len(calls) == 2


def test_flush_keeps_a_column_some_micrographs_lack_on_its_rows(tmp_path):
    """A staged micrograph without a column reads NaN there (a float column: tables._missing); merged into a shard,
    the column must stay aligned (it was concatenated over the micrographs having it, so later micrographs' values
    landed on earlier rows)."""
    t = ShardedTable(str(tmp_path / "t"), shard_size=3)
    t.append(1, dict(a=np.array([1., 2.]), b=np.array([10., 20.])))
    t.append(2, dict(a=np.array([3.])))
    t.append(3, dict(a=np.array([4., 5.]), b=np.array([40., 50.])))     # the third: merged into a shard
    r = ShardedTable(str(tmp_path / "t")).read()
    assert len(r["b"]) == len(r["a"]) == 5
    assert np.array_equal(r["b"], [10., 20., np.nan, 40., 50.], equal_nan=True)
    assert ShardedTable(str(tmp_path / "t")).read(["b"], movies=[3])["b"].tolist() == [40., 50.]

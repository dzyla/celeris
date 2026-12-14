# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A sharded table that does not exist yet is made on its first write: reading it (a dashboard page looking at a job
that has no particle table, a reader without write access to the project) leaves no folder or empty index behind.
CPU only.

    pytest -q tests/test_table_lazy.py
"""
import os

import numpy as np
import pytest

from celeris.tables import ShardedTable


def test_reading_a_missing_table_writes_nothing(tmp_path):
    p = str(tmp_path / "job" / "particles")
    t = ShardedTable(p)
    assert len(t) == 0 and t.movies() == [] and list(t.columns) == []
    assert t.read() == {} or all(len(v) == 0 for v in t.read().values())
    assert not os.path.exists(p)


def test_a_read_only_job_folder_can_be_looked_at(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    os.chmod(job, 0o555)                     # another user's project: no write access
    try:
        t = ShardedTable(str(job / "particles"))
        assert len(t) == 0
    finally:
        os.chmod(job, 0o755)


def test_first_append_and_write_make_the_table(tmp_path):
    p = str(tmp_path / "a")
    t = ShardedTable(p)
    t.append(3, dict(x=np.arange(4, dtype=np.float32)))
    assert os.path.isfile(os.path.join(p, "index.json"))
    assert len(ShardedTable(p)) == 4
    q = str(tmp_path / "b")
    ShardedTable(q).write(dict(uid=np.arange(5, dtype=np.int64)), np.array([1, 1, 2, 2, 2], np.uint32))
    t2 = ShardedTable(q)
    assert len(t2) == 5 and sorted(t2.movies()) == [1, 2]
    np.testing.assert_array_equal(np.sort(t2.read()["uid"]), np.arange(5))


def test_an_empty_write_still_makes_an_empty_table(tmp_path):
    q = str(tmp_path / "c")
    ShardedTable(q).write(dict(uid=np.zeros(0, np.int64)), np.zeros(0, np.uint32))
    assert os.path.isfile(os.path.join(q, "index.json"))
    assert len(ShardedTable(q)) == 0


def test_movie_may_be_asked_for_by_name(tmp_path):
    """read() adds `movie` to every answer, and take() accepts it by name, but
    read(["movie", ...]) raised KeyError: 'movie' (it was looked up as a stored column)."""
    t = ShardedTable(str(tmp_path / "t"), shard_size=2)
    for m in range(3):
        t.append(m, dict(a=np.arange(2, dtype=np.float32)))
    z = t.read(["movie", "a"])
    assert z["movie"].tolist() == [0, 0, 1, 1, 2, 2] and z["a"].tolist() == [0, 1] * 3
    assert t.read(["movie"])["movie"].tolist() == [0, 0, 1, 1, 2, 2]
    assert t.read(["movie"], movies=[1])["movie"].tolist() == [1, 1]


def test_a_flush_and_a_removal_at_once_keep_the_index_whole(tmp_path, monkeypatch):
    """flush() and drop() each read, changed and saved the index with no
    lock between them. A flush that had read the index, then a drop (Project.forget from a resume) removing the last
    micrographs of shard A and its file, then the flush saving its index: the index named the deleted A for good and
    every read failed. Forced: the flush waits (up to 1 s) for the drop between its read and its save. One writer at
    a time per table: the drop waits for the flush, then removes A from the index the flush saved."""
    import threading
    from celeris import tables
    p = str(tmp_path / "t")
    t = ShardedTable(p, shard_size=2)
    for m in (0, 1):
        t.append(m, dict(a=np.full(2, m, np.float32)))                 # shard A: micrographs 0, 1
    for m in (2, 3):
        t.append(m, dict(a=np.full(2, m, np.float32)), flush=False)    # staged
    flusher, dropper = ShardedTable(p, shard_size=2), ShardedTable(p, shard_size=2)
    dropped, started = threading.Event(), threading.Event()
    real = tables._atomic_npz

    def npz(path, cols, sync=False):
        if os.path.basename(path).startswith("shard_") and threading.current_thread().name == "flusher":
            started.set()
            dropped.wait(1.0)                    # (the drop now, if it can)
        return real(path, cols, sync)
    monkeypatch.setattr(tables, "_atomic_npz", npz)

    def drop():
        started.wait(5)
        dropper.drop([0, 1])
        dropped.set()
    a = threading.Thread(target=flusher.flush, name="flusher")
    b = threading.Thread(target=drop)
    a.start()
    b.start()
    a.join(10)
    b.join(10)
    r = ShardedTable(p, shard_size=2).read(["a"])
    assert sorted(set(r["movie"].tolist())) == [2, 3], r
    ix = ShardedTable(p).index
    assert all(os.path.exists(os.path.join(p, s["file"])) for s in ix["shards"]), ix


def test_a_storage_error_at_the_sync_is_raised_not_taken_for_no_fsync(tmp_path, monkeypatch):
    """_sync took every OSError of fsync for "this file system has no
    fsync", also EIO and a late ENOSPC: the shard was published and the staged files removed though the disk had said
    the data was not written. Only "not supported" errors are passed over now; the table keeps its staged rows."""
    import errno
    from celeris import tables
    p = str(tmp_path / "t")
    t = ShardedTable(p, shard_size=2)
    t.append(0, dict(a=np.zeros(2, np.float32)))
    real = os.fsync

    def eio(fd):
        raise OSError(errno.EIO, "Input/output error")
    monkeypatch.setattr(tables.os, "fsync", eio)
    with pytest.raises(OSError):
        t.append(1, dict(a=np.ones(2, np.float32)))           # (the second micrograph fills a shard: merged, synced)
    monkeypatch.setattr(tables.os, "fsync", real)
    r = ShardedTable(p, shard_size=2)
    assert sorted(set(r.read(["a"])["movie"].tolist())) == [0, 1] and not r.index["shards"]   # (still staged)

    def unsupported(fd):
        raise OSError(errno.EINVAL, "Invalid argument")
    monkeypatch.setattr(tables.os, "fsync", unsupported)
    r.flush(final=True)                                       # (a file system without fsync: the rename alone)
    assert len(ShardedTable(p).index["shards"]) == 1


def test_a_failed_index_save_leaves_the_handle_on_the_table_the_disk_holds(tmp_path, monkeypatch):
    """With the shard synced and the index's sync failing (EIO), a handle keeping the replacement index it failed to
    save, under the old disk stamp, would let a read through it and an append adding a column publish that index,
    dropping the committed rows. The handle goes back to the index on
    disk when a save fails."""
    import errno
    from celeris import tables
    p = str(tmp_path / "t")
    t = ShardedTable(p, shard_size=2)
    t.write(dict(a=np.arange(4, dtype=np.float32)), np.array([0, 0, 1, 1]))
    real = tables._sync

    def eio_on_index(f):
        if "index.json" in os.path.basename(f.name):
            raise OSError(errno.EIO, "Input/output error")
        return real(f)
    monkeypatch.setattr(tables, "_sync", eio_on_index)
    with pytest.raises(OSError):
        t.write(dict(a=np.full(2, 9, np.float32)), np.array([5, 5]))
    monkeypatch.setattr(tables, "_sync", real)
    assert sorted(t.read(["a"])["a"].tolist()) == [0, 1, 2, 3]          # (the same handle: the committed rows)
    t.append(7, dict(a=np.zeros(1, np.float32), b=np.ones(1, np.float32)))    # (a new column: an index save)
    t.flush(final=True)
    got = ShardedTable(p).read(["a"])
    assert sorted(got["movie"].tolist()) == [0, 0, 1, 1, 7], got
    assert not [f for f in os.listdir(p) if ".tmp" in f]                # (no temporary index left behind)

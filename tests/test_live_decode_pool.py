# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A live movie chain keeps its decode worker processes from one pass to the next (pipeline._KeptPool): each pass
started its own and ended them - with movies arriving one at a time, around every movie. The micrographs are the same
bytes as a run of one pass."""
import os
import threading
import time

import numpy as np
import pytest

from celeris import pipeline as pl
from celeris.project import Project


def _movies(root, n, size=256, seed=0):
    tifffile = pytest.importorskip("tifffile")
    rng = np.random.default_rng(seed)
    out = []
    os.makedirs(os.path.join(root, "raw"), exist_ok=True)
    for k in range(n):
        f = os.path.join(root, "raw", f"mov{k}.tif")
        tifffile.imwrite(f, rng.poisson(6.0, (3, size, size)).astype(np.uint8), photometric="minisblack")
        out.append(f)
    return out


def _job(p, imp):
    return pl.motion_job(p, imp, pl.MotionSettings(apix=2.0, dose_total=40, patches=0, figures="none", ctf="none"))


def _bytes(p, mc):
    with p._db() as c:
        rows = c.execute("SELECT movie_id, path FROM micrographs WHERE job_id=? ORDER BY movie_id", (mc.id,)).fetchall()
    out = []
    for _, path in rows:
        with open(p.abs(path), "rb") as f:
            out.append(f.read()[1024:])              # (past the MRC header: its label holds a time)
    return out


def test_a_live_chain_starts_its_decode_workers_once_and_makes_the_same_micrographs(tmp_path, monkeypatch):
    files = _movies(str(tmp_path), 3)
    ref = Project(str(tmp_path / "ref"))             # one pass, its own workers
    mr = _job(ref, ref.import_movies(files))
    pl.run(ref, [mr], log=lambda *a: None)
    want = _bytes(ref, mr)
    assert len(want) == 3

    made = []
    orig = pl._decode_pool
    monkeypatch.setattr(pl, "_decode_pool", lambda n: made.append(n) or orig(n))
    monkeypatch.setattr(pl, "LIVE_POLL_S", 0.2)
    p = Project(str(tmp_path / "prj"))
    imp = p.import_movies(files[:1])
    mc = _job(p, imp)
    p.set_params(mc, live=True)
    err = []

    def go():
        try:
            pl.run(p, [p.job(mc.id)], log=lambda *a: None)
        except BaseException as e:                   # noqa: BLE001 - shown by the assert below
            err.append(e)
    th = threading.Thread(target=go)
    th.start()

    def done(n):
        end = time.time() + 120
        while time.time() < end and th.is_alive():
            with p._db() as c:
                if c.execute("SELECT COUNT(*) FROM micrographs WHERE job_id=?", (mc.id,)).fetchone()[0] >= n:
                    return True
            time.sleep(0.1)
        return False
    try:
        assert done(1), err
        for k in (1, 2):                             # one movie at a time: a pass each
            time.sleep(1.0)                          # (the pass before has ended)
            p.import_movies([files[k]], job=imp, live=True)
            assert done(k + 1), err
    finally:
        p.set_params(p.job(mc.id), live_end=True)
        th.join(120)
    assert not err and not th.is_alive()
    assert len(made) == 1                            # one pool for the three passes
    assert _bytes(p, mc) == want                     # bit-identical to the run of one pass


def test_kept_pool_is_replaced_when_broken_or_of_another_size_and_closed_when_idle():
    kp = pl._KeptPool()
    a = kp.take(1)
    kp.give(a, 1)
    assert kp.take(1) is a                           # the same workers again
    kp.give(a, 1)
    b = kp.take(2)                                   # another number of workers: a new pool
    assert b is not a
    with pytest.raises(RuntimeError):
        a.submit(pl._noop)                           # (the old one was shut down)
    b.shutdown(wait=True)
    kp.give(b, 2)
    c = kp.take(2)                                   # shut down meanwhile: a new one
    assert c is not b
    kp.give(c, 2)
    kp.close(idle_s=3600)                            # used a moment ago: kept
    assert kp.pool is c
    kp.close()
    assert kp.pool is None
    with pytest.raises(RuntimeError):
        c.submit(pl._noop)

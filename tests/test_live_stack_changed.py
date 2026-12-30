# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle stacks written again while a live round reads them (sources.StackChanged): a simulated
collection's re-gain made 471 micrographs again while continuous 2D loaded 647,217 particles; a remade micrograph's
stack had 320 particles where the round's table said 344+, the load failed (IndexError) and the 2D stage stayed failed
(not a transient error: an intervention). Now a stack written after the round read its table raises StackChanged,
and the live round starts again on the table as it is now.

    CELERIS_DEVICE=cpu pytest -q tests/test_live_stack_changed.py
"""
import os
import threading
import time

import mrcfile
import numpy as np
import pandas as pd
import pytest

from celeris import jobs as J
from celeris.sources import RelionSource, StackChanged, stack_changed
from celeris.star import write_star


def _stack(path, n, b=16):
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.random.default_rng(n).standard_normal((n, b, b)).astype(np.float32))
        m.voxel_size = 2.0


def _source(tmp_path, n):
    _stack(str(tmp_path / "s.mrcs"), n)
    parts = pd.DataFrame(dict(rlnImageName=[f"{i + 1:06d}@s.mrcs" for i in range(n)],
                              rlnDefocusU=10000.0, rlnDefocusV=10000.0, rlnDefocusAngle=0.0,
                              rlnVoltage=300.0, rlnSphericalAberration=2.7, rlnAmplitudeContrast=0.1,
                              rlnImagePixelSize=2.0))
    star = str(tmp_path / "p.star")
    write_star(star, {"particles": parts})
    return RelionSource(star, project_dir=str(tmp_path))


def test_a_stack_written_again_after_the_table_is_stack_changed(tmp_path):
    src = _source(tmp_path, 20)
    assert sum(len(r) for r, _ in src.chunks()) == 20                 # as written: read
    src.files_as_of -= 5                                              # (the table read 5 s ago)
    _stack(str(tmp_path / "s.mrcs"), 20)                              # made again: as many particles, others now
    with pytest.raises(StackChanged):
        list(src.chunks())
    try:
        list(src.chunks())
    except Exception as e:                                            # noqa: BLE001
        assert stack_changed(RuntimeError("particle loading failed").with_traceback(None)) is False
        wrapped = RuntimeError("particle loading failed")
        wrapped.__cause__ = e
        assert stack_changed(wrapped)                                 # (the engine's loader wraps it)
    src2 = _source(tmp_path, 12)                                      # the table read again: fine
    assert sum(len(r) for r, _ in src2.chunks()) == 12


def test_a_stack_written_before_the_table_is_not_changed_when_the_clock_stepped_back(tmp_path):
    """The wall clock stepped back between a stack's write and the read of its table (WSL: 1.4 - 2.1 s about every
    30 s): the stack's time was past the read's and it was StackChanged. The read is dated no earlier than the
    project catalog's last write, which came after its stacks'; a stack written after that still is."""
    _stack(str(tmp_path / "s.mrcs"), 20)
    t = os.stat(tmp_path / "s.mrcs").st_mtime
    open(tmp_path / "project.db", "wb").close()                       # its rows, written after the stack
    os.utime(tmp_path / "project.db", (t + 0.1, t + 0.1))
    src = _source(tmp_path, 20)
    os.utime(tmp_path / "s.mrcs", (t, t))
    assert src.files_as_of >= t + 0.1
    src.files_as_of = t - 3.0                                         # the read, by a clock stepped back 3 s since
    src._as_of_catalog()
    assert sum(len(r) for r, _ in src.chunks()) == 20                 # not changed
    os.utime(tmp_path / "s.mrcs", (t + 10, t + 10))                  # written again after the read
    with pytest.raises(StackChanged):
        list(src.chunks())


def test_rows_past_a_shrunken_stack_are_stack_changed(tmp_path, monkeypatch):
    """Rows past the end (the stack rewritten between its write and its rows - a window the file time misses)."""
    src = _source(tmp_path, 20)
    _stack(str(tmp_path / "s.mrcs"), 12)
    src.files_as_of = time.time() + 60                                # (as if the table were read after the write)
    with pytest.raises(StackChanged):
        list(src.chunks())
    src.files_as_of = None                                            # a batch source: an error, not images
    with pytest.raises(IndexError):                                   # silently missing (MRC read past its end)
        list(src.chunks())


def test_live_2d_round_starts_again_after_a_stack_changed(tmp_path, monkeypatch):
    """Continuous 2D: a round whose load fails with StackChanged is done again (logged), not a failed job."""
    import test_live_continuous as T
    from celeris import livesession as L
    p, imp, folder, rng = T._project(tmp_path)
    mc, pk, ex = T._chain(p, imp, live=False)
    fake = T._FakeRun(p, per=30)
    fake(p, [p.job(mc.id), p.job(pk.id), p.job(ex.id)], [int(m) for m in p.movies()["id"]])
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=50, step=30, every_s=3600,
                                                             settings=dict(n_classes=2)))
    L.tick(p)
    c2 = p.job(int(p.jobs("Class2D")["id"].iloc[0]))
    calls = []

    class Ses:
        def __init__(self, src):
            self.src = src
            self.clf = type("C", (), {"class_images": lambda s: "classes", "p": type("P", (), {"n_iter": 25})()})()

        def classify(self, name, K, seeds, init_from):
            calls.append(self.src.N)
            if len(calls) == 1:                      # the first load: a stack made again under it
                err = RuntimeError("particle loading failed")
                err.__cause__ = StackChanged("s.mrcs: written again after its particle table was read")
                raise err

    from celeris import jobs_class2d  # (split: patched where used)
    for _mod in (J, jobs_class2d):
        monkeypatch.setattr(_mod, "LIVE_2D_POLL_S", 0.05)
    from celeris import jobs_sources, jobs_class2d, jobs_initial  # (split: patched where used)
    for _mod in (J, jobs_sources, jobs_class2d, jobs_initial):
        monkeypatch.setattr(_mod, "_session", lambda project, job, src, *a, **k: (Ses(src), {}))
    from celeris import jobs_class2d  # (split: patched where used)
    for _mod in (J, jobs_class2d):
        monkeypatch.setattr(_mod, "_class2d_results", lambda project, job, s, ses, src, *a, **k: dict(
            particles=int(src.N), classes=2, table=[]))
    from celeris import jobs_class2d, jobs_initial, jobs_refine3d, jobs_hetero  # (split: patched where used)
    for _mod in (J, jobs_class2d, jobs_initial, jobs_refine3d, jobs_hetero):
        monkeypatch.setattr(_mod, "release_cache", lambda: None)
    s = J.settings_of(p.job(c2.id), J.Class2DSettings)
    out, logs = {}, []
    p.update_params(p.job(c2.id), live_end=True)
    p.set_status(p.job(ex.id), "finished", {})

    def run():
        try:
            out.update(J._live_class2d(p, p.job(c2.id), s, {}, time.time(), logs.append))
        except Exception as e:                       # noqa: BLE001
            out["error"] = repr(e)
    th = threading.Thread(target=run, daemon=True)
    p.set_status(p.job(c2.id), "running", {})
    th.start()
    th.join(60)
    assert not th.is_alive() and "error" not in out, (out, logs)
    assert len(calls) == 2 and any("written again while it read them" in str(x) for x in logs), logs
    assert p.summary_of(p.job(c2.id)).get("round") == 1             # (the failed load was no round)

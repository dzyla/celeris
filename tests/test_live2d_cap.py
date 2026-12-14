# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Continuous 2D on a capped subset per round (jobs.live2d_subset, _live2d_carry; the Live page's 2D option
subset_cap): every particle not classified yet plus a sample of the others, at most the cap; the others keep the class
of the round that last classified them, and the job's particle table holds every particle with a class, so the Select
stage and the refinement take all of them.

    CELERIS_DEVICE=cpu pytest -q tests/test_live2d_cap.py
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from celeris import jobs as J
from celeris.project import Project


def test_subset_all_below_the_cap_then_new_plus_a_sample():
    uids = np.arange(1000, 2000)
    assert np.array_equal(J.live2d_subset(uids, np.zeros(0, np.int64), 2000), np.arange(1000))
    assert np.array_equal(J.live2d_subset(uids, np.zeros(0, np.int64), 0), np.arange(1000))
    known = uids[:900]                                         # 100 new ones
    rows = J.live2d_subset(uids, known, 300, seed=3)
    assert len(rows) == 300 and np.all(np.diff(rows) > 0)
    assert set(range(900, 1000)) <= set(rows.tolist())        # every new one
    assert np.array_equal(rows, J.live2d_subset(uids, known, 300, seed=3))      # (reproducible)
    rows = J.live2d_subset(uids, uids[:100], 300)              # more new than the cap: the newest
    assert np.array_equal(rows, np.arange(700, 1000))


def _round(p, job, uids, cls):
    movie = (uids // 100).astype(np.int64)
    p.table(job, "particles").write(dict(uid=uids, cls=cls.astype(np.int16), psi=np.zeros(len(uids), np.float32),
                                         shift_x_a=np.zeros(len(uids), np.float32),
                                         shift_y_a=np.zeros(len(uids), np.float32),
                                         maxprob=np.ones(len(uids), np.float32)), movie)


def test_carried_labels_fill_the_table(tmp_path):
    p = Project(str(tmp_path / "prj"))
    job = p.new_job("Class2D", {}, [], "c2")
    all1 = np.arange(0, 500, dtype=np.int64)
    _round(p, job, all1, all1 % 5)                              # round 1: all of them
    counts = J._live2d_carry(p, job, SimpleNamespace(parts=pd.DataFrame(dict(celUid=all1))), 1)
    assert sum(counts.values()) == 500 and counts == {k + 1: 100 for k in range(5)}
    all2 = np.arange(0, 800, dtype=np.int64)                    # round 2 on 300 new + 100 old, all class 0 now
    sub = np.concatenate([np.arange(0, 100), np.arange(500, 800)]).astype(np.int64)
    _round(p, job, sub, np.zeros(len(sub)))
    counts = J._live2d_carry(p, job, SimpleNamespace(parts=pd.DataFrame(dict(celUid=all2))), 2)
    tab = p.table(job, "particles").read(["uid", "cls"])
    assert len(tab["uid"]) == 800 and sum(counts.values()) == 800
    cls = dict(zip(tab["uid"].tolist(), tab["cls"].tolist()))
    assert cls[50] == 0 and cls[650] == 0 and cls[203] == 3      # re-classified / new / kept from round 1
    assert counts[1] == 400 + 80                                # class 0: the 400 of round 2 + 80 of round 1's kept
    assert np.array_equal(np.sort(J._known_uids(job)), all2)

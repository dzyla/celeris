# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Polish on movies with different numbers of frames (polish.same_frame_count): EMPIAR-10288 had 2 of 821 movies with
30 frames among 40-frame ones (MotionCtf's cut-short check admitted them: they came first), and Polish failed in its
second pass with "The size of tensor a (30) must match the size of tensor b (40)". Now those micrographs are left out
(named in the log and the summary). A synthetic catalog: nothing runs, no GPU.

    pytest -q tests/test_polish_frame_count.py
"""
import numpy as np

from celeris.polish import same_frame_count
from celeris.project import Project


def _project(tmp_path, frames):
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    for i in range(len(frames)):
        f = raw / f"m{i:02d}.tif"
        f.write_bytes(bytes([i]) * 100)
        paths.append(str(f))
    p = Project(str(tmp_path / "prj"))
    imp = p.import_movies(paths, fingerprint="path")
    mc = p.new_job("MotionCtf", dict(apix=1.0, bin=1), [imp], "mc")
    mids = [int(m) for m in p.movies(imp)["id"]]
    for m, nf in zip(mids, frames):
        p.add_micrograph(mc, m, str(tmp_path / f"{m}.mrc"), 1.0, (64, 64), meta={} if nf is None else dict(frames=nf))
    return p, mc, np.asarray(mids)


def test_movies_with_another_frame_count_are_left_out(tmp_path):
    p, mc, mids = _project(tmp_path, [30, 30, 40, 40, 40, 40, 40])
    keep, odd = same_frame_count(p, mc, mids)
    assert list(keep) == list(mids[2:]) and odd == {int(mids[0]): 30, int(mids[1]): 30}


def test_one_frame_count_or_unknown_keeps_all(tmp_path):
    p, mc, mids = _project(tmp_path, [40, 40, None, 40])
    keep, odd = same_frame_count(p, mc, mids)
    assert list(keep) == list(mids) and odd == {}
    assert same_frame_count(p, mc, mids[:0])[0].size == 0

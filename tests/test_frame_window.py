# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MotionCtf first_frame / last_frame: frames 0-based, last inclusive, 0 = through the last; motion correction gets
the kept frames at the dose per frame of the whole movie with the dropped first frames' dose as pre-exposure, and
Polish (polish._movie_frames, stored motion or motion again) reads the same frames."""
import json

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import pipeline
from celeris import polish as po
from celeris import preprocess as pp


def test_frame_window_convention():
    assert pp.frame_window({}, 50) == (0, 50)
    assert pp.frame_window(dict(first_frame=2, last_frame=39), 50) == (2, 40)     # RELION 3 .. 40
    assert pp.frame_window(dict(first_frame=0, last_frame=0), 50) == (0, 50)
    assert pp.frame_window(dict(first_frame=3), 50) == (3, 50)
    assert pp.frame_window(dict(last_frame=99), 50) == (0, 50)
    assert pp.frame_window(dict(first_frame=5), 1) == (0, 1)                       # a micrograph is never cut
    with pytest.raises(ValueError):
        pp.frame_window(dict(first_frame=10, last_frame=9), 50)


def _project(tmp_path, n=8, ny=128, **settings):
    import mrcfile
    from celeris.project import Project
    rng = np.random.default_rng(5)
    fr = rng.poisson(20.0, (n, ny, ny)).astype(np.uint8)
    fr += np.arange(n, dtype=np.uint8)[:, None, None]                 # frames told apart by their mean
    movie_f = str(tmp_path / "m1.mrc")
    with mrcfile.new(movie_f) as m:
        m.set_data(fr)
    p = Project(str(tmp_path / "prj"))
    imp = p.import_movies([movie_f])
    mid = int(p.movies(imp)["id"].iloc[0])
    mc = p.new_job("MotionCtf", dict(apix=1.0, dose_total=40.0, bin=1.0, patches=0, **settings), [imp])
    return p, mc, mid, fr


def test_motion_keeps_the_frames_at_their_accumulated_dose(tmp_path, monkeypatch):
    p, mc, mid, fr = _project(tmp_path, first_frame=2, last_frame=5)
    seen = {}
    real = pp.motion_correct

    def spy(frames, gain, apix, dose_per_frame, **kw):
        seen.update(frames=np.array(frames), dpf=dose_per_frame, pre=kw.get("pre_dose", 0.0))
        return real(frames, gain, apix, dose_per_frame, **kw)
    monkeypatch.setattr(pp, "motion_correct", spy)
    s, kept, mic, fit, t = pipeline._motion(p, mc, p.movie(mid), log=lambda *a: None, ctf=False)
    assert np.array_equal(seen["frames"], fr[2:6]) and len(kept) == 4
    assert seen["dpf"] == pytest.approx(40.0 / 8)                     # dose_total over all 8 frames
    assert seen["pre"] == pytest.approx(2 * 40.0 / 8)                 # frames 0, 1 dropped: their dose before
    assert mic.shifts.shape == (4, 2)


def test_polish_reads_the_same_frames(tmp_path):
    p, mc, mid, fr = _project(tmp_path, first_frame=1, last_frame=6)
    dev = torch.device(gpu.default())
    ref = pp.motion_correct(fr[1:7], None, 1.0, 5.0, bin=1, patches=0, keep_frames=True, device=dev)
    pj = p.new_job("Polish", dict(micrographs=mc.id), [mc])
    a = po._movie_frames(p, mc, mid, fr, job=pj, log=lambda *a: None)              # motion corrected again
    assert a.frames_ft.shape[0] == 6
    assert torch.allclose(a.frames_ft, ref.frames_ft, rtol=1e-4, atol=1e-6)
    with open(mc.per_movie("Stats", p.movie(mid), ".json"), "w", encoding="utf-8") as f:              # the stored motion (6 frames)
        json.dump(dict(shifts=ref.shifts.tolist(), local=None), f)
    b = po._movie_frames(p, mc, mid, fr, job=pj, log=lambda *a: None)
    assert torch.allclose(b.frames_ft, ref.frames_ft, rtol=1e-4, atol=1e-6)


def test_polish_memory_plan_takes_the_recorded_frame_count_as_kept(monkeypatch):
    """A MotionCtf micrograph's meta "frames" is the count after its frame window (pipeline_movie: len(fr) after
    fr[a:b]); polish._frame_dims applied the window again: frames 50..59 of 100 recorded 10, and the plan raised "no
    frames left of 10" (a milder window undercounted the memory). The recorded count is used as it is."""
    import pandas as pd
    from types import SimpleNamespace

    class Prj:
        def micrographs(self, mc, movies=None):
            return pd.DataFrame(dict(meta=[json.dumps(dict(frames=10))] * 3, ny=[100] * 3, nx=[120] * 3,
                                     movie_id=[1, 2, 3]))

        def movie(self, i):
            return dict(id=i)
    monkeypatch.setattr(po, "_stored_motion", lambda mc, mv: None)
    mc = SimpleNamespace(params=dict(first_frame=50, last_frame=59))
    d = po._frame_dims(Prj(), mc, np.asarray([1, 2, 3]))
    assert d["frames"] == 10 and d["px"] == 12000
    mc = SimpleNamespace(params=dict(first_frame=2))               # 2.. of 50 recorded 48: 48, not 46
    Prj.micrographs = lambda self, mc, movies=None: pd.DataFrame(dict(meta=[json.dumps(dict(frames=48))], ny=[10],
                                                                       nx=[10], movie_id=[1]))
    assert po._frame_dims(Prj(), mc, np.asarray([1]))["frames"] == 48

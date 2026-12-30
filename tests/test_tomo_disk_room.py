# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Disk and memory checks of the tomography jobs that write the largest files (CPU-capable, simulated tilt series):
TomoExtract's particle stacks and TomoReconstruct's tomograms are budgeted before anything is written and refused, in
one sentence with the size, when the disk (less the scratch reserve) or the host memory cannot hold them - a full disk
stops every job and program on it. The budget is what the job then writes."""
import os

import numpy as np
import pytest

import test_tomo_refine as tr
from celeris import scratch, tomojobs
from celeris import tomo_reconstruct as trec
from celeris.project import Project


def _files(root):
    return {os.path.join(d, f): os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs} \
        if os.path.isdir(root) else {}


@pytest.fixture(scope="module")
def picked(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("room")
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=3, noise=0.5)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=str(tmp_path / "rel" / "tilt_series.star")))
    path = str(tmp_path / "parts.star")
    tr.particles_star(path, X, sub, part, np.arange(len(X)) % 2 + 1)
    j2 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j1.id), dict(mode="star", star=path))
    reg["TomoPick"].run(P, j2)
    return P, reg, j1, j2


@pytest.mark.parametrize("layout", ["relion", "series"])
def test_extraction_refuses_stacks_the_disk_cannot_hold(picked, monkeypatch, layout):
    P, reg, _, j2 = picked
    j3 = tomojobs.new_job(P, "TomoExtract", dict(picks=j2.id), dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0,
                                                                    layout=layout, dtype="float16"))
    job = P.job(j3.id)
    monkeypatch.setattr(scratch, "room", lambda path: 1e5)
    with pytest.raises(scratch.NoRoom, match=r"^Not enough disk space for the particle stacks of TS_sim in .*: "
                                              r"[0-9.]+ GB are needed and 0\.00 GB is free"):
        reg["TomoExtract"].run(P, job)
    assert not [f for f in _files(job.data_path) if f.endswith(".mrcs")]
    monkeypatch.undo()
    reg["TomoExtract"].run(P, P.job(j3.id))
    from celeris.tomo_extract import TomoParticles, stack_bytes
    tp = TomoParticles.load(P, j3.id)
    wrote = sum(v for f, v in _files(job.data_path).items() if f.endswith(".mrcs"))
    assert wrote == stack_bytes(tp.particles["n_frames"], tp.crop, "float16", layout)
    # the job's first warning, an upper bound (every pick in every tilt): never below what was written
    from celeris import tomo_extract as te
    from celeris.jobspec import settings_of
    from celeris.tomo_io import TiltSeriesSet
    from celeris.tomo_pick import load_picks
    st = settings_of(job, te.TomoExtractSettings)
    g = te.ExtractGeometry(st.bin, st.box, st.crop, st.invert, st.premultiply_ctf, st.circle_crop, st.ctf)
    ps = TiltSeriesSet.load(P, j2.id)
    items = sorted(load_picks(P, P.job(j2.id)).items())
    by_name = {x["name"]: i for i, x in enumerate(ps.series)}
    assert te.room_warning(ps, ps, by_name, items, g, st, job) == ""
    monkeypatch.setattr(scratch, "room", lambda path: wrote - 1.0)
    w = te.room_warning(ps, ps, by_name, items, g, st, job)
    assert w.startswith(f"the stacks of {len(tp.particles['uid']):,} picks may need up to ") and "max_dose" in w


def test_reconstruction_refuses_tomograms_without_disk_or_memory(picked, monkeypatch):
    P, reg, j1, _ = picked
    j4 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=20.0, thickness_a=400.0, halves=False))
    job = P.job(j4.id)
    monkeypatch.setattr(scratch, "room", lambda path: 1e5)
    with pytest.raises(scratch.NoRoom, match=r"^Not enough disk space for the tomograms of TS_sim in .*: "
                                              r"[0-9.]+ GB are needed"):
        reg["TomoReconstruct"].run(P, job)
    monkeypatch.undo()
    monkeypatch.setattr(trec, "_host_room", lambda: 1e5)
    with pytest.raises(ValueError, match=r"^TS_sim: the tomogram of \d+ x \d+ x \d+ voxels need about [0-9.]+ GB of "
                                         r"memory and 0\.0 GB is available"):
        reg["TomoReconstruct"].run(P, P.job(j4.id))
    assert not [f for f in _files(job.data_path) if f.endswith(".mrc")]
    monkeypatch.undo()
    s = reg["TomoReconstruct"].run(P, P.job(j4.id))
    tomos = {f: v for f, v in _files(job.data_path).items() if f.endswith(".mrc")}
    assert len(tomos) == 1
    disk, host = trec.tomogram_bytes(s["shape"], "float16", 1)
    assert list(tomos.values())[0] == disk
    # a run again replaces its own tomograms: only the difference is asked for
    assert trec.tomogram_bytes(s["shape"], "float16", 1, list(tomos))[0] == 0


def test_promises_of_one_process_add_up(tmp_path, monkeypatch):
    """Two writers on one disk (the workers of a job on two GPUs) together get no more than the room."""
    monkeypatch.setattr(scratch, "room", lambda path: 10e9)
    with scratch.promise(str(tmp_path), 6e9, "the first"):
        with pytest.raises(scratch.NoRoom, match=r"^Not enough disk space for the second: 6\.00 GB are needed and "
                                                  r"4\.00 GB is free beyond the disk's reserve; free space\.$"):
            with scratch.promise(str(tmp_path / "sub" / "dir"), 6e9, "the second", "free space"):
                pass
        with scratch.promise(str(tmp_path), 4e9, "the third"):
            pass
    with scratch.promise(str(tmp_path), 10e9, "all of it"):
        pass


def test_tilt_image_writes_stop_before_the_disk_is_full(tmp_path, monkeypatch):
    """TomoMotionCtf's tilt images (written on a thread while the next tilt is processed): a write the disk cannot
    hold raises at done() with the size needed, and nothing of it is on disk."""
    from celeris.tomo_preprocess import _Writer
    P = Project(str(tmp_path / "proj"))
    w = _Writer(P)
    img = np.zeros((64, 64), np.float32)
    try:
        w.put(str(tmp_path / "a.mrc"), img, 1.0, "float16")
        w.done()
        assert os.path.getsize(tmp_path / "a.mrc") == 64 * 64 * 2 + 1024
        monkeypatch.setattr(scratch, "room", lambda path: 1000.0)
        w.put(str(tmp_path / "b.mrc"), img, 1.0, "float16")
        with pytest.raises(scratch.NoRoom, match=r"^Not enough disk space for the tilt images in .*bin the movies"):
            w.done()
        assert not os.path.exists(tmp_path / "b.mrc")
    finally:
        w.close()

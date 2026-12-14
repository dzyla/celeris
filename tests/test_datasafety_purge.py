# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data safety: purging a job's heavy files.

1. Project.purge - what the MCP tool purge_job calls directly - globs data/NNN/**/*.mrcs, and glob follows links:
   a data folder linked into another project (an agent's copy) or a link inside it deletes the OTHER project's stacks.
   storage.purge (the dashboard) refuses both; the MCP path has no such check.
2. Neither Project.purge nor storage.purge looks at the jobs that read the files: an Extract's stacks are deleted while
   a Refine3D made from it runs (or is queued) - the micrograph purge (storage.quarantine) refuses exactly this
   ("its job, or a job reading it, is running or queued").
Regression tests, CPU only.

    pytest -q tests/test_datasafety_purge.py
"""
import os

import pytest

from celeris import storage
from celeris.project import Project


def _file(path, n):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\0" * n)


def _mc_extract(prj, label):
    imp = prj.new_job("Import", dict(movies="synthetic"), [], label)
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], label)
    ex = prj.new_job("Extract", dict(picks=mc.id), [mc], label)
    for j in (imp, mc):
        prj.set_status(j, "finished", {})
    return mc, ex


def test_mcp_purge_does_not_follow_a_data_link_into_another_project(tmp_path, monkeypatch):
    other = Project(str(tmp_path / "A"))
    _, theirs = _mc_extract(other, "theirs")
    _file(os.path.join(theirs.data_path, "Particles", "t.mrcs"), 60_000)
    other.set_status(theirs, "finished", {})
    prj = Project(str(tmp_path / "B"))                    # a copy whose Extract's data folder links into A
    _, ex = _mc_extract(prj, "copy")
    if os.path.isdir(ex.data_path):
        os.rmdir(ex.data_path)
    os.makedirs(os.path.dirname(ex.data_path), exist_ok=True)
    os.symlink(theirs.data_path, ex.data_path)
    prj.set_status(ex, "finished", {})
    with pytest.raises(ValueError):                       # storage.purge refuses ("in another project")
        r = storage.purge(prj, [ex.id])
        if r and "error" in r[0]:
            raise ValueError(r[0]["error"])
    assert os.path.isfile(os.path.join(theirs.data_path, "Particles", "t.mrcs"))
    from celeris import mcp_server                         # the MCP tool purge_job: Project.purge directly
    monkeypatch.setattr(mcp_server, "_p", lambda: prj)
    try:
        mcp_server.purge_job(str(ex.id))
    except ValueError:
        pass
    assert os.path.isfile(os.path.join(theirs.data_path, "Particles", "t.mrcs")), \
        "purge_job deleted another project's particle stacks through a linked data folder"


def test_mcp_purge_does_not_follow_a_link_inside_the_data_folder(tmp_path, monkeypatch):
    prj = Project(str(tmp_path / "B"))
    _, ex = _mc_extract(prj, "x")
    _file(os.path.join(ex.data_path, "Particles", "m0.mrcs"), 10_000)
    keep = str(tmp_path / "elsewhere" / "Particles")       # e.g. someone's stacks linked in by hand
    _file(os.path.join(keep, "k.mrcs"), 10_000)
    os.symlink(keep, os.path.join(ex.data_path, "linked"))
    prj.set_status(ex, "finished", {})
    from celeris import mcp_server
    monkeypatch.setattr(mcp_server, "_p", lambda: prj)
    try:
        mcp_server.purge_job(str(ex.id))
    except ValueError:
        pass
    assert os.path.isfile(os.path.join(keep, "k.mrcs")), "purge_job followed a link out of the data folder"


@pytest.mark.parametrize("status", ["running", "queued"])
def test_purge_refuses_while_a_job_reading_the_stacks_is_active(tmp_path, status):
    prj = Project(str(tmp_path / "P"))
    _, ex = _mc_extract(prj, "x")
    _file(os.path.join(ex.data_path, "Particles", "m0.mrcs"), 10_000)
    prj.set_status(ex, "finished", {})
    rf = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "reads")
    prj.set_status(rf, status, {})                         # running: this process (is_running)
    out = storage.purge(prj, [ex.id])                      # the dashboard's Purge button
    assert os.path.isfile(os.path.join(ex.data_path, "Particles", "m0.mrcs")), \
        f"the Extract's stacks were purged while {rf.name} ({status}) reads them: {out}"


def test_dashboard_purge_refuses_a_data_link_chained_through_another_project(tmp_path):
    """storage.purge's guard (other_project on realpath): B/data/NNN -> A/data/NNN -> disk2 resolves to disk2, which
    lies in no project, so the dashboard's Purge deletes A's stacks."""
    a = Project(str(tmp_path / "A"))
    _, theirs = _mc_extract(a, "theirs")
    disk2 = str(tmp_path / "disk2" / "a_extract")
    _file(os.path.join(disk2, "Particles", "t.mrcs"), 60_000)
    if os.path.isdir(theirs.data_path):
        os.rmdir(theirs.data_path)
    os.makedirs(os.path.dirname(theirs.data_path), exist_ok=True)
    os.symlink(disk2, theirs.data_path)
    a.set_status(theirs, "finished", {})
    prj = Project(str(tmp_path / "B"))
    _, ex = _mc_extract(prj, "copy")
    if os.path.isdir(ex.data_path):
        os.rmdir(ex.data_path)
    os.makedirs(os.path.dirname(ex.data_path), exist_ok=True)
    os.symlink(theirs.data_path, ex.data_path)
    prj.set_status(ex, "finished", {})
    out = storage.purge(prj, [ex.id])
    assert os.path.isfile(os.path.join(disk2, "Particles", "t.mrcs")), f"the dashboard purged A's stacks: {out}"


# ---------------------------------------------------------------- refused files, raw movies
def _raw_project(prj, tmp, mc_status):
    """An Import of two raw movies, a MotionCtf on it with a micrograph each, the MotionCtf in mc_status."""
    from celeris import preprocess as pp
    raw = os.path.join(str(tmp), "raw")
    movies = []
    for i in range(2):
        p = os.path.join(raw, f"m{i}.tif")
        _file(p, 2048)
        movies.append(p)
    imp = prj.import_movies(movies)
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "syn")
    mids = [int(m) for m in prj.movies()["id"]]
    for m in mids:
        p = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
        _file(p, 4096)
        prj.add_micrograph(mc, m, p, 1.0, (100, 100), pp.CTFFit(15000.0, 15000.0, 0.0, 5.0, 0.1, {}), meta={})
    prj.set_status(mc, mc_status, {})
    return imp, mc, mids, movies


def test_a_micrograph_whose_files_were_all_refused_is_not_marked_purged(tmp_path):
    """A micrograph none of whose files moved (all refused: a job reading them is queued) still got a
    kind "none" row, which purged_movies reads as purged: later passes left the micrograph out though every file was
    in place. Only a micrograph with nothing left to move is recorded so."""
    prj = Project(str(tmp_path / "p"))
    _, _, mids, _ = _raw_project(prj, tmp_path, "queued")
    storage.quarantine(prj, mids[:1], "q1", confirm=1, log=lambda *a: None)
    assert mids[0] not in storage.purged_movies(prj)

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tutorial Stop and extraction resume with synthetic process and disk state."""
import io
import json
import os
import sys
import tarfile
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from celeris import gpulock, tutorial as tut, tutorial_api


@pytest.mark.parametrize("recorded, observed", [(None, None), (10.0, 10.01)])
def test_stop_refuses_a_pid_without_verifiable_identity(monkeypatch, tmp_path, recorded, observed):
    monkeypatch.setattr(gpulock, "proc_alive", lambda pid: True)
    monkeypatch.setattr(tut, "_command", lambda pid: None)
    monkeypatch.setattr(tut, "_started", lambda pid: observed)
    monkeypatch.setattr(tut, "_busy", lambda data_dir: True)
    sent = []
    monkeypatch.setattr(tut.os, "kill", lambda pid, sig: sent.append(pid))
    progress = dict(state="running", pid=12345, pid_start=recorded)
    (tmp_path / tut.PROGRESS).write_text(json.dumps(progress), encoding="utf-8")

    router = tutorial_api.learn_router(lambda: SimpleNamespace(root=str(tmp_path)))
    stop = next(route.endpoint for route in router.routes if route.path.endswith("/stop"))
    with monkeypatch.context() as m:
        m.setattr(tut.sys, "platform", "win32")
        with pytest.raises(HTTPException) as refusal:
            stop()

    assert sent == []
    assert refusal.value.status_code == 409 and "cannot be stopped safely" in refusal.value.detail


@pytest.mark.parametrize("recorded, observed, command", [(10, 10, None), (None, None, "worker")])
def test_stop_accepts_a_matching_start_time_or_worker_command(monkeypatch, tmp_path, recorded, observed, command):
    monkeypatch.setattr(gpulock, "proc_alive", lambda pid: True)
    if command == "worker":
        command = f"{sys.executable} -m celeris.tutorial _run betagal {tmp_path}"
    monkeypatch.setattr(tut, "_command", lambda pid: command)
    monkeypatch.setattr(tut, "_started", lambda pid: observed)
    monkeypatch.setattr(tut, "_busy", lambda data_dir: True)
    sent = []
    monkeypatch.setattr(tut.os, "kill", lambda pid, sig: sent.append(pid))
    progress = dict(state="running", pid=12345, pid_start=recorded)
    (tmp_path / tut.PROGRESS).write_text(json.dumps(progress), encoding="utf-8")

    assert "stop_error" not in tut.stop_download(str(tmp_path))
    assert sent == [12345]


def test_disk_check_credits_a_partial_extracted_member(monkeypatch, tmp_path):
    data = tmp_path / tut.DATA
    data.mkdir()
    archive = data / "data.tar"
    member = tarfile.TarInfo("movie.bin")
    member.size = 1000
    with tarfile.open(archive, "w") as tar:
        tar.addfile(member, io.BytesIO(b"x" * member.size))
    f = tut.File(archive.name, (), archive.stat().st_size, "", True)
    ds = replace(tut.dataset("betagal"), files=(f,), members=(tut.Member(member.name, member.size, ""),), project_gb=0)
    monkeypatch.setitem(tut.DATASETS, ds.name, ds)
    (data / "movie.bin.part").write_bytes(b"x" * 700)
    monkeypatch.setattr(tut.shutil, "disk_usage", lambda _: SimpleNamespace(free=300))

    sp = tut.space(ds.name, str(tmp_path))

    assert sp["ok"] and sp["unpack_bytes"] == 300


@pytest.mark.parametrize("data_exists", [False, True])
def test_disk_check_separates_project_and_data_volumes(monkeypatch, tmp_path, data_exists):
    project_volume, data_volume = tmp_path / "project-volume", tmp_path / "data-volume"
    project_volume.mkdir()
    data_volume.mkdir()
    data = data_volume / "downloads"
    if data_exists:
        data.mkdir()
    data_probe = data if data_exists else data_volume
    real_stat = os.stat
    devices = {project_volume: 1, data_probe: 2}
    available = {project_volume: 10_000_000_000, data_probe: 7_000_000_000}

    def volume_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        device = devices.get(Path(path)) if not isinstance(path, int) else None
        return os.stat_result(result[:2] + (device,) + result[3:]) if device is not None else result

    monkeypatch.setattr(tut.os, "stat", volume_stat)
    monkeypatch.setattr(tut.shutil, "disk_usage", lambda path: SimpleNamespace(free=available[Path(path)]))
    root = str(project_volume / "project")

    sp = tut.space("betagal", root, str(data))
    assert sp["ok"] and [v["checked"] for v in sp["volumes"]] == [str(data_probe), str(project_volume)]
    available[project_volume] = 8_000_000_000
    short = tut.space("betagal", root, str(data))
    assert not short["ok"] and str(project_volume) in short["message"]
    available[project_volume] = 10_000_000_000
    available[data_probe] = 10_000_000_000
    devices[data_probe] = 1
    assert not tut.space("betagal", root, str(data))["ok"]


@pytest.mark.parametrize("stage, legacy", [("import", False), ("motion", False), ("import", True)],
                         ids=["import", "motion", "legacy-import"])
def test_tutorial_resumes_after_job_commit_before_stage_save(monkeypatch, tmp_path, stage, legacy):
    import numpy as np
    import tifffile
    from celeris import project as project_module

    root = str(tmp_path)
    project = project_module.Project(root)
    data = tmp_path / tut.DATA
    movie = data / "relion30_tutorial" / "Movies" / "test.tiff"
    movie.parent.mkdir(parents=True)
    tifffile.imwrite(movie, np.zeros((4, 16, 16), np.uint8), photometric="minisblack")
    os.utime(movie, (0, 0))
    tut.write_state(root, dict(dataset="betagal", data_dir=str(data), chain={}))
    save = tut.write_state

    def interrupt(root, state):
        if stage in state["chain"]:
            raise KeyboardInterrupt
        save(root, state)

    with monkeypatch.context() as m:
        m.setattr(tut, "write_state", interrupt)
        if legacy:
            m.setattr(project_module, "new_job_params", lambda **kw: nullcontext())
        with pytest.raises(KeyboardInterrupt):
            tut.build_chain(root)

    assert stage not in tut.read_state(root)["chain"]
    before = set(project.jobs()["name"])
    assert len(before) == (1 if stage == "import" else 2)
    state = tut.build_chain(root)
    jobs = project.jobs()
    assert list(jobs["type"]) == ["Import", "MotionCtf", "Pick", "Extract", "Class2D", "Select",
                                  "InitialModel", "Refine3D", "Sharpen"]
    assert before <= set(state["chain"].values()) == set(jobs["name"])
    assert project.movie_count(state["chain"]["import"]) == 1
    assert tut.build_chain(root)["chain"] == state["chain"]


def test_tutorial_makes_again_a_job_made_but_never_queued(monkeypatch, tmp_path):
    """The worker stopped after the MotionCtf row was made and before it was queued: the row (running as made, then
    failed when its process was found gone) was taken as the stage, Pick queued on it, and the chain could not run.
    A row that never reached the queue is made again; the chain goes on from the new one."""
    import numpy as np
    import tifffile
    from celeris import project as project_module, scheduler

    root = str(tmp_path)
    project = project_module.Project(root)
    data = tmp_path / tut.DATA
    movie = data / "relion30_tutorial" / "Movies" / "test.tiff"
    movie.parent.mkdir(parents=True)
    tifffile.imwrite(movie, np.zeros((4, 16, 16), np.uint8), photometric="minisblack")
    tut.write_state(root, dict(dataset="betagal", data_dir=str(data), chain={}))
    real = scheduler.queue_made

    def stop_before_queueing(prj, j):
        if j.type == "MotionCtf":
            raise KeyboardInterrupt
        real(prj, j)

    with monkeypatch.context() as m:
        m.setattr(scheduler, "queue_made", stop_before_queueing)
        with pytest.raises(KeyboardInterrupt):
            tut.build_chain(root)
    stale, = [r.name for r in project.jobs().itertuples() if r.type == "MotionCtf"]
    assert project.job(stale).status != "queued" and "motion" not in tut.read_state(root)["chain"]
    state = tut.build_chain(root)
    motion = state["chain"]["motion"]
    assert motion != stale and project.job(motion).status == "queued"
    assert project.job(state["chain"]["pick"]).inputs == [project.job(motion).id]


@pytest.mark.parametrize("recovery", ["update", "crash"])
def test_dashboard_recovers_a_tutorial_before_its_jobs_are_queued(monkeypatch, tmp_path, recovery):
    from celeris import webapp
    from celeris.project import Project

    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    tutorial = Project(str(tmp_path / "tutorial"))
    other = Project(str(tmp_path / "other"))
    data = tmp_path / "tutorial" / tut.DATA
    data.mkdir()
    tut.write_state(tutorial.root, dict(dataset="betagal", data_dir=str(data), chain={}))
    (data.parent / tut.PROGRESS).write_text(json.dumps(dict(
        dataset="betagal", state="running", phase="download", pid=12345, data_dir=str(data))), encoding="utf-8")

    workdir = tmp_path / "web"
    with tut._lock(str(data)):
        assert tut.status(tutorial.root)["state"] == "running" and tutorial.jobs().empty
        app = webapp.create(str(workdir), project_dir=tutorial.root, port=18792)
        try:
            assert app.state.serve(other.root, recent=True) == "ok"
            if recovery == "update":
                state = app.state.updates.hooks["state"]()
                assert state["project"] == other.root and state["projects"] == [tutorial.root]
        finally:
            app.state.stop_loops(timeout=5)

        if recovery == "crash":
            record_path, = workdir.glob("served-*-18792.json")
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record_path.write_text(json.dumps(dict(record, clean=False)), encoding="utf-8")
            recovered = webapp.create(str(workdir), port=18792)
            try:
                assert set(recovered.state.serving) == {tutorial.root}
            finally:
                recovered.state.stop_loops(timeout=5)


@pytest.mark.parametrize("worker_started, keep", [(10.0, True), (20.0, False)], ids=["queueing", "stale"])
def test_update_keeps_a_downloaded_tutorial_while_its_worker_queues_jobs(monkeypatch, tmp_path, worker_started, keep):
    from celeris import webapp
    from celeris.project import Project

    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    pid = 12345
    proc_alive = gpulock.proc_alive
    monkeypatch.setattr(gpulock, "proc_alive", lambda p: p == pid or proc_alive(p))
    monkeypatch.setattr(tut, "_started", lambda p: worker_started)
    monkeypatch.setattr(tut, "_command", lambda p: None)
    tutorial = Project(str(tmp_path / "tutorial"))
    other = Project(str(tmp_path / "other"))
    data = tmp_path / "tutorial" / tut.DATA
    data.mkdir()
    tut.write_state(tutorial.root, dict(dataset="betagal", data_dir=str(data), chain={}))
    (data.parent / tut.PROGRESS).write_text(json.dumps(dict(
        dataset="betagal", state="downloaded", phase="done", pid=pid, pid_start=10.0, data_dir=str(data))),
        encoding="utf-8")

    app = webapp.create(str(tmp_path / "web"), project_dir=tutorial.root)
    try:
        assert app.state.serve(other.root, recent=True) == "ok"
        assert tutorial.jobs().empty
        assert app.state.updates.hooks["state"]()["projects"] == ([tutorial.root] if keep else [])
    finally:
        app.state.stop_loops(timeout=5)

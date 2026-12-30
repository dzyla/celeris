# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's job queue: a queued job runs only when its inputs have finished, fails with the reason when one
of them failed, waits behind a Select job that waits for the user; waiting / queued jobs can be cancelled.

    pytest -q tests/test_scheduler.py
"""
import json
import sys
import time
from types import SimpleNamespace

import pytest

from celeris.project import Project
from celeris.scheduler import cancel, next_job, queue_state, waiting_select


def _job(p, type_, inputs=(), status="finished", label=""):
    j = p.new_job(type_, {}, list(inputs), label)
    p.set_status(j, status, {})
    return j


def test_queue_order_dependencies_and_failures(tmp_path):
    p = Project(str(tmp_path / "prj"))
    c2 = _job(p, "Class2D", label="c2")
    sel = waiting_select(p, c2)                                   # waits for the user's choice of classes
    assert p.job(sel.id).status == "waiting" and p.job(sel.id).params["source"] == c2.id
    im = _job(p, "InitialModel", [sel], "queued", "after_choice")  # queued on the waiting selection
    r3 = _job(p, "Refine3D", [c2], "queued", "ready")             # its input is finished
    assert next_job(p).id == r3.id                                # the waiting selection holds InitialModel back
    p.set_status(p.job(r3.id), "finished", {})
    assert next_job(p) is None
    st = queue_state(p)
    assert st["waiting"] == [sel.name] and st["queued"] == [im.name]
    cancel(p, sel)                                                # the user drops the selection
    assert next_job(p) is None and p.job(im.id).status == "failed"
    assert "did not finish" in p.summary_of(im)["error"]


def test_finished_input_releases_queued_job(tmp_path):
    p = Project(str(tmp_path / "prj"))
    a = _job(p, "Class2D", status="queued", label="first")
    b = _job(p, "Refine3D", [a], "queued", "second")
    assert next_job(p).id == a.id                                 # no inputs: runs first
    p.set_status(p.job(a.id), "finished", {})
    assert next_job(p).id == b.id


def test_auto_placement_skips_unsupported_gpu_from_install(tmp_path, monkeypatch, caplog):
    from celeris import gpulock, installer
    from celeris.scheduler import place

    installer.write_record(str(tmp_path), {"source": "release", "complete": True, "build": {"kind": "cuda"},
                                           "supported_cuda_uuids": ["GPU-new"],
                                           "unsupported_cuda_uuids": ["GPU-old"]})
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "env"))
    monkeypatch.setenv("CELERIS_DEVICE", "cuda")
    monkeypatch.setattr(gpulock, "gpu_table", lambda: [
        {"index": 0, "uuid": "GPU-old", "name": "GTX 1080"},
        {"index": 1, "uuid": "GPU-new", "name": "RTX 5090"},
    ])
    p = Project(str(tmp_path / "project"))
    auto = p.new_job("Refine3D", {"gpus": "auto"}, [], "auto")
    assert place(auto, {0: 0, 1: 1}) is None
    assert place(auto, {0: 0, 1: 0}) == [1]
    assert "GTX 1080" in caplog.text and "skip" in caplog.text.lower()
    explicit = p.new_job("Refine3D", {"gpus": "0"}, [], "explicit")
    assert place(explicit, {0: 0, 1: 0}) == [0]
    (tmp_path / installer.RECORD).unlink()
    assert place(auto, {0: 0, 1: 1}) == [0]


@pytest.mark.parametrize("selector, queue_index, installed, expected", [
    ("GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", 0, True, "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"),
    ("2", 2, True, "2"),
    # no install record (a pip / checkout install): the inherited UUID mask's own entry - "0" would be physical GPU 0,
    # which need not be the masked card
    ("GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", 0, False, "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"),
], ids=["uuid", "numeric", "legacy"])
def test_auto_launch_keeps_cuda_gpu_identity_without_smi(tmp_path, monkeypatch, selector, queue_index, installed,
                                                        expected):
    from celeris import gpu, gpulock, installer, scheduler

    uuid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    if installed:
        installer.write_record(str(tmp_path), {"source": "release", "complete": True, "build": {"kind": "cuda"},
                                               "supported_cuda_uuids": [f"GPU-{uuid}"]})
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "env"))
    monkeypatch.setenv("CELERIS_DEVICE", "cuda")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", selector)
    for key in ("CELERIS_QUEUE_GPUS", "CELERIS_GPUS", "CELERIS_GPU_MAP", "CELERIS_MIG_PICKED",
                "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(gpu, "_HOST", ["test"])
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: [])
    monkeypatch.setattr(gpu, "probe", lambda: {"kind": "cuda", "vendor": "NVIDIA (CUDA)", "gpus": [
        {"index": 0, "uuid": uuid, "name": "RTX 5090", "total_gb": 32, "free_gb": 30},
    ]})
    launched = {}
    real_popen = scheduler.subprocess.Popen

    def popen(cmd, **kw):
        if "celeris.scheduler" not in cmd:
            return real_popen(cmd, **kw)
        launched.update(kw["env"])
        return SimpleNamespace(pid=99999)

    monkeypatch.setattr(scheduler.subprocess, "Popen", popen)
    p = Project(str(tmp_path / "project"))
    job = p.new_job("Refine3D", {"gpus": "auto"}, [], "auto")
    p.set_status(job, "queued")
    pool = scheduler.queue_gpus()
    assert pool == [queue_index]
    gpus = scheduler.place(job, dict.fromkeys(pool, 0))
    assert gpus == [queue_index]
    scheduler.start(p, job, gpus=gpus, stdout=None)
    assert launched["CELERIS_GPU_MAP"] == str(queue_index)
    assert launched["CUDA_VISIBLE_DEVICES"] == expected


def test_stop_running_job_and_job_process(tmp_path):
    import os
    import subprocess
    from celeris.scheduler import start, stop
    p = Project(str(tmp_path / "prj"))
    j = _job(p, "Refine3D", status="queued", label="long")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)   # stands in for the job's process
    p.set_status(j, "running", pid=proc.pid)
    assert p.is_running(p.job(j.id))
    stop(p, j, grace=2)
    assert proc.wait(timeout=10) != 0
    assert p.job(j.id).status == "cancelled" and p.summary_of(j)["error"] == "stopped by the user"
    after = _job(p, "Class3D", [j], "queued", "after")                  # queued on a stopped job: fails
    assert next_job(p) is None and p.job(after.id).status == "failed"
    try:
        stop(p, j)
        raise AssertionError("a cancelled job cannot be stopped")
    except ValueError:
        pass
    bad = _job(p, "Select", status="queued", label="nosource")        # its own process records how it ended
    pr = start(p, bad, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert p.job(bad.id).params["run_pid"] == pr.pid and pr.wait(timeout=120) != 0
    assert p.job(bad.id).status == "failed" and "no classification" in p.summary_of(bad)["error"]
    assert os.getpid() != pr.pid


@pytest.mark.skipif(sys.platform != "linux", reason="needs POSIX GPU ledger")
def test_uuid_mask_order_does_not_change_gpu_ledger_slots(tmp_path, monkeypatch):
    from celeris import gpu, gpulock, scheduler

    ledger_path = tmp_path / "ledger"
    (ledger_path / "gpus").mkdir(parents=True)
    (ledger_path / "tickets").mkdir()
    ledgers = [gpulock.Ledger(str(ledger_path)) for _ in range(2)]
    monkeypatch.setattr(gpulock, "ledger", lambda: ledgers[int(scheduler._cuda_uuid_mask()[0] == "GPU-B")])
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: [])
    monkeypatch.setattr(gpu, "probe", lambda: {"kind": "cuda", "gpus": [
        {"index": i, "uuid": u.removeprefix("GPU-"), "free_gb": 30.0}
        for i, u in enumerate(scheduler._cuda_uuid_mask())]})
    first, second = (Project(str(tmp_path / name)) for name in ("first", "second"))
    j1 = first.new_job("Refine3D", {"gpus": "0"})
    j2 = second.new_job("Refine3D", {"gpus": "1"})
    first.set_status(j1, "queued")
    second.set_status(j2, "queued")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-A,GPU-B")
    placed = scheduler.claim_job(first, j1, [0, 1])
    assert placed is not None
    try:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-B,GPU-A")
        other = scheduler.claim_job(second, j2, [0, 1])
        if other is not None:
            other.hold.release()
        assert other is None
    finally:
        placed.hold.release()
        ledgers[1].drop_ticket(gpulock.job_key(second.root, j2.id))


@pytest.mark.skipif(sys.platform != "linux", reason="needs POSIX GPU ledger")
@pytest.mark.parametrize("mask, smi_back", [("GPU-E,GPU-B", True), ("GPU-e1,GPU-b2", True), ("GPU-e1,GPU-b2", False)],
                         ids=["uuids", "prefixes", "prefixes-no-smi"])
def test_a_slot_claimed_on_the_uuid_mask_launches_there_when_nvidia_smi_returns(tmp_path, monkeypatch, mask, smi_back):
    """A slot claimed while nvidia-smi did not answer: the job's number indexes the inherited UUID mask (0 = the
    mask's first card, here GPU-E). nvidia-smi answering again by the launch, the number was taken as nvidia-smi's,
    and the job ran on GPU-A, which it holds no slot of. It runs on the card it holds (a mask may name cards by UUID
    prefixes)."""
    from celeris import gpu, gpulock, scheduler

    ledger_path = tmp_path / "ledger"
    (ledger_path / "gpus").mkdir(parents=True)
    (ledger_path / "tickets").mkdir()
    led = gpulock.Ledger(str(ledger_path))
    monkeypatch.setattr(gpulock, "ledger", lambda: led)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    for key in ("CELERIS_QUEUE_GPUS", "CELERIS_GPUS", "CELERIS_GPU_MAP", "CELERIS_MIG_PICKED",
                "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    table = []
    full = {"E": "E", "B": "B", "e1": "e1f00d", "b2": "b2f00d"}          # (the cards' UUIDs; the mask: these or prefixes)
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: list(table))
    monkeypatch.setattr(gpu, "probe", lambda: {"kind": "cuda", "gpus": [
        {"index": i, "uuid": full[u.removeprefix("GPU-")], "free_gb": 30.0}
        for i, u in enumerate(scheduler._cuda_uuid_mask())]})
    p = Project(str(tmp_path / "project"))
    j = p.new_job("Refine3D", {"gpus": "0"})
    p.set_status(j, "queued")
    placed = scheduler.claim_job(p, j, [0, 1])
    first = mask.split(",")[0]
    assert placed is not None and placed.gpus == [0] and placed.hold.uuids == ["GPU-" + full[first[4:]]]
    if smi_back:
        table[:] = [dict(index=i, uuid=f"GPU-{c}", name="card", procs=[])
                    for i, c in enumerate(["A", "B", "C", "D", full[first[4:]]])]
    launched = {}

    def popen(cmd, **kw):
        launched.update(kw["env"])
        return SimpleNamespace(pid=99999)
    monkeypatch.setattr(scheduler.subprocess, "Popen", popen)
    try:
        scheduler.start(p, j, gpus=placed.gpus, hold=placed.hold, stdout=None)
    finally:
        placed.hold.release()
    assert launched["CUDA_VISIBLE_DEVICES"] == "GPU-" + full[first[4:]]    # the held card by its full UUID


@pytest.mark.skipif(sys.platform != "linux", reason="needs POSIX process groups and /proc")
def test_stop_kills_term_ignoring_child_after_leader_exits(tmp_path):
    import os
    import signal
    import subprocess
    import time
    from pathlib import Path
    from celeris.scheduler import stop

    child = ("import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
             "print(os.getpid(), flush=True); time.sleep(60)")
    leader = ("import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', sys.argv[1]]); "
              "time.sleep(60)")
    p = Project(str(tmp_path / "project"))
    job = _job(p, "Refine3D", status="queued")
    with subprocess.Popen([sys.executable, "-c", leader, child, "celeris.scheduler"],
                          start_new_session=True, stdout=subprocess.PIPE, text=True) as proc:
        try:
            pid = int(proc.stdout.readline())
            p.set_status(job, "running", pid=proc.pid)
            stop(p, job, grace=0.8)
            assert proc.wait(timeout=3) == -signal.SIGTERM
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                try:
                    if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                        break
                except (FileNotFoundError, ProcessLookupError):   # reaped between open and read: ESRCH
                    break
                time.sleep(0.02)
            else:
                pytest.fail("child was still running after the stop grace period")
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_movie_jobs_from_the_dashboard(tmp_path):
    """Import from a folder is finished when made; MotionCtf -> Pick -> Extract queued on each other run as one
    chain; an empty optional field (Pick threshold) is None, an empty required one an error."""
    import numpy as np
    import pytest
    from celeris.jobspec import coerce
    from celeris.pipeline import MotionSettings, PickSettings
    from celeris.scheduler import movie_chain, queue_job
    mv = tmp_path / "movies"
    mv.mkdir()
    for i in range(2):
        (mv / f"m{i}.tif").write_bytes(np.zeros(16, np.uint8).tobytes())
    (mv / "gain.tif").write_bytes(b"x")
    p = Project(str(tmp_path / "prj"))
    imp = queue_job(p, "Import", {}, {"movies": str(mv)})
    assert imp.status == "finished" and len(p.movies(imp)) == 2          # the gain reference is not a movie
    mc = queue_job(p, "MotionCtf", {"movies": imp.id}, {"apix": "1.1", "dose_total": "50"})
    pk = queue_job(p, "Pick", {"micrographs": mc.id}, {"diameter_a": "130", "threshold": ""})
    ex = queue_job(p, "Extract", {"picks": pk.id}, {"particle_a": "170"})
    assert p.job(pk.id).params["threshold"] is None
    assert [j.id for j in movie_chain(p, p.job(mc.id))] == [mc.id, pk.id, ex.id]
    assert next_job(p).id == mc.id
    with pytest.raises(ValueError, match="apix is required"):
        coerce(MotionSettings, {"apix": "", "dose_total": "50"})
    assert coerce(PickSettings, {"threshold": "0.3"})["threshold"] == 0.3


def test_pick_size_change_moves_the_automatic_particle_size(tmp_path):
    """An Extract job queued without a particle size takes 1.3 x the Pick job's diameter; when the queued Pick job's
    diameter changes, that automatic size (and the 2D mask that follows it) changes too, a size typed in does not."""
    import numpy as np
    from celeris.scheduler import change_settings, queue_job
    mv = tmp_path / "movies"
    mv.mkdir()
    (mv / "m0.tif").write_bytes(np.zeros(16, np.uint8).tobytes())
    p = Project(str(tmp_path / "prj"))
    imp = queue_job(p, "Import", {}, {"movies": str(mv)})
    mc = queue_job(p, "MotionCtf", {"movies": imp.id}, {"apix": "1.0", "dose_total": "50"})
    pk = queue_job(p, "Pick", {"micrographs": mc.id}, {"diameter_a": "120"})
    auto = queue_job(p, "Extract", {"picks": pk.id}, {"raw_box": "256", "box_px": "64"})
    typed = queue_job(p, "Extract", {"picks": pk.id}, {"particle_a": "170", "raw_box": "256", "box_px": "64"})
    assert p.job(auto.id).params["particle_a"] == 156.0
    change_settings(p, pk.id, {"diameter_a": "85"})
    assert abs(p.job(auto.id).params["particle_a"] - 110.5) < 1e-6
    assert p.job(typed.id).params["particle_a"] == 170.0


def test_settings_change_keeps_an_older_extracts_micrograph_gate(tmp_path):
    """Change settings on a queued Extract job made before the flags writes the current settings version and param
    gate_defaults, so its Gate keeps the defaults it was made with (miclimits._defaults_version: version 3 the 2,000 A
    astigmatism limit, version 4 the 3,000 A defocus and 8 A CTF-fit limits); a job of the current version gets no
    such param."""
    import numpy as np
    from celeris import miclimits as ml
    from celeris.scheduler import change_settings, queue_job
    mv = tmp_path / "movies"
    mv.mkdir()
    (mv / "m0.tif").write_bytes(np.zeros(16, np.uint8).tobytes())
    p = Project(str(tmp_path / "prj"))
    imp = queue_job(p, "Import", {}, {"movies": str(mv)})
    mc = queue_job(p, "MotionCtf", {"movies": imp.id}, {"apix": "1.0", "dose_total": "50"})
    pk = queue_job(p, "Pick", {"micrographs": mc.id}, {"diameter_a": "120"})
    old = queue_job(p, "Extract", {"picks": pk.id}, {"raw_box": "256", "box_px": "64"})
    v4 = queue_job(p, "Extract", {"picks": pk.id}, {"raw_box": "256", "box_px": "64"})
    new = queue_job(p, "Extract", {"picks": pk.id}, {"raw_box": "256", "box_px": "64"})
    p.update_params(p.job(old.id), settings_version=3)
    p.update_params(p.job(v4.id), settings_version=4)
    assert ml._legacy_of(p, p.job(old.id)) and not ml._legacy_of(p, p.job(new.id))
    for j in (old, v4, new):
        change_settings(p, j.id, {"box_px": "96"})
    o, o4, n = p.job(old.id), p.job(v4.id), p.job(new.id)
    from celeris.pipeline import ExtractSettings
    v = ExtractSettings.VERSION                 # (Change settings writes the current version)
    assert o.params["settings_version"] == v and o.params.get("gate_defaults") == 1 and ml._defaults_version(p, o) == 1
    assert o4.params["settings_version"] == v and ml._defaults_version(p, o4) == 2
    assert not n.params.get("gate_defaults") and not ml._legacy_of(p, n)


def test_streaming_class2d_starts_beside_its_running_extraction(tmp_path):
    p = Project(str(tmp_path / "prj"))
    ex = _job(p, "Extract", status="running", label="ex")
    plain = p.new_job("Class2D", {}, [ex], "plain")
    p.set_status(plain, "queued", {})
    live = p.new_job("Class2D", {"stream": True}, [ex], "live")
    p.set_status(live, "queued", {})
    assert next_job(p).id == live.id                        # the streaming one may start; the plain one waits
    assert next_job(p, stream_only=True).id == live.id
    p.set_status(p.job(live.id), "running", {})
    assert next_job(p) is None
    p.set_status(p.job(ex.id), "finished", {})
    assert next_job(p).id == plain.id and next_job(p, stream_only=True) is None


def test_light_jobs_beside_a_running_gpu_job(tmp_path):
    """While a GPU job runs, only a quick map job (scheduler.LIGHT_JOBS) is offered, to run on the CPU beside it."""
    from celeris.scheduler import LIGHT_JOBS
    p = Project(str(tmp_path / "p"))
    ref = _job(p, "Refine3D", label="done")
    _job(p, "Refine3D", status="running", label="gpu")
    _job(p, "Class3D", [ref], "queued", "waits")
    sh = _job(p, "Sharpen", [ref], "queued", "quick")
    assert "Sharpen" in LIGHT_JOBS
    assert next_job(p, light_only=True).id == sh.id
    assert next_job(p).type == "Class3D"            # the GPU queue itself is unchanged


def _lig(p, compounds, **kw):
    j = p.new_job("LigandRestraints", {}, [], "lig")
    j.params = dict(compounds=compounds, **kw)
    return j


def test_ligand_restraints_list_size_sets_the_lane(tmp_path):
    """A short LigandRestraints list (<= LIGAND_LIGHT_EMBEDDINGS embeddings: SMILES / file compounds x conformers) runs
    as a light CPU job beside GPU jobs; a longer list is an ordinary CPU job: never on a GPU, not started beside one as
    a light job. A CCD entry makes no embedding."""
    from celeris.scheduler import LIGAND_LIGHT_EMBEDDINGS, cpu_only, ligand_embeddings, light
    p = Project(str(tmp_path / "p"))
    few = "\n".join(f"L{i:02d} CCO" for i in range(20))               # 20 x 10 = the limit
    many = few + "\nL20 CCN"                                        # 21 x 10
    ccd = "\n".join(f"C{i:02d} ccd" for i in range(150))             # 150 CCD entries: no embedding
    assert LIGAND_LIGHT_EMBEDDINGS == 200
    assert ligand_embeddings(_lig(p, few)) == 200 and ligand_embeddings(_lig(p, many)) == 210
    assert ligand_embeddings(_lig(p, ccd)) == 0
    assert ligand_embeddings(_lig(p, "A CCO", conformers=50)) == 50
    assert light(_lig(p, few)) and cpu_only(_lig(p, few))
    assert not light(_lig(p, many)) and cpu_only(_lig(p, many))
    assert light(_lig(p, ccd))
    assert not light(_lig(p, "A CCO\nB CCN\nC CCC\nD CCCC", conformers=51)) and light(_lig(p, "A CCO", conformers=51))
    # the dashboard's CPU pass (light_only, accept=cpu_only) still starts a long list; its GPU passes never take it
    from celeris.scheduler import next_job as nj
    j = p.new_job("LigandRestraints", {"compounds": many}, [], "long")
    p.set_status(j, "queued", {})
    assert nj(p, light_only=True, where="local", accept=cpu_only).id == j.id
    assert nj(p, where="local", accept=lambda x: not cpu_only(x)) is None
    assert light(_lig(p, "not a valid list \x00"))                    # a list that cannot be read is judged by the job itself


@pytest.mark.parametrize("gpus", [[], [0]])
def test_python_driver_starts_a_long_ligand_list_on_the_cpu(tmp_path, monkeypatch, gpus):
    """A long LigandRestraints list is not a light job but never needs a GPU: the Python driver (api's _drive) starts it
    on the CPU, with or without a GPU in the queue, and takes no GPU slot for it (it waited for a free GPU, for ever on a
    machine without one)."""
    from celeris import api, scheduler
    p = Project(str(tmp_path / "p"))
    many = "\n".join(f"L{i:02d} CCO" for i in range(21))
    j = p.new_job("LigandRestraints", {"compounds": many}, [], "long")
    p.set_status(j, "queued", {})
    assert not scheduler.light(j) and scheduler.cpu_only(j)
    started, claimed = [], []
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: list(gpus))
    monkeypatch.setattr(scheduler, "claim_job", lambda pr, jb, *a, **k: claimed.append(jb.id))
    monkeypatch.setattr(scheduler, "start", lambda st, jid, **kw: (started.append(kw), type("P", (), {"pid": 1})())[1])
    api.Project(p.root)._drive(j)
    assert len(started) == 1 and started[0]["device"] == "cpu" and started[0]["gpus"] is None, started
    assert claimed == []


def test_reap_leaves_a_job_that_finished_meanwhile(tmp_path, monkeypatch):
    """reap_stale reads the list, then each job: one that finished in between (a Select job written in the
    dashboard's process) is not marked failed."""
    p = Project(str(tmp_path / "p"))
    j = _job(p, "Select", label="sel")                # finished
    rows = p.jobs()
    rows.loc[rows["id"] == j.id, "status"] = "running"  # the list as read just before it finished
    monkeypatch.setattr(p, "jobs", lambda *a, **k: rows)
    assert p.reap_stale() == []
    assert p.job(j.id).status == "finished"


def test_select_scheduled_ahead_and_inputs_changed(tmp_path):
    """A Select job queued on a classification that has not run, a job queued on it; the Select job's input changes
    (made again under a new number, the job after it follows) and its settings change while it is queued."""
    from celeris.scheduler import change_inputs, change_settings, queue_job, run_job
    p = Project(str(tmp_path / "prj"))
    c1 = _job(p, "Class2D", status="queued", label="c1")
    c2 = _job(p, "Class2D", status="finished", label="c2")
    sel = queue_job(p, "Select", {"source": c1.id}, {"mode": "wait"})
    im = p.new_job("InitialModel", {"particles": sel.id}, [sel], "after_sel")
    p.set_status(im, "queued", {})
    assert p.job(sel.id).status == "queued" and next_job(p).id == c1.id     # the Select waits for its classification
    new = change_inputs(p, sel, {"source": c2.id})
    assert new.id != sel.id and new.params["source"] == c2.id and new.inputs == [c2.id] and new.status == "queued"
    assert p.job(im.id).inputs == [new.id] and p.job(im.id).params["particles"] == new.id
    assert sel.id not in set(p.jobs()["id"].astype(int))                    # the old one went to the Trash
    change_settings(p, new, {"mode": "auto"})
    assert p.job(new.id).params["mode"] == "auto"
    change_settings(p, new, {"mode": "wait"})
    assert next_job(p).id in (c1.id, new.id)
    run_job(p, p.job(new.id), log=lambda *a: None)                           # mode wait: waits for the user
    assert p.job(new.id).status == "waiting" and next_job(p).id == c1.id     # InitialModel stays behind it
    try:
        change_settings(p, new, {"mode": "auto"})
        raise AssertionError("a waiting Select keeps its settings (the user chooses in the gallery)")
    except ValueError:
        pass


def test_curate_review_decisions_and_confirm(tmp_path):
    """A Curate job in review mode waits for the user; the user's verdicts override the limits; confirm finishes it
    with those counts, and accepted() follows them; it opens again while nothing used it."""
    from celeris import curate as cu
    from celeris import preprocess as pp
    from celeris.scheduler import queue_job, run_job
    import numpy as np
    p = Project(str(tmp_path / "prj"))
    movies = []
    for i in range(4):
        f = tmp_path / "raw" / f"m{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * 64)
        movies.append(str(f))
    imp = p.import_movies(movies)
    mc = p.new_job("MotionCtf", {}, [imp], "mc")
    for k, mid in enumerate(p.movies()["id"]):
        df = 12000.0 + 3000 * k
        p.add_micrograph(mc, int(mid), str(tmp_path / f"m{k}.mrc"), 1.0, (64, 64), pp.CTFFit(df, df, 0.0, 4.0 + 3 * k, 1.0, {}))
    p.set_status(mc, "finished", {})
    cur = queue_job(p, "Curate", {"micrographs": mc.id}, {"max_ctf_fit_a": "8"})   # fits 4, 7, 10, 13 Å: two out
    pick = p.new_job("Pick", {"curate": cur.id}, [mc, cur], "after_cur")
    p.set_status(pick, "queued", {})
    assert next_job(p).id == cur.id
    run_job(p, p.job(cur.id), log=lambda *a: None)
    assert p.job(cur.id).status == "waiting" and next_job(p) is None         # Pick waits for the review
    r = cu.review(p, cur)
    assert (r["kept"], r["rejected"], r["by_you"]) == (2, 2, 0)
    ids = [x["movie_id"] for x in r["rows"]]
    cu.set_decision(p, cur, [ids[0]], False)                                 # reject one the limits keep
    cu.set_decision(p, cur, [ids[3]], True)                                  # keep one they reject
    cu.set_decision(p, cur, [ids[2]], True)
    cu.set_decision(p, cur, [ids[2]], None)                                  # and back to the limits
    r = cu.review(p, cur)
    assert [x["keep"] for x in r["rows"]] == [False, True, False, True] and r["by_you"] == 2
    summ = cu.confirm(p, cur)
    assert p.job(cur.id).status == "finished" and (summ["accepted"], summ["rejected"]) == (2, 2)
    assert (summ["kept_by_you"], summ["rejected_by_you"]) == (1, 1)
    assert [cu.accepted(p, cur, i) for i in ids] == [False, True, False, True]
    assert next_job(p).id == pick.id                                         # the Pick job can run now
    try:
        cu.set_decision(p, cur, [ids[0]], True)
        raise AssertionError("a confirmed review is closed")
    except ValueError:
        pass
    cu.reopen(p, cur)
    assert p.job(cur.id).status == "waiting" and cu.review(p, cur)["kept"] == 2   # the verdicts are kept
    auto = queue_job(p, "Curate", {"micrographs": mc.id}, {"max_ctf_fit_a": "8", "mode": "auto"})
    run_job(p, p.job(auto.id), log=lambda *a: None)
    assert p.job(auto.id).status == "finished" and p.summary_of(auto)["accepted"] == 2
    assert np.isfinite(r["rows"][0]["ctf_fit_a"])


def test_mask_job_is_an_input(tmp_path):
    """A Sharpen / Refine3D job queued with mask = a MaskCreate job (itself queued) waits for it: the mask job is
    one of its inputs (a Sharpen started beside its queued MaskCreate and failed reading the mask)."""
    from celeris.jobs import Refine3DSettings, mask_jobs, refine3d_job
    from celeris.sharpen import SharpenSettings, sharpen_job
    p = Project(str(tmp_path / "prj"))
    ex = _job(p, "Extract")
    r = _job(p, "Refine3D", [ex])
    m = _job(p, "MaskCreate", [r], status="queued")
    s = sharpen_job(p, r, SharpenSettings(mask=str(m.id)))
    assert m.id in p.job(s.id).inputs
    p.set_status(s, "queued")
    assert next_job(p).id == m.id                         # the mask first; the Sharpen waits for it
    r2 = refine3d_job(p, ex, r, r, Refine3DSettings(mask=str(m.id)))
    assert m.id in p.job(r2.id).inputs
    assert mask_jobs(p, "auto") == [] and mask_jobs(p, "/x/mask.mrc") == []
    assert [j.id for j in mask_jobs(p, str(r.id))] == [r.id]          # a refinement's mask: it is waited for too


def test_changed_inputs_keep_lane_and_job_str(tmp_path):
    """A queued job made again with new inputs (change_inputs) still runs where it was sent (its lane parameter is
    not a setting); str(job) is the job's folder name."""
    from celeris.scheduler import change_inputs, queue_job
    p = Project(str(tmp_path / "prj"))
    c1 = _job(p, "Class2D", status="queued", label="c1")
    c2 = _job(p, "Class2D", status="finished", label="c2")
    sel = queue_job(p, "Select", {"source": c1.id}, {"mode": "wait"})
    lane = dict(name="gpu-cluster", gpus=2, queue="long")
    p.update_params(sel, lane=lane)
    new = change_inputs(p, sel, {"source": c2.id})
    assert new.id != sel.id and new.params.get("lane") == lane, new.params.get("lane")
    assert str(new) == new.name and f"{new}" == new.name


# ------------------------------------------------------------------------------------------------- races and stuck jobs
def test_rerun_of_a_running_movie_job_is_refused(tmp_path):
    """Run again on a movie job still running (a double click, MCP): it became queued and the queue started a second
    process writing the same files."""
    import os
    import pytest
    from celeris.scheduler import queue_rerun
    p = Project(str(tmp_path / "prj"))
    j = _job(p, "MotionCtf", status="queued", label="m")
    p.set_status(j, "running", pid=os.getpid())
    with pytest.raises(ValueError, match="is running"):
        queue_rerun(p, j)
    assert p.job(j.id).status == "running"


def test_stop_in_a_project_with_mcp_in_its_path(tmp_path):
    """A job's process names its project; a folder like mcp1_prj read as "runs inside the MCP server": never stoppable."""
    import subprocess
    import sys
    from celeris.scheduler import stop
    p = Project(str(tmp_path / "mcp1_prj"))
    j = _job(p, "Refine3D", status="queued", label="x")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "-m", "celeris.scheduler", p.root],
                            start_new_session=True)
    p.set_status(j, "running", pid=proc.pid)
    try:
        stop(p, j, grace=1)
        assert proc.wait(timeout=10) != 0
    finally:
        proc.kill()
        proc.wait()
    assert p.job(j.id).status == "cancelled"


def test_a_process_number_used_again_is_not_the_job(tmp_path):
    """After a restart the job's process number may be another program's: the job stayed "running" (blocking its GPUs),
    and Stop signalled that program."""
    import subprocess
    import time
    from celeris.scheduler import stop
    p = Project(str(tmp_path / "prj"))
    for k in range(2):
        j = _job(p, "Refine3D", status="queued", label=f"x{k}")
        p.set_status(j, "running")
    a, b = [p.job(int(i)) for i in p.jobs()["id"]]
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        p.update_params(a, run_pid=proc.pid, run_started=time.time() - 7200)
        assert not p.is_running(p.job(a.id))
        stop(p, p.job(a.id), grace=1)                         # before the queue reaped it: nothing signalled
        assert p.job(a.id).status == "cancelled"
        time.sleep(0.3)
        assert proc.poll() is None
        p.update_params(b, run_pid=proc.pid, run_started=time.time() - 7200)
        assert p.reap_stale() == [b.name] and p.job(b.id).status == "failed"
        p.update_params(p.job(a.id), run_started=time.time())   # (a process started with its job counts)
        p.set_status(p.job(a.id), "running", pid=proc.pid)
        assert p.is_running(p.job(a.id))
    finally:
        proc.kill()
        proc.wait()


def test_two_queues_never_start_a_job_twice(tmp_path, monkeypatch):
    """Two dashboards (or a dashboard and a script) both read the job as queued: both started it. A job cancelled after
    the queue read it stays cancelled."""
    import pytest
    from celeris import scheduler

    class P:
        pid = 99999
    calls = []
    popen = scheduler.subprocess.Popen
    monkeypatch.setattr(scheduler.subprocess, "Popen", lambda cmd, **k: (calls.append(cmd), P())[1]
                        if "celeris.scheduler" in cmd else popen(cmd, **k))
    p = Project(str(tmp_path / "prj"))
    j = _job(p, "Sharpen", status="queued", label="x")
    seen = p.job(j.id)
    scheduler.start(p, seen, stdout=None)
    with pytest.raises(ValueError, match="no longer queued"):
        scheduler.start(p, seen, stdout=None)
    assert len(calls) == 1
    k = _job(p, "Sharpen", status="queued", label="y")
    seen = p.job(k.id)
    cancel(p, k)
    with pytest.raises(ValueError, match="no longer queued"):
        scheduler.start(p, seen, stdout=None)
    assert p.job(k.id).status == "cancelled" and len(calls) == 1


def test_a_gpus_setting_that_can_never_be_given(tmp_path):
    """gpus="first" raised out of next_job at every look: the whole queue stopped. A GPU the queue does not have kept
    the job queued for ever. Both now fail, with the reason; the jobs behind them run."""
    from celeris.scheduler import can_ever_start, place
    p = Project(str(tmp_path / "prj"))
    junk = p.new_job("Sharpen", dict(gpus="first"), [], "a")
    p.set_status(junk, "queued", {})
    far = p.new_job("Sharpen", dict(gpus="5"), [], "b")
    p.set_status(far, "queued", {})
    ok = _job(p, "Sharpen", status="queued", label="c")
    use = {0: 0, 1: 0}
    j = next_job(p, accept=lambda x: can_ever_start(x, use) and place(x, use) is not None, where="local")
    assert j.id == ok.id
    assert p.job(junk.id).status == "failed" and "gpus setting" in p.summary_of(junk)["error"]
    assert p.job(far.id).status == "failed" and "asks for GPU 5" in p.summary_of(far)["error"]


def test_a_job_that_fails_keeps_what_it_wrote(tmp_path, monkeypatch):
    """run_job's failure path wrote the parameters as they were when it started over the job's own (MotionCtf's
    `unreadable` counts, Extract's box)."""
    import contextlib
    import pytest
    import celeris.jobs as J
    import celeris.live as live
    from celeris.scheduler import run_job
    p = Project(str(tmp_path / "prj"))
    j = _job(p, "Sharpen", status="queued", label="a")

    class Spec:
        def run(self, project, job, log=None):
            project.update_params(project.job(job), written=1)
            raise RuntimeError("boom")
    monkeypatch.setattr(J, "registry", lambda: {"Sharpen": Spec()})
    monkeypatch.setattr(live, "live_maps", lambda *a, **k: contextlib.nullcontext())
    with pytest.raises(RuntimeError):
        run_job(p, j)
    assert p.job(j.id).status == "failed" and p.job(j.id).params.get("written") == 1


def _movie_project(tmp_path):
    """Two finished MotionCtf jobs of two movies (the second binned twice: another pixel size)."""
    import numpy as np
    from celeris import pipeline as pl
    from celeris.moviejobs import ImportSettings, import_job
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(2):
        (folder / f"m{i}.tif").write_bytes(np.random.default_rng(i).bytes(2048))
    p = Project(str(tmp_path / "prj"))
    imp = import_job(p, ImportSettings(movies=str(folder)))
    out = []
    for apix, lab in ((1.0, "one"), (2.0, "two")):
        mc = pl.motion_job(p, imp, pl.MotionSettings(apix=apix, dose_total=40, figures="none"), lab)
        for m in p.movies()["id"]:
            path = mc.per_movie("Micrographs", p.movie(m), ".mrc")
            p.write_mrc(path, np.zeros((64, 64), np.float32), apix)
            p.add_micrograph(mc, m, path, apix, (64, 64))
        pl.finish(p, mc)
        out.append(p.job(mc.id))
    return p, imp, out


def test_changed_inputs_reach_what_was_derived_from_them(tmp_path):
    """An Extract job queued on a Pick job names that job's micrographs: a Pick job moved to other micrographs left it
    reading the old ones (with the old box), and a MotionCtf job made again left it on a job in the Trash."""
    from celeris.scheduler import change_inputs, queue_job
    p, imp, (m1, m2) = _movie_project(tmp_path)
    pk = queue_job(p, "Pick", dict(micrographs=m1.id), dict(diameter_a=100.0, figures="none"))
    ex = queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=120.0))
    box = p.job(ex.id).params["box"]
    n = change_inputs(p, pk, dict(micrographs=m2.id))
    ex = p.job(ex.id)
    assert ex.params["picks"] == n.id and ex.params["micrographs"] == m2.id and ex.inputs == [n.id]
    assert ex.params["box"] != box                             # (a box in pixels at the new pixel size)

    m3 = queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    pk3 = queue_job(p, "Pick", dict(micrographs=m3.id), dict(diameter_a=100.0, figures="none"))
    ex3 = queue_job(p, "Extract", dict(picks=pk3.id), dict(particle_a=120.0))
    from celeris.moviejobs import ImportSettings, import_job
    (tmp_path / "more").mkdir()
    (tmp_path / "more" / "m9.tif").write_bytes(b"0" * 2048)
    imp2 = import_job(p, ImportSettings(movies=str(tmp_path / "more")))
    m4 = change_inputs(p, m3, dict(movies=imp2.id))
    assert p.job(pk3.id).params["micrographs"] == m4.id and p.job(ex3.id).params["micrographs"] == m4.id


def test_changed_inputs_keep_particles_with_their_poses(tmp_path):
    """A refinement queued on a queued refinement takes that job's particles and its poses: when that job moved to other
    particles, the poses followed and the particles did not."""
    from celeris.scheduler import change_inputs, queue_job
    p = Project(str(tmp_path / "prj"))
    x, y = _job(p, "Extract", label="x"), _job(p, "Extract", label="y")
    m = _job(p, "ImportMap", label="m")
    a = queue_job(p, "Refine3D", dict(particles=x.id, reference=m.id), {})
    b = queue_job(p, "Refine3D", dict(particles=a.id, reference=a.id), {})
    assert b.params["particles"] == x.id and b.params["poses"] == a.id
    n = change_inputs(p, a, dict(particles=y.id))
    b = p.job(b.id)
    assert b.params["poses"] == n.id and b.params["reference"] == n.id and b.params["particles"] == y.id
    assert x.id not in b.inputs and y.id in b.inputs


def test_changed_inputs_of_a_select_reach_its_initial_model(tmp_path):
    """An InitialModel queued on a Select job keeps select= and class2d= (its classes are read when it runs): both
    stayed on the old jobs, one in the Trash."""
    from celeris.scheduler import change_inputs, queue_job
    p = Project(str(tmp_path / "prj"))
    c1, c2 = _job(p, "Class2D", label="c"), _job(p, "Class2D", label="d")
    s = queue_job(p, "Select", dict(source=c1.id), dict(mode="wait"))
    im = queue_job(p, "InitialModel", dict(class2d=s.id), {})
    n = change_inputs(p, s, dict(source=c2.id))
    im = p.job(im.id)
    assert im.params["select"] == n.id and im.params["class2d"] == c2.id and im.inputs == [n.id]


def test_changed_inputs_cannot_make_a_loop(tmp_path):
    """A job given a job queued on it as its input: each waits for the other, queued for ever."""
    import pytest
    from celeris.scheduler import change_inputs, queue_job
    p = Project(str(tmp_path / "prj"))
    c1 = _job(p, "Class2D", label="c")
    s1 = queue_job(p, "Select", dict(source=c1.id), dict(mode="wait"))
    c2 = queue_job(p, "Class2D", dict(particles=s1.id), {})
    with pytest.raises(ValueError, match="is queued on"):
        change_inputs(p, s1, dict(source=c2.id))
    assert p.job(s1.id).status == "queued"


def test_changed_inputs_of_a_job_the_queue_started_meanwhile(tmp_path, monkeypatch):
    """change_inputs makes the new job first (seconds for some types); a queue starting the old one meanwhile left it
    running while its folder went to the Trash and the new one was queued beside it. Now the change is refused, the
    new job removed, the running one left alone."""
    import os
    import pytest
    from celeris import jobs as jobs_mod
    from celeris.scheduler import _claim, change_inputs, queue_job
    p = Project(str(tmp_path / "prj"))
    c1 = _job(p, "Class2D", label="c1")
    c2 = _job(p, "Class2D", label="c2")
    sel = queue_job(p, "Select", {"source": c1.id}, {"mode": "auto"})
    real = jobs_mod.new_job

    def claimed_meanwhile(*a, **k):                  # the queue takes the old job while the new one is made
        assert _claim(p, sel)
        return real(*a, **k)
    monkeypatch.setattr(jobs_mod, "new_job", claimed_meanwhile)
    with pytest.raises(ValueError, match="started before"):
        change_inputs(p, sel, {"source": c2.id})
    assert p.job(sel.id).status == "running" and os.path.isdir(p.job(sel.id).path)
    left = p.jobs()
    assert sorted(left[left["status"] != "deleted"]["id"]) == sorted([c1.id, c2.id, sel.id]), left[["name", "status"]]


def test_changed_settings_of_a_job_the_queue_started_meanwhile(tmp_path, monkeypatch):
    """change_settings wrote the whole parameters of the job as read at its start: a queue's claim in between (run_pid,
    run_host) was erased - the running job looked dead to the reaper and its GPUs free - and its job.json named
    settings it did not run with."""
    import os
    import pytest
    from celeris import jobspec
    from celeris.scheduler import _claim, change_settings, queue_job
    p = Project(str(tmp_path / "prj"))
    c1 = _job(p, "Class2D", label="c1")
    sel = queue_job(p, "Select", {"source": c1.id}, {"mode": "wait"})
    p.set_status(p.job(sel.id), "queued")
    real = jobspec.coerce

    def claimed_meanwhile(*a, **k):
        _claim(p, sel)
        return real(*a, **k)
    monkeypatch.setattr(jobspec, "coerce", claimed_meanwhile)
    with pytest.raises(ValueError, match="running"):
        change_settings(p, sel, {"mode": "auto"})
    j = p.job(sel.id)
    assert j.status == "running" and j.params.get("run_pid") == os.getpid() and j.params.get("mode") == "wait"


def test_cancel_of_a_job_the_queue_started_meanwhile(tmp_path, monkeypatch):
    """Cancel read the job queued, then wrote cancelled over the queue's running: the job ran on while the jobs queued
    on it failed ("did not finish")."""
    import pytest
    from celeris.scheduler import _claim
    p = Project(str(tmp_path / "prj"))
    a = _job(p, "Class2D", status="queued", label="a")
    real = p.summary_of

    def claimed_meanwhile(*x, **k):
        _claim(p, a)
        return real(*x, **k)
    monkeypatch.setattr(p, "summary_of", claimed_meanwhile)
    with pytest.raises(ValueError, match="is running"):
        cancel(p, a)
    assert p.job(a.id).status == "running"


def test_a_job_marked_running_on_another_machine(tmp_path):
    """A project moved, or a machine renamed, with a job left "running": it took every GPU of this queue, and could
    be neither stopped ("stop it there") nor deleted."""
    from celeris.scheduler import gpus_in_use, stop
    p = Project(str(tmp_path / "prj"))
    j = _job(p, "Refine3D", status="queued", label="x")
    p.set_status(j, "running")
    p.update_params(j, run_host="another-machine", run_pid=12345)
    assert gpus_in_use(p, 2) == {0: 0, 1: 0}
    stop(p, p.job(j.id))
    assert p.job(j.id).status == "cancelled" and "another-machine" in p.summary_of(j)["error"]
    p.delete_job(j)


def test_auto_placement_keeps_an_older_install_records_allowlist(tmp_path, monkeypatch):
    """An install record from before the denylist (supported_cuda_uuids only) still keeps automatic jobs off a card
    it does not list after a code-only update."""
    from celeris import gpulock, installer
    from celeris.scheduler import place

    installer.write_record(str(tmp_path), {"source": "release", "complete": True, "build": {"kind": "cuda"},
                                           "supported_cuda_uuids": ["GPU-new"]})
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "env"))
    monkeypatch.setenv("CELERIS_DEVICE", "cuda")
    monkeypatch.setattr(gpulock, "gpu_table", lambda: [
        {"index": 0, "uuid": "GPU-old", "name": "GTX 1080"},
        {"index": 1, "uuid": "GPU-new", "name": "RTX 5090"},
    ])
    p = Project(str(tmp_path / "project"))
    auto = p.new_job("Refine3D", {"gpus": "auto"}, [], "auto")
    assert place(auto, {0: 0, 1: 0}) == [1]
    assert place(auto, {0: 0, 1: 1}) is None


def test_launch_without_nvidia_smi_shows_the_child_the_card_it_holds(tmp_path, monkeypatch):
    """Claimed with nvidia-smi (physical GPU 1 = GPU-B), launched after it stopped answering under the inherited mask
    GPU-B,GPU-A: the child must see GPU-B (its hold), not the mask's entry at place 1 (GPU-A)."""
    from celeris import gpulock, scheduler

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbb,GPU-aaaa")
    for key in ("CELERIS_GPU_MAP", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: [])
    launched = {}
    real_popen = scheduler.subprocess.Popen

    def popen(cmd, **kw):
        if "celeris.scheduler" not in cmd:
            return real_popen(cmd, **kw)
        launched.update(kw["env"])
        return SimpleNamespace(pid=99999)

    monkeypatch.setattr(scheduler.subprocess, "Popen", popen)
    hold = SimpleNamespace(gpus=[1], uuids=["GPU-bbbb"], fds=[], share=1, env=lambda: {},
                           release=lambda: None, handed_over=lambda pid: None)
    p = Project(str(tmp_path / "project"))
    job = p.new_job("Refine3D", {"gpus": "auto"}, [], "held")
    p.set_status(job, "queued")
    scheduler.start(p, job, gpus=[1], hold=hold, stdout=None)
    assert launched["CUDA_VISIBLE_DEVICES"] == "GPU-bbbb"
    assert launched["CELERIS_GPU_MAP"] == "1"


def _launch_env(monkeypatch, scheduler):
    launched = {}

    def popen(cmd, **kw):
        launched.update(kw["env"])
        return SimpleNamespace(pid=99999)
    monkeypatch.setattr(scheduler.subprocess, "Popen", popen)
    return launched


def test_a_backend_claim_launches_on_its_uuid_when_nvidia_smi_returns(tmp_path, monkeypatch):
    """Claimed without nvidia-smi on the backend's numbering (card B is the backend's 0); nvidia-smi answering by the
    launch numbers card A 0 in PCI order: the child gets B's UUID, never "0"."""
    from celeris import gpulock, scheduler
    for key in ("CUDA_VISIBLE_DEVICES", "CELERIS_GPU_MAP", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: [dict(index=0, uuid="GPU-A", name="A", procs=[]),
                                                          dict(index=1, uuid="GPU-B", name="B", procs=[])])
    launched = _launch_env(monkeypatch, scheduler)
    hold = SimpleNamespace(gpus=[0], uuids=["GPU-B"], fds=[], share=1, env=lambda: {}, backend=True,
                           release=lambda: None, handed_over=lambda pid: None)
    p = Project(str(tmp_path / "project"))
    job = p.new_job("Refine3D", {"gpus": "auto"}, [], "b")
    p.set_status(job, "queued")
    scheduler.start(p, job, gpus=[0], hold=hold, stdout=None)
    assert launched["CUDA_VISIBLE_DEVICES"] == "GPU-B"


def test_ledger_off_keeps_the_inherited_uuid_mask_and_rocm_masks_do_not_override(tmp_path, monkeypatch):
    """Ledger off, no nvidia-smi: under GPU-A,GPU-B the queue's 1 is GPU-B (the mask's entry, not physical 1). ROCm
    without its table: the child's ROCR_VISIBLE_DEVICES is the queue's numbers and no inherited HIP mask is left
    to override it."""
    from celeris import gpulock, scheduler
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: [])
    for key in ("CELERIS_GPU_MAP", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-A,GPU-B")
    launched = _launch_env(monkeypatch, scheduler)
    p = Project(str(tmp_path / "project"))
    job = p.new_job("Refine3D", {"gpus": "auto"}, [], "a")
    p.set_status(job, "queued")
    scheduler.start(p, job, gpus=[1], stdout=None)
    assert launched["CUDA_VISIBLE_DEVICES"] == "GPU-B"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,2")
    from celeris import gpu
    monkeypatch.setattr(gpu, "probe", lambda *a: {"kind": "cuda", "vendor": "AMD (ROCm)", "gpus": []})
    job2 = p.new_job("Refine3D", {"gpus": "auto"}, [], "r")
    p.set_status(job2, "queued")
    launched.clear()
    scheduler.start(p, job2, gpus=[2], stdout=None)
    assert launched["ROCR_VISIBLE_DEVICES"] == "2" and "HIP_VISIBLE_DEVICES" not in launched
    assert "CUDA_VISIBLE_DEVICES" not in launched


def test_an_explicit_numeric_queue_override_launches_on_its_physical_number(tmp_path, monkeypatch):
    """Ledger off, no nvidia-smi, a one-entry UUID mask for physical GPU 2 and CELERIS_QUEUE_GPUS=2: the queue's 2 is a
    physical number, not a place in the mask - the child gets "2" as the release candidate gave it (reading it as
    the mask's place 2 raised ValueError)."""
    from celeris import gpulock, scheduler
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: [])
    for key in ("CELERIS_GPU_MAP", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CELERIS_GPUS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-cccc")
    monkeypatch.setenv("CELERIS_QUEUE_GPUS", "2")
    assert scheduler.queue_gpus() == [2] and not scheduler.queue_positional()
    assert gpulock.claim_table([], positional_ok=False) == []
    launched = _launch_env(monkeypatch, scheduler)
    p = Project(str(tmp_path / "project"))
    job = p.new_job("Refine3D", {"gpus": "auto"}, [], "o")
    p.set_status(job, "queued")
    scheduler.start(p, job, gpus=[2], stdout=None)
    assert launched["CUDA_VISIBLE_DEVICES"] == "2" and launched["CELERIS_GPU_MAP"] == "2"
    monkeypatch.delenv("CELERIS_QUEUE_GPUS")
    assert scheduler.queue_positional()


@pytest.mark.parametrize("smi", [True, False], ids=["nvidia-smi", "no-nvidia-smi"])
def test_nvidia_jobs_keep_their_cuda_mask_beside_inherited_rocm_masks(tmp_path, monkeypatch, smi):
    """A Slurm node with NVIDIA GPUs sets ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES beside CUDA_VISIBLE_DEVICES: the
    ROCm mask handling must not touch such a job - it keeps CUDA_VISIBLE_DEVICES=1 and PCI_BUS_ID (removing them ran
    every job on GPU 0)."""
    from celeris import gpu, gpulock, scheduler
    table = [dict(index=0, uuid="GPU-A", name="A", procs=[]), dict(index=1, uuid="GPU-B", name="B", procs=[])]
    monkeypatch.setattr(gpulock, "gpu_table", lambda *a: table if smi else [])
    monkeypatch.setattr(gpu, "probe", lambda *a: {"kind": "cuda", "vendor": "NVIDIA (CUDA)", "gpus": []})
    for key in ("CELERIS_GPU_MAP", "CELERIS_QUEUE_GPUS", "CELERIS_GPUS", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")
    launched = _launch_env(monkeypatch, scheduler)
    p = Project(str(tmp_path / "project"))
    job = p.new_job("Refine3D", {"gpus": "auto"}, [], "n")
    p.set_status(job, "queued")
    scheduler.start(p, job, gpus=[1], stdout=None)
    assert launched["CUDA_VISIBLE_DEVICES"] == "1" and launched["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert launched.get("ROCR_VISIBLE_DEVICES") == "0,1"                # (inherited, as at the release candidate)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    assert not scheduler._rocm_mask_numbers()                           # (empty masks: none)


@pytest.mark.parametrize("driver", ["dashboard", "api"])
def test_ordinary_stream_cannot_borrow_a_live_extract_slot(tmp_path, monkeypatch, driver):
    """Unlike its own Live stage, an ordinary stream would keep a forced
    claim after Extract released the only slot needed to finish the chain."""
    from celeris import api, scheduler
    p = Project(str(tmp_path / "p"))
    ex = _job(p, "Extract", status="running")
    p.set_params(ex, live=True, run_gpus=[0], jobs_per_gpu=1)
    c2 = p.new_job("Class2D", dict(stream=True, particles=ex.id), [ex])
    p.set_status(c2, "queued")
    attempted = []
    if driver == "dashboard":
        next_job(p, claim=lambda j: attempted.append(j.id))
    else:
        monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0])
        monkeypatch.setattr(scheduler, "claim_job", lambda p, j, *a, **kw: attempted.append(j.id))
        api.Project(p.root)._drive(c2)
    assert not attempted and p.job(c2.id).status == "queued"
    p.set_status(ex, "finished")
    assert next_job(p).id == c2.id


def test_stream_after_live_extract_needs_an_available_slot(tmp_path, monkeypatch):
    from celeris import gpulock, scheduler
    p = Project(str(tmp_path / "p"))
    ex = _job(p, "Extract")
    p.set_params(ex, live=True)
    c2 = p.new_job("Class2D", dict(stream=True, particles=ex.id), [ex])
    p.set_status(c2, "queued")
    monkeypatch.setattr(gpulock, "ledger", lambda: None)
    monkeypatch.setattr(scheduler, "gpus_in_use", lambda *args: {0: 1})
    assert scheduler.claim_job(p, c2, [0]) is None
    assert p.summary_of(c2)["gpu_wait"]


@pytest.mark.parametrize("nested", [False, True])
def test_ordinary_follower_waits_for_live_chain_even_with_higher_dashboard_limit(tmp_path, monkeypatch, nested):
    from celeris import scheduler
    p = Project(str(tmp_path / "p"))
    pk = _job(p, "Pick", status="running")
    p.set_params(pk, live=True, jobs_per_gpu=1, run_gpus=[0])
    ex = p.new_job("Extract", dict(follow=True, picks=pk.id), [pk])
    p.set_status(ex, "running" if nested else "queued")
    monkeypatch.setattr(scheduler, "done_count", lambda p, j: 1)
    # A running Extract can predate this queue, or have been started directly.
    job = p.new_job("Class2D", dict(stream=True, particles=ex.id), [ex]) if nested else ex
    p.set_status(job, "queued")
    assert next_job(p) is None
    p.set_status(pk, "finished")
    assert next_job(p).id == job.id


@pytest.mark.parametrize("mask", ["", "0"])
def test_no_accelerator_waits_even_for_pinned_and_streaming_jobs(tmp_path, monkeypatch, mask):
    from celeris import gpu, gpulock, lanes, scheduler as q
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    for key in ("CELERIS_DEVICE", "CELERIS_QUEUE_GPUS", "CELERIS_GPUS", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr(gpulock, "gpu_table", lambda: [])
    monkeypatch.setattr(gpu, "machine_count", lambda table: 0)
    assert q.queue_gpus() == [0]  # unchanged without lanes.yaml
    p = Project(str(tmp_path / "p"))
    lanes.save(p, dict(name="hpc-gpu", kind="lsf", queue="gpu", gpus=1))
    assert q.queue_gpus() == []
    ex = p.new_job("Extract", dict(lane=dict(name="remote")), [])
    stream = q.queue_job(p, "Class2D", dict(particles=ex.id), dict(stream=True))
    pinned = p.new_job("Refine3D", dict(gpus="0"), [])
    p.set_status(pinned, "queued")
    assert q.next_job(p, accept=lambda j: q.can_ever_start(j, {}), claim=lambda j: q.claim_job(p, j, [])) is None
    for job in (stream, pinned):
        assert p.job(job).status == "queued"
        assert p.summary_of(job)["gpu_wait"] == "this machine has no GPU: choose a cluster lane under Run on"
    assert q.next_job(p, light_only=True) is None


def test_a_stop_between_the_claim_and_the_process_is_not_written_over(tmp_path, monkeypatch):
    """The queue claims a job (running, this process as its own until the job's exists); a Stop then has no process to
    end and marks it cancelled. The start that follows wrote "running" over that and launched the job: stopped, it
    ran. The start writes only while the row still carries its claim (run_attempt): it refuses, nothing is launched,
    the job stays cancelled - also when the job was queued and claimed again in between."""
    import subprocess
    from celeris import scheduler
    p = Project(str(tmp_path / "project"))
    job = _job(p, "Refine3D", status="queued")
    made = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: made.append(a) or pytest.fail("launched"))
    token = scheduler._claim_token(p, job)
    assert token and p.job(job.id).params["run_attempt"] == token
    scheduler.stop(p, job)                                         # no process: the mark alone
    assert p.job(job.id).status == "cancelled"
    with pytest.raises(ValueError, match="stopped"):
        scheduler.start(p, job, claimed=True)
    assert p.job(job.id).status == "cancelled" and not made
    # the Stop lands after start() has read the claim, before it marks the job: refused by the row's own check
    p.set_status(p.job(job.id), "queued")
    assert scheduler._claim(p, p.job(job.id))
    real = scheduler.movie_chain
    monkeypatch.setattr(scheduler, "_wait_noted", scheduler._wait_noted)
    real_set = Project.set_status

    def set_status(self, j, status, *a, **k):
        if status == "running" and k.get("_run_attempt"):              # (the start's own write: the Stop first)
            real_set(self, self.job(j.id), "cancelled", {"error": "stopped by the user"})
        return real_set(self, j, status, *a, **k)
    monkeypatch.setattr(Project, "set_status", set_status)
    with pytest.raises(ValueError, match="stopped while it was being started"):
        scheduler.start(p, p.job(job.id), claimed=True)
    assert p.job(job.id).status == "cancelled" and not made and real is scheduler.movie_chain


@pytest.mark.skipif(sys.platform != "linux", reason="needs POSIX process groups and /proc")
def test_a_stop_during_the_start_waits_for_the_process_and_ends_it(tmp_path, monkeypatch):
    """A Stop while start() is making the job's process (marked running under this process, no child yet): it waits
    for the start and ends the process it made. It marked the job cancelled ("never started") and the process ran."""
    import subprocess
    import threading
    from celeris import scheduler
    p = Project(str(tmp_path / "project"))
    job = _job(p, "Refine3D", status="queued")
    real_popen, real_wait = subprocess.Popen, scheduler._wait_started
    waiting, out = threading.Event(), {}

    def wait(project, jid, timeout=None):
        waiting.set()
        return real_wait(project, jid, timeout)

    def popen(cmd, **k):
        t = threading.Thread(target=lambda: out.update(job=scheduler.stop(p, job.id, grace=0.5)))
        t.start()
        out["thread"] = t
        assert waiting.wait(10)                       # the Stop is in, and it waits: nothing marked
        assert p.job(job.id).status == "running" and t.is_alive()
        k = {a: b for a, b in k.items() if a in ("start_new_session",)}
        return real_popen([sys.executable, "-c", "import time; time.sleep(60)", "celeris.scheduler"], **k)
    monkeypatch.setattr(scheduler, "_wait_started", wait)
    monkeypatch.setattr(subprocess, "Popen", popen)
    proc = scheduler.start(p, job)
    try:
        out["thread"].join(15)
        assert not out["thread"].is_alive()
        assert proc.wait(timeout=5) is not None       # ended by the Stop
        assert p.job(job.id).status == "cancelled"
    finally:
        if proc.poll() is None:
            proc.kill()


def _claimed_by_another(p, job, pid):
    """The row as another process's queue leaves it between its claim and the job's process: its number, its token."""
    from celeris import scheduler
    from celeris.project import proc_record
    token = scheduler._claim_token(p, job)
    p.set_params(p.job(job.id), run_pid=pid, run_proc=proc_record(pid))
    return token


@pytest.mark.skipif(sys.platform != "linux", reason="needs /proc")
def test_a_stop_from_another_process_during_a_start_is_a_request_in_the_catalog(tmp_path, monkeypatch):
    """A second dashboard stops a job the first is starting (run_pid names the first's queue; the job has no process
    yet). It was refused ("stop it again in a moment"), or - the queue being a script - that process was signalled. The
    stop marks the job under the claim it is started for and leaves the request; nothing is signalled; the start that
    lost refuses, and a job run inline by another process (no start under way) is still refused."""
    import subprocess
    from celeris import scheduler
    p = Project(str(tmp_path / "project"))
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])     # (the other queue's process)
    try:
        job = _job(p, "Refine3D", status="queued")
        token = _claimed_by_another(p, job, other.pid)
        assert p.job(job.id).params["run_starting"] == token
        got = scheduler.stop(p, job.id, grace=0.5)
        assert got.status == "cancelled" and got.params["stop_requested"] == token
        assert p.summary_of(got)["error"] == "stopped by the user"
        time.sleep(0.3)
        assert other.poll() is None                                # the queue's process: not signalled
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("launched"))
        with pytest.raises(ValueError, match="stopped"):           # the start it raced (in the claimer) writes nothing
            scheduler._start_claimed(p, p.job(job.id), [p.job(job.id)], {job.id: token}, [], {}, None, None, None, {},
                                     None, None)
        assert p.job(job.id).status == "cancelled"
        # a job that process runs itself (no start under way: its own "running" write took the mark off) is stopped
        # as ever - by its process
        p.set_status(p.job(job.id), "queued")
        _claimed_by_another(p, p.job(job.id), other.pid)
        monkeypatch.undo()
        p.set_status(p.job(job.id), "running", {})                 # (as the process running it records itself)
        assert p.job(job.id).params.get("run_starting") is None
        from celeris.project import proc_record
        p.set_params(p.job(job.id), run_pid=other.pid, run_proc=proc_record(other.pid))
        monkeypatch.setattr(p, "is_running", lambda j: True)
        scheduler.stop(p, job.id, grace=0.5)
        assert other.wait(timeout=10) is not None and p.job(job.id).status == "cancelled"
    finally:
        other.kill()


@pytest.mark.skipif(sys.platform != "linux", reason="needs POSIX process groups")
def test_the_starting_process_ends_the_child_of_a_job_stopped_meanwhile(tmp_path, monkeypatch):
    """The other half: the stop request of another process lands after the start marked the job and made its process.
    The start reads the request once the process's number is recorded and ends that process; the chain's other jobs
    are stopped with it."""
    import subprocess
    from celeris import scheduler
    p = Project(str(tmp_path / "project"))
    job = _job(p, "Refine3D", status="queued")
    real_popen = subprocess.Popen

    def popen(cmd, **k):
        proc = real_popen([sys.executable, "-c", "import time; time.sleep(60)", "celeris.scheduler"],
                          start_new_session=True)
        now_ = p.job(job.id)                          # (the other dashboard's stop, as _stop writes it)
        with p.transaction():
            p.set_status(now_, "cancelled", {"error": "stopped by the user"}, _when=("running",),
                         _run_attempt=now_.params["run_attempt"])
            p.set_params(now_, stop_requested=now_.params["run_attempt"])
        return proc
    monkeypatch.setattr(subprocess, "Popen", popen)
    proc = scheduler.start(p, job)
    try:
        assert proc.wait(timeout=10) is not None      # ended by the start that made it
        assert p.job(job.id).status == "cancelled"
    finally:
        if proc.poll() is None:
            proc.kill()


def test_a_process_started_for_a_job_stopped_since_runs_nothing(tmp_path, monkeypatch):
    """The job's own process, started by a queue: its first write was "running" whatever the row said - over a stop
    that came while it was being started, and the job ran. It writes only while the row is the claim it was started
    for, and otherwise runs nothing."""
    from celeris import jobs, scheduler
    p = Project(str(tmp_path / "project"))
    job = _job(p, "Refine3D", status="queued")
    token = scheduler._claim_token(p, job)
    ran = []
    import dataclasses
    reg = dict(jobs.registry())
    reg["Refine3D"] = dataclasses.replace(reg["Refine3D"], run=lambda *a, **k: ran.append(1))
    monkeypatch.setattr(jobs, "registry", lambda: reg)
    monkeypatch.setattr(scheduler, "_FROM_QUEUE", True)
    monkeypatch.setattr(scheduler, "own_hold", lambda *a, **k: None)
    monkeypatch.setenv("CELERIS_RUN_ATTEMPT", json.dumps({str(job.id): token}))
    with p.transaction():
        p.set_status(p.job(job.id), "cancelled", {"error": "stopped by the user"}, _when=("running",), _run_attempt=token)
        p.set_params(p.job(job.id), stop_requested=token)
    with pytest.raises(ValueError, match="stopped while it was being started"):
        scheduler.run_job(p, job.id)
    assert p.job(job.id).status == "cancelled" and not ran
    assert p.summary_of(p.job(job.id))["error"] == "stopped by the user"
    # stopped, queued and claimed again by another start: this process is not that claim's
    p.set_status(p.job(job.id), "queued")
    assert scheduler._claim_token(p, p.job(job.id)) != token
    with pytest.raises(ValueError, match="stopped while it was being started"):
        scheduler.run_job(p, job.id)
    assert p.job(job.id).status == "running" and not ran


def test_cancel_publishes_no_intermediate_state(tmp_path, monkeypatch):
    """cancel() wrote the status in one transaction and its reason and time in a second: a reader between them (a Live
    tick) saw a cancelled job with no reason and no time. One transaction: while cancel writes the job's time, another
    connection still reads it queued, and after it everything is there."""
    from celeris import scheduler
    p = Project(str(tmp_path / "project"))
    job = _job(p, "Refine3D", status="queued")
    other = Project(str(tmp_path / "project"))
    seen = []
    real = Project.set_params

    def set_params(self, j, *a, **k):
        if "ended_at" in k:                           # (a connection of its own: another process's view)
            import sqlite3
            c = sqlite3.connect(f"file:{p.db_path}?mode=ro", uri=True, timeout=0.2)
            try:
                seen.append(c.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()[0])
            except sqlite3.OperationalError:          # (locked by the writer: nothing published either)
                seen.append("queued")
            finally:
                c.close()
        return real(self, j, *a, **k)
    monkeypatch.setattr(Project, "set_params", set_params)
    scheduler.cancel(p, job)
    now = other.job(job.id)
    assert seen == ["queued"], seen
    assert now.status == "cancelled" and now.params.get("ended_at") and other.summary_of(now)["error"] == "cancelled"
    with pytest.raises(ValueError, match="only queued or waiting"):
        scheduler.cancel(p, job)


def test_a_head_stopped_before_it_was_marked_puts_its_claimed_chain_back(tmp_path, monkeypatch):
    """A movie chain's start claims the head and its Pick / Extract; a stop of the head from another process before
    the start marked it failed the start, and only the jobs already marked went back to the queue - none: the claimed
    members stayed "running" under the dashboard's process, never reaped."""
    import subprocess
    from celeris import scheduler
    p = Project(str(tmp_path / "project"))
    head = _job(p, "MotionCtf", status="queued")
    m = _job(p, "Pick", [head], status="queued")
    tokens = {head.id: scheduler._claim_token(p, head), m.id: scheduler._claim_token(p, m)}
    p.set_status(p.job(head.id), "cancelled", {"error": "stopped by the user"}, _when=("running",),
                 _run_attempt=tokens[head.id])
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("launched"))
    with pytest.raises(ValueError, match="stopped"):
        scheduler._start_claimed(p, p.job(head.id), [p.job(head.id), p.job(m.id)], tokens, [], {}, None, None, None,
                                 {}, None, None)
    assert p.job(head.id).status == "cancelled" and p.job(m.id).status == "queued"


def test_a_start_keeps_a_claim_and_stop_written_meanwhile_by_another_process(tmp_path, monkeypatch):
    """After its guarded "running" write the start wrote the job's whole parameters from its own read, and then its
    process number for the job: a stop and a new claim written by another process meanwhile were put back / taken
    over. It writes only its own keys, and the process number only while the row is still its claim."""
    import subprocess
    from celeris import scheduler
    p = Project(str(tmp_path / "project"))
    job = _job(p, "Refine3D", status="queued")
    tok = scheduler._claim_token(p, job)
    real = p.set_status

    def set_status(j, status, *a, **k):
        real(j, status, *a, **k)
        if status == "running":                                   # (the other process, just after)
            p.set_params(p.job(j.id), stop_requested="other", run_attempt="other")
    monkeypatch.setattr(p, "set_status", set_status)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(OSError("no process")))
    with pytest.raises(OSError):
        scheduler._start_claimed(p, p.job(job.id), [p.job(job.id)], {job.id: tok}, [], {}, None, None, None, {},
                                 None, None)
    now = p.job(job.id).params
    assert now["stop_requested"] == "other" and now["run_attempt"] == "other"
    before = now.get("run_pid")
    p.set_run_pid([p.job(job.id)], 999999, tokens={job.id: tok})
    assert p.job(job.id).params.get("run_pid") == before          # (another claim's row: not this start's process)
    p.set_run_pid([p.job(job.id)], 999999, tokens={job.id: "other"})
    assert p.job(job.id).params.get("run_pid") == 999999


def test_the_script_queue_fails_a_job_only_while_it_is_still_queued(tmp_path, monkeypatch):
    """api.Project._drive wrote "failed" (a gpus setting its queue can never give) without the queued-only condition
    of next_job: another queue - the dashboard, with more GPUs - starting the job between _drive's read and its write
    got "failed" over a running job, and the job queued on it was failed "input ... did not finish"."""
    from celeris import api
    from celeris import scheduler as S
    p = Project(str(tmp_path / "p"))
    a = p.new_job("Refine3D", {"gpus": "3"}, [], "gpu3")
    p.set_status(a, "queued", {})
    b = p.new_job("Sharpen", {}, [a.id], "after")
    p.set_status(b, "queued", {})
    monkeypatch.setattr(S, "queue_gpus", lambda: [0])        # (this script's queue: GPU 0 only)
    real = S.gpus_in_use

    def other_queue_starts_it(project, *args, **kw):         # the dashboard claims the job in the window
        if project.job(a.id).status == "queued":
            assert S._claim(project, project.job(a.id), inline=True)
        return real(project, *args, **kw)
    monkeypatch.setattr(S, "gpus_in_use", other_queue_starts_it)
    prj = api.Project(p.root)
    prj._drive(prj.job(b.id))
    assert p.job(a.id).status == "running" and not p.summary_of(p.job(a.id)).get("error")
    assert p.job(b.id).status == "queued"


def test_run_again_queues_the_jobs_that_failed_only_for_it(tmp_path):
    """Run again of a failed job queued that job alone: the jobs the queue had failed because of it ("input ... did
    not finish"), and theirs, stayed failed and had to be run again one by one. They are queued again with it, as they
    were; a job that failed in its own run (and what waited on that one) stays failed; the job records which."""
    from celeris import scheduler as S
    p = Project(str(tmp_path / "p"))
    src = p.new_job("Select", {}, [], "particles")
    p.set_status(src, "finished", {})
    a = p.new_job("Refine3D", {}, [src.id], "refine")
    p.set_status(a, "running", {})
    b = p.new_job("Sharpen", {"refine": a.id, "b_factor": -55.0}, [a.id], "sharpen")
    c = p.new_job("MaskCreate", {"map": b.id}, [b.id], "mask")
    own = p.new_job("MapScore", {"refine": a.id}, [a.id], "own failure")
    after_own = p.new_job("MaskCreate", {"map": own.id}, [own.id], "behind it")
    for x in (b, c, after_own):
        p.set_status(x, "queued", {})
    p.set_status(p.job(own.id), "failed", {"error": "CUDA out of memory"})     # (an earlier run of its own)
    p.set_status(p.job(a.id), "failed", {"error": "CUDA out of memory"})
    for _ in range(4):                                                        # the queue fails what waited
        S.next_job(p)
    st = lambda x: p.job(x.id).status                                         # noqa: E731
    assert [st(x) for x in (b, c, after_own)] == ["failed"] * 3
    before = {x.id: {k: v for k, v in p.job(x.id).params.items() if not k.startswith("run_")} for x in (b, c)}
    r = S.queue_rerun(p, a.id)
    assert r.id == a.id and st(a) == "queued"
    assert st(b) == "queued" and st(c) == "queued", (p.summary_of(p.job(b.id)), p.summary_of(p.job(c.id)))
    assert st(own) == "failed" and st(after_own) == "failed"                  # not this job's doing
    assert "error" not in p.summary_of(p.job(b.id))
    assert before == {x.id: {k: v for k, v in p.job(x.id).params.items() if not k.startswith("run_")} for x in (b, c)}
    assert sorted(p.job(a.id).params["requeued_with"]) == sorted([p.job(b.id).name, p.job(c.id).name])


def _claim_then_die(p, job_id, record_child: bool = False):
    """A queue process that claims the job as scheduler._start does and is killed before (or, record_child, after)
    the job's own process was recorded."""
    import os
    import subprocess
    import celeris
    code = ("import os\nfrom celeris.project import Project\nfrom celeris import scheduler as S\n"
            f"p = Project({p.root!r}); t = S._claim_token(p, p.job({job_id}))\n"
            + (f"p.set_run_pid([{job_id}], 999999, tokens={{{job_id}: t}})\n" if record_child else "")
            + "os._exit(9)\n")
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(celeris.__file__)))
    subprocess.run([sys.executable, "-c", code], env=env, check=False, timeout=300)


def test_a_claim_whose_queue_died_before_the_process_existed_is_queued_again(tmp_path):
    """A dashboard killed between the claim (queued -> running under its pid) and the job's process: the next reaper
    failed the job "the process ended without finishing" and next_job failed everything queued on it, though no
    process of the job had existed. Nothing ran: the job is queued again, and its dependents stay queued. Once the
    job's process was recorded (set_run_pid) a dead row is failed as before."""
    from celeris import scheduler as S
    p = Project(str(tmp_path / "p"))
    a = _job(p, "Class2D", status="queued", label="first")
    b = _job(p, "Refine3D", [a], "queued", "after")
    _claim_then_die(p, a.id)
    assert p.job(a.id).status == "running"
    assert p.reap_stale() == [a.name]
    assert p.job(a.id).status == "queued" and not p.summary_of(p.job(a.id)).get("error")
    assert S.next_job(p).id == a.id and p.job(b.id).status == "queued"
    _claim_then_die(p, a.id, record_child=True)                # its process existed (pid recorded), then all died
    assert p.reap_stale() == [a.name]
    assert p.job(a.id).status == "failed"


def test_a_job_made_but_not_queued_does_not_stay_running(tmp_path, monkeypatch):
    """queue_job makes the row (running under the maker's pid) before it queues it. When the queueing write failed
    (catalog locked, disk full) the row stayed running under the dashboard's pid for as long as it lived: is_running
    True, never reaped, never started. Now it is failed with the reason at once; when the catalog refuses that too,
    the reaper fails it at its next pass."""
    import sqlite3
    from celeris import scheduler as S
    p = Project(str(tmp_path / "p"))
    real = Project.set_status
    refuse = {"queued"}

    def locked(self, job, status, *a, **k):
        if status in refuse:
            raise sqlite3.OperationalError("database is locked")
        return real(self, job, status, *a, **k)
    monkeypatch.setattr(Project, "set_status", locked)
    with pytest.raises(sqlite3.OperationalError):
        S.queue_job(p, "Starred", {}, {}, "t")
    j = p.job(1)
    assert j.status == "failed" and "could not be queued" in p.summary_of(j)["error"]
    refuse.add("failed")                                     # the catalog refuses the failure too
    with pytest.raises(sqlite3.OperationalError):
        S.queue_job(p, "Starred", {}, {}, "t2")
    assert p.job(2).status == "running"
    refuse.clear()
    assert p.reap_stale() == [p.job(2).name] and p.job(2).status == "failed"


def test_stopping_a_chain_leaves_a_member_that_finished_meanwhile(tmp_path, monkeypatch):
    """Stop of a movie chain's job cancels the other jobs of its process. A member that finished between the read of
    its row and the write ("stopped with ...", no status condition) was overwritten: finished -> cancelled, and the
    jobs queued on it did not run."""
    import subprocess
    from celeris.scheduler import stop
    p = Project(str(tmp_path / "prj"))
    head = _job(p, "MotionCtf", status="queued", label="head")
    member = _job(p, "Pick", [head], "queued", "member")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "-m", "celeris.scheduler", p.root],
                            start_new_session=True)
    p.set_status(head, "running", pid=proc.pid)
    p.set_status(member, "running", pid=proc.pid)
    real = Project.summary_of

    def finishes_now(self, job):                              # the member ends in the window
        if job.id == member.id and self.job(member.id).status == "running":
            real_set(self, self.job(member.id), "finished", dict(n=5))
        return real(self, job)
    real_set = Project.set_status
    monkeypatch.setattr(Project, "summary_of", finishes_now)
    try:
        stop(p, p.job(head.id), grace=1)
    finally:
        proc.kill()
        proc.wait()
    assert p.job(head.id).status == "cancelled"
    assert p.job(member.id).status == "finished"


def test_a_choice_on_the_classification_fills_the_waiting_select(tmp_path):
    """`c2.select([...])` on a 2D classification whose chain's Select waits for that choice (the tutorial, a
    workflow) made a second Select job and left the chain's waiting: the jobs queued on it never ran. The choice now
    completes the waiting Select; without one it makes a new Select as before."""
    import numpy as np
    import celeris as cel
    from celeris.scheduler import complete_select
    p = Project(str(tmp_path / "prj"))
    ex = _job(p, "Extract", label="ex")
    c2 = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2")
    uid = np.arange(1, 9, dtype=np.int64)
    p.table(c2, "particles").write(dict(uid=uid, cls=(uid % 2).astype(np.int16)), np.ones(len(uid), np.uint32))
    p.set_status(c2, "finished", dict(particles=len(uid), classes=2))
    sel = waiting_select(p, c2)
    im = _job(p, "InitialModel", [sel], "queued", "after_choice")
    kept = lambda: sum(not str(x).startswith("rejected") for x in p.jobs("Select")["label"])   # (each choice also
    out = cel.open(p.root).job(c2.id).select([1])                                  # keeps its rejected set)
    assert out.id == sel.id and p.job(sel.id).status == "finished" and kept() == 1
    assert next_job(p).id == im.id                                # the chain goes on
    again = complete_select(p, c2, [2])                           # no Select waits now: a new one
    assert again.id != sel.id and kept() == 2


def test_a_choice_on_the_classification_fills_a_chains_mode_wait_select(tmp_path):
    """The tutorial's Select is made as a job of the chain (workflow: mode "wait", no "waiting" parameter) and waits
    once its classification has finished (run_select). `c2.select([...])` made a second Select beside it, and the
    jobs queued on the tutorial's (InitialModel, Refine3D, Sharpen) waited for ever."""
    import numpy as np
    import celeris as cel
    from celeris.jobs_class2d import run_select
    p = Project(str(tmp_path / "prj"))
    ex = _job(p, "Extract", label="ex")
    c2 = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2")
    uid = np.arange(1, 9, dtype=np.int64)
    p.table(c2, "particles").write(dict(uid=uid, cls=(uid % 2).astype(np.int16)), np.ones(len(uid), np.uint32))
    p.set_status(c2, "finished", dict(particles=len(uid), classes=2))
    sel = p.new_job("Select", dict(mode="wait", source=c2.id), [c2], f"of{c2.id:03d}")
    run_select(p, sel, log=lambda *a: None)
    assert p.job(sel.id).status == "waiting" and "waiting" not in p.job(sel.id).params
    im = _job(p, "InitialModel", [sel], "queued", "after_choice")
    out = cel.open(p.root).job(c2.id).select([1])
    assert out.id == sel.id and p.job(sel.id).status == "finished"
    assert next_job(p).id == im.id
    # a chain's Select made by waiting_select comes before a mode-wait Select made earlier on its own
    own = p.new_job("Select", dict(mode="wait", source=c2.id), [c2], "own")
    run_select(p, own, log=lambda *a: None)
    chain = waiting_select(p, c2)
    out = cel.open(p.root).job(c2.id).select([2])
    assert out.id == chain.id and p.job(chain.id).status == "finished" and p.job(own.id).status == "waiting"

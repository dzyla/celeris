# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Worker environments (envs.py): a machine with an NVIDIA and an Intel GPU runs jobs on both
at once, each in the interpreter of the GPU's own environment. CPU only: the main GPUs are tests/fake_gpu/nvidia-smi, an
environment's interpreter a stub script that answers the probe with fixed devices and otherwise runs fake_gpu/fakejob.py.

    pytest -q tests/test_envs.py
"""
import json
import os
import signal
import stat
import sys

import pytest

from celeris import envs, gpulock, scheduler
from celeris.project import Project
from test_gpulock import FAKE, _held, _job, _wait, env, fake_job  # noqa: F401 - the fake machine of test_gpulock


def _stub(path, gpus, kind="xpu", vendor="Intel (XPU)", answer=None):
    """An interpreter that reports these devices to the probe and otherwise runs the fake job."""
    probe = answer if answer is not None else json.dumps(dict(kind=kind, vendor=vendor, gpus=gpus))
    path.write_text(
        '#!/bin/bash\nif [[ "$*" == *probe_main* ]]; then echo \'%s\'; exit 0; fi\n'
        'export FAKE_ENV_WHO=stub\nexec "$FAKE_JOB_PYTHON" "%s/fakejob.py" "$@"\n' % (probe, FAKE), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _arc(n=2, total=30.0):
    return [dict(index=i, name=f"Fake Arc {i}", uuid=f"arc-uuid-{i}", total_gb=total, free_gb=total - 1) for i in range(n)]


@pytest.fixture
def two(tmp_path, monkeypatch, env):                                   # noqa: F811
    """The three fake NVIDIA cards plus an environment 'intel' with two fake Arc cards (slots 1000, 1001)."""
    envs.forget()
    py = _stub(tmp_path / "intelpy", _arc())
    cfg = tmp_path / "envs.yaml"
    cfg.write_text(f"envs:\n  intel:\n    python: {py}\n", encoding="utf-8")
    monkeypatch.setenv("CELERIS_ENVS", str(cfg))
    monkeypatch.delenv("CELERIS_QUEUE_GPUS", raising=False)
    monkeypatch.delenv(envs.NAME, raising=False)
    monkeypatch.delenv(envs.ROWS, raising=False)
    real = scheduler._queue_gpus_main                                       # (the main queue's own list: three fake cards)
    monkeypatch.setattr(scheduler, "_queue_gpus_main", lambda: real() if os.environ.get("CELERIS_QUEUE_GPUS") else [0, 1, 2])
    gpulock._table.clear()
    yield cfg
    envs.forget()


def test_without_a_file_nothing_changes(tmp_path, monkeypatch, env):  # noqa: F811
    envs.forget()
    monkeypatch.setenv("CELERIS_ENVS", str(tmp_path / "none.yaml"))
    assert not envs.enabled() and envs.configured() == [] and envs.problems() == []
    assert scheduler.queue_gpus() == scheduler._queue_gpus_main()
    assert all("env" not in r for r in gpulock.gpu_table(0.0))
    assert envs.launch([0, 1], gpulock.gpu_table()) is None and envs.allowed("Refine3D", 2)


def test_the_config_folder_is_the_default_place(tmp_path, monkeypatch):
    envs.forget()
    monkeypatch.delenv("CELERIS_ENVS", raising=False)
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path))
    assert envs.path() == str(tmp_path / "envs.yaml")


def test_a_file_that_cannot_be_used_is_said_in_plain_sentences(tmp_path, monkeypatch):
    envs.forget()
    cfg = tmp_path / "envs.yaml"
    monkeypatch.setenv("CELERIS_ENVS", str(cfg))
    cfg.write_text("envs: [1, 2\n", encoding="utf-8")
    assert envs.configured() == [] and "could not be read" in envs.problems()[0]
    envs.forget()
    cfg.write_text("envs:\n  main:\n    python: /x\n  bad name:\n    python: /x\n  nopy: {}\n", encoding="utf-8")
    msgs = " ".join(envs.problems())
    assert envs.configured() == [] and "not used" in msgs and "no python" in msgs


def test_probe_refusals(tmp_path, monkeypatch):
    envs.forget()
    mk = lambda py: envs.Env("intel", py, 1)                                        # noqa: E731
    assert "was not found" in envs.probe_env(mk(str(tmp_path / "missing")))["error"]
    dead = _stub(tmp_path / "dead", [], answer="not json")
    assert "did not answer" in envs.probe_env(mk(dead))["error"]
    none = _stub(tmp_path / "none", [], kind="cpu", vendor="CPU")
    assert "sees no GPU" in envs.probe_env(mk(none))["error"]
    ok = _stub(tmp_path / "ok", _arc(1))
    assert envs.probe_env(mk(ok))["gpus"][0]["name"] == "Fake Arc 0"


def test_the_table_and_the_queue_list_both_backends(two):
    rows = gpulock.gpu_table(0.0)
    assert [r["index"] for r in rows] == [0, 1, 2, 1000, 1001]
    arc = rows[3]
    assert arc["env"] == "intel" and arc["local"] == 0 and arc["vendor"] == "intel" and arc["uuid"] == "arc-uuid-0"
    assert len({r["uuid"] for r in rows}) == 5                       # one ledger name each: slots cannot clash
    assert scheduler.queue_gpus() == [0, 1, 2, 1000, 1001]
    assert [r["index"] for r in gpulock.own_rows(rows)] == [0, 1, 2]
    inv = {r["index"]: r for r in scheduler.gpu_inventory(scheduler.queue_gpus())}
    assert inv[1001]["env"] == "intel" and inv[1001]["total_gb"] == 30.0 and "Arc" in inv[1000]["name"]


def test_a_listed_queue_keeps_its_list(two, monkeypatch):
    monkeypatch.setenv("CELERIS_QUEUE_GPUS", "0,1000")
    assert scheduler.queue_gpus() == [0, 1000]


def test_a_card_the_main_environment_has_is_not_a_second_slot(tmp_path, two):
    envs.forget()
    py = _stub(tmp_path / "samecard", [dict(index=0, name="Same", uuid="GPU-aaaaaaaa-0000", total_gb=16, free_gb=15)],
               kind="cuda", vendor="NVIDIA (CUDA)")
    two.write_text(f"envs:\n  other:\n    python: {py}\n", encoding="utf-8")
    gpulock._table.clear()
    assert [r["index"] for r in gpulock.gpu_table(0.0)] == [0, 1, 2]


def test_a_job_gets_the_gpus_of_one_environment(two, tmp_path):
    p = Project(str(tmp_path / "P"))
    pool = scheduler.queue_gpus()
    use = dict.fromkeys(pool, 0)
    two2 = _job(p, "Refine3D", gpus="any:2")
    assert scheduler.place(two2, dict(use)) == [0, 1]                 # the main environment first, when it has room
    busy = {**use, 0: 1, 1: 1, 2: 1}
    assert scheduler.place(two2, busy) == [1000, 1001]                # its two are taken: the other environment
    mixed = {**use, 0: 1, 1: 1, 1001: 1}
    assert scheduler.place(two2, mixed) is None                       # one free in each, never one of each
    big = _job(p, "Refine3D", gpus="any:3")
    assert scheduler.place(big, dict(use)) == [0, 1, 2] and scheduler.place(big, busy) is None
    one = _job(p, "Refine3D", gpus="auto")
    assert scheduler.place(one, {**busy, 2: 0}) == [2]
    with pytest.raises(ValueError, match="one environment"):
        scheduler.can_ever_start(_job(p, "Refine3D", gpus="0,1000"), use)
    assert scheduler.can_ever_start(_job(p, "Refine3D", gpus="1000,1001"), use)
    assert scheduler.place(_job(p, "Refine3D", gpus="1001"), dict(use)) == [1001]


def test_exclude_and_auto_keep_a_type_off_an_environment(two, tmp_path):
    p = Project(str(tmp_path / "P"))
    cfg = two.read_text(encoding="utf-8")
    two.write_text(cfg + "    exclude: [Class3D]\n", encoding="utf-8")
    envs.forget()
    pool = scheduler.queue_gpus()
    assert scheduler._auto_gpu_pool(_job(p, "Class3D"), pool) == [0, 1, 2]
    assert scheduler._auto_gpu_pool(_job(p, "Refine3D"), pool) == pool
    two.write_text(cfg + "    auto: false\n", encoding="utf-8")
    envs.forget()
    assert scheduler._auto_gpu_pool(_job(p, "Refine3D"), pool) == [0, 1, 2]
    assert envs.allowed("Refine3D", 1000) is False                    # (only a gpus setting naming it)


def test_launch_names_the_interpreter_and_the_visibility_of_the_environment(two, tmp_path):
    table = gpulock.gpu_table(0.0)
    la = envs.launch([1001], table)
    assert la["name"] == "intel" and la["python"].endswith("intelpy")
    assert la["env"]["ZE_AFFINITY_MASK"] == "1" and la["env"]["CELERIS_GPU_MAP"] == "1001"
    assert la["env"][envs.NAME] == "intel" and "CUDA_VISIBLE_DEVICES" in la["drop"] and "Fake Arc 1" in la["label"]
    assert [r["index"] for r in json.loads(la["env"][envs.ROWS])] == [1000, 1001]
    assert envs.launch([1000, 1001], table)["env"]["ZE_AFFINITY_MASK"] == "0,1"
    with pytest.raises(ValueError, match="one environment"):
        envs.launch([0, 1000], table)
    with pytest.raises(ValueError, match="not available"):
        envs.launch([2001], table)
    os.remove(la["python"])
    with pytest.raises(ValueError, match="was not found"):
        envs.launch([1000], table)


def test_an_environment_of_another_cuda_or_rocm_build_gets_its_own_variable(tmp_path, two):
    envs.forget()
    py = _stub(tmp_path / "rocm", [dict(index=0, name="Fake MI", uuid="rocm-0", total_gb=64, free_gb=60)],
               kind="cuda", vendor="AMD (ROCm)")
    two.write_text(f"envs:\n  amd:\n    python: {py}\n", encoding="utf-8")
    gpulock._table.clear()
    la = envs.launch([1000], gpulock.gpu_table(0.0))
    assert la["env"]["HIP_VISIBLE_DEVICES"] == "0" and "ZE_AFFINITY_MASK" in la["drop"]


def test_a_process_an_environment_started_reads_its_parents_rows_and_never_probes(two, monkeypatch):
    rows = [dict(index=1000, uuid="u", name="n", env="intel", local=0)]
    monkeypatch.setenv(envs.NAME, "intel")
    monkeypatch.setenv(envs.ROWS, json.dumps(rows))
    assert envs.configured() == [] and envs.rows() == rows and envs.problems() == []
    assert scheduler.queue_gpus() == [0, 1, 2]                       # (its own nvidia-smi view; no second probe)


def test_the_run_log_names_the_environment(two, monkeypatch):
    from celeris.project import gpu_line
    rows = [dict(index=1000, uuid="u", name="Fake Arc 0", env="intel", local=0, total_gb=30.0)]
    monkeypatch.setenv(envs.NAME, "intel")
    monkeypatch.setenv(envs.ROWS, json.dumps(rows))
    monkeypatch.setenv("CELERIS_GPU_MAP", "1000")
    monkeypatch.delenv("CELERIS_DEVICE", raising=False)
    assert gpu_line() == "GPUs: 1000 Fake Arc 0 (30 GB) (environment intel)"


def test_two_jobs_run_at_once_one_on_each_environment(two, tmp_path, fake_job):   # noqa: F811
    """The queue's claim gives each job its GPU's slot, the child of the Intel one starts with that environment's
    interpreter and ZE_AFFINITY_MASK, the other as before - and both hold their slots together."""
    a = Project(str(tmp_path / "A"))
    ja, jb = _job(a, sleep_s=1000, gpus="0"), _job(a, sleep_s=1000, gpus="1001")
    pool = scheduler.queue_gpus()
    pa, pb = scheduler.claim_job(a, ja, pool), scheduler.claim_job(a, jb, pool)
    assert pa.gpus == [0] and pb.gpus == [1001]
    procs = [scheduler.start(a, ja, gpus=pa.gpus, hold=pa.hold), scheduler.start(a, jb, gpus=pb.gpus, hold=pb.hold)]
    try:
        for j in (ja, jb):
            assert _wait(lambda j=j: os.path.exists(os.path.join(a.job(j.id).path, "job_env.json")))
        load = lambda j: json.load(open(os.path.join(a.job(j.id).path, "job_env.json"), encoding="utf-8"))   # noqa: E731
        ea, eb = load(ja), load(jb)
        assert ea["CUDA_VISIBLE_DEVICES"] == "0" and ea["CELERIS_ENV_NAME"] is None and ea["FAKE_ENV_WHO"] is None
        assert eb["ZE_AFFINITY_MASK"] == "1" and eb["CELERIS_ENV_NAME"] == "intel" and eb["FAKE_ENV_WHO"] == "stub"
        assert eb["CUDA_VISIBLE_DEVICES"] is None and eb["CELERIS_GPU_MAP"] == "1001"
        assert a.job(jb.id).params["run_env"] == "intel" and "run_env" not in a.job(ja.id).params
        snap = {g["index"]: g for g in gpulock.ledger().snapshot(gpulock.gpu_table(0.0))["gpus"]}
        assert snap[0]["holders"] and snap[1001]["holders"] and not snap[1000]["holders"]
    finally:
        for pr in procs:
            os.killpg(pr.pid, signal.SIGKILL)
            pr.wait()
    assert _wait(lambda: not _held(0))


def test_an_unusable_environment_gives_no_slots_and_says_why(two, tmp_path):
    envs.forget()
    os.remove(envs.configured()[0].python)
    gpulock._table.clear()
    assert scheduler.queue_gpus() == [0, 1, 2]
    assert "was not found" in envs.problems()[0]
    assert envs.summary()[0]["state"] == "error"


def test_a_gpus_setting_for_an_environment_that_is_down_says_why(two, tmp_path):
    p = Project(str(tmp_path / "P"))
    envs.forget()
    os.remove(envs.configured()[0].python)
    gpulock._table.clear()
    use = dict.fromkeys(scheduler.queue_gpus(), 0)
    with pytest.raises(ValueError, match="was not found"):
        scheduler.can_ever_start(_job(p, "Refine3D", gpus="1000"), use)


def test_the_dashboards_queue_list_follows_an_environment_that_comes_and_goes(two, tmp_path):
    lst = scheduler.QueueGpuList()
    assert lst.now() == [0, 1, 2, 1000, 1001]
    os.remove(envs.configured()[0].python)
    envs.forget()
    gpulock._table.clear()
    assert lst.now() == [0, 1, 2]


def test_the_live_session_shares_out_only_the_gpus_its_jobs_may_be_placed_on(two, tmp_path, monkeypatch):
    """Two NVIDIA cards and an environment kept for named GPUs (auto: false): the session's jobs go to the two cards,
    so its rule is the one for two GPUs - not an exclusive card each for 2D and 3D, read from four slots."""
    from celeris import livesession as L
    monkeypatch.setattr(scheduler, "_queue_gpus_main", lambda: [0, 1])
    p = Project(str(tmp_path / "P"))
    assert L.gpu_share(p)["class2d"] is None                         # four cards its jobs may use: one each
    two.write_text(two.read_text(encoding="utf-8") + "    auto: false\n", encoding="utf-8")
    envs.forget()
    gpulock._table.clear()
    assert scheduler.queue_gpus() == [0, 1, 1000, 1001]
    share = L.gpu_share(p)
    assert share["class2d"] is not None and share["three_d"] is not None and share["movies"] == share["class2d"]


def test_a_single_excluded_type_and_a_probe_answer_that_is_no_object(tmp_path, monkeypatch):
    """envs.yaml `exclude: TomoAlign` (one type, not a list) keeps that type off the environment - not read as
    letters; a probe whose last line is JSON but not an object is said as no answer, not an AttributeError."""
    envs.forget()
    cfg = tmp_path / "envs.yaml"
    monkeypatch.setenv("CELERIS_ENVS", str(cfg))
    monkeypatch.delenv(envs.NAME, raising=False)
    cfg.write_text("envs:\n  intel:\n    python: /x\n    exclude: TomoAlign\n", encoding="utf-8")
    assert envs.configured()[0].exclude == ("TomoAlign",)
    envs.forget()
    for k, answer in enumerate(("[1, 2]", '{"kind": "xpu", "gpus": [{}]}', '{"gpus": 42}',      # (a device
                                '{"gpus": [{"index": true}]}')):                                   # without its index too)
        py = _stub(tmp_path / f"odd{k}", [], answer=answer)
        assert "did not answer" in envs.probe_env(envs.Env("intel", py, 1))["error"]


def test_callers_that_ask_at_once_share_the_first_probe(tmp_path, monkeypatch):
    """The first answer of an environment is one probe however many threads ask for it at once (the GPU table is
    asked from several request threads): each waited for a probe of its own."""
    import threading
    import time
    envs.forget()
    count = tmp_path / "count"
    py = tmp_path / "slowpy"
    py.write_text('#!/bin/bash\necho x >> "%s"\nsleep 1\necho \'%s\'\n'
                  % (count, json.dumps(dict(kind="xpu", vendor="Intel (XPU)", gpus=_arc(1)))), encoding="utf-8")
    py.chmod(py.stat().st_mode | stat.S_IXUSR)
    e = envs.Env("intel", str(py), 1)
    got = []
    th = [threading.Thread(target=lambda: got.append(envs._answer(e))) for _ in range(4)]
    for t in th:
        t.start()
        time.sleep(0.05)
    for t in th:
        t.join(30)
    assert len(got) == 4 and all(g["gpus"][0]["name"] == "Fake Arc 0" for g in got)
    assert count.read_text().count("x") == 1
    envs.forget()

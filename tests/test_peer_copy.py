# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Copies between GPUs that return wrong data (gpu.check_peers). On a PCIe workstation with broken peer-to-peer copies
(IOMMU / ACS settings) PyTorch reported peer access and every GPU pair copied wrong data: the multi-GPU loader zeroed
nearly every particle image (its only message was "too large for the store") and a 4-GPU E-step failed on a band that
arrived corrupted. gpu.check_peers copies a known pattern between each pair of a job's GPUs once; a definite mismatch
makes the job run on its first GPU (gpu.one_gpu_if_broken: job_devices, cli.pick_devices, Classifier2D) with one line
in its log, and the loader stops when a whole group of images arrives empty.

CPU tests stand a broken copy in for the hardware (monkeypatched); the multi-GPU tests check the job's own GPUs on a
healthy machine (skipped where they cannot run) and that a job sent to one GPU loads the same spectra.

    CELERIS_DEVICE=cpu pytest -q tests/test_peer_copy.py
"""
import glob
import json
import os
import stat
import time

import mrcfile
import numpy as np
import pytest
import torch

from celeris import gpu

CPU = torch.device("cpu")


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """No answers from earlier tests or this user's cache file; not on a cluster node (job_devices "auto")."""
    monkeypatch.delenv("CELERIS_PEER_COPY", raising=False)
    monkeypatch.delenv("CELERIS_CATALOG", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(gpu, "_PEER", dict(pairs={}, said=False))
    monkeypatch.setattr(gpu, "_machine_key", lambda a, b: None)


def _broken(x, d, *a):
    """A peer copy as the broken host's: the right shape, wrong values (every 1000th value and the last zero)."""
    y = x.to(d, *a).clone()
    y.view(-1)[::1000] = 0
    y.view(-1)[-1] = 0
    return y


def _pairs(monkeypatch, answer):
    """_pair_ok standing in for real GPUs: answer(a, b) -> True / False / None; the pairs asked, in order."""
    calls = []
    monkeypatch.setattr(gpu, "_pair_ok", lambda a, b: calls.append((a.index, b.index)) or answer(a, b))
    return calls


def test_pair_check_finds_a_broken_copy(clean, monkeypatch):
    assert gpu._pair_ok(CPU, CPU, n=4096) is True                # PyTorch's copy: the values sent
    monkeypatch.setattr(gpu, "_peer", _broken)
    assert gpu._pair_ok(CPU, CPU, n=4096) is False

    def strided_only(x, d, *a):                                 # only the copy kernel's path (strided) broken
        return _broken(x, d, *a) if not x.is_contiguous() else x.to(d, *a)
    monkeypatch.setattr(gpu, "_peer", strided_only)
    assert gpu._pair_ok(CPU, CPU, n=4096) is False

    for err in (RuntimeError("CUDA error: all CUDA-capable devices are busy or unavailable"),
                gpu.OutOfMemoryError("CUDA out of memory")):     # could not check: unknown, not broken
        def refused(x, d, *a, err=err):
            raise err
        monkeypatch.setattr(gpu, "_peer", refused)
        assert gpu._pair_ok(CPU, CPU, n=4096) is None


def test_a_broken_pair_runs_the_job_on_one_gpu(clean, monkeypatch):
    calls = _pairs(monkeypatch, lambda a, b: False)
    to = torch.Tensor.to
    lines = []
    assert gpu.one_gpu_if_broken(["cuda:0", "cuda:1", "cuda:2"], log=lines.append) == ["cuda:0"]
    assert sorted(calls) == [(0, 1), (0, 2), (1, 2)] and not gpu.check_peers(["cuda:0", "cuda:1"])
    assert lines == ["[gpu] GPU-to-GPU copies on this machine return wrong data; this job runs on one GPU."]
    assert gpu.one_gpu_if_broken(["cuda:2", "cuda:1"], log=lines.append) == ["cuda:2"]     # (its first GPU)
    assert len(lines) == 1 and len(calls) == 3                  # said once, each pair checked once
    assert torch.Tensor.to is to                                # PyTorch's copies are never replaced
    assert gpu.one_gpu_if_broken(["cuda:1"], log=lines.append) == ["cuda:1"] and len(calls) == 3


def test_working_pairs_change_nothing(clean, monkeypatch):
    calls = _pairs(monkeypatch, lambda a, b: True)
    lines = []
    assert gpu.one_gpu_if_broken(["cuda:0", "cuda:1"], log=lines.append) == ["cuda:0", "cuda:1"]
    assert not lines and calls == [(0, 1)]
    assert gpu.one_gpu_if_broken(["cpu", "cpu"]) == ["cpu", "cpu"] and gpu.check_peers([]) and len(calls) == 1


def test_only_the_jobs_own_gpus_are_checked(clean, monkeypatch):
    calls = _pairs(monkeypatch, lambda a, b: True)
    gpu.check_peers(["cuda:0", "cuda:1"])
    gpu.check_peers(["cuda:2", "cuda:3"])                       # a later job of the same process on other GPUs
    assert calls == [(0, 1), (2, 3)]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    gpu.check_peers(["cuda", "cuda:1"])                         # "cuda": the current device (3)
    assert calls == [(0, 1), (2, 3), (1, 3)]


def test_a_check_that_could_not_run_is_asked_again(clean, monkeypatch):
    calls = _pairs(monkeypatch, lambda a, b: None)
    assert gpu.one_gpu_if_broken(["cuda:0", "cuda:1"]) == ["cuda:0", "cuda:1"]
    assert gpu.check_peers(["cuda:0", "cuda:1"]) and calls == [(0, 1), (0, 1)]
    calls.clear()
    gpu.check_peers(["cuda:0", "cuda:1", "cuda:2"])             # the first unknown ends the check (a failed copy can
    assert calls == [(0, 1)]                                     # leave the contexts unusable)


def test_forced_one_gpu(clean, monkeypatch):
    monkeypatch.setenv("CELERIS_PEER_COPY", "host")
    _pairs(monkeypatch, lambda a, b: pytest.fail("no check when forced"))
    assert gpu.one_gpu_if_broken(["cuda:1", "cuda:0"], log=lambda m: None) == ["cuda:1"]


def test_job_devices_gives_one_gpu_on_a_broken_machine(clean, monkeypatch):
    for k, v in dict(available=lambda: True, kind=lambda: "cuda", count=lambda: 2, held=lambda: []).items():
        monkeypatch.setattr(gpu, k, v)
    _pairs(monkeypatch, lambda a, b: False)
    assert gpu.job_devices("all") == ["cuda:0"] and gpu.job_devices("0,1") == ["cuda:0"]
    assert gpu.job_devices("auto") == [gpu.default()]


def test_answers_kept_per_user_boot_and_pair(clean, monkeypatch):
    boot = ["b1"]
    monkeypatch.setattr(gpu, "_machine_key", lambda a, b: f"{boot[0]}|drv 1|GPU-{a.index}|GPU-{b.index}")
    calls = _pairs(monkeypatch, lambda a, b: a.index != 2)
    f = gpu._cache_path()
    assert f.startswith(os.environ["XDG_CACHE_HOME"])           # the user's own folder, not a shared one
    gpu.check_peers(["cuda:0", "cuda:1"])
    assert calls == [(0, 1)] and json.loads(open(f, encoding="utf-8").read()) == {"b1|drv 1|GPU-0|GPU-1": True}
    assert os.name == "nt" or stat.S_IMODE(os.stat(f).st_mode) == 0o600
    monkeypatch.setattr(gpu, "_PEER", dict(pairs={}, said=False))     # a new process on the same boot: read
    gpu.check_peers(["cuda:0", "cuda:1"])
    assert calls == [(0, 1)]
    monkeypatch.setattr(gpu, "_PEER", dict(pairs={}, said=False))     # after a reboot: checked again
    boot[0] = "b2"
    gpu.check_peers(["cuda:0", "cuda:1"])
    assert gpu.check_peers(["cuda:2", "cuda:3"]) is False and calls == [(0, 1), (0, 1), (2, 3)]
    monkeypatch.setattr(gpu, "_PEER", dict(pairs={}, said=False))     # a broken pair on record: no check
    assert gpu.one_gpu_if_broken(["cuda:2", "cuda:3"], log=lambda m: None) == ["cuda:2"] and len(calls) == 3
    assert sorted(json.loads(open(f, encoding="utf-8").read())) == ["b1|drv 1|GPU-0|GPU-1", "b2|drv 1|GPU-0|GPU-1",
                                                   "b2|drv 1|GPU-2|GPU-3"]


def test_a_failed_cache_write_leaves_no_file(clean, monkeypatch):
    monkeypatch.setattr(gpu, "_machine_key", lambda a, b: "b|d|GPU-0|GPU-1")
    _pairs(monkeypatch, lambda a, b: True)

    def no_replace(a, b):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(os, "replace", no_replace)
    assert gpu.check_peers(["cuda:0", "cuda:1"])                # the answer stands for the process
    d = os.path.dirname(gpu._cache_path())
    assert not glob.glob(os.path.join(d, ".peer_copy.*")) and not os.path.exists(gpu._cache_path())


def _stack(path, n=600, b=48, masked=False):
    x = np.random.default_rng(0).standard_normal((n, b, b)).astype(np.float32)
    if masked:                                                   # zero outside a circle (a masked / padded stack)
        r = np.hypot(*np.meshgrid(np.arange(b) - b // 2, np.arange(b) - b // 2))
        x[:, r > b // 3] = 0
    with mrcfile.new(str(path)) as m:
        m.set_data(x)
        m.voxel_size = 4.0
    return str(path)


def _load(path, monkeypatch=None, lose=False, bits=0, **kw):
    from celeris import engine
    from celeris.engine import Classifier2D, Params
    from celeris.sources import open_source
    if lose:
        real = engine._on_device

        def lost(ims, dev, step):
            for x in real(ims, dev, step):
                yield torch.zeros_like(x)
        monkeypatch.setattr(engine, "_on_device", lost)
    lines = []
    clf = Classifier2D(open_source(path), Params(diameter_a=120, max_res_a=12, polarity=1, store_bits=bits),
                       log=lines.append, **kw)
    return clf, lines


@pytest.mark.parametrize("bits", [0, 8])
def test_images_lost_in_the_copy_stop_the_load(tmp_path, monkeypatch, bits):
    """Images that arrive as zeros (a copy that returned wrong data) stop the load with a message that says so, not
    "too large for the store"."""
    clf, lines = _load(_stack(tmp_path / "p.mrcs"), monkeypatch, lose=True, bits=bits)
    with pytest.raises(RuntimeError, match="particle loading failed") as e:
        clf._wait_loaded(clf.N)
    msg = str(e.value.__cause__)
    assert "particle images came back empty after the copy to" in msg and "all 600 of one group" in msg, msg
    assert not any("too large" in ln for ln in lines)


@pytest.mark.parametrize("bits", [0, 8, 16])
def test_masked_stacks_and_a_few_empty_images_load(tmp_path, bits):
    """A stack zero outside a circle loads; so does one with some all-zero images among the others (a micrograph's
    blank boxes: kept, as before - tests/test_engine.py::test_nonfinite_particles_blanked counts broken ones)."""
    clf, _ = _load(_stack(tmp_path / "m.mrcs", masked=True), bits=bits)
    clf._wait_loaded(clf.N)
    p = tmp_path / "z.mrcs"
    x = np.random.default_rng(1).standard_normal((600, 48, 48)).astype(np.float32)
    x[100:400] = 0
    with mrcfile.new(str(p)) as m:
        m.set_data(x)
        m.voxel_size = 4.0
    clf, _ = _load(str(p), bits=bits)
    clf._wait_loaded(clf.N)


def test_the_check_needs_a_whole_group():
    from celeris.engine import LOST_MIN, _check_arrived
    _check_arrived(LOST_MIN - 1, LOST_MIN - 1, "cpu")           # a small group
    _check_arrived(999, 1000, "cpu")                             # one image arrived
    with pytest.raises(RuntimeError, match="came back empty after the copy to cpu"):
        _check_arrived(1000, 1000, "cpu")


def _job_gpus():
    """The GPUs a test may use: those this process holds (held), else every one it sees."""
    return [torch.device(gpu.device(i)) for i in gpu.usable()] if gpu.available() else []


def _healthy(devs):
    if len(devs) < 2:
        pytest.skip("needs two GPUs")
    if not gpu.check_peers(devs):
        pytest.skip("copies between this machine's GPUs return wrong data (the jobs use one GPU here)")


@pytest.mark.skipif(not gpu.available() or gpu.count() < 2, reason="needs two GPUs")
def test_check_on_real_gpus_passes_and_is_cheap(clean):
    """A healthy multi-GPU machine: every pair of the job's GPUs copies the pattern intact; < 0.25 s a pair once the
    GPUs are started (4x RTX A5000: 6 pairs in 0.44 s)."""
    devs = _job_gpus()
    if len(devs) < 2:
        pytest.skip("needs two GPUs")
    for d in devs:
        torch.zeros(1, device=d)
        gpu.synchronize(d)
    t0 = time.perf_counter()
    ok = gpu.check_peers(devs)
    dt = time.perf_counter() - t0
    n_pairs = len(devs) * (len(devs) - 1) // 2
    print(f"\n[peer] {len(devs)} GPUs ({gpu.name(devs[0].index)}), {n_pairs} pairs checked in {dt * 1e3:.0f} ms")
    if not ok:
        pytest.skip("copies between this machine's GPUs return wrong data (the jobs use one GPU here)")
    assert len(gpu._PEER["pairs"]) == n_pairs and all(gpu._PEER["pairs"].values())
    assert dt < 0.25 * n_pairs, dt


@pytest.mark.skipif(not gpu.available() or gpu.count() < 2, reason="needs two GPUs")
def test_a_job_sent_to_one_gpu_loads_the_same_spectra(clean, monkeypatch, tmp_path):
    devs = _job_gpus()[:2]
    _healthy(devs)
    f = _stack(tmp_path / "p.mrcs", n=6000, b=40)

    def load():
        clf, lines = _load(f, bits=8, devices=devs)
        clf._wait_loaded(clf.N)
        out = clf._fetch(torch.arange(clf.N), devs[0], clf.bmax).cpu()
        clf.stop_loading()
        return clf.devs, out, lines
    d2, both, _ = load()
    monkeypatch.setenv("CELERIS_PEER_COPY", "host")
    d1, one, lines = load()
    assert len(d2) == 2 and d1 == devs[:1] and any("this job runs on one GPU" in ln for ln in lines)
    assert torch.equal(one, both)

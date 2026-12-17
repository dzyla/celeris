# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Apple display watchdog. All tensors stay on the CPU, including the retries of partially completed work."""
import pytest
import torch

from celeris import abinitio as ab, fastsearch, fscset, gpu, sharpen
from test_fscset import _halves, _tight
from test_refine_oom import _data, _run

STOP = "MPS command buffer execution failed: Impacting Interactivity"
CALLBACK = "0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity"


def test_watchdog_messages():
    for err in (RuntimeError(STOP), RuntimeError(CALLBACK), getattr(torch, "AcceleratorError", RuntimeError)(STOP)):
        assert gpu.is_mps_watchdog(err, torch.device("mps:0"))
        assert not gpu.is_oom(err)
    assert not gpu.is_mps_watchdog(ValueError(STOP), "mps")
    assert not gpu.is_mps_watchdog(RuntimeError("MPS command buffer execution failed: other error"), "mps")


@pytest.mark.parametrize("suffix", ["PageFault", "Internal", ""])
def test_fsc_propagates_other_metal_callback_errors(suffix):
    calls = []

    def fail(dev):
        calls.append(dev)
        raise RuntimeError("kIOGPUCommandBufferCallbackError" + suffix)

    with pytest.raises(RuntimeError, match="kIOGPUCommandBufferCallbackError"):
        fscset._report_device(fail, "mps", "", print, "FSC")
    assert calls == ["mps"]


@pytest.mark.parametrize("dev", ["cpu", "cuda:0", "xpu:0"])
def test_other_devices_keep_their_batches_and_raise(dev, monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "synchronize", lambda d=None: pytest.fail("unexpected synchronisation"))
    gpu.finish_mps_batch(dev)
    assert gpu.limit_batch(dev, 512, 2 ** 30) == 512
    assert ab.backprojection_batch(450, dev) == int(2e8 // (450 * 226 * 8))
    assert not gpu.large_mps_volume(dev, 800)
    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs["device"])
        raise RuntimeError(STOP)
    monkeypatch.setattr(fscset, "fsc_set", fail)
    h1, h2, apix = _halves(n=16)
    with pytest.raises(RuntimeError, match="Impacting Interactivity"):
        fscset.report_halves(str(tmp_path), "", h1, h2, h1, apix, device=dev, diameter_a=40)
    assert calls == [dev]


def test_mps_dispatch_limits(monkeypatch):
    seen = []
    monkeypatch.setattr(gpu, "synchronize", seen.append)
    gpu.finish_mps_batch("mps")
    assert seen == ["mps"]
    assert gpu.limit_batch("mps", 1024, 2 ** 20) == 128
    assert gpu.limit_batch("mps", 4, 2 ** 20) == 4
    assert gpu.limit_batch("mps", 8, 2 ** 30) == 1
    assert ab.backprojection_batch(450, "mps") == 13  # below Reconstruct's usual floor of 16
    assert not gpu.large_mps_volume("mps", 256)
    assert gpu.large_mps_volume("mps", 258)


@pytest.mark.parametrize("large", [False, True])
def test_report_retries_on_cpu_or_goes_there_directly(monkeypatch, tmp_path, large):
    h1, h2, apix = _halves(n=48)
    mask = _tight(h1, h2, apix)
    calls, logs = [], []
    real = fscset.fsc_set

    def compute(*args, device, **kwargs):
        calls.append(str(device))
        if str(device) == "mps":
            raise RuntimeError(STOP)
        return real(*args, device=device, **kwargs)

    monkeypatch.setattr(fscset, "fsc_set", compute)
    if large:
        monkeypatch.setattr(gpu, "MPS_BATCH_BYTES", 8 * 48 ** 3 - 1)
        assert sharpen.postprocess(h1, h2, mask, apix, sharpen.SharpenSettings(), dev="mps")["resolution_a"] > 0
    rep = fscset.report_halves(str(tmp_path), "", h1, h2, mask, apix, device="mps", directional=False,
                               mask_edge=False, regularised=False, log=logs.append)
    assert calls == (["cpu"] if large else ["mps", "cpu"])
    assert rep["resolution_corrected_a"] > 0 and (tmp_path / "fsc.json").exists()
    assert any("macOS stopped" in line for line in logs) == (not large)


def _simulate_mps(monkeypatch):
    monkeypatch.setattr(gpu, "is_mps", lambda dev: True)
    monkeypatch.setattr(gpu, "synchronize", lambda dev=None: None)   # (gpu.empty_cache calls it with no device on a real Mac)


def test_global_search_retries_smaller_orientation_chunks(monkeypatch):
    from test_beam_search import _case
    clf, refs, A, half = _case(n=12)
    args = clf, torch.arange(len(A)), A, torch.zeros(len(A), 2), refs, half, 16.0, 20.0
    monkeypatch.setattr(ab, "GLOBAL_KEEP_PROJ", True)
    expected = ab.global_search(*args)
    _simulate_mps(monkeypatch)
    scan, chunks = ab._global_scan_kept, []

    def fail_once(Xs, C2, Pk, P2k, hc, *args):
        chunks.append(hc)
        if len(chunks) == 1:
            raise RuntimeError(STOP)
        return scan(Xs, C2, Pk, P2k, hc, *args)

    monkeypatch.setattr(ab, "_global_scan_kept", fail_once)
    actual = ab.global_search(*args)
    assert chunks[1] == chunks[0] // 2
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)


def test_beam_search_retries_smaller_screen_products(monkeypatch):
    from test_beam_search import _case
    clf, refs, A, half = _case(n=12, apix=2.0)
    args = clf, torch.arange(len(A)), A, torch.zeros(len(A), 2), refs, half, 4.0, 10.0
    opts = fastsearch.BeamOptions(keep=(4, 2, 1), final_step_deg=1.5)
    expected = fastsearch.beam_search_multi(*args, opts=opts)
    _simulate_mps(monkeypatch)
    mm, products, candidates = torch.mm, [], []
    failed = False

    def record(a, b):
        products.append((a.shape[0], b.shape[1]))
        return mm(a, b)

    def finish(dev=None):
        nonlocal failed
        if not failed and len(products) == 4:  # second half's screen, after recording the first half
            failed = True
            raise RuntimeError(STOP)

    monkeypatch.setattr(torch, "mm", record)
    monkeypatch.setattr(gpu, "synchronize", finish)
    actual = fastsearch.beam_search_multi(*args, opts=opts, stats=dict(screen_cands=candidates))
    assert failed and products[4] == tuple(size // 2 for size in products[0])
    assert torch.cat([c[0] for c in candidates]).sort().values.tolist() == list(range(len(A)))
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("n", [12, 2])
def test_beam_search_retries_smaller_level_scores(monkeypatch, n):
    """The level's block can still hit the Metal limit, or a single particle can fill the whole batch."""
    from test_beam_search import _case
    clf, refs, A, half = _case(n=n, apix=2.0)
    args = clf, torch.arange(len(A)), A, torch.zeros(len(A), 2), refs, half, 4.0, 10.0
    opts = fastsearch.BeamOptions(keep=(12, 2, 1), final_step_deg=1.5)
    _simulate_mps(monkeypatch)
    monkeypatch.setattr(gpu, "MPS_BATCH_BYTES", 2 ** 20)
    expected = fastsearch.beam_search_multi(*args, opts=opts)
    score, blocks = fastsearch._score_block, []

    def fail_once(P, *args):
        blocks.append(P.shape)
        if len(blocks) == 1:
            raise RuntimeError(STOP)
        return score(P, *args)

    monkeypatch.setattr(fastsearch, "_score_block", fail_once)
    actual = fastsearch.beam_search_multi(*args, opts=opts)
    assert blocks[1][1:] == blocks[0][1:] and 0 < blocks[1][0] < blocks[0][0]
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("mps, attempts", [(False, 1), (True, 2)])
def test_beam_search_retries_only_once_on_mps(monkeypatch, mps, attempts):
    from test_beam_search import _case
    clf, refs, A, half = _case(n=4)
    if mps:
        _simulate_mps(monkeypatch)
    calls = []

    def stop(*args, **kwargs):
        calls.append(kwargs["dev"])
        assert len(calls) <= attempts
        raise RuntimeError(CALLBACK)

    monkeypatch.setattr(fastsearch, "beam_search", stop)
    with pytest.raises(RuntimeError, match="ImpactingInteractivity"):
        fastsearch.beam_search_multi(clf, torch.arange(len(A)), A, torch.zeros(len(A), 2), refs, half, 4.0, 10.0)
    assert len(calls) == attempts


def test_watchdog_at_end_of_search_batch_undoes_it(monkeypatch):
    """Deliver the asynchronous error at the sync after the noise update, before the undo record is dropped."""
    clf, A, n = _data(64)
    opts = dict(n_iter=1, noise_groups=torch.arange(n).numpy() % 4)
    logs, batches = [], []
    expected = _run(clf, A, n, logs.append, batch=32, **opts)
    _simulate_mps(monkeypatch)
    add = ab._group_noise_add
    pending = False

    def group_add(rpg, rcg, groups, residual, counts):
        nonlocal pending
        add(rpg, rcg, groups, residual, counts)
        batches.append(len(groups))
        pending = len(batches) == 1

    def finish(dev):
        nonlocal pending
        if pending:
            pending = False
            raise RuntimeError(CALLBACK)

    monkeypatch.setattr(ab, "_group_noise_add", group_add)
    monkeypatch.setattr(gpu, "finish_mps_batch", finish)
    actual = _run(clf, A, n, logs.append, batch=64, **opts)
    assert batches == [64, 32, 32]
    assert actual[3] == []  # no OOM padding change
    for got, want in zip(actual[:3], expected[:3]):
        torch.testing.assert_close(got, want)


def test_local_search_stops_at_one_particle(monkeypatch):
    clf, A, n = _data(16)
    _simulate_mps(monkeypatch)
    batches = []

    def fail(rpg, rcg, groups, residual, counts):
        batches.append(len(groups))
        raise RuntimeError(STOP)

    monkeypatch.setattr(ab, "_group_noise_add", fail)
    with pytest.raises(RuntimeError, match="Impacting Interactivity"):
        _run(clf, A, n, lambda *args: None, batch=64, n_iter=1, noise_groups=torch.arange(n).numpy() % 4)
    assert batches == [16, 8, 4, 2, 1]


def test_watchdog_after_insertion_restarts_with_empty_accumulators(monkeypatch):
    clf, A, n = _data(64)
    logs, sizes = [], []
    monkeypatch.setattr(ab, "backprojection_batch", lambda b, dev: 32)
    expected = _run(clf, A, n, logs.append, n_iter=1, sym="D2")
    _simulate_mps(monkeypatch)
    monkeypatch.setattr(ab, "backprojection_batch", lambda b, dev: 64)
    insert = ab.Volume._insert

    def partial(self, *args):
        insert(self, *args)
        sizes.append(len(args[0]))
        if len(sizes) == 1:
            raise RuntimeError(STOP)

    monkeypatch.setattr(ab.Volume, "_insert", partial)
    actual = _run(clf, A, n, logs.append, n_iter=1, sym="D2")
    assert any("back-projection, retrying with 32" in line for line in logs)
    assert actual[3] == []
    for got, want in zip(actual[:3], expected[:3]):
        torch.testing.assert_close(got, want)


def test_watchdog_after_final_symmetry_write_restarts_before_solve(monkeypatch):
    _simulate_mps(monkeypatch)
    symmetrize, logs = ab.Volume.symmetrize, []
    halves, pending = 0, False

    def write(self, ops):
        nonlocal halves, pending
        symmetrize(self, ops)
        halves += 1
        pending = halves == 2

    def finish(dev=None):
        nonlocal pending
        if pending:
            pending = False
            raise RuntimeError(STOP)

    monkeypatch.setattr(ab.Volume, "symmetrize", write)
    monkeypatch.setattr(gpu, "synchronize", finish)
    _run(*_data(32), logs.append, n_iter=1, sym="D2", pad=2)
    assert halves == 4 and any("back-projection, retrying" in line for line in logs)


def _active_refinement(log):
    _run(*_data(64), log, n_iter=4, step_min=3.0, sym="D2", pad=2, marginalize=4,
         active_set=dict(share=0.34, sweeps=1, judge=False))
    return ab.refine_particles.last_active


def test_watchdog_after_probe_keeps_accumulators_disabled(monkeypatch):
    _simulate_mps(monkeypatch)
    symmetrize, logs, checks = ab.Volume.symmetrize, [], []
    failed = False

    def room(need):
        checks.append(need)
        return len(checks) > 1  # no room before the probe, so no FSC baseline

    def stop_after_probe(self, ops):
        nonlocal failed
        if not failed and any(r.get("kind") == "probe" for r in ab.refine_particles.last_active):
            failed = True
            raise RuntimeError(STOP)
        symmetrize(self, ops)

    monkeypatch.setattr(ab, "kept_host_room", room)
    monkeypatch.setattr(ab.Volume, "symmetrize", stop_after_probe)
    records = _active_refinement(logs.append)
    assert failed and len(checks) == 1
    assert [r["kind"] for r in records] == ["probe", "rest"]


def test_watchdog_keeps_annealed_insertions_disabled(monkeypatch):
    """A host-memory refusal must survive the retry, even if the subsequent memory check would pass."""
    from test_anneal_basins import _hold_run
    _simulate_mps(monkeypatch)
    insert, checks = ab.Volume._insert, []
    failed = False

    def room(need, more):
        checks.append(need + more)
        return len(checks) > 1

    def partial(self, *args):
        nonlocal failed
        insert(self, *args)
        if checks and not failed:
            failed = True
            raise RuntimeError(STOP)

    monkeypatch.setattr(ab, "kept_host_room", room)
    monkeypatch.setattr(ab.Volume, "_insert", partial)
    _, _, records = _hold_run(alt_cache=True)
    assert failed and records
    assert all("alt_rows" not in r for r in records)
    assert len(checks) == 1


def test_watchdog_drops_failed_reconstruction_record(monkeypatch):
    _simulate_mps(monkeypatch)
    symmetrize, logs = ab.Volume.symmetrize, []
    failed = False

    def stop_once(self, ops):
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError(CALLBACK)
        symmetrize(self, ops)

    monkeypatch.setattr(ab, "kept_host_room", lambda need: True)
    monkeypatch.setattr(ab.Volume, "symmetrize", stop_once)
    records = _active_refinement(logs.append)
    assert failed and any("back-projection, retrying" in line for line in logs)
    assert records[0]["reconstruction"] and records[0]["inserted"] == 64
    assert records[1].get("kind") == "probe"  # just one successful reconstruction before the probe


def test_sharpen_retries_after_watchdog(monkeypatch, tmp_path):
    from celeris.project import Project
    from test_sharpen_consistency import _job_with_maps
    project = Project(str(tmp_path / "project"))
    job = _job_with_maps(project, "Refine3D", {}, "source")
    real, seen = sharpen.postprocess, []

    def process(*args, dev, **kwargs):
        seen.append(dev)
        if dev == "mps":
            raise RuntimeError(STOP)
        return real(*args, dev=dev, **kwargs)

    monkeypatch.setattr(gpu, "default", lambda: "mps")
    monkeypatch.setattr(sharpen, "postprocess", process)
    report = sharpen.sharpen_in_job(project, job, local_res=False)
    assert seen == ["mps", "cpu"] and report["resolution_a"] > 0

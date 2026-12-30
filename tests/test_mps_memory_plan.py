# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Memory planning on Apple GPUs (MPS): the Metal driver's share of the process limit is planned for before it is
taken (engine._plan_free, MPS_DRIVER_FRAC) and the loader takes at most MPS_LOAD_CAP images a step; other backends
plan as before (CPU, instant: the MPS readings are faked)."""
import pytest

from celeris import engine, gpu

GIB = 2 ** 30


@pytest.fixture
def plain_env(monkeypatch):
    monkeypatch.delenv("CELERIS_VRAM_GB", raising=False)
    monkeypatch.delenv("CELERIS_GPU_SHARE", raising=False)
    monkeypatch.setattr(gpu, "memory_reserved", lambda dev: 0)


def _mps(monkeypatch, cap, used, driver):
    monkeypatch.setattr(gpu, "cap_bytes", lambda dev: int(cap))
    monkeypatch.setattr(gpu, "mps_memory", lambda: (int(used), int(driver)))


def test_driver_share_is_planned_before_the_driver_takes_it(monkeypatch, plain_env):
    """The issue's first Class2D: 13.02 GiB allowed, the driver holding almost nothing when the loader planned. Before,
    the plan was 0.9 x cap less the driver's reading (11.7 GB: 1182 images of box 450 a step, out of memory with
    5.17 GiB of driver memory beside them); now the driver's share is kept out of it."""
    total, cap = 24 * GIB, int(13.02 * GIB)
    _mps(monkeypatch, cap, used=int(0.5e9), driver=int(0.55e9))
    free = engine._plan_free("mps", total, total)
    assert free == int(0.9 * cap) - int(0.5e9) - int(engine.MPS_DRIVER_FRAC * cap)
    assert free + int(0.5e9) + int(5.17 * GIB) <= cap          # the planned tensors and the driver's 5.17 GiB fit
    assert engine.load_step(450, free, cap=engine.MPS_LOAD_CAP) <= engine.MPS_LOAD_CAP
    # the driver already holding more than its share: what it holds counts
    _mps(monkeypatch, cap, used=int(1e9), driver=int(8e9))
    assert engine._plan_free("mps", total, total) == int(0.9 * cap) - int(1e9) - int(7e9)
    # never below zero
    _mps(monkeypatch, cap, used=int(12e9), driver=int(13e9))
    assert engine._plan_free("mps", total, total) == 0


def test_other_backends_plan_as_before(monkeypatch, plain_env):
    """No MPS limit (cap_bytes 0: CUDA, ROCm, XPU, the CPU): the MPS readings are never asked and the plan is the
    free memory less the headroom, as before."""
    def never():
        raise AssertionError("mps_memory read off MPS")
    monkeypatch.setattr(gpu, "cap_bytes", lambda dev: 0)
    monkeypatch.setattr(gpu, "mps_memory", never)
    total = 24 * GIB
    assert engine._plan_free("cuda:0", total, total) == total - int(0.1 * total)
    assert engine._plan_free("cuda:0", 5 * GIB, total) == 5 * GIB - int(0.1 * total)


def test_loader_cap_only_on_apple_gpus(monkeypatch):
    """load_cap: MPS_LOAD_CAP images a step on an Apple GPU, load_step's own 2048 elsewhere (the same steps as before)."""
    assert engine.load_cap("cpu") == 2048
    assert engine.load_step(256, 20e9, cap=engine.load_cap("cpu")) == engine.load_step(256, 20e9) == 2048
    monkeypatch.setattr(gpu, "is_mps", lambda dev: True)
    assert engine.load_cap("mps") == engine.MPS_LOAD_CAP == 512
    assert engine.load_step(256, 20e9, cap=engine.load_cap("mps")) == 512


def test_mps_memory_without_mps(monkeypatch):
    """gpu.mps_memory is (0, 0) where torch.mps does not report (no MPS build, or its calls fail)."""
    import types
    monkeypatch.setattr(gpu.torch, "mps", types.SimpleNamespace(), raising=False)
    assert gpu.mps_memory() == (0, 0)


# ---------------------------------------------------------------------------------------------------------------------
# Out of memory after the plan (any backend): the loader's step, Class2D's pass and Refine3D's working box. The errors
# are injected; a run without one takes none of these paths.
import math                                    # noqa: E402

import numpy as np                             # noqa: E402
import torch                                   # noqa: E402

BOX, APIX, PER_FILE = 24, 10.0, 100


class _Source:
    """An in-memory particle stack in files of PER_FILE images, read in seeded file order (sources._StackReader)."""
    kind, polarity_hint, parts = None, None, None

    def __init__(self, images):
        from celeris.engine import Optics
        self.images = images
        self.N, self.box, self.apix = len(images), BOX, APIX
        self.ctf = np.zeros((self.N, 6), np.float32)
        self.optics = Optics(voltage_kv=300.0, cs_mm=2.7, q0=0.1, no_ctf=True)

    def chunks(self, threads=8, shuffle_seed=None, native16=False):
        groups = [np.arange(i, min(i + PER_FILE, self.N)) for i in range(0, self.N, PER_FILE)]
        if shuffle_seed is not None:
            np.random.default_rng(shuffle_seed).shuffle(groups)
        for g in groups:
            yield g, self.images[g]


def _images(n=1500, nan_row=None):
    g = torch.Generator().manual_seed(5)
    r = torch.arange(BOX, dtype=torch.float32) - BOX // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    shapes = torch.stack([torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 8.0) for cx, cy in ((-4, 0), (4, 3), (0, -5))])
    lab = torch.randint(0, 3, (n,), generator=g)
    im = (shapes[lab] + 0.8 * torch.randn(n, BOX, BOX, generator=g)).numpy().astype(np.float32)
    if nan_row is not None:
        im[nan_row, 3, 3] = np.nan
    return im


def _clf(images, logs=None, **kw):
    from celeris.engine import Classifier2D, Params
    p = Params(n_classes=3, diameter_a=160.0, max_res_a=25.0, seed=3, polarity=1, **kw)
    return Classifier2D(_Source(images), p, devices=["cpu"],
                        log=(lambda *a: None) if logs is None else (lambda m, *a: logs.append(str(m))))


def _oom():
    return gpu.OutOfMemoryError("MPS backend out of memory (injected)")


def _fail_steps_over(monkeypatch, fits):
    """The loader's steps of more than `fits` images run out of memory before any of their images is touched; the
    retry allowed on the CPU (on a GPU it always is: engine._load_retry)."""
    real = engine._on_device

    def on_device(ims, dev, step):
        if step > fits:
            raise _oom()
        return real(ims, dev, step)
    monkeypatch.setattr(engine, "_on_device", on_device)
    monkeypatch.setattr(engine, "_load_retry", lambda dev: True)


def test_loader_retries_a_group_with_fewer_images_per_step(monkeypatch):
    """A loader step that runs out of memory: the group is loaded again with half the images per step (the images are
    still on the host) until it fits; the stored spectra are those of a load that never ran out, the blanked image
    counted and reported once."""
    im = _images(nan_row=7)
    ref = _clf(im)
    ref._wait_loaded(ref.N)
    _fail_steps_over(monkeypatch, 64)
    logs = []
    clf = _clf(im, logs)
    clf._wait_loaded(clf.N)
    torch.testing.assert_close(clf.data, ref.data, rtol=0, atol=1e-6)
    assert [x.tolist() for x in clf.nonfinite] == [x.tolist() for x in ref.nonfinite] == [[7]]
    assert any("[load] out of GPU memory at 128 images per GPU step: loading again with 64" in m for m in logs), logs
    assert sum("NaN / inf" in m for m in logs) == 1, logs


def test_loader_halves_down_to_the_floor_not_below(monkeypatch):
    """The step after 64 is the floor (48 here), not 32; out of memory at the floor fails the load with the error."""
    monkeypatch.setattr(engine, "load_floor", lambda B, floor=32: 48)
    _fail_steps_over(monkeypatch, 50)
    logs = []
    clf = _clf(_images(n=300), logs)
    clf._wait_loaded(clf.N)
    assert any("at 64 images per GPU step: loading again with 48" in m for m in logs), logs
    _fail_steps_over(monkeypatch, 40)
    logs = []
    clf = _clf(_images(n=300), logs)
    with pytest.raises(RuntimeError, match="particle loading failed") as e:
        clf._wait_loaded(clf.N)
    assert gpu.is_oom(e.value.__cause__) and any("loading again with 48" in m for m in logs), logs


def test_loader_on_the_cpu_does_not_retry(monkeypatch):
    """On the CPU the loader's images can be the reader's own arrays (blanked in place): out of memory fails the load
    at once, as before; load_floor is load_step's floor."""
    def on_device(ims, dev, step):
        raise _oom()
    monkeypatch.setattr(engine, "_on_device", on_device)
    logs = []
    clf = _clf(_images(n=300), logs)
    with pytest.raises(RuntimeError, match="particle loading failed") as e:
        clf._wait_loaded(clf.N)
    assert gpu.is_oom(e.value.__cause__) and not any("loading again" in m for m in logs), logs
    assert engine._load_retry("cpu") is False
    assert engine.load_floor(BOX) == 32 and engine.load_floor(1200) == 21
    assert engine.load_step(BOX, 0) == engine.load_floor(BOX)          # (the floor load_step had)


def test_class2d_pass_redone_with_smaller_batches(monkeypatch):
    """Out of memory in the second batch of the first iteration's pass (the first batch's poses already written):
    the poses are put back and the pass done again with half the particles per batch, in this iteration and the
    later ones - the run is the one made with those batches from the start, number for number."""
    im = _images()
    kw = dict(n_iter=3, n_full_iter=1, batch_per_class=200, hard_pose=True, class_prior=False)
    ref = _clf(im, batch_size=32, **kw)
    ref._wait_loaded(ref.N)
    ref.run()
    real, calls = engine.Classifier2D._batch_all, [0]

    def batch_all(self, dev, c, idx, acc):
        calls[0] += 1
        if calls[0] == 2:
            raise _oom()
        return real(self, dev, c, idx, acc)
    monkeypatch.setattr(engine.Classifier2D, "_batch_all", batch_all)
    logs = []
    clf = _clf(im, logs, batch_size=64, **kw)
    clf._wait_loaded(clf.N)
    clf.run()
    assert clf._batch_cap == 32
    assert any("[mem] out of GPU memory in iteration 1: its pass is done again with 32 particles per batch" in m
               for m in logs), logs
    for k in ("cls", "psi", "offsets", "maxprob", "loglik", "nsig", "cpost", "seen"):
        assert torch.equal(getattr(clf, k), getattr(ref, k)), k
    torch.testing.assert_close(clf.classes, ref.classes, rtol=0, atol=0)


def test_class2d_pass_out_of_memory_at_the_smallest_batch_is_raised(monkeypatch):
    def batch_all(self, dev, c, idx, acc):
        raise _oom()
    monkeypatch.setattr(engine.Classifier2D, "_batch_all", batch_all)
    clf = _clf(_images(n=600), n_iter=1, n_full_iter=1, batch_size=16)
    clf._wait_loaded(clf.N)
    with pytest.raises(gpu.OutOfMemoryError):
        clf.run()
    assert clf._batch_cap == engine.PASS_MIN_BATCH


# ------------------------------------------------------------------------------------------- Refine3D's working box
def test_smaller_box_arithmetic():
    """smaller_box: ~10 % smaller, even, while 2.2 x its pixel size stays finer than the resolution reached; box_res_a:
    the max_res_a at which the 3D loader's box (2 ceil(box_a / max_res_a) + 4) is that box."""
    from celeris.jobs_refine3d import box_res_a, smaller_box
    box_a = 450 * 0.885
    assert smaller_box(426, box_a, 8.0) == 382
    assert smaller_box(382, box_a, float("nan")) == 342
    assert smaller_box(426, box_a, 2.4) == 382                  # (2.2 x 398.25 A / 382 = 2.29 A, finer than 2.4 A)
    assert smaller_box(426, box_a, 2.2) is None                 # (2.29 A >= 2.2 A: the box would limit the refinement)
    assert smaller_box(70, box_a, float("nan")) is None         # (not below 64)
    for b in (64, 100, 324, 382, 426, 450):
        r = box_res_a(b, box_a)
        assert int(math.ceil(2 * box_a / r / 2.0)) * 2 + 4 == b, b


def _round(monkeypatch, fail_boxes, res_a=8.0, error=None, loaded=None):
    """jobs_refine3d with _refine3d_round replaced: it runs out of memory at the smallest footprint while the working box
    (from the max_res_a it is given; the job's 426 without one) is in fail_boxes."""
    from celeris import abinitio as ab
    from celeris import jobs_refine3d as jr
    box_a, calls = 450 * 0.885, []

    def round_(project, job, log=print, s=None):
        b = 426 if s is None else int(math.ceil(2 * box_a / s.max_res_a / 2.0)) * 2 + 4
        calls.append(b)
        if b in fail_boxes:
            ab.refine_particles.last_smallest_oom = dict(box=b, box_a=box_a, iteration=2, res_a=res_a)
            raise error or _oom()
        if loaded:                                   # (the box the loader actually used: refine_particles.last_pad)
            ab.refine_particles.last_pad = dict(pad=1, how="automatic", box=loaded, gpu_gb=None)
        return {"resolution_a": 3.1}
    monkeypatch.setattr(jr, "_refine3d_round", round_)
    monkeypatch.setattr(jr, "settings_of", lambda job, cls: jr.Refine3DSettings())
    return jr, calls


def test_refine3d_starts_again_at_a_smaller_working_box(monkeypatch):
    jr, calls = _round(monkeypatch, {426, 382})
    logs = []
    summ = jr._refine3d_fitting(None, None, logs.append)
    assert calls == [426, 382, 342]
    assert [f["step"] for f in summ["memory_fallback"]] == ["working box at most 382 px", "working box at most 342 px"]
    assert "342 px instead of 426 px" in summ["warnings"][0]
    assert any("the refinement starts again with a working box of at most 382 px" in m for m in logs), logs


def test_refine3d_reports_the_box_the_loader_used(monkeypatch):
    """The loader may lower the working box asked for to what the GPU has free: the warning names the box used."""
    jr, calls = _round(monkeypatch, {426}, loaded=372)
    summ = jr._refine3d_fitting(None, None, lambda *a: None)
    assert calls == [426, 382] and "working box 372 px instead of 426 px" in summ["warnings"][0], summ


def test_refine3d_refusal_names_max_res_a(monkeypatch):
    """No smaller box keeps the resolution reached: the refusal names max_res_a and closing other programs."""
    jr, calls = _round(monkeypatch, {426}, res_a=2.2)
    with pytest.raises(RuntimeError, match="set a coarser max_res_a .* close other programs") as e:
        jr._refine3d_fitting(None, None, lambda *a: None)
    assert calls == [426] and gpu.is_oom(e.value.__cause__)


def test_refine3d_other_errors_and_other_out_of_memory_pass_through(monkeypatch):
    jr, calls = _round(monkeypatch, {426}, error=ValueError("not memory"))
    with pytest.raises(ValueError, match="not memory"):
        jr._refine3d_fitting(None, None, lambda *a: None)
    from celeris import abinitio as ab
    jr, calls = _round(monkeypatch, set())

    def oom_elsewhere(project, job, log=print, s=None):        # (out of memory, not at refine_particles' floor)
        raise _oom()
    monkeypatch.setattr(jr, "_refine3d_round", oom_elsewhere)
    with pytest.raises(gpu.OutOfMemoryError):
        jr._refine3d_fitting(None, None, lambda *a: None)
    assert ab.refine_particles.last_smallest_oom is None

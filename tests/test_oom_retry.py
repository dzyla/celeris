# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Out-of-memory fallbacks run after the except block (gpu.retry_on_oom): inside the handler the
exception's traceback keeps the failed call's frames, and with them its GPU tensors, alive, so a release there frees
nothing and the fallback ran out of memory too (TomoCtfRefine at box 512 on a 24 GB card). An object with a weakref
stands in for the failed attempt's tensors; TomoCtfRefine's unpadded-reference fallback runs on a simulated series.
CPU, ~1 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_oom_retry.py
"""
import gc
import weakref

import numpy as np
import pytest

from celeris import gpu


class Held:
    """Stands in for the GPU tensors a failed attempt made (half maps, a mask, a partly built Volume)."""


def _failing(alive: list):
    held = Held()                                        # (a local of the failing frame, as a tensor would be)
    alive.append(weakref.ref(held))
    raise gpu.OutOfMemoryError("CUDA out of memory. Tried to allocate 4.00 GiB (simulated)")


def test_inside_the_except_block_the_failed_attempt_is_alive():
    """The mechanism: inside the handler the failed frame's object is alive even after gc.collect, freed once the
    block has ended."""
    alive, inside = [], []
    try:
        _failing(alive)
    except gpu.OutOfMemoryError:
        gc.collect()
        inside.append(alive[0]() is not None)
    assert inside == [True]
    assert alive[0]() is None


def test_retry_on_oom_frees_the_failed_attempt_before_the_fallback():
    alive, seen, said = [], [], []

    def fallback():
        seen.append(alive[0]() is None)
        return "unpadded"
    out = gpu.retry_on_oom(lambda: _failing(alive), fallback, on_oom=lambda e: said.append(type(e).__name__))
    assert out == "unpadded" and seen == [True] and said == [gpu.OutOfMemoryError.__name__]


def test_retry_on_oom_first_success_and_other_errors():
    calls = []
    assert gpu.retry_on_oom(lambda: 1, lambda: calls.append("fallback")) == 1 and calls == []

    def broken():
        raise ValueError("not memory")
    with pytest.raises(ValueError, match="not memory"):                 # only out of memory is caught
        gpu.retry_on_oom(broken, lambda: calls.append("fallback"))
    assert calls == []

    def alloc_failed():                                                 # catch: abinitio._is_oom's cuFFT failure
        raise RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED")
    from celeris.abinitio import _is_oom
    assert gpu.retry_on_oom(alloc_failed, lambda: 2, catch=_is_oom) == 2


def test_a_fallback_out_of_memory_too_raises_its_own_error_with_a_note():
    alive = []

    def again():
        raise gpu.OutOfMemoryError("CUDA out of memory. Tried to allocate 512.00 MiB (simulated)")
    with pytest.raises(gpu.OutOfMemoryError, match="512.00 MiB") as ei:
        gpu.retry_on_oom(lambda: _failing(alive), again)
    assert ei.value.__context__ is None                                  # (not chained: the first frames are gone)
    assert any("4.00 GiB" in n for n in getattr(ei.value, "__notes__", [])), ei.value
    assert alive[0]() is None


def test_on_devices_error_holds_no_worker_tensors_in_a_cycle():
    """abinitio.on_devices with two workers, the second out of memory: once the caller's handler has ended, neither
    worker's objects are alive - with the cyclic collector off (an error kept in the workers' shared list, whose
    traceback held the worker frame holding that list, kept both until a gc pass)."""
    from types import SimpleNamespace
    from celeris import abinitio as ab
    clf = SimpleNamespace(devs=["cpu", "cpu"], dev="cpu")
    refs = []

    def work(lo, hi, d):
        held = Held()
        refs.append(weakref.ref(held))
        if lo > 0:
            raise gpu.OutOfMemoryError("CUDA out of memory (simulated, worker 2)")
        return held
    gc.collect()
    gc.disable()
    try:
        try:
            ab.on_devices(clf, 4, work, min_share=1)
        except gpu.OutOfMemoryError:
            pass
        alive = [r() is not None for r in refs]
    finally:
        gc.enable()
    assert len(refs) == 2 and alive == [False, False], alive
    assert ab.on_devices(clf, 4, lambda lo, hi, d: (lo, hi), min_share=1) == [(0, 2), (2, 4)]


def test_strong_density_pieces_falls_back_to_the_cpu(monkeypatch):
    """StrongDensity.pieces out of memory regridding the mask on its device: the CPU copy is regridded on the CPU
    (it went back to the device before, and ran out of memory there again)."""
    import torch
    from celeris import masking
    sd = masking.StrongDensity(torch.rand(40, 40, 40), 2.0)
    real, devices = masking.StrongDensity._grid_mask, []

    def grid_mask(self, mask, device=None):
        d = str(self.device if device is None else device)
        devices.append(d)
        if len(devices) == 1:
            raise gpu.OutOfMemoryError("CUDA out of memory (simulated)")
        return real(self, mask, device=device)
    monkeypatch.setattr(masking.StrongDensity, "_grid_mask", grid_mask)
    monkeypatch.setattr(sd, "device", torch.device("meta"))           # (stands in for a GPU: nothing can run there)
    m = torch.zeros(40, 40, 40)
    m[10:20, 10:20, 10:20] = 1
    m[25:35, 25:35, 25:35] = 1
    assert sd.pieces(m) == 2 and devices == ["meta", "cpu"], devices


def test_tomo_ctfrefine_falls_back_to_unpadded_references(tmp_path, monkeypatch):
    """TomoCtfRefine (and TomoPolish: the same _setup) whose 2x-padded references run out of memory: the failed
    attempt is freed before the unpadded references are made, the log says so, and the job finishes on them."""
    import test_tomo_refine as tr
    from celeris import tomo_refine, tomojobs
    star, X, sub, part, vmap = tr.simulate(tmp_path, noise=0.5)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(len(X)) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    real = tomo_refine.own_half_references
    pads, alive, freed_first, made = [], [], [], []

    def references(project, job, S, b, dev, apix=None, pad=2):
        pads.append(pad)
        if pad == 2:
            _failing(alive)
        freed_first.append(alive[0]() is None)
        refs, fsc = real(project, job, S, b, dev, apix=apix, pad=pad)
        made.append(refs[0].pad)
        return refs, fsc
    monkeypatch.setattr(tomo_refine, "own_half_references", references)
    lines = []
    j = tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(     # (the refinement's own references)
        min_res_a=60.0, min_particles=3, fit_reference="refinement", reference_mask="solvent"))
    summ = reg["TomoCtfRefine"].run(P, j, log=lambda m="", *a, **k: lines.append(str(m)))
    assert pads == [2, 1] and freed_first == [True] and made == [1], (pads, freed_first, made)
    assert any("no GPU memory for 2x-padded references" in x and "unpadded (gridding-corrected)" in x for x in lines)
    assert summ.get("tilts_fitted", 0) > 0, summ


def test_tomo_ctfrefine_remade_references_fall_back_to_unpadded(tmp_path, monkeypatch):
    """TomoCtfRefine's default references (settings version 3: made again from the particles cut at the fit's box
    when the stacks were cropped, in a sphere): the refinement's own references are not made only to be thrown away,
    and both the recut half maps' 2x-padded accumulators and the 2x-padded references fall back to unpadded ones
    when they run out of memory, on every GPU. The refinement's own references: with shift_range_a
    0 they are not made (they would only be thrown away); with shift_range_a > 0 (the default since settings version
    5) they are made once, for the search of each tilt's own shift before the particles are recut,
    and fall back to unpadded ones too."""
    import test_tomo_refine as tr
    from celeris import tomo_ctfrefine as tc
    from celeris import tomo_refine, tomo_refine_terms, tomojobs
    star, X, sub, part, vmap = tr.simulate(tmp_path, noise=0.5)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(len(X)) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    real_recut, real_refs = tc.recut_references, tomo_refine.references_from_halves
    real_own = tomo_refine.own_half_references
    own_pads, recut_pads, ref_pads, inside_own = [], [], [], [False]

    def own(*a, pad=2, **k):
        own_pads.append(pad)
        if pad == 2:
            raise gpu.OutOfMemoryError("CUDA out of memory (simulated own references)")
        inside_own[0] = True
        try:
            return real_own(*a, pad=pad, **k)
        finally:
            inside_own[0] = False

    def recut(*a, pad=2, **k):
        recut_pads.append(pad)
        if pad == 2:
            raise gpu.OutOfMemoryError("CUDA out of memory (simulated recut)")
        return real_recut(*a, pad=pad, **k)

    def refs(h1, h2, mask, dev, pad=2):
        if not inside_own[0]:                                       # (the fit's references, not own_half_references')
            ref_pads.append(pad)
            if pad == 2:
                raise gpu.OutOfMemoryError("CUDA out of memory (simulated references)")
        return real_refs(h1, h2, mask, dev, pad)
    monkeypatch.setattr(tomo_refine, "own_half_references", own)
    monkeypatch.setattr(tc, "recut_references", recut)
    monkeypatch.setattr(tomo_refine, "references_from_halves", refs)
    monkeypatch.setattr(tomo_refine_terms, "references_from_halves", refs)    # (own_half_references' module)
    for shift_range in (0.0, 20.0):
        del own_pads[:], recut_pads[:], ref_pads[:]
        lines = []
        j = tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(min_res_a=60.0, min_particles=3,
                                                                          shift_range_a=shift_range))
        summ = reg["TomoCtfRefine"].run(P, j, log=lambda m="", *a, **k: lines.append(str(m)))
        assert own_pads == ([2, 1] if shift_range else []), (shift_range, own_pads)
        assert recut_pads == [2, 1] and ref_pads[:2] == [2, 1], (shift_range, recut_pads, ref_pads)
        assert summ.get("fit_reference") == "recut" and summ.get("tilts_fitted", 0) > 0, summ
        assert sum("unpadded" in x for x in lines) >= (3 if shift_range else 2), lines


def test_recut_references_in_chunks_are_the_same(tmp_path, monkeypatch):
    """recut_references inserts each tilt's images in chunks (dense (n, box, box/2+1) spectra: a tilt of many
    particles at box 512 held GBs): any chunk size gives the same half maps."""
    import torch
    import test_tomo_refine as tr
    from celeris import tomo_ctfrefine as tc
    from celeris import tomo_ctfrefine_core
    from celeris import tomojobs
    star, X, sub, part, vmap = tr.simulate(tmp_path, noise=0.5)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(len(X)) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    j = tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(min_res_a=60.0, min_particles=3))
    s = tc.settings_of(j, tc.TomoCtfRefineSettings)
    S, rj, refs, band, box, bin_, box_a, hi, base, dev, fsc = tc._setup(P, j, s, log=lambda *a, **k: None)
    out = []
    for nbytes in (tc.RECUT_CHUNK_BYTES, 1):
        monkeypatch.setattr(tc, "RECUT_CHUNK_BYTES", nbytes)
        monkeypatch.setattr(tomo_ctfrefine_core, "RECUT_CHUNK_BYTES", nbytes)       # (moved: its reader)
        h1, h2, _ = tc.recut_references(P, j, s, S, rj, band, box, bin_, box_a, dev, ctf_set=base,
                                        log=lambda *a, **k: None)
        out.append((h1.cpu(), h2.cpu()))
    for a_, b_ in zip(out[0], out[1]):
        assert torch.allclose(a_, b_, rtol=1e-4, atol=1e-6 * float(a_.abs().max()))


def test_tomo_ctfrefine_workers_take_the_first_gpus_padding_without_a_retry(tmp_path, monkeypatch):
    """Several GPUs: the references are made 2x-padded or unpadded once, on the calling thread (retry_on_oom there);
    every other GPU's worker makes its copy at that padding without a retry of its own - release_after_oom empties
    the allocator's cache, which must not happen from a worker thread while other GPUs' kernels run. Since settings
    version 5 (shift_range_a) the job does this twice: the refinement's own references for the
    search of each tilt's own shift (own_half_references -> references_from_halves), then the fit's references from
    the recut half maps; 2x padding runs out of memory on the calling thread both times here."""
    import threading
    import test_tomo_refine as tr
    from celeris import tomo_refine, tomo_refine_terms, tomojobs
    if gpu.available() and gpu.count() < 2:
        pytest.skip("two workers: CELERIS_FAKE_DEVICES acts on the CPU only, and this machine has one GPU")
    monkeypatch.setenv("CELERIS_FAKE_DEVICES", "2")
    star, X, sub, part, vmap = tr.simulate(tmp_path, noise=0.5)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(len(X)) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    real_refs, real_release = tomo_refine.references_from_halves, gpu.release_after_oom
    calls, released = [], []

    def refs(h1, h2, mask, dev, pad=2):
        main = threading.current_thread() is threading.main_thread()
        calls.append((main, pad))
        if pad == 2 and main:                                        # (a worker asking for 2x padding is caught below)
            raise gpu.OutOfMemoryError("CUDA out of memory (simulated references)")
        return real_refs(h1, h2, mask, dev, pad)

    def release():
        released.append(threading.current_thread() is threading.main_thread())
        return real_release()
    monkeypatch.setattr(tomo_refine, "references_from_halves", refs)
    monkeypatch.setattr(tomo_refine_terms, "references_from_halves", refs)
    monkeypatch.setattr(gpu, "release_after_oom", release)
    j = tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(min_res_a=60.0, min_particles=3, gpus="all"))
    summ = reg["TomoCtfRefine"].run(P, j, log=lambda *a, **k: None)
    assert [c for c in calls if c[0]] == [(True, 2), (True, 1)] * 2, calls      # (own references, then the fit's)
    workers = [c for c in calls if not c[0]]
    assert workers and all(p == 1 for _, p in workers), calls
    mains = [k for k, c in enumerate(calls) if c[0]]
    assert any(not c[0] for c in calls[mains[1]:mains[2]]) and any(not c[0] for c in calls[mains[3]:]), calls
    assert released and all(released), released
    assert summ.get("tilts_fitted", 0) > 0, summ


@pytest.mark.parametrize("error, want", [
    (gpu.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 23.5 GiB"), True),
    (MemoryError("Unable to allocate 12.4 GiB for an array with shape (41000, 200, 200)"), True),
    (RuntimeError("CUDA out of memory. Tried to allocate 120.00 MiB"), True),
    (RuntimeError("CUDA error: out of memory\nCUDA kernel errors might be asynchronously reported"), True),
    (RuntimeError("out of memory"), True),
    (RuntimeError("Triton Error [CUDA]: out of memory"), True),
    (RuntimeError("HIP out of memory. Tried to allocate 2.00 GiB"), True),
    (RuntimeError("MPS backend out of memory (MPS allocated: 17.9 GB, other allocations: 1.2 GB)"), True),
    (RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED"), True),
    (RuntimeError("cuDNN error: CUDNN_STATUS_ALLOC_FAILED"), True),
    (RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"), True),
    (RuntimeError("Triton Error [CUDA]: CUDA_ERROR_OUT_OF_MEMORY"), True),
    (RuntimeError("cudaErrorMemoryAllocation: out of memory"), True),
    (RuntimeError("HIP error: hipErrorOutOfMemory"), True),
    (RuntimeError("Native API failed. Native API returns: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)"), True),
    (RuntimeError("Native API returns: -6 (UR_RESULT_ERROR_OUT_OF_HOST_MEMORY)"), True),
    # a kernel fault that mentions memory, a compile error, anything else: the kernel is turned off, not retried
    (RuntimeError("Triton compilation failed: out of memory bounds access"), False),
    (RuntimeError("index out of memory access in kernel splat_insert"), False),
    (RuntimeError("CUDA error: an illegal memory access was encountered"), False),
    (RuntimeError("Triton Error [CUDA]: CUDA_ERROR_ILLEGAL_ADDRESS"), False),
    (RuntimeError("CompilationError: at 12:8: index out of bounds"), False),
    (RuntimeError("shape mismatch"), False),
    (RuntimeError("PassManager::run failed"), False),
    (TypeError("out of memory"), False),
    (ValueError("CUDA out of memory"), False),
    (KeyError("insert"), False),
])
def test_is_oom_names_failed_allocations_only(error, want):
    """gpu.is_oom decides two things: a retry with less (true) and whether a failed kernel is turned off for the
    process (false). A kernel bug whose text only mentions memory must not burn the bounded retries."""
    from celeris.abinitio import _is_oom
    assert gpu.is_oom(error) is want
    assert _is_oom(error) is want                # (one rule: the 3D core's retries catch what its kernels let through)

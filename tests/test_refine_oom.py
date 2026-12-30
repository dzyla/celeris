# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A GPU running out of memory in refine_particles' local search (a small card: 8 GB laptops) is not the end of the
refinement: the batch is undone and done again in smaller batches, with the same result. CPU: the error is injected."""
import sys

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from test_noise_start import _Loaded, _simulate


class _RunsOut(_Loaded):
    """_Loaded whose alignment fetch in the local search (refine_particles' estep) raises out-of-memory for every batch
    larger than `fits` particles, `times` times."""

    error = gpu.OutOfMemoryError("CUDA out of memory (injected)")

    def __init__(self, *a, fits=24, times=2, **k):
        super().__init__(*a, **k)
        self.fits, self.left = fits, times

    def _fetch_align(self, idx, dev, b):
        if len(idx) > self.fits and self.left and sys._getframe(1).f_code.co_name == "estep":
            self.left -= 1
            raise type(self.error)(*self.error.args)
        return super()._fetch_align(idx, dev, b)


def _refine(clf, A0, n, log):
    torch.manual_seed(0)
    _, A, t, *_ = ab.refine_particles(clf, torch.arange(n), A0.clone(), torch.zeros(n, 2), [clf.v0], n_iter=2,
                                      res_start=15.0, step_start=3.0, step_min=1.5, sym="C1", batch=64,
                                      rescue_frac=0.0, log=log)
    return A, t


@pytest.mark.parametrize("error", [None, RuntimeError("Triton Error [CUDA]: out of memory (injected)")])
def test_local_search_retries_smaller_batches_after_out_of_memory(error):
    """error: as a kernel's launcher reports out of memory (a plain RuntimeError, which the fused scoring lets
    through): the batch is halved for it as for the allocator's error."""
    n = 160
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.5)
    plain, short = _Loaded(x, ctf_p, optics), _RunsOut(x, ctf_p, optics)
    if error is not None:
        short.error = error
    plain.v0 = short.v0 = v
    msgs = []
    A1, t1 = _refine(plain, A, n, print)
    A2, t2 = _refine(short, A, n, msgs.append)
    assert short.left == 0
    assert sum("GPU out of memory in the local search" in str(m) for m in msgs) == 2, msgs
    assert torch.allclose(A1, A2, atol=1e-5) and torch.allclose(t1, t2, atol=1e-4)


def test_out_of_memory_at_one_particle_is_raised():
    n = 40
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.5)
    clf = _RunsOut(x, ctf_p, optics, fits=0, times=100)
    clf.v0 = v
    try:
        _refine(clf, A, n, lambda *a: None)
    except gpu.OutOfMemoryError:
        return
    raise AssertionError("an out-of-memory error at batch size 1 must reach the caller")


def test_out_of_memory_after_the_group_noise_add_is_undone(monkeypatch):
    """noise_groups: a batch that runs out of memory after its residuals went into the groups' sums (rpg / rcg) is done
    again from the sums as they were before it - they were not in the undo record, so its particles counted twice in
    their groups' noise. Every add must start from zeros (a new E-step) or from the previous successful add's result."""
    n = 160
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.5)
    clf = _Loaded(x, ctf_p, optics)
    clf.v0 = v
    real = ab._group_noise_add
    calls, left = [], [1]

    def spy(rpg, rcg, g_r, r_sh, cnt):
        before = (rpg.clone(), rcg.clone())
        real(rpg, rcg, g_r, r_sh, cnt)
        if left[0] and len(g_r) > 24:
            left[0] -= 1
            raise gpu.OutOfMemoryError("CUDA out of memory (injected after the group add)")
        calls.append((before, (rpg.clone(), rcg.clone())))
    monkeypatch.setattr(ab, "_group_noise_add", spy)
    msgs = []
    torch.manual_seed(0)
    ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [clf.v0], n_iter=2, res_start=15.0,
                        step_start=3.0, step_min=1.5, sym="C1", batch=64, rescue_frac=0.0,
                        noise_groups=np.arange(n) % 4, log=msgs.append)
    assert left[0] == 0 and any("GPU out of memory in the local search" in str(m) for m in msgs), msgs
    assert len(calls) > 2
    prev = None
    for (b_p, b_c), after in calls:
        fresh = not bool(b_p.any()) and not bool(b_c.any())
        assert fresh or (prev is not None and torch.equal(b_p, prev[0]) and torch.equal(b_c, prev[1])), \
            "a group-noise add started from sums that hold a batch undone after out of memory"
        prev = after


# ---- refine_particles' fallback: out of GPU memory outside the local search's batches (references, back-projection,
# local regularisation, the solve), or a local search that fails at one particle -> the iteration done again one step
# down (pad 1, the store in host RAM, smaller back-projection batches) from the state it started with; only with no step
# left does the error reach the caller

def _run(clf, A0, n, log, **kw):
    torch.manual_seed(0)
    args = dict(n_iter=3, res_start=15.0, step_start=3.0, step_min=1.5, sym="C1", batch=64, rescue_frac=0.0, log=log)
    args.update(kw)
    maps, A, t, *_ = ab.refine_particles(clf, torch.arange(n), A0.clone(), torch.zeros(n, 2), [clf.v0], **args)
    return maps, A, t, list(ab.refine_particles.last_memory_fallback)


def _data(n=160, cls=_Loaded):
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.5)
    clf = cls(x, ctf_p, optics)
    clf.v0 = v
    return clf, A, n


def test_out_of_memory_at_pad_2_continues_at_pad_1(monkeypatch):
    """The start maps' spectra do not fit at pad 2 (iteration 1): the run goes on at pad 1, says so in its log and
    last_memory_fallback, and is the run made at pad 1 from the start, number for number."""
    clf, A0, n = _data()
    m1, A1, t1, fb1 = _run(clf, A0, n, lambda *a: None, pad=1)
    assert fb1 == []
    real, left = ab.Volume.set_real, [1]

    def set_real(self, vol):
        if self.pad == 2 and left[0]:
            left[0] -= 1
            raise gpu.OutOfMemoryError("CUDA out of memory. Tried to allocate 120.00 MiB (injected); 11.18 GiB allowed")
        return real(self, vol)
    monkeypatch.setattr(ab.Volume, "set_real", set_real)
    msgs = []
    m2, A2, t2, fb2 = _run(clf, A0, n, msgs.append, pad=2)
    assert left[0] == 0
    assert [f["step"] for f in fb2] == ["pad 1"] and fb2[0]["iteration"] == 1 and fb2[0]["pad_before"] == 2
    assert fb2[0]["allowed"] == "11.18 GiB allowed" and fb2[0]["where"] == "refine_particles"
    assert any("[3d] out of GPU memory at pad 2 (11.18 GiB allowed) in iteration 1: continuing at pad 1" in str(m)
               for m in msgs), msgs
    assert torch.equal(A1, A2) and torch.equal(t1, t2) and torch.equal(m1, m2)
    assert ab.refine_particles.last_smallest_oom is None      # (a fallback that fitted: nothing for Refine3D to shrink)


class _Late(_Loaded):
    """The second local search (loop iteration 1, counted by the test's on_devices): its first batch runs, then every
    batch fails until one of one particle has failed too (the local search's own retries exhausted)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.searches, self.batches, self.left = 0, 0, 7

    def _fetch_align(self, idx, dev, b):
        if sys._getframe(1).f_code.co_name == "estep" and self.searches == 1:
            self.batches += 1
            if self.batches >= 2 and self.left:
                self.left -= 1
                raise gpu.OutOfMemoryError("CUDA out of memory (injected in the local search)")
        return super()._fetch_align(idx, dev, b)


def test_a_late_out_of_memory_redoes_the_iteration_from_its_start(monkeypatch):
    """Out of memory at the start of an iteration (its back-projection) and late in it (the local search's batch of one
    particle, after a first batch had moved its poses) give the same run: the iteration is done again from the poses,
    scales, noise, step, histories and random state it started with, not from what the failed attempt left."""
    clf, A0, n = _data()
    real_on = ab.on_devices
    calls = {"bp": 0}

    def at_bp(c, n_, work, *a, **k):
        if work.__name__ == "bp":
            calls["bp"] += 1
            if calls["bp"] == 1:                 # loop iteration 1's reconstruction
                raise gpu.OutOfMemoryError("CUDA out of memory (injected at the back-projection)")
        return real_on(c, n_, work, *a, **k)
    monkeypatch.setattr(ab, "on_devices", at_bp)
    ma, Aa, ta, fba = _run(clf, A0, n, lambda *a: None)

    def count(c, n_, work, *a, **k):
        try:
            return real_on(c, n_, work, *a, **k)
        finally:
            if work.__name__ == "estep":
                c.searches += 1
    monkeypatch.setattr(ab, "on_devices", count)
    late, _, _ = _data(cls=_Late)
    msgs = []
    mb, Ab, tb, fbb = _run(late, A0, n, msgs.append)
    assert late.left == 0, late.left
    assert [f["step"] for f in fba] == ["pad 1"] and [f["step"] for f in fbb] == ["pad 1"]
    assert fba[0]["iteration"] == fbb[0]["iteration"] == 2
    assert any("GPU out of memory in the local search" in str(m) for m in msgs)
    assert torch.equal(Aa, Ab) and torch.equal(ta, tb) and torch.equal(ma, mb)


def test_out_of_memory_with_no_smaller_footprint_reaches_the_caller(monkeypatch):
    """Every back-projection runs out of memory: pad 1, then the back-projection's batches halved to OOM_MIN_BP, then
    the error is raised (with the smallest footprint logged)."""
    clf, A0, n = _data(n=48)
    real_on = ab.on_devices

    def on_devices(c, n_, work, *a, **k):
        if work.__name__ == "bp":
            raise gpu.OutOfMemoryError("CUDA out of memory (injected, always)")
        return real_on(c, n_, work, *a, **k)
    monkeypatch.setattr(ab, "on_devices", on_devices)
    msgs = []
    try:
        _run(clf, A0, n, msgs.append, n_iter=2)
    except gpu.OutOfMemoryError:
        steps = [f["step"] for f in ab.refine_particles.last_memory_fallback]
        assert steps[0] == "pad 1" and steps[-1] == f"back-projection batches of {ab.OOM_MIN_BP}", steps
        assert all(s.startswith("back-projection batches of ") for s in steps[1:])
        assert any("smallest footprint" in str(m) for m in msgs), msgs
        at = ab.refine_particles.last_smallest_oom        # (what Refine3D's smaller working box starts from)
        assert at["box"] == clf.bmax and at["box_a"] == clf.box_a, at
        assert at["iteration"] == ab.refine_particles.last_memory_fallback[-1]["iteration"], at
        assert at["res_a"] >= 15.0, at                    # (no FSC yet: the starting resolution)
        return
    raise AssertionError("an out-of-memory error at the smallest footprint must reach the caller")


def test_other_errors_are_not_caught(monkeypatch):
    clf, A0, n = _data(n=48)
    real_on = ab.on_devices

    def on_devices(c, n_, work, *a, **k):
        if work.__name__ == "bp":
            raise ValueError("not a memory error")
        return real_on(c, n_, work, *a, **k)
    monkeypatch.setattr(ab, "on_devices", on_devices)
    try:
        _run(clf, A0, n, lambda *a: None, n_iter=2)
    except ValueError:
        assert ab.refine_particles.last_memory_fallback == []
        return
    raise AssertionError("a ValueError must reach the caller unchanged")


def test_memory_fallback_summary():
    from celeris import jobs
    s = dict(warnings=["w"])
    assert jobs.memory_fallback_summary(dict(s), []) == s
    fb = [dict(iteration=2, iteration_text="iteration 2", where="set_real", allowed="11.18 GiB allowed", error="e",
               pad_before=2, step="pad 1")]
    out = jobs.memory_fallback_summary(dict(warnings=["w"]), fb)
    assert out["memory_fallback"] == [{k: v for k, v in fb[0].items() if k != "iteration_text"}]
    assert out["warnings"][0] == "w" and "ran out of GPU memory (11.18 GiB allowed) in iteration 2" in out["warnings"][1]
    assert "pad 1" in out["warnings"][1]
    out = jobs.memory_fallback_summary({}, [dict(fb[0], iteration="reconstruction")])
    assert "in the reconstruction and continued" in out["warnings"][0]


def test_refine_pad_counts_local_regularisation(monkeypatch):
    """refine_pad: pad 2 when the larger of the solve's peak (REFINE_BYTES per (2b)^3 and model) and the local
    regularisation / reference prior's (LOCAL_REG_B3 b^3), plus REFINE_FIXED, fits in 90 % of the free memory."""
    b = 100
    solve, lr = ab.REFINE_FIXED + 8 * ab.REFINE_BYTES * b ** 3, ab.REFINE_FIXED + ab.LOCAL_REG_B3 * b ** 3
    monkeypatch.setattr(ab, "_free", lambda dev: max(solve, lr) / 0.9 * 1.01)
    assert ab.refine_pad(b, 1, "cpu") == 2 and ab.refine_pad(b, 1, "cpu", local_reg=True, prior=True) == 2
    monkeypatch.setattr(ab, "_free", lambda dev: min(solve, lr) / 0.9 * 0.99)
    assert ab.refine_pad(b, 1, "cpu") == 1


def test_out_of_memory_steps_through_pad_15(monkeypatch):
    """With 1.5 in REFINE_PADS an out-of-memory error at pad 2 continues at pad 1.5 - the same run, number for number,
    as one made at pad 1.5 from the start - and a second one at 1.5 continues at pad 1."""
    monkeypatch.setattr(ab, "REFINE_PADS", (2, 1.5, 1))
    clf, A0, n = _data(n=64)
    m1, A1, t1, fb1 = _run(clf, A0, n, lambda *a: None, pad=1.5, n_iter=2)
    assert fb1 == []
    real, left = ab.Volume.set_real, {2: 1, 1.5: 0}

    def set_real(self, vol):
        p = 2 if self.pad == 2 else (1.5 if self.pad not in (1, 2) else 1)
        if left.get(p):
            left[p] -= 1
            raise gpu.OutOfMemoryError("CUDA out of memory. Tried to allocate 120.00 MiB (injected); 11.18 GiB allowed")
        return real(self, vol)
    monkeypatch.setattr(ab.Volume, "set_real", set_real)
    m2, A2, t2, fb2 = _run(clf, A0, n, lambda *a: None, pad=2, n_iter=2)
    assert [f["step"] for f in fb2] == ["pad 1.5"] and fb2[0]["pad_before"] == 2
    assert torch.equal(A1, A2) and torch.equal(t1, t2) and torch.equal(m1, m2)
    left.update({2: 1, 1.5: 1})
    *_, fb3 = _run(clf, A0, n, lambda *a: None, pad=2, n_iter=2)
    assert [f["step"] for f in fb3] == ["pad 1.5", "pad 1"]


class _Watched(_Loaded):
    """_Loaded that, at each local-search batch's start (its alignment fetch), notes the search frame's names the first
    time (what lives across batches) and checks that the arrays a failed batch made (weakrefs: watch) are freed."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.base, self.watch, self.kept = None, None, None

    def _fetch_align(self, idx, dev, b):
        f = sys._getframe(1)
        if f.f_code.co_name == "estep":
            if self.base is None:
                self.base = set(f.f_locals)
            if self.watch is not None:
                f.f_locals                  # (refreshed: the frame's f_locals snapshot holds what it last read)
                self.kept = sorted(nm for nm, r in self.watch if r() is not None)
                self.watch = None
        return super()._fetch_align(idx, dev, b)


@pytest.mark.parametrize("where, subpixel", [("group_add", False), ("group_add", True), ("soft_support", False),
                                             ("soft_support", True)])
def test_a_late_out_of_memory_in_a_batch_leaves_none_of_its_arrays_to_the_smaller_batch(monkeypatch, where, subpixel):
    """A batch of the soft-posterior local search (soft_mass, noise groups; subpixel shifts) that runs out of memory
    late - at its group-noise add, or in the soft support (the full posterior grid then held only by the search's
    frame): every tensor the batch made (locals of that frame, which outlive the error's traceback: projections,
    posterior grid and weights, moments, subpixel terms, residuals ...) is freed before the smaller batch starts."""
    import weakref
    n = 160
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.5)
    clf = _Watched(x, ctf_p, optics)
    clf.v0 = v
    left, watched = [1], []

    def fail_here(nb):
        if left[0] and nb > 24:
            left[0] -= 1
            f = sys._getframe(2)
            assert f.f_code.co_name == "estep"
            persistent = [f.f_locals[nm] for nm in clf.base if nm in f.f_locals]
            clf.watch = [(nm, weakref.ref(t)) for nm, t in f.f_locals.items()
                         if nm not in clf.base and torch.is_tensor(t) and not any(t is p for p in persistent)]
            watched.extend(nm for nm, _ in clf.watch)
            raise gpu.OutOfMemoryError(f"CUDA out of memory (injected at {where})")
    if where == "group_add":
        real = ab._group_noise_add

        def spy(rpg, rcg, g_r, r_sh, cnt):
            real(rpg, rcg, g_r, r_sh, cnt)
            fail_here(len(g_r))
        monkeypatch.setattr(ab, "_group_noise_add", spy)
    else:
        real = ab._soft_pose_support

        def spy(ll, grid, *a, **k):
            out = real(ll, grid, *a, **k)
            fail_here(len(ll))
            return out
        monkeypatch.setattr(ab, "_soft_pose_support", spy)
    msgs = []
    torch.manual_seed(0)
    ab.refine_particles(clf, torch.arange(n), A.clone(), torch.zeros(n, 2), [clf.v0], n_iter=2, res_start=15.0,
                        step_start=3.0, step_min=1.5, sym="C1", batch=64, rescue_frac=0.0, soft_mass=0.9,
                        noise_groups=np.arange(n) % 4, subpixel=subpixel, log=msgs.append)
    assert left[0] == 0 and any("GPU out of memory in the local search" in str(m) for m in msgs), msgs
    assert "Ws_" in watched if where == "group_add" else "posterior_grid" in watched, watched
    if subpixel and where == "group_add":
        assert "iy" in watched, watched
    assert clf.kept == [], f"held into the smaller batch: {clf.kept}"


def test_every_local_of_a_local_search_batch_is_cleared_on_out_of_memory():
    """The local search's out-of-memory handler sets to None every name its batch's code assigns (read from the
    source: a name added to the batch without being added there fails here), but for the state kept across batches."""
    import ast
    import inspect
    src = inspect.getsource(ab)
    est = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "estep")
    tr = next(n for n in ast.walk(est) if isinstance(n, ast.Try)
              and any("GPU out of memory in the local search" in ast.get_source_segment(src, h) for h in n.handlers))
    stored = set()

    def visit(node, comp=False):         # (a nested function's or a comprehension's own names are not the batch's;
        for c in ast.iter_child_nodes(node):     # a walrus in a comprehension binds in the batch's frame)
            if isinstance(c, (ast.FunctionDef, ast.Lambda)):
                continue
            if isinstance(c, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                visit(c, comp=True)
                continue
            if isinstance(c, ast.NamedExpr) and isinstance(c.target, ast.Name):
                stored.add(c.target.id)
            elif not comp and isinstance(c, ast.Name) and isinstance(c.ctx, (ast.Store, ast.Del)):
                stored.add(c.id)
            visit(c, comp)
    visit(ast.Module(body=[n for n in tr.body if not isinstance(n, ast.FunctionDef)], type_ignores=[]))
    cleared = {t.id for st in tr.handlers[0].body if isinstance(st, ast.Assign)
               and isinstance(st.value, ast.Constant) and st.value.value is None
               for t in st.targets if isinstance(t, ast.Name)}
    kept = {"ch_", "sw_", "fused_sc", "sec_e", "k_"}     # across batches; a profiler section; a loop index
    assert stored - kept - cleared == set(), sorted(stored - kept - cleared)
    assert kept & cleared == set(), sorted(kept & cleared)            # (the retry needs them)
    assert {"posterior_grid", "G_", "iy"} <= cleared


def test_out_of_memory_at_pad_2_drops_the_cached_shells_grid(monkeypatch):
    """The pad-2 attempt's cached int32 shells grid (_shells: 4 GiB at box 512) is not held into the pad-1 retry."""
    clf, A0, n = _data(n=64)
    real, seen = ab.Volume.set_real, []

    def set_real(self, vol):
        if self.pad == 2 and not seen:
            ab._shells(32, 2, "cpu")                    # (the grid a pad-2 attempt caches)
            seen.append("pad 2")
            raise gpu.OutOfMemoryError("CUDA out of memory (injected at pad 2)")
        if self.pad == 1 and len(seen) == 1:
            seen.append((32, 2, "cpu") in ab._SHELLS)
        return real(self, vol)
    monkeypatch.setattr(ab.Volume, "set_real", set_real)
    _, _, _, fb = _run(clf, A0, n, lambda *a: None, pad=2, n_iter=2)
    assert [f["step"] for f in fb] == ["pad 1"] and seen == ["pad 2", False], (fb, seen)


def test_out_of_memory_after_a_pad_2_solve_holds_no_pad_2_volume_into_pad_1(monkeypatch):
    """Out of memory at pad 2 in the second iteration (after a solve at pad 2): when the iteration's state is restored
    no pad-2 Volume is alive - neither the volumes oom_step replaces nor the loops' variables over them (v, vm)."""
    import weakref
    clf, A0, n = _data(n=64)
    real_init, real_set, real_solve = ab.Volume.__init__, ab.Volume.set_real, ab._regularise_solve
    made, state = [], dict(solved=False, failed=False, alive=None)

    def init(self, *a, **k):
        real_init(self, *a, **k)
        if self.pad == 2:
            made.append(weakref.ref(self))

    def solve(*a, **k):
        state["solved"] = True
        return real_solve(*a, **k)

    def set_real(self, vol):
        if self.pad == 2 and state["solved"] and not state["failed"]:
            state["failed"] = True
            raise gpu.OutOfMemoryError("CUDA out of memory (injected at pad 2, iteration 2)")
        return real_set(self, vol)
    real_restore = ab._IterState.restore

    def restore(self, *a, **k):                         # (at its entry: before it allocates the state again)
        if state["failed"] and state["alive"] is None:
            state["alive"] = sum(r() is not None for r in made)
        return real_restore(self, *a, **k)
    monkeypatch.setattr(ab._IterState, "restore", restore)
    monkeypatch.setattr(ab.Volume, "__init__", init)
    monkeypatch.setattr(ab.Volume, "set_real", set_real)
    monkeypatch.setattr(ab, "_regularise_solve", solve)
    _, _, _, fb = _run(clf, A0, n, lambda *a: None, pad=2, n_iter=3)
    assert [f["step"] for f in fb] == ["pad 1"] and fb[0]["iteration"] == 2, fb
    assert made and state["alive"] == 0, (len(made), state)


def test_relax_more_adds_relaxed_iterations_and_keeps_them_after_out_of_memory(monkeypatch):
    """relax_more (InitialModel's relax_from): poses that start at random C3 copies of the truth change copy in the
    first relaxed iteration in both half sets (> RELAX_MORE_FRAC: the share is the search's own copy choice per
    particle), so one more relaxed iteration follows and n_iter grows by one. An out of memory at the reconstruction
    after that decision redoes the iteration from the state it started with: the extension is kept, not lost or taken
    twice. (The C1 iterations after it end early here: converged at the finest step.)"""
    clf, A, n = _data()
    S = ab.symmetry_ops("C3")
    A0 = A @ S[torch.randint(0, 3, (n,), generator=torch.Generator().manual_seed(3))]
    kw = dict(relax_ops=S, relax_iters=1, relax_more=2)

    def run(log, **k):
        _, _, _, fb = _run(clf, A0, n, log, **dict(kw, **k))
        return fb, [h.get("copy_changed") for h in ab.refine_particles.last_history]
    msgs = []
    fb, c1 = run(msgs.append)
    assert fb == [] and c1[0] is not None and c1[1] is not None and set(c1[2:]) == {None}, c1
    assert min(c1[0]) > ab.RELAX_MORE_FRAC and max(c1[1]) <= ab.RELAX_MORE_FRAC, c1
    assert any("particles it 2/4" in str(m) for m in msgs) and any("one more relaxed iteration" in str(m) for m in msgs)
    _, c0 = run(lambda *a: None, relax_more=0)          # off: relax_iters relaxed iterations, n_iter as given
    assert c0[0] == c1[0] and set(c0[1:]) == {None}, c0
    real_on, calls = ab.on_devices, {"bp": 0}

    def at_bp(c, n_, work, *a, **k):
        if work.__name__ == "bp":
            calls["bp"] += 1
            if calls["bp"] == 1:                 # iteration 2's reconstruction: the first after the extension
                raise gpu.OutOfMemoryError("CUDA out of memory (injected at the back-projection)")
        return real_on(c, n_, work, *a, **k)
    monkeypatch.setattr(ab, "on_devices", at_bp)
    msgs = []
    fb, c2 = run(msgs.append)
    assert [f["iteration"] for f in fb] == [2], fb
    assert c2[0] == c1[0] and c2[1] is not None and max(c2[1]) <= ab.RELAX_MORE_FRAC and set(c2[2:]) == {None}, c2
    assert sum("one more relaxed iteration" in str(m) for m in msgs) == 1


def test_out_of_memory_in_the_view_limits_second_search_searches_again(monkeypatch):
    """The starting poses a view limit moved to its edge are searched again inside it in the first iteration. Out of
    memory in that search (a whole-grid search) at pad 2: the iteration done again at pad 1 makes the search again -
    the run is the one made at pad 1 from the start - and the poses do not stay at the edge unsearched."""
    from celeris import viewlimit as vl
    clf, A0, n = _data()
    lim = vl.ViewLimit("side", 35, 145)
    assert 0 < int((~lim.allowed(A0)).sum()) < n
    real_gs = ab.global_search_multi
    seen = dict(gs=0, left=0)

    def gs(*a, **k):
        seen["gs"] += 1
        if seen["left"]:
            seen["left"] -= 1
            raise gpu.OutOfMemoryError("CUDA out of memory (injected in the search inside the limit)")
        return real_gs(*a, **k)
    monkeypatch.setattr(ab, "global_search_multi", gs)

    def run(pad, fail):
        seen.update(gs=0, left=fail)
        maps, A, t, fb = _run(clf, A0, n, lambda *a: None, limit_tilt=lim, half=torch.arange(n) % 2, pad=pad)
        return maps, A, t, fb, dict(ab.refine_particles.last_search_limits), seen["gs"]
    m1, A1, t1, fb1, rec1, n1 = run(1, 0)
    assert n1 == 1 and not fb1 and rec1["searched_again"] == rec1["snapped"] > 0 and rec1["searched_again_took"] > 0
    m2, A2, t2, fb2, rec2, n2 = run(2, 1)
    assert n2 == 2 and seen["left"] == 0                # (the failed search, then the search of the iteration redone)
    assert [f["step"] for f in fb2] == ["pad 1"] and fb2[0]["iteration"] == 1
    assert rec2 == rec1
    assert torch.equal(A1, A2) and torch.equal(t1, t2) and torch.equal(m1[0], m2[0])

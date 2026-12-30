# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model editor's map level follows the model (ZoneEngine.cover): the level is a box cut around the model the
session opened on, and atoms placed past it (a second copy of the chain 50 A away here) must refine against the map,
not against the level's border value. CPU."""
import numpy as np
import pytest
import torch

from celeris import modelbuild as mb
from celeris import modelrefine as mr
from celeris import modelval as mv
from celeris import modelzone as mz

from test_modelrefine import APIX, RES, SILENT, frag, synth

SHIFT = np.array([50.0, 0.0, 0.0])            # the second copy: 50 A along x, well past the first copy's 14 A padding


def _two():
    a = frag("bpti")
    b = mv.subset(a, np.arange(len(a)))
    b.xyz = a.xyz + SHIFT
    b.chain = np.array(["B"] * len(b), a.chain.dtype)
    return a, b, mz.cat_models([a, b])


@pytest.fixture(scope="module")
def pair():
    a, b, both = _two()
    v, o = synth(both, dev=torch.device("cpu"))
    return a, b, both, v, o


def _engine(m, v, o, log=SILENT):
    return mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=log)


def _rho_grad(level, x):
    q = torch.as_tensor(np.asarray(x), dtype=torch.float32).requires_grad_(True)
    r = level.rho(q)
    g, = torch.autograd.grad(r.sum(), q)
    return r.detach().numpy(), g.numpy()


def test_level_is_built_again_when_atoms_are_placed_past_it(pair):
    a, b, both, v, o = pair
    lines = []
    eng = _engine(a, v, o, log=lambda *t, **k: lines.append(" ".join(map(str, t))))
    first = eng.level
    xa = np.asarray(a.xyz, np.float64)
    r_a0, _ = _rho_grad(first, xa)
    r_b0, g_b0 = _rho_grad(first, b.xyz)
    far = b.xyz[:, 0] > first.hi_a[0] + 1.0                           # the second copy's atoms past the first box
    assert far.sum() > 300 and np.abs(g_b0[far][:, 0]).max() == 0.0   # the first level there: no gradient along x
    assert r_b0[far].std() < 0.02 * r_a0.std()                        # ... and the border's value, not the density
    assert not eng.cover() and eng.level is first                     # nothing placed: one bounding-box check, no level
    eng.refine(residues=[3, 4])
    eng.reject()
    assert eng.level is first
    # the second copy added (as symmetry copies / a placed fragment do: the topology built again)
    eng.set_model(both)
    lv = eng.level
    assert lv is not first and eng.level_job is lv and any("built again" in t for t in lines)
    assert (lv.bg, lv.sd) == (first.bg, first.sd)                     # the first level's z-scoring: the same map weight
    r_a1, _ = _rho_grad(lv, xa)
    r_b1, g_b1 = _rho_grad(lv, b.xyz)
    # the first copy reads as before, the same density 50 A away the same (to the trilinear samples of another 0.65 A
    # grid: at most 0.09 of values 2.7 - 5.4 here, 0.01 on average)
    assert np.abs(r_a1 - r_a0).max() < 0.15 * r_a0.std() and np.abs(r_a1 - r_a0).mean() < 0.02 * r_a0.std()
    assert np.abs(r_b1 - r_a1).max() < 0.15 * r_a0.std()
    assert np.linalg.norm(g_b1[far], axis=1).min() > 0
    assert not eng.cover() and eng.level is lv                        # covered now: no level built again


def test_zone_of_placed_atoms_refines_against_the_map(pair):
    """The second copy placed 0.8 A off its density: a zone refinement brings it back (on the border value it stayed,
    a rigid shift costing no geometry)."""
    a, b, both, v, o = pair
    eng = _engine(a, v, o)
    off = mv.subset(both, np.arange(len(both)))
    off.xyz = both.xyz.copy()
    nb = len(a)
    off.xyz[nb:] += np.array([0.5, 0.5, 0.4])
    eng.set_model(off)
    res_b = np.unique(eng.T.atom_res[nb:])
    eng.refine(z=eng.zone_of(res_b), iters=300)
    eng.accept()
    ca = np.flatnonzero(np.asarray(both.name).astype(str)[nb:] == "CA") + nb
    d0 = np.linalg.norm(off.xyz[ca] - both.xyz[ca], axis=1).mean()
    d1 = np.linalg.norm(eng.x[ca] - both.xyz[ca], axis=1).mean()
    assert d0 > 0.8 and d1 < 0.3, (d0, d1)


def test_build_tools_read_the_map_past_the_first_box(pair):
    """modelbuild._density at points past the level's box (Build here at a clicked point of far density): the map's
    values, not the border's; another map as the target keeps its own z-scoring."""
    a, b, both, v, o = pair
    eng = _engine(a, v, o)
    ref = mr.MapLevel(v, APIX, o, RES, torch.as_tensor(both.xyz, dtype=torch.float32), torch.device("cpu"),
                      stats=(eng.level.bg, eng.level.sd))
    want = ref.rho(torch.as_tensor(b.xyz, dtype=torch.float32)).numpy()
    eng.set_target(v * 2.0, key="x2", label="twice the map")
    assert eng.level is not eng.level_job
    st, st_job = (eng.level.bg, eng.level.sd), (eng.level_job.bg, eng.level_job.sd)
    lv0 = eng.level
    near = np.asarray(a.xyz, np.float64)[:50] + 3.0
    mb._density(eng, near)
    assert eng.level is lv0                                           # points inside: nothing built
    got = mb._density(eng, b.xyz)
    assert eng.level is not lv0 and (eng.level.bg, eng.level.sd) == st and (eng.level_job.bg, eng.level_job.sd) == st_job
    assert eng.level is not eng.level_job
    job = eng.level_job.rho(torch.as_tensor(b.xyz, dtype=torch.float32)).numpy()
    assert np.abs(job - want).max() < 0.15 * want.std(), np.abs(job - want).max()
    assert np.corrcoef(got, want)[0, 1] > 0.999 and got.std() > 0.5 * want.std()


def test_level_that_cannot_be_built_never_fails_the_edit(pair, monkeypatch):
    """No memory for the larger box (a distant copy on a shared GPU): the build is applied with its history entry and
    can be undone, the level before stays, the log says so, and the same box is not tried at every call (again after
    LEVEL_RETRY_S)."""
    a, b, both, v, o = pair
    lines = []
    eng = _engine(a, v, o, log=lambda *t, **k: lines.append(" ".join(map(str, t))))
    first, n0, tries = eng.level, eng.T.n, []

    def no_memory(*args, **kw):
        tries.append(1)
        raise RuntimeError("out of memory")
    monkeypatch.setattr(mr, "MapLevel", no_memory)
    eng.apply_build(n0, 0, b, "symmetry copy", accept=True)
    assert eng.T.n == 2 * n0 and len(eng.history) == 1 and eng.level is first and len(tries) == 1
    assert any("could not be built again" in t for t in lines)
    eng.cover()
    assert len(tries) == 1                                            # (the same box: not tried again)
    eng.undo()
    assert eng.T.n == n0 and eng.level is first
    monkeypatch.undo()
    monkeypatch.setattr(mz, "LEVEL_RETRY_S", 0.0)
    eng.redo()                                                        # memory again: the level follows the model
    assert eng.T.n == 2 * n0 and eng.level is not first and not eng.level.short_of(*mz._bounds(eng.x), mz.LEVEL_EDGE_A)


def test_accepted_move_and_tool_start_are_covered(pair):
    """Coordinates accepted without a topology change (a residue moved 40 A, then best rotamer / rebuild read the
    level there) and a tool's start coordinates (a swing's placement before its flexible fit) build the level again."""
    from celeris import modelflex
    a, b, both, v, o = pair
    eng = _engine(a, v, o)
    first = eng.level
    res = np.array([20])
    at = np.flatnonzero(eng.T.atom_res == 20)
    eng.pending = None
    p = dict(kind="coords", atoms=at, before=eng.x[at].copy(), after=eng.x[at] + np.array([40.0, 0.0, 0.0]), what="move")
    eng._apply(p, "after")
    lv = eng.level
    assert lv is not first and not lv.short_of(*mz._bounds(eng.x), mz.LEVEL_EDGE_A)
    eng._apply(p, "before")
    assert eng.level is lv                                            # moved back: nothing built, the box stays
    # a flexible fit started from a placement 45 A further along x
    eng2 = _engine(a, v, o)
    z = eng2.zone_of(res)
    xs = eng2.x.copy()
    xs[at] += np.array([45.0, 0.0, 0.0])
    f0 = eng2.level
    modelflex.start(eng2, z, x_start=xs, rigid=False)
    try:
        assert eng2.live.level is not f0 and not eng2.live.level.short_of(*mz._bounds(xs[at]), mz.LEVEL_POINT_A)
    finally:
        eng2.live_reject()


def test_points_read_in_turn_at_two_places_build_the_level_once_each(pair):
    a, b, both, v, o = pair
    lines = []
    eng = _engine(a, v, o, log=lambda *t, **k: lines.append(" ".join(map(str, t))))
    c = np.asarray(a.xyz, np.float64).mean(0)
    far_x, far_y = c + np.array([45.0, 0.0, 0.0]), c + np.array([0.0, -28.0, 0.0])
    assert eng.level.short_of(far_x, far_x, mz.LEVEL_POINT_A) and eng.level.short_of(far_y, far_y, mz.LEVEL_POINT_A)
    for _ in range(3):
        mb._density(eng, far_x[None])
        mb._density(eng, far_y[None])
    assert sum("built again" in t for t in lines) == 2


def test_failed_builds_are_remembered_by_voxel_box_and_target(pair, monkeypatch):
    """Bounds a fraction of a voxel apart are one failed box (one try, not one per read); a failure with another map as
    the target does not hold back the job's map; only running out of memory is kept from the edit."""
    a, b, both, v, o = pair
    eng = _engine(a, v, o)
    c = np.asarray(a.xyz, np.float64).mean(0)
    tries = []

    def no_memory(*args, **kw):
        tries.append(1)
        raise RuntimeError("CUDA out of memory")
    real = mr.MapLevel
    eng.set_target(v * 2.0, key="x2", label="twice the map")
    monkeypatch.setattr(mr, "MapLevel", no_memory)
    for dx in (45.10, 45.14, 45.10, 45.12):                           # (0.9 A voxels: the same crop)
        assert not eng.cover((c + np.array([dx, 0.0, 0.0]))[None], mz.LEVEL_POINT_A)
    assert len(tries) == 1
    assert not eng.cover((c + np.array([0.0, -30.0, 0.0]))[None], mz.LEVEL_POINT_A) and len(tries) == 2   # another box
    monkeypatch.setattr(mr, "MapLevel", real)
    eng.set_target(None)                                              # the job's map: the x2 failure is not its own
    assert eng.cover((c + np.array([45.10, 0.0, 0.0]))[None], mz.LEVEL_POINT_A)

    def broken(*args, **kw):
        raise TypeError("not a memory error")
    monkeypatch.setattr(mr, "MapLevel", broken)
    with pytest.raises(TypeError):
        eng.cover((c + np.array([0.0, 0.0, 45.0]))[None], mz.LEVEL_POINT_A)


def test_level_size_is_asked_first_and_the_union_is_capped(pair, monkeypatch):
    a, b, both, v, o = pair
    lines, made = [], []
    eng = _engine(a, v, o, log=lambda *t, **k: lines.append(" ".join(map(str, t))))
    c = np.asarray(a.xyz, np.float64).mean(0)
    far_x, far_y = c + np.array([45.0, 0.0, 0.0]), c + np.array([0.0, -28.0, 0.0])
    first, real = eng.level, mr.MapLevel
    monkeypatch.setattr(mr, "MapLevel", lambda *q, **k: (made.append(1), real(*q, **k))[1])
    monkeypatch.setattr(eng, "_level_room", lambda: 1000.0)           # no room: said before anything is allocated
    assert not eng.cover(far_x[None], mz.LEVEL_POINT_A) and eng.level is first and not made
    assert any("could not be built again" in t for t in lines)
    monkeypatch.setattr(eng, "_level_room", lambda: float("inf"))
    monkeypatch.setattr(mz, "LEVEL_RETRY_S", 0.0)
    assert eng.cover(far_x[None], mz.LEVEL_POINT_A) and not eng.level.short_of(far_x, far_x, mz.LEVEL_POINT_A)
    # the union with what was covered before would be past the largest box: the model's own box and the point asked
    n_x = int(round((eng.level.hi_a[0] - eng.level.lo_a[0]) / APIX))
    monkeypatch.setattr(mr, "LEVEL_MAX_BOX", int(mz._level_out((0, 0, 0, n_x, 1, 1), APIX)[0]) - 8)
    assert eng.cover(far_y[None], mz.LEVEL_POINT_A)
    assert not eng.level.short_of(far_y, far_y, mz.LEVEL_POINT_A) and eng.level.short_of(far_x, far_x, mz.LEVEL_POINT_A)
    assert not eng.level.short_of(*mz._bounds(eng.x), mz.LEVEL_EDGE_A)


def test_model_past_the_map_edge_and_the_host_size_check(pair, monkeypatch):
    """The whole model moved past the map's edge while the union is past the largest box: the level is cut at the
    map's edge, no error. On the CPU the size asked first counts the resampled grid (MapLevel sizes it from the free
    memory only on a GPU)."""
    a, b, both, v, o = pair
    eng = _engine(a, v, o)
    first = eng.level
    x0 = eng.x.copy()
    monkeypatch.setattr(mr, "LEVEL_MAX_BOX", 16)                      # (every union is past it: the model's own box)
    eng.x = x0 + np.array([1000.0, 0.0, 0.0])
    eng.cover()                                                       # (it raised: an empty box of the map)
    assert eng.level is not first and not eng.level.cut_hi[0]
    assert np.isfinite(eng.level.rho(torch.as_tensor(eng.x[:5], dtype=torch.float32)).numpy()).all()
    monkeypatch.undo()
    # room for the crop and its transform, not for the 0.65 A grid made from it
    eng = _engine(a, v, o)
    lines, made, real = [], [], mr.MapLevel
    eng.log = lambda *t, **k: lines.append(" ".join(map(str, t)))
    far = np.asarray(a.xyz, np.float64).mean(0) + np.array([45.0, 0.0, 0.0])
    lo, hi = np.minimum(mz._bounds(eng.x)[0], far), np.maximum(mz._bounds(eng.x)[1], far)
    crop = eng._level_crop(lo, hi)
    small, full = mz._level_bytes(crop, APIX, first_only=True), mz._level_bytes(crop, APIX)
    assert full > 2 * small
    monkeypatch.setattr(mr, "MapLevel", lambda *q, **k: (made.append(1), real(*q, **k))[1])
    monkeypatch.setattr(eng, "_level_room", lambda: 0.5 * (small + full))
    assert not eng.cover(far[None], mz.LEVEL_POINT_A) and not made and any("could not be built again" in t for t in lines)


def test_failures_of_every_backend_and_the_time_of_the_failure(pair, monkeypatch):
    from types import SimpleNamespace
    from celeris import gpu
    assert gpu.is_oom(RuntimeError("Native API failed. Native API returns: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)"))
    assert gpu.is_oom(RuntimeError("HIP out of memory. Tried to allocate 2.00 GiB"))
    assert not gpu.is_oom(RuntimeError("shape mismatch")) and not gpu.is_oom(TypeError("out of memory"))
    a, b, both, v, o = pair
    eng = _engine(a, v, o)
    first, tries, clock = eng.level, [], [100.0]
    far = np.asarray(a.xyz, np.float64).mean(0) + np.array([45.0, 0.0, 0.0])

    def slow_failure(*args, **kw):                                    # 35 s into the build: longer than the wait
        tries.append(1)
        clock[0] += 35.0
        raise RuntimeError("Native API returns: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)")
    monkeypatch.setattr(mz, "time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=lambda: clock[0]))
    monkeypatch.setattr(mr, "MapLevel", slow_failure)
    assert not eng.cover(far[None], mz.LEVEL_POINT_A) and eng.level is first and len(tries) == 1
    assert not eng.cover(far[None], mz.LEVEL_POINT_A) and len(tries) == 1          # (not tried again at once)
    clock[0] += mz.LEVEL_RETRY_S + 1.0
    eng.cover(far[None], mz.LEVEL_POINT_A)
    assert len(tries) == 2

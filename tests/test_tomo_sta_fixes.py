# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram averaging fixes from a real-data run (CPU-capable):

- local motion's absorbed origin moves respect max_offset_a (the search's origin limit): the rigid part of the
  per-image shifts goes into the origin up to the limit and the rest is rejected, so neither the origins nor the
  per-image shifts carry a particle past it;
- TomoExtract from a refinement with drop_frac cuts the left-out particles again (include_dropped), and the counts are
  in the summaries so drops do not compound unseen;
- TomoClass3D's local pose search keeps the classes and corrects small pose errors;
- TomoPolish frame_motion finds the movies behind tilt images imported from a RELION star;
- TomoCtfRefine refuses dose_bfactor (its fit would use the other half map).
"""

import types

import numpy as np
import torch

from celeris import tomo_refine as tf
from celeris import tomo_refine_run
from celeris.tomo_io import tilt_matrices


def _fake_set(n=6, seed=0):
    rng = np.random.default_rng(seed)
    tilts = np.arange(-60, 61, 6.0)
    A = torch.as_tensor(tilt_matrices(np.zeros(len(tilts)), tilts, np.full(len(tilts), 85.0)), dtype=torch.float32)
    T = len(tilts)
    q = torch.as_tensor(rng.normal(size=(n, 3, 3)), dtype=torch.float32)
    Ms = torch.linalg.qr(q)[0]
    Ms = Ms * torch.sign(torch.linalg.det(Ms))[:, None, None]
    S = types.SimpleNamespace(n=n, m=n * T)
    S.pid = torch.arange(n).repeat_interleave(T)
    S.At = A.repeat(n, 1, 1)
    S.Ms = Ms
    S.off = torch.as_tensor(rng.normal(0, 2, (n, 3)), dtype=torch.float32)
    return S


def _rigid_shifts(S, u):
    B = (S.At @ S.Ms[S.pid])[:, :2]
    return (B @ u[S.pid][:, :, None])[:, :, 0]


def test_absorb_without_a_limit_moves_the_whole_rigid_part():
    S = _fake_set()
    u = torch.tensor([[30.0, -5, 2], [0, 0, 1], [-40, 10, 0], [3, 3, 3], [0, 50, 0], [1, 0, 0]])
    off = S.off.clone()
    wiggle = torch.randn(S.m, 2) * 0.01
    S.ishift = _rigid_shifts(S, u) + wiggle
    moved = tf.absorb_local_shifts(S)
    assert torch.allclose(S.off, off - u, atol=0.05)
    assert torch.allclose(moved, u.norm(dim=1), atol=0.05)
    assert float(S.ishift.abs().max()) < 0.05


def test_absorb_with_a_limit_keeps_origins_inside_and_rejects_the_rest():
    S = _fake_set()
    off0 = S.off.clone()
    u = torch.tensor([[30.0, -5, 2], [0, 0, 1], [-40, 10, 0], [3, 3, 3], [0, 50, 0], [1, 0, 0]])
    S.ishift = _rigid_shifts(S, u)
    tf.absorb_local_shifts(S, off0=off0, max_offset_a=8.0)
    d = (S.off - off0).norm(dim=1)
    assert float(d.max()) <= 8.0 + 1e-4, d
    small = u.norm(dim=1) < 8.0
    assert torch.allclose(S.off[small], (off0 - u)[small], atol=1e-3)      # inside the limit: moved as without it
    big = ~small                                                             # beyond: as far as the limit, same way
    dirn = -(u[big] / u[big].norm(dim=1, keepdim=True))
    assert torch.allclose((S.off - off0)[big], 8.0 * dirn, atol=1e-3)
    # the rigid part is gone from the per-image shifts either way: the shifts cannot carry a particle past the limit
    assert float(S.ishift.abs().max()) < 1e-3
    # repeated: an origin already at the limit stays there
    S.ishift = _rigid_shifts(S, u)
    tf.absorb_local_shifts(S, off0=off0, max_offset_a=8.0)
    assert float((S.off - off0).norm(dim=1).max()) <= 8.0 + 1e-4


def test_limit_origins_projects_onto_the_ball():
    off0 = torch.zeros(3, 3)
    o = torch.tensor([[3.0, 4, 0], [0, 0, 20], [1, 1, 1]])
    out = tf.limit_origins(o, off0, 5.0)
    assert torch.allclose(out[0], o[0]) and torch.allclose(out[2], o[2])
    assert torch.allclose(out[1], torch.tensor([0.0, 0, 5]))
    assert torch.equal(tf.limit_origins(o, off0, 0.0), o)


def _origin_run(tmp_path, monkeypatch, old: bool):
    """A refinement from positions 7 Å off with three tilts' alignment shifts off by ~10 Å, local motion on and a
    10 Å origin limit; old = the earlier behaviour (no absorption under a limit)."""
    import mrcfile
    from celeris import tomojobs
    from test_tomo_refine import TILTS, _lp, map_cc, project_with_stacks, simulate
    if old:
        for m in (tf, tomo_refine_run):                                 # (refine reads its module's binding)
            monkeypatch.setattr(m, "absorb_local_shifts", lambda S, off0=None, max_offset_a=0.0:
                                (setattr(S, "absorb_limited", 0), torch.zeros(S.n))[1])
    rng = np.random.default_rng(5)
    serr = np.zeros((len(TILTS), 2))
    serr[[5, 14, 24]] = [[9.0, -6.0], [-7.0, 8.0], [10.0, 4.0]]
    star, X, sub, part, vmap = simulate(tmp_path, seed=1, noise=1.0, shift_err=serr)
    n = len(X)
    dX = rng.normal(0, 1, (n, 3))
    dX *= 7.0 / np.linalg.norm(dX, axis=1, keepdims=True)
    P, reg, j3 = project_with_stacks(tmp_path, X + dX, sub, part, (np.arange(n) % 2 + 1))
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(_lp(vmap, 30.0).astype(np.float32))
        m.voxel_size = 6.0
    j4 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(
        sym="C1", n_iter=6, res_start_a=25.0, reference_map=ref, diameter_a=150.0, sharpen=False, mask="none",
        max_offset_a=10.0, local_radius_a=2000.0))
    s4 = reg["TomoRefine3D"].run(P, j4)
    q = tf.read_poses(P, j4.id)
    o = np.c_[q["origin_x_a"], q["origin_y_a"], q["origin_z_a"]]
    with mrcfile.open(P.job(j4.id).find("map_nomask.mrc")) as m:
        cc = map_cc(np.array(m.data), vmap, 13.0, 30.0)
    return np.linalg.norm(o, axis=1), cc, s4


def test_local_motion_keeps_origins_within_the_limit(tmp_path, monkeypatch):
    d_new, cc_new, s_new = _origin_run(tmp_path / "new", monkeypatch, old=False)
    assert d_new.max() <= 10.0 + 1e-3, d_new                     # origins from the extraction's (0): within the limit
    monkeypatch.undo()
    d_old, cc_old, s_old = _origin_run(tmp_path / "old", monkeypatch, old=True)
    print("origin max new / old", d_new.max(), d_old.max(), "map cc", cc_new, cc_old,
          "res", s_new["resolution_sphere_a"], s_old["resolution_sphere_a"])
    assert cc_new >= cc_old - 0.01, (cc_new, cc_old)


def test_extract_from_a_refinement_takes_its_dropped_particles_back(tmp_path):
    """TomoExtract of a TomoRefine3D that left its worst fits out (drop_frac): by default every particle of the
    refinement is cut again (the left-out ones at their last poses - the refinement searched them every iteration),
    so a refinement of the re-cut chooses its drop afresh instead of compounding it; include_dropped off, or a job
    made before the setting (settings version 2), cuts only the used ones. The refinements' summaries say how many
    they left out of how many, and a refinement of a re-cut that lost them says so."""
    from celeris import tomojobs
    from celeris.tomo_extract import TomoParticles
    from test_tomo_refine import project_with_stacks, simulate
    star, X, sub, part, vmap = simulate(tmp_path, seed=1, noise=1.0)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    common = dict(sym="C1", n_iter=2, res_start_a=20.0, step_start_deg=1.0, diameter_a=150.0, sharpen=False,
                  mask="none")
    jr = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, jr)
    j4 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=jr.id, reference=jr.id), dict(common, drop_frac=0.25))
    s4 = reg["TomoRefine3D"].run(P, j4)
    n_low = s4["low_fit_removed"]
    assert n_low >= 0.2 * n and s4["low_fit_of"] == n, s4
    q = tf.read_poses(P, j4.id)
    assert int(np.asarray(q["low_fit"]).sum()) == n_low
    ex = dict(bin=1.0, box=48, crop=28, max_dose=0.0, layout="series", dtype="float32")
    j5 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id), dict(ex))
    s5 = reg["TomoExtract"].run(P, j5)
    assert TomoParticles.load(P, j5.id).n == n and s5["low_fit_included"] == n_low, s5
    # the extraction's own run log holds its lines; the refinement's (the picks job) got none of them
    with open(P.job(j5.id).log_path, encoding="utf-8") as f:
        assert "[tomo extract]" in f.read()
    with open(P.job(j4.id).log_path, encoding="utf-8") as f:
        assert "[tomo extract]" not in f.read()
    j6 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id), dict(ex, include_dropped=False))
    s6 = reg["TomoExtract"].run(P, j6)
    assert TomoParticles.load(P, j6.id).n == n - n_low and s6["low_fit_left_out"] == n_low, s6
    # a refinement made before the poses' low_fit column: told apart from its duplicates by its duplicate rule
    from celeris.tomo_extract import dropped_picks
    from celeris.tomo_pick import load_picks
    z = P.table(P.job(j4.id), "poses").read()
    mv = np.asarray(z.pop("movie"), np.int32)
    z.pop("low_fit")
    P.table(P.job(j4.id), "poses").write(z, mv)
    back, n_in, n_out = dropped_picks(P, P.job(j4.id), load_picks(P, P.job(j4.id)), True)
    assert n_in == n_low and sum(len(c["uid"]) for c in back.values()) == n
    # a job made before the setting keeps its behaviour
    j7 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id), dict(ex))
    assert P.job(j7.id).params["include_dropped"] is True
    from celeris.jobspec import settings_of
    from celeris.tomo_extract import TomoExtractSettings
    assert settings_of(P.job(j7.id), TomoExtractSettings).include_dropped is True
    old = P.job(j7.id)
    old.params.pop("include_dropped", None)
    old.params["settings_version"] = 2
    assert settings_of(old, TomoExtractSettings).include_dropped is False
    # a refinement of the re-cut that lost them, with drop_frac again: its summary warns of the compounding
    j8 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j6.id, reference=j4.id), dict(common, drop_frac=0.25))
    s8 = reg["TomoRefine3D"].run(P, j8)
    assert s8["low_fit_of"] == n - n_low
    assert s8["low_fit_earlier"] == n_low and any("drop_frac" in w and "compound" in w for w in s8["warnings"]), s8


def test_extract_run_function_is_the_logged_one():
    """@logged / @series_live_cleared wrap TomoExtract's run function (run log, progress, scratch scope, the LiveSeries
    file on a raise), not the helper that reads a refinement's dropped particles (they would act on the picks job)."""
    from celeris import tomo_extract as te
    assert hasattr(te.run_tomo_extract, "__wrapped__")
    assert not hasattr(te.dropped_picks, "__wrapped__")


def test_low_fit_leaves_out_duplicates_also_among_the_dropped():
    """The particles a refinement left out by drop_frac and would hand back to a TomoExtract (poses/ low_fit) exclude
    duplicate losers: of two dropped copies of one particle only the better-fitting one, and a dropped copy of a
    better used particle not at all."""
    X = np.array([[0, 0, 0], [5, 0, 0], [200, 0, 0], [203, 0, 0], [400, 0, 0], [800, 0, 0]], float)
    ts = np.zeros(len(X), int)
    fit = np.array([1.0, 0.5, 0.2, 0.3, 0.9, 0.1])
    used = np.array([True, False, False, False, True, False])      # 1: a copy of used 0; 2 / 3 one dropped pair
    used2, low = tf.left_out_rows(X, ts, fit, used, 20.0)
    assert low.tolist() == [False, False, False, True, False, True], low
    assert used2.tolist() == [True, False, False, False, True, False]
    used3, low3 = tf.left_out_rows(X, ts, fit, used, 0.0)            # no duplicate rule: every dropped one
    assert low3.tolist() == (~used).tolist() and used3.tolist() == used.tolist()


def test_class3d_local_search_uses_each_half_sets_own_references(tmp_path, monkeypatch):
    """TomoClass3D's local search moves poses that go into the class half maps: each half set's particles are searched
    against class references made from that half set's particles only (no half-set leak)."""
    from celeris import tomo_class3d as tc
    from celeris import tomojobs
    from test_tomo_refine import project_with_stacks, simulate
    star, X, sub, part, _ = simulate(tmp_path, seed=5, noise=1.0, spacing=24, size=200)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    S = tf.TomoSet.load(P, j4.id, dev="cpu")
    made = {}                                                       # id(volume) -> particle range inserted
    ins, best = tc._insert_classes, tc._local_best

    def spy_insert(S_, vols, g, b, kmax, dev, sym_ops=None, p0=0, p1=None, poses=None):
        for v in vols:
            made[id(v)] = (p0, S_.n if p1 is None else p1)
        return ins(S_, vols, g, b, kmax, dev, sym_ops, p0, p1, poses)
    calls = []

    def spy_best(S_, ref, pose, p0, p1, *a):
        calls.append((made[id(ref)], p0, p1))
        return best(S_, ref, pose, p0, p1, *a)
    monkeypatch.setattr(tc, "_insert_classes", spy_insert)
    monkeypatch.setattr(tc, "_local_best", spy_best)
    tc.classify(S, 2, 4, 15.0, "C1", 150.0, None, 0, torch.device("cpu"), log=lambda *a_: None, local_step_deg=2.0)
    assert calls
    for (r0, r1), p0, p1 in calls:
        h = set(S.half[p0:p1].tolist())
        assert len(h) == 1, (p0, p1)
        a0, a1 = S.half_range(h.pop())
        assert a0 <= r0 and r1 <= a1, ((r0, r1), (a0, a1))


def test_class3d_local_search_needs_iterations_after_its_start():
    """local_step_deg with n_iter <= LOCAL_FROM would never search: refused when the job is made."""
    import pytest
    from celeris import tomo_class3d as tc
    with pytest.raises(ValueError, match="local_step_deg"):
        tc.check_local(tc.TomoClass3DSettings(local_step_deg=2.0, n_iter=tc.LOCAL_FROM))
    tc.check_local(tc.TomoClass3DSettings(local_step_deg=2.0, n_iter=tc.LOCAL_FROM + 1))
    tc.check_local(tc.TomoClass3DSettings(local_step_deg=0.0, n_iter=1))


def test_class3d_local_search_keeps_the_classes_and_corrects_poses(tmp_path):
    """TomoClass3D with local_step_deg on two states (half the particles carry an extra domain) whose poses are off
    by 4 deg and 4 Å: the classes come back as at fixed poses (> 90 % right) and the poses move toward the truth;
    without the local search they stay where they were."""
    from celeris import tomo_class3d as tc
    from celeris import tomo_pick as tk
    from celeris import tomojobs
    from test_tomo_refine import BOX, angle_deg, particle, project_with_stacks, simulate, small_rotations
    a = particle()
    z, y, x = np.mgrid[:BOX, :BOX, :BOX].astype(np.float32) - BOX // 2
    b_ = a + 1.5 * np.exp(-0.5 * ((x - 8) ** 2 + (y - 2) ** 2 + (z + 3) ** 2) / 2.0 ** 2)
    star, X, sub, part, _ = simulate(tmp_path, seed=5, noise=1.0, spacing=20, size=256, maps=[a, b_])
    which = simulate.which.copy()
    n = len(X)
    rng = np.random.default_rng(3)
    Mp_true = tk.matrices(part)
    Mp_start = small_rotations(n, 4.0, rng) @ Mp_true
    dX = rng.normal(0, 1, (n, 3))
    dX *= 4.0 / np.linalg.norm(dX, axis=1, keepdims=True)
    P, reg, j3 = project_with_stacks(tmp_path, X + dX, sub, tk.euler(Mp_start), (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    S = tf.TomoSet.load(P, j4.id, dev="cpu")
    row = np.asarray(S.tp.particles["number"])[S.index] - 1         # the star's particle of each of S's
    err0 = angle_deg(S.Mp.double().numpy(), Mp_true[row])
    Ms = tk.matrices(sub)[row]
    perr0 = np.linalg.norm((X + dX)[row] - np.einsum("nij,nj->ni", Ms, S.off.double().numpy()) - X[row], axis=1)
    quiet = lambda *a_: None                                       # noqa: E731
    acc = {}
    for step in (0.0, 2.0):
        r = tc.classify(S, 2, 12, 15.0, "C1", 150.0, None, 0, torch.device("cpu"), log=quiet, local_step_deg=step,
                        local_offset_a=8.0)
        t = which[row]
        acc[step] = max(np.mean(r["cls"] == t), np.mean(r["cls"] != t))
        if step:
            err = angle_deg(r["Mp"].double().numpy(), Mp_true[row])
            perr = np.linalg.norm((X + dX)[row] - np.einsum("nij,nj->ni", Ms, r["off"].double().numpy()) - X[row], axis=1)
            print("angle error median", np.median(err0), "->", np.median(err), "position", np.median(perr0), "->",
                  np.median(perr), "accuracy", acc)
            assert np.median(err) < 0.6 * np.median(err0), (np.median(err0), np.median(err))
            assert np.median(perr) < np.median(perr0), (np.median(perr0), np.median(perr))
            assert float((r["off"] - S.off).norm(dim=1).max()) <= 8.0 + 1e-3
        else:
            assert "Mp" not in r
    assert acc[2.0] > 0.9 and acc[2.0] >= acc[0.0] - 0.03, acc
    # the job: poses written at each particle's class's pose, the move in its summary
    j5 = tomojobs.new_job(P, "TomoClass3D", dict(stacks=j4.id), dict(n_classes=2, n_iter=8, res_a=15.0,
                                                                       diameter_a=150.0, mask="none",
                                                                       check_halves=False, local_step_deg=2.0))
    s5 = reg["TomoClass3D"].run(P, j5)
    assert s5["local_search"]["moved_median_deg"] > 0.5, s5["local_search"]
    q5, q4 = tf.read_poses(P, j5.id), tf.read_poses(P, j4.id)
    o4 = np.argsort(q4["uid"])[np.searchsorted(np.sort(q4["uid"]), q5["uid"])]
    d = angle_deg(tk.matrices(np.c_[q5["rot"], q5["tilt"], q5["psi"]]),
                  tk.matrices(np.c_[q4["rot"], q4["tilt"], q4["psi"]][o4]))
    assert abs(np.median(d) - s5["local_search"]["moved_median_deg"]) < 0.05, (np.median(d), s5["local_search"])


def test_frame_motion_finds_the_movies_behind_imported_tilt_images(tmp_path):
    """Tilt images made by a TomoMotionCtf job of the project and imported again through a RELION star (no movies in
    the star, no TomoMotionCtf up the inputs): TomoPolish frame_motion finds that job by the tilt-image files and each
    tilt's movie (by file, else by nominal tilt angle); motion_job names the job, and a job of another type is refused."""
    import copy
    import os

    import pytest
    import test_tomo_refine as tr
    from celeris import tomo_frames, tomojobs
    from celeris.project import Project
    from celeris.star import read_star, write_star
    from celeris.tomo_io import TiltSeriesSet, write_relion_tilt_series
    star, *_ = tr.simulate(tmp_path, seed=3, noise=1.0, size=128)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    reg["TomoImport"].run(P, j1)
    ts = TiltSeriesSet.load(P, j1.id)
    mics = ts.series[0]["files"]["micrograph"]
    movies = []
    for k in range(len(mics)):                       # (stand-in movies: only their names are matched here)
        q = tmp_path / "frames" / f"movie_{k:03d}.mrc"
        q.parent.mkdir(exist_ok=True)
        q.write_bytes(b"")
        movies.append(str(q))
    ts.series[0]["files"]["movie"] = movies
    mc = P.new_job("TomoMotionCtf", dict(tilts=j1.id, movies_read=True), [P.job(j1.id)], "mc")
    ts.save(P.job(mc.id))
    P.set_status(P.job(mc.id), "finished", {})
    folder = str(tmp_path / "relion_out")
    g = write_relion_tilt_series(P, ts, folder)
    for f in os.listdir(os.path.join(folder, "tilt_series")):  # a star without the movies
        p = os.path.join(folder, "tilt_series", f)
        d = read_star(p)
        write_star(p, {k: v.drop(columns=["rlnMicrographMovieName"], errors="ignore") for k, v in d.items()})
    j6 = tomojobs.new_job(P, "TomoImport", {}, dict(star=g))
    reg["TomoImport"].run(P, j6)
    src = TiltSeriesSet.load(P, j6.id)
    assert not any(src.tilt_files(P, 0, "movie"))
    assert tomo_frames.motion_source(P, j6.id) is None              # (before: frame motion skipped "no movies")
    found = tomo_frames.motion_source(P, j6.id, ts_set=src)
    assert found is not None and found.id == mc.id
    want = {os.path.realpath(m): k for k, m in enumerate(mics)}
    got = tomo_frames.movie_files(P, found, src)
    rows = src.rows(0)
    assert len(got) == len(rows)
    for r, f in zip(rows, src.tilt_files(P, 0, "micrograph")):
        assert got[(0, int(r))] == movies[want[os.path.realpath(f)]]
    moved = copy.deepcopy(src)                       # images elsewhere (copied): matched by nominal tilt angle
    moved.series[0]["files"]["micrograph"] = ["/elsewhere/x_%d.mrc" % i for i in range(len(rows))]
    got2 = tomo_frames.movie_files(P, found, moved)
    assert got2 == got
    # never by acquisition order alone: nominal angles that match none (here all 1 deg off) leave the tilts unmatched
    off = copy.deepcopy(moved)
    off.tilts["tilt_deg"] = np.asarray(off.tilts["tilt_deg"], float) + 1.0
    assert tomo_frames.movie_files(P, found, off) == {}
    # an angle match whose dose or frame count disagrees is not the same exposure
    bad = copy.deepcopy(moved)
    pre = np.asarray(bad.tilts["pre_exposure"], float).copy()
    k0 = int(np.flatnonzero(bad.tilts["ts"] == 0)[3]) if "ts" in bad.tilts else 3
    pre[k0] += 25.0
    bad.tilts["pre_exposure"] = pre
    fr = np.asarray(bad.tilts["frames"]).copy()
    k1 = int(np.flatnonzero(bad.tilts["ts"] == 0)[5]) if "ts" in bad.tilts else 5
    fr[k1] = fr[k1] + 3
    bad.tilts["frames"] = fr
    got3 = tomo_frames.movie_files(P, found, bad)
    rows_b = np.asarray(bad.tilts["row"] if "row" in bad.tilts else np.arange(len(pre)))
    assert len(got3) == len(rows) - 2 and (0, int(rows_b[k0])) not in got3 and (0, int(rows_b[k1])) not in got3
    assert tomo_frames.motion_source(P, j6.id, given=mc.id).id == mc.id
    with pytest.raises(ValueError):
        tomo_frames.motion_source(P, j6.id, given=j1.id)


def test_dose_bfactor_is_refused():
    """TomoCtfRefine's per-tilt dose B-factors were fitted against the other half map (the own half map holds the
    image's own noise): a weight of the data fitted across the halves, which the half-isolation rule forbids. The
    setting is refused by the settings check (forms, API, MCP), by the job's make and by its run (a job whose stored
    settings ask for it), and the form leaves it out."""
    import pytest
    from celeris import jobspec, tomo_ctfrefine as tcr
    S = tcr.TomoCtfRefineSettings
    sch = {f["name"]: f for f in jobspec.schema(S)}
    for k, v in (("dose_bfactor", True), ("dose_bfactor_model", "ssnr"), ("dose_groups", 4)):
        assert sch[k].get("unsupported"), k
        with pytest.raises(ValueError, match=k):
            jobspec.coerce(S, {k: v})
    assert jobspec.coerce(S, {"dose_bfactor": False}) == {"dose_bfactor": False}
    with pytest.raises(ValueError, match="other half map"):
        tcr.tomo_ctfrefine_job(None, "j1", None, S(dose_bfactor=True))
    job = types.SimpleNamespace(params=dict(stacks="j1", dose_bfactor=True, settings_version=S.VERSION))
    project = types.SimpleNamespace(job=lambda j: job)
    with pytest.raises(ValueError, match="dose_bfactor off"):
        tcr.run_tomo_ctfrefine.__wrapped__(project, job, log=lambda *a: None)     # (the run itself, not its log)


def _smooth_volume(b, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(0, 1, (b, b, b)).astype(np.float32)
    f = np.fft.rfftn(v)
    kz, ky = np.fft.fftfreq(b)[:, None, None], np.fft.fftfreq(b)[None, :, None]
    kx = np.fft.rfftfreq(b)[None, None, :]
    v = np.fft.irfftn(f * np.exp(-((kz ** 2 + ky ** 2 + kx ** 2) * 60.0)), s=(b,) * 3).astype(np.float32)
    z, y, x = np.mgrid[:b, :b, :b] - b // 2
    return v * np.exp(-0.5 * (x ** 2 + y ** 2 + z ** 2) / (b / 6) ** 2).astype(np.float32)


def test_half_offset_finds_a_shift_between_the_half_maps():
    """TomoCtfRefine's other-half references (dose_bfactor) assume registered halves: half_offset_a measures the
    translation of half 2 against half 1 (Å, x y z of the map frame) to sub-pixel precision."""
    b, apix = 40, 3.0
    v = _smooth_volume(b)
    d = np.array([2.0, -1.0, 1.0])                                   # px: x, y, z
    v2 = np.roll(v, (int(d[2]), int(d[1]), int(d[0])), axis=(0, 1, 2))
    mask = np.ones_like(v)
    got = tf.half_offset_a(torch.as_tensor(v), torch.as_tensor(v2), torch.as_tensor(mask), apix)
    assert np.allclose(got, d * apix, atol=0.15 * apix), got
    assert np.allclose(tf.half_offset_a(torch.as_tensor(v), torch.as_tensor(v), torch.as_tensor(mask), apix), 0,
                       atol=0.05)


def test_other_half_projection_registered_onto_the_own_half():
    """A projection of the other half map moved by d (map frame, Å), shifted by register_other(.., -d), equals the
    projection of the unmoved map at any orientation (the sign and frame of the correction)."""
    from celeris import abinitio as ab
    from celeris.engine import TWO_PI, freqs
    from celeris.tomo_ctfrefine import register_other
    b, apix = 40, 3.0
    v = _smooth_volume(b, 1)
    d = np.array([2.0, -1.0, 1.0])
    v2 = np.roll(v, (int(d[2]), int(d[1]), int(d[0])), axis=(0, 1, 2))
    V1, V2 = (ab.Volume(b, "cpu", pad=2, grid_correct=True) for _ in range(2))
    V1.set_real(torch.as_tensor(v))
    V2.set_real(torch.as_tensor(v2))
    fy, fx = freqs(b, "cpu")
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= b / 4)
    fxb = fx[None, :].expand(b, b // 2 + 1)[band]
    fyb = fy[:, None].expand(b, b // 2 + 1)[band]
    C = torch.as_tensor(tilt_matrices(np.array([10.0, -40.0]), np.array([35.0, 60.0]), np.array([80.0, 5.0])),
                        dtype=torch.float32)
    P1, P2 = V1.project(C, band), V2.project(C, band)
    R = register_other(P2, C, torch.as_tensor(-d * apix, dtype=torch.float32), fxb, fyb, TWO_PI / (b * apix))
    e0 = float((P2 - P1).abs().pow(2).sum() / P1.abs().pow(2).sum())
    e1 = float((R - P1).abs().pow(2).sum() / P1.abs().pow(2).sum())
    assert e0 > 0.3 and e1 < 0.02, (e0, e1)


def test_dose_bfactor_model_is_checked_and_the_slope_returned():
    import pytest
    from celeris import tomo_ctfrefine as tcr
    with pytest.raises(ValueError, match="dose_bfactor_model"):
        tcr.check_bfactor_model(tcr.TomoCtfRefineSettings(dose_bfactor_model="Dose"))
    k = torch.linspace(0.02, 0.1, 12)
    dose = np.array([0.0, 10.0, 20.0, 40.0])
    y = torch.exp(-torch.as_tensor(2.0 * dose, dtype=torch.float32)[:, None] * k[None] ** 2 / 4)
    s_, B, c, slope = tcr.dose_bfactors(y, torch.ones_like(y), k, dose)
    assert abs(slope - 2.0) < 0.15 and abs(float(B[-1]) - 80.0) < 6, (slope, B)


def _drift(tmp_path, monkeypatch, seed=5, noise=0.5, old=False):
    """Per-tilt defocus offsets TomoCtfRefine finds on a simulated series whose star defocus is the truth: 36
    particles 80 px apart (no neighbour in the fits' 48 px boxes at any tilt), 4 Å pixels, stacks cropped to 28 px
    (TomoExtract's crop below the fit's box). old: the job made as before settings version 3. Returns (offsets,
    pre-exposures) per tilt in TILTS order, and the summary."""
    import test_tomo_refine as tr
    from celeris import tomojobs
    from celeris.tomo_io import TiltSeriesSet
    monkeypatch.setattr(tr, "APIX", 4.0)
    T = len(tr.TILTS)
    order = np.argsort(np.abs(tr.TILTS), kind="stable")
    pre = np.empty(T)
    pre[order] = 3.0 * np.arange(T)
    star, X, sub, part, _ = tr.simulate(tmp_path, seed=seed, noise=noise, spacing=80, size=560)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(len(X)) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(min_res_a=30.0, max_res_a=8.5,
                                                                      defocus_step_a=100.0, min_particles=10))
    if old:
        jj = P.job(j5.id)
        for k in ("fit_reference", "reference_mask", "signal_power"):
            jj.params.pop(k, None)
        P.update_params(jj, settings_version=2)
    s5 = reg["TomoCtfRefine"].run(P, j5)
    t5 = TiltSeriesSet.load(P, j5.id)
    ang = np.asarray(t5.tilts["tilt_deg"])
    row = np.array([int(np.argmin(np.abs(ang - a))) for a in tr.TILTS])
    return np.asarray(t5.tilts["ctf_refine_delta_a"], np.float64)[row], pre, s5


def test_ctfrefine_defocus_does_not_drift_with_tilt(tmp_path, monkeypatch):
    """The star's defocus is the truth at every tilt. With the refinement's half maps as they were used before
    settings version 3 (stacks cropped below the fit's box, a tight solvent mask, |m|^2 of one half map as the signal
    power), the fitted offsets were about -90 Å at low dose and rose by about 190 Å over the dose (the mask's cut of the
    reference's low frequencies traded against the defocus). Now: no trend with the dose, and no tilt further from
    the truth than the scatter of the fit allows."""
    d, pre, s5 = _drift(tmp_path, monkeypatch)
    slope, icpt = np.polyfit(pre, d, 1)
    assert abs(90.0 * slope) < 90.0, (slope, d)            # over the series' 0 - 90 e/Å^2
    assert abs(d.mean()) < 60.0, d
    assert abs(d[pre >= 60].mean() - d[pre < 30].mean()) < 90.0, d
    assert np.abs(d).max() < 250.0, d
    assert s5["fit_reference"] == "recut", s5


def test_dose_group_ssnr_bfactors():
    """dose_bfactor_model "ssnr" (dose_group_bfactors with the data's power): per dose group the B of its SSNR
    relative to what the model weights assume. Equal noise in every tilt: the B rising with the dose (8 Å^2 per
    e/Å^2) comes back as from the plain amplitude ratio; noise rising with frequency in the late tilts only (their
    SSNR falls faster than their amplitude): a larger B for them than the amplitude gives."""
    from celeris.tomo_ctfrefine import dose_group_bfactors
    T, ns, box_a = 30, 24, 192.0
    dose = 3.0 * np.arange(T)
    k = np.arange(ns) / box_a
    B = 8.0 * dose
    amp = np.exp(-B[:, None] * k[None] ** 2 / 4)                         # signal amplitude / model's
    n = np.full((T, ns), 500.0)                                          # samples per shell
    W = 0.2 * n                                                          # the model's power (whitened)
    Y = amp * W
    use = np.ones(T, bool)

    def run(S2):                        # S2: each tilt's power per sample (X: its whitened power, = the samples)
        return dose_group_bfactors(Y, W, use, dose, box_a, groups=6, Xsh=n.copy(), S2sh=S2)["B"]

    b_amp = dose_group_bfactors(Y, W, use, dose, box_a, groups=6)["B"]
    b_eq = run(np.ones((T, ns)))
    assert np.corrcoef(b_amp, B)[0, 1] > 0.98 and np.corrcoef(b_eq, B)[0, 1] > 0.98, (b_amp, b_eq)
    assert abs(b_eq[-1] - B[-1]) < 0.25 * B[-1], b_eq
    assert np.abs(b_eq - b_amp).max() < 0.1 * B.max(), (b_eq, b_amp)
    S2 = np.ones((T, ns))
    late = dose >= 45
    S2[late] = 1.0 + 4.0 * (k / k.max())[None] ** 2                      # late tilts noisier at high frequency
    b_n = run(S2)
    assert (b_n[late] - b_eq[late]).mean() > 50.0, (b_n, b_eq)


def test_monotone_increasing():
    from celeris.tomo_ctfrefine import monotone_increasing
    v = np.array([0.0, 2.0, 1.0, 3.0, -1.0])
    out = monotone_increasing(v, np.ones(5))
    assert (np.diff(out) >= 0).all() and np.isclose(out.sum(), v.sum())
    assert np.allclose(monotone_increasing(np.arange(4.0), np.ones(4)), np.arange(4.0))


def test_migrate_clauses_keyed_on_missing_keys():
    """The settings these branches add are filled for older jobs by whether the key is missing, not by from_version
    (settings versions were added independently; TomoRefine3D is version 5: box_mode 2, hold_centre
    4, absorb_within_limit 5; 6: particle_scale / particle_weight; 7: the within-half ref_denmod, no new key;
    TomoCtfRefine 4: fit_reference renamed from reference). Through settings_of at the real VERSION."""
    from celeris.jobspec import settings_of
    from celeris.tomo_ctfrefine import TomoCtfRefineSettings
    from celeris.tomo_extract import TomoExtractSettings
    from celeris.tomo_refine import TomoRefine3DSettings
    assert TomoRefine3DSettings.VERSION == 7 and TomoCtfRefineSettings.VERSION == 6
    job = lambda **p: types.SimpleNamespace(params=p)                     # noqa: E731
    s = settings_of(job(settings_version=4, hold_centre=True, box_mode="auto"), TomoRefine3DSettings)  # settings version 4
    assert s.absorb_within_limit is False and s.hold_centre is True and s.box_mode == "auto"
    s = settings_of(job(settings_version=3, absorb_within_limit=True), TomoRefine3DSettings)   # settings version 3
    assert s.absorb_within_limit is True and s.hold_centre is False and s.box_mode == "full"
    s = settings_of(job(settings_version=1), TomoRefine3DSettings)
    assert (s.absorb_within_limit, s.hold_centre, s.box_mode) == (False, False, "full")
    assert (s.particle_scale, s.particle_weight) == (False, "off")
    s = settings_of(job(settings_version=5, particle_scale=True), TomoRefine3DSettings)
    assert (s.particle_scale, s.particle_weight) == (True, "off")
    assert settings_of(job(settings_version=2), TomoExtractSettings).include_dropped is False
    for v, params, want in ((1, {}, ("tilt", "refinement", "reference", "solvent")),
                            (2, dict(dose_bfactor_model="dose"), ("dose", "refinement", "reference", "solvent")),
                            (3, dict(reference="recut", reference_mask="sphere", signal_power="halves"),
                             ("tilt", "recut", "halves", "sphere")),         # (version 3 named it `reference`)
                            (3, dict(reference=7, reference_mask="sphere", signal_power="halves"),
                             ("tilt", "refinement", "halves", "sphere"))):   # (a job number there: not this setting)
        s = settings_of(job(settings_version=v, **params), TomoCtfRefineSettings)
        assert (s.dose_bfactor_model, s.fit_reference, s.signal_power, s.reference_mask) == want, (v, params, s)


def test_ssnr_tilt_scales_in_the_group_fits_normalisation():
    """dose_bfactor_model ssnr: each tilt's scale is fitted against the signal-only sums (Csh, the product of the
    two half maps' projections) that the group fit's c(k) was made from. Against Wsh (one half map's |m|^2: signal
    + that map's noise, the noise share rising with frequency) the scale became an FSC-weighted mean whose weights
    moved to low frequency with the dose: relative scale 0.81 / 1.00 / 1.11 at 0 / 45 / 90 e/Å^2 for a true 1."""
    from celeris.tomo_ctfrefine import ssnr_tilt_scales
    T, ns, box_a = 31, 24, 192.0
    dose = 3.0 * np.arange(T)
    k = np.arange(1, ns) / box_a
    B = 8.0 * dose
    C = np.outer(np.exp(-dose / 60.0), 200.0 * np.exp(-(k * 40.0) ** 2))            # signal power per shell
    W = C * (1.0 + 4.0 * (k * box_a / ns)[None] ** 2)                                # + one half map's noise
    c = np.full(len(k), 0.9)
    Y = 0.9 * np.exp(-B[:, None] * k[None] ** 2 / 4) * C
    sc = ssnr_tilt_scales(torch.as_tensor(Y), torch.as_tensor(C), torch.as_tensor(B), torch.as_tensor(c),
                          torch.as_tensor(k)).numpy()
    rel = sc / np.median(sc)
    assert np.abs(rel - 1).max() < 0.02, rel


def test_ssnr_tilt_scales_with_noise_rising_with_frequency_in_late_tilts():
    """The ssnr group fit's c(k) is made from Y / C x sqrt(Nbar / N_g); each tilt's scale must be fitted to the same
    quantity (dose_group_bfactors' nfac, the groups' factors at the tilt's dose as its B). Tilts from 45 e/Å^2 on
    noisier at high frequency, per-image SSNR low (data power 50 x the model's, as in tomography): the plain Y / C
    gave relative scales 0.77 / 1.00 / 1.05 at 0 / 45 / 90 e/Å^2 for a true 1 (largest error 0.23)."""
    from celeris.tomo_ctfrefine import dose_group_bfactors, ssnr_tilt_scales
    T, ns, box_a = 31, 24, 192.0
    dose = 3.0 * np.arange(T)
    k = np.arange(ns) / box_a
    B = 8.0 * dose
    amp = np.exp(-B[:, None] * k[None] ** 2 / 4)
    n = np.full((T, ns), 500.0)
    W = 0.2 * n
    Y = amp * W
    S2 = np.ones((T, ns))
    late = dose >= 45
    S2[late] = 1.0 + 4.0 * (k / k.max())[None] ** 2
    g = dose_group_bfactors(Y, W, np.ones(T, bool), dose, box_a, groups=6, Xsh=50 * n, S2sh=S2)
    ok = np.arange(ns) > 0

    def rel(nfac):
        sc = ssnr_tilt_scales(torch.as_tensor(Y[:, ok]), torch.as_tensor(W[:, ok]), torch.as_tensor(g["B"]),
                              torch.as_tensor(g["c"][ok]), torch.as_tensor(k[ok]),
                              nfac=None if nfac is None else torch.as_tensor(nfac[:, ok])).numpy()
        return sc / np.median(sc)
    r = rel(g["nfac"])
    assert np.abs(r - 1).max() < 0.03, np.round(r, 3)
    assert np.abs(rel(None) - 1).max() > 0.15                             # (without it)


def test_astigmatism_sums_follow_signal_power_halves():
    """fit_sums: the astigmatism fit's R / Q. With signal_power halves the correlation is against the other half map
    (weighted by the references' filter) and the power is the product of the two half maps: their ratio is the
    data's amplitude; one half map's |m|^2 holds that map's noise and pulls it down (the bias the defocus scan lost)."""
    from celeris.tomo_ctfrefine import fit_sums
    g = torch.Generator().manual_seed(3)
    n, F = 400, 300
    cplx = lambda: torch.complex(torch.randn(n, F, generator=g), torch.randn(n, F, generator=g)) / np.sqrt(2)
    sig = cplx()
    x = 0.7 * sig + cplx()
    m1, m2 = sig + 1.5 * cplx(), sig + 1.5 * cplx()                       # two noisy half maps' projections
    one = torch.ones(n, F)
    R, Q = fit_sums(x, m1, one, one, torch.ones(F), mo=m2, cw=torch.ones(F))
    assert abs(float(R.sum() / Q.sum()) - 0.7) < 0.05
    R, Q = fit_sums(x, m1, one, one, torch.ones(F))
    assert float(R.sum() / Q.sum()) < 0.4                                 # one half map: 0.7 / (1 + 2.25)


def test_offset_scores_need_a_positive_power():
    """With signal_power halves P(d) is a product of two half maps' projections and can be <= 0: such points score 0
    in the envelope profile and in the held-out check, as in the main score (C^2 / 2P with P ~ -0 was the largest)."""
    from celeris.tomo_ctfrefine import envelope_profile, offset_check
    D = 9
    deltas = np.linspace(-400, 400, D)
    cr, pw = np.ones(D), np.ones(D)
    pw[4] = -1e-6                                         # P <= 0 at an inner offset, C > 0
    ok, why = offset_check(cr, pw, cr, pw, deltas)
    assert not ok and why == "edge", why                  # (all other offsets tie: the first wins, at the edge)
    acc = np.zeros((3, 4, 2))
    acc[:, 0] = 1.0
    acc[:, 1] = [1.0, -2.0]                               # P(B) < 0 for small B
    acc[:, 2:] = acc[:, :2] / 2
    out, b = envelope_profile(acc, np.array([0.0, 0.05]))
    assert (out[:, 1] > 0).all(), (out[:, 1], b)


def test_ctf_refinement_in_small_memory_chunks_gives_the_same_fit(tmp_path, monkeypatch):
    """TomoCtfRefine with a memory budget that forces chunks of three particles (tilt cut-outs, CTFs, the defocus
    scan's sums: tomo_ctfrefine_core.chunk_rows) fits the same defocus offsets and scales as with one chunk, to float32
    rounding of the partial sums (a 24 GB card ran out of memory at bin 1, box 384 with every particle at once)."""
    import test_tomo_refine as tr
    from celeris import tomojobs, tomo_ctfrefine_core as tcc
    from celeris.tomo_io import TiltSeriesSet
    star, X, sub, part, _ = tr.simulate(tmp_path, seed=3, noise=0.5, spacing=28, size=224)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(len(X)) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    out, steps = [], []
    real = tcc.chunk_rows
    monkeypatch.setattr(tcc, "chunk_rows", lambda n, per, dev: (lambda k: (steps.append((n, k)), k)[1])(real(n, per, dev)))
    for budget in (1e12, None):
        steps.clear()
        if budget is None:                       # three particles of the largest per-particle need per chunk
            box = 64
            per = 4.0 * (tcc.CTF_GRIDS * box * (box // 2 + 1) + tcc.OFFSET_BAND_ARRAYS * box * box)
            budget = 2.0 * 3 * per
        monkeypatch.setattr(tcc, "_plan_free", lambda dev, b=budget: b)
        j5 = tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(min_res_a=30.0, max_res_a=10.0,
                                                                          min_particles=10))
        s5 = reg["TomoCtfRefine"].run(P, j5)
        assert steps and all((k < n) == (budget < 1e12) for n, k in steps if n > 3), steps[:5]
        t5 = TiltSeriesSet.load(P, j5.id)
        out.append((np.asarray(t5.tilts["ctf_refine_delta_a"], np.float64), np.asarray(t5.tilts["ctf_scale"]
                    if "ctf_scale" in t5.tilts else np.ones(1), np.float64), s5["tilts_fitted"]))
    (d1, c1, n1), (d2, c2, n2) = out
    assert n1 == n2 and n1 > 0
    # The parabola's vertex moves by up to ~0.4 Å with the order of the sums (scores 1e-6 apart on a flat top). Two grid
    # offsets whose scores tie to float32 rounding (one tilt of 31: 387.155 and 387.155) can swap as the best one: the
    # defocus is then the vertex of the parabola through the other three points (0.57 Å apart) and the scale is read at
    # the other grid offset (the ratio changes by about 1e-3 a step); every other tilt's scale agrees to rounding.
    np.testing.assert_allclose(d2, d1, atol=1.5)       # Å: the grid step is 50 Å, refined by a parabola
    np.testing.assert_allclose(c2, c1, rtol=2e-3)
    assert (np.abs(c2 - c1) <= 1e-5 * np.abs(c1)).mean() > 0.9

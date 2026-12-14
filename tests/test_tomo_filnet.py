# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Learned filament picking in tomograms (TomoPick mode "filament_net", tomo_filnet.py): label bands around trusted
axes with the tracer's other filaments left out, polylines from segments by filament, tracing on a probability map
(touching parallel filaments apart, a crossing as two, nothing in noise), a small network trained on some filaments of
a simulated tomogram finding the others in another one, and the job end to end (labels from a classical filament
TomoPick, picks, threshold, network reuse, validation). CPU-capable (CELERIS_DEVICE=cpu): small networks and crops."""
import functools
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from filament_sim import dense, line, match, simulate_images  # noqa: E402

from celeris import tomo_filnet as tfn  # noqa: E402
from celeris import tomo_pick as tk  # noqa: E402
from celeris import tomonet as tn  # noqa: E402
from celeris.tomo_pick import Tomogram  # noqa: E402

SMALL = dict(batch=3, crop=24, widths=(6, 12, 24))


def test_label_bands_and_left_out():
    shape, w = (20, 40, 60), 10.0
    pos = [np.array([[10.0, 10.0, 5.0], [10.0, 10.0, 55.0]])]          # z, y, x: along x at y 10
    ign = [np.array([[10.0, 30.0, 5.0], [10.0, 30.0, 55.0]])]          # a tracer candidate along x at y 30
    lab = tfn.label_volume(shape, pos, ign, np.array([[10.0, 20.0, 30.0]]), w)
    assert lab[10, 10, 30] == tfn.POS and lab[10, 11, 30] == tfn.POS          # within 0.15 w
    assert lab[10, 12, 30] == tfn.IGN                                      # 0.2 w: left out
    assert lab[10, 15, 30] == tfn.NEG and lab[10, 5, 30] == tfn.NEG        # the body, 0.5 w
    assert lab[10, 10 - 8, 30] == tfn.UNL                                  # 0.8 w: unlabelled
    assert lab[10, 30, 30] == tfn.IGN and lab[10, 27, 30] == tfn.IGN       # the candidate left out (not background)
    assert lab[10, 20, 30] == tfn.NEG and lab[10, 25, 30] == tfn.NEG       # a rejected point is background
    assert lab[10, 20, 45] == tfn.UNL
    # a candidate along a trusted filament is that filament: its part there is dropped from the left-out set
    cand = [np.array([[10.0, 10.0, 5.0], [10.0, 10.0, 30.0], [10.0, 30.0, 55.0]])]
    kept = tfn.drop_near(cand, pos, tfn.SAME_WIDTHS * w)
    assert kept and all(np.min(np.abs(q[:, 1] - 10)) > 5 for q in kept)


def test_rejected_candidates_on_left_out_axes_are_background():
    """A TomoHandPick's rejected candidates sit on the filament TomoPick's traces, which filament_left_out auto
    leaves out: within NEG_FRAC x width of them the label is still negative (the left-out band does not cover them);
    a trusted axis' core stays positive."""
    shape, w = (20, 40, 60), 10.0
    pos = [np.array([[10.0, 10.0, 5.0], [10.0, 10.0, 55.0]])]
    ign = [np.array([[10.0, 30.0, 5.0], [10.0, 30.0, 55.0]])]           # a candidate, rejected along x 20 - 40
    rej = np.array([[10.0, 30.0, x] for x in range(20, 41, 5)] + [[10.0, 12.0, 30.0]])
    lab = tfn.label_volume(shape, pos, ign, rej, w)
    assert np.all(lab[10, 30, 20:41] == tfn.NEG) and np.all(lab[10, 26:35, 30] == tfn.NEG)
    assert lab[10, 30, 10] == tfn.IGN and lab[10, 30, 50] == tfn.IGN     # the rest of the candidate still left out
    assert lab[10, 10, 30] == tfn.POS and lab[10, 12, 30] == tfn.IGN     # never over a trusted axis' core / band


def test_held_back_by_filament_and_across_tomograms():
    """One filament given twice (a refinement and its TomoPick: the same key; a drawn copy: within half a width) is
    one group, held back or trained on whole; with no tomogram holding 5 filaments, filaments are held back across
    the tomograms; with fewer than 5 in all none are."""
    w = 10.0
    ax = lambda y: np.c_[np.full(20, 10.0), np.full(20, y), np.linspace(5, 55, 20)]      # z, y, x
    lines = [dict(vox=ax(10), key=("TS", 3, 1)), dict(vox=ax(10), key=("TS", 3, 1)),      # same filament, 2 jobs
             dict(vox=ax(12), key=("TS", 7, 4)),                                         # drawn on it (0.2 w)
             dict(vox=ax(30), key=("TS", 3, 2))]                                         # another filament
    g = sorted(sorted(x) for x in tfn._groups(lines, w))
    assert g == [[0, 1, 2], [3]]
    # a mesh of crossing filaments (6 along x, 6 along y, each crossing the others at one point): 12 groups, not one
    xs = [np.c_[np.full(40, 10.0), np.full(40, y), np.linspace(0, 100, 40)] for y in range(10, 100, 15)]
    ys = [np.c_[np.full(40, 10.0), np.linspace(0, 100, 40), np.full(40, x)] for x in range(10, 100, 15)]
    mesh = [dict(vox=q, key=("TS", 5 + i, 0)) for i, q in enumerate(xs + ys)]
    assert len(tfn._groups(mesh, w)) == 12
    rng = np.random.default_rng(0)
    held, how = tfn.hold_back({0: [[0], [1], [2]], 1: [[0], [1, 2], [3]]}, rng)
    assert how == "across the tomograms" and sum(len(v) for v in held.values()) in (1, 2)
    for k, v in held.items():                                          # whole groups
        assert v in (set(), {0}, {1}, {2}, {3}, {1, 2})
    held, how = tfn.hold_back({0: [[i] for i in range(7)], 1: [[0], [1]]}, rng)
    assert how == "per tomogram" and len(held[0]) == 1 and not held[1]
    held, how = tfn.hold_back({0: [[0], [1]], 1: [[0]]}, rng)
    assert how.startswith("none") and not any(held.values())
    # at most HOLD_BACK of the lines: a filament of 6 lines among 5 single ones (11 lines: 2) is never held back
    for seed in range(10):
        held, _ = tfn.hold_back({0: [[0, 1, 2, 3, 4, 5], [6], [7], [8], [9], [10]]}, np.random.default_rng(seed))
        assert 1 <= len(held[0]) <= 2 and not held[0] & {0, 1, 2, 3, 4, 5}, held


def test_held_back_lines_scored_as_filaments_are_kept():
    """A held-back filament's score is the whole-trace score fil.score of its best covering trace (the score the
    threshold keeps filaments by: recall = covered by a trace >= th); for the held-out threshold, traces that also
    cover a trained line do not count (NaN when only such traces cover it), a trace of its own does."""
    from celeris.tomo_filament import Traced
    w = 10.0
    q = np.c_[np.linspace(0, 100, 101), np.full(101, 20.0), np.full(101, 10.0)]      # x, y, z
    sc = np.where(q[:, 0] <= 40, 0.9, 0.2)
    fil = Traced(traces=[q], scores=[sc], score=np.array([float(np.median(sc))]), width_px=w)
    held, trained = [q[:41].copy()], [q[60:].copy()]
    best, clean = tfn.line_scores(fil, held, w)
    assert best[0] == clean[0] == fil.score[0] < 0.3, (best, clean)
    best, clean = tfn.line_scores(fil, held, w, trained_xyz=trained)
    assert best[0] == fil.score[0] and np.isnan(clean[0]), (best, clean)
    own = q[:41] + np.array([0, 3 * w, 0])                                          # a trace of its own, 0.7
    fil2 = Traced(traces=[q, own], scores=[sc, np.full(41, 0.7)], score=np.array([fil.score[0], 0.7]), width_px=w)
    best, clean = tfn.line_scores(fil2, held + [own.copy()], w, trained_xyz=trained)
    assert np.isnan(clean[0]) and clean[1] == 0.7 and best[1] == 0.7, (best, clean)
    assert tfn.heldout_threshold(clean) is None                    # (NaN left out; one covered < MIN_COVERED)
    assert tfn.heldout_threshold(np.r_[clean, [0.7] * (tfn.MIN_COVERED - 1)]) == 0.7
    best, clean = tfn.line_scores(fil, [q[:41] + np.array([0, 3 * w, 0])], w)       # not covered
    assert best[0] == 0 and clean[0] == 0


def test_left_out_candidates_on_sheets_unlabelled(monkeypatch):
    """A filament TomoPick that ran with filament_sheet_test off traces a flat membrane too: the stretches of its
    candidates that the default sheet test flags are not left out (they stay unlabelled: a membrane is background);
    a tube's candidate is left out whole. (With the disc beside the tube, this tracer, sheet test off, traces three
    lines on the disc and none on the tube.) The test runs on the grid the job traced on (width / 6 here): on the
    tomogram at a finer voxel (5 Å, Fourier-padded) it is binned back and makes the same decisions."""
    import filament_sim as fs
    from types import SimpleNamespace
    from celeris import tomo_filament as tf
    from test_tomo_filament import APIX, WIDTH, _along
    shape = (48, 112, 112)
    nz, ny, nx = shape
    disc_c, R = np.array([34.0, 60.0, 16.0]), 22.0

    def disc(sh, *a, **kw):
        zz, yy, xx = np.ogrid[:nz, :ny, :nx]
        rr = np.sqrt((xx - disc_c[0]) ** 2 + (yy - disc_c[1]) ** 2)
        return (np.exp(-0.5 * ((zz - disc_c[2]) / (4 / 2.355)) ** 2)
                * np.clip((R - rr) / 2 + 0.5, 0, 1)).astype(np.float32)
    monkeypatch.setattr(fs, "blobs", lambda shape, *a, **kw: np.zeros(shape, np.float32))
    root = SimpleNamespace(params=dict(filament_width_a=WIDTH, invert=True, filament_sheet_test="off"))
    seen, lr = [], tf.line_response

    def spy(vol, apix, *a, **kw):
        seen.append((round(float(apix), 3), tuple(vol.shape)))
        return lr(vol, apix, *a, **kw)
    monkeypatch.setattr(tf, "line_response", spy)
    length = lambda q: float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1))) if len(q) > 1 else 0.0
    res = {}
    tube = [_along((84.0, ny / 2, 30.0), -15, 0.38 * ny)]
    for kind, dec in (("membrane", disc), ("tube", fs.membranes)):      # (tube: the simulator's vesicle, far off)
        monkeypatch.setattr(fs, "membranes", dec)
        v, _, _ = fs.simulate_tomogram(shape, APIX, WIDTH, paths=tube, noise=4.0, seed=1, decoys=True)
        T = Tomogram(torch.as_tensor(np.asarray(v, np.float32)), (APIX,) * 3)
        fil = tf.trace_filaments(T, WIDTH, dev="cpu", sheet="off")
        assert fil.traces, kind
        lines = [dict(pts=T.to_angstrom(q[:, ::-1]), score=1.0, n=10, obj=i) for i, q in enumerate(fil.traces)]
        for vox, TT in ((APIX, T), (APIX / 2, tk.rebin(T, APIX / 2))):
            monkeypatch.setattr(tk, "load_tomogram", lambda *a, **k: TT)
            out, cut = tfn._off_sheets(None, None, 0, root, lines, None)
            assert seen[-1] == (APIX, (48, 112, 112)), seen[-1]              # (binned back to width / 6)
            res[kind, vox] = (cut, round(sum(length(q) for q in fil.traces), 3),
                              round(sum(length(T.to_voxel(ln["pts"])) for ln in out), 3))
    m, t = res["membrane", APIX], res["tube", APIX]
    assert m[0] >= 1 and m[2] < m[1] - 2 * WIDTH / APIX, res
    assert t[0] == 0 and abs(t[2] - t[1]) < 1e-6, res
    assert res["membrane", APIX / 2][0] == m[0] and abs(res["membrane", APIX / 2][2] - m[2]) < 0.5 * WIDTH / APIX, res
    assert res["tube", APIX / 2][:2] == t[:2] and abs(res["tube", APIX / 2][2] - t[2]) < 1e-6, res


def test_lines_from_objects_ordered_and_split():
    rng = np.random.default_rng(0)
    x = np.r_[np.arange(0, 100, 10.0), np.arange(200, 260, 10.0)]           # a gap of 100 Å
    X = np.c_[x, np.zeros_like(x), np.zeros_like(x)]
    perm = rng.permutation(len(X))
    obj = np.r_[np.zeros(len(x), int), ]
    lines = tfn.lines_from_objects(X[perm], obj[perm], np.arange(len(x), dtype=float)[perm], gap=50.0)
    assert len(lines) == 2 and sorted(len(q["pts"]) for q in lines) == [6, 10]
    for q in lines:
        assert np.all(np.diff(q["pts"][:, 0]) > 0) or np.all(np.diff(q["pts"][:, 0]) < 0)
        assert q["n"] == len(x) and q["score"] == np.median(np.arange(len(x)))


def _ridge(shape, paths_xyz, w, amp=0.9):
    """A probability map: Gaussian ridges (sigma 0.15 w) along the paths."""
    P = np.zeros(shape, np.float32)
    for p in paths_xyz:
        V, d = tfn._near(shape, dense(p)[:, ::-1], 0.6 * w)
        P[V[:, 0], V[:, 1], V[:, 2]] = np.maximum(P[V[:, 0], V[:, 1], V[:, 2]],
                                                  amp * np.exp(-0.5 * (d / (0.15 * w)) ** 2))
    return P


def _rules(arrays):
    df, ls, ar = tfn.tracing_rules(arrays)
    return dict(dir_frac=df), dict(lobe_sep=ls, lobe_array=ar)


@pytest.mark.parametrize("arrays", [False, True])
def test_trace_prob_separates_touching_filaments(arrays):
    """Six filaments 1.1 widths apart (their tubes touch) and one crossing them at 60 deg: each traced as its own
    filament on P; a map of weak noise gives none. Both rule sets (filament_arrays off / on)."""
    pf, tp = _rules(arrays)
    shape, w = (24, 120, 120), 8.0
    paths = [line((15, 20 + 1.1 * w * i, 12), (105, 20 + 1.1 * w * i, 12)) for i in range(6)]
    paths.append(line((30, 10, 12), (30 + 100 * np.cos(np.radians(60)), 10 + 100 * np.sin(np.radians(60)), 12)))
    g = np.random.default_rng(1)
    P = np.clip(_ridge(shape, paths, w) + g.normal(0, 0.03, shape), 0, 1).astype(np.float32)
    fil = tfn.trace_prob(tfn.prob_field(torch.as_tensor(P), w, **pf), **tp)
    T = Tomogram(torch.zeros(shape), (1.0, 1.0, 1.0))
    from celeris.tomo_filament import filament_picks
    cols, th, _ = filament_picks("TS", T, fil, 0.5 * w, threshold=0.5)
    k = np.asarray(cols["keep"], bool)
    xyz = T.to_voxel(np.c_[cols["x_a"], cols["y_a"], cols["z_a"]][k])[:, ::-1]
    recall, precision, per = match(xyz, np.asarray(cols["sphere"])[k], paths, 0.3 * w)
    assert recall > 0.85 and precision > 0.9, (recall, precision, per)
    assert sum(1 for x in per if x is not None and x[2] > 0.6) == len(paths), per
    noise = np.clip(g.normal(0.05, 0.05, shape), 0, 1).astype(np.float32)
    nf = tfn.trace_prob(tfn.prob_field(torch.as_tensor(noise), w, **pf), **tp)
    assert np.sum(nf.score >= 0.5) == 0


def _tomo(seed, shape=(32, 96, 96), apix=10.0, width=80.0, noise=3.0):
    from filament_sim import simulate_tomogram
    v, paths, _ = simulate_tomogram(shape, apix, width, noise=noise, seed=seed)
    return Tomogram(torch.as_tensor(np.asarray(v, np.float32)), (apix,) * 3), paths


@functools.lru_cache(maxsize=1)
def _left_out_maps():
    """One network for both rule sets: P of the simulated tomogram and of its phase-randomised copy."""
    width = 80.0
    T, paths = _tomo(2)
    t = tn.prepare(T, width, npx=tfn.NPX_W, invert=True)
    assert np.allclose(t.apix, T.apix)                                  # 8 Å wanted: never finer than the tomogram
    w = width / float(np.mean(t.apix))
    vox = [q[:, ::-1] for q in paths]                                   # z, y, x
    lab = tfn.label_volume(tuple(t.shape), vox[:2], vox[2:], np.zeros((0, 3)), w)
    pts = np.concatenate([tfn.dense(q, 1.0) for q in vox[:2]])
    vol = tfn.FilTomo(t.data, torch.as_tensor(lab), pts, 1.0)
    pi = tfn.class_prior([vol], tfn.PRIOR_FACTOR)
    net, info = tfn.train([vol], steps=200, prior=pi, seed=0, **SMALL)
    assert info["steps"] == 200 and np.isfinite(info["loss"])
    P = tn.heatmap(net, t.data, window=48)
    Pn = tn.heatmap(net, tn.phase_randomise(t.data, 5), window=48)
    return t, paths, w, width, P, Pn


@pytest.mark.parametrize("arrays", [False, True])
def test_net_finds_the_filaments_left_out_of_its_labels(arrays):
    """Two of the five filaments of a simulated tomogram trusted, the other three left out (as the tracer's
    candidates are): traced on the network's P of the same tomogram (trained and tested on one tomogram, to keep the
    test short: it checks that left-out filaments are not learnt as background, not generalisation to other
    tomograms - scripts/tomo_filnet_eval.py does that), the three left-out filaments are found, and little is traced
    on the network's output for a phase-randomised copy. Both rule sets, on the same network's P."""
    t, paths, w, width, P, Pn = _left_out_maps()
    pf, tp = _rules(arrays)
    fil = tfn.trace_prob(tfn.prob_field(P, w, **pf), **tp)
    from celeris.tomo_filament import filament_picks
    cols, _, _ = filament_picks("TS", t, fil, 0.5 * width, threshold=0.3)
    k = np.asarray(cols["keep"], bool)
    xyz = t.to_voxel(np.c_[cols["x_a"], cols["y_a"], cols["z_a"]][k])[:, ::-1]
    recall, precision, per = match(xyz, np.asarray(cols["sphere"])[k], paths[2:], 0.35 * w)
    assert recall > 0.6, (recall, per)
    nf = tfn.trace_prob(tfn.prob_field(Pn, w, **pf), **tp)
    assert np.sum(nf.score >= 0.3) <= 1


def test_filament_net_job_end_to_end(tmp_path, monkeypatch):
    """TomoImport -> TomoReconstruct -> TomoPick filament -> TomoPick filament_net trained on its kept filaments:
    filament picks along the true filaments (whole filaments by threshold, rethreshold), the network saved and P
    maps written; a second job picking with that network untrained; refusals named."""
    from celeris import tomojobs
    from celeris.project import Project
    from test_tomo_pick_extract import write_relion_series
    from filament_sim import TILTS
    monkeypatch.setattr(tfn, "CROP", 24)
    monkeypatch.setattr(tfn, "BATCH", 3)
    monkeypatch.setattr(tn, "WIDTHS", (6, 12, 24))
    monkeypatch.setattr(tn, "WINDOW", 48)
    apix, width, shape = 10.0, 80.0, (32, 96, 96)
    ims, A, shifts, paths, _ = simulate_images(shape, apix, width, noise=3.0, seed=2)
    star = write_relion_series(str(tmp_path / "rel"), "TS_f", ims, TILTS, shifts, 25000.0, apix,
                               (shape[2], shape[1], shape[0]))
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id),
                          dict(apix=apix, thickness_a=shape[0] * apix, halves=False,
                               size_a=(shape[2] * apix, shape[1] * apix)))
    reg["TomoReconstruct"].run(P, j2)
    j3 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="filament", filament_width_a=width))
    reg["TomoPick"].run(P, j3)
    with pytest.raises(ValueError, match="trusted filaments"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="filament_net"))
    with pytest.raises(ValueError, match="holds no filaments"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="filament_net", positives=str(j2.id)))
    j4 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                          dict(mode="filament_net", positives=str(j3.id), steps=200, threshold_rule="heldout"))
    assert P.job(j4.id).params["filament_width_a"] == width and "filnet80" in P.job(j4.id).name
    s4 = reg["TomoPick"].run(P, j4)
    assert s4["mode"] == "filament_net" and s4["training"]["left_out_jobs"] == [j3.id]
    assert s4["width_a"] == width and s4["filaments"] >= 1
    assert os.path.exists(os.path.join(P.job(j4.id).data_path, "prob", "TS_f.mrc"))
    assert P.job(j4.id).find("tomo_filnet.pt")
    pk = tk.load_picks(P, j4)[0]
    X = np.c_[pk["x_a"], pk["y_a"], pk["z_a"]] / apix + np.array([shape[2], shape[1], shape[0]]) // 2
    fid = np.asarray(pk["sphere"])
    recall, precision, per = match(X, fid, paths, 3.0)
    assert recall > 0.5 and precision > 0.7, (recall, precision, per)
    split = sum(len(np.unique(np.asarray(pk["subset"])[fid == f])) > 1 for f in np.unique(fid))
    assert split == 0 or s4.get("objects_cut_for_halves")      # whole filaments, unless they could not balance the halves
    assert tk.filament_objects(P, j4)
    allp = tk.load_picks(P, j4, keep_only=False)[0]
    sc = np.unique(np.asarray(allp["score"])[np.asarray(allp["keep"], bool)])
    j4b = tk.rethreshold(P, j4, float(sc.max()) + 1e-3)
    assert len(tk.load_picks(P, j4b)[0]["x_a"]) == 0
    # picking with the trained network: no training, the same width
    with pytest.raises(ValueError, match="not both"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                         dict(mode="filament_net", positives=str(j3.id), network=str(j4.id)))
    with pytest.raises(ValueError, match="not a filament_net"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="filament_net", network=str(j3.id)))
    # a filament drawn by hand is a trusted axis too (its clicked path)
    from celeris import tomohandpick as th
    hj = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=width))
    q = paths[2][::40]
    clicks = ((q - np.array([shape[2], shape[1], shape[0]]) // 2) * apix).tolist()
    th.put_model(P, hj, dict(kind="filament", ts="TS_f", clicks=clicks))
    assert tfn.is_filament_job(P, hj.id)
    hl = tfn.job_lines(P, hj.id, 3 * width)["TS_f"]
    assert len(hl) == 1
    from scipy.spatial import cKDTree
    d = cKDTree(dense(paths[2])).query(hl[0]["pts"] / apix + np.array([shape[2], shape[1], shape[0]]) // 2)[0]
    assert np.median(d) < 1.0, np.median(d)
    j5 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="filament_net", network=str(j4.id),
                                                                       threshold=s4["threshold"]))
    s5 = reg["TomoPick"].run(P, j5)
    j4c = tk.rethreshold(P, j4, s4["threshold"])                 # (the summary's threshold is rounded)
    n4 = len(tk.load_picks(P, j4c)[0]["x_a"])
    assert s5["training"].get("network_of") == j4.id
    assert abs(s5["picks"] - n4) <= max(3, 0.05 * n4), (s5["picks"], n4)    # (weights saved as float16: P within 1/127)
    import mrcfile
    pm = [mrcfile.open(os.path.join(P.job(j).data_path, "prob", "TS_f.mrc"), permissive=True).data.astype(np.float64)
          for j in (j4.id, j5.id)]
    assert np.corrcoef(pm[0].ravel(), pm[1].ravel())[0, 1] > 0.99
    assert P.job(j5.id).params["filament_width_a"] == width
    with pytest.raises(ValueError, match="trained for 80"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                         dict(mode="filament_net", network=str(j4.id), filament_width_a=120.0))
    with pytest.raises(ValueError, match="does not use filament_bundles"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                         dict(mode="filament_net", positives=str(j3.id), filament_bundles=True))
    # no filament left to train on: the job says which rule took them
    j7 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                          dict(mode="filament_net", positives=str(j3.id), steps=10, filament_label_score=1e9))
    with pytest.raises(ValueError, match="score below filament_label_score"):
        reg["TomoPick"].run(P, j7)
    # a straight filament drawn with two clicks (start, end) is trusted however few its clicks; with fewer than 5
    # trusted filaments none is held back, and the heldout rule's fall-back to 0.5 is a warning
    c0 = np.array([shape[2], shape[1], shape[0]]) // 2
    hj2 = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=width))
    th.put_model(P, hj2, dict(kind="filament", ts="TS_f", clicks=((paths[0][[0, -1]] - c0) * apix).tolist()))
    l2 = tfn.job_lines(P, hj2.id, 3 * width)["TS_f"]
    assert len(l2) == 1 and l2[0]["hand"] and l2[0]["n"] >= 3
    j6 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id),
                          dict(mode="filament_net", positives=str(hj2.id), steps=10, threshold_rule="heldout",
                               filament_label_min_segments=50))
    s6 = reg["TomoPick"].run(P, j6)
    assert s6["training"]["positives"] == 1 and s6["training"]["held_back"] == 0
    assert any("default 0.5" in w for w in s6.get("warnings", [])), s6.get("warnings")
    # a TomoHandPick without filament models is refused; a TomoExtract reads its picks job's filaments; downstream
    # of a TomoHandPick only its filament models' rows are filaments
    hj3 = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=width))
    th.put_model(P, hj3, dict(kind="point", ts="TS_f", clicks=[[0.0, 0.0, 0.0]]))
    assert not tfn.is_filament_job(P, hj3.id)
    with pytest.raises(ValueError, match="no filament models"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="filament_net", positives=str(hj3.id)))
    ext = P.new_job("TomoExtract", dict(picks=j3.id))
    assert tfn.is_filament_job(P, ext.id)
    a3, ae = tfn.job_lines(P, j3.id, 3 * width), tfn.job_lines(P, ext.id, 3 * width)
    assert len(ae["TS_f"]) == len(a3["TS_f"]) and all(np.allclose(x["pts"], y["pts"])
                                                      for x, y in zip(ae["TS_f"], a3["TS_f"]))
    # a TomoExtract's select (a Select of its 2D classes) keeps only its particles: here those of one filament
    from celeris import tomo_class2d as tc2
    p3 = tk.load_picks(P, j3)[0]
    f0 = int(np.asarray(p3["sphere"])[0])
    keep_u = np.asarray(p3["uid"], np.int64)[np.asarray(p3["sphere"]) == f0]
    sel = P.new_job("Select", dict())
    ext2 = P.new_job("TomoExtract", dict(picks=j3.id, select=sel.id))
    with monkeypatch.context() as m:
        m.setattr(tc2, "selected_uids", lambda prj, job: keep_u if prj.job(job).id == sel.id else None)
        a2 = tfn.job_lines(P, ext2.id, 3 * width)["TS_f"]
    assert {x["obj"] for x in a2} == {f0} and sum(len(x["pts"]) for x in a2) == len(keep_u)
    th.put_model(P, hj, dict(kind="point", ts="TS_f", clicks=[[0.0, 0.0, 0.0]]))
    ms = th.load_state(P.job(hj.id))["models"]
    fm = [m["id"] for m in ms if m["kind"] == "filament"][0]
    pm = [m["id"] for m in ms if m["kind"] == "point"][0]
    R = P.new_job("TomoRefine3D", dict(stacks=hj.id))
    xs = np.linspace(-200.0, 200.0, 6)
    fake = {0: dict(uid=np.arange(12), x_a=np.r_[xs, xs], y_a=np.r_[np.zeros(6), np.full(6, 150.0)],
                    z_a=np.zeros(12), score=np.ones(12), keep=np.ones(12, bool),
                    sphere=np.r_[np.full(6, fm), np.full(6, pm)])}
    real = tk.load_picks
    with monkeypatch.context() as m:
        m.setattr(tk, "load_picks", lambda prj, job, keep_only=True:
                  fake if prj.job(job).id == R.id else real(prj, job, keep_only))
        m.setattr(tfn, "_series_names", lambda prj, j: ["TS_f"])
        rl = tfn.job_lines(P, R.id, 3 * width)["TS_f"]
    assert len(rl) == 1 and rl[0]["n"] == 6 and rl[0]["key"] == (hj.id, fm)
    # a refinement of a TomoHandPick whose filaments are reviewed candidates only: refused, naming what to give
    hc = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=width), candidates=j3.id)
    th.confirm(P, hc)
    assert tfn.is_filament_job(P, hc.id) and tfn.job_lines(P, hc.id, 3 * width)["TS_f"]
    R2 = P.new_job("TomoRefine3D", dict(stacks=hc.id))
    why = tfn.filament_refusal(P, R2.id)
    assert why and "reviewed candidates" in why and hc.name in why and "no filament models" not in why, why

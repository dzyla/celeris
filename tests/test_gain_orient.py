# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Gain orientation (preprocess.orient_gain) on synthetic EER-like movies: few counts per pixel (10 e- / px per movie,
as a Falcon 4 EER movie at the physical pixel), a fixed pattern of column lines and pixels, a few nearly dead pixels
(their gain is hundreds of times the mean), and a gain file with its own estimation noise - the regime in which the
earlier flatness test (the frame sum's pixel-to-pixel roughness) picked a wrong orientation on
EMPIAR-10568's EER gain: the dead pixels' few counts times their huge gain made the right orientation the roughest
(records/benchmarks/gain-estimate.md part 3; it picks wrong in every case here). Every orientation of the 8, each also as a gain to divide by, and the three grid relations (gain at the frames'
size, at twice it - an 8k EER gain for 4k frames -, at half - a physical-pixel gain for 2x upsampled frames). A gain
that matches no orientation clearly (another detector's, frames corrected already) is not applied.

    CELERIS_DEVICE=cpu pytest -q tests/test_gain_orient.py
"""
import numpy as np
import pytest

from celeris import gpu
from celeris import preprocess as pp

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

# the inverse of each orientation: the file that GAIN_ORIENT[name] turns into the wanted gain
INVERSE = {"as is": "as is", "flip y": "flip y", "flip x": "flip x", "rotate 180": "rotate 180", "transpose": "transpose",
           "rotate 90": "rotate 270", "rotate 270": "rotate 90", "anti-transpose": "anti-transpose"}


def _sensitivity(rng, n, weak=3e-4):
    """Detector sensitivity at n x n: column lines (3 %), a pixel pattern (1.5 %), and a share `weak` of nearly dead
    pixels (0.2 - 1 % of the mean: their gain - the reciprocal - is 100 - 500 x the mean, as some pixels of
    EMPIAR-10568's gain, 0.01 % of them under 0.3 % of its median)."""
    s = (1 + 0.03 * rng.standard_normal(n))[None, :] * (1 + 0.015 * rng.standard_normal((n, n)))
    return np.where(rng.random((n, n)) < weak, rng.uniform(0.002, 0.01, (n, n)), s)


def _movie(rng, sens, counts=10.0, frames=8):
    """Poisson frames of a flat specimen through the sensitivity: counts e- per pixel over the movie."""
    return rng.poisson(counts / frames * sens, (frames, *sens.shape)).astype(np.uint8)


def _gain_file(rng, sens, name, inverted, grid, noise=0.015, sub=None):
    """The gain file a session would hold for these frames: 1 / sensitivity (or the sensitivity itself, a gain to
    divide by), at `grid` x the frames' size (2: each frame pixel = 2 x 2 file pixels, each with its own sub-pixel
    sensitivity `sub` when given; 0.5: a file pixel per 2 x 2 frame pixels), with its own estimation noise per file
    pixel, stored so that orientation `name` restores it."""
    if grid == 2:                                    # the frame pixel's sensitivity split over its 2 x 2 sub-pixels
        n = sens.shape[0]
        sub = np.ones((2 * n, 2 * n)) if sub is None else sub
        s = np.repeat(np.repeat(sens / sub.reshape(n, 2, n, 2).mean((1, 3)), 2, 0), 2, 1) * sub
    elif grid == 0.5:
        n = sens.shape[0] // 2
        s = sens.reshape(n, 2, n, 2).mean((1, 3))
    else:
        s = sens
    g = s if inverted else 1 / s
    g = g * (1 + noise * rng.standard_normal(g.shape))
    return np.ascontiguousarray(pp.GAIN_ORIENT[INVERSE[name]](g)).astype(np.float32)


@pytest.mark.parametrize("grid", [1, 2, 0.5])
def test_every_orientation_found_at_low_counts(grid):
    rng = np.random.default_rng(7)
    n = 512
    if grid == 0.5:                                  # 2 x 2 frame pixels share one physical pixel's sensitivity
        s = _sensitivity(rng, n // 2)
        sens = np.repeat(np.repeat(s, 2, 0), 2, 1)
    else:
        sens = _sensitivity(rng, n)
    sub = None
    if grid == 2:                                    # a gain on a finer grid with its own sub-pixel variation (an
        sub = _sensitivity(rng, 2 * n, weak=0)       # EER gain at 2x upsampling): each frame pixel collects its 2 x 2
        sens = sens * sub.reshape(n, 2, n, 2).mean((1, 3))                     # sub-pixels' mean sensitivity
    frames = _movie(rng, sens)
    names = list(pp.GAIN_ORIENT) if grid == 1 else ["as is", "rotate 90", "flip y"]
    wrong = []
    for name in names:
        for inverted in (False, True):
            want = name + (", inverted" if inverted else "")
            said = []
            f = _gain_file(rng, sens, name, inverted, grid, sub=sub)
            g, got = pp.orient_gain(f, frames, log=said.append, return_name=True)
            wrong.extend([] if got == want else [(want, got)])
            if got == want:
                assert np.array_equal(g, pp.oriented_gain(f, want, frames.shape[1:]))
                assert not any("warning" in x for x in said), said
    assert not wrong, (grid, wrong)


def test_no_clear_match_is_not_applied():
    """Frames corrected already, or another detector's gain: no orientation matches - warned, no gain."""
    rng = np.random.default_rng(3)
    n = 512
    sens = _sensitivity(rng, n)
    other = _gain_file(rng, _sensitivity(rng, n), "as is", False, 1)
    for frames, gain in ((_movie(rng, np.ones((n, n))), _gain_file(rng, sens, "as is", False, 1)),
                         (_movie(rng, sens), other)):
        said = []
        g, name = pp.orient_gain(gain, frames, log=said.append, return_name=True)
        assert g is None and name == pp.GAIN_UNMATCHED, (name, said)
        assert any("warning" in x and "not applied" in x for x in said), said
        assert pp.orient_gain(gain, frames, log=lambda *a: None) is None


def test_unmatched_orientation_reads_as_no_gain():
    """A job that recorded "unmatched" reads its movies without a gain (Polish, figures, tomography readers)."""
    from celeris import pipeline
    g = np.ones((64, 64), np.float32)
    assert pp.oriented_gain(g, pp.GAIN_UNMATCHED, (64, 64)) is None
    assert pipeline._gain_for(("x", pp.GAIN_UNMATCHED, (64, 64)), "x", np.zeros((2, 64, 64), np.uint8),
                              pp.GAIN_UNMATCHED, print) == (None, pp.GAIN_UNMATCHED)


def _columns(rng, n, amp=0.08):
    return np.broadcast_to(1 + amp * rng.standard_normal(n)[None, :], (n, n)).copy()


@pytest.mark.parametrize("seed", range(6))
def test_unrelated_column_gain_is_unmatched(seed):
    """A movie with column lines (8 %) and an unrelated gain with column lines of its own (8 %):
    their columns correlate by chance in every row alike - with significance from a jackknife over horizontal strips
    6 of 6 such gains were accepted (z 6.6 - 24.3). Against a null of the same gain shifted they must not be."""
    rng = np.random.default_rng(100 + seed)
    n = 512
    frames = rng.poisson(30.0 / 4 * _columns(rng, n), (4, n, n)).astype(np.uint8)
    said = []
    g, name = pp.orient_gain((1 / _columns(rng, n)).astype(np.float32), frames, log=said.append, return_name=True)
    assert g is None and name == pp.GAIN_UNMATCHED, said
    # ... and the movie's own column gain, at the same counts, is found
    rng = np.random.default_rng(100 + seed)
    cols = _columns(rng, n)
    frames = rng.poisson(30.0 / 4 * cols, (4, n, n)).astype(np.uint8)
    g, name = pp.orient_gain((1 / cols).astype(np.float32), frames, log=lambda *a: None, return_name=True)
    assert name in ("as is", "flip y"), name        # (columns alone: as is and flip y are one correction)


def test_orientation_model_of_a_job(tmp_path, monkeypatch):
    """Old jobs keep their rule: no gain_orient_model stored = model 1 (the flatness test, as before); a job's own
    rule is used when it finds an orientation, and cached per rule; a recorded orientation is reused without finding
    one again ("unmatched" too), and found again only where it does not fit the frames (refind)."""
    import mrcfile
    from celeris import pipeline
    assert pp.gain_orient_model({}) == 1 and pp.gain_orient_model({"gain_orient_model": 2}) == 2
    rng = np.random.default_rng(5)
    n = 512
    sens = _sensitivity(rng, n, weak=0)              # (no near-dead pixels: the flatness test reads it right too)
    frames = _movie(rng, sens)
    path = str(tmp_path / "gain.mrc")
    with mrcfile.new(path) as m:
        m.set_data(_gain_file(rng, sens, "as is", False, 1))
    seen = []
    real = pp.orient_gain

    def spy(*a, **k):
        seen.append(k.get("model"))
        return real(*a, **k)
    monkeypatch.setattr(pp, "orient_gain", spy)
    pipeline._gain_cache.clear()
    assert pipeline.gain_for(path, frames, None, print, model=1)[1] == "as is"
    assert pipeline.gain_for(path, frames, None, print, model=2)[1] == "as is"
    assert seen == [1, 2]                            # (two rules: two cache entries)
    assert pipeline.gain_for(path, frames, "flip x", print, model=2)[1] == "flip x"      # recorded: reused
    assert pipeline.gain_for(path, frames, pp.GAIN_UNMATCHED, print, model=2) == (None, pp.GAIN_UNMATCHED)
    assert seen == [1, 2]
    # frames read the other way (another job's flip_y) find their own orientation, not this one's
    assert pipeline.gain_for(path, frames[:, ::-1].copy(), None, print, model=1, flip=True)[1] == "flip y"
    assert seen == [1, 2, 1]
    import os
    with mrcfile.new(path, overwrite=True) as m:    # the gain file written again: read again
        m.set_data(_gain_file(rng, sens, "as is", False, 1))
    t = os.stat(path).st_mtime_ns + 10 ** 9
    os.utime(path, ns=(t, t))
    pipeline.gain_for(path, frames, None, print, model=1)
    assert seen == [1, 2, 1, 1]
    pipeline.gain_for(path, frames, None, print, model=1, owner="another job")      # another job's movies: its own
    assert seen == [1, 2, 1, 1, 1]
    rect = _sensitivity(rng, n + 64, weak=0)[:n]    # a recorded rotation that does not fit these frames' shape
    wide = _movie(rng, rect)
    path2 = str(tmp_path / "gain2.mrc")
    with mrcfile.new(path2) as m:
        m.set_data((1 / rect).astype(np.float32))
    with pytest.raises(ValueError):
        pipeline.gain_for(path2, wide, "rotate 90", print, model=2)
    assert pipeline.gain_for(path2, wide, "rotate 90", lambda *a: None, model=2, refind=True)[1] == "as is"
    assert seen == [1, 2, 1, 1, 1, 2]
    with pytest.raises(ValueError):                  # (what the permissive call found is not the strict call's)
        pipeline.gain_for(path2, wide, "rotate 90", print, model=2)


def test_motionctf_job_stores_its_rule(tmp_path):
    """A new MotionCtf job stores gain_orient_model = GAIN_ORIENT_MODEL (so it keeps this rule after any change)."""
    import inspect
    from celeris import pipeline, tomo_preprocess
    assert "gain_orient_model=pp.GAIN_ORIENT_MODEL" in inspect.getsource(pipeline.motion_job)
    assert inspect.getsource(tomo_preprocess.tomo_motion_job).count("gain_orient_model=pp.GAIN_ORIENT_MODEL") == 2


def test_periodic_subpixel_pattern_is_found():
    """A K2 super-resolution gain and its frames share a 2 x 2 sub-pixel pattern (period 2 px) besides the pixel
    pattern: a null shift that is even in y and x keeps that period's phase and scores like the right gain (EMPIAR-10025
    read z 1.1 with any shifts); prime shifts break it."""
    rng = np.random.default_rng(11)
    n = 512
    cell = 1 + 0.1 * rng.standard_normal((2, 2))                 # the sub-pixel pattern, repeated over the frame
    sens = np.tile(cell, (n // 2, n // 2)) * _sensitivity(rng, n, weak=0)
    frames = _movie(rng, sens, counts=16.0)
    for name in ("as is", "flip y", "rotate 90"):
        g, got = pp.orient_gain(_gain_file(rng, sens, name, False, 1), frames, log=lambda *a: None, return_name=True)
        assert got == name, (name, got)


def test_coarse_blocks_at_low_counts_are_found():
    """A K3 super-resolution-like detector: coarse blocks (8 x 2 sectors, +- 10 %, sharp edges) besides the pixel
    pattern, 2.2 e- / px per movie (EMPIAR-10559). Null shifts of 1/8 - 7/8 of the frame moved the blocks across each
    other and scored like the right gain (z ~3 on the real set); small shifts keep them in place."""
    rng = np.random.default_rng(13)
    n = 512
    blocks = np.kron(1 + 0.1 * rng.standard_normal((2, 8)), np.ones((n // 2, n // 8)))
    sens = blocks * _sensitivity(rng, n, weak=0)
    frames = _movie(rng, sens, counts=2.2)
    for name in ("flip y", "as is", "rotate 180"):
        g, got = pp.orient_gain(_gain_file(rng, sens, name, False, 1), frames, log=lambda *a: None, return_name=True)
        assert got == name, (name, got)


def _residual(sens, g):
    """The detector pattern left after the gain: rms of sens x g relative to its mean (truth known here)."""
    x = sens * (np.ones_like(sens) if g is None else g)
    return float(np.std(x) / np.mean(x))


@pytest.mark.parametrize("kind,seed", [("cells", s) for s in (206, 207, 208, 209)] +
                         [("blocks", s) for s in (301, 302, 303, 304)])
def test_unrelated_structured_gain_never_makes_the_pattern_worse(kind, seed):
    """A movie and an unrelated gain each with their own periodic 2 x 2 cells (8 / 16 %) or 2 x 8
    detector blocks (10 / 20 %) plus independent 1.5 % pixel patterns (512^2, 8 frames, 30 e- / px). The shift null
    accepted such gains that raised the pattern (4.3 -> 11.3 %, 11.5 -> 23.0 %). Whatever the rule decides, the gain
    it applies must leave less detector pattern than none."""
    rng = np.random.default_rng(seed)
    n = 512

    def structure(amp):
        if kind == "cells":
            return np.tile(1 + amp * rng.standard_normal((2, 2)), (n // 2, n // 2))
        return np.kron(1 + amp * rng.standard_normal((2, 8)), np.ones((n // 2, n // 8)))
    a1, a2 = (0.08, 0.16) if kind == "cells" else (0.10, 0.20)
    sens = structure(a1) * (1 + 0.015 * rng.standard_normal((n, n)))
    frames = rng.poisson(30.0 / 8 * sens, (8, n, n)).astype(np.uint8)
    other = structure(a2) * (1 + 0.015 * rng.standard_normal((n, n)))
    g, name = pp.orient_gain((1 / other).astype(np.float32), frames, log=lambda *a: None, return_name=True)
    assert g is None or _residual(sens, g) < _residual(sens, None), (name, _residual(sens, g), _residual(sens, None))


def test_checkerboard_gain_is_found():
    """The true gain of a detector with a checkerboard (0.9 / 1.1) at 16 e- / px - every shift of the
    null kept its phase, so it came out "unmatched". It has to be applied in an orientation of its own phase."""
    rng = np.random.default_rng(17)
    n = 512
    sens = np.tile(np.array([[0.9, 1.1], [1.1, 0.9]]), (n // 2, n // 2))
    frames = rng.poisson(16.0 / 8 * sens, (8, n, n)).astype(np.uint8)
    g, name = pp.orient_gain((1 / sens).astype(np.float32), frames, log=lambda *a: None, return_name=True)
    assert g is not None, name
    assert _residual(sens, g) < 0.01, (name, _residual(sens, g))


@pytest.mark.parametrize("seed", range(100, 106))
def test_tiny_frames_are_not_judged(seed):
    """36^2 frames leave a 4^2 interior; every shifted overlap was empty, the null sd 0 and z
    infinite - 6 of 6 unrelated gains accepted. Too few pixels to judge: no gain."""
    rng = np.random.default_rng(seed)
    n = 36
    frames = rng.poisson(30.0 / 4 * (1 + 0.08 * rng.standard_normal((n, n))), (4, n, n)).astype(np.uint8)
    g, name = pp.orient_gain((1 / (1 + 0.08 * rng.standard_normal((n, n)))).astype(np.float32), frames,
                             log=lambda *a: None, return_name=True)
    assert g is None and name == pp.GAIN_UNMATCHED


def test_empty_or_zero_gain_is_not_judged():
    """An all-zero (or all non-finite) gain left no pixel to judge on and divided by zero.
    Now: not judged, no gain, no error."""
    rng = np.random.default_rng(21)
    n = 256
    frames = _movie(rng, _sensitivity(rng, n, weak=0))
    for bad in (np.zeros((n, n), np.float32), np.full((n, n), np.nan, np.float32)):
        said = []
        g, name = pp.orient_gain(bad, frames, log=said.append, return_name=True)
        assert g is None and name == pp.GAIN_UNMATCHED, said


def test_lead_is_over_every_distinct_orientation():
    """The lead was taken over the first distinct orientation in the choosing part's order
    only; another one judged on the held-out parts could be closer. It is the smallest over all of them. (Seed 5: the
    first distinct one, "as is", leads by 17.5, "rotate 270" by 17.1 - the first lead alone would read 17.5; on EMPIAR-10568
    movies 191 vs 59.)"""
    rng = np.random.default_rng(5)
    n = 512
    sens = _sensitivity(rng, n)
    frames = _movie(rng, sens)
    sc = pp.orientation_scores(_gain_file(rng, sens, "flip y", False, 1), frames)
    assert sc["leads"] and sc["margin_z"] == min(sc["leads"].values())
    assert sc["runner_up"] == min(sc["leads"], key=sc["leads"].get)
    first = next(iter(sc["leads"]))                  # (leads in the choosing part's order: the first-listed runner-up)
    assert sc["margin_z"] < sc["leads"][first]


def test_drop_standard_error_matches_its_spread():
    """The drop's standard error takes each pixel's products as independent, though the deviations
    are from a 33 px local mean and the specimen / pattern correlate neighbours. What matters is the spread of the drop
    over the counting noise, the movie's pattern and specimen fixed: with a specimen (gradient + blobs) and charge
    shared with the next pixel, the per-pixel error is within 0.6 - 1.6 x the drop's spread over 16 noise draws (on the
    nine benchmark sets a jackknife over frames gave 0.6 - 1.3 x it; gain-estimate.md part 3)."""
    rng = np.random.default_rng(31)
    n, frames = 256, 12
    sens = _sensitivity(rng, n, weak=0)
    yy, xx = np.mgrid[:n, :n]
    spec = 1 + 0.15 * xx / n
    for _ in range(12):
        cy, cx, r = rng.uniform(0, n), rng.uniform(0, n), rng.uniform(8, 20)
        spec = spec - 0.08 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    gain = _gain_file(rng, sens, "as is", False, 1)
    drops, ses = [], []
    for k in range(16):
        fr = np.random.default_rng(100 + k).poisson(60.0 / frames * sens * spec, (frames, n, n)).astype(np.float32)
        fr = fr + 0.5 * np.roll(fr, 1, axis=2)          # (each count also seen by the next pixel)
        sc = pp.orientation_scores(gain, fr)
        drops.append(sc["drop"])
        ses.append(sc["drop"] / sc["z"])
    ratio = float(np.mean(ses)) / float(np.std(drops, ddof=1))
    assert 0.6 < ratio < 1.6, ratio


def test_gain_card_says_an_unmatched_gain_was_given(tmp_path):
    """A gain no orientation matched (orientation "unmatched", the window stored with gain ""): the gain card's window
    messages (gaincheck_api.card) say it was given and not applied, as the job's summary does
    (pipeline.fixed_pattern_summary) - not "no gain reference was given"."""
    import json

    from celeris import gainest as ge
    from celeris import pipeline as pl
    from celeris.gaincheck_api import card
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "m0.tif").write_bytes(b"x" * 64)
    (tmp_path / "gain.mrc").write_bytes(b"\0")            # (made: a missing gain is refused on movies that are there)
    imp = prj.import_movies([str(raw / "m0.tif")])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, dose_total=40, figures="none",
                                                   gain=str(tmp_path / "gain.mrc")))
    prj.update_params(mc, gain_orientation=pp.GAIN_UNMATCHED)
    win = dict(t=1.0, movies=20, gain="", orientation=pp.GAIN_UNMATCHED, corrected=None,
               raw=dict(rms_pct=2 * ge.UNCORRECTED_PCT, r=0.9, z=5 * ge.MIN_Z))
    with open(prj.job(mc.id).out(ge.REPORT), "w", encoding="utf-8") as fh:
        json.dump(dict(groups={"64x64": dict(windows=[win])}), fh)
    fp, warning = pl.fixed_pattern_summary(prj.job(mc.id))
    assert warning.startswith("the gain reference matched these movies in no orientation and was not applied")
    msg = card(prj, prj.job(mc.id))["check"]["groups"]["64x64"]["windows"][0]["message"]
    assert msg.startswith("the gain reference matched these movies in no orientation and was not applied"), msg
    assert "no gain reference was given" not in msg
    from celeris.jobs import new_job                  # a CTF refit's card: its source's (it checks no gain itself)
    rj = new_job(prj, "RefitCtf", {"micrographs": mc.id}, {})
    c = card(prj, prj.job(rj.id))
    assert c["job"] == mc.name and c["orientation"] == pp.GAIN_UNMATCHED and c["check"]["groups"]


def test_split_parts_gain_orientations_merged_with_a_warning():
    """movie_parts: each cluster part of a MotionCtf job without a recorded orientation decides it on its own first
    movie; the finishing part's merge (cluster.merged_gain_orientation) records one value and, when the parts
    disagree, keeps each part's and warns instead of keeping whichever part finished."""
    from celeris.cluster import merged_gain_orientation
    assert merged_gain_orientation({"part00": None, "part01": None}) == ({}, "")
    assert merged_gain_orientation({"part00": "flip y", "part01": "flip y", "part02": None}) == (
        dict(gain_orientation="flip y"), "")
    got, warn = merged_gain_orientation({"part01": pp.GAIN_UNMATCHED, "part00": "flip y", "part02": "flip y"})
    assert got == dict(gain_orientation="flip y", gain_orientation_parts={"part00": "flip y", "part01": pp.GAIN_UNMATCHED,
                                                                          "part02": "flip y"})
    assert "part01: unmatched" in warn and "different gain orientations" in warn
    got, warn = merged_gain_orientation({"part01": "rotate 90", "part00": "as is"})      # a tie: the first part's
    assert got["gain_orientation"] == "as is" and warn


def _scores_recomputed(gain, frames):
    """orientation_scores as it was before its repeated work was kept: every orientation's gain
    made again from the file, the products without the gain and the best orientation's products made again for every
    competitor. The reference for test_kept_work_gives_the_same_scores."""
    import torch

    from celeris import gainest as ge
    dev = gpu.exact_device(gpu.default())
    shape = tuple(np.shape(frames)[-2:])
    hot, _, s = pp.frame_defects(frames, None, dev, want_sum=True)
    good = torch.isfinite(s) & ~hot & ge.interior(shape, dev=dev)
    S = {k: pp._frame_sum(frames[k::3], dev) for k in range(3)}
    dC = pp._clipped(ge.rel_dev(S[0], good), good)
    raw = np.nan_to_num(np.asarray(gain, np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def oriented(name):
        g = pp.oriented_gain(raw, name, shape)
        if g is None:
            return None
        G = torch.as_tensor(g, device=dev)
        ok = good & (G > 0)
        return G, ok, pp._clipped(ge.rel_dev(G, ok), ok)
    scores = []
    for inv in ("", ", inverted"):
        for name in pp.GAIN_ORIENT:
            o = oriented(name + inv)
            if o is not None:
                scores.append((name + inv, -pp._cov(o[2], dC, o[1])))
    scores.sort(key=lambda t: -t[1])
    G1, ok1, d1 = oriented(scores[0][0])
    pb, pa = pp.held_out_products(S[1], S[2], G1, ok1)
    q = torch.where(ok1, pb - pa, torch.zeros_like(pb))
    drop, sd = pp._mean_se(q, ok1)
    before = float(pb[ok1].mean())
    z = drop / sd if sd > 0 else 0.0
    v1 = pp._cov(d1, d1, ok1)
    margin, runner, leads = float("inf"), None, {}
    for name, _ in scores[1:]:
        G2, ok2, d2 = oriented(name)
        keep = ok1 & ok2
        diff = torch.where(keep, d1 - d2, torch.zeros_like(d1))
        if pp._cov(diff, diff, keep) < pp.ORIENT_SAME * v1:
            continue
        _, pa2 = pp.held_out_products(S[1], S[2], G2, keep)
        _, pa1 = pp.held_out_products(S[1], S[2], G1, keep)
        w = torch.where(keep, pa2 - pa1, torch.zeros_like(pa1))
        m, sw = pp._mean_se(w, keep)
        leads[name] = m / sw if sw > 0 else 0.0
        if leads[name] < margin:
            margin, runner = leads[name], name
    return dict(scores=scores, z=z, margin_z=margin, runner_up=runner, drop=drop, before=before, leads=leads)


@pytest.mark.parametrize("defects", [False, True])
def test_kept_work_gives_the_same_scores(monkeypatch, defects):
    """orientation_scores keeps work it repeated (a 4k K2 frame: 165 s on the CPU, 31 calls of held_out_products, each
    four local means in float64): the inverted gain made once, the products without the gain only for the best
    orientation, the best one's products on its own pixels reused for every competitor positive wherever it is. The
    scores, z, leads and runner-up are the same numbers, bit for bit - for a clean gain and for one with defect pixels
    (zeros: a competitor's pixels then differ from the best one's and its products are made again) - with fewer than
    half the local means."""
    from celeris import gainest as ge
    rng = np.random.default_rng(41)
    n = 256
    sens = _sensitivity(rng, n)
    frames = _movie(rng, sens, counts=20.0, frames=9)
    gain = _gain_file(rng, sens, "rotate 90", False, 1)
    if defects:                                       # a block of dead file pixels off the diagonal: other orientations
        gain[10:30, 200:240] = 0.0                    # put it elsewhere
    want = _scores_recomputed(gain, frames)
    calls = []
    real = ge.rel_dev
    monkeypatch.setattr(ge, "rel_dev", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    got = pp.orientation_scores(gain, frames)
    for k, v in want.items():
        assert got[k] == v, k
    assert got["scores"][0][0] == "rotate 90" and len(want["leads"]) >= 10
    assert len(calls) < (110 if defects else 80), len(calls)     # (as it was: 157)


def _defect_columns_case(rng, n=1024, cols=(600, 601, 602, 603), with_columns=True, stored="as is"):
    """A movie at ~30 e- / px (8 frames) whose detector has four adjacent columns at 0.65 of the others and a weak
    pixel pattern (0.5 %), and a gain file of 1 / sensitivity with 6 % estimation noise of its own: multiplying by it
    adds more pixel pattern than it takes away, so orient_gain does not apply it (a Falcon 4 EER gain on its movies,
    EMPIAR-13097: -1.9 % rms, z -98.5), while its defect map (the four columns, _gain_lines) is the detector's.
    with_columns False: the movie's detector has no such columns (another detector's gain map)."""
    sens = 1 + 0.005 * rng.standard_normal((n, n))
    gsens = sens.copy()
    gsens[:, list(cols)] *= 0.65
    if with_columns:
        sens = gsens
    frames = rng.poisson(30.0 / 8 * sens, (8, n, n)).astype(np.uint8)
    g = (1 / gsens) * (1 + 0.06 * rng.standard_normal((n, n)))
    return frames, np.ascontiguousarray(pp.GAIN_ORIENT[INVERSE[stored]](g)).astype(np.float32)


@pytest.mark.parametrize("stored, same", [("as is", ("as is", "flip y")), ("flip x", ("flip x", "rotate 180"))])
def test_unmatched_gain_still_replaces_its_defect_columns(stored, same):
    """A gain whose correction matches no orientation (not applied) still gives its defect map when the movies show
    it: the name says so (GAIN_DEFECTS_ONLY, the orientation), the gain returned is ones with 0 at the defect columns
    (frame_defects replaces those pixels; nothing is multiplied), every reader gets the same from the name
    (oriented_gain, pipeline._gain_for), and the micrograph's column profile is flat there - without it the four
    columns stay ~35 % low (issue: EMPIAR-13097, columns 2619 - 2622 in every micrograph)."""
    from celeris import pipeline
    rng = np.random.default_rng(81)
    frames, gain = _defect_columns_case(rng, stored=stored)
    sc = pp.orientation_scores(gain, frames)
    assert sc["z"] < pp.ORIENT_Z, sc["z"]                      # the multiplicative gain is not applied ...
    said = []
    g, name = pp.orient_gain(gain, frames, log=said.append, return_name=True)
    part = pp.partial_gain(name)
    assert part and part[0] in same and part[1:] == (False, False), (name, said)   # (no line structure besides them)
    assert pp.gain_unmatched(name) and pp.gain_unmatched(pp.GAIN_UNMATCHED) and not pp.gain_unmatched("as is")
    assert any("not applied" in x for x in said) and any("defect map matches" in x for x in said), said
    zero = g == 0
    assert set(np.flatnonzero(zero[200:-200].all(0))) == {600, 601, 602, 603}, np.flatnonzero(zero.any(0))[:20]
    assert zero.mean() < 0.01 and np.all(g[~zero] == 1.0)
    np.testing.assert_array_equal(pp.oriented_gain(gain, name, frames.shape[-2:]), g)
    with pytest.MonkeyPatch.context() as mp:                  # (a reader - Polish - reading the file by the name)
        mp.setattr(pp, "read_gain", lambda path: gain)
        pipeline._gain_cache.clear()
        got, nm = pipeline._gain_for(("y", name, frames.shape[-2:]), "y", frames, name, print)
    assert nm == name
    np.testing.assert_array_equal(got, g)

    def column_dev(gg):
        s = np.asarray(pp.motion_correct(frames, gg, 1.0, 3.75, bin=1, patches=0).sum.cpu(), np.float64)
        c = s[100:-100].mean(0)[100:-100]
        return float(np.abs(c / np.median(c) - 1).max())
    assert column_dev(None) > 0.25                            # the columns, uncorrected
    assert column_dev(g) < 0.05, column_dev(g)                # replaced


def test_unmatched_gain_defects_the_movies_do_not_show_are_not_used():
    """The same gain on a detector without those columns: its defect map matches no orientation either - no gain."""
    rng = np.random.default_rng(82)
    frames, gain = _defect_columns_case(rng, with_columns=False)
    said = []
    g, name = pp.orient_gain(gain, frames, log=said.append, return_name=True)
    assert g is None and name == pp.GAIN_UNMATCHED, (name, said)
    assert any("does not clearly match" in x for x in said), said


def test_defect_maps_too_small_or_too_large_or_flat_frames_are_not_used():
    """A gain with a few scattered defect pixels (fewer than DEFECT_ORIENT_MIN_PIXELS judged: a squared deviation is
    skewed, one pixel on a chance 3 sd fluctuation alone would read z 5.7), one whose defects cover more than
    DEFECT_ORIENT_MAX_SHARE of the pixels, and frames without pixel-to-pixel variation: no defect map is used."""
    rng = np.random.default_rng(83)
    n = 512
    frames = rng.poisson(30.0 / 8, (8, n, n)).astype(np.uint8)
    few = (1 + 0.06 * rng.standard_normal((n, n))).astype(np.float32)
    few[rng.integers(20, n - 20, 40), rng.integers(20, n - 20, 40)] = 0.0       # 40 dead pixels
    dc = pp.defect_orientation(few, frames)
    assert dc["name"] is None and "fewer than" in dc["reason"], dc
    many = (1 + 0.06 * rng.standard_normal((n, n))).astype(np.float32)
    many[:, 100:120] = 0.0                                                       # 20 of 512 columns: 3.9 %
    dc = pp.defect_orientation(many, frames)
    assert dc["name"] is None and "of the pixels" in dc["reason"], dc
    flat = np.full((8, n, n), 4, np.uint8)
    dc = pp.defect_orientation(many, flat)
    assert dc["name"] is None and dc["reason"], dc
    for gain in (few, many):
        assert pp.orient_gain(gain, frames, log=lambda *a: None, return_name=True) == (None, pp.GAIN_UNMATCHED)


def test_unmatched_gain_corrects_the_weak_columns_its_profile_shows():
    """Beside two dead and two bright columns (the defect map), four columns at 0.96 and a 1 % column pattern over the
    detector, which the gain's column profile describes while its 6 % pixel noise keeps the gain itself out: the
    column profile passes line_scores ("unmatched, defects + columns"), the row profile (none in the detector) does
    not, and the micrograph's column pattern is flat - with the defects alone the 0.96 columns stay 4 % low (EMPIAR-
    13097's gain: columns 2617-2618 / 2623-2624, 2.3 - 3.8 % low beside its defect columns)."""
    rng = np.random.default_rng(84)
    n = 1024
    col = 1 + 0.01 * rng.standard_normal(n)
    col[[598, 599, 604, 605]] = 0.96
    col[[600, 603]] = 1.4
    col[[601, 602]] = 0.25
    sens = col[None, :] * (1 + 0.005 * rng.standard_normal((n, n)))
    frames = rng.poisson(30.0 / 8 * sens, (8, n, n)).astype(np.uint8)
    gain = ((1 / sens) * (1 + 0.06 * rng.standard_normal((n, n)))).astype(np.float32)
    assert pp.orientation_scores(gain, frames)["z"] < pp.ORIENT_Z
    said = []
    g, name = pp.orient_gain(gain, frames, log=said.append, return_name=True)
    part = pp.partial_gain(name)
    assert part and part[0] in ("as is", "flip y") and part[1:] == (True, False), (name, said)
    np.testing.assert_array_equal(pp.oriented_gain(gain, name, frames.shape[-2:]), g)
    assert set(np.flatnonzero((g == 0)[200:-200].all(0))) == {600, 601, 602, 603}

    def cols(gg):                                    # the corrected frame sum before alignment (a flat specimen
        m = pp.frame_defects(frames, gg, gpu.default())[0].cpu().numpy()     # aligns on noise: sub-pixel shifts would
        s = frames.sum(0).astype(np.float64) * np.where(gg > 0, gg, 1.0)     # smear two-column dips)
        s[m] = s[~m].mean()
        c = s[100:-100].mean(0)
        return c / np.median(c[100:-100]) - 1
    alone = cols(pp.oriented_gain(gain, pp.GAIN_DEFECTS_ONLY + " " + part[0], frames.shape[-2:]))
    both = cols(g)
    assert np.abs(alone[[598, 599, 604, 605]]).min() > 0.03, alone[595:609]
    assert np.abs(both[[598, 599, 604, 605]]).max() < 0.015, both[595:609]
    floor = 1 / np.sqrt(frames.sum(0)[100:-100].sum(0).mean())     # a column mean's counting noise (0.64 %)
    assert both[100:-100].std() < 1.25 * floor < alone[100:-100].std(), (floor, both[100:-100].std(),
                                                                         alone[100:-100].std())


def _lines_case(rng, col_movie, col_gain, n=1024):
    """Frames through a detector whose column sensitivities are col_movie (n,) and a gain of 1 / col_gain with a 0.5 %
    pixel pattern and 6 % estimation noise of its own (refused: it adds pixel pattern)."""
    pix = 1 + 0.005 * rng.standard_normal((n, n))
    frames = rng.poisson(30.0 / 8 * col_movie[None, :] * pix, (8, n, n)).astype(np.uint8)
    gain = (1 / (col_gain[None, :] * pix)) * (1 + 0.06 * rng.standard_normal((n, n)))
    return frames, gain.astype(np.float32)


def _with_defects(col):
    col = col.copy()
    col[[600, 603]] = 1.4
    col[[601, 602]] = 0.25
    return col


@pytest.mark.parametrize("axis", ["columns", "rows"])
def test_four_weak_lines_beside_the_defects_alone_are_corrected(axis):
    """Only four lines at 0.96 beside the defect lines, no pattern elsewhere: the matched filter finds the profile (a
    mean drop over all lines would not: four lines in a thousand), columns and rows alike, and the corrected frame sum
    is flat there."""
    rng = np.random.default_rng(85)
    col = np.ones(1024)
    col[[598, 599, 604, 605]] = 0.96
    col = _with_defects(col)
    frames, gain = _lines_case(rng, col, col)
    if axis == "rows":
        frames, gain = np.ascontiguousarray(frames.transpose(0, 2, 1)), np.ascontiguousarray(gain.T)
    said = []
    g, name = pp.orient_gain(gain, frames, log=said.append, return_name=True)
    part = pp.partial_gain(name)
    assert part and part[1:] == ((True, False) if axis == "columns" else (False, True)), (name, said)
    m = pp.frame_defects(frames, g, gpu.default())[0].cpu().numpy()
    s = frames.sum(0).astype(np.float64) * np.where(g > 0, g, 1.0)
    s[m] = s[~m].mean()
    c = (s[100:-100].mean(0) if axis == "columns" else s[:, 100:-100].mean(1))
    c = c / np.median(c) - 1
    assert np.abs(c[[598, 599, 604, 605]]).max() < 0.025, c[595:609]    # (4 % uncorrected; a line's noise 0.64 %)


def test_an_unrelated_line_profile_beside_a_matching_defect_map_is_not_applied():
    """The gain's defect columns are the detector's, its 1 % column pattern is not (another flat field's): the defect
    map is used, the column profile is not (the matched filter scores about 0), nor the row profile."""
    rng = np.random.default_rng(86)
    frames, gain = _lines_case(rng, _with_defects(1 + 0.01 * rng.standard_normal(1024)),
                               _with_defects(1 + 0.01 * rng.standard_normal(1024)))
    said = []
    g, name = pp.orient_gain(gain, frames, log=said.append, return_name=True)
    part = pp.partial_gain(name)
    assert part and part[0] in ("as is", "flip y") and part[1:] == (False, False), (name, said)
    ls = pp.line_scores(pp.oriented_gain(gain, part[0], frames.shape[-2:]), frames)
    assert abs(ls["z_columns"]) < pp.ORIENT_Z and abs(ls["z_rows"]) < pp.ORIENT_Z, ls


def test_a_profile_that_overcorrects_is_vetoed_by_the_drop():
    """The gain's four weak columns at 0.85 where the detector's are at 0.96 (another session's gain, below the
    defect-line factor): the matched filter finds them (z >= ORIENT_Z) but the frames would be worse with them (+13 %
    where they were -4 %): the line pattern of the frame parts does not drop, and the profile is not applied."""
    rng = np.random.default_rng(87)
    movie, gain_col = np.ones(1024), np.ones(1024)
    movie[[598, 599, 604, 605]], gain_col[[598, 599, 604, 605]] = 0.96, 0.85
    frames, gain = _lines_case(rng, _with_defects(movie), _with_defects(gain_col))
    g, name = pp.orient_gain(gain, frames, log=lambda *a: None, return_name=True)
    part = pp.partial_gain(name)
    assert part and part[1:] == (False, False), name
    ls = pp.line_scores(pp.oriented_gain(gain, part[0], frames.shape[-2:]), frames)
    assert ls["z_columns"] >= pp.ORIENT_Z and ls["drop_columns"] <= 0 and ls["columns"] <= 0, ls


@pytest.mark.parametrize("fails, message", [(("line_scores",), "CUDA out of memory. Tried to allocate 2.00 GiB"),
                                            (("defect_orientation", "line_scores"), "CUDA out of memory"),
                                            (("line_scores",), "")])
def test_defect_checks_out_of_gpu_memory_are_made_on_the_cpu(monkeypatch, fails, message):
    """The defect map check and the line profile check of a refused gain each run out of GPU memory (here a stand-in
    device that raises it): each is made again on the CPU and the result is the CPU's - a line profile check on the
    GPU after the defect map had fallen back to the CPU raised the error out of the job before. An error without a
    message is said too (its log line must not raise in place of the retry)."""
    from celeris import gpu as g_
    frames, gain = _defect_columns_case(np.random.default_rng(81))     # (as test_unmatched_gain_still_replaces_...)
    want = pp._defects_alone(gain, frames, "cpu", lambda *a: None)
    assert pp.partial_gain(want[1]), want[1]
    is_gpu = g_.is_gpu
    monkeypatch.setattr(g_, "is_gpu", lambda d: d == "stand-in gpu" or is_gpu(d))
    calls = []

    def short_of_memory(name):
        real = getattr(pp, name)

        def f(*a, **k):
            dev = a[2] if len(a) > 2 else k.get("dev")
            calls.append((name, dev))
            if dev == "stand-in gpu" and name in fails:
                raise g_.OutOfMemoryError(message)
            return real(*a[:2], "cpu", *a[3:], **{k_: v for k_, v in k.items() if k_ != "dev"})
        return f
    for name in ("defect_orientation", "line_scores"):
        monkeypatch.setattr(pp, name, short_of_memory(name))
    said = []
    g, name, _ = pp._defects_alone(gain, frames, "stand-in gpu", said.append)
    assert name == want[1]
    np.testing.assert_array_equal(g, want[0])
    assert [c for c in calls if c[1] == "cpu"] == [(n, "cpu") for n in ("defect_orientation", "line_scores") if n in fails]
    assert sum("ran out of GPU memory" in x and "judged on the CPU" in x for x in said) == len(fails), said


def test_one_warning_says_what_was_applied_after_the_decision():
    """A refused gain is warned about once, after the defect map check, and the warning says what is done: with a
    matching defect map, that the pixel correction is left out and those pixels are replaced (never "the gain is not
    applied", which it was in part); with none, that the gain is not applied. The docstring of orient_gain names both
    outcomes."""
    for seed, with_columns in ((81, True), (82, False)):
        frames, gain = _defect_columns_case(np.random.default_rng(seed), with_columns=with_columns)
        said = []
        g, name = pp.orient_gain(gain, frames, log=said.append, return_name=True)
        warned = [x for x in said if "warning" in x]
        assert len(warned) == 1, said
        if with_columns:
            assert pp.partial_gain(name) and g is not None, name
            assert "pixel correction is not applied" in warned[0] and "defect map matches" in warned[0], warned
            assert "pixels are replaced in every frame" in warned[0] and "gain is not applied" not in warned[0], warned
        else:
            assert g is None and name == pp.GAIN_UNMATCHED, name
            assert "the gain is not applied" in warned[0] and "does not clearly match them either" in warned[0], warned
    doc = " ".join(pp.orient_gain.__doc__.split())
    assert "GAIN_DEFECTS_ONLY" in doc and "(None, GAIN_UNMATCHED)" in doc


@pytest.mark.parametrize("shape, dead", [((512, 640), False), ((511, 641), True)])
def test_line_profiles_of_a_gain_repeated_2x2_are_shrunk_by_its_own_noise(shape, dead):
    """A physical-pixel gain for super-resolution / upsampled frames is repeated 2 x 2 (_gain_to_shape): its even and
    odd pixels are equal in pairs, so the even / odd halves gave no noise and no factor was shrunk (a pure-noise gain:
    ~94 % of the factors changed, ~30 % without the repeat). Its halves are now the gain file's own even and odd
    pixels: about as many factors change as on the gain itself, the same noise, and a real line keeps its factor -
    also with an odd number of the file's lines (one half a pair more) and dead pixels (gain_defects' mask)."""
    rng = np.random.default_rng(89)
    g = (1 + 0.05 * rng.standard_normal(shape)).astype(np.float32)             # pixel noise only: no line in it
    g[:, 300] *= 0.9                                                           # ... but one column at x0.9
    if dead:
        g[rng.integers(0, shape[0], 300), rng.integers(0, shape[1], 300)] = 0.0
    rep = pp._gain_to_shape(g, (2 * shape[0], 2 * shape[1]))                  # (what oriented_gain hands out)
    fc, fr = pp.line_profiles(g)
    fc2, fr2 = pp.line_profiles(rep)
    for f, f2 in ((np.delete(fc, 300), np.delete(fc2, [600, 601])), (fr, fr2)):
        share, share2 = float(np.mean(f != 1)), float(np.mean(f2 != 1))
        assert share < 0.45 and share2 < 0.45 and abs(share2 - share) < 0.12, (share, share2)
        assert np.abs(f2 - 1).max() < 3 * np.abs(f - 1).max() + 1e-6
    assert abs(fc[300] - 0.9) < 0.01 and np.abs(fc2[600:602] - 0.9).max() < 0.01, (fc[300], fc2[600:602])
    assert pp._repeated_2x2(rep) and not pp._repeated_2x2(g)
    assert np.array_equal(rep, np.repeat(np.repeat(g, 2, 0), 2, 1))
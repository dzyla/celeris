# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Progressive engine (tomo_engines; CPU): the aretomo pass control and the whole-image search window; engine auto
running progressive as one more candidate only on series without gold beads (settings version 4), older jobs not."""
import numpy as np
import torch

from celeris import tomo_align as ta
from celeris import tomo_engines as te
from celeris.tomo_io import tilt_matrices


def _scripted(moves):
    """run_pass that adds 1 to every shift each pass and reports the scripted largest move."""
    it = iter(moves)

    def run(sh):
        return sh + 1.0, next(it)
    return run


def test_aretomo_control_keeps_the_first_pass_and_undoes_a_growing_one():
    sh, moves = te.run_passes(_scripted([50.0, 10.0, 12.0, 1.0]), np.zeros((3, 2)), "aretomo")
    assert moves == [50.0, 10.0, 12.0]                 # pass 3 grew: undone, the matching ends
    assert np.allclose(sh, 2.0)                         # passes 1 and 2 kept
    sh, moves = te.run_passes(_scripted([0.5, 30.0]), np.zeros((3, 2)), "aretomo")
    assert moves == [0.5, 30.0] and np.allclose(sh, 1.0)   # the first pass is never a stop, its result is kept


def test_aretomo_control_stops_under_two_pixels():
    sh, moves = te.run_passes(_scripted([30.0, 1.5, 0.1]), np.zeros((2, 2)), "aretomo")
    assert moves == [30.0, 1.5] and np.allclose(sh, 2.0)
    sh, moves = te.run_passes(_scripted([5.0] * 20), np.zeros((2, 2)), "aretomo", iters=4)
    assert moves == [5.0] * 4 and np.allclose(sh, 4.0)


def test_settle_control_is_unchanged():
    sh, moves = te.run_passes(_scripted([50.0, 60.0, 0.4, 9.0]), np.zeros((2, 2)), "settle")
    assert moves == [50.0, 60.0, 0.4] and np.allclose(sh, 3.0)   # every pass kept until under half a pixel


def _texture(h, w, seed=0):
    x = torch.tensor(np.random.default_rng(seed).normal(size=(h, w)), dtype=torch.float32)
    g = torch.exp(-torch.fft.rfftfreq(w)[None, :] ** 2 * 400 - torch.fft.fftfreq(h)[:, None] ** 2 * 400)
    return torch.fft.irfft2(torch.fft.rfft2(x) * g, s=(h, w))


def test_whole_image_window_finds_a_shift_the_200_A_window_cannot():
    ref = _texture(96, 128)
    img = torch.roll(ref, shifts=(-25, 40), dims=(0, 1))       # 400 Å / -250 Å at 10 Å
    edge = ta.soft_window(96, 128, 0.08, "cpu")
    assert te.search_window((96, 128), 10.0, "settle", 200.0) == (20, 20)
    assert te.search_window((96, 128), 10.0, "aretomo") == (43, 57)
    d = te._match_whitened(ref, img, edge, te.PROG_BFACTOR, te.search_window((96, 128), 10.0, "aretomo"))
    assert d is not None and np.allclose(d, [40.0, -25.0], atol=0.5)
    d = te._match_whitened(ref, img, edge, te.PROG_BFACTOR, te.search_window((96, 128), 10.0, "settle", 200.0))
    assert d is None or not np.allclose(d, [40.0, -25.0], atol=2.0)


# ---- engine auto: progressive as one more candidate on series without gold beads (settings version 4)
TILTS = np.arange(-45, 46, 5.0)
PSI = 85.0


def _series():
    from tomo_sim import phantom, tilt_series
    vol, _ = phantom((30, 96, 96), n_beads=0, n_blobs=150, seed=0)
    sh = np.random.default_rng(3).normal(0, 20, (len(TILTS), 2))
    ims, _ = tilt_series(vol, 10.0, TILTS, PSI, sh, (100, 100), noise=0.5)
    return list(ims), sh


def _result(method, sh):
    T = len(TILTS)
    return ta.AlignResult(PSI, np.asarray(sh, float).copy(), np.zeros((0, 3)), np.zeros((0, 5)), np.zeros(0),
                          np.zeros(0, bool), np.zeros(T), np.asarray(sh, float).copy(),
                          dict(method=method, landmarks=0, seconds=0.0), np.full(T, PSI), TILTS.copy())


def _stubbed(monkeypatch, sh, gold, gold_tracks=True):
    """Bead check, gold / patch alignments and the progressive engine replaced by stubs (the geometry is the truth):
    which engines run_engines runs is what is tested. gold: the bead check finds beads; gold_tracks False: tracking
    them fails (ValueError), as on a series whose beads are too few to follow."""
    calls = []
    monkeypatch.setattr(ta, "bead_evidence", lambda *a, **k: dict(n_strong=59 if gold else 1, ncc=0.96 if gold else 0.6,
                                                                   z=20.0, blobs=60))

    def fake_align(images, apix, tilt, psi0, s, device=None, log=None, slopes=None, hand=-1.0, _landmark_cache=None):
        if gold and s.fiducial_nm > 0 and not gold_tracks:
            raise ValueError("tilt-series alignment failed: 1 landmarks left after tracking")
        return _result("fiducials" if (gold and s.fiducial_nm > 0) else "patches", sh)

    def fake_prog(images, apix, tilt, psi0, s, dev=None, log=None, base=None):
        calls.append((s.prog_control, s.prog_reslab))
        return _result("progressive", sh)
    monkeypatch.setattr(ta, "align_tilt_series", fake_align)
    monkeypatch.setattr(te, "align_by_progressive", fake_prog)
    return calls


def test_auto_runs_progressive_as_a_candidate_without_gold(monkeypatch):
    from dataclasses import replace
    ims, sh = _series()
    calls = _stubbed(monkeypatch, sh, gold=False)
    s = ta.TomoAlignSettings(apix=10.0, thickness_a=600.0, auto_engines=("contours",))
    best, table = te.run_engines(ims, 10.0, TILTS, PSI, s, "cpu", image_shape=(100, 100))
    assert set(table) == {"contours", "progressive"} and calls == [("aretomo", True)]
    assert best.info["engine"] in table                      # the referee chose between them
    calls.clear()                                            # switched off (as older jobs are): not run
    _, table = te.run_engines(ims, 10.0, TILTS, PSI, replace(s, auto_progressive=False), "cpu", image_shape=(100, 100))
    assert set(table) == {"contours"} and calls == []


def test_auto_with_gold_does_not_run_progressive(monkeypatch):
    ims, sh = _series()
    calls = _stubbed(monkeypatch, sh, gold=True)
    s = ta.TomoAlignSettings(apix=10.0, thickness_a=600.0, auto_engines=("gold", "contours"))
    _, table = te.run_engines(ims, 10.0, TILTS, PSI, s, "cpu", image_shape=(100, 100))
    assert "gold" in table and "progressive" not in table and calls == []


def test_beads_found_keep_progressive_out_whatever_the_engines(monkeypatch):
    """The bead check, not the engines run or their success, decides: beads found -> progressive is no candidate when
    gold is not among the engines, when tracking the gold fails, when progressive is listed, or forced."""
    ims, sh = _series()
    base = dict(apix=10.0, thickness_a=600.0)
    for kw, gold_tracks in ((dict(auto_engines=("contours",)), True),                      # gold never tracked
                            (dict(auto_engines=("gold", "contours")), False),              # gold tracking fails
                            (dict(auto_engines=("contours", "progressive")), True),        # listed explicitly
                            (dict(engine="progressive", auto_engines=("contours",)), False)):   # forced, gold fails
        calls = _stubbed(monkeypatch, sh, gold=True, gold_tracks=gold_tracks)
        best, table = te.run_engines(ims, 10.0, TILTS, PSI, ta.TomoAlignSettings(**base, **kw), "cpu",
                                     image_shape=(100, 100))
        assert calls == [] and "progressive" not in table, kw
        assert best.info["bead_check"]["found"] is True and "contours" in table
    # fiducial_nm 0 (patches asked for) on a gold series: the check at bead_seeds_nm still finds the beads
    calls = _stubbed(monkeypatch, sh, gold=True)
    _, table = te.run_engines(ims, 10.0, TILTS, PSI, ta.TomoAlignSettings(**base, fiducial_nm=0.0,
                                                                         auto_engines=("contours",)),
                              "cpu", image_shape=(100, 100))
    assert calls == [] and "progressive" not in table
    # no beads: the candidate runs, also when listed or forced
    for kw in (dict(auto_engines=("contours",)), dict(auto_engines=("contours", "progressive")),
               dict(engine="progressive")):
        calls = _stubbed(monkeypatch, sh, gold=False)
        _, table = te.run_engines(ims, 10.0, TILTS, PSI, ta.TomoAlignSettings(**base, **kw), "cpu",
                                  image_shape=(100, 100))
        assert calls == [("aretomo", True)] and "progressive" in table, kw


def test_version_4_gate_does_not_depend_on_auto_progressive(monkeypatch):
    """A version-4 job with auto_progressive off still never runs progressive on a gold series: forced with
    fiducial_nm 0 (beads found at bead_seeds_nm) or listed; with no beads the forced engine runs."""
    ims, sh = _series()
    base = dict(apix=10.0, thickness_a=600.0, auto_progressive=False)
    for kw in (dict(engine="progressive", fiducial_nm=0.0), dict(engine="progressive"),
               dict(auto_engines=("contours", "progressive"))):
        calls = _stubbed(monkeypatch, sh, gold=True, gold_tracks=False)
        best, table = te.run_engines(ims, 10.0, TILTS, PSI, ta.TomoAlignSettings(**base, **kw), "cpu",
                                     image_shape=(100, 100))
        assert calls == [] and "progressive" not in table and best.info["bead_check"]["found"], kw
    calls = _stubbed(monkeypatch, sh, gold=False)
    _, table = te.run_engines(ims, 10.0, TILTS, PSI, ta.TomoAlignSettings(**base, engine="progressive", fiducial_nm=0.0),
                              "cpu", image_shape=(100, 100))
    assert calls == [("aretomo", True)] and "progressive" in table


def _bead_pattern(monkeypatch, ims, pattern):
    """bead_evidence stub: the n-th image looked at shows gold when pattern[n] is True; returns the images looked at."""
    seen = []

    def ev(img, *a, **k):
        seen.append(next(i for i, x in enumerate(ims) if x is img))
        hit = pattern[len(seen) - 1]
        return dict(n_strong=40 if hit else 0, ncc=0.95 if hit else 0.0, z=10.0, blobs=50)
    monkeypatch.setattr(ta, "bead_evidence", ev)
    return seen


def test_bead_check_takes_two_of_three_tilts_near_zero(monkeypatch):
    """Gold = beads on 2 of the 3 tilts nearest 0 deg, nearest first: a blank tilt nearest 0 deg no longer hides
    them, and one tilt alone (a false hit) does not make a series gold; the check stops once the answer is settled."""
    ims, _ = _series()
    order = list(np.argsort(np.abs(TILTS), kind="stable"))
    s = ta.TomoAlignSettings(fiducial_nm=10.0)
    assert te.BEAD_CHECK_TILTS == 3 and te.BEAD_CHECK_HITS == 2
    for pattern, found, n in (((False, True, True), True, 3),     # blank nearest image: found from the next two
                              ((True, True, False), True, 2),     # stops after two hits
                              ((False, False, True), False, 2),   # two misses settle it: not looked further
                              ((False, True, False), False, 3),   # one hit (EMPIAR-11983 TS_094's -6 deg) is no gold
                              ((True, False, False), False, 3)):
        seen = _bead_pattern(monkeypatch, ims, pattern)
        b = te.beads_on_series(ims, 10.0, TILTS, s)
        assert b["found"] is found and seen == order[:n], pattern
    seen = _bead_pattern(monkeypatch, ims[:1], (True,))     # a single tilt: one hit is enough
    assert te.beads_on_series(ims[:1], 10.0, TILTS[:1], s)["found"] and len(seen) == 1
    assert te.beads_on_series(ims, 10.0, TILTS, ta.TomoAlignSettings(fiducial_nm=10.0, find_beads=False))["found"]
    assert not te.beads_on_series(ims, 10.0, TILTS, ta.TomoAlignSettings(fiducial_nm=0.0, bead_seeds_nm=0.0))["found"]


def test_gold_found_in_one_round_stays_gold_in_the_next(monkeypatch):
    """Rejection rounds call run_engines again on fewer tilts: beads seen at 0 and -3 deg block progressive; with the
    -3 deg tilt left out the next check alone would say no gold (a stub case) - the earlier result carried over
    keeps progressive out, also with auto_progressive off and progressive forced; without it, it would run."""
    ims, sh = _series()
    calls = _stubbed(monkeypatch, sh, gold=False)
    t_hit = {0.0, -5.0}                                  # the beads show on these two tilts only
    by_id = {id(x): float(t) for x, t in zip(ims, TILTS)}
    monkeypatch.setattr(ta, "bead_evidence", lambda img, *a, **k: dict(
        n_strong=40 if by_id[id(img)] in t_hit else 0, ncc=0.95 if by_id[id(img)] in t_hit else 0.0, z=10.0, blobs=50))
    for kw in (dict(), dict(engine="progressive", auto_progressive=False)):
        s = ta.TomoAlignSettings(apix=10.0, thickness_a=600.0, auto_engines=("contours",), **kw)
        best, table = te.run_engines(ims, 10.0, TILTS, PSI, s, "cpu", image_shape=(100, 100))
        assert best.info["bead_check"]["found"] and "progressive" not in table and calls == []
        keep = TILTS != -5.0                             # round 2: the -5 deg tilt left out
        sub_ims = [x for x, k in zip(ims, keep) if k]
        _, table2 = te.run_engines(sub_ims, 10.0, TILTS[keep], PSI, s, "cpu", image_shape=(100, 100),
                                   beads=best.info["bead_check"])
        assert "progressive" not in table2 and calls == [], kw
        assert not te.beads_on_series(sub_ims, 10.0, TILTS[keep], s)["found"]    # what a fresh check would say
        _, table3 = te.run_engines(sub_ims, 10.0, TILTS[keep], PSI, s, "cpu", image_shape=(100, 100))
        assert "progressive" in table3 and len(calls) == 1
        calls.clear()


def test_jobs_before_version_4_keep_the_old_gate(monkeypatch):
    """bead_gate and auto_progressive off (settings of versions 1-3): progressive listed in auto_engines runs as before,
    also on a gold series (the gate is version 4's)."""
    ims, sh = _series()
    calls = _stubbed(monkeypatch, sh, gold=True)
    s = ta.TomoAlignSettings(apix=10.0, thickness_a=600.0, auto_engines=("gold", "progressive"), auto_progressive=False,
                             bead_gate=False, prog_control="settle", prog_reslab=False)
    _, table = te.run_engines(ims, 10.0, TILTS, PSI, s, "cpu", image_shape=(100, 100))
    assert calls == [("settle", False)] and "progressive" in table


def test_settings_before_version_4_keep_auto_without_progressive():
    from celeris.jobspec import settings_of

    class J:
        params = dict(tilts=2, settings_version=3)
    old = settings_of(J(), ta.TomoAlignSettings)
    assert old.auto_progressive is False and old.prog_control == "settle" and old.prog_reslab is False
    assert old.bead_gate is False
    J.params = dict(tilts=2, settings_version=4)
    new = settings_of(J(), ta.TomoAlignSettings)
    assert new.auto_progressive is True and new.prog_control == "aretomo" and new.prog_reslab is True
    assert new.bead_gate is True
    assert "auto_progressive" not in ta.TomoAlignSettings.migrate(dict(engine="auto"), 3)   # a preset's values


# ---- memory: slab volumes a few planes at a time (the same numbers), and a visible warning when it still does not fit
def test_slab_volumes_in_plane_chunks_give_the_same_numbers(monkeypatch):
    ims, sh = _series()
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    fi = [ta.prepare(x, 10.0, 10.0, "cpu") for x in ims]
    v_all = te._plane_variance(fi, 10.0, A, sh, 30)
    s_all, m_all = te.progressive_match(fi, 10.0, A, sh + 15.0, TILTS, 250.0, iters=2)
    zc_all = te._slab_centre(fi, 10.0, A, sh, 250.0)
    monkeypatch.setattr(te, "planes_per_chunk", lambda dev, shape, nz: 7)   # as on a small card: 7-plane pieces
    assert [c[1] for c in te.z_chunks(30, 7)] == [7, 7, 7, 7, 2]
    assert torch.allclose(te._plane_variance(fi, 10.0, A, sh, 30), v_all, rtol=1e-4, atol=1e-6)
    s7, m7 = te.progressive_match(fi, 10.0, A, sh + 15.0, TILTS, 250.0, iters=2)
    assert np.allclose(s7, s_all, atol=1e-2) and np.allclose(m7, m_all, atol=1e-2)
    assert abs(te._slab_centre(fi, 10.0, A, sh, 250.0) - zc_all) < 1e-2


def test_planes_per_chunk_sized_from_free_memory(monkeypatch):
    from celeris import engine
    assert te.planes_per_chunk("cpu", (1000, 1000), 300) == 300          # host memory: all at once, as before
    monkeypatch.setattr(te.gpu, "is_gpu", lambda dev: True)
    plane = 4 * 1456 * 2048
    monkeypatch.setattr(engine, "gpu_free", lambda dev: int(9.5e9))       # an 11 GB card
    n = te.planes_per_chunk("cuda:0", (1456, 2048), 646)
    assert 8 <= n < 646 and 2 * n * plane + te.PROG_TEMP_PLANES * plane <= te.PROG_MEM_SHARE * 9.5e9
    monkeypatch.setattr(engine, "gpu_free", lambda dev: int(90e9))
    assert te.planes_per_chunk("cuda:0", (1456, 2048), 646) == 646        # a large card: unchanged


def test_progressive_out_of_memory_is_a_job_warning(monkeypatch):
    ims, sh = _stub_oom(monkeypatch)
    s = ta.TomoAlignSettings(apix=10.0, thickness_a=600.0, auto_engines=("contours",))
    best, table = te.run_engines(ims, 10.0, TILTS, PSI, s, "cpu", image_shape=(100, 100))
    assert set(table) == {"contours"} and best.info["engine"] == "contours"
    assert best.info["engine_skipped"]["progressive"].startswith("out of GPU memory (")
    per = [dict(name="TS_1", engine_skipped=best.info["engine_skipped"]), dict(name="TS_2", engine_skipped={})]
    w = ta.skipped_engine_warnings(per)
    assert len(w) == 1 and w[0].startswith("TS_1: progressive engine skipped: out of GPU memory (")


def _stub_oom(monkeypatch):
    ims, sh = _series()
    _stubbed(monkeypatch, sh, gold=False)

    def oom(*a, **k):
        raise te.gpu.OutOfMemoryError("CUDA out of memory. Tried to allocate 7.70 GiB")
    monkeypatch.setattr(te, "align_by_progressive", oom)
    return ims, sh

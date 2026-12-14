# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Polish's GPU memory plan (polish.plan_memory: the half maps' padding and the batch from engine.gpu_free), the cuts'
spectra cropped to the working grid (_cut crop), Volume.set_real built inside its own spectrum, and box_px (the
polished particles Fourier-cropped to a pixel box). The Polish runs use test_polish_multigpu's synthetic project
(MRC movies of a blob map's projections, stand-in refinement) with the GPU's free memory stood in by monkeypatching
polish._device_free. CPU, ~2 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_polish_memory.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import polish as po
from celeris import preprocess as pp

GiB = 2 ** 30


# ---- the planner
def test_plenty_of_memory_keeps_pad_2_and_the_batch():
    p = po.plan_memory(80 * GiB, 488, 640, 59, 4096 * 4096, 4096 * 4096, 24)
    assert p.pad == 2 and p.batch == 24 and p.planned < 0.9 * 80 * GiB


def test_less_memory_takes_a_fractional_pad_before_a_small_batch():
    # a real job's sizes on a 24 GB card (20.9 GiB allowed): pad 2 does not fit beside the frames
    p = po.plan_memory(20.92 * GiB, 488, 640, 59, 4096 * 4096, 4096 * 4096, 24)
    assert 1 < p.pad < 2 and p.batch >= po.MIN_PAD_BATCH
    assert p.planned <= po.PLAN_SHARE * 20.92 * GiB
    # every larger padding would not have fitted with a batch of MIN_PAD_BATCH
    for pad in po.POLISH_PADS[:po.POLISH_PADS.index(p.pad)]:
        with pytest.raises(ValueError):
            po.plan_memory(20.92 * GiB, 488, 640, 59, 4096 * 4096, 4096 * 4096, po.MIN_PAD_BATCH, pads=(pad,))


def test_pad_1_then_refused_with_the_numbers():
    big = dict(b=600, bw=700, n_fr=40, frame_px=4096 * 4096, raw_px=0, batch=24)          # (raw frames: on the host)
    at1 = po.plan_memory(1e12, **dict(big, batch=1), pads=(1,))       # pad 1, one particle: the least it needs
    p = po.plan_memory(at1.planned / po.PLAN_SHARE * 1.01, **big)
    assert p.pad == 1 and p.batch >= 1                                # (pad 1.25 would not fit)
    with pytest.raises(ValueError, match=r"GiB free.*max_res_a.*box_px"):
        po.plan_memory(at1.planned / po.PLAN_SHARE * 0.97, **big)


def test_the_planned_parts_add_up_and_the_upload_slot_comes_last():
    p = po.plan_memory(60 * GiB, 300, 400, 40, 4096 * 4096, 4096 * 4096, 24, upload=True)
    assert p.pad == 2 and p.upload > 0 and "next movie" in p.parts
    q = po.plan_memory(60 * GiB, 300, 400, 40, 4096 * 4096, 4096 * 4096, 24)
    assert q.upload == 0 and (q.pad, q.batch) == (p.pad, p.batch)
    # the batch is the largest that fits
    r = po.plan_memory(q.planned / po.PLAN_SHARE * 0.97, 300, 400, 40, 4096 * 4096, 4096 * 4096, 24, pads=(2,))
    assert r.batch < 24


def test_every_gpu_takes_the_same_pad():
    """Several GPUs: the smallest padding any of them needs, each its own batch at it (the polished particles must not
    depend on which GPU a movie went to)."""
    kw = dict(b=488, bw=640, n_fr=59, frame_px=4096 * 4096, raw_px=4096 * 4096, batch=24)
    alone = [po.plan_memory(f * GiB, **kw) for f in (40, 20.92, 28)]
    assert len({p.pad for p in alone}) > 1                          # (on their own they would differ)
    plans = po.plan_devices([f * GiB for f in (40, 20.92, 28)], **kw)
    assert {p.pad for p in plans} == {min(p.pad for p in alone)}
    assert plans[1] == alone[1] and plans[0].batch >= plans[1].batch


def test_the_surfaces_are_reserved_and_named_when_nothing_fits():
    kw = dict(b=300, bw=400, n_fr=40, frame_px=4096 * 4096, raw_px=0, batch=24)
    sb = po.surface_bytes(500, 40, 6.0, 2.5, joint=True)
    assert sb > po.surface_bytes(500, 40, 6.0, 2.5) > 0
    a, b = po.plan_memory(12 * GiB, **kw), po.plan_memory(12 * GiB, **kw, reserve=sb)
    assert b.planned - a.planned >= sb - b.batch * po.BATCH_BYTES * 40 * 400 * 201 and "surfaces" in b.parts
    with pytest.raises(ValueError, match=r"building the half maps .* GiB.*correlation surfaces"):
        po.plan_memory(2 * GiB, **kw, reserve=sb)


def test_shells_as_without_cropping():
    """n_shells: the uncropped grid's last shell (Nyquist) when nothing is cropped, every kept coefficient in its own
    shell when the spectra are cropped (radius up to bw / sqrt 2)."""
    assert po.n_shells(960, 960) == 481
    assert po.n_shells(960, 640) == math.ceil(640 / math.sqrt(2)) + 1
    assert po.n_shells(960, 700) == 481                             # (700 / sqrt 2 > 480: the frame's Nyquist)


def test_box_px_pixel_size_keeps_the_frames_box():
    """polish_job's pixel size for box_px, exact: run_polish cuts the frames at the same box as without box_px (a
    value rounded to 6 digits moved source_box's ceiling by 2 px in about half the cases)."""
    from celeris import picking as pk
    rng = np.random.default_rng(3)
    moved = 0
    for _ in range(400):
        mic = float(rng.uniform(0.5, 1.5))
        raw = 2 * int(rng.integers(100, 800))
        box_px = 2 * int(rng.integers(8, raw // 2))
        ap = raw * mic / box_px                                     # what polish_job stores
        assert pk.source_box(box_px, mic, ap) == raw
        moved += pk.source_box(box_px, mic, round(ap, 6)) != raw
    assert moved > 0                                                # (the rounded value did move it)


# ---- the crop after the cut, set_real
def test_cropped_cut_is_the_cut_cropped():
    torch.manual_seed(0)
    R = torch.randn(5, 200, 220)
    pos = torch.rand(3, 5, 2) * 100 + 50
    full = po._cut(R, pos, 64, -1.0)
    crop = po._cut(R, pos, 64, -1.0, crop=40)
    assert crop.shape == (3, 5, 40, 21)
    assert torch.allclose(crop, pp.crop_half(full, 40, 40), atol=1e-6)


@pytest.mark.parametrize("pad", [2, 1.5, 1])
def test_set_real_is_the_padded_transform(pad):
    from celeris.abinitio import Volume
    b = 20
    torch.manual_seed(1)
    v = torch.randn(b, b, b)
    vol = Volume(b, "cpu", pad=pad)
    vol.set_real(v)
    G = vol.G
    pos = (torch.arange(b) - b // 2) % G
    big = torch.zeros((G, G, G), dtype=torch.complex64)
    big[pos[:, None, None], pos[None, :, None], pos[None, None, :]] = v.to(torch.complex64)
    ref = torch.fft.fftshift(torch.fft.fftn(big, norm="forward")) * (b * vol.pad ** 3)
    got = torch.complex(vol.ft[0], vol.ft[1])
    assert float((got - ref).abs().max() / ref.abs().max()) < 1e-5


def test_half_maps_below_pad_2_are_gridding_corrected(monkeypatch):
    """The real _half_maps at pad 1.5 / 1: gridding-corrected volumes whose projections agree with pad 2's."""
    from celeris import subtract
    b = 40
    torch.manual_seed(2)
    z, y, x = torch.meshgrid(*[torch.arange(b, dtype=torch.float32) - b // 2] * 3, indexing="ij")
    v = sum(torch.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / 8) for c in torch.randn(12, 3) * 6)
    fsc = np.ones(b // 2 + 1)
    monkeypatch.setattr(subtract, "_refinement_halves", lambda project, rj, cls: (v, v, torch.ones_like(v), 2.0, fsc,
                                                                                    b * 2.0, 4.0))
    A = torch.linalg.qr(torch.randn(6, 3, 3))[0]
    A = A * torch.sign(torch.linalg.det(A))[:, None, None]
    ref = po._half_maps(None, None, b, 2.0, 4.0, "cpu")
    assert not ref[0].vol.grid_correct
    p2 = ref[0].project(A)
    for pad in (1.5, 1):
        hm = po._half_maps(None, None, b, 2.0, 4.0, "cpu", pad=pad)
        assert hm[0].vol.grid_correct and hm[0].vol.G < 2 * hm[0].vol.b
        p = hm[0].project(A)
        err = float((p - p2).abs().norm() / p2.abs().norm())
        assert err < {1.5: 0.1, 1: 0.2}[pad], (pad, err)          # (against pad 2 uncorrected: 3.3 % itself)


# ---- Polish on the synthetic project
from tests.test_polish_multigpu import APIX, BOX, N_MOV, PER_MOV, _polish, cpu_only  # noqa: E402


def _free(monkeypatch, nbytes):
    """The GPU's free memory stood in (the CPU has none to plan for), and the synthetic movies' frames (6 of 256^2:
    the project has no micrograph rows to read them from)."""
    from tests.test_polish_multigpu import N_FR, NY
    monkeypatch.setattr(po, "_device_free", lambda dev: int(nbytes))
    monkeypatch.setattr(po, "_frame_dims", lambda project, mc, movies: dict(frames=N_FR, px=NY * NY, raw_px=NY * NY,
                                                                            bytes=4))


def test_frame_dims_from_the_micrograph_rows(tmp_path):
    from tests.test_polish_multigpu import _project
    prj, pj, _ = _project(tmp_path, "auto")
    mc = prj.job(pj.params["micrographs"])
    ids = prj.movies(prj.job(mc.inputs[0]))["id"].astype(int).tolist()
    assert po._frame_dims(prj, mc, ids) is None                         # (no rows yet)
    prj.add_micrographs(mc, [(m, f"m{m}.mrc", APIX, (200, 300), None, dict(frames=40)) for m in ids])
    prj.update_params(mc, first_frame=2, last_frame=31)
    d = po._frame_dims(prj, prj.job(mc.id), ids)
    # meta "frames" is the count after the job's window: kept as it is, not windowed again
    assert d == dict(frames=40, px=200 * 300, raw_px=200 * 300, bytes=4)


@cpu_only
def test_plenty_of_memory_runs_as_without_a_plan(tmp_path, monkeypatch):
    s0, c0, im0, _ = _polish(tmp_path / "a", monkeypatch, "auto")
    assert s0["polish_pad"] == 2 and "memory_plan" not in s0             # (the CPU: no plan)
    _free(monkeypatch, 64 * GiB)
    s1, c1, im1, _ = _polish(tmp_path / "b", monkeypatch, "auto")
    assert s1["polish_pad"] == 2 and s1["polish_batch"] == 4 and s1["memory_plan"]
    for k in c0:
        assert np.allclose(c0[k], c1[k], rtol=1e-6, atol=1e-6), k
    assert np.array_equal(im0, im1)


@cpu_only
def test_a_small_budget_takes_a_smaller_pad_and_finishes(tmp_path, monkeypatch):
    # the synthetic movies (6 frames of 256^2, box 48, half maps at 40): a few MB at pad 2
    from celeris.abinitio import grid_size
    b = po.band_box(BOX, APIX, 6.0)
    pad2 = po.plan_memory(1e12, b, BOX, 6, 256 * 256, 256 * 256, 4, pads=(2,))
    tight = (pad2.planned - 0.5 * po.volume_bytes(b, 2)) / po.PLAN_SHARE
    _free(monkeypatch, tight)
    s, c, im, _ = _polish(tmp_path, monkeypatch, "auto")
    assert s["polish_pad"] < 2 and grid_size(b, s["polish_pad"]) < 2 * b
    assert any("padded" in w for w in s.get("warnings", []))
    assert s["particles"] == N_MOV * PER_MOV and np.isfinite(im).all()
    assert 0.3 < np.median(c["track_rms_a"]) < 1.2                       # the drift is still found


@cpu_only
def test_a_run_again_keeps_its_padding_only_at_the_same_boxes(tmp_path, monkeypatch):
    """polish_pad is kept for a run again while the boxes (box, box_px, max_res_a) are those of its first run, and the
    note says so (and that a larger padding would fit now); pad 1.75 is a note, not a warning."""
    from tests.test_polish_multigpu import _project
    from celeris.notes import is_note
    prj, pj, P = _project(tmp_path, "auto")
    monkeypatch.setattr(po, "_particles", lambda project, job, log=None: {k: (v.clone() if torch.is_tensor(v) else v)
                                                                          for k, v in P.items()})
    monkeypatch.setattr(po, "tracks_figure", lambda *a, **k: None)
    import tests.test_polish_multigpu as tm
    monkeypatch.setattr(po, "_half_maps", tm._half_maps)
    b = po.band_box(BOX, APIX, 6.0)
    pad2 = po.plan_memory(1e12, b, BOX, 6, 256 * 256, 256 * 256, 4, pads=(2,))
    _free(monkeypatch, (pad2.planned - 0.2 * po.volume_bytes(b, 2)) / po.PLAN_SHARE)
    s1 = po.run_polish(prj, pj, log=lambda *a: None)
    assert s1["polish_pad"] == 1.75
    notes = [w for w in s1["warnings"] if "padded" in w]
    assert notes and all(is_note(w) for w in notes) and "to fit the GPU's memory" in notes[0]
    j = prj.job(pj.id)
    assert j.params["polish_pad"] == 1.75 and j.params["polish_pad_geometry"]
    _free(monkeypatch, 64 * GiB)
    prj.clear_run(j, reason="test")
    s2 = po.run_polish(prj, prj.job(pj.id), log=lambda *a: None)
    assert s2["polish_pad"] == 1.75
    assert any("kept from this job's first run (padding 2 would fit now)" in w for w in s2["warnings"])
    prj.update_params(prj.job(pj.id), polish_pad_geometry=[1, 1])          # (other boxes: planned afresh)
    prj.clear_run(prj.job(pj.id), reason="test")
    s3 = po.run_polish(prj, prj.job(pj.id), log=lambda *a: None)
    assert s3["polish_pad"] == 2


@cpu_only
def test_nothing_fits_is_refused_before_starting(tmp_path, monkeypatch):
    _free(monkeypatch, 1e6)
    with pytest.raises(ValueError, match="does not fit"):
        _polish(tmp_path, monkeypatch, "auto")


@cpu_only
def test_box_px_writes_the_fourier_cropped_particles(tmp_path, monkeypatch):
    """Polish at box_px BOX / 2 (2 x the pixel): stacks at the new pixel size whose particles are the full-size ones
    Fourier-cropped (the same tracks and weights: the band and every shell they use are inside both grids)."""
    s0, c0, im0, _ = _polish(tmp_path / "full", monkeypatch, "auto")
    half = BOX // 2
    s1, c1, im1, _ = _polish(tmp_path / "crop", monkeypatch, "auto", box=half, out_apix=2 * APIX,
                             box_a_used=BOX * APIX)
    assert s1["box"] == half and abs(s1["apix"] - 2 * APIX) < 1e-6 and im1.shape[1:] == (half, half)
    for k in ("track_rms_a", "track_mean_a", "x_a", "y_a"):
        assert np.allclose(c0[k], c1[k], rtol=1e-4, atol=1e-4), k
    # the full-size particles cropped in Fourier space: the cropped ones (FRC ~1 below the new Nyquist)
    f0 = pp.crop_half(torch.fft.rfft2(torch.as_tensor(im0, dtype=torch.float32), norm="forward"), half, half)
    f1 = torch.fft.rfft2(torch.as_tensor(im1, dtype=torch.float32), norm="forward")
    # (each set normalised on its own background ring: compare up to a scale and an offset per particle)
    f0[:, 0, 0] = f1[:, 0, 0] = 0
    num = (f0 * f1.conj()).real.sum((1, 2))
    frc = num / torch.sqrt((f0.abs() ** 2).sum((1, 2)) * (f1.abs() ** 2).sum((1, 2)))
    assert float(frc.min()) > 0.99, frc


@cpu_only
def test_polish_job_box_px(tmp_path, monkeypatch):
    """polish_job with box_px: the same box in A, pixel size box (A) / box_px, refused when odd or finer than the
    micrographs' pixel."""
    from celeris import jobs
    from tests.test_polish_multigpu import _project
    prj, pj, P = _project(tmp_path / "p", "auto")
    mc = prj.job(pj.params["micrographs"])
    ex = prj.new_job("Extract", dict(picks=0, micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX,
                                     particle_a=60.0, dark=True), [mc])
    prj.set_status(ex, "finished", {})
    rj = prj.job(pj.params["refine"])
    monkeypatch.setattr(jobs, "refinement_input", lambda project, r, cls, why: ex)
    j = po.polish_job(prj, rj, po.PolishSettings(box_px=32, min_resolution_a=0, box_a=BOX * APIX))
    assert j.params["box"] == 32 and math.isclose(j.params["out_apix"], BOX * APIX / 32, rel_tol=1e-5)
    assert j.params["box_a_used"] == pytest.approx(BOX * APIX, abs=0.1)
    with pytest.raises(ValueError, match="even"):
        po.polish_job(prj, rj, po.PolishSettings(box_px=33, min_resolution_a=0))
    # the job as made runs with frames cut at the extraction's box (BOX px of APIX)
    s, _, im, _ = _polish(tmp_path / "run", monkeypatch, "auto", **{k: j.params[k] for k in ("box", "out_apix",
                                                                                           "box_a_used")})
    assert s["cut_box"] == BOX and im.shape[1:] == (32, 32)
    with pytest.raises(ValueError, match="finer than the micrographs"):
        po.polish_job(prj, rj, po.PolishSettings(box_px=2 * BOX, min_resolution_a=0))


@cpu_only
def test_refocus_off_on_refocused_particles(tmp_path, monkeypatch):
    """Particles extracted with CTF refocusing (compact box BOX / 2 of a BOX window): Polish refocuses them again by
    default (auto: the same window and compact box), and refocus_box_a -1 writes the whole window with the plain CTF -
    no refocus / work_box in its params, so CtfRefine (jobs.refuse_refocused) takes the polished particles; box_px
    Fourier-crops that window."""
    from celeris import jobs
    from tests.test_polish_multigpu import _project
    prj, pj, P = _project(tmp_path / "p", "auto")
    mc = prj.job(pj.params["micrographs"])
    half = BOX // 2
    ex = prj.new_job("Extract", dict(picks=0, micrographs=mc.id, box=half, out_apix=APIX, box_a_used=half * APIX,
                                     particle_a=40.0, dark=True, refocus=2.0), [mc])
    prj.set_status(ex, "finished", {})
    rj = prj.job(pj.params["refine"])
    monkeypatch.setattr(jobs, "refinement_input", lambda project, r, cls, why: ex)
    auto = po.polish_job(prj, rj, po.PolishSettings(min_resolution_a=0))
    assert (auto.params["work_box"], auto.params["box"], auto.params["refocus"]) == (BOX, half, 2.0)
    with pytest.raises(ValueError, match="already multiplied by the CTF"):
        jobs.refuse_refocused(prj, "CtfRefine", [auto.id])
    off = po.polish_job(prj, rj, po.PolishSettings(min_resolution_a=0, refocus_box_a=-1))
    assert off.params["box"] == BOX and off.params["box_a_used"] == pytest.approx(BOX * APIX)
    assert "refocus" not in off.params and "work_box" not in off.params
    jobs.refuse_refocused(prj, "CtfRefine", [off.id])                  # taken
    wide = po.polish_job(prj, rj, po.PolishSettings(min_resolution_a=0, refocus_box_a=-1, box_a=1.5 * BOX * APIX))
    from celeris import picking as pk
    assert wide.params["box"] == pk.suggest_box(1.5 * BOX * APIX, APIX) and "refocus" not in wide.params
    crop = po.polish_job(prj, rj, po.PolishSettings(min_resolution_a=0, refocus_box_a=-1, box_px=32))
    assert crop.params["box"] == 32 and math.isclose(crop.params["out_apix"], BOX * APIX / 32, rel_tol=1e-6)
    assert "refocus" not in crop.params and "work_box" not in crop.params
    # the job as made runs plain in the whole window: no refocusing, BOX px written
    s, _, im, _ = _polish(tmp_path / "run", monkeypatch, "auto", **{k: off.params[k] for k in ("box", "out_apix",
                                                                                             "box_a_used")})
    assert s["box"] == BOX and "refocus_window_px" not in s and im.shape[1:] == (BOX, BOX)

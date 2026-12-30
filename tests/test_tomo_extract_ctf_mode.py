# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoExtract `ctf` (fitted / flip / none) and `hand` (auto / +1 / -1) on a simulated tilt series (CPU-capable).

- the three CTF modes reconstruct the known particle at its true poses: below the first CTF zero all three agree with it;
  past it none (phases flipped past each zero) falls far below fitted and flip; fitted restores the amplitudes that
  flip leaves |CTF|-weighted. Fitted does NOT beat flip in the FSC to the truth here: all particles share one defocus
  (+- the depth term), so the fitted map is divided by a small CTF^2 near every zero (noise and any CTF mismatch
  amplified there), which flip weights down - noise-free 0.82 vs 0.95, noise 0.5 0.75 vs 0.87 mean FSC 40-13 Å; with
  every tilt at another defocus (8-25k Å) the two tie (0.88). Every reader of the stacks (TomoSet.weights) rebuilds
  the extraction's own w;
- the hand override sets the sign of the defocus gradient with depth in the per-image table;
- jobs made before the settings read as fitted / auto; TomoCtfRefine / TomoPolish refuse flip / none stacks.
"""

import os

import mrcfile
import numpy as np
import pytest
import torch

from celeris import tomo_refine as tf
from celeris import tomojobs
from celeris.engine import Optics, ctf_2d, freqs
from celeris.jobspec import settings_of
from celeris.project import Project
from celeris.tomo_extract import TomoExtractSettings, TomoParticles, ctf_optics, hand_of
from test_tomo_pick_extract import HAND
from test_tomo_refine import APIX, particles_star, simulate


def _project(tmp_path, X, sub, part):
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=str(tmp_path / "rel" / "tilt_series.star")))
    star = str(tmp_path / "parts.star")
    particles_star(star, X, sub, part, np.arange(len(X)) % 2 + 1)
    j2 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j1.id), dict(mode="star", star=star))
    reg["TomoPick"].run(P, j2)
    return P, reg, j2


def _extract(P, reg, picks, **kw):
    j = tomojobs.new_job(P, "TomoExtract", dict(picks=picks.id), dict(bin=1.0, box=48, crop=28, max_dose=0.0,
                                                                     layout="series", dtype="float32", **kw))
    summ = reg["TomoExtract"].run(P, j)
    return P.job(j.id), summ


def _fsc_to_truth(rec, truth, lo_a, hi_a, amplitude=False):
    """Mean Fourier shell correlation of rec with truth over the shells lo_a - hi_a Å (amplitude: the mean ratio of
    their shell amplitudes instead)."""
    n = rec.shape[0]
    a, b = np.fft.rfftn(rec - rec.mean()), np.fft.rfftn(truth - truth.mean())
    k = np.fft.fftfreq(n, APIX)
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + np.fft.rfftfreq(n, APIX)[None, None] ** 2)
    sh = np.round(kk * n * APIX).astype(int)
    out = []
    for s in range(int(np.ceil(n * APIX / lo_a)), int(n * APIX / hi_a) + 1):
        m = sh == s
        num = np.real(np.sum(a[m] * np.conj(b[m])))
        out.append(np.sqrt(np.sum(np.abs(a[m]) ** 2) / np.sum(np.abs(b[m]) ** 2)) if amplitude else
                   num / np.sqrt(np.sum(np.abs(a[m]) ** 2) * np.sum(np.abs(b[m]) ** 2)))
    return float(np.mean(out))


def test_ctf_optics_is_the_mode_weight():
    o = Optics(300.0, 2.7, 0.1)
    p = torch.tensor([[15000.0, 14700.0, 30.0, 0.0, 0.0, 0.8]])
    fy, fx = freqs(32, "cpu")
    w = ctf_2d(p, ctf_optics(o, "fitted"), fy, fx, 32 * APIX)
    f = ctf_2d(p, ctf_optics(o, "flip"), fy, fx, 32 * APIX)
    z = ctf_2d(p, ctf_optics(o, "none"), fy, fx, 32 * APIX)
    assert ctf_optics(o, "fitted") is o
    assert torch.equal(f, 0.8 * torch.sign(w))
    assert torch.equal(z, torch.ones_like(w))
    with pytest.raises(ValueError):
        ctf_optics(o, "wiener")
    assert hand_of({"hand": -1}, "auto") == -1 and hand_of({}, None) == -1
    assert hand_of({"hand": -1}, "+1") == 1 and hand_of({"hand": 1}, "-1") == -1
    with pytest.raises(ValueError):
        hand_of({}, "left")


def test_ctf_modes_order_the_fsc_to_the_truth(tmp_path):
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    fsc, maps, w = {}, {}, {}
    for mode in ("fitted", "flip", "none"):
        ej, summ = _extract(P, reg, picks, ctf=mode)
        assert summ["ctf"] == mode and summ["particles"] == len(X)
        assert any("not CTF-corrected" in w for w in summ["warnings"]) == (mode != "fitted")
        S = tf.TomoSet.load(P, ej.id, dev="cpu")
        assert S.ctf_mode == mode
        w[mode] = S.weights(0, 50, "cpu", S.c)          # the readers' w: the extraction's own
        j = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=ej.id), dict(sym="C1", diameter_a=150.0))
        reg["TomoReconstructParticle"].run(P, j)
        with mrcfile.open(P.job(j.id).find("map_nomask.mrc")) as m:
            maps[mode] = np.array(m.data)
        fsc[mode] = (_fsc_to_truth(maps[mode], vmap, 60.0, 30.0), _fsc_to_truth(maps[mode], vmap, 40.0, 13.0),
                     _fsc_to_truth(maps[mode], vmap, 30.0, 18.0, amplitude=True))
    # flip = sign(fitted CTF) x scale x dose weight, none = the dose weight alone (> 0)
    sc = S.ctfp[:50, 5][:, None, None]
    on = w["fitted"].abs() > 1e-3
    assert (w["none"] > 0).all()
    assert torch.equal(torch.sign(w["flip"])[on], torch.sign(w["fitted"])[on])
    assert torch.allclose(w["flip"].abs(), sc * w["none"], rtol=1e-5)
    low, band, amp = ({m: fsc[m][i] for m in fsc} for i in range(3))
    assert min(low.values()) > 0.98, fsc                             # below the first zero: one map
    assert band["fitted"] > band["none"] + 0.25 and band["flip"] > band["none"] + 0.25, fsc
    assert band["fitted"] > 0.6 and band["flip"] > 0.6, fsc
    assert amp["flip"] < 0.85 * amp["fitted"], fsc                    # flip: amplitudes x |CTF|


def test_hand_override_sets_the_defocus_gradient(tmp_path):
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    slope = {}
    for hand in ("auto", "+1", "-1"):
        ej, _ = _extract(P, reg, picks, hand=hand)
        tp = TomoParticles.load(P, ej)
        T = tp.tilts
        base = tp.ts_set.column("defocus_u")[np.asarray(T["row"])]
        d, z = np.asarray(T["defocus_u"]) - base, np.asarray(T["depth_a"])
        assert np.ptp(z) > 50
        slope[hand] = float(np.polyfit(z, d, 1)[0])
    assert slope["+1"] == pytest.approx(1.0, abs=1e-3) and slope["-1"] == pytest.approx(-1.0, abs=1e-3), slope
    assert slope["auto"] == pytest.approx(float(HAND), abs=1e-3), slope


def test_old_jobs_read_as_fitted_and_tilt_fits_refuse_other_modes(tmp_path):
    from celeris import tomo_ctfrefine
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    ej, _ = _extract(P, reg, picks)
    from types import SimpleNamespace
    old = {k: v for k, v in ej.params.items() if k not in ("ctf", "hand")}
    old["settings_version"] = 1                                      # a job made before the CTF modes
    s = settings_of(SimpleNamespace(params=old, type="TomoExtract"), TomoExtractSettings)
    assert s.ctf == "fitted" and s.hand == "auto"
    P.set_params(ej, ctf=None, hand=None)                            # (no such keys: read as fitted / auto)
    tp = TomoParticles.load(P, ej.id)
    assert tp.ctf_mode == "fitted" and tp.hand == "auto"
    assert tf.TomoSet.load(P, ej.id, dev="cpu", images=False).ctf_mode == "fitted"
    with pytest.raises(ValueError, match="premultiply_ctf"):
        tomojobs.new_job(P, "TomoExtract", dict(picks=picks.id), dict(ctf="none", premultiply_ctf=False))
    with pytest.raises(ValueError, match="ctf"):
        tomojobs.new_job(P, "TomoExtract", dict(picks=picks.id), dict(ctf="wiener"))
    en, _ = _extract(P, reg, picks, ctf="none")
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=en.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    for typ, cls in (("TomoCtfRefine", tomo_ctfrefine.TomoCtfRefineSettings),
                     ("TomoPolish", tomo_ctfrefine.TomoPolishSettings)):
        jc = tomojobs.new_job(P, typ, dict(stacks=j4.id), dict(min_res_a=60.0))
        sc = tomo_ctfrefine.settings_of(P.job(jc.id), cls)
        with pytest.raises(ValueError, match="ctf none"):
            tomo_ctfrefine._setup(P, P.job(jc.id), sc, log=lambda *a: None)


def test_class2d_refuses_flip_and_none_stacks(tmp_path):
    from celeris import tomo_class2d as tc
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    for mode in ("flip", "none"):
        ej, _ = _extract(P, reg, picks, ctf=mode)
        with pytest.raises(ValueError, match=f"ctf {mode}"):
            tc.tomo_source(P, ej.id)
    ej, _ = _extract(P, reg, picks)
    assert tc.tomo_source(P, ej.id).N == len(X)


def test_hand_override_reaches_the_tilt_fits_and_their_series(tmp_path):
    """The extraction's hand override is the one tilt_particles models the re-cut images with (their CTF parameters
    = the extraction's per-image defocus, not the series' hand), and the series a TomoCtfRefine writes carries it, so
    an extraction from it with hand auto keeps it."""
    from celeris import tomo_ctfrefine
    from celeris.tomo_io import TiltSeriesSet
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    other = "+1" if float(HAND) < 0 else "-1"
    ej, _ = _extract(P, reg, picks, hand=other)
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=ej.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    jc = P.job(tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(min_res_a=60.0)).id)
    sc = tomo_ctfrefine.settings_of(jc, tomo_ctfrefine.TomoCtfRefineSettings)
    S, rj, refs, band, box, bin_, box_a, hi, base, dev, fsc = tomo_ctfrefine._setup(P, jc, sc, log=lambda *a: None)
    assert S.tp.hand == other
    T = S.tp.tilts
    key = {(int(a), int(b)): float(c) for a, b, c in zip(T["particle"], T["row"], T["defocus_u"])}
    n_checked = 0
    for r, x, m, p, dose, apix_b, info in tomo_ctfrefine.tilt_particles(P, jc, S, refs, box, bin_, band, dev, 1,
                                                                        log=lambda *a: None, ctf_set=base):
        want = np.array([key[(int(S.index[k]), int(r))] for k in info["seen"]])
        assert np.allclose(p[:, 0].cpu().numpy(), want, atol=0.5), (r, p[:5, 0], want[:5])
        n_checked += 1
        if n_checked == 3:
            break
    assert n_checked == 3
    # the series it writes carries the override; hand auto then reads it
    assert all(float(s_["hand"]) == float(other) for s_ in base.series)
    tomo_ctfrefine._save(P, jc, base, log=lambda *a: None)
    written = TiltSeriesSet.load(P, jc)
    assert all(hand_of(s_, "auto") == float(other) for s_ in written.series)


def test_reextraction_warns_when_it_drops_a_non_default_setting(tmp_path):
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    ej, _ = _extract(P, reg, picks, ctf="flip", hand="+1")
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=ej.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    _, s_default = _extract(P, reg, P.job(j4.id))                    # defaults: both dropped
    w = [x for x in s_default["warnings"] if "non-default" in x]
    assert len(w) == 1 and "ctf flip there, fitted here" in w[0] and "hand +1 there, auto here" in w[0], w
    _, s_same = _extract(P, reg, P.job(j4.id), ctf="flip", hand="+1")   # repeated: nothing to say
    assert not any("non-default" in x for x in s_same["warnings"])


def test_reextraction_of_a_select_warns_too(tmp_path, monkeypatch):
    """The Select route: tomo_extract_job puts the picking job behind a Select in `picks`, so the warning follows the
    job's `select`; an ancestor that cannot be read skips the warning, never the extraction."""
    from celeris import tomo_refine, tomo_refine_out, tomo_refine_set
    from celeris.tomo_extract import ancestor_ctf_warning
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    ej, _ = _extract(P, reg, picks, ctf="flip", hand="+1")
    uids = np.asarray(P.table(ej, "particles").read(["uid"])["uid"], np.int64)
    sel = P.select(ej.id, uids[: len(uids) // 2], label="half")
    e2, s2 = _extract(P, reg, P.job(sel.id))
    assert e2.params["select"] == sel.id and P.job(e2.params["picks"]).type == "TomoPick"
    w = [x for x in s2["warnings"] if "non-default" in x]
    assert len(w) == 1 and "ctf flip there, fitted here" in w[0] and "hand +1 there, auto here" in w[0], w
    assert s2["particles"] == len(uids) // 2

    def broken(*a, **k):
        raise RuntimeError("unreadable")
    for m in (tomo_refine, tomo_refine_set, tomo_refine_out):          # (the modules that read it)
        monkeypatch.setattr(m, "extraction_of", broken)
    assert ancestor_ctf_warning(P, sel.id, settings_of(e2, TomoExtractSettings)) == ""


def test_no_hand_warning_when_the_tilts_input_carries_the_override(tmp_path):
    from celeris import tomo_ctfrefine
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    other = "+1" if float(HAND) < 0 else "-1"
    ej, _ = _extract(P, reg, picks, hand=other)
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=ej.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    jc = P.job(tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(min_res_a=60.0)).id)
    sc = tomo_ctfrefine.settings_of(jc, tomo_ctfrefine.TomoCtfRefineSettings)
    base = tomo_ctfrefine._setup(P, jc, sc, log=lambda *a: None)[8]
    tomo_ctfrefine._save(P, jc, base, log=lambda *a: None)          # (the series a finished TomoCtfRefine leaves)
    P.set_status(jc, "finished", {})
    j = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id, tilts=jc.id), dict(bin=1.0, box=48, crop=28, max_dose=0.0,
                                                                              layout="series", dtype="float32"))
    summ = reg["TomoExtract"].run(P, j)
    assert not any("non-default" in x for x in summ["warnings"]), summ["warnings"]
    _, s_plain = _extract(P, reg, P.job(j4.id))                      # without that series: warned
    assert any("hand " + other + " there, auto here" in x for x in s_plain["warnings"])


def test_image_shifts_file_moves_the_cuts(tmp_path):
    """TomoExtract image_shifts: per-(particle, tilt) shifts from an .npz added to the cut positions. The tilt series'
    shifts are off by a known error per tilt (the images keep the true ones); the file's shifts of minus that error
    put every cut back on its particle: positions moved by exactly the shift, the per-image shift recorded, and the map
    at the true poses back to the error-free one's FSC to the truth (without the file it stays low). Images the file
    lacks are cut at the series' positions."""
    from test_tomo_refine import TILTS
    from celeris.tomo_io import TiltSeriesSet
    err = np.random.default_rng(5).normal(0, 9.0, (len(TILTS), 2))
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5, shift_err=err)
    P, reg, picks = _project(tmp_path, X, sub, part)
    fsc, tabs = {}, {}
    ts = TiltSeriesSet.load(P, picks.params["tomograms"])
    tilt_of = dict(zip(np.asarray(ts.tilts["tilt_uid"], np.int64), np.asarray(ts.tilts["tilt_deg"], np.float64)))
    for arm in ("none", "file"):
        kw = {}
        if arm == "file":
            T0 = tabs["none"]
            u, tu = np.asarray(T0["uid"], np.int64), np.asarray(T0["tilt_uid"], np.int64)
            e = np.array([err[int(np.argmin(np.abs(TILTS - tilt_of[int(t)])))] for t in tu])
            keep = u != u[0]                                         # the first particle: no entry
            np.savez(tmp_path / "shifts.npz", uid=u[keep], tilt_uid=tu[keep], dx_a=-e[keep, 0], dy_a=-e[keep, 1])
            kw = dict(image_shifts=str(tmp_path / "shifts.npz"))
        ej, summ = _extract(P, reg, picks, **kw)
        tabs[arm] = TomoParticles.load(P, ej).tilts
        j = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=ej.id), dict(sym="C1", diameter_a=150.0))
        reg["TomoReconstructParticle"].run(P, j)
        with mrcfile.open(P.job(j.id).find("map_nomask.mrc")) as m:
            fsc[arm] = _fsc_to_truth(np.array(m.data), vmap, 40.0, 13.0)
    a, b = tabs["none"], tabs["file"]
    assert np.array_equal(np.asarray(a["uid"]), np.asarray(b["uid"]))
    d = np.c_[np.asarray(b["x_px"]) - np.asarray(a["x_px"]), np.asarray(b["y_px"]) - np.asarray(a["y_px"])] * APIX
    first = np.asarray(a["uid"]) == np.asarray(a["uid"])[0]
    assert np.allclose(d[first], 0, atol=1e-6)
    assert np.allclose(d[~first], -e[keep], atol=1e-3)
    assert np.allclose(np.asarray(b["ishift_dx_a"])[~first], -e[keep, 0], atol=1e-4)
    assert fsc["file"] > fsc["none"] + 0.2 and fsc["file"] > 0.6, fsc


def test_image_shifts_help_warns_against_giving_the_file_twice():
    """The shifts of image_shifts are recorded with the particles (ptilts ishift columns) and carried by refinements of
    the extraction: the form's help says not to give the same file again when cutting from such a refinement."""
    from celeris import uimeta
    h = uimeta.TYPES["TomoExtract"]["fields"]["image_shifts"]["help"]
    assert "carried by refinements" in h and "added twice" in h, h


def test_crop_smaller_than_the_particle_warns(tmp_path):
    """A crop whose field of view (crop x the stacks' pixel size) is smaller than the picks' diameter warns, with the
    crop that would hold the particle; a crop that holds it does not. EMPIAR-13069 (a 660 Å capsid) in the "Bin 1 for
    high resolution" crop of 192 x 2.182 Å = 419 Å had refined to 35 Å with no warning."""
    from celeris.tomo_extract import crop_warning
    w = crop_warning(660.0, 192, 2.182, "005_tomopick")
    assert "419 Å" in w and "660 Å" in w and "crop >= 384 px" in w, w
    assert crop_warning(300.0, 192, 2.182) == "" and crop_warning(0, 64, 2.0) == "" and crop_warning(500, 64, None) == ""
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    fov = 28 * APIX
    P.update_params(P.job(picks.id), diameter_a=1.5 * fov)
    _, s_big = _extract(P, reg, P.job(picks.id))
    assert any("smaller than the particle" in x for x in s_big["warnings"]), s_big["warnings"]
    P.update_params(P.job(picks.id), diameter_a=0.5 * fov)
    _, s_small = _extract(P, reg, P.job(picks.id))
    assert not any("smaller than the particle" in x for x in s_small["warnings"]), s_small["warnings"]


def test_a_changed_image_shifts_file_cuts_again(tmp_path):
    """The same TomoExtract run again (a Live pass, a resume) after its image_shifts file was replaced at the same path:
    the series an earlier run cut are kept only while what they were cut from is the same, so the new shifts must
    reach the cuts, even when the new file has the old one's size and time stamp. On main the key held the picks and the
    tilt series only, and the old cuts were kept."""
    import os
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    f = tmp_path / "shifts.npz"
    ej, _ = _extract(P, reg, picks)
    a = TomoParticles.load(P, ej).tilts
    u, t = np.asarray(a["uid"], np.int64), np.asarray(a["tilt_uid"], np.int64)
    np.savez(f, uid=u, tilt_uid=t, dx_a=np.zeros(len(u)), dy_a=np.zeros(len(u)))
    ej, _ = _extract(P, reg, picks, image_shifts=str(f))
    st0 = os.stat(f)
    np.savez(f, uid=u, tilt_uid=t, dx_a=np.full(len(u), 6.0), dy_a=np.full(len(u), -4.0))
    assert os.stat(f).st_size == st0.st_size                        # the same size, and the old time stamp:
    os.utime(f, ns=(st0.st_atime_ns, st0.st_mtime_ns))              # only the content tells them apart
    reg["TomoExtract"].run(P, P.job(ej.id))
    b = TomoParticles.load(P, P.job(ej.id)).tilts
    assert np.array_equal(np.asarray(b["uid"]), u)
    dx = (np.asarray(b["x_px"]) - np.asarray(a["x_px"])) * APIX
    dy = (np.asarray(b["y_px"]) - np.asarray(a["y_px"])) * APIX
    assert np.allclose(dx, 6.0, atol=1e-3) and np.allclose(dy, -4.0, atol=1e-3), (dx[:4], dy[:4])


def test_cuts_are_kept_when_the_image_shifts_file_was_moved_away(tmp_path):
    """A resume with the picks and tilts unchanged after the job's image_shifts file was archived: the cuts made from
    it are kept as they are (main reused them without opening the file); cutting again would need the file."""
    import os
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    f = tmp_path / "shifts.npz"
    ej, _ = _extract(P, reg, picks)
    a = TomoParticles.load(P, ej).tilts
    u, t = np.asarray(a["uid"], np.int64), np.asarray(a["tilt_uid"], np.int64)
    np.savez(f, uid=u, tilt_uid=t, dx_a=np.full(len(u), 6.0), dy_a=np.full(len(u), -4.0))
    ej, _ = _extract(P, reg, picks, image_shifts=str(f))
    b = TomoParticles.load(P, P.job(ej.id)).tilts
    os.rename(f, tmp_path / "archived.npz")
    reg["TomoExtract"].run(P, P.job(ej.id))
    c = TomoParticles.load(P, P.job(ej.id)).tilts
    assert np.array_equal(np.asarray(c["x_px"]), np.asarray(b["x_px"]))


def test_class2d_refuses_images_of_tilts_without_a_defocus(tmp_path, monkeypatch):
    """Stacks cut without premultiplication keep a tilt whose CTF fit measured no defocus (not a number in its
    columns); the 2D source read it as 0, so with the lowest tilt failed every particle of the series was classified
    with a defocus of 0 A. It refuses, naming the images."""
    from celeris import tomo_class2d as tc
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P, reg, picks = _project(tmp_path, X, sub, part)
    ej, _ = _extract(P, reg, picks, premultiply_ctf=False)
    src = tc.tomo_source(P, ej.id)
    assert src.N == len(X) and np.isfinite(src.ctf).all() and (src.ctf[:, 0] > 1000).all()
    load = TomoParticles.load

    def failed(project, job, *a, **kw):
        tp = load(project, job, *a, **kw)
        rows = np.concatenate(src._rows)                 # (the lowest tilt's image of every particle)
        for c in ("defocus_u", "defocus_v"):
            v = np.array(tp.tilts[c], np.float64)
            v[rows[: len(rows) // 2]] = np.nan
            tp.tilts[c] = v
        return tp
    monkeypatch.setattr(TomoParticles, "load", staticmethod(failed))
    with pytest.raises(ValueError, match="have no CTF values"):
        tc.tomo_source(P, ej.id)


def test_the_relion_export_says_which_tilts_have_no_defocus(tmp_path):
    """A used tilt whose CTF fit measured no defocus was written into RELION's tilt-series files as the literal nan
    without a word (the Warp export of the same set warns). The export now gives a warning per series, and the job
    that wrote the files (here TomoPick) carries it in its summary."""
    from celeris.tomo_io import TiltSeriesSet, write_relion_tilt_series
    from celeris.star import read_star
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=str(tmp_path / "rel" / "tilt_series.star")))
    ts = TiltSeriesSet.load(P, j1)
    t0 = ts.table(0)
    on = np.flatnonzero(t0["enabled"].astype(bool).to_numpy())
    rows = ts.rows(0)[on[:2]]
    for c in ("defocus_u", "defocus_v"):
        v = np.array(ts.tilts[c], np.float64)
        v[rows] = np.nan
        ts.set_column(c, v)
    ts.save(P.job(j1.id))
    warns = []
    out = write_relion_tilt_series(P, TiltSeriesSet.load(P, j1), str(tmp_path / "rel_out"), warns=warns)
    assert len(warns) == 1 and f"{ts.series[0]['name']}: 2 tilts used have no CTF values" in warns[0]
    assert "RELION" in warns[0] and os.path.exists(out)
    pstar = str(tmp_path / "parts.star")
    particles_star(pstar, X, sub, part, np.arange(len(X)) % 2 + 1)
    j2 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j1.id), dict(mode="star", star=pstar))
    summ = reg["TomoPick"].run(P, j2)
    assert any("have no CTF values" in w for w in summ.get("warnings", ())), summ.get("warnings")

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""2D classification of tilt-stack particles (tomo_class2d.py) on simulated tilt series (CPU-capable):

- the source's image / CTF convention: every particle in the same orientation, so each one's tilt image nearest 0 deg
  is the same projection times its own premultiplied CTF (CTF^2 x dose weight^2). The Wiener average with the CTF the
  source gives (engine Optics.premultiplied) matches the true projection; the plain mean (a CTF^2-filtered average)
  and the average with the ordinary CTF (the stacks taken as unmultiplied) do not;
- uid round trip: Class2D on a TomoExtract -> Select of some classes -> TomoReconstructParticle / TomoRefine3D /
  TomoExtract take exactly the selected particles; tomography selections are refused by single-particle jobs and the
  other way round.
"""

import numpy as np
import pytest
import torch

import test_tomo_refine as tr
from celeris import jobs, tomojobs
from celeris import tomo_class2d as tc
from celeris.engine import Optics, ctf_2d, freqs
from celeris.tomo_io import tilt_matrices
from celeris.tomo_reconstruct import project_volume
from test_tomo_pick_extract import PSI


def _identity_rotations(n, rng):
    rng.normal(size=(n, 4))                       # (the same draws as random_rotations: the rest of the run unchanged)
    return np.repeat(np.eye(3)[None], n, 0)


def _wiener(ims, c, eps=1e-3):
    f = torch.fft.rfft2(torch.as_tensor(ims), norm="forward")
    c = torch.as_tensor(c, dtype=torch.float32)
    a = (c * f).sum(0) / ((c * c).sum(0) + eps * float((c * c).sum(0).mean()))
    return torch.fft.irfft2(a, s=ims.shape[-2:], norm="forward").numpy()


def _cc(a, b, res_a=13.0):
    from scipy.ndimage import gaussian_filter
    s = res_a / tr.APIX / 2.355
    a, b = gaussian_filter(a, s), gaussian_filter(b, s)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _band_cc(a, b, lo_a=16.0, hi_a=12.5):
    """Correlation of two images in a band of frequencies (Å)."""
    fa, fb = np.fft.rfft2(a), np.fft.rfft2(b)
    k = np.sqrt(np.fft.fftfreq(a.shape[0], tr.APIX)[:, None] ** 2 + np.fft.rfftfreq(a.shape[1], tr.APIX)[None] ** 2)
    m = (k > 1 / lo_a) & (k < 1 / hi_a)
    return float(np.real((fa[m] * np.conj(fb[m])).sum()) / np.sqrt((np.abs(fa[m]) ** 2).sum() * (np.abs(fb[m]) ** 2).sum()))


def test_lowest_tilt_ctf_convention(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "random_rotations", _identity_rotations)
    star, X, sub, part, vmap = tr.simulate(tmp_path, seed=1, noise=0.3)
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    src = tc.tomo_source(P, j3.id, tilt_images=1)
    assert src.N == n and src.box == tr.BOX and abs(src.apix - tr.APIX) < 1e-6
    assert np.all(src.tilt_deg < 1e-3) and np.all(src.n_images == 1)        # 0 deg: the first acquired
    assert src.optics.premultiplied and np.allclose(src.ctf[:, 5], 1.0)
    assert np.all(np.abs(src.ctf[:, 4]) < 1.0)                               # pre-exposure 0: no dose B
    ims = src.read_all()
    assert np.isfinite(ims).all() and ims.std() > 0
    # the projection each particle's 0-deg image holds (white: the extraction inverts the dark tilt images)
    A0 = tilt_matrices(np.zeros(1), np.zeros(1), np.full(1, PSI))
    truth = project_volume(vmap, tr.APIX, A0, np.zeros((1, 2)), (tr.BOX, tr.BOX), device="cpu")[0]
    fy, fx = freqs(src.box, "cpu")
    ctf_p = torch.as_tensor(src.ctf, dtype=torch.float32)
    c2 = ctf_2d(ctf_p, src.optics, fy, fx, src.box * src.apix).numpy()
    assert (c2 >= 0).all()
    plain = Optics(src.optics.voltage_kv, src.optics.cs_mm, src.optics.q0)
    c1 = ctf_2d(ctf_p, plain, fy, fx, src.box * src.apix).numpy()
    right, as_plain = _cc(_wiener(ims, c2), truth), _cc(_wiener(ims, c1), truth)
    mean = _cc(ims.mean(0), truth)
    assert right > 0.9 and right > mean + 0.2, (right, mean)
    # beyond the CTF's first zero (17 Å at 1.5 µm, 6 Å pixels) the ordinary CTF flips the sign: anti-correlated there
    band = _band_cc(_wiener(ims, c2), truth), _band_cc(_wiener(ims, c1), truth)
    assert band[0] > 0.6 and band[1] < 0.0, (right, as_plain, band)
    # several tilts: within 10 deg of the nearest, summed, scales and dose weights added up
    s3 = tc.tomo_source(P, j3.id, tilt_images=3)
    assert np.all(s3.n_images == 3) and np.allclose(s3.ctf[:, 5], 3.0, atol=0.05)
    assert np.all(s3.ctf[:, 4] > 0)                                          # pre-exposure 3 and 6: a dose B
    i3 = s3.read_all()
    c3 = ctf_2d(torch.as_tensor(s3.ctf, dtype=torch.float32), s3.optics, fy, fx, s3.box * s3.apix).numpy()
    assert _cc(_wiener(i3, c3), truth) > 0.85


def _two_kinds(tmp_path):
    """Tilt series of particles and featureless blobs (junk) at random orientations through TomoExtract."""
    a = tr.particle()
    z, y, x = np.mgrid[:tr.BOX, :tr.BOX, :tr.BOX].astype(np.float32) - tr.BOX // 2
    blob = 2.5 * np.exp(-0.5 * (x ** 2 + y ** 2 + z ** 2) / 4.0 ** 2).astype(np.float32)
    star, X, sub, part, _ = tr.simulate(tmp_path, seed=5, noise=0.5, spacing=20, size=256, maps=[a, blob])
    which = tr.simulate.which
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    return P, reg, j3, which


def test_select_uids_into_tomo_jobs(tmp_path):
    P, reg, j3, which = _two_kinds(tmp_path)
    from celeris.jobinputs import suggest_next          # the extraction's page offers the 2D classification
    P.set_status(P.job(j3.id), "finished", P.summary_of(j3))
    nxt = [s for s in suggest_next(P, j3.id) if s.get("type") == "Class2D"]
    assert nxt and nxt[0]["inputs"].get("particles") in (j3.id, str(j3.id)), suggest_next(P, j3.id)
    c = jobs.new_job(P, "Class2D", dict(particles=j3.id), dict(n_classes=2, n_iter=6, min_per_class=0,
                                                                max_res_a=14.0))
    assert P.job(c.id).params["particles"] == j3.id
    sc = jobs.registry()["Class2D"].run(P, c)
    assert sc["particles"] == P.summary_of(j3)["particles"] and sc["tomo"]["tilt_images"] == 1
    assert P.job(c.id).find("classes.mrcs") and P.job(c.id).find("gallery.png")
    t = P.table(c, "particles").read(["uid", "cls"])
    big = int(np.bincount(t["cls"]).argmax()) + 1
    sel = jobs.select_classes(P, c.id, [big])
    want = np.sort(t["uid"][t["cls"] == big - 1])
    assert np.array_equal(np.sort(P.selected_uids(sel)), want)
    assert tc.is_tomo(P, sel) and tc.is_tomo(P, c)
    # a reconstruction of the selection: exactly its particles
    j4 = jobs.new_job(P, "TomoReconstructParticle", dict(stacks=sel.id), dict(sym="C1", diameter_a=150.0))
    assert P.job(j4.id).params["extract"] == j3.id
    s4 = reg["TomoReconstructParticle"].run(P, j4)
    assert s4["particles"] == len(want), s4
    from celeris import tomo_refine as tf
    q = tf.read_poses(P, j4.id)
    assert np.array_equal(np.sort(q["uid"]), want)
    # a refinement made on it takes it too (made, not run), and a re-extraction cuts only those picks
    j5 = jobs.new_job(P, "TomoRefine3D", dict(stacks=sel.id), dict(sym="C1"))
    assert P.job(j5.id).params["stacks"] == sel.id
    j6 = tomojobs.new_job(P, "TomoExtract", dict(picks=sel.id), dict(bin=1.0, box=48, crop=tr.BOX, max_dose=0.0,
                                                                      layout="series", dtype="float32"))
    assert P.job(j6.id).params["select"] == sel.id and P.job(j6.id).params["picks"] == P.job(j3.id).params["picks"]
    s6 = reg["TomoExtract"].run(P, j6)
    assert s6["particles"] == len(want)
    # run again (and the dashboard's copy, jobspec.input_refs): the Select is its input again, not the picks behind it
    # (the rerun took params["picks"]: every pick, the discarded particles back)
    j7, _ = jobs.rerun(P, j6.id)
    assert P.job(j7.id).params["select"] == sel.id and P.job(j7.id).params["picks"] == P.job(j6.id).params["picks"]
    # a Class2D of the selection (2D again on the kept particles), one of a refinement's particles
    c2 = jobs.new_job(P, "Class2D", dict(particles=sel.id), dict(n_classes=2, n_iter=2, min_per_class=0))
    assert tc.tomo_source(P, P.job(c2.id).params["particles"]).N == len(want)
    assert tc.tomo_source(P, j4.id).N == len(want)
    # tomography particles stay out of single-particle jobs, and single-particle selections out of tomography jobs
    with pytest.raises(ValueError, match="tomography particles"):
        jobs.new_job(P, "Refine3D", dict(particles=sel.id), dict(symmetry="C1"))
    from celeris.jobinputs import candidates
    assert sel.id not in [x["id"] for x in candidates(P, "Refine3D", "particles")]
    assert sel.id in [x["id"] for x in candidates(P, "TomoRefine3D", "stacks")]
    assert j3.id in [x["id"] for x in candidates(P, "Class2D", "particles")]
    assert sel.id in [x["id"] for x in candidates(P, "Class2D", "particles")]

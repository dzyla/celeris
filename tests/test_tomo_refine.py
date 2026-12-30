# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram averaging on simulated tilt series (CPU-capable): an asymmetric particle placed in a tomogram at known
positions and orientations (rotated in real space: map -> tomogram = Ms Mp), projected (tomo_reconstruct.project_volume,
RELION 5 geometry), given each tilt's CTF along the tilted plane and its dose damage, plus noise; then TomoImport ->
TomoPick (RELION star) -> TomoExtract (premultiplied stacks) -> TomoReconstructParticle / TomoRefine3D.

- reconstruction at the true poses: the map agrees with the particle (an independent check of the composite
  orientation A_t Ms Mp, the per-tilt shifts and the CTF^2 x dose^2 weights);
- refinement from poses off by a few degrees and positions off by a few Å, against the particle low-passed to 30 Å:
  the orientations and positions come back, and the half maps (gold standard: subsets of the star) agree.
"""

import os

import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch

from celeris import tomo_pick as tk
from celeris import tomo_refine as tf
from celeris import tomo_refine_run, tomo_refine_set, tomo_refine_terms, tomo_refine_out
from celeris import tomojobs
from celeris.engine import Optics
from celeris.project import Project
from celeris.star import write_star
from celeris.tomo_extract import dose_weight
from celeris.tomo_io import tilt_matrices
from celeris.tomo_reconstruct import project_volume
from test_tomo_pick_extract import HAND, PSI, write_relion_series
from tomo_sim import ctf_gradient_series

APIX = 6.0
TILTS = np.arange(-60, 61, 4.0)
BOX = 28
SHAPE = (40, 192, 192)                      # tomogram (z, y, x) voxels
DEFOCUS = 15000.0


def particle(box=BOX, seed=3):
    """An asymmetric particle: Gaussian blobs of different sizes inside a radius of 9 px, dense = bright."""
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[:box, :box, :box].astype(np.float32) - box // 2
    v = np.zeros((box, box, box), np.float32)
    for _ in range(9):
        c = rng.uniform(-6, 6, 3)
        s = rng.uniform(1.2, 2.4)
        v += rng.uniform(0.6, 1.0) * np.exp(-0.5 * ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / s ** 2)
    for _ in range(40):                      # "atoms": detail out to Nyquist (the CTF fits need high frequencies)
        c = rng.uniform(-7, 7, 3)
        v += 0.8 * np.exp(-0.5 * ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / 0.7 ** 2)
    return v


def random_rotations(n, rng):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def small_rotations(n, deg, rng):
    """Rotations by deg about random axes (n, 3, 3)."""
    ax = rng.normal(size=(n, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    a = np.radians(deg)
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    K = K - K.transpose(0, 2, 1)
    return np.eye(3)[None] + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def angle_deg(A, B):
    tr = np.einsum("nij,nij->n", A, B)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def simulate(tmp_path, seed=0, noise=1.0, shift_err=None, defocus_err=None, spacing=28, size=192, warp=None,
             image_ctf=None, image_bfactor=None, maps=None, motion=None, name="TS_sim", kv=300.0, folder="rel",
             depth=3, amps=None):
    """Tilt series star, the particles' true positions (Å), subtomogram / particle angles, the particle map.
    shift_err (T, 2) Å / defocus_err (T,) Å: added to the star's alignment shifts / defocus (the images keep the
    true ones). warp {tilt index: f(x_px, y_px) -> (dx, dy) Å}: those tilt images warped (content at a pixel moved by
    f there; tomo_sim.warp_image), the star unchanged. image_ctf {tilt index: (U, V, angle)} / image_bfactor {tilt
    index: B (Å^2)}: those tilt images' CTF at the centre / an extra B-factor beyond the dose damage (the star keeps
    DEFOCUS +- 150, 30 deg). maps: several particles, particle i being maps[(i // 2) % len(maps)] (simulate.which).
    motion: a function (X (n, 3) Å, pre-exposure) -> (n, 3) Å, each particle's displacement in the tilt with that
    pre-exposure (per-particle beam-induced motion; the star keeps X). name / kv / folder: the series' name, its
    voltage (CTF and dose damage of the images, and the star's) and the star's folder under tmp_path. depth: the
    particles' centres within +- this many voxels of the tomogram's middle plane (SHAPE[0] // 2). amps: a function
    n -> (n,) amplitudes, particle i placed as amps[i] x its map (per-particle contrast; simulate.amps holds them)."""
    rng = np.random.default_rng(seed)
    vmap = particle()
    shape = (SHAPE[0], size, size)
    nz, ny, nx = shape
    vol = np.zeros(shape, np.float32)
    g = range(spacing, size - 20, spacing)
    cs = [(cx, cy, nz // 2 + int(rng.integers(-depth, depth + 1))) for cy in g for cx in g]
    n = len(cs)
    Ms = random_rotations(n, rng)
    Mp = random_rotations(n, rng)
    h = BOX // 2
    simulate.which = (np.arange(n) // 2) % len(maps) if maps else np.zeros(n, int)
    simulate.amps = np.ones(n) if amps is None else np.asarray(amps(n), np.float64)
    for (cx, cy, cz), R, k, a in zip(cs, Ms @ Mp, simulate.which, simulate.amps):
        vm = maps[k] if maps else vmap
        vol[cz - h:cz + h, cy - h:cy + h, cx - h:cx + h] += (tk.rotate(torch.as_tensor(vm), torch.as_tensor(R[None]))[0]
                                                             .numpy() * (1.0 if amps is None else np.float32(a)))
    X = np.array([[(cx - nx // 2) * APIX, (cy - ny // 2) * APIX, (cz - nz // 2) * APIX] for cx, cy, cz in cs])
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    shifts = rng.normal(0, 10, (len(TILTS), 2))
    im = size + 32
    order = np.argsort(np.abs(TILTS), kind="stable")
    pre = np.empty(len(TILTS))
    pre[order] = 3.0 * np.arange(len(TILTS))                         # as write_relion_series
    if motion is None:
        ims = -project_volume(vol, APIX, A, shifts, (im, im))
    else:                                                            # every tilt from its own volume
        from scipy.ndimage import shift as nd_shift
        X0 = np.array([[(cx - nx // 2) * APIX, (cy - ny // 2) * APIX, (cz - nz // 2) * APIX] for cx, cy, cz in cs])
        boxes = [tk.rotate(torch.as_tensor(maps[k] if maps else vmap), torch.as_tensor(R[None]))[0].numpy()
                 * (1.0 if amps is None else np.float32(a)) for R, k, a in zip(Ms @ Mp, simulate.which, simulate.amps)]
        ims = np.zeros((len(TILTS), im, im), np.float32)
        for t in range(len(TILTS)):
            d = np.asarray(motion(X0, pre[t]), np.float64) / APIX                  # (n, 3) px: x, y, z
            v_t = np.zeros(shape, np.float32)
            for (cx, cy, cz), b, dd in zip(cs, boxes, d):
                v_t[cz - h:cz + h, cy - h:cy + h, cx - h:cx + h] += nd_shift(b, (dd[2], dd[1], dd[0]), order=3,
                                                                             mode="constant")
            ims[t] = -project_volume(v_t, APIX, A[t:t + 1], shifts[t:t + 1], (im, im))[0]
    ctfs = [(DEFOCUS + 150, DEFOCUS - 150, 30.0)] * len(TILTS)
    for t, c in (image_ctf or {}).items():
        ctfs[t] = c
    ims = ctf_gradient_series(ims, APIX, A, shifts, ctfs, Optics(kv, 2.7, 0.1), HAND, levels=24)
    k = torch.sqrt(torch.fft.fftfreq(im, APIX)[:, None] ** 2 + torch.fft.rfftfreq(im, APIX)[None] ** 2)
    for t in range(len(TILTS)):                                      # dose damage, as the extraction's dose weight
        f = torch.fft.rfft2(torch.as_tensor(ims[t])) * dose_weight(k, torch.tensor([pre[t]]), kv)[0]
        if image_bfactor and t in image_bfactor:
            f = f * torch.exp(-image_bfactor[t] * k ** 2 / 4)
        ims[t] = torch.fft.irfft2(f, s=(im, im)).numpy()
    for t, f in (warp or {}).items():
        from tomo_sim import warp_image
        ims[t] = warp_image(ims[t], APIX, f)
    ims += rng.normal(0, noise * ims.std(), ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp_path / folder), name, ims, TILTS,
                               shifts + (0 if shift_err is None else shift_err),
                               DEFOCUS + (0 if defocus_err is None else defocus_err), APIX, (nx, ny, nz), kv=kv)
    return star, X, tk.euler(Ms), tk.euler(Mp), vmap


def particles_star(path, X, sub, part, subset):
    n = len(X)
    df = pd.DataFrame(dict(rlnTomoName=["TS_sim"] * n, rlnCenteredCoordinateXAngst=X[:, 0],
                           rlnCenteredCoordinateYAngst=X[:, 1], rlnCenteredCoordinateZAngst=X[:, 2],
                           rlnTomoSubtomogramRot=sub[:, 0], rlnTomoSubtomogramTilt=sub[:, 1],
                           rlnTomoSubtomogramPsi=sub[:, 2], rlnAngleRot=part[:, 0], rlnAngleTilt=part[:, 1],
                           rlnAnglePsi=part[:, 2], rlnRandomSubset=subset))
    write_star(path, {"particles": df})


def map_cc(a, b, res_a=None, band_a=None):
    """Correlation of two maps, low-passed to res_a; band_a: minus their low-pass to band_a (a band-pass: the
    particle's features, not its overall blob)."""
    if res_a:
        a, b = _lp(a, res_a), _lp(b, res_a)
    if band_a:
        a, b = a - _lp(a, band_a), b - _lp(b, band_a)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _lp(v, res_a):
    n = v.shape[0]
    k = np.fft.fftfreq(n, APIX)
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + np.fft.rfftfreq(n, APIX)[None, None] ** 2)
    return np.fft.irfftn(np.fft.rfftn(v) * np.exp(-0.5 * (kk * res_a) ** 2), s=v.shape, axes=(0, 1, 2))


def project_with_stacks(tmp_path, X, sub, part, subset, box=48, crop=BOX, layout="series"):
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=str(tmp_path / "rel" / "tilt_series.star")))
    star = str(tmp_path / "parts.star")
    particles_star(star, X, sub, part, subset)
    j2 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j1.id), dict(mode="star", star=star))
    reg["TomoPick"].run(P, j2)
    j3 = tomojobs.new_job(P, "TomoExtract", dict(picks=j2.id), dict(bin=1.0, box=box, crop=crop, max_dose=0.0,
                                                                    layout=layout, dtype="float32"))
    reg["TomoExtract"].run(P, j3)
    return P, reg, j3


def test_reconstruct_at_true_poses(tmp_path, monkeypatch):
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    assert P.summary_of(j3)["particles"] == n
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    s4 = reg["TomoReconstructParticle"].run(P, j4)
    with mrcfile.open(P.job(j4.id).find("map_nomask.mrc")) as m:
        rec = np.array(m.data)
    assert rec.shape == vmap.shape
    c20, c12 = map_cc(rec, vmap, 20.0), map_cc(rec, vmap, 13.0)
    # stacks read on demand (memory-mapped: as when they are larger than a quarter of the free memory) = in memory
    S = tf.TomoSet.load(P, j3.id)
    monkeypatch.setattr(tf, "_mem_available", lambda: 1.0)
    monkeypatch.setattr(tomo_refine_set, "_mem_available", lambda: 1.0)
    Sm = tf.TomoSet.load(P, j3.id, dev="cpu")
    assert isinstance(Sm.img, tf._MappedImages)
    assert torch.equal(Sm.img[5:40].float(), S.img[5:40].float().cpu())
    # the wrong composite orders reconstruct something else
    S.Mp = S.Mp.transpose(1, 2).contiguous()
    h = tf.reconstruct_halves(S, S.c, "C1")
    wrong = map_cc((0.5 * (h[0].real() + h[1].real())).cpu().numpy(), vmap, 13.0, 30.0)
    cb = map_cc(rec, vmap, 13.0, 30.0)
    assert c20 > 0.95 and c12 > 0.9 and cb > 0.7 and wrong < 0.4, (c20, c12, cb, wrong)
    assert s4["resolution_sphere_a"] < 20, s4
    sm = s4["solvent_mask"]                                           # the report mask's cut check (masking.py)
    assert sm["kind"] in ("auto", "auto widened") and sm["density_outside"] <= 0.02 and 0 < sm["box_share"] < 1, sm
    _says_not_assessed(P, j4)
    assert not any("template matching" in w for w in s4.get("warnings", []))    # RELION picks: no template-bias note
    for f in ("half1_unfil.mrc", "half2_unfil.mrc", "map.mrc", "mask.mrc", "fsc.png", "fsc.json"):
        assert P.job(j4.id).find(f), f
    q = tf.read_poses(P, j4.id)                                       # the poses it was made at
    assert len(q["uid"]) == n
    assert np.allclose(np.sort(q["tilt"]), np.sort(part[:, 1]), atol=1e-2)


def test_reconstruct_particle_mask_setting(tmp_path):
    """TomoReconstructParticle's mask: none = the soft sphere, a .mrc = that mask (FSC, map.mrc, mask.mrc), each in the
    summary's solvent_mask with its cut check; a version-1 job reads as mask auto."""
    from celeris.jobspec import settings_of
    from celeris.maputil import read_mrc, write_mrc
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0,
                                                                                 mask="none"))
    s4 = reg["TomoReconstructParticle"].run(P, j4)
    assert s4["solvent_mask"]["kind"] == "sphere (mask none)", s4["solvent_mask"]
    m4, apix = read_mrc(P.job(j4.id).find("mask.mrc"))
    path = str(tmp_path / "given_mask.mrc")
    g = (np.indices(m4.shape) - m4.shape[0] // 2) ** 2
    given = (np.sqrt(g.sum(0)) * apix < 70).astype(np.float32)        # a ball of 140 A: holds the 150 A particle
    write_mrc(path, given, apix)
    j5 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0, mask=path))
    s5 = reg["TomoReconstructParticle"].run(P, j5)
    assert s5["solvent_mask"]["kind"] == "given", s5["solvent_mask"]
    m5, _ = read_mrc(P.job(j5.id).find("mask.mrc"))
    assert np.allclose(m5, given, atol=1e-4)
    assert s5["resolution_a"] == s5["resolution_solvent_mask_a"]
    job = P.job(j5.id)
    job.params.pop("mask")
    job.params["settings_version"] = 1
    assert settings_of(job, tf.TomoReconstructParticleSettings).mask == "auto"
    # mask auto at a helical refinement's poses (helical_pose_mask stubbed: its mask a short cylinder): map.mrc and the
    # headline in the automatic mask, the helical mask only as an extra FSC (fsc_mask, resolution_helical_mask_a)
    from celeris.helical import helical_masks
    calls = []

    def stub(project, stacks, b, apix_, dev, log=print):
        calls.append(b)
        return (helical_masks(b, apix_, 60.0, 0.0, 0.3, dev)[1],
                dict(job="004_helix", outer_diameter_a=120.0, inner_diameter_a=0.0, z_percentage=0.3))
    import pytest
    mp = pytest.MonkeyPatch()
    mp.setattr(tf, "helical_pose_mask", stub)
    try:
        j6 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
        s6 = reg["TomoReconstructParticle"].run(P, j6)
    finally:
        mp.undo()
    assert calls and s6["solvent_mask"]["kind"] in ("auto", "auto widened"), s6["solvent_mask"]
    assert s6["fsc_mask"]["kind"] == "helical" and s6["fsc_mask"]["from"]["job"] == "004_helix"
    assert s6["resolution_helical_mask_a"] == s6["fsc_mask"]["resolution_a"] and s6["helical_poses"] == "004_helix"
    assert s6["resolution_a"] == s6["resolution_solvent_mask_a"]
    m6, _ = read_mrc(P.job(j6.id).find("mask.mrc"))
    hm = helical_masks(m6.shape[0], apix, 60.0, 0.0, 0.3, "cpu")[1].numpy()
    assert not np.allclose(m6, hm, atol=1e-2)                  # map.mrc / mask.mrc: not the helical z taper


def _says_not_assessed(P, j):
    """U05: a tomography map job has no half-set record and says so (validation_scope: the FSC card, methods.md) rather
    than showing nothing; it never claims a status."""
    from celeris.validation import NOT_ASSESSED, report_line
    s = P.summary_of(j)
    assert "validation" not in s
    sc = s["validation_scope"]
    assert sc["assessed"] is False and sc["status"] == "not_assessed" and "tilt series" in sc["summary"]
    assert report_line(s).startswith(NOT_ASSESSED)


def test_mapped_relion_layout(tmp_path, monkeypatch):
    """The default RELION layout (one stack per particle) larger than the memory budget is read memory-mapped too,
    with at most MAX_OPEN_STACKS files open: the same images and the same reconstruction as loaded in memory."""
    import os
    star, X, sub, part, vmap = simulate(tmp_path, noise=0.5)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1), layout="relion")
    S = tf.TomoSet.load(P, j3.id, dev="cpu")
    assert not isinstance(S.img, tf._MappedImages)
    monkeypatch.setattr(tf, "_mem_available", lambda: 1.0)
    monkeypatch.setattr(tomo_refine_set, "_mem_available", lambda: 1.0)
    monkeypatch.setattr(tf, "MAX_OPEN_STACKS", 4)
    monkeypatch.setattr(tomo_refine_set, "MAX_OPEN_STACKS", 4)
    root = os.path.realpath(str(tmp_path)) + os.sep              # (the stacks read where they are, not from scratch)
    monkeypatch.setattr(tomo_refine_set.scratch, "local_path", lambda path, copy=True: path)

    def stacks_open():                                            # (this test's stacks: others' open files don't count)
        fds = ((f, os.path.join("/proc/self/fd", f)) for f in os.listdir("/proc/self/fd"))
        return sum(r.startswith(root) and r.endswith((".mrc", ".mrcs"))
                   for r in (os.path.realpath(q) for _, q in fds if os.path.exists(q)))
    check_fds = os.path.isdir("/proc/self/fd")
    Sm = tf.TomoSet.load(P, j3.id, dev="cpu")
    assert isinstance(Sm.img, tf._MappedImages)
    assert len(Sm.img.paths) == n and len(Sm.img) == S.m
    most = 0
    for a in range(0, S.m, 37):                                   # batches across particles: files opened, closed
        assert torch.equal(Sm.img[a:a + 37].float(), S.img[a:a + 37].float())
        assert len(Sm.img._open) <= 4
        if check_fds:
            most = max(most, stacks_open())
            assert most <= 2 * 4                                  # (a file and its mapping each)
    assert Sm.img.opened >= n and (most > 0 or not check_fds)     # (the count sees this test's stacks)
    h0 = tf.reconstruct_halves(S, S.c, "C1")
    h1 = tf.reconstruct_halves(Sm, Sm.c, "C1")
    for a, b in zip(h0, h1):
        assert torch.allclose(a.real(), b.real(), atol=1e-5)


def test_refine_recovers_poses(tmp_path):
    rng = np.random.default_rng(5)
    star, X, sub, part, vmap = simulate(tmp_path, seed=1, noise=1.0)
    n = len(X)
    Mp_true = tk.matrices(part)
    Mp_start = small_rotations(n, 5.0, rng) @ Mp_true
    dX = rng.normal(0, 1, (n, 3))
    dX *= 7.0 / np.linalg.norm(dX, axis=1, keepdims=True)              # 7 Å off
    P, reg, j3 = project_with_stacks(tmp_path, X + dX, sub, tk.euler(Mp_start), (np.arange(n) % 2 + 1))
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(_lp(vmap, 30.0).astype(np.float32))
        m.voxel_size = APIX
    j4 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", n_iter=8, res_start_a=25.0,
                                                                     reference_map=ref, diameter_a=150.0,
                                                                     sharpen=False, mask="none"))
    s4 = reg["TomoRefine3D"].run(P, j4)
    q = tf.read_poses(P, j4.id)
    from celeris.tomo_extract import TomoParticles
    tp = TomoParticles.load(P, j3.id)
    k = {int(u): i for i, u in enumerate(tp.particles["uid"])}
    # particles in star order (TomoPick numbers them by their row): number - 1
    num = np.asarray(tp.particles["number"]) - 1
    i_q = np.array([k[int(u)] for u in q["uid"]])
    truth = num[i_q]
    Mp = tk.matrices(np.c_[q["rot"], q["tilt"], q["psi"]])
    err0 = angle_deg(Mp_start[truth], Mp_true[truth])
    # each half map may turn a little as a whole (gold standard: nothing ties a half's frame to the start once it is
    # rebuilt from its particles; ~1 deg per half here, from 18 particles a half): errors in each half's own frame
    err = np.zeros(n)
    for h in (0, 1):
        sel = q["half"] == h
        G = np.einsum("nji,njk->nik", Mp_true[truth][sel], Mp[sel]).mean(0)
        u, _, vt = np.linalg.svd(G)
        G = u @ vt
        assert angle_deg(G[None], np.eye(3)[None])[0] < 6.0
        err[sel] = angle_deg(Mp[sel], Mp_true[truth][sel] @ G)
    o = np.c_[q["origin_x_a"], q["origin_y_a"], q["origin_z_a"]]
    Ms = tk.matrices(sub)[truth]
    Xr = (X + dX)[truth] - np.einsum("nij,nj->ni", Ms, o)
    perr = np.linalg.norm(Xr - X[truth], axis=1)
    assert np.median(err0) > 4.5
    assert np.median(err) < 1.0 and np.percentile(err, 90) < 2.0, (np.median(err), err)
    assert np.median(perr) < 1.5, (np.median(perr), perr)          # (sub-pixel origins: the grid step is 3 Å)
    assert s4["resolution_sphere_a"] < 22, s4
    # the reported move is of the whole pose Ms Mp from its start (~5 deg here), not of Mp from the identity
    assert 2.0 < s4["orientation_change_deg_median"] < 8.0, s4["orientation_change_deg_median"]
    # re-extraction from the refined poses: positions and angles carried over
    j5 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id), dict(bin=1.0, box=48, crop=BOX, max_dose=0.0,
                                                                    layout="series", dtype="float32"))
    reg["TomoExtract"].run(P, j5)
    tp5 = TomoParticles.load(P, j5.id)
    assert tp5.n == n
    j6 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j5.id), dict(sym="C1", diameter_a=150.0))
    s6 = reg["TomoReconstructParticle"].run(P, j6)
    assert s6["resolution_sphere_a"] < 22, s6


def _rot_prior_runs(tmp, noise, offset, sigmas, n_iter, **extra):
    """TomoRefine3D at each sigma_rot_deg on simulated particles started offset deg (either sign) off their true rot;
    per half set, the median |turn about the map's z axis| from the start pose (rot_change)."""
    from celeris.tomo_extract import TomoParticles
    rng = np.random.default_rng(3)
    star, X, sub, part, vmap = simulate(tmp, seed=1, noise=noise)
    n = len(X)
    start = np.asarray(part, np.float64).copy()
    start[:, 0] += offset * rng.choice([-1.0, 1.0], n)
    P, reg, j3 = project_with_stacks(tmp, X, sub, start, (np.arange(n) % 2 + 1))
    ref = str(tmp / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(_lp(vmap, 30.0).astype(np.float32))
        m.voxel_size = APIX
    tp = TomoParticles.load(P, j3.id)
    k = {int(u): i for i, u in enumerate(tp.particles["uid"])}
    moved = {}
    for sig in sigmas:
        j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(
            sym="C1", n_iter=n_iter, res_start_a=25.0, reference_map=ref, diameter_a=150.0, sharpen=False,
            mask="none", sigma_rot_deg=sig, **extra))
        reg["TomoRefine3D"].run(P, j)
        q = tf.read_poses(P, j.id)
        truth = (np.asarray(tp.particles["number"]) - 1)[np.array([k[int(u)] for u in q["uid"]])]
        d = tf.rot_change(torch.as_tensor(tk.matrices(start[truth])),
                          torch.as_tensor(tk.matrices(np.c_[q["rot"], q["tilt"], q["psi"]]))).numpy()
        half = np.asarray(q["half"])
        assert set(half.tolist()) == {0, 1}
        moved[sig] = [float(np.median(np.abs(d[half == h]))) for h in (0, 1)]
    return moved


def test_rot_prior_holds_rot_on_noisy_data_and_a_tight_one_overrides_the_data(tmp_path):
    """sigma_rot_deg (helical sub-particles keep their element): on noisy particles started at the truth, the turn
    about the axis wanders without the prior and stays within a few sigma with it; a very tight prior holds particles
    started 8 deg off their true rot (either sign) where the clean data alone pull them back - in both half sets
    (wiring of both the prior and its centre)."""
    (tmp_path / "noisy").mkdir()
    m = _rot_prior_runs(tmp_path / "noisy", NOISY, 0.0, (0.0, 1.0), 6)
    for h in (0, 1):
        assert m[1.0][h] < 3.0 and m[0.0][h] > 2 * m[1.0][h], m       # noisy, start = truth: free wanders, prior holds
    (tmp_path / "clean").mkdir()
    m = _rot_prior_runs(tmp_path / "clean", 1.0, 8.0, (0.0, 0.05), 4)
    for h in (0, 1):
        assert m[0.0][h] > 5.0 and m[0.05][h] < 1.5, m                # clean data win over nothing; 0.05 deg wins


def test_rot_prior_in_the_global_search(tmp_path):
    """The rot prior in the exhaustive search (_global_best, its start poses sliced per batch for both half sets):
    one global iteration over spins every 8 deg takes particles started 8 deg off back to their true rot, and a 0.05
    deg prior keeps them at their start."""
    m = _rot_prior_runs(tmp_path, 1.0, 8.0, (0.0, 0.05), 1, global_iters=1, global_step_deg=8.0, global_cone_deg=10.0)
    for h in (0, 1):
        assert m[0.0][h] > 5.0 and m[0.05][h] < 1.0, m


NOISY = 25.0


def _hook_set(tmp_path):
    rng = np.random.default_rng(5)
    star, X, sub, part, vmap = simulate(tmp_path, seed=1, noise=1.0)
    n = len(X)
    Mp_start = small_rotations(n, 3.0, rng) @ tk.matrices(part)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, tk.euler(Mp_start), (np.arange(n) % 2 + 1))
    return P, reg, j3, vmap


def test_headline_in_the_whole_map_mask_whatever_the_last_iteration_ran_in(tmp_path):
    """mask auto: the headline FSC is measured in the mask write_outputs makes from the whole map, whether the last
    iteration ran in its own mask or in the sphere; that iteration's mask stays the alignment's and mask.mrc / map.mrc
    (later jobs read them), its curve a secondary entry in fsc.json. The refined maps and poses are not touched. Before:
    the headline was the last iteration's mask's, so a run alternating between that mask and the sphere reported
    either (a Live STA round: 20.33 A in the iteration's mask, 12.80 A in the whole map's on the same halves)."""
    import copy
    import json
    from celeris import abinitio as ab
    from celeris.maputil import read_mrc
    P, reg, j3, vmap = _hook_set(tmp_path)
    dev = torch.device("cpu")
    S = tf.TomoSet.load(P, j3.id, dev, log=lambda *a: None)
    out = tf.refine(S, "reconstruct", sym="C1", n_iter=2, res_start=25.0, diameter_a=150.0, solvent_mask="auto",
                    solvent_from_a=1000.0, dev=dev, log=lambda *a: None)
    assert out["mask"] is not None and not out.get("mask_given")        # the last iteration ran in its own mask
    keep = {k: out[k].clone() for k in ("map", "mask")} | {"halves": [h.clone() for h in out["halves"]]}
    Mp, off = S.Mp.clone(), S.off.clone()
    summ = {}
    for kind, o in (("masked", out), ("sphere", dict(copy.copy(out), mask=None))):
        j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0), kind)
        summ[kind] = tf.write_outputs(P, j, S, o, "C1", 150.0, kind, log=lambda *a: None)
        summ[kind]["job"] = j
    # nothing refined was touched: maps, halves, poses as refine left them, and in the files
    for a, b in ((out["map"], keep["map"]), (out["mask"], keep["mask"]), *zip(out["halves"], keep["halves"])):
        assert torch.equal(a, b)
    assert torch.equal(S.Mp, Mp) and torch.equal(S.off, off)
    jm, js = summ["masked"]["job"], summ["sphere"]["job"]
    for name, v in (("map_nomask.mrc", out["map"]), ("half1_unfil.mrc", out["halves"][0]),
                    ("half2_unfil.mrc", out["halves"][1]), ("mask.mrc", out["mask"])):
        assert np.array_equal(read_mrc(jm.find(name))[0], v.numpy().astype(np.float32)), name
    # the headline: the same mask and number either way
    for k in ("resolution_a", "resolution_solvent_mask_a", "resolution_tight_a", "resolution_loose_a"):
        assert summ["masked"][k] == summ["sphere"][k], (k, summ["masked"][k], summ["sphere"][k])
    fm = read_mrc(jm.find("fsc_mask.mrc"))[0]
    assert np.array_equal(fm, read_mrc(js.find("mask.mrc"))[0])
    assert not np.array_equal(fm, out["mask"].numpy())
    from celeris import sharpen                    # a sharpening in mask.mrc is labelled as the iteration mask's
    assert sharpen._alignment_mask(jm, jm.find("mask.mrc")) and not sharpen._alignment_mask(js, js.find("mask.mrc"))
    h1, h2 = out["halves"]
    f_it = ab.corrected_masked_fsc(h1, h2, out["mask"])
    assert summ["masked"]["resolution_iteration_mask_a"] == round(ab.resolution_from_fsc(f_it, S.box_a), 2)
    assert "resolution_iteration_mask_a" not in summ["sphere"]
    cv = json.load(open(jm.find("fsc.json"), encoding="utf-8"))["curves"]
    it_curve = np.array([np.nan if x is None else x for x in cv["iteration_mask"]], float)
    n = min(len(it_curve), len(f_it))
    ok = np.isfinite(it_curve[:n])
    assert ok.sum() > 5 and np.allclose(it_curve[:n][ok], f_it.numpy()[:n][ok], atol=1e-3)


def test_later_jobs_start_from_the_last_iteration_masks_resolution(tmp_path, monkeypatch):
    """TomoCtfRefine / TomoPolish (fit band), TomoClass3D (working resolution) and a subtomogram refinement's reference
    low-pass read a TomoRefine3D's resolution_iteration_mask_a when it has one: the number resolution_solvent_mask_a
    held before the headline moved to the whole map's mask, so they run exactly as before; else as before."""
    from celeris import sta3d_job, tomo_class3d, tomo_ctfrefine
    assert tf.working_resolution({"resolution_iteration_mask_a": 7.0, "resolution_solvent_mask_a": 9.0,
                                  "resolution_a": 9.0}) == 7.0
    assert tf.working_resolution({"resolution_solvent_mask_a": 9.0, "resolution_a": 8.0}) == 9.0
    assert tf.working_resolution({"resolution_a": 8.0}) == 8.0
    assert tf.working_resolution({"resolution_a": 8.0}, fallback=False) == 0.0
    P, reg, j3, vmap = _hook_set(tmp_path)
    j4 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", n_iter=1, res_start_a=25.0,
                                                                      diameter_a=150.0))
    summ = reg["TomoRefine3D"].run(P, j4)
    # the default sharpening includes the local resolution, as Refine3D's (the 3D view colours the map by it)
    assert P.job(j4.id).find("localres.json"), "TomoRefine3D ran no local resolution with its default settings"   # (this tiny map: assessed False, window too small)
    for it_res, want in ((16.0, 16.0), (None, 21.0)):
        s_ = dict(summ, resolution_solvent_mask_a=21.0, resolution_a=21.0)
        if it_res:
            s_["resolution_iteration_mask_a"] = it_res
        else:
            s_.pop("resolution_iteration_mask_a", None)
        P.write_summary(P.job(j4.id), s_)
        jc = tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), {})
        sc = tomo_ctfrefine.settings_of(P.job(jc.id), tomo_ctfrefine.TomoCtfRefineSettings)
        hi = tomo_ctfrefine._setup(P, P.job(jc.id), sc, log=lambda *a: None)[7]
        assert hi == want, (it_res, hi)
        assert sta3d_job._map_resolution(P, P.job(j4.id)) == want
        seen, real = [], tf.working_resolution

        def spy(sm, fallback=True):
            seen.append((real(sm, fallback), fallback))
            raise RuntimeError("stop here")
        with monkeypatch.context() as m:
            m.setattr(tf, "working_resolution", spy)
            jk = tomojobs.new_job(P, "TomoClass3D", dict(stacks=j4.id), dict(n_classes=2, diameter_a=150.0))
            with pytest.raises(RuntimeError, match="stop here"):
                tomo_class3d.run_tomo_class3d(P, jk, log=lambda *a: None)
        assert seen == [(want, False)], seen


def test_tilt_fits_refuse_an_empty_band(tmp_path):
    """TomoCtfRefine / TomoPolish on a refinement coarser than their min_res_a have no frequency to fit: refused with
    what to change, not a failure in a max() of an empty tensor (a 32.7 Å helical refinement with min_res_a 30 Å)."""
    from celeris import tomo_ctfrefine
    P, reg, j3, vmap = _hook_set(tmp_path)
    j4 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", n_iter=1, res_start_a=25.0,
                                                                      diameter_a=150.0))
    summ = reg["TomoRefine3D"].run(P, j4)
    P.write_summary(P.job(j4.id), dict(summ, resolution_iteration_mask_a=60.0, resolution_solvent_mask_a=60.0,
                                       resolution_a=60.0))
    for typ, cls in (("TomoCtfRefine", tomo_ctfrefine.TomoCtfRefineSettings),
                     ("TomoPolish", tomo_ctfrefine.TomoPolishSettings)):
        jc = tomojobs.new_job(P, typ, dict(stacks=j4.id), dict(min_res_a=40.0))
        sc = tomo_ctfrefine.settings_of(P.job(jc.id), cls)
        with pytest.raises(ValueError, match="nothing to fit"):
            tomo_ctfrefine._setup(P, P.job(jc.id), sc, log=lambda *a: None)
        jc = tomojobs.new_job(P, typ, dict(stacks=j4.id), dict(min_res_a=120.0))
        sc = tomo_ctfrefine.settings_of(P.job(jc.id), cls)
        assert tomo_ctfrefine._setup(P, P.job(jc.id), sc, log=lambda *a: None)[3].any()


def test_half_start_gives_each_half_its_own_half_map(tmp_path, monkeypatch):
    """half_start: a refinement continued from an earlier one starts each half set from that job's own half map (gold
    standard: a half's particles never meet the other half's noise), not both from its merged map; refused when the
    particles' half sets differ from the reference's (its half maps would not be independent of this split)."""
    from celeris.jobs import map_to_box
    from celeris.maputil import read_mrc
    P, reg, j3, vmap = _hook_set(tmp_path)
    j4 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", n_iter=1, res_start_a=25.0,
                                                                      diameter_a=150.0))
    reg["TomoRefine3D"].run(P, j4)
    seen = {}
    real = tf.refine

    def spy(S, start, **kw):
        seen["start"] = start
        return real(S, start, **kw)
    monkeypatch.setattr(tf, "refine", spy)
    monkeypatch.setattr(tomo_refine_run, "refine", spy)          # (refine sets refine.last_used)
    j5 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j4.id, reference=j4.id),
                          dict(sym="C1", n_iter=1, res_start_a=25.0, diameter_a=150.0, half_start=True))
    summ = reg["TomoRefine3D"].run(P, j5)
    assert summ["start"] == "own_half_maps"
    st = seen["start"]
    assert isinstance(st, list) and len(st) == 2
    b = st[0].shape[-1]
    S = tf.TomoSet.load(P, j4.id, torch.device("cpu"), log=lambda *a: None, images=False)
    own = [map_to_box(*read_mrc(P.job(j4.id).find(f)), b, S.box_a / b) for f in ("half1_unfil.mrc", "half2_unfil.mrc")]
    for h in (0, 1):
        assert torch.allclose(st[h].cpu(), own[h], atol=1e-5)
    assert not torch.allclose(own[0], own[1], atol=1e-3)
    assert summ["half_start"]["checked"] == S.n and summ["half_start"]["not_found"] == 0
    j6 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j4.id, reference=j4.id),
                          dict(sym="C1", n_iter=1, res_start_a=25.0, diameter_a=150.0, half_start=False))
    reg["TomoRefine3D"].run(P, j6)
    assert not isinstance(seen["start"], (list, tuple))                # off: the merged map, as before
    # (i) a Select of the reference's particles (some left out): runs, each particle in its half set there
    u = np.sort(np.asarray(tf.read_poses(P, j4.id)["uid"]))
    sel = P.select(P.job(j4.id), u[: int(0.8 * len(u))], label="some", rejected=u[int(0.8 * len(u)):])
    j8 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=sel.id, reference=j4.id),
                          dict(sym="C1", n_iter=1, res_start_a=25.0, diameter_a=150.0, half_start=True))
    s8 = reg["TomoRefine3D"].run(P, j8)
    assert s8["start"] == "own_half_maps" and s8["half_start"]["checked"] == int(0.8 * len(u))
    q8, q4 = tf.read_poses(P, j8.id), tf.read_poses(P, j4.id)
    h4 = dict(zip(np.asarray(q4["uid"]).tolist(), np.asarray(q4["half"]).tolist()))
    assert all(h4[int(x)] == int(h) for x, h in zip(q8["uid"], q8["half"]))
    # no reference job: refused when the job is made
    with pytest.raises(ValueError, match="half_start"):
        tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j4.id), dict(sym="C1", half_start=True))
    q_real = tf.read_poses

    def swapped(project, job):
        q = dict(q_real(project, job))
        q["half"] = 1 - np.asarray(q["half"])
        return q

    def elsewhere(project, job):                                       # (ii) other particles (another extraction)
        q = dict(q_real(project, job))
        q["uid"] = np.asarray(q["uid"]) + 10 ** 6
        return q
    for fake, msg in ((swapped, "other half set"), (elsewhere, "only 0 of")):
        monkeypatch.setattr(tf, "read_poses", fake)
        monkeypatch.setattr(tomo_refine_set, "read_poses", fake)
        j7 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id, reference=j4.id),
                              dict(sym="C1", n_iter=1, res_start_a=25.0, diameter_a=150.0, half_start=True))
        with pytest.raises(ValueError, match=msg):
            reg["TomoRefine3D"].run(P, j7)
    monkeypatch.setattr(tf, "read_poses", q_real)
    monkeypatch.setattr(tomo_refine_set, "read_poses", q_real)
    # (iii) a reference without half maps: said so
    h1 = P.job(j4.id).find("half1_unfil.mrc")
    os.rename(h1, h1 + ".away")
    j9 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j4.id, reference=j4.id),
                          dict(sym="C1", n_iter=1, res_start_a=25.0, diameter_a=150.0, half_start=True))
    with pytest.raises(ValueError, match="has no half maps"):
        reg["TomoRefine3D"].run(P, j9)


def test_reference_hooks_touch_references_only(tmp_path):
    """RefineX / local_reg in TomoRefine3D (refine_particles' ref_prior hook): the hook gets each half's solved map,
    the mask, the images' FSC and the resolution, only on the alignment references. A hook returning a copy of its
    input (or only the images' FSC as weights) changes nothing; one returning nonsense changes the poses, but the
    reconstructions and the reported FSC are still the images' at those poses."""
    P, reg, j3, vmap = _hook_set(tmp_path)
    dev = torch.device("cpu")
    kw = dict(sym="C1", n_iter=3, res_start=25.0, diameter_a=150.0, solvent_mask=None, dev=dev, log=lambda *a: None)

    def run(hook=None, **extra):
        S = tf.TomoSet.load(P, j3.id, dev, log=lambda *a: None)
        out = tf.refine(S, "reconstruct", ref_prior=hook, **kw, **extra)
        return S, out

    calls = []

    def copy_hook(x, h, it, ctx):
        calls.append((h, it, ctx["stage"], float(ctx["res"]), sorted(ctx)))
        assert ctx["halves"][h] is x and ctx["mask"].shape == x.shape and ctx["fsc"] is not None
        return x.clone(), None

    def weight_hook(x, h, it, ctx):
        return None, ctx["fsc"].clone()

    S0, o0 = run()
    S1, o1 = run(copy_hook)
    S2, o2 = run(weight_hook)
    assert [c[:3] for c in calls] == [(0, 1, "half"), (1, 1, "half"), (0, 2, "half"), (1, 2, "half")], calls
    # weights only: the plain references (two plain runs on the CPU differ by <= 0.04 deg: float sums in threads)
    assert angle_deg(S2.Mp.numpy(), S0.Mp.numpy()).max() < 0.1
    assert float((S2.off - S0.off).abs().max()) < 0.1
    assert float((o2["fsc"] - o0["fsc"]).abs().max()) < 1e-3
    # a map copy: set_real pre-corrects the gridding (the reconstruction's spectrum projects with the splatting's
    # apodization), so a few grid choices flip - as in refine_particles
    d = angle_deg(S1.Mp.numpy(), S0.Mp.numpy())
    assert np.median(d) < 0.1 and np.mean(d < 0.5) > 0.9, d

    def junk_hook(x, h, it, ctx):        # references from noise: the poses go astray
        g = torch.Generator().manual_seed(h)
        return torch.randn(x.shape, generator=g) * x.std(), None

    S3, o3 = run(junk_hook)
    assert angle_deg(S3.Mp.numpy(), S0.Mp.numpy()).max() > 1.0
    # the reported halves are the images' reconstructions at the final poses (every shell to Nyquist: the last
    # reconstruction, tomo_refine.FINAL_TO_NYQUIST)
    b, box_a = o3["b"], S3.box_a
    assert o3["kmax_final"] == b / 2 - 1
    vols = [tf.ab.Volume(b, dev, pad=2, grid_correct=True, spectrum=False) for _ in (0, 1)]
    tf.backproject(S3, vols, b, b / 2 - 1, dev)
    for v, h_ in zip(vols, o3["halves"]):
        tf.ab._regularise_solve(v, 0.02)
        assert float((v.real() - h_).abs().max()) < 1e-4 * float(h_.abs().max())
    # (ended in the sphere: its phase-randomisation corrected FSC)
    f = tf.ab.corrected_masked_fsc(o3["halves"][0], o3["halves"][1], tf.ab.fsc_sphere(b, 150.0, box_a / b, dev))
    k = int(np.count_nonzero(o3["fsc"].numpy()))
    assert float((f[:k] - o3["fsc"][:k]).abs().max()) < 1e-3


def test_refine_with_refinex_local_reg_wiener(tmp_path):
    """The job's ref_denmod (from 100 Å, so the 6 Å/px phantom reaches it), local_reg and wiener arms run, recover the
    poses and leave their records in the summary."""
    rng = np.random.default_rng(5)
    star, X, sub, part, vmap = simulate(tmp_path, seed=1, noise=1.0)
    n = len(X)
    Mp_true = tk.matrices(part)
    Mp_start = small_rotations(n, 5.0, rng) @ Mp_true
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, tk.euler(Mp_start), (np.arange(n) % 2 + 1))
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(_lp(vmap, 30.0).astype(np.float32))
        m.voxel_size = APIX
    from celeris.tomo_extract import TomoParticles
    tp = TomoParticles.load(P, j3.id)
    k = {int(u): i for i, u in enumerate(tp.particles["uid"])}
    for arm in (dict(ref_denmod=True, ref_denmod_from_a=100.0), dict(local_reg=True),
                dict(wiener=1.0, ref_denmod=True, ref_denmod_from_a=100.0, local_reg=True)):
        j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", n_iter=5, res_start_a=25.0,
                                                                        reference_map=ref, diameter_a=150.0,
                                                                        sharpen=False, mask="auto", **arm))
        s = reg["TomoRefine3D"].run(P, j)
        if arm.get("ref_denmod"):
            assert len(s["ref_denmod"]) >= 1 and s["ref_denmod"][0]["stage"] == "half", s.get("ref_denmod")
        if arm.get("local_reg"):
            assert s["local_reg"]["iterations"], s["local_reg"]
        if arm.get("wiener"):
            assert s["wiener"] == 1.0
        q = tf.read_poses(P, j.id)
        truth = (np.asarray(tp.particles["number"]) - 1)[np.array([k[int(u)] for u in q["uid"]])]
        Mp = tk.matrices(np.c_[q["rot"], q["tilt"], q["psi"]])
        err = np.zeros(n)
        for h in (0, 1):
            sel = q["half"] == h
            G = np.einsum("nji,njk->nik", Mp_true[truth][sel], Mp[sel]).mean(0)
            u, _, vt = np.linalg.svd(G)
            err[sel] = angle_deg(Mp[sel], Mp_true[truth][sel] @ (u @ vt))
        assert np.median(err) < 1.5, (arm, np.median(err))
        assert s["resolution_sphere_a"] < 22, (arm, s["resolution_sphere_a"])


def test_refine_static_mask(tmp_path):
    """mask "static" (made once from the starting map), from a reference and from the data's own reconstruction."""
    star, X, sub, part, vmap = simulate(tmp_path, seed=1, noise=0.5)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(len(X)) % 2 + 1))
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(_lp(vmap, 30.0).astype(np.float32))
        m.voxel_size = APIX
    for extra in (dict(reference_map=ref), dict()):
        j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(sym="C1", n_iter=1, res_start_a=25.0,
                                                                        diameter_a=150.0, sharpen=False, mask="static",
                                                                        **extra))
        assert reg["TomoRefine3D"].run(P, j)["particles"] == len(X)
        _says_not_assessed(P, j)


def test_defocus_fit_on_a_tilt_series_not_yet_polished(tmp_path, monkeypatch):
    """TomoCtfRefine before TomoPolish (the order the workflow and the next-step suggestions give): every tilt's star
    defocus off by 700 Å rms and every tilt's alignment shift off by 4 Å rms per axis, true poses, fit to 8.5 Å. As
    the job ran before (shift_range_a 0) the tilts' shifts blur the references it reconstructs and turn the sign of
    the correlation at high frequency: the fitted defocus was no better than the input (835 Å rms after, 703 before),
    with offsets the half sets confirmed. With each tilt's own shift found first and the particles cut and the
    references made at it (shift_range_a, the default) the defocus error is that of a fit after TomoPolish (108 vs
    109 Å), and the tilt series' shifts are not changed."""
    monkeypatch.setitem(globals(), "APIX", 4.0)
    from celeris.tomo_io import TiltSeriesSet
    T = len(TILTS)
    rng = np.random.default_rng(100)
    derr = rng.normal(0, 700.0, T)
    serr = rng.normal(0, 4.0, (T, 2))
    star, X, sub, part, vmap = simulate(tmp_path, seed=0, noise=0.6, shift_err=serr, defocus_err=derr, spacing=52,
                                        size=400)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, rng.integers(1, 3, len(X)))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    C = dict(min_res_a=30.0, max_res_a=8.5, defocus_step_a=100.0, min_particles=10)
    err = {}
    for rng_a in (0.0, 20.0):
        j5 = tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(C, shift_range_a=rng_a))
        s5 = reg["TomoCtfRefine"].run(P, j5)
        t5 = TiltSeriesSet.load(P, j5.id)
        ang = np.asarray(t5.tilts["tilt_deg"])
        row = np.array([int(np.argmin(np.abs(ang - a))) for a in TILTS])
        m = (np.asarray(t5.tilts["defocus_u"])[row] + np.asarray(t5.tilts["defocus_v"])[row]) / 2 - DEFOCUS
        err[rng_a] = float(np.sqrt(np.mean(m ** 2)))
        if rng_a:
            found = np.asarray(t5.tilts["ctf_refine_shift_a"])[row]
            assert np.sqrt(np.mean((found - np.hypot(*serr.T)) ** 2)) < 0.5, found      # the shifts, to 0.04 Å
            assert s5["shift_tilts"] >= T - 2 and any("TomoPolish" in w for w in s5["warnings"]), s5
            t3 = TiltSeriesSet.load(P, j3.id)                                # the tilt series' shifts: as they were
            assert np.allclose(np.asarray(t5.tilts["x_shift_a"]), np.asarray(t3.tilts["x_shift_a"]))
    before = float(np.sqrt(np.mean(derr ** 2)))
    assert err[0.0] > 0.7 * before, (err, before)                            # (835 of 703: not a fit)
    assert err[20.0] < 0.35 * before, (err, before)                          # (108 of 703)


def test_per_tilt_defocus_and_shifts(tmp_path, monkeypatch):
    """TomoCtfRefine / TomoPolish against the map at the true poses: tilts whose star defocus is off by 1500 Å or
    whose alignment shift is off by ~10 Å get them back; the others stay; the corrected tilt series re-extracts.
    4 Å pixels (the defocus is told by the frequencies near Nyquist) and particles 52 px apart (no neighbour in the
    fits' 48 px boxes)."""
    monkeypatch.setitem(globals(), "APIX", 4.0)
    T = len(TILTS)
    derr = np.zeros(T)
    serr = np.zeros((T, 2))
    bad_d = np.array([3, 9, 20, 27])
    bad_s = np.array([5, 14, 24])
    derr[bad_d] = [1500.0, -1500.0, 1500.0, -1500.0]
    serr[bad_s] = [[9.0, -6.0], [-7.0, 8.0], [10.0, 4.0]]
    star, X, sub, part, vmap = simulate(tmp_path, seed=2, noise=0.5, shift_err=serr, defocus_err=derr, spacing=52,
                                        size=288)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    s4 = reg["TomoReconstructParticle"].run(P, j4)
    from celeris.tomo_io import TiltSeriesSet
    j5 = tomojobs.new_job(P, "TomoCtfRefine", dict(stacks=j4.id), dict(min_res_a=30.0, max_res_a=8.5,
                                                                      defocus_step_a=100.0, min_particles=10))
    s5 = reg["TomoCtfRefine"].run(P, j5)
    t5 = TiltSeriesSet.load(P, j5.id)
    # rows of the tilts in the star's (tilt angle) order: the import keeps acquisition order (by pre-exposure)
    ang = np.asarray(t5.tilts["tilt_deg"])
    row = np.array([int(np.argmin(np.abs(ang - a))) for a in TILTS])
    d = np.asarray(t5.tilts["ctf_refine_delta_a"])[row]
    good = np.setdiff1d(np.arange(T), np.r_[bad_d, bad_s])
    assert np.abs(d[bad_d] + derr[bad_d]).max() < 400, (d[bad_d], s5)
    assert np.median(np.abs(d[good])) < 200, d[good]
    j6 = tomojobs.new_job(P, "TomoPolish", dict(stacks=j4.id), dict(max_res_a=8.5, min_particles=10))
    reg["TomoPolish"].run(P, j6)
    t6 = TiltSeriesSet.load(P, j6.id)
    sh = np.c_[t6.tilts["polish_dx_a"], t6.tilts["polish_dy_a"]][row]
    assert np.abs(sh[bad_s] + serr[bad_s]).max() < 2.5, (sh[bad_s], serr[bad_s])
    assert np.median(np.hypot(*sh[good].T)) < 2.0, sh[good]
    # cut again with the polished tilt series: a better map
    j7 = tomojobs.new_job(P, "TomoExtract", dict(picks=j4.id, tilts=j6.id), dict(bin=1.0, box=48, crop=BOX,
                                                                                max_dose=0.0, layout="series",
                                                                                dtype="float32"))
    reg["TomoExtract"].run(P, j7)
    j8 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j7.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j8)
    with mrcfile.open(P.job(j4.id).find("map_nomask.mrc")) as m:
        before = map_cc(np.array(m.data), vmap, 13.0, 30.0)
    with mrcfile.open(P.job(j8.id).find("map_nomask.mrc")) as m:
        after = map_cc(np.array(m.data), vmap, 13.0, 30.0)
    assert after > before, (before, after)
    # local motion instead: each tilt image's own shift from its neighbours in that tilt (here every particle of the
    # tilt is a neighbour): the shifted tilts' errors come back as per-image shifts, kept in the job's ishifts/
    j9 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j4.id, reference=j4.id),
                          dict(sym="C1", n_iter=2, res_start_a=10.0, step_start_deg=0.5, diameter_a=100.0,
                               local_radius_a=2000.0, sharpen=False, mask="none"))
    reg["TomoRefine3D"].run(P, j9)
    S9 = tf.TomoSet.load(P, j9.id)
    ang9 = np.asarray(S9.tp.ts_set.tilts["tilt_deg"])[S9.tilt_row]
    for t in bad_s:
        k = np.abs(ang9 - TILTS[t]) < 0.1
        assert np.abs(np.median(S9.ishift.numpy()[k], 0) + serr[t]).max() < 2.5, (t, np.median(S9.ishift.numpy()[k], 0))
    k = np.isin(np.round(ang9), TILTS[good])
    assert np.median(np.hypot(*S9.ishift.numpy()[k].T)) < 2.0
    # the same with local_motion "bayesian" (one 3D path per particle over the tilts, neighbours alike): these errors
    # are jumps of single tilts, not smooth motion, so with a loose velocity / acceleration prior it follows them too
    j10 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j4.id, reference=j4.id),
                           dict(sym="C1", n_iter=2, res_start_a=10.0, step_start_deg=0.5, diameter_a=100.0,
                                local_radius_a=2000.0, local_motion="bayesian", local_sigma_vel=5.0,
                                local_sigma_acc=50.0, sharpen=False, mask="none"))
    reg["TomoRefine3D"].run(P, j10)
    S10 = tf.TomoSet.load(P, j10.id)
    for t in bad_s:
        k = np.abs(ang9 - TILTS[t]) < 0.1
        assert np.abs(np.median(S10.ishift.numpy()[k], 0) + serr[t]).max() < 4.0, (t, np.median(S10.ishift.numpy()[k], 0))


def test_nearly_empty_mask_is_refused():
    from celeris.tomo_refine import _mask_usable
    sphere = torch.zeros(32, 32, 32)
    sphere[8:24, 8:24, 8:24] = 1.0
    one = torch.zeros(32, 32, 32)
    one[16, 16, 16] = 0.024
    assert not _mask_usable(one, sphere)
    assert _mask_usable(sphere, sphere)


def test_template_picks_are_named():
    """An average at unrefined template-matching poses is flagged (template bias); other picks are not."""
    from types import SimpleNamespace as N
    jobs = {1: N(id=1, name="001_tomopick", type="TomoPick", params=dict(mode="template")),
            2: N(id=2, name="002_tomopick", type="TomoPick", params=dict(mode="spheres")),
            3: N(id=3, name="003_tomoextract", type="TomoExtract", params=dict(picks=1)),
            4: N(id=4, name="004_tomoextract", type="TomoExtract", params=dict(picks=2)),
            5: N(id=5, name="005_rec", type="TomoReconstructParticle", params=dict(extract=3, stacks=3)),
            6: N(id=6, name="006_rec", type="TomoReconstructParticle", params=dict(extract=4, stacks=4))}
    prj = N(job=lambda j: jobs[j if isinstance(j, int) else j.id])
    assert tf.template_picks(prj, jobs[5]).id == 1
    assert tf.template_picks(prj, jobs[6]) is None


def test_helical_pose_mask_from_the_lineage():
    """A C1 map at a helical refinement's poses is reported in that refinement's helical tube mask (its outer / inner
    diameter and z_percentage, from its summary): an automatic mask of such a map followed one side of the tube wall.
    Without a helical job behind the stacks: none."""
    from types import SimpleNamespace as N
    from celeris.helical import helical_masks
    jobs = {3: N(id=3, name="003_tomoextract", type="TomoExtract", params=dict(picks=None)),
            4: N(id=4, name="004_helix", type="TomoRefine3D", params=dict(stacks=3, helical_rise_a=7.1,
                                                                          helical_z_percentage=0.3)),
            5: N(id=5, name="005_c1", type="TomoReconstructParticle", params=dict(stacks=4, helical_rise_a=0.0)),
            6: N(id=6, name="006_c1", type="TomoReconstructParticle", params=dict(stacks=3))}
    summ = {4: dict(helical=dict(outer_diameter_a=200.0, inner_diameter_a=60.0, z_percentage=0.3))}
    prj = N(job=lambda j: jobs[j if isinstance(j, int) else j.id], summary_of=lambda j: summ.get(j.id, {}))
    m, rec = tf.helical_pose_mask(prj, 5, 40, 5.0, "cpu", log=lambda *a: None)
    assert rec["job"] == "004_helix" and rec["outer_diameter_a"] == 200.0 and rec["inner_diameter_a"] == 60.0
    assert torch.equal(m, helical_masks(40, 5.0, 100.0, 30.0, 0.3, "cpu")[1])
    assert tf.helical_pose_mask(prj, 6, 40, 5.0, "cpu", log=lambda *a: None) == (None, None)
    # a C1 refinement between them (its own poses, possibly a new frame): the walk stops there ...
    jobs[7] = N(id=7, name="007_c1_refine", type="TomoRefine3D", params=dict(stacks=4, helical_rise_a=0.0))
    jobs[8] = N(id=8, name="008_c1", type="TomoReconstructParticle", params=dict(stacks=7))
    assert tf.helical_pose_mask(prj, 7, 40, 5.0, "cpu", log=lambda *a: None) == (None, None)
    assert tf.helical_pose_mask(prj, 8, 40, 5.0, "cpu", log=lambda *a: None) == (None, None)
    # ... unless its summary says it ran at the helical job's poses
    summ[7] = dict(helical_poses="004_helix")
    assert tf.helical_pose_mask(prj, 8, 40, 5.0, "cpu", log=lambda *a: None)[1]["job"] == "004_helix"


def test_cross_half_duplicates_are_counted():
    """Two copies of one particle in different half sets (RELION picks without duplicate removal) are what inflates a
    tomo FSC: counted per tilt series, never across series, and not when both copies are in one half."""
    X = np.array([[0.0, 0, 0], [10, 0, 0], [500, 0, 0], [505, 0, 0], [0, 0, 0], [1000, 0, 0]])
    ts = np.array([0, 0, 0, 0, 1, 0])
    half = np.array([0, 1, 0, 0, 1, 1])
    close = tf.cross_half_close(X, ts, half, 30.0)
    assert close.tolist() == [True, True, False, False, False, False]
    assert not tf.cross_half_close(X, ts, half, 0.0).any()


def test_global_search_finds_in_plane_angle(tmp_path):
    """TomoRefine3D global_iters (a start without poses, as sphere picks give): particles whose in-plane angle about
    the map's z axis is unknown (uniform) and whose axis is off by up to 8 deg, origins 12 Å off - the exhaustive
    search finds the angle and the origin, the local iterations after it refine them."""
    rng = np.random.default_rng(7)
    star, X, sub, part, vmap = simulate(tmp_path, seed=2, noise=0.7)
    n = len(X)
    Mp_true = tk.matrices(part)
    spin = tf.global_rotations(1.0, 0.0, 360.0).numpy()[rng.integers(0, 360, n)]      # uniform in-plane angles
    Mp_start = Mp_true @ np.transpose(small_rotations(n, 8.0, rng) @ spin, (0, 2, 1))
    dX = rng.normal(0, 1, (n, 3))
    dX *= 12.0 / np.linalg.norm(dX, axis=1, keepdims=True)
    P, reg, j3 = project_with_stacks(tmp_path, X + dX, sub, tk.euler(Mp_start), (np.arange(n) % 2 + 1))
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(_lp(vmap, 30.0).astype(np.float32))
        m.voxel_size = APIX
    j4 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(
        sym="C1", n_iter=8, res_start_a=25.0, reference_map=ref, diameter_a=150.0, sharpen=False, mask="none",
        global_iters=2, global_step_deg=10.0, global_cone_deg=15.0, global_offset_a=18.0))
    s4 = reg["TomoRefine3D"].run(P, j4)
    assert s4["history"][0].get("global") and not s4["history"][-1].get("global")
    q = tf.read_poses(P, j4.id)
    from celeris.tomo_extract import TomoParticles
    tp = TomoParticles.load(P, j3.id)
    k = {int(u): i for i, u in enumerate(tp.particles["uid"])}
    truth = (np.asarray(tp.particles["number"]) - 1)[np.array([k[int(u)] for u in q["uid"]])]
    Mp = tk.matrices(np.c_[q["rot"], q["tilt"], q["psi"]])
    err0 = angle_deg(Mp_start[truth], Mp_true[truth])
    err = np.zeros(n)
    for h in (0, 1):                     # in each half's own frame (a half map may turn a little as a whole)
        sel = q["half"] == h
        G = np.einsum("nji,njk->nik", Mp_true[truth][sel], Mp[sel]).mean(0)
        u, _, vt = np.linalg.svd(G)
        G = u @ vt
        assert angle_deg(G[None], np.eye(3)[None])[0] < 6.0
        err[sel] = angle_deg(Mp[sel], Mp_true[truth][sel] @ G)
    o = np.c_[q["origin_x_a"], q["origin_y_a"], q["origin_z_a"]]
    Xr = (X + dX)[truth] - np.einsum("nij,nj->ni", tk.matrices(sub)[truth], o)
    perr = np.linalg.norm(Xr - X[truth], axis=1)
    assert np.median(err0) > 45
    assert np.median(err) < 1.0 and (err < 10).mean() > 0.9, (np.median(err), err)
    assert np.median(perr) < 3.0, (np.median(perr), perr)


def test_global_search_in_rotation_chunks_is_the_same(tmp_path, monkeypatch):
    """The global search scores its rotations in chunks sized from free memory (a whole-sphere search at 7.5 deg - 35k
    rotations - ran out of GPU memory for one particle's tilts): chunks of 7 rotations give the poses of one pass."""
    rng = np.random.default_rng(5)
    star, X, sub, part, vmap = simulate(tmp_path, seed=4, noise=0.7)
    n = len(X)
    Mp_true = tk.matrices(part)
    spin = tf.global_rotations(1.0, 0.0, 360.0).numpy()[rng.integers(0, 360, n)]
    Mp_start = Mp_true @ np.transpose(spin, (0, 2, 1))
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, tk.euler(Mp_start), (np.arange(n) % 2 + 1))
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(_lp(vmap, 30.0).astype(np.float32))
        m.voxel_size = APIX
    poses = []
    for chunk in (0, 7):
        if chunk:
            monkeypatch.setattr(tf, "_global_chunk", lambda *a, **k: chunk)
            monkeypatch.setattr(tomo_refine_terms, "_global_chunk", lambda *a, **k: chunk)
        j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(
            sym="C1", n_iter=1, res_start_a=25.0, reference_map=ref, diameter_a=150.0, sharpen=False, mask="none",
            global_iters=1, global_step_deg=12.0, global_cone_deg=30.0, global_offset_a=6.0), label=f"chunk{chunk}")
        reg["TomoRefine3D"].run(P, j)
        q = tf.read_poses(P, j.id)
        poses.append(np.c_[q["rot"], q["tilt"], q["psi"], q["origin_x_a"], q["origin_y_a"], q["origin_z_a"]])
    assert len(tf.global_rotations(12.0, 30.0, 360.0)) > 7 * 10
    d = angle_deg(tk.matrices(poses[0][:, :3]), tk.matrices(poses[1][:, :3]))
    assert (d < 0.1).all(), d                    # (float32 sums in other batch shapes: <= 0.03 deg)
    assert np.abs(poses[0][:, 3:] - poses[1][:, 3:]).max() < 0.5


def test_window_correlation_is_the_inverse_fft():
    """The global search reads the correlation grid only where its origins land: two small DFTs on that window
    (_shift_window / _window_correlation) give irfft2's values there (the half spectrum's band, kx = 0 column once)."""
    import math
    from celeris.engine import freqs
    g = torch.Generator().manual_seed(0)
    for b, kal in ((96, 43.6), (64, 12.3), (33, 9.0)):
        fy, fx = freqs(b, "cpu")
        kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        band = (kr >= 1) & (kr <= kal)
        fxb, fyb = fx[None, :].expand(b, b // 2 + 1)[band], fy[:, None].expand(b, b // 2 + 1)[band]
        bp = int(min(256, 2 * math.ceil(2 * kal + 2)))
        bp += bp % 2
        pix = (torch.round(fyb).long() % bp) * (bp // 2 + 1) + torch.round(fxb).long()
        H = torch.complex(torch.randn(20, len(fxb), generator=g), torch.randn(20, len(fxb), generator=g))
        grid = torch.zeros((20, bp * (bp // 2 + 1)), dtype=torch.complex64)
        grid[:, pix] = H
        f = torch.fft.irfft2(grid.reshape(20, bp, bp // 2 + 1), s=(bp, bp), norm="forward")
        u0 = torch.randint(-bp // 8, bp // 8, (20, 2, 30), generator=g)
        win = tf._shift_window(fxb, fyb, u0, bp)
        fw, n_lo, nw = tf._window_correlation(H, win)
        k = torch.arange(n_lo, n_lo + nw) % bp
        ref = f[:, k][:, :, k]
        assert float((fw - ref).abs().max() / ref.abs().max()) < 1e-5
    assert tf._shift_window(fxb, fyb, torch.tensor([[[-bp // 2], [bp // 2]]]), bp) is None     # (window ~ the grid: FFT)


def test_global_search_window_is_the_fft(tmp_path, monkeypatch):
    """The window path of the global search finds the poses of the whole-grid FFT path."""
    rng = np.random.default_rng(5)
    star, X, sub, part, vmap = simulate(tmp_path, seed=4, noise=0.7)
    n = len(X)
    Mp_true = tk.matrices(part)
    spin = tf.global_rotations(1.0, 0.0, 360.0).numpy()[rng.integers(0, 360, n)]
    Mp_start = Mp_true @ np.transpose(spin, (0, 2, 1))
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, tk.euler(Mp_start), (np.arange(n) % 2 + 1))
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(_lp(vmap, 30.0).astype(np.float32))
        m.voxel_size = APIX
    poses = []
    for window in (False, True):
        for m in (tf, tomo_refine_terms, tomo_refine_run):              # (the modules that read it)
            monkeypatch.setattr(m, "GLOBAL_WINDOW", window)
        j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(
            sym="C1", n_iter=1, res_start_a=25.0, reference_map=ref, diameter_a=150.0, sharpen=False, mask="none",
            global_iters=1, global_step_deg=12.0, global_cone_deg=30.0, global_offset_a=12.0), label=f"window{window}")
        reg["TomoRefine3D"].run(P, j)
        q = tf.read_poses(P, j.id)
        poses.append(np.c_[q["rot"], q["tilt"], q["psi"], q["origin_x_a"], q["origin_y_a"], q["origin_z_a"]])
    d = angle_deg(tk.matrices(poses[0][:, :3]), tk.matrices(poses[1][:, :3]))
    assert (d < 0.1).all(), d
    assert np.abs(poses[0][:, 3:] - poses[1][:, 3:]).max() < 0.5


def test_global_rotations_cover_the_cone():
    G = tf.global_rotations(7.5, 30.0, 60.0)
    assert np.allclose(G[0].numpy(), np.eye(3), atol=1e-6)
    z = G[:, :, 2]                                       # where the map's z axis goes: within the cone
    tilt = np.degrees(np.arccos(np.clip(z[:, 2].numpy(), -1, 1)))
    assert tilt.max() <= 30.0 + 1e-3
    assert len(G) == 8 * len(np.unique(np.round(tilt, 4))) or len(G) % 8 == 0
    assert tf.spin_range("C6") == 60.0 and tf.spin_range("D2") == 180.0 and tf.spin_range("O") == 360.0


def test_picks_to_a_refined_map_workflow(tmp_path):
    """The built-in workflow after picking (jobworkflows TOMO_TAIL): every job made and queued on the one before it,
    with the de novo preset's global search, the asked symmetry / diameter, the tilt fits' corrected series feeding
    the bin-1 extractions, the last block once and, with rounds 2, twice."""
    from celeris import jobworkflows as wf
    star, X, sub, part, vmap = simulate(tmp_path, seed=3, noise=1.0)
    P = Project(str(tmp_path / "proj"))
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=str(tmp_path / "rel" / "tilt_series.star")))
    stp = str(tmp_path / "parts.star")
    particles_star(stp, X, sub, part, np.arange(len(X)) % 2 + 1)
    j2 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j1.id), dict(mode="star", star=stp))
    pl = wf.plan(P, "Picks to a refined map", {"pick": j2.id})
    assert {j["key"]: j["unset"] for j in pl["jobs"]}["denovo"] == ["sym", "diameter_a"]
    r = wf.apply(P, "Picks to a refined map", {"pick": j2.id}, {"*": dict(sym="C6", diameter_a=230.0)})
    jobs = {j["key"]: P.job(j["name"]) for j in r["jobs"]}
    assert [jobs[k].type for k in ("extract6", "denovo", "extract2", "refine2", "ctf1", "polish1", "extract1",
                                   "refine1", "ctf2", "polish2", "extract1b", "final")] == \
        ["TomoExtract", "TomoRefine3D", "TomoExtract", "TomoRefine3D", "TomoCtfRefine", "TomoPolish", "TomoExtract",
         "TomoRefine3D", "TomoCtfRefine", "TomoPolish", "TomoExtract", "TomoRefine3D"]
    d = jobs["denovo"].params
    assert d["global_iters"] == 5 and d["res_start_a"] == 60.0 and d["sym"] == "C6" and d["diameter_a"] == 230.0
    assert d["stacks"] == jobs["extract6"].id and jobs["extract6"].params["picks"] == j2.id
    assert jobs["refine2"].params["reference"] == jobs["denovo"].id
    assert jobs["extract1"].params["tilts"] == jobs["polish1"].id and jobs["extract1b"].params["crop"] == 224
    assert jobs["final"].params["local_radius_a"] == 500.0 and jobs["final"].params["drop_frac"] == 0.2
    assert len(r["jobs"]) == 12 and all(j["status"] == "queued" for j in r["jobs"])     # one round by default
    # the last block a second time (rounds 2, opt-in): its tilt fits and extraction on the first round's final map
    r = wf.apply(P, "Picks to a refined map", {"pick": j2.id}, {"*": dict(sym="C6", diameter_a=230.0), "rounds": 2})
    jobs = {j["key"]: P.job(j["name"]) for j in r["jobs"]}
    assert [jobs[k].type for k in ("ctf2_2", "polish2_2", "extract1b_2", "final_2")] == \
        ["TomoCtfRefine", "TomoPolish", "TomoExtract", "TomoRefine3D"] and len(r["jobs"]) == 16
    assert jobs["ctf2_2"].params["stacks"] == jobs["final"].id and jobs["extract1b_2"].params["picks"] == jobs["final"].id
    assert jobs["final_2"].params["reference"] == jobs["final"].id and jobs["final_2"].params["diameter_a"] == 230.0
    assert all(j["status"] == "queued" for j in r["jobs"])


def test_class3d_separates_two_states(tmp_path):
    """TomoClass3D at the true poses: half the particles carry an extra domain (a blob of 3 px radius at the edge);
    from a random start the two classes come back (> 90 % right), each class's map has the domain or not, and a
    TomoReconstructParticle of one class (classes "k") takes only its particles."""
    a = particle()
    z, y, x = np.mgrid[:BOX, :BOX, :BOX].astype(np.float32) - BOX // 2
    b_ = a + 1.5 * np.exp(-0.5 * ((x - 8) ** 2 + (y - 2) ** 2 + (z + 3) ** 2) / 2.0 ** 2)
    star, X, sub, part, _ = simulate(tmp_path, seed=5, noise=1.0, spacing=20, size=256, maps=[a, b_])
    which = simulate.which
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoClass3D", dict(stacks=j4.id), dict(n_classes=2, n_iter=12, res_a=15.0,
                                                                       diameter_a=150.0, mask="none"))
    s5 = reg["TomoClass3D"].run(P, j5)
    q = tf.read_poses(P, j5.id)
    S = tf.TomoSet.load(P, j3.id, images=False)
    cls = np.asarray(q["cls"])
    row = S.index[np.argsort(S.uid)][np.searchsorted(np.sort(S.uid), q["uid"])]   # the star's particle of each uid
    t = which[row]
    acc = max(np.mean(cls == t), np.mean(cls != t))
    assert acc > 0.9, (acc, s5["class_table"])
    assert [r["particles"] for r in s5["class_table"]] and sum(r["particles"] for r in s5["class_table"]) == n
    # the class whose particles carry the domain has it in its map
    k_dom = int(np.round(np.mean(cls[t == 1])))
    with mrcfile.open(P.job(j5.id).find(f"class{k_dom + 1:02d}_map_nomask.mrc")) as m:
        with_dom = np.array(m.data)
    with mrcfile.open(P.job(j5.id).find(f"class{2 - k_dom:02d}_map_nomask.mrc")) as m:
        without = np.array(m.data)
    blob = (((x - 8) ** 2 + (y - 2) ** 2 + (z + 3) ** 2) < 2.5 ** 2)
    assert with_dom[blob].mean() - without[blob].mean() > 0.3 * (with_dom.max() - with_dom.mean()), \
        (with_dom[blob].mean(), without[blob].mean())
    assert P.job(j5.id).find("classes.png")
    assert s5["reproducibility"]["reproduced"] == 2 and not s5.get("warnings"), s5["reproducibility"]
    # each pair of half-set classes is tied to the class it reproduces, and the class table says so (Halves r)
    assert sorted(d["cls"] for d in s5["reproducibility"]["pairs"]) == [1, 2], s5["reproducibility"]
    assert all(r["reproducibility_r"] >= 0.3 for r in s5["class_table"]), s5["class_table"]
    # a later job takes one class
    j6 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j5.id), dict(sym="C1", diameter_a=150.0,
                                                                                    classes=(k_dom + 1,)))
    s6 = reg["TomoReconstructParticle"].run(P, j6)
    assert s6["particles"] == int((cls == k_dom).sum())
    from celeris import jobs                                   # the dashboard's "job:class" (a class card) = the same
    j7 = jobs.new_job(P, "TomoRefine3D", {"stacks": f"{j5.id}:{k_dom + 1}"}, dict(sym="C1"))
    assert tf.class_list(P.job(j7.id).params["classes"]) == [k_dom + 1]


def test_tie_classes_needs_a_majority_both_ways():
    """Half-set classes are tied to the full run's by their particles: the Hungarian assignment alone would hand a
    large half class (here 2,400 particles) to a small full class (180) it barely overlaps."""
    from celeris import tomo_class3d as tc
    rng = np.random.default_rng(0)
    full = np.repeat([0, 1, 2], [180, 3300, 2500])
    half = full.copy()
    half[rng.choice(np.flatnonzero(full == 1), 1000, replace=False)] = 0        # half class 0: 180 + 1,000 others
    half[rng.choice(np.flatnonzero(full == 2), 1200, replace=False)] = 0        # ... + 1,200: 2,380, 8 % from class 0
    t = tc.tie_classes(half, full, 3)
    assert t == {1: 1, 2: 2}, t
    same = tc.tie_classes(np.roll(full, 0), full, 3)
    assert same == {0: 0, 1: 1, 2: 2}
    perm = np.array([2, 0, 1])[full]                                            # relabelled: still tied
    assert tc.tie_classes(perm, full, 3) == {2: 0, 0: 1, 1: 2}


def test_class3d_finds_a_minority_without_a_large_part(tmp_path):
    """A quarter of the particles lack a large part of the particle (everything at x > 3 px, about a third of its
    density: a 60S beside 80S ribosomes, all at the 80S poses): from a random start the minority comes back as its
    own class (> 90 % right), its map lacks the part, and the classes reproduce when each half set is classified
    alone. The two-state test above has equal halves and a small extra domain."""
    a = particle()
    z, y, x = np.mgrid[:BOX, :BOX, :BOX].astype(np.float32) - BOX // 2
    part_ = x > 3
    b_ = a * ~part_
    assert 0.2 < a[part_].sum() / a.sum() < 0.45
    star, X, sub, part, _ = simulate(tmp_path, seed=8, noise=1.0, spacing=18, size=288, maps=[a, a, a, b_])
    which = (simulate.which == 3).astype(int)                  # 1: the particle without the part
    n = len(X)
    assert 0.2 < which.mean() < 0.3
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoClass3D", dict(stacks=j4.id), dict(n_classes=2, n_iter=15, res_a=15.0,
                                                                       diameter_a=150.0, mask="none"))
    s5 = reg["TomoClass3D"].run(P, j5)
    q = tf.read_poses(P, j5.id)
    S = tf.TomoSet.load(P, j3.id, images=False)
    cls = np.asarray(q["cls"])
    row = S.index[np.argsort(S.uid)][np.searchsorted(np.sort(S.uid), q["uid"])]
    t = which[row]
    acc = max(np.mean(cls == t), np.mean(cls != t))
    assert acc > 0.9, (acc, s5["class_table"])
    k_min = int(np.round(np.mean(cls[t == 1])))
    with mrcfile.open(P.job(j5.id).find(f"class{k_min + 1:02d}_map_nomask.mrc")) as m:
        minority = np.array(m.data)
    with mrcfile.open(P.job(j5.id).find(f"class{2 - k_min:02d}_map_nomask.mrc")) as m:
        majority = np.array(m.data)
    inner = (np.abs(x) < 8) & (np.abs(y) < 8) & (np.abs(z) < 8)
    keep = ~part_ & inner
    gone = part_ & inner
    rel = lambda v, r: (v[r].mean() - v[~inner].mean()) / (v[keep].mean() - v[~inner].mean())   # noqa: E731
    assert rel(minority, gone) < 0.5 * rel(majority, gone), (rel(minority, gone), rel(majority, gone))
    sizes = sorted(r["particles"] for r in s5["class_table"])
    assert abs(sizes[0] - int(which.sum())) <= 0.1 * n, (sizes, int(which.sum()))
    assert s5["reproducibility"]["reproduced"] == 2, s5["reproducibility"]
    # the minority's own row says it reproduced (its pair of half-set classes is tied to it)
    assert s5["class_table"][k_min]["reproducibility_r"] >= 0.3, s5["class_table"]


def test_class3d_says_when_classes_are_noise(tmp_path):
    """One population split in two: the main run gives two classes all the same, but they do not come back when each
    half set is classified alone, and the job says so."""
    star, X, sub, part, _ = simulate(tmp_path, seed=6, noise=1.0, spacing=20, size=256)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j3.id), dict(sym="C1", diameter_a=150.0))
    reg["TomoReconstructParticle"].run(P, j4)
    j5 = tomojobs.new_job(P, "TomoClass3D", dict(stacks=j4.id), dict(n_classes=2, n_iter=12, res_a=15.0,
                                                                       diameter_a=150.0, mask="none"))
    s5 = reg["TomoClass3D"].run(P, j5)
    assert s5["reproducibility"]["reproduced"] < 2, s5["reproducibility"]
    assert any("split one population" in w for w in s5.get("warnings", [])), s5.get("warnings")


def test_class3d_returns_scored_classes(tmp_path):
    """The classes handed out are those of the last E-step: a class below the refill size (here every class: 36
    particles, K 2, at least 20 a class) is refilled only when another iteration scores the refilled assignment, never
    on the last one (it once gave up to half a class to another at random); n_iter 0 still returns maps."""
    from celeris import tomo_class3d as tc
    star, X, sub, part, _ = simulate(tmp_path, seed=7, noise=1.0)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    S = tf.TomoSet.load(P, j3.id, dev="cpu")
    for n_iter in (1, 3):
        lines = []
        r = tc.classify(S, 2, n_iter, 15.0, "C1", 150.0, None, 0, torch.device("cpu"), log=lines.append)
        assert not any(f"it {n_iter}:" in s and "refilled" in s for s in lines), lines
        assert np.array_equal(r["cls"], r["post"].argmax(1).numpy())
        assert len(r["maps"]) == 2
    r = tc.classify(S, 2, 0, 15.0, "C1", 150.0, None, 0, torch.device("cpu"), log=lambda *a: None)
    assert len(r["maps"]) == 2 and len(r["cls"]) == n


def test_load_refuses_an_empty_class(monkeypatch):
    """TomoSet.load of TomoClass3D classes that hold no particle: a clear error (np.concatenate of no tilt rows raised
    "need at least one array to concatenate" before)."""
    from types import SimpleNamespace
    from celeris import tomo_extract
    P = dict(ts=np.zeros(3, np.int64), uid=np.arange(3), rot=np.zeros(3), tilt=np.full(3, 90.0), psi=np.zeros(3),
             subset=np.array([1, 2, 1]), n_frames=np.full(3, 2), sub_rot=np.zeros(3), sub_tilt=np.zeros(3),
             sub_psi=np.zeros(3), tilt_prior=np.full(3, 90.0))
    tp = SimpleNamespace(premultiplied=True, n=3, particles=P, frames=lambda i: np.arange(2) + 2 * i)
    q = dict(ts=np.zeros(3, np.int64), uid=np.arange(3), rot=np.zeros(3), tilt=np.full(3, 90.0), psi=np.zeros(3),
             origin_x_a=np.zeros(3), origin_y_a=np.zeros(3), origin_z_a=np.zeros(3), half=np.array([0, 1, 0]),
             cls=np.zeros(3, np.int64))
    job = SimpleNamespace(type="TomoClass3D", name="009_tomoclass3d")
    prj = SimpleNamespace(job=lambda j: job)
    for m in (tf, tomo_refine_set, tomo_refine_out):                    # (the modules that read it)
        monkeypatch.setattr(m, "extraction_of", lambda p, j: SimpleNamespace(name="004_tomoextract"))
    monkeypatch.setattr(tomo_extract.TomoParticles, "load", classmethod(lambda cls, p, j, **k: tp))
    monkeypatch.setattr(tf, "read_poses", lambda p, j: q)
    monkeypatch.setattr(tomo_refine_set, "read_poses", lambda p, j: q)
    with pytest.raises(ValueError, match="no particles of 004_tomoextract left in classes 2 of 009_tomoclass3d"):
        tf.TomoSet.load(prj, job, images=False, classes=[2])

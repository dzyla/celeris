# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical 3D classification as jobs (HeteroRefine with a screw per class, Class3D with the consensus screw) on simulated
filament segments imported from a RELION star (rlnHelicalTubeID, rlnHelicalTrackLengthAngst, rlnAnglePsiPrior, 3D
poses, half sets by filament). CPU is enough (~1 min).

Two cases with known truth:
- two helices with the same rise and different twists (22 A / 60 deg, 22 A / 47 deg) on separate filaments, 30 / 70 %:
  HeteroRefine from "lattice" references of each class's symmetry, no poses (every segment searched within its
  filament's priors), classes per filament: every filament in its own class, each class map with its own screw, and the
  half sets reproduce the class differences;
- With a common screw and fixed consensus poses, the Class3D tests check assignment of decorated and bare filaments
  and compare half-set reproducibility with a control containing only bare filaments.

    CELERIS_DEVICE=cpu pytest -q tests/test_helical_classes.py
"""
import os

import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch

from celeris import abinitio as ab
from celeris import gpu
from celeris import helical as hx
from celeris.engine import TWO_PI, freqs
from celeris.importparticles import ImportParticlesSettings, import_job, run_import
from celeris.project import Project
from celeris.star import write_star

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

BOX, APIX = 48, 4.0
UNIT = np.array([[38, 0, 0], [30, 12, 6], [44, -8, -5], [24, -10, 3], [35, 5, -9]], float)
UNIT_DEC = np.vstack([UNIT, [[52, 6, 4], [50, -4, 8]]])
N_FIL, PER_FIL, FIL_PER_MIC, STEP = 40, 8, 4, 15.0
QUIET = dict(log=lambda *a, **k: None)


def _helix(rise, twist, unit):
    pts = hx.helix_points(rise, twist, unit, (-BOX * APIX / 2, BOX * APIX / 2))
    return hx.points_to_map(pts, BOX, APIX, 6.0, dev=gpu.default())


def _project(V, A, t):
    fy, fx = freqs(BOX, V.dev)
    ph = TWO_PI / (BOX * APIX)
    P = V.project(A.to(V.dev).float())
    t = t.to(V.dev).float()
    e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
    return torch.fft.irfft2(P * e, s=(BOX, BOX), norm="forward")


def _filaments(d, vols, cls_f, noise, seed):
    """Segments of N_FIL filaments (filament f made of vols[cls_f[f]]), side views at a random rot, each filament a
    traced direction (psi prior) and a random polarity; a RELION star with 3D poses and half sets by filament."""
    g = torch.Generator().manual_seed(seed)
    n = N_FIL * PER_FIL
    fil = torch.arange(N_FIL).repeat_interleave(PER_FIL)
    cls = torch.as_tensor(cls_f)[fil]
    prior = (torch.rand(N_FIL, generator=g) * 360 - 180)[fil]
    polar = torch.where(torch.rand(N_FIL, generator=g) < 0.5, 0.0, 180.0)[fil]
    psi = prior + polar + torch.randn(n, generator=g) * 2.0
    rot = torch.rand(n, generator=g) * 360 - 180
    tilt = 90 + torch.randn(n, generator=g) * 3.0
    A = ab.euler_to_matrix(rot, tilt, psi)
    img = torch.zeros(n, BOX, BOX, device=gpu.default())
    for k, v in enumerate(vols):
        sel = torch.nonzero(cls == k).squeeze(1)
        if len(sel):
            V = ab.Volume(BOX, gpu.default())
            V.set_real(v)
            img[sel.to(img.device)] = _project(V, A[sel], torch.zeros(len(sel), 2))
    img = img / img.std() + noise * torch.randn(img.shape, generator=g).to(img.device)
    img = img.cpu().numpy().astype(np.float32)
    os.makedirs(os.path.join(d, "Extract"), exist_ok=True)
    rows = []
    for m in range(N_FIL // FIL_PER_MIC):
        stack = f"Extract/mic{m}.mrcs"
        sl = slice(m * FIL_PER_MIC * PER_FIL, (m + 1) * FIL_PER_MIC * PER_FIL)
        with mrcfile.new(os.path.join(d, stack)) as f:
            f.set_data(img[sl])
            f.voxel_size = APIX
        for j, i in enumerate(range(sl.start, sl.stop)):
            f_ = int(fil[i])
            k = i % PER_FIL
            rows.append(dict(rlnImageName=f"{j + 1:06d}@{stack}", rlnMicrographName=f"MotionCorr/mic{m}.mrc",
                             rlnCoordinateX=200.0 + 10 * k, rlnCoordinateY=200.0 + 300 * (f_ % FIL_PER_MIC),
                             rlnHelicalTubeID=f_ % FIL_PER_MIC + 1, rlnHelicalTrackLengthAngst=STEP * k,
                             rlnAnglePsiPrior=float(prior[i]), rlnAngleTiltPrior=90.0,
                             rlnAngleRot=float(rot[i]), rlnAngleTilt=float(tilt[i]), rlnAnglePsi=float(psi[i]),
                             rlnOriginXAngst=0.0, rlnOriginYAngst=0.0, rlnRandomSubset=1 + (f_ % 2),
                             rlnOpticsGroup=1))
    optics = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1], rlnImagePixelSize=[APIX],
                               rlnImageSize=[BOX], rlnImageDimensionality=[2], rlnMicrographPixelSize=[1.0]))
    path = os.path.join(d, "particles.star")
    write_star(path, dict(optics=optics, particles=pd.DataFrame(rows)))
    return path, np.asarray(cls_f)


def _imported(tmp_path, name, star):
    prj = Project(str(tmp_path / name))
    j = import_job(prj, ImportParticlesSettings(path=star, particle_a=110, invert="no", ctf="none", sym="C1"))
    run_import(prj, j, **QUIET)
    j = prj.job(j.id)
    return prj, j, prj.job(j.params["particles"])


def _truth_per_segment(prj, job, cls_f):
    """Per row of the job's particles table: the true class (from the segment's filament) and the job's class."""
    from celeris.jobs import particle_source
    p = prj.table(job, "particles").read()
    ex = prj.job(job.params["particles"])
    src = particle_source(prj, ex)
    uid = src.parts["celUid"].to_numpy(np.int64)
    mic = src.parts["celMovie"].to_numpy(np.int64)
    tube = src.parts["rlnHelicalTubeID"].to_numpy(np.int64)
    order = np.argsort(uid)
    r = order[np.searchsorted(uid[order], np.asarray(p["uid"], np.int64))]
    mics = np.unique(mic)
    f = np.searchsorted(mics, mic[r]) * FIL_PER_MIC + tube[r] - 1
    return cls_f[f], np.asarray(p["cls"], np.int64), f


def _accuracy(t, z):
    return max(float((t == z).mean()), float((t != z).mean()))


@pytest.fixture(scope="module")
def twists(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("twists"))
    g = np.random.default_rng(1)
    cls_f = (g.random(N_FIL) >= 0.3).astype(int)
    return _filaments(d, [_helix(22.0, 60.0, UNIT), _helix(22.0, 47.0, UNIT)], cls_f, 1.5, 3)


def test_hetero_refine_helical_from_lattices(tmp_path, twists):
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    star, cls_f = twists
    prj, imp, ex = _imported(tmp_path, "prj", star)
    common = dict(helical_rise_a=(22.0,), helical_twist_deg=(60.0, 47.0), helical_outer_a=(120.0,),
                  helical_z_percentage=0.5, helical_tilt_range_deg=12.0, res_start_a=20.0, diameter_a=110,
                  max_res_a=10.0, sharpen=False, local_res=False, scratch="off", gpus="0")
    s = HeteroRefineSettings(references=("lattice", "lattice"), n_iter=6, helical_lock_iters=3, **common)
    job = hetero_refine_job(prj, ex, None, s)
    summ = run_hetero_refine(prj, job, **QUIET)
    t, z, f = _truth_per_segment(prj, job, cls_f)
    assert (t == z).mean() >= 0.98, (t == z).mean()             # class k is the class of the k-th symmetry
    # classes per filament: no filament split between classes
    assert summ["helical"]["filament_classes"]["mixed"] == 0
    cp = summ["helical"]["class_power"]                         # helical classes compete at one power per shell
    assert cp["mode"] == "match" and cp["passes"] >= 3, cp      # (the reference builds of the 6 iterations)
    tab = summ["class_table"]
    assert [round(r["twist_deg"]) for r in tab] == [60, 47] and all(r["rise_a"] == 22.0 for r in tab)
    assert all(r["resolution_a"] < 20.0 for r in tab), [r["resolution_a"] for r in tab]    # halves in one frame (27 A without the join)
    # each class map carries its own screw
    for k, (w, w_other) in enumerate(((60.0, 47.0), (47.0, 60.0))):
        m = torch.as_tensor(np.asarray(mrcfile.read(prj.job(job.id).find(f"class{k + 1:02d}_map.mrc")), np.float32))
        own = hx.symmetry_cc(m, APIX, 22.0, w, z_percentage=0.5, outer_a=60.0)
        other = hx.symmetry_cc(m, APIX, 22.0, w_other, z_percentage=0.5, outer_a=60.0)
        # margin 0.09: with the start map scaled in projection units ((b / b0)^2, jobs._scale_to_data / ref) class 2
        # reads own 0.981 / other 0.882 (0.099); the (b / b0)^3 start, b / b0 too strong, read just over 0.1
        assert own > other + 0.09 and own > 0.9, (k, own, other)
    # without global search each particle keeps its one pose for every reference: refused on classes in frames of
    # their own (helical classes: each its own)
    s_off = HeteroRefineSettings(references=(f"{job.id}:1", f"{job.id}:2"), n_iter=3, global_search=False, **common)
    with pytest.raises(ValueError, match="frame"):
        run_hetero_refine(prj, hetero_refine_job(prj, ex, job, s_off), **QUIET)
    # continued from its class maps and poses (no join): the class differences come back from both half sets
    s2 = HeteroRefineSettings(references=(f"{job.id}:1", f"{job.id}:2"), n_iter=3, **common)
    job2 = hetero_refine_job(prj, ex, job, s2)
    summ2 = run_hetero_refine(prj, job2, **QUIET)
    t, z, f = _truth_per_segment(prj, job2, cls_f)
    assert (t == z).mean() >= 0.98, (t == z).mean()
    assert summ2["reproducibility"]["reproduced"] == 2, summ2["reproducibility"]


def test_hetero_refine_helical_settings_refused(tmp_path, twists):
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job
    star, _ = twists
    prj, imp, ex = _imported(tmp_path, "prj", star)
    with pytest.raises(ValueError, match="one per class"):
        hetero_refine_job(prj, ex, None, HeteroRefineSettings(references=("lattice",) * 3, helical_rise_a=(22.0, 22.0),
                                                              helical_twist_deg=(60.0,)))
    with pytest.raises(ValueError, match="rise and twist"):
        hetero_refine_job(prj, ex, imp, HeteroRefineSettings(references=("lattice", "lattice")))
    with pytest.raises(ValueError, match="global_search off"):        # not helical: only the global search finds poses
        hetero_refine_job(prj, ex, None, HeteroRefineSettings(references=(str(imp.id), str(imp.id)),
                                                              global_search=False))


def _class3d(prj, ex, imp):
    from celeris.class3d import Class3DSettings, class3d_job, run_class3d
    s = Class3DSettings(n_classes=2, n_iter=6, res_a=12.0, diameter_a=110, helical_rise_a=22.0, helical_twist_deg=60.0,
                        helical_outer_a=120.0, helical_z_percentage=0.5, sharpen=False, local_res=False, scratch="off",
                        gpus="0")
    job = class3d_job(prj, ex, imp, None, s)
    return job, run_class3d(prj, job, **QUIET)


def test_class3d_helical_decorated(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("decorated"))
    g = np.random.default_rng(2)
    cls_f = (g.random(N_FIL) >= 0.35).astype(int)
    star, cls_f = _filaments(d, [_helix(22.0, 60.0, UNIT_DEC), _helix(22.0, 60.0, UNIT)], cls_f, 2.0, 4)
    prj, imp, ex = _imported(tmp_path_factory.mktemp("p"), "prj", star)
    job, summ = _class3d(prj, ex, imp)
    t, z, f = _truth_per_segment(prj, job, cls_f)
    assert _accuracy(t, z) >= 0.98, _accuracy(t, z)
    assert summ["helical"]["rise_a"] == 22.0 and summ["helical"]["unit"] == "filament"
    assert summ["reproducibility"]["reproduced"] >= 2, summ["reproducibility"]
    # one filament, one class
    for f_ in np.unique(f):
        assert len(np.unique(z[f == f_])) == 1


def test_class3d_helical_one_state(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("one"))
    star, cls_f = _filaments(d, [_helix(22.0, 60.0, UNIT)], np.zeros(N_FIL, int), 2.0, 5)
    prj, imp, ex = _imported(tmp_path_factory.mktemp("p1"), "prj", star)
    job, summ = _class3d(prj, ex, imp)
    rep = summ.get("reproducibility") or {}
    assert rep.get("reproduced", 0) < 2, rep


def _write_map(path, vol):
    with mrcfile.new(str(path), overwrite=True) as f:
        f.set_data(np.ascontiguousarray(vol.detach().cpu().numpy().astype(np.float32)))
        f.voxel_size = APIX
    return str(path)


def _refine(prj, ex, poses, ref, **kw):
    from celeris.jobs import Refine3DSettings, refine3d_job, run_refine3d
    s = Refine3DSettings(diameter_a=110, max_res_a=10.0, sharpen=False, local_res=False, scratch="off", gpus="0", **kw)
    job = refine3d_job(prj, ex, poses, ref, s)
    return job, run_refine3d(prj, job, **QUIET)


def test_helical_refinement_of_a_class3d_class_keeps_its_poses(tmp_path_factory):
    """Helical Refine3D -> Class3D at its poses without a screw -> helical Refine3D of one class: the Class3D passed
    the helical refinement's poses on unchanged (jobs_refine3d.HELICAL_POSE_PASSERS), so the last refinement keeps
    them and starts each half from the class's own half map - no searched start (START_SEARCH), which would draw rot
    anew, drop the shift along the axis and start both halves from one map."""
    from celeris import jobs_refine3d as jr
    from celeris.class3d import Class3DSettings, class3d_job, run_class3d
    d = tmp_path_factory.mktemp("chain")
    star, _ = _filaments(str(d), [_helix(22.0, 60.0, UNIT)], np.zeros(N_FIL, int), 1.5, 6)
    prj, imp, ex = _imported(tmp_path_factory.mktemp("pc"), "prj", star)
    hel = dict(helical_rise_a=22.0, helical_twist_deg=60.0, helical_outer_a=120.0, helical_z_percentage=0.5,
               helical_search=False)
    r1, _ = _refine(prj, ex, imp, None, n_iter=2, res_start_a=15.0,
                    reference_map=_write_map(d / "ref.mrc", _helix(22.0, 60.0, UNIT)), **hel)
    c = class3d_job(prj, ex, r1, r1, Class3DSettings(n_classes=2, n_iter=2, res_a=12.0, check_halves=False,
                                                      diameter_a=110, sharpen=False, local_res=False, scratch="off",
                                                      gpus="0"))
    run_class3d(prj, c, **QUIET)
    assert jr.helical_poses(prj, prj.job(c.id)) is True
    r2, summ = _refine(prj, ex, c, c, classes=(1,), n_iter=1, res_start_a=15.0, **hel)
    assert summ["helical"].get("start_poses") not in ("searched", "priors"), summ["helical"].get("start_poses")
    assert "start_search" not in summ["helical"]
    assert summ["start"] == "half maps", summ["start"]


def test_hetero_refine_helical_from_c1_poses(tmp_path, twists):
    """A 2-class helical HeteroRefine from the poses of a C1 refinement (no helical record): rot and the shift along
    the axis searched within the priors in iterations 1 - 2, the first at 30 A (jobs_hetero.START_SEARCH_RES_A, as
    Refine3D's searched start); the job runs to its classes and records the start."""
    from celeris.jobs import HeteroRefineSettings, hetero_refine_job, run_hetero_refine
    star, cls_f = twists
    prj, imp, ex = _imported(tmp_path, "prj", star)
    c1, _ = _refine(prj, ex, imp, None, n_iter=2, res_start_a=15.0,
                    reference_map=_write_map(tmp_path / "ref.mrc", _helix(22.0, 60.0, UNIT)))
    s = HeteroRefineSettings(references=(str(c1.id), str(c1.id)), n_iter=4, helical_rise_a=(22.0,),
                             helical_twist_deg=(60.0, 47.0), helical_outer_a=(120.0,), helical_z_percentage=0.5,
                             helical_tilt_range_deg=12.0, diameter_a=110, max_res_a=10.0, sharpen=False,
                             local_res=False, scratch="off", gpus="0")
    job = hetero_refine_job(prj, ex, c1, s)
    summ = run_hetero_refine(prj, job, **QUIET)
    h = summ["helical"]
    assert h["start_poses"] == "searched" and h["start_search"]["iterations"] == [1, 2], h.get("start_search")
    assert h["start_search"]["res_start_a"] == 30.0
    tab = summ["class_table"]
    assert len(tab) == 2 and sum(int(r["particles"]) for r in tab) > 0
    t, z, _ = _truth_per_segment(prj, job, cls_f)
    print("hetero from C1 poses: class agreement", round(_accuracy(t, z), 3), [r.get("resolution_a") for r in tab])


def test_touching_filaments_share_a_half():
    """The same filament picked twice (two tube ids over the same pixels) is one group for the half sets; filaments
    apart stay apart; a segment a class cannot score does not rule its filament out of that class."""
    from celeris.filament import half_sets, touching_filaments
    step = 10.0
    xy, key = [], []
    for tube, (x0, y0) in enumerate([(0, 0), (2, 1), (0, 300), (500, 0)]):     # tubes 0 and 1: one filament
        for k in range(12):
            xy.append((x0 + k * step, y0))
            key.append((7, tube))
    xy, key = np.asarray(xy), np.asarray(key)
    grp, joined = touching_filaments(key, xy)
    assert joined == 1
    assert len(np.unique(grp[key[:, 1] <= 1])) == 1 and len(np.unique(grp)) == 3
    for seed in range(5):
        h = half_sets(np.stack([key[:, 0], grp], 1), seed=seed)
        assert len(np.unique(h[key[:, 1] <= 1])) == 1
    ll = torch.tensor([[0.0, -1.0]] * 6 + [[0.0, -float("inf")]])          # one segment outside class 2's priors
    ev = hx.filament_class_evidence(ll, np.zeros(7, int))
    assert torch.isfinite(ev).all() and int(ev[0].argmax()) == 0
    ll2 = torch.tensor([[-1.0, 0.0]] * 6 + [[-float("inf"), 0.0]])
    assert int(hx.filament_class_evidence(ll2, np.zeros(7, int))[0].argmax()) == 1


def test_class2d_helical_prior_puts_filaments_along_x(tmp_path, twists):
    """Class2D of filament segments (helical auto): each segment's in-plane angle stays near its traced direction,
    either way round, so the filament lies along x in every class frame (psi_2d = -psi_prior mod 180; without the
    prior the axes scatter); the filament groups come out as a column of the particles."""
    from celeris.jobs import new_job, particle_source, run_class2d
    star, cls_f = twists
    prj, imp, ex = _imported(tmp_path, "prj", star)
    j = new_job(prj, "Class2D", {"particles": ex.id}, dict(n_classes=3, diameter_a=110, max_res_a=10.0,
                                                            filament_groups=2, scratch="off", gpus="0"))
    summ = run_class2d(prj, j, **QUIET)
    assert summ["helical_2d"]["psi_sigma_deg"] == 5.0 and prj.job(j.id).params["helical_2d_used"]
    src = particle_source(prj, ex)
    p = prj.table(prj.job(j.id), "particles").read()
    uid = src.parts["celUid"].to_numpy(np.int64)
    o = np.argsort(uid)
    r = o[np.searchsorted(uid[o], np.asarray(p["uid"], np.int64))]
    v = np.remainder(np.asarray(p["psi"], np.float64) + src.parts["rlnAnglePsiPrior"].to_numpy(np.float64)[r], 180.0)
    v = np.where(v > 90, v - 180, v)
    # the frame: centred on x (signed median ~0); the spread: the prior's 5 deg on a ~3.5 deg angular grid, within 3 sigma
    assert abs(float(np.median(v))) < 2.0, np.median(v)
    assert float((np.abs(v) < 15.1).mean()) > 0.97, np.percentile(np.abs(v), [50, 90, 99])
    assert set(np.unique(np.asarray(p["filament_group"], np.int64))) <= {1, 2}
    assert summ["helical_2d"]["filaments"]["filaments"] == N_FIL
    # the engine's half sets kept with the alignments (half_2d, the export's split): one filament, one half
    key = src.parts["rlnMicrographName"].astype(str).to_numpy()[r] + "#" + src.parts["rlnHelicalTubeID"].astype(str).to_numpy()[r]
    h = np.asarray(p["half_2d"], np.int64)
    assert set(np.unique(h)) == {0, 1} and all(len(np.unique(h[key == k])) == 1 for k in np.unique(key))


def test_class2d_half_sets_keep_filaments_together(tmp_path):
    """The 2D engine's odd / even half sets (the FRC that regularises the classes and gives their resolution) keep every
    filament in one half. Overlapping segments share pixels: boxes cut 8 % of their length apart from strips of pure
    noise, consecutive rows in opposite halves (index parity, as before), read the resolution limit - by filament the
    noise reads as noise."""
    from celeris.engine import Classifier2D, Params
    from celeris.filament import parts_halves
    from celeris.maputil import write_mrc
    from celeris.sources import open_source
    box, apix, step, per, n_strip = 48, 4.0, 4, 60, 24
    rng = np.random.default_rng(0)
    segs, tube, mic = [], [], []
    for s in range(n_strip):
        m = rng.standard_normal((box, box + step * per)).astype(np.float32)
        for i in range(per):
            segs.append(m[:, i * step:i * step + box])
            tube.append(1 + s % 4)                    # tube ids are per micrograph
            mic.append(f"mic{s // 4:03d}.mrc")
    path = str(tmp_path / "noise.mrcs")
    write_mrc(path, np.stack(segs), apix)
    parts = pd.DataFrame({"rlnHelicalTubeID": tube, "rlnMicrographName": mic})
    h = parts_halves(parts)
    fil = pd.factorize(parts["rlnMicrographName"] + "/" + parts["rlnHelicalTubeID"].astype(str))[0]
    assert all(len(np.unique(h[fil == f])) == 1 for f in np.unique(fil))
    assert abs(int((h == 0).sum()) - int((h == 1).sum())) <= per
    assert parts_halves(pd.DataFrame({"rlnImageName": ["a"]})) is None

    def run(by_filament):
        src = open_source(path, no_ctf=True, apix=apix)
        src._parts = pd.concat([src.parts, parts], axis=1)
        clf = Classifier2D(src, Params(n_classes=3, diameter_a=150.0, max_res_a=10.0, polarity=1), log=lambda *a, **k: None)
        assert clf.half_of is not None and np.array_equal(clf.half_of, h)
        if not by_filament:
            clf.half_of = None                        # index parity
        clf.run(seed=1)
        return float(clf.est_res)

    assert run(True) > 16.0
    assert run(False) < 12.0                          # (the leak this guards against: the test can see it)


def test_window_classes_need_a_track_for_every_segment():
    """helical_classes "window": a segment without a track length (NaN) made the global span NaN and every row's window
    the whole data set (each segment got the same evidence, two filaments pooled); without the track column the window
    setting silently became whole filaments. Both are refused; good tracks keep their windows within each filament."""
    from types import SimpleNamespace
    from celeris.jobs import _hetero_helical_setup
    ll = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 5.0]], dtype=torch.float64)
    fil = np.array([0, 0, 1, 1])
    tr = np.array([0.0, 30.0, 0.0, 30.0])
    ev = hx.filament_class_evidence(ll, fil, tr, "window", 10.0)
    assert torch.allclose(ev.double(), ll)                         # windows of 10 A: each segment alone
    ev = hx.filament_class_evidence(ll, fil, tr, "window", 100.0)
    assert torch.allclose(ev[0].double(), ll[:2].sum(0)) and torch.allclose(ev[2].double(), ll[2:].sum(0))
    with pytest.raises(ValueError, match="track"):
        hx.filament_class_evidence(ll, fil, np.array([0.0, np.nan, 0.0, 30.0]), "window", 100.0)
    with pytest.raises(ValueError, match="track"):
        hx.filament_class_evidence(ll, fil, None, "window", 100.0)
    parts = pd.DataFrame(dict(celMovie=[1, 1, 1, 1], rlnHelicalTubeID=[1, 1, 2, 2], rlnAnglePsiPrior=0.0))
    s = SimpleNamespace(helical_classes="window", helical_class_window_a=100.0)
    for p_ in (parts, parts.assign(rlnHelicalTrackLengthAngst=[0.0, np.nan, 0.0, 30.0])):
        with pytest.raises(ValueError, match="track"):
            _hetero_helical_setup(None, None, SimpleNamespace(parts=p_), np.arange(4), None, s, [], None)


def test_helical_refinements_refuse_a_solvent_mask_they_would_not_use():
    """A helical Refine3D / HeteroRefine masks its references with each model's cylinder (helical.helical_masks); a
    MaskCreate job, an .mrc, static or none given as the solvent mask was registered as an input and then dropped
    without a word. Refused at make; auto (the default) stays allowed."""
    from celeris.jobs_hetero import HeteroRefineSettings, check_hetero_refine
    from celeris.jobs_refine3d import Refine3DSettings, check_refine3d
    hel = dict(helical_rise_a=4.75, helical_twist_deg=-1.0)
    check_refine3d(Refine3DSettings(**hel))                               # auto: fine
    check_refine3d(Refine3DSettings(mask="12"))                           # not helical: a mask job is used
    for m in ("12", "/data/mask.mrc", "static", "none"):
        with pytest.raises(ValueError, match="helical"):
            check_refine3d(Refine3DSettings(mask=m, **hel))
    hh = dict(references=("1", "2"), helical_rise_a=(4.75,), helical_twist_deg=(-1.0,))
    check_hetero_refine(HeteroRefineSettings(**hh))
    check_hetero_refine(HeteroRefineSettings(references=("1", "2"), mask="12"))
    with pytest.raises(ValueError, match="helical"):
        check_hetero_refine(HeteroRefineSettings(mask="12", **hh))


def test_segment_overlap_keeps_filaments_numbered_past_100000_apart():
    """(micrograph, filament) was packed as movie * 100000 + tube: filament 100001 of micrograph 0 and filament 1 of
    micrograph 1 shared a key, their segments interleaved and the overlap came out doubled."""
    from types import SimpleNamespace
    import pandas as pd
    from celeris.jobs_hetero import segment_overlap
    tr = np.arange(5) * 30.0
    parts = pd.DataFrame(dict(celMovie=[0] * 5 + [1] * 5, rlnHelicalTubeID=[100001] * 5 + [1] * 5,
                              rlnHelicalTrackLengthAngst=np.concatenate([tr, tr + 15.0])))
    assert segment_overlap(SimpleNamespace(parts=parts), np.arange(10), 300.0) == pytest.approx(10.0)


def test_class_power_match_equalises_each_halfs_shell_power():
    """match_class_power: in each half every live model's spectrum is scaled per shell to the models' geometric-mean
    power there (phases kept); a half's factors come from that half's maps alone; a retired model is left as it is."""
    dev = gpu.default()
    g = torch.Generator().manual_seed(4)

    def vol(scale):
        V = ab.Volume(BOX, dev)
        V.set_real((torch.randn(BOX, BOX, BOX, generator=g) * scale).to(dev))
        return V

    refs = [[vol(1.0), vol(1.0)], [vol(0.3), vol(0.5)], [vol(2.0), vol(2.0)]]
    before = [[r.ft.clone() for r in rm] for rm in refs]
    n = BOX // 2 + 1
    G = refs[0][0].G
    sh = ab._shells_at(G, refs[0][0].pad, dev, 0, G).long()
    p_before = [[ab._shell_power(r, n) for r in rm] for rm in refs]
    f = ab.match_class_power(refs, [0, 1], BOX)
    for h in (0, 1):
        ok = (p_before[0][h] > 0) & (p_before[1][h] > 0)            # (every shell inside the box: all of them)
        assert int(ok.sum()) == n
        p0, p1 = (ab._shell_power(refs[m][h], n) for m in (0, 1))
        assert torch.allclose(p0, p1, rtol=1e-3), h
        gm = (p_before[0][h] * p_before[1][h]).sqrt()               # the geometric mean of the two
        assert torch.allclose(p0, gm, rtol=1e-3), h
        for m in (0, 1):            # each coefficient = its old value x its shell's factor (phases unchanged)
            fm = f[m][h].to(dev)
            assert float(fm.max()) < 10.0                           # (the cap is not what made them equal)
            want = before[m][h] * fm[sh.clamp(max=n - 1)][None]
            assert torch.allclose(refs[m][h].ft, want, rtol=1e-4, atol=1e-6 * float(want.abs().max())), (m, h)
    assert torch.equal(refs[2][0].ft, before[2][0]) and torch.equal(refs[2][1].ft, before[2][1])   # not live
    # half 1's factors do not depend on half 0's maps
    refs2 = [[vol(5.0), ab.Volume(BOX, dev, ft=before[0][1].clone())],
             [vol(0.1), ab.Volume(BOX, dev, ft=before[1][1].clone())]]
    f2 = ab.match_class_power(refs2, [0, 1], BOX)
    assert torch.allclose(f2[0][1], f[0][1]) and torch.allclose(f2[1][1], f[1][1])


def test_sharpen_reads_a_rise_per_class_as_helical():
    """HeteroRefine's helical classes store one rise per class: the job's own sharpening read the list as one number
    and failed ("float() argument ... not 'list'"), so their maps were never sharpened."""
    from types import SimpleNamespace
    from celeris import sharpen as sh
    assert sh._is_helical(SimpleNamespace(params={"helical_rise_a": [5.253, 5.264]}))
    assert sh._is_helical(SimpleNamespace(params={"helical_rise_a": 4.75}))
    assert not sh._is_helical(SimpleNamespace(params={"helical_rise_a": [0.0, 0.0]}))
    assert not sh._is_helical(SimpleNamespace(params={"helical_rise_a": 0}))
    assert not sh._is_helical(SimpleNamespace(params={}))

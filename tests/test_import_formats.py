# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle imports from synthetic cryoSPARC / RELION sets, one layout each (importparticles.py): the import runs, the
images read through the Extract job (export.job_source, as every 2D / 3D job loads them, and the dashboard's crops)
are the input's pixels (white protein), and CTF, optics groups, phase shift, helical columns and 3D poses are carried.
Every synthetic image holds its particle index in pixel [0, 0], so a read image names the row it should equal."""
import os
import sys
import threading

import mrcfile
import numpy as np
import pandas as pd
import pytest
from celeris import particlestore
import yaml

from celeris.export import job_source
from celeris.importparticles import import_particles
from celeris.project import Project
from celeris.star import write_star

BOX, APIX, MIC_APIX, SHAPE = 32, 2.0, 1.0, (400, 500)
quiet = dict(log=lambda *a: None)


def _images(n, dark=True, seed=0):
    """n particle images: a blob (dark or white protein) plus noise, pixel [0, 0] = the index."""
    rng = np.random.default_rng(seed)
    r = np.arange(BOX) - BOX // 2
    blob = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * 4.0 ** 2)).astype(np.float32)
    imgs = (-3 if dark else 3) * blob[None] + rng.normal(size=(n, BOX, BOX)).astype(np.float32)
    imgs[:, 0, 0] = np.arange(n, dtype=np.float32)
    return imgs


def _write_mrc(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(np.asarray(data, np.float32))
        f.voxel_size = APIX


def _layout(n_mic, per, files="per_mic"):
    """(micrograph of each particle, file key of each particle, index within that file)."""
    mic = np.repeat(np.arange(n_mic), per)
    n = len(mic)
    if files == "per_mic":
        key, idx = mic.copy(), np.concatenate([np.arange(per)] * n_mic)
    else:                                            # restacked: batches of 7 over micrograph boundaries
        key, idx = np.arange(n) // 7, np.arange(n) % 7
    return mic, key, idx


def _check_images(prj, ex, truth, sign=1.0, atol=1e-5):
    """Every particle of the Extract job, as the engine's loader reads it, is the input image (x sign)."""
    src = job_source(prj.job(ex).path)
    got = src.read_all()
    i = np.rint(np.abs(got[:, 0, 0])).astype(int)
    assert len(np.unique(i)) == len(i)
    np.testing.assert_allclose(got[:, 1:, 1:], sign * truth[i][:, 1:, 1:], atol=atol)
    return src, i


# --------------------------------------------------------------------------- cryoSPARC
def _cs_set(root, n_mic=4, per=6, files="per_mic", job="J7", absolute=False, prefix="", poses=False,
            align2d=False, dark=True, split_passthrough=False, missing=False):
    """A cryoSPARC project folder root/ with an extraction job root/<job>/: stacks in extract/, the particles in
    <job>_particles.cs (or .csg with a passthrough file for ctf when split_passthrough)."""
    mic, key, idx = _layout(n_mic, per, files)
    n = len(mic)
    imgs = _images(n, dark)
    paths = {}
    for k in np.unique(key):
        rel = f"{job}/extract/{'mic' if files == 'per_mic' else 'batch'}{k:03d}_particles.mrc"
        paths[k] = rel
        if not (missing and k == np.unique(key)[-1]):
            _write_mrc(os.path.join(root, rel), imgs[key == k][np.argsort(idx[key == k])])
    rng = np.random.default_rng(1)
    blob = [(os.path.join(root, paths[k]) if absolute else prefix + paths[k]).encode() for k in key]
    fields = [("uid", "<u8"), ("blob/path", f"S{max(len(b) for b in blob)}"), ("blob/idx", "<u4"),
              ("blob/shape", "<u4", (2,)), ("blob/psize_A", "<f4"), ("blob/sign", "<f4"),
              ("location/micrograph_uid", "<u8"), ("location/micrograph_path", "S64"),
              ("location/micrograph_shape", "<u4", (2,)), ("location/micrograph_psize_A", "<f4"),
              ("location/center_x_frac", "<f4"), ("location/center_y_frac", "<f4")]
    ctf_f = [("ctf/accel_kv", "<f4"), ("ctf/cs_mm", "<f4"), ("ctf/amp_contrast", "<f4"), ("ctf/df1_A", "<f4"),
             ("ctf/df2_A", "<f4"), ("ctf/df_angle_rad", "<f4"), ("ctf/phase_shift_rad", "<f4"), ("ctf/scale", "<f4"),
             ("ctf/bfactor", "<f4"), ("ctf/exp_group_id", "<u4")]
    a3 = [("alignments3D/pose", "<f4", (3,)), ("alignments3D/shift", "<f4", (2,)), ("alignments3D/psize_A", "<f4"),
          ("alignments3D/split", "<u4"), ("alignments3D/class", "<u4")] if poses else []
    a2 = [("alignments2D/pose", "<f4"), ("alignments2D/shift", "<f4", (2,)), ("alignments2D/class", "<u4")] \
        if align2d else []
    a = np.zeros(n, fields + ([] if split_passthrough else ctf_f) + a3 + a2)
    a["uid"] = rng.integers(1, 2 ** 62, n, dtype=np.uint64)
    a["blob/path"] = blob
    a["blob/idx"] = idx
    a["blob/shape"] = BOX
    a["blob/psize_A"] = APIX
    a["blob/sign"] = -1
    a["location/micrograph_uid"] = mic + 1000
    a["location/micrograph_path"] = [f"S1/motioncorrected/mic{m:03d}_doseweighted.mrc".encode() for m in mic]
    a["location/micrograph_shape"] = SHAPE
    a["location/micrograph_psize_A"] = MIC_APIX
    a["location/center_x_frac"] = (40 + 30 * (np.arange(n) % per)) / SHAPE[1]
    a["location/center_y_frac"] = (50 + 7 * mic) / SHAPE[0]
    ctf = np.zeros(n, ctf_f)
    ctf["ctf/accel_kv"], ctf["ctf/cs_mm"], ctf["ctf/amp_contrast"] = 300, 2.7, 0.07
    ctf["ctf/df1_A"] = 15000 + 100 * np.arange(n)
    ctf["ctf/df2_A"] = 14000 + 100 * np.arange(n)
    ctf["ctf/df_angle_rad"] = 0.5
    ctf["ctf/scale"] = 1
    ctf["ctf/exp_group_id"] = 1 + (mic % 2)
    if not split_passthrough:
        for f, *_ in ctf_f:
            a[f] = ctf[f]
    if poses:
        a["alignments3D/pose"] = rng.normal(size=(n, 3)) * 0.8
        a["alignments3D/shift"] = rng.normal(size=(n, 2))
        a["alignments3D/psize_A"] = APIX
        a["alignments3D/split"] = np.arange(n) % 2
    if align2d:
        a["alignments2D/pose"] = rng.uniform(0, 6, n)
        a["alignments2D/class"] = np.arange(n) % 3
    jd = os.path.join(root, job)
    os.makedirs(jd, exist_ok=True)
    if not split_passthrough:
        path = os.path.join(jd, f"{job}_particles.cs")
        with open(path, "wb") as f:
            np.save(f, a)
        return path, imgs, a, ctf
    with open(os.path.join(jd, "extracted_particles.cs"), "wb") as f:
        np.save(f, a)
    pt = np.zeros(n, [("uid", "<u8")] + ctf_f)
    perm = rng.permutation(n)                        # the passthrough's rows in another order (matched on uid)
    pt["uid"] = a["uid"][perm]
    for f, *_ in ctf_f:
        pt[f] = ctf[f][perm]
    with open(os.path.join(jd, f"{job}_passthrough_particles.cs"), "wb") as f:
        np.save(f, pt)
    groups = {g: dict(metafile=">extracted_particles.cs", num_items=n, type=f"particle.{g}") for g in ("blob", "location")}
    groups["ctf"] = dict(metafile=f">{job}_passthrough_particles.cs", num_items=n, type="particle.ctf")
    path = os.path.join(jd, f"{job}_particles.csg")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(created="2026-01-01", group=dict(name="particles", type="particle"), results=groups,
                            version="v4.7.1"), f)
    return path, imgs, a, ctf


@pytest.mark.parametrize("where", ["sibling", "given", "none"])
def test_cryosparc_without_micrograph_pixel_size(tmp_path, where):
    """cryoSPARC before v4.5 wrote no location/micrograph_psize_A (a v4.4.1 extraction's .cs): the pixel size comes
    from the micrograph .cs beside it (matched by micrograph uid), else micrograph_apix, else a clear refusal."""
    root = str(tmp_path / "CS-proj")
    path, imgs, a, ctf = _cs_set(root, split_passthrough=True)
    jd = os.path.dirname(path)
    ep = os.path.join(jd, "extracted_particles.cs")
    old = np.load(ep)
    keep = [d for d in old.dtype.descr if d[0] != "location/micrograph_psize_A"]
    b = np.zeros(len(old), keep)
    for f in b.dtype.names:
        b[f] = old[f]
    with open(ep, "wb") as f:
        np.save(f, b)
    if where == "sibling":
        mics = np.unique(a["location/micrograph_uid"])
        m = np.zeros(len(mics), [("uid", "<u8"), ("micrograph_blob_non_dw/psize_A", "<f4")])
        m["uid"], m["micrograph_blob_non_dw/psize_A"] = mics[::-1], MIC_APIX
        with open(os.path.join(jd, "J7_passthrough_micrographs.cs"), "wb") as f:
            np.save(f, m)
    prj = Project(str(tmp_path / "prj"))
    if where == "none":
        with pytest.raises(Exception, match="micrograph_apix"):
            import_particles(prj, path, particle_a=40, **quiet)
        return
    ex = prj.job(import_particles(prj, path, particle_a=40, micrograph_apix=MIC_APIX if where == "given" else 0.0,
                                  **quiet))
    src, i = _check_images(prj, ex, imgs, sign=-1.0)
    p = prj.particles(ex)
    np.testing.assert_allclose(p["x_a"].to_numpy(), a["location/center_x_frac"][i] * SHAPE[1] * MIC_APIX, atol=0.01)


@pytest.mark.parametrize("kind", ["cs", "csg_passthrough", "absolute", "prefix", "restacked", "copy"])
def test_cryosparc(tmp_path, kind):
    root = str(tmp_path / "CS-proj")
    path, imgs, a, ctf = _cs_set(root, files="restacked" if kind == "restacked" else "per_mic",
                                 absolute=kind == "absolute", prefix=">" if kind == "prefix" else "",
                                 split_passthrough=kind == "csg_passthrough")
    prj = Project(str(tmp_path / "prj"))
    particlestore.set_project_format(prj, "mrcs")     # (the copy is checked at float16 precision: atol 5e-3)
    ex = prj.job(import_particles(prj, path, particle_a=40, copy=kind == "copy", **quiet))
    assert ex.status == "finished" and ex.params["in_place"] == (kind != "copy")
    s = prj.summary_of(ex)
    assert s["particles"] == len(a) and s["micrographs"] == 4 and s["inverted"]          # dark in the input
    assert s["images"] == ("copied" if kind == "copy" else "read in place")
    src, i = _check_images(prj, ex, imgs, sign=-1.0, atol=5e-3 if kind == "copy" else 1e-5)   # white as read (copy: f16)
    assert src.N == len(a) and src.box == BOX and abs(src.apix - APIX) < 1e-6
    np.testing.assert_allclose(src.ctf[:, 0], ctf["ctf/df1_A"][i], rtol=1e-6)               # per-particle defocus
    np.testing.assert_allclose(src.ctf[:, 2], np.degrees(ctf["ctf/df_angle_rad"][i]), rtol=1e-5)
    assert abs(src.optics.q0 - 0.07) < 1e-6
    p = prj.particles(ex)                                                                  # coordinates in A
    np.testing.assert_allclose(p["x_a"].to_numpy(), a["location/center_x_frac"][i] * SHAPE[1] * MIC_APIX, atol=0.01)
    assert (p["mic_ny"] == SHAPE[0]).all() and (p["mic_nx"] == SHAPE[1]).all()
    assert sorted(np.unique(p["optics_group"].astype(int))) == [1, 2]                       # exposure groups kept
    if kind != "copy":                                                                     # the input's own files
        assert all(os.path.isabs(s_) and s_.startswith(root) for s_ in p["stack"])
        assert not os.path.isdir(os.path.join(ex.data_path, "Particles"))
    from celeris.jobview import particle_gallery                                           # the dashboard's crops
    assert len(particle_gallery(prj, ex, n=8)["tiles"]) == 8
    from celeris.export import export                                                      # and back out again
    export(prj, ex, "relion")
    export(prj, ex, "cryosparc")


def test_cryosparc_poses_and_2d(tmp_path):
    """alignments3D become the ImportParticles job's poses (with half sets); alignments2D alone are not poses."""
    from celeris.scheduler import queue_job, run_job
    path, imgs, a, _ = _cs_set(str(tmp_path / "cs"), poses=True, align2d=True)
    prj = Project(str(tmp_path / "prj"))
    j = queue_job(prj, "ImportParticles", {}, dict(path=path, particle_a=40), "set")
    run_job(prj, j, log=lambda *a_: None)
    s = prj.summary_of(j)
    assert s["poses"] and s["half_sets"] and s["particles"] == len(a) and s["phase"] == "done"
    assert set(s["phase_seconds"]) >= {"read", "check", "contrast", "write", "finish"}
    for k in ("particles_job", "micrographs_job", "import_job"):
        assert prj.job(s[k]).status == "finished"
    t = prj.table(j, "particles").read()
    ex = prj.particles(s["particles_job"])
    o = np.argsort(ex["uid"].to_numpy())
    row = o[np.searchsorted(ex["uid"].to_numpy()[o], t["uid"])]
    src = job_source(prj.job(s["particles_job"]).path)
    k = np.rint(np.abs(src.read_all()[:, 0, 0])).astype(int)                # input row of each table row
    from scipy.spatial.transform import Rotation
    from celeris.abinitio import euler_to_matrix
    import torch
    A = euler_to_matrix(torch.tensor(t["rot"], dtype=torch.float64), torch.tensor(t["tilt"], dtype=torch.float64),
                     torch.tensor(t["psi"], dtype=torch.float64)).numpy()
    R = Rotation.from_rotvec(a["alignments3D/pose"][k[row]].astype(np.float64)).as_matrix()
    np.testing.assert_allclose(A, R.transpose(0, 2, 1), atol=1e-4)
    np.testing.assert_array_equal(t["half"], a["alignments3D/split"][k[row]] % 2)
    np.testing.assert_allclose(t["shift_x_a"], -a["alignments3D/shift"][k[row], 0] * APIX, atol=1e-4)
    path2, *_ = _cs_set(str(tmp_path / "cs2"), align2d=True)
    j2 = queue_job(prj, "ImportParticles", {}, dict(path=path2, particle_a=40), "set2d")
    run_job(prj, j2, log=lambda *a_: None)
    assert not prj.summary_of(j2).get("poses") and "rot" not in prj.table(j2, "particles").columns


def test_cryosparc_mixed_blob_sign(tmp_path):
    """A .cs whose rows differ in blob/sign (stacks of white and of dark protein in one file): the rows unlike the
    first come negated as read, so the whole set has one contrast - one sign was applied to every row before."""
    from celeris.sources import CryosparcSource
    root = str(tmp_path / "CS-proj")
    path, imgs, a, ctf = _cs_set(root)
    flip = np.zeros(len(a), bool)
    flip[1::3] = True
    b = a.copy()
    b["blob/sign"] = np.where(flip, 1, -1)
    with open(path, "wb") as f:
        np.save(f, b)
    src = CryosparcSource(path, project_dir=root)
    assert src.mixed_sign and int((src.sign < 0).sum()) == int(flip.sum())
    got = np.zeros((src.N,) + imgs.shape[1:], np.float32)
    for rows, im in src.chunks(threads=1):
        got[rows] = np.asarray(im, np.float32)
    want = imgs * np.where(flip, -1, 1)[:, None, None]
    np.testing.assert_allclose(got, want, atol=1e-5)
    keep = np.arange(0, src.N, 2)
    src.subset(keep)
    assert np.array_equal(src.sign < 0, flip[keep])
    with open(path, "wb") as f:                        # one sign: nothing negated, read in place as before
        np.save(f, a)
    one = CryosparcSource(path, project_dir=root)
    assert not one.mixed_sign and one.sign is None


def test_cryosparc_missing_file(tmp_path):
    """A missing stack fails before any job is made, naming the file and how many."""
    path, *_ = _cs_set(str(tmp_path / "cs"), missing=True)
    prj = Project(str(tmp_path / "prj"))
    with pytest.raises(ValueError, match=r"1 of 4 particle image files are missing, the first: .*mic003_particles"):
        import_particles(prj, path, **quiet)
    assert len(prj.jobs()) == 0


def test_cryosparc_moved(tmp_path):
    """The .cs away from its project folder: found with project_dir, else a clear error."""
    root = str(tmp_path / "cs")
    path, imgs, *_ = _cs_set(root)
    moved = str(tmp_path / "elsewhere" / "particles.cs")
    os.makedirs(os.path.dirname(moved))
    os.replace(path, moved)
    prj = Project(str(tmp_path / "prj"))
    with pytest.raises(ValueError, match="project folder"):
        import_particles(prj, moved, **quiet)
    ex = import_particles(prj, moved, project_dir=root, **quiet)
    _check_images(prj, ex, imgs, sign=-1.0)


def test_truncated_stack(tmp_path):
    root = str(tmp_path / "cs")
    path, *_ = _cs_set(root)
    f = os.path.join(root, "J7", "extract", "mic001_particles.mrc")
    with open(f, "r+b") as fh:
        fh.truncate(os.path.getsize(f) - BOX * BOX * 4 * 2)
    prj = Project(str(tmp_path / "prj"))
    with pytest.raises(ValueError, match="shorter than the particles"):
        import_particles(prj, path, **quiet)


def test_duplicate_rows(tmp_path):
    """A symmetry-expanded set (every row twice: same image, same position) imports each particle once."""
    path, imgs, a, _ = _cs_set(str(tmp_path / "cs"))
    b = np.concatenate([a, a])
    b["uid"][len(a):] += 1
    with open(path, "wb") as f:
        np.save(f, b)
    prj = Project(str(tmp_path / "prj"))
    ex = import_particles(prj, path, **quiet)
    assert prj.summary_of(ex)["duplicates_dropped"] == len(a)
    _check_images(prj, ex, imgs, sign=-1.0)


# --------------------------------------------------------------------------- RELION
def _relion_set(root, version="3.1", n_mic=3, per=5, ext=".mrcs", dark=False, groups=1, phase=False, helical=False,
                poses=False, quoted=False, star_dir="Select/job010"):
    """A RELION project root/: Extract/job005/Movies/micNNN.mrcs and a particles star in root/<star_dir>/."""
    mic, key, idx = _layout(n_mic, per)
    n = len(mic)
    imgs = _images(n, dark)
    rows = []
    for m in range(n_mic):
        rel = f"Extract/job005/Movies/mic{m:03d}{ext}"
        _write_mrc(os.path.join(root, rel), imgs[mic == m])
    rng = np.random.default_rng(2)
    for i in range(n):
        r = dict(rlnImageName=f"{idx[i] + 1:06d}@Extract/job005/Movies/mic{mic[i]:03d}{ext}",
                 rlnMicrographName=f"MotionCorr/job002/Movies/mic{mic[i]:03d}.mrc",
                 rlnCoordinateX=60.0 + 40 * idx[i], rlnCoordinateY=80.0 + 3 * mic[i],
                 rlnDefocusU=20000.0 + 10 * i, rlnDefocusV=19000.0 + 10 * i, rlnDefocusAngle=45.0)
        if version != "3.0":
            r["rlnOpticsGroup"] = 1 + (mic[i] % groups)
        if phase:
            r["rlnPhaseShift"] = 60.0 + i
        if helical:
            r.update(rlnHelicalTubeID=1 + idx[i] // 3, rlnHelicalTrackLengthAngst=28.0 * (idx[i] % 3),
                     rlnAnglePsiPrior=10.0 * mic[i])
        if poses:
            r.update(rlnAngleRot=rng.uniform(-180, 180), rlnAngleTilt=rng.uniform(0, 180),
                     rlnAnglePsi=rng.uniform(-180, 180), rlnRandomSubset=1 + i % 2, rlnClassNumber=1 + i % 2)
            if version == "3.0":
                r.update(rlnOriginX=rng.normal(), rlnOriginY=rng.normal())
            else:
                r.update(rlnOriginXAngst=rng.normal() * APIX, rlnOriginYAngst=rng.normal() * APIX)
        if version == "3.0":
            r.update(rlnVoltage=300.0, rlnSphericalAberration=2.7, rlnAmplitudeContrast=0.1,
                     rlnDetectorPixelSize=APIX * 5, rlnMagnification=50000.0)     # (5 um at 50,000x = 1 A ... x APIX)
        rows.append(r)
    parts = pd.DataFrame(rows)
    d = os.path.join(root, star_dir)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "particles.star")
    if version == "3.0":
        write_star(path, {"": parts})
    else:
        optics = pd.DataFrame(dict(rlnOpticsGroupName=[f"opticsGroup{g + 1}" for g in range(groups)],
                                   rlnOpticsGroup=list(range(1, groups + 1)), rlnVoltage=300.0,
                                   rlnSphericalAberration=2.7, rlnAmplitudeContrast=0.1, rlnImagePixelSize=APIX,
                                   rlnImageSize=BOX, rlnImageDimensionality=2, rlnMicrographPixelSize=MIC_APIX))
        write_star(path, dict(optics=optics, particles=parts))
    if quoted:                                       # values in quotes (RELION 5 writes some so)
        txt = open(path, encoding="utf-8").read()
        for m in range(n_mic):
            txt = txt.replace(f"MotionCorr/job002/Movies/mic{m:03d}.mrc", f'"MotionCorr/job002/Movies/mic{m:03d}.mrc"')
        open(path, "w", encoding="utf-8").write(txt)
    return path, imgs, parts


@pytest.mark.parametrize("version,ext,quoted", [("3.0", ".mrcs", False), ("3.1", ".mrcs", True), ("4", ".mrc", False),
                                                ("5", ".mrcs", True)])
def test_relion(tmp_path, version, ext, quoted):
    root = str(tmp_path / "relion")
    path, imgs, parts = _relion_set(root, version=version, ext=ext, quoted=quoted)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, path, particle_a=40, **quiet))
    s = prj.summary_of(ex)
    assert s["particles"] == len(parts) and s["micrographs"] == 3 and not s["inverted"]     # white already
    src, i = _check_images(prj, ex, imgs)
    assert abs(src.apix - APIX) < 1e-6, src.apix                                  # 3.0: detector pixel / magnification
    np.testing.assert_allclose(src.ctf[:, 0], parts["rlnDefocusU"].to_numpy()[i])
    p = prj.particles(ex)
    mic_apix = MIC_APIX if version != "3.0" else APIX
    np.testing.assert_allclose(p["x_a"].to_numpy(), parts["rlnCoordinateX"].to_numpy()[i] * mic_apix, atol=0.01)
    assert p["mic_path"].str.contains("MotionCorr/job002/Movies/mic00").all()      # relative to the RELION project
    assert not ex.params.get("stand_in_positions")


def test_relion_groups_phase_helical_poses(tmp_path):
    from celeris.scheduler import queue_job, run_job
    path, imgs, parts = _relion_set(str(tmp_path / "relion"), groups=2, phase=True, helical=True, poses=True,
                                    dark=True)
    prj = Project(str(tmp_path / "prj"))
    j = queue_job(prj, "ImportParticles", {}, dict(path=path, particle_a=40), "set")
    run_job(prj, j, log=lambda *a: None)
    s = prj.summary_of(j)
    assert s["inverted"] and s["optics_groups"] == 2 and s["phase_shift"] and s["helical"] and s["poses"]
    ex = prj.job(s["particles_job"])
    src, i = _check_images(prj, ex, imgs, sign=-1.0)
    p = prj.particles(ex)
    np.testing.assert_allclose(p["phase_shift"].to_numpy(), parts["rlnPhaseShift"].to_numpy()[i])
    np.testing.assert_array_equal(p["optics_group"].astype(int), parts["rlnOpticsGroup"].to_numpy()[i])
    np.testing.assert_array_equal(p["filament_id"].astype(int), parts["rlnHelicalTubeID"].to_numpy()[i])
    assert len(ex.params["optics_groups"]) == 2
    t = prj.table(j, "particles").read()
    o = np.argsort(p["uid"].to_numpy())
    row = o[np.searchsorted(p["uid"].to_numpy()[o], t["uid"])]
    np.testing.assert_allclose(t["rot"], parts["rlnAngleRot"].to_numpy()[i[row]], atol=1e-3)
    np.testing.assert_allclose(t["shift_x_a"], -parts["rlnOriginXAngst"].to_numpy()[i[row]], atol=1e-4)
    np.testing.assert_array_equal(t["half"], parts["rlnRandomSubset"].to_numpy()[i[row]] - 1)
    b = job_source(ex.path).blocks                 # the export's star: the input's files, phase shift, groups
    assert "rlnPhaseShift" in b["particles"] and b["particles"]["rlnImageName"].str.replace("\\", "/").str.contains("Extract/job005").all()


def test_relion_image_names_only(tmp_path):
    """A star with image names but no micrographs: each stack file stands in for a micrograph."""
    path, imgs, parts = _relion_set(str(tmp_path / "relion"))
    write_star(path, {"optics": pd.DataFrame(dict(rlnOpticsGroup=[1], rlnImagePixelSize=[APIX], rlnImageSize=[BOX],
                                                  rlnVoltage=[300.0], rlnSphericalAberration=[2.7],
                                                  rlnAmplitudeContrast=[0.1])),
                      "particles": parts[["rlnImageName", "rlnDefocusU", "rlnDefocusV", "rlnDefocusAngle"]]})
    prj = Project(str(tmp_path / "prj"))
    ex = import_particles(prj, path, **quiet)
    assert prj.summary_of(ex)["micrographs"] == 3
    _check_images(prj, ex, imgs)
    from celeris.autoselect import _stand_in
    assert prj.job(ex).params.get("stand_in_positions")          # made-up positions: never judged as detector ones
    t = prj.table(prj.job(ex), "particles").read(["x_a", "y_a"])
    assert _stand_in(t["x_a"].astype(float), t["y_a"].astype(float), t["movie"]).all()   # (older imports: the grid)
    from celeris.jobs_initial import _images_centring     # (no coordinates: nothing says where the images were cut -
    assert prj.job(ex).params["image_offsets"] is False   # InitialModel's shift range is the unknown centring's)
    assert _images_centring(prj, prj.job(ex))[0] == "unknown"


def test_relion_stacks_beside_the_star(tmp_path):
    """An EMPIAR deposition keeps the star and its stacks in one folder while rlnImageName keeps the RELION job path
    (EMPIAR-10330: Extract/job012/x.mrcs, the stack beside the star): no folder above holds that path, so the stacks
    are taken by their base names next to the star."""
    import shutil
    root = str(tmp_path / "relion")
    path, imgs, parts = _relion_set(root, version="3.0")
    dep = tmp_path / "deposited"
    dep.mkdir()
    for m in range(3):
        shutil.copy(os.path.join(root, f"Extract/job005/Movies/mic{m:03d}.mrcs"), dep / f"mic{m:03d}.mrcs")
    shutil.copy(path, dep / "particles.star")
    shutil.rmtree(root)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, str(dep / "particles.star"), particle_a=40, **quiet))
    assert prj.summary_of(ex)["particles"] == len(parts)
    _check_images(prj, ex, imgs)


def test_relion_missing_stack_still_refused(tmp_path):
    """Base names that are not all beside the star: the old message (set project_dir), no guess."""
    import shutil
    root = str(tmp_path / "relion")
    path, imgs, parts = _relion_set(root, version="3.0")
    dep = tmp_path / "deposited"
    dep.mkdir()
    shutil.copy(os.path.join(root, "Extract/job005/Movies/mic000.mrcs"), dep / "mic000.mrcs")
    shutil.copy(path, dep / "particles.star")
    shutil.rmtree(root)
    prj = Project(str(tmp_path / "prj"))
    with pytest.raises(ValueError, match="project folder"):
        import_particles(prj, str(dep / "particles.star"), particle_a=40, **quiet)


def test_relion_malformed_row_left_out(tmp_path):
    """A row with more values than the loop's columns (EMPIAR-10028's star: 1 of 105,247 rows has an extra value) is
    left out with a warning; the rest import."""
    from celeris.star import read_star
    root = str(tmp_path / "relion")
    path, imgs, parts = _relion_set(root, version="3.0")
    lines = open(path, encoding="utf-8").read().splitlines()
    k = next(i for i, ln in enumerate(lines) if "@" in ln)
    lines[k] += " 9"
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    df = next(iter(read_star(path).values()))
    assert len(df) == len(parts) - 1 and df.attrs["malformed_rows"] == 1
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, path, particle_a=40, **quiet))
    s = prj.summary_of(ex)
    assert s["particles"] == len(parts) - 1 and any("more or fewer values" in w for w in s.get("warnings", []))


# --------------------------------------------------------------------------- a growing table
def test_particles_of_a_growing_table(tmp_path):
    """Project.particles while an Extract job appends micrographs (the dashboard's crops / box card during a run):
    every read is consistent (one snapshot), never a length mismatch."""
    path, imgs, parts = _relion_set(str(tmp_path / "relion"), n_mic=2)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, path, **quiet))
    mc = prj.job(ex.params["micrographs"])
    grow = prj.new_job("Extract", dict(ex.params, imported=False), [mc], "growing")
    mids = prj.micrographs(mc)["movie_id"].tolist()
    stop, errors = threading.Event(), []

    def reader():
        q = Project(prj.root)
        while not stop.is_set():
            try:
                df = q.particles(grow, ["uid", "slice"])
                assert df["defocus_u"].notna().all() and df["stack"].notna().all()
            except Exception as e:                     # noqa: BLE001
                import traceback
                errors.append("".join(traceback.format_exception(e)))
                return
    th = threading.Thread(target=reader)
    th.start()
    try:
        for k in range(300):
            m = mids[k % len(mids)] if k < 2 else 10_000 + k        # (more micrographs than exist: rows only)
            if k >= 2:
                with prj._db() as c:
                    c.execute("INSERT INTO movies (id, path, stem, subdir, fingerprint, import_job, added) VALUES "
                              "(?,?,?,?,?,?,?)", (m, f"/x/m{k}.mrc", f"m{k}", "", f"f{k}", 1, 0))
                prj.add_micrograph(mc, m, f"/x/m{k}.mrc", 1.0, (100, 100))
            n = 3 + k % 5
            prj.add_particles(grow, m, np.c_[np.arange(n) * 10.0, np.full(n, 5.0 + k)],
                              np.zeros((n, 8, 8), np.float32), 2.0,
                              columns=dict(defocus_u=np.full(n, 1e4), defocus_v=np.full(n, 1e4),
                                           defocus_angle=np.zeros(n)))
    finally:
        stop.set()
        th.join()
    assert not errors, errors[0]
    assert len(prj.particles(grow)) == sum(3 + k % 5 for k in range(300))


# --------------------------------------------------------------------------- the jobs an import makes
def test_made_jobs_follow_the_import_process(tmp_path):
    """The Import / MotionCtf / Extract jobs an ImportParticles makes are part of its process: running while it lives
    (delete refuses, naming the import), and stopping one stops the import's process (then delete works)."""
    import subprocess
    import time
    from celeris.scheduler import queue_job, run_job, stop
    path, *_ = _relion_set(str(tmp_path / "relion"), n_mic=2)
    prj = Project(str(tmp_path / "prj"))
    j = queue_job(prj, "ImportParticles", {}, dict(path=path), "set")
    run_job(prj, j, log=lambda *a: None)
    s = prj.summary_of(j)
    made = [prj.job(s[k]) for k in ("import_job", "micrographs_job", "particles_job")]
    assert all(m.params["made_by"] == prj.job(j).id for m in made)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],    # stands in for the import's
                            start_new_session=True)                                 # process (any OS)
    try:                                                                    # still running
        for x in [prj.job(j)] + made[1:]:
            prj.update_params(x, run_pid=proc.pid)
            prj.set_status(prj.job(x.id), "running", pid=proc.pid)
        prj.update_params(made[0], run_pid=proc.pid)                        # (the Import job: finished, its own pid)
        for m in made:
            assert prj.is_running(prj.job(m.id))
        with pytest.raises(ValueError, match="is running"):
            prj.delete_job(made[0].id)
        stop(prj, made[2].id, grace=5)                                      # Stop on the Extract job
        proc.wait(10)
        assert prj.job(j).status == "cancelled" and prj.job(made[1].id).status == "cancelled"
        time.sleep(0.2)
        assert not prj.is_running(prj.job(made[0].id))
        prj.delete_job(made[2].id)
    finally:
        proc.kill()


def test_imported_extract_page(tmp_path):
    """An imported Extract job has no Pick job (params picks = 0): its micrograph panel (micview.family / mic_rows, the
    dashboard's /api/project/mics) gave KeyError 'no job 0' -> Internal Server Error on the Extract page."""
    from celeris import micview
    from celeris.jobinputs import family
    path, _, a, _ = _cs_set(str(tmp_path / "cs"))
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, path, particle_a=40, **quiet))
    fam = micview.family(prj, ex)
    assert fam["pick"] is None and fam["extract"].id == ex.id and fam["mc"] is not None
    micview.mic_rows(prj, ex)
    assert family(prj, ex) == ex.id            # the images job itself, not "job 0"


# --------------------------------------------------------------------------- odd boxes
def _plain_stack(path, box, n=12):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(np.random.default_rng(0).normal(size=(n, box, box)).astype(np.float32))
        f.voxel_size = APIX
    return path


def test_odd_box_refused(tmp_path):
    """An odd particle box is refused (3D needs an even one): when the job is made from the MRC header or a star's
    optics table (jobs.new_job: every front end), else when the run reads the input; an even box imports."""
    from celeris.importparticles import ImportParticlesSettings, import_job, input_box
    from celeris.jobs import new_job
    prj = Project(str(tmp_path / "prj"))
    odd = _plain_stack(str(tmp_path / "in" / "odd.mrcs"), 33)
    assert input_box(odd) == 33
    with pytest.raises(ValueError, match=r"33 x 33 px - an odd box.*even box.*--new_box 32"):
        new_job(prj, "ImportParticles", {}, dict(path=odd), "odd")
    with pytest.raises(ValueError, match="odd box"):
        import_job(prj, ImportParticlesSettings(path=odd))
    assert not len(prj.jobs("ImportParticles"))
    with pytest.raises(ValueError, match="odd box"):                       # the run (any input the make could not read)
        import_particles(prj, odd, **quiet)
    star = str(tmp_path / "in" / "odd.star")                               # a star: its optics table's rlnImageSize
    optics = pd.DataFrame(dict(rlnOpticsGroup=[1], rlnImagePixelSize=[APIX], rlnImageSize=[33], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1], rlnImageDimensionality=[2]))
    write_star(star, dict(optics=optics, particles=pd.DataFrame(dict(rlnImageName=["000001@odd.mrcs"],
                                                                      rlnOpticsGroup=[1]))))
    assert input_box(star) == 33
    with pytest.raises(ValueError, match="odd box"):
        new_job(prj, "ImportParticles", {}, dict(path=star), "odd star")
    even = _plain_stack(str(tmp_path / "in" / "even.mrcs"), 32)
    assert input_box(even) == 32
    ex = prj.job(import_particles(prj, even, invert="no", **quiet))        # noise only: no contrast to decide
    assert ex.status == "finished" and ex.params["box"] == 32
    j = new_job(prj, "ImportParticles", {}, dict(path=even), "even")
    assert prj.job(j).type == "ImportParticles"


def test_relion_star_coordinates_pixel_assumed_warns_and_setting_fixes_it(tmp_path):
    """A star with only rlnMicrographOriginalPixelSize (relion_preprocess's) and no micrograph on disk: the coordinates'
    pixel size is assumed to be the movies' (half size for super-resolution binned 2) - the import says so in its
    warnings; micrograph_apix gives the micrographs' pixel size and the positions come out right, without a warning."""
    from celeris.star import read_star
    from test_import_particles import _relion_set
    d = str(tmp_path / "relion")
    star = _relion_set(d)
    b = read_star(star)
    b["optics"] = b["optics"].drop(columns=["rlnMicrographPixelSize"]).assign(rlnMicrographOriginalPixelSize=0.5)
    write_star(star, b)
    p0 = Project(str(tmp_path / "prj0"))
    ex = p0.job(import_particles(p0, star, particle_a=60, particle_apix=4.0, log=lambda *a: None))
    assert np.allclose(p0.particles(ex)["x_a"].min(), 50.0)
    w = " ".join(p0.summary_of(ex).get("warnings") or [])
    assert "rlnMicrographPixelSize" in w and "micrograph_apix" in w, w
    p1 = Project(str(tmp_path / "prj1"))
    ex = p1.job(import_particles(p1, star, particle_a=60, particle_apix=4.0, micrograph_apix=1.0, log=lambda *a: None))
    assert np.allclose(p1.particles(ex)["x_a"].min(), 100.0)
    assert not any("micrograph_apix" in x for x in p1.summary_of(ex).get("warnings") or [])


def test_star_rows_that_begin_like_headers(tmp_path):
    """A row of a loop whose first value begins with data_ or loop_ (a micrograph in the folder data_2026/) is a row:
    read as a block header it ended the table and every row of it was lost."""
    from celeris.star import read_star
    p = tmp_path / "micrographs.star"
    p.write_text("\n# version 30001\n\ndata_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnImagePixelSize #2\n1 1.0\n\n"
                 "data_micrographs\n\nloop_\n_rlnMicrographName #1\n_rlnDefocusU #2\n"
                 "data_2026/mic_001.mrc 10000.0\nloop_back/mic_002.mrc 12000.0\ndata_2026/mic_003.mrc 13000.0\n"
                 "\ndata_general\n\n_rlnFinalResolution 3.2\n", encoding="utf-8")
    b = read_star(str(p))
    assert list(b) == ["optics", "micrographs", "general"]
    assert list(b["micrographs"]["rlnMicrographName"]) == ["data_2026/mic_001.mrc", "loop_back/mic_002.mrc",
                                                           "data_2026/mic_003.mrc"]
    assert list(b["micrographs"]["rlnDefocusU"]) == [10000.0, 12000.0, 13000.0]
    assert float(b["general"]["rlnFinalResolution"][0]) == 3.2
    # headers written without a blank line before them still end the table
    q = tmp_path / "tight.star"
    q.write_text("data_a\nloop_\n_x #1\n_y #2\n1 2\ndata_b\nloop_\n_x #1\n_y #2\n3 4\n", encoding="utf-8")
    b = read_star(str(q))
    assert list(b) == ["a", "b"] and list(b["b"]["x"]) == [3]


def test_relion_one_group_of_several_keeps_its_own_optics(tmp_path):
    """All particles in group 2 of a three-group optics table (a subset by optics group), relion_optics keep: the
    export names group 2's beam tilt for them (they went out as group 1, with group 1's)."""
    from celeris.star import read_star
    path, imgs, parts = _relion_set(str(tmp_path / "relion"), groups=3)
    b = read_star(path)
    b["optics"]["rlnBeamTiltX"] = [0.1, 0.5, 0.9]
    b["optics"]["rlnBeamTiltY"] = [0.0, 0.0, 0.0]
    b["particles"]["rlnOpticsGroup"] = 2
    write_star(path, b)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, path, particle_a=40, relion_optics="keep", **quiet))
    bl = job_source(ex.path).blocks
    g = sorted(set(bl["particles"]["rlnOpticsGroup"].astype(int)))
    op = bl["optics"]
    assert len(g) == 1
    row = op[op["rlnOpticsGroup"].astype(int) == g[0]]
    assert len(row) == 1 and float(row["rlnBeamTiltX"].iloc[0]) == pytest.approx(0.5)
    assert str(row["rlnOpticsGroupName"].iloc[0]) == "opticsGroup2"


def test_relion_premultiplied_in_any_group_refused(tmp_path):
    """rlnCtfDataAreCtfPremultiplied is per optics group: a second group of CTF-premultiplied images was read as plain
    images (only the first row was looked at)."""
    from celeris.sources import RelionSource, SourceError
    from celeris.star import read_star
    path, imgs, parts = _relion_set(str(tmp_path / "relion"), groups=2)
    b = read_star(path)
    b["optics"]["rlnCtfDataAreCtfPremultiplied"] = [0, 1]
    write_star(path, b)
    with pytest.raises(SourceError, match="premultiplied"):
        RelionSource(path)
    b["particles"] = b["particles"][b["particles"]["rlnOpticsGroup"].astype(int) == 1]   # group 2 not used: fine
    write_star(path, b)
    assert RelionSource(path).N == len(b["particles"])


def test_relion_phase_flipped_refused_unless_read_without_ctf(tmp_path):
    """Images marked rlnCtfDataArePhaseFlipped 1 were read in place with the signed CTF (only ImportParticles warned):
    every other Thon ring of the model had the wrong sign. The reader refuses them unless the CTF is not used (CLI
    --no-ctf, ImportParticles ctf none), in the particle table or in an optics group the rows use."""
    from celeris.sources import RelionSource, SourceError
    from celeris.star import read_star
    path, imgs, parts = _relion_set(str(tmp_path / "relion"), groups=2)
    b = read_star(path)
    b["optics"]["rlnCtfDataArePhaseFlipped"] = [0, 1]
    write_star(path, b)
    with pytest.raises(SourceError, match="phase-flipped.*--no-ctf"):
        RelionSource(path)
    assert RelionSource(path, no_ctf=True).optics.no_ctf
    prj = Project(str(tmp_path / "prj"))
    with pytest.raises(ValueError, match="phase-flipped"):
        import_particles(prj, path, particle_a=40, **quiet)
    assert not len(prj.jobs())
    ex = prj.job(import_particles(prj, path, particle_a=40, ctf="none", **quiet))
    _check_images(prj, ex, imgs)
    b["particles"] = b["particles"][b["particles"]["rlnOpticsGroup"].astype(int) == 1]   # group 2 not used: read
    write_star(path, b)
    assert not RelionSource(path).optics.no_ctf
    b["particles"]["rlnCtfDataArePhaseFlipped"] = 1                                      # flag in the particle table
    write_star(path, b)
    with pytest.raises(SourceError, match="phase-flipped"):
        RelionSource(path)


def test_relion_micrograph_pixel_size_per_optics_group(tmp_path):
    """rlnMicrographPixelSize differs between optics groups (two sessions at different magnifications, particles
    rescaled to one sampling): each particle's position in A takes its own group's (the first group's was used for
    every particle)."""
    from celeris.sources import RelionSource
    from celeris.star import read_star
    path, imgs, parts = _relion_set(str(tmp_path / "relion"), groups=2)
    b = read_star(path)
    b["optics"]["rlnMicrographPixelSize"] = [1.0, 2.0]
    write_star(path, b)
    want = parts["rlnCoordinateX"].to_numpy() * np.where(parts["rlnOpticsGroup"].to_numpy() == 2, 2.0, 1.0)
    src = RelionSource(path)
    np.testing.assert_allclose(src.pick_positions()[1][:, 0], want)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, path, particle_a=40, **quiet))
    _, i = _check_images(prj, ex, imgs)
    np.testing.assert_allclose(prj.particles(ex)["x_a"].to_numpy(), want[i], atol=0.01)


def test_cryosparc_mixed_sampling_refused(tmp_path):
    """Every particle took the first row's blob/psize_A and box: a set joined from two extractions at different pixel
    sizes was read at one."""
    from celeris.sources import CryosparcSource, SourceError
    path, imgs, a, ctf = _cs_set(str(tmp_path / "cs"))
    a["blob/psize_A"][len(a) // 2:] = 2 * APIX
    with open(path, "wb") as f:
        np.save(f, a)
    with pytest.raises(SourceError, match="pixel size"):
        CryosparcSource(path)


def test_cryosparc_subset_keeps_its_exposure_groups(tmp_path):
    """optics_group numbered the exposure ids of the rows left after a subset: rows of only the second exposure group
    became group 1 and took the first group's optics row."""
    from celeris.sources import CryosparcSource
    path, imgs, a, ctf = _cs_set(str(tmp_path / "cs"))
    src = CryosparcSource(path)
    g0 = src.optics_group.copy()
    keep = np.flatnonzero(ctf["ctf/exp_group_id"] == 2)
    src.subset(keep)
    np.testing.assert_array_equal(src.optics_group, g0[keep])
    op = src.blocks["optics"]
    assert set(src.parts["rlnOpticsGroup"].astype(int)) <= set(op["rlnOpticsGroup"].astype(int))
    assert (g0[keep] == 2).all()


def test_cryosparc_one_class_with_unassigned_rows_keeps_them_unassigned(tmp_path):
    """Classes were kept only when alignments3D/class held several values before the unassigned rows (posterior 0,
    as export.cryosparc_class writes them) were decoded: one class plus unassigned rows - a Class3D subset exported
    and imported again - lost which rows had no class. A single class with every row assigned (a refinement) still
    gives no cls."""
    import numpy.lib.recfunctions as rf
    from celeris.sources import CryosparcSource
    path, imgs, a, ctf = _cs_set(str(tmp_path / "cs"), poses=True)
    a["alignments3D/class"] = 0
    post = np.ones(len(a), np.float32)
    post[::3] = 0
    b = rf.append_fields(a, "alignments3D/class_posterior", post, usemask=False)
    with open(path, "wb") as f:
        np.save(f, b)
    p = CryosparcSource(path).poses()
    assert "cls" in p and (p["cls"][::3] == -1).all() and (np.delete(p["cls"], np.s_[::3]) == 0).all()
    b["alignments3D/class_posterior"] = 1
    with open(path, "wb") as f:
        np.save(f, b)
    assert "cls" not in CryosparcSource(path).poses()
    b["alignments3D/class"] = np.arange(len(b)) % 2              # several raw classes, every posterior 0: unassigned
    b["alignments3D/class_posterior"] = 0                        # (main gave cls -1 for every row)
    with open(path, "wb") as f:
        np.save(f, b)
    p = CryosparcSource(path).poses()
    assert "cls" in p and (p["cls"] == -1).all()


def test_relion_premultiplied_check_reads_the_groups_the_rows_use(tmp_path):
    """Rows without rlnOpticsGroup are read as group 1, but the premultiplication check counted every optics group as
    used (a premultiplied group 2 refused the import), and a group without the flag (empty / NaN) raised at the
    integer conversion even when the rows name only group 1."""
    from celeris.sources import RelionSource, SourceError
    from celeris.star import read_star
    path, imgs, parts = _relion_set(str(tmp_path / "relion"), groups=2)
    b = read_star(path)
    b["optics"]["rlnCtfDataAreCtfPremultiplied"] = [0, 1]
    b["particles"] = b["particles"].drop(columns=["rlnOpticsGroup"])
    write_star(path, b)
    assert RelionSource(path).N == len(b["particles"])           # group 1: not premultiplied
    b["optics"]["rlnCtfDataAreCtfPremultiplied"] = pd.Series([0.0, np.nan], dtype=object)
    b["particles"]["rlnOpticsGroup"] = 1
    write_star(path, b)
    assert RelionSource(path).N == len(b["particles"])
    b["optics"]["rlnCtfDataAreCtfPremultiplied"] = [1, 0]                              # the used group is: refused
    write_star(path, b)
    with pytest.raises(SourceError, match="premultiplied"):
        RelionSource(path)
    for bad in ("yes", np.nan):                          # a used group's flag that is no number: refused, never 0
        b["optics"]["rlnCtfDataAreCtfPremultiplied"] = pd.Series([bad, 0], dtype=object)
        write_star(path, b)
        with pytest.raises(SourceError, match="rlnCtfDataAreCtfPremultiplied"):
            RelionSource(path)


def test_binning_never_makes_the_box_larger(tmp_path):
    """particle_apix on a 12 px box: the 16 px floor wrote the particles at 16 px (0.75 A/px from 1 A/px) - a finer
    pixel than the input's, not the coarser one asked for."""
    prj = Project(str(tmp_path / "prj"))
    small = _plain_stack(str(tmp_path / "in" / "small.mrcs"), 12)
    with pytest.raises(ValueError, match="smallest box"):
        import_particles(prj, small, invert="no", particle_apix=2 * APIX, **quiet)
    assert not len(prj.jobs())
    ex = prj.job(import_particles(prj, _plain_stack(str(tmp_path / "in" / "even.mrcs"), 32), invert="no",
                                  particle_apix=2 * APIX, **quiet))
    assert ex.params["box"] == 16 and np.isclose(ex.params["out_apix"], 2 * APIX)


def test_relion_downsampled_particles_take_the_micrograph_header_pixel(tmp_path):
    """A star with no micrograph pixel size at all (RELION 3.0) and particles downsampled at extraction: the fallback
    is the image pixel, and the micrograph's header (finer, 0.83 against 1.66 A) was discarded as "not a whole
    binning" without the warning - every pick position twice too large."""
    from celeris.sources import RelionSource, _binned_mic_apix
    os.makedirs(tmp_path / "Mics")
    with mrcfile.new(str(tmp_path / "Mics" / "m1.mrc")) as m:
        m.set_data(np.zeros((40, 60), np.float32))
        m.voxel_size = 0.83
    with mrcfile.new(str(tmp_path / "b.mrcs")) as m:
        m.set_data(np.random.default_rng(0).normal(size=(2, 16, 16)).astype(np.float32))
        m.voxel_size = 1.66
    parts = pd.DataFrame(dict(rlnImageName=["000001@b.mrcs", "000002@b.mrcs"], rlnMicrographName=["Mics/m1.mrc"] * 2,
                              rlnCoordinateX=[30.0, 50.0], rlnCoordinateY=[20.0, 35.0], rlnDefocusU=[15000.0] * 2,
                              rlnDefocusV=[15000.0] * 2, rlnDefocusAngle=[0.0] * 2, rlnVoltage=[300.0] * 2,
                              rlnSphericalAberration=[2.7] * 2, rlnAmplitudeContrast=[0.1] * 2,
                              rlnDetectorPixelSize=[5.0] * 2, rlnMagnification=[5.0e4 / 1.66] * 2))
    write_star(str(tmp_path / "bin.star"), {"": parts})
    s = RelionSource(str(tmp_path / "bin.star"))
    assert s.apix == pytest.approx(1.66, rel=1e-4) and not s.mic_apix_assumed
    assert np.allclose(s.pick_positions()[1], np.array([[30.0, 20.0], [50.0, 35.0]]) * 0.83, atol=1e-3)
    # the movies' pixel given: a header that is not a whole binning of it is not taken, and the caller warns
    assert _binned_mic_apix(1.0, ["Mics/m1.mrc"], str(tmp_path)) == (1.0, False)
    assert _binned_mic_apix(0.415, ["Mics/m1.mrc"], str(tmp_path)) == (pytest.approx(0.83), True)
    assert _binned_mic_apix(1.66, ["Mics/none.mrc"], str(tmp_path), image_pixel=True) == (1.66, False)


def test_relion_2d_alignments_are_not_3d_poses_and_an_empty_table_is_refused(tmp_path):
    """A star from a 2D classification has rlnAngleRot = rlnAngleTilt = 0 beside the in-plane psi and the 2D class:
    it was imported as 3D poses (every view along z) and 3D classes. An empty particle table raised KeyError: 1."""
    from celeris.sources import RelionSource, SourceError
    with mrcfile.new(str(tmp_path / "b.mrcs")) as m:
        m.set_data(np.random.default_rng(0).normal(size=(3, 16, 16)).astype(np.float32))
        m.voxel_size = 1.5
    optics = pd.DataFrame(dict(rlnOpticsGroup=[1], rlnImagePixelSize=[1.5], rlnImageSize=[16], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1]))
    parts = pd.DataFrame(dict(rlnImageName=[f"{i + 1:06d}@b.mrcs" for i in range(3)], rlnOpticsGroup=[1] * 3,
                              rlnDefocusU=[15000.0] * 3, rlnDefocusV=[15000.0] * 3, rlnDefocusAngle=[0.0] * 3,
                              rlnAngleRot=[0.0] * 3, rlnAngleTilt=[0.0] * 3, rlnAnglePsi=[45.0, -30.0, -30.0],
                              rlnOriginXAngst=[1.0, 2.0, 3.0], rlnOriginYAngst=[0.0] * 3, rlnClassNumber=[1, 3, 0]))
    f = str(tmp_path / "c2d.star")
    write_star(f, dict(optics=optics, particles=parts))
    assert RelionSource(f).poses() is None
    for cls in ([1] * 3, None):                          # zero angles of a refinement (one class, or none): 3D poses
        q = parts.assign(rlnClassNumber=cls) if cls else parts.drop(columns="rlnClassNumber")
        write_star(f, dict(optics=optics, particles=q))
        assert RelionSource(f).poses()["shift_x_a"].tolist() == [-1.0, -2.0, -3.0]
    parts.loc[1, "rlnAngleTilt"] = 37.0
    write_star(f, dict(optics=optics, particles=parts))
    p = RelionSource(f).poses()
    assert p["tilt"].tolist() == [0.0, 37.0, 0.0] and p["cls"].tolist() == [0, 2, -1]
    assert p["shift_x_a"].tolist() == [-1.0, -2.0, -3.0]
    write_star(f, dict(optics=optics, particles=parts.iloc[:0]))
    with pytest.raises(SourceError, match="no particles"):
        RelionSource(f)


def test_star_nan_among_numbers_and_names_made_of_digits(tmp_path):
    """One "nan" (as write_star writes a NaN) left the whole column as strings; names made of digits became ints
    ("007" read back as 7)."""
    from celeris.star import read_star
    f = str(tmp_path / "t.star")
    write_star(f, {"particles": pd.DataFrame(dict(rlnImageName=["000001@a.mrcs", "000002@a.mrcs"],
                                                  rlnMicrographName=["0001", "0002"], rlnTomoName=["007", "008"],
                                                  rlnAutopickFigureOfMerit=[np.nan, 2.5], rlnDefocusU=[10000.5, 2.0],
                                                  rlnClassNumber=[1, 2], rlnGroupLabel=["a", "nan"]))})
    t = read_star(f)["particles"]
    assert t["rlnAutopickFigureOfMerit"].dtype == np.float64 and np.isnan(t["rlnAutopickFigureOfMerit"][0])
    assert float(t["rlnAutopickFigureOfMerit"][1]) == 2.5 and t["rlnClassNumber"].tolist() == [1, 2]
    assert t["rlnMicrographName"].tolist() == ["0001", "0002"] and t["rlnTomoName"].tolist() == ["007", "008"]
    assert t["rlnGroupLabel"].tolist() == ["a", "nan"] and t["rlnDefocusU"].tolist() == [10000.5, 2.0]


# --------------------------------------------------------------------------- read_star: typed in chunks
def _read_star_whole(path):
    """read_star as it was before a loop's rows were typed in chunks (every row a list of strings, then one table of
    strings, then the columns of numbers converted): the oracle of the tests below."""
    from celeris.star import _fields, _numeric
    blocks = {}
    name, cols, rows, pairs, in_loop = None, [], [], {}, False

    def flush():
        if name is None:
            return
        if cols:
            good = [r for r in rows if len(r) == len(cols)]
            df = _numeric(pd.DataFrame(good, columns=cols))
            if len(good) < len(rows):
                df.attrs["malformed_rows"] = len(rows) - len(good)
            if pairs:
                df.attrs["pairs"] = dict(pairs)
            blocks[name] = df
        elif pairs:
            df = _numeric(pd.DataFrame([pairs]))
            df.attrs["star"] = "pairs"
            blocks[name] = df

    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            head = line.startswith(("data_", "loop_")) and not (
                in_loop and len(cols) >= 2 and len(_fields(line)) == len(cols))
            if head and line.startswith("data_"):
                flush()
                name, cols, rows, pairs, in_loop = line[5:], [], [], {}, False
            elif head:
                in_loop, cols, rows = True, [], []
            elif line.startswith("_"):
                f = _fields(line)
                if in_loop and not rows:
                    cols.append(f[0][1:])
                else:
                    in_loop = False
                    pairs[f[0][1:]] = f[1] if len(f) > 1 else ""
            elif in_loop:
                rows.append(_fields(line))
    flush()
    return blocks


def _same_blocks(a, b):
    assert list(a) == list(b)
    for k in a:
        assert list(a[k].columns) == list(b[k].columns) and dict(a[k].attrs) == dict(b[k].attrs), k
        assert [str(t) for t in a[k].dtypes] == [str(t) for t in b[k].dtypes], (k, a[k].dtypes, b[k].dtypes)
        pd.testing.assert_frame_equal(a[k], b[k], check_exact=True)
        for c in a[k].columns:
            if a[k][c].dtype == np.float64:           # (-0.0 and 0.0 compare equal)
                assert np.array_equal(np.signbit(a[k][c].to_numpy()), np.signbit(b[k][c].to_numpy())), (k, c)
            elif a[k][c].dtype == object:
                assert [type(v) for v in a[k][c]] == [type(v) for v in b[k][c]], (k, c)


def _star_of_everything(path, n=300, optics=True):
    """A star with every kind of column and line the reader knows, n rows in its particle table."""
    rng = np.random.default_rng(3)
    cols = ["rlnImageName", "rlnMicrographName", "rlnTomoName", "rlnCoordinateX", "rlnClassNumber", "rlnDefocusU",
            "rlnAutopickFigureOfMerit", "rlnLateWord", "rlnLateDecimal", "rlnBigThenDecimal", "rlnUid",
            "rlnPastInt64", "rlnMinusZero", "rlnCtfImage", "rlnAllNan", "rlnInf", "rlnSci"]
    out = ["", "# version 30001", "# a comment", "", "data_general", "", "_rlnFinalResolution 3.25",
           '_rlnMaskName "my masks/mask one.mrc"', "_rlnParticleNumber 1200", ""]
    if optics:
        out += ["data_optics", "", "loop_", "_rlnOpticsGroupName #1", "_rlnOpticsGroup #2", "_rlnImagePixelSize #3",
                "_rlnMtfFileName #4", "opticsGroup1 1 1.06 'mtf files/k3 300kV.star'", "007 2 0.83 \"\"", ""]
    out += ["data_empty", "", "loop_", "_rlnA #1", "_rlnB #2", "", "data_particles", "", "loop_"]
    out += [f"_{c} #{i + 1}" for i, c in enumerate(cols)]
    for i in range(n):
        row = [f"{i % 9 + 1:06d}@Extract/job 5/m{i // 9}.mrcs" if i % 4 else f"{i % 9 + 1:06d}@data_2026/m{i // 9}.mrcs",
               f"Mics/m{i // 9:03d}.mrc", f"{i // 50:03d}", f"{rng.uniform(0, 4000):.6f}", str(i % 5),
               f"{rng.uniform(5000, 30000):.6f}", "nan" if i % 37 == 5 else f"{rng.normal():.6f}",
               "None" if i == n - 20 else str(i), f"{i}.5" if i > n - 30 else str(i),
               f"{0.25 + i}" if i > n - 40 else str(2 ** 53 + 1 + 2 * i), str(2 ** 63 + i if i % 2 else i),
               str(2 ** 64 + i) if i == n - 10 else str(i), "-0" if i == 3 else "0.5" if i > n - 15 else "0",
               f"ctf/m{i // 9}.ctf:mrc", "nan", "inf" if i % 3 else "-inf", f"{rng.normal():.5e}"]
        row = [f'"{v}"' if " " in v else v for v in row]
        out.append("  ".join(row))
        if i % 97 == 11:
            out.append("# a comment inside the table")
            out.append("1@x.mrcs too few values")
        if i == n // 2:
            out.append("")
            out.append(out[-3] + " 9")
    open(path, "w", encoding="utf-8").write("\n".join(out) + "\n \n")


@pytest.mark.parametrize("chunk", [7, 64, 20000])
def test_read_star_in_chunks_as_whole(tmp_path, monkeypatch, chunk):
    """A loop typed chunk by chunk gives the table typed whole: values and dtypes of numbers, whole numbers, nan
    among numbers, names made of digits, quoted values with spaces, comments, rows left out, an empty loop, a block of
    pairs, a RELION 3.0 file without an optics block; also the columns that change kind after the first chunk."""
    from celeris import star
    monkeypatch.setattr(star, "_CHUNK", chunk)
    for optics in (True, False):
        path = str(tmp_path / f"all{optics}.star")
        _star_of_everything(path, optics=optics)
        new, old = star.read_star(path), _read_star_whole(path)
        _same_blocks(new, old)
        p = new["particles"]
        assert len(p) == 300 and p.attrs["malformed_rows"] == 4 and len(new["empty"]) == 0
        assert p["rlnImageName"][1] == "000002@Extract/job 5/m0.mrcs" and p["rlnTomoName"][0] == "000"
        assert p["rlnDefocusU"].dtype == np.float64 and p["rlnClassNumber"].dtype == np.int64
        assert p["rlnAutopickFigureOfMerit"].dtype == np.float64 and int(p["rlnAutopickFigureOfMerit"].isna().sum()) == 8
        assert pd.api.types.is_string_dtype(p["rlnLateWord"]) and p["rlnLateWord"][0] == "0" \
            and p["rlnLateWord"][280] == "None"                          # (text: object, or pandas 3's str)
        assert new["general"].attrs["star"] == "pairs" and new["general"]["rlnMaskName"][0] == "my masks/mask one.mrc"
    path, imgs, parts = _relion_set(str(tmp_path / "relion"), version="3.0", quoted=True)
    _same_blocks(star.read_star(path), _read_star_whole(path))


def test_read_star_memory(tmp_path):
    """read_star of a table of 100,000 rows x 20 columns of numbers holds less than 2x the file's size at its peak
    (the rows as lists of strings and then a table of strings held 8x)."""
    import tracemalloc
    from celeris import star
    path = str(tmp_path / "big.star")
    rng = np.random.default_rng(0)
    v = rng.normal(size=(100000, 18)) * 1000
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\ndata_particles\n\nloop_\n_rlnImageName #1\n_rlnMicrographName #2\n")
        fh.write("".join(f"_rlnValue{i} #{i + 3}\n" for i in range(18)))
        for i in range(len(v)):
            fh.write(f"{i % 500 + 1:06d}@Extract/job012/mic_{i // 500:05d}.mrcs Mics/mic_{i // 500:05d}.mrc "
                     + " ".join("%.6f" % x for x in v[i]) + "\n")
    size = os.path.getsize(path)
    tracemalloc.start()
    try:
        df = star.read_star(path)["particles"]
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert df.shape == (100000, 20) and np.allclose(df["rlnValue17"], v[:, 17], atol=1e-6)
    assert peak < 2.0 * size, f"peak {peak / 1e6:.0f} MB reading a file of {size / 1e6:.0f} MB"


def test_write_star_nullable_column_with_a_missing_value(tmp_path):
    """A pandas nullable column holding <NA> (Int64, boolean) is written as a missing value of an object / float
    column is ("nan" among numbers, "None" among words), never as an empty field: every row reads back."""
    from celeris.star import read_star
    path = str(tmp_path / "na.star")
    df = pd.DataFrame(dict(rlnClassNumber=pd.array([1, None, 3], dtype="Int64"),
                           rlnFlag=pd.array([True, None, False], dtype="boolean"),
                           rlnWhole=pd.array([4, 5, 6], dtype="Int64"), rlnLast=[7, 8, 9]))
    write_star(path, {"particles": df})
    got = read_star(path)["particles"]
    assert len(got) == 3 and "malformed_rows" not in got.attrs
    assert got["rlnClassNumber"].dtype == np.float64
    assert np.array_equal(got["rlnClassNumber"].to_numpy(), [1.0, np.nan, 3.0], equal_nan=True)
    assert got["rlnFlag"].tolist() == ["True", "None", "False"]
    assert got["rlnWhole"].tolist() == [4, 5, 6] and got["rlnLast"].tolist() == [7, 8, 9]
    obj = pd.DataFrame(dict(rlnClassNumber=pd.Series([1, None, 3], dtype=object), rlnLast=[7, 8, 9]))
    write_star(path, {"particles": obj})                    # (the object column's rule, the same text)
    pd.testing.assert_frame_equal(read_star(path)["particles"], got[["rlnClassNumber", "rlnLast"]])


def test_cli_relion_output_has_no_stale_pixel_origins(tmp_path):
    """The CLI / Session particle star of a RELION 3.0 input (rlnOriginX / Y in pixels, no optics table) carries the
    new shifts as rlnOriginXAngst / YAngst = -t in A and psi = -psi (the convention at the top of cli.py), and no
    longer the input's own rlnOriginX / Y beside them."""
    from types import SimpleNamespace
    from celeris import cli
    from celeris.star import read_star
    parts = pd.DataFrame(dict(rlnImageName=[f"{i + 1:06d}@Extract/m.mrcs" for i in range(3)],
                              rlnOriginX=[1.5, -2.0, 0.25], rlnOriginY=[0.5, 3.0, -1.25], rlnOriginZ=[0.0, 0.0, 0.0],
                              rlnAnglePsi=[10.0, 20.0, 30.0], rlnDetectorPixelSize=5.0, rlnMagnification=50000.0))
    src = SimpleNamespace(parts=parts, blocks={}, file_list=[])
    t = np.array([[3.2, -1.1], [0.5, 4.0]])                   # the engine's shifts t (A) of particles 2 and 0
    st = dict(idx=np.array([2, 0]), cls=np.array([1, 0]), psi=np.array([30.0, -170.0]), offsets=t,
              maxprob=np.array([0.9, 0.8]), nsig=np.array([1, 2]), loglik=np.array([-5.0, -6.0]))
    cli.write_relion_particles(str(tmp_path), None, src, st)
    out = read_star(str(tmp_path / "particles.star"))["particles"]
    assert not {"rlnOriginX", "rlnOriginY", "rlnOriginZ"} & set(out.columns)
    # with the pixel size known the 3.0 columns are written again from the new shifts (a 3.0 reader knows no Angst
    # columns): -t / pixel size
    cli.write_relion_particles(str(tmp_path), None, SimpleNamespace(parts=parts, blocks={}, file_list=[], apix=2.0), st,
                               name="p30")
    o30 = read_star(str(tmp_path / "p30.star"))["particles"]
    assert np.allclose(o30["rlnOriginX"], [-1.6, -0.25]) and np.allclose(o30["rlnOriginY"], [0.55, -2.0])
    assert np.allclose(o30["rlnOriginXAngst"], [-3.2, -0.5]) and "rlnOriginZ" not in o30
    assert out["rlnImageName"].tolist() == ["000003@Extract/m.mrcs", "000001@Extract/m.mrcs"]
    assert np.allclose(out["rlnOriginXAngst"], [-3.2, -0.5]) and np.allclose(out["rlnOriginYAngst"], [1.1, -4.0])
    assert np.allclose(out["rlnAnglePsi"], [-30.0, 170.0]) and out["rlnClassNumber"].tolist() == [2, 1]
    assert "rlnOriginX" in src.parts                          # (the source's own table is not changed)


def test_star_whole_numbers_at_the_edges_of_int64(tmp_path, monkeypatch):
    """A nullable integer column with a gap was written through float (an id past 2^53 came out as its neighbour);
    the chunked reader's "past 2^53" test took abs() of the int64 minimum, which overflows, and typed the column in
    chunks where the whole-column rule applies."""
    from celeris import star
    path = str(tmp_path / "big.star")
    write_star(path, {"particles": pd.DataFrame(dict(rlnId=pd.array([9007199254740993, None, 3], dtype="Int64"),
                                                     rlnLast=[7, 8, 9]))})
    assert "9007199254740993 " in open(path).read() and len(star.read_star(path)["particles"]) == 3
    monkeypatch.setattr(star, "_CHUNK", 4)
    with open(path, "w") as f:
        f.write("data_particles\n\nloop_\n_rlnA #1\n_rlnB #2\n" + "".join(
            f"{v} {i}\n" for i, v in enumerate(["-9223372036854775808", "0", "0", "0", "0.5", "1", "2", "3", "4"])))
    got = star.read_star(path)["particles"]["rlnA"]
    want = pd.to_numeric(pd.Series(["-9223372036854775808", "0", "0", "0", "0.5", "1", "2", "3", "4"]))
    assert got.dtype == want.dtype and got.tolist() == want.tolist()


def test_relion_missing_values_and_headers_without_a_pixel_size(tmp_path):
    """A row without rlnRandomSubset (nan) was cast to a half set; a micrograph header without a pixel size ended the
    search for one that has it; a file with no table raised StopIteration."""
    from celeris.sources import RelionSource, SourceError, _binned_mic_apix
    os.makedirs(tmp_path / "Mics")
    for n, px in (("m0.mrc", 0.0), ("m1.mrc", 0.83)):
        with mrcfile.new(str(tmp_path / "Mics" / n)) as m:
            m.set_data(np.zeros((8, 8), np.float32))
            m.voxel_size = px
    assert _binned_mic_apix(1.66, ["Mics/m0.mrc", "Mics/m1.mrc"], str(tmp_path), image_pixel=True) == (
        pytest.approx(0.83), True)
    with mrcfile.new(str(tmp_path / "b.mrcs")) as m:
        m.set_data(np.random.default_rng(0).normal(size=(3, 16, 16)).astype(np.float32))
        m.voxel_size = 1.5
    optics = pd.DataFrame(dict(rlnOpticsGroup=[1], rlnImagePixelSize=[1.5], rlnImageSize=[16], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1]))
    parts = pd.DataFrame(dict(rlnImageName=[f"{i + 1:06d}@b.mrcs" for i in range(3)], rlnOpticsGroup=[1] * 3,
                              rlnDefocusU=[15000.0] * 3, rlnDefocusV=[15000.0] * 3, rlnDefocusAngle=[0.0] * 3,
                              rlnAngleRot=[10.0, 20.0, 30.0], rlnAngleTilt=[40.0, 50.0, 60.0], rlnAnglePsi=[0.0] * 3,
                              rlnRandomSubset=[1.0, 2.0, np.nan], rlnClassNumber=[1.0, 3.0, np.nan]))
    f = str(tmp_path / "p.star")
    write_star(f, dict(optics=optics, particles=parts))
    p = RelionSource(f).poses()
    assert "half" not in p and p["cls"].tolist() == [0, 2, -1]
    with open(f, "w") as fh:
        fh.write("# nothing\n")
    with pytest.raises(SourceError, match="no particles"):
        RelionSource(f)


def _star_text(first="data_particles"):
    return (f"{first}\n\nloop_\n_rlnImageName #1\n_rlnMicrographName #2\n_rlnDefocusU #3\n"
            "000001@a.mrcs mics/m1.mrc 15000.0\n000002@a.mrcs mics/m2.mrc 16000.0\n")


def test_star_with_a_byte_order_mark_or_latin1_bytes_is_read(tmp_path):
    """A STAR file saved by an editor that writes a UTF-8 byte-order mark read as holding no table (its first line was
    not "data_..."), and one byte outside UTF-8 (an accented letter in a comment or path of an older system) was a
    UnicodeDecodeError: both give the table."""
    from celeris.star import header_comments, read_star
    bom = tmp_path / "bom.star"
    bom.write_bytes(b"\xef\xbb\xbf" + _star_text().replace("\n", "\r\n").encode())
    t = read_star(str(bom))["particles"]
    assert len(t) == 2 and t["rlnDefocusU"].tolist() == [15000.0, 16000.0]
    lat = tmp_path / "latin.star"
    lat.write_bytes(b"# caf\xe9 session\n" + _star_text().replace("mics/m2", "donn\xe9es/m2").encode("latin-1"))
    t = read_star(str(lat))["particles"]
    assert len(t) == 2 and t["rlnMicrographName"].tolist() == ["mics/m1.mrc", "donn\xe9es/m2.mrc"]
    assert header_comments(str(lat)) == ["caf\xe9 session"]
    utf = tmp_path / "utf.star"                      # (UTF-8 stays UTF-8)
    utf.write_bytes(_star_text().replace("mics/m2", "donn\xe9es/m2").encode("utf-8"))
    assert read_star(str(utf))["particles"]["rlnMicrographName"].tolist()[1] == "donn\xe9es/m2.mrc"


def test_star_rows_whose_file_name_begins_with_an_underscore(tmp_path):
    """RELION writes names without quotes: a row whose first value is a file name beginning with "_" was read as a
    tag - as one more column before the first row, or as the end of the loop after it - and the table came back empty
    or cut. Column lines ("_rlnX #2"), and a pair after a loop, are still what they were."""
    from celeris.star import read_star
    f = tmp_path / "u.star"
    f.write_text("data_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnVoltage #2\n1 300.0\n\ndata_micrographs\n\nloop_\n"
                 "_rlnMicrographName #1\n_rlnOpticsGroup #2\n_rlnDefocusU #3\n"
                 "_aligned/m1.mrc 1 15000.0\nplain/m2.mrc 1 16000.0\n_m3.mrc 1 17000.0\n000004@_stk.mrcs 1 18000.0\n")
    b = read_star(str(f))
    assert list(b["micrographs"].columns) == ["rlnMicrographName", "rlnOpticsGroup", "rlnDefocusU"]
    assert b["micrographs"]["rlnMicrographName"].tolist() == ["_aligned/m1.mrc", "plain/m2.mrc", "_m3.mrc",
                                                               "000004@_stk.mrcs"]
    assert b["micrographs"]["rlnDefocusU"].tolist() == [15000.0, 16000.0, 17000.0, 18000.0]
    assert b["optics"]["rlnVoltage"].tolist() == [300.0]
    g = tmp_path / "pairs.star"                      # a pair after a loop of two columns is not a row
    g.write_text("data_x\n\nloop_\n_rlnA #1\n_rlnB #2\n1 2\n3 4\n_rlnFinalResolution 3.2\n")
    x = read_star(str(g))["x"]
    assert len(x) == 2 and x.attrs["pairs"] == {"rlnFinalResolution": "3.2"}


def test_relion_optics_group_the_table_lacks_is_said(tmp_path):
    """Particles naming an optics group the optics table has no row for (a table cut by hand, two stars joined), or an
    optics table of several rows without rlnOpticsGroup, were a bare KeyError: the reader says which group."""
    from celeris.sources import RelionSource, SourceError
    with mrcfile.new(str(tmp_path / "b.mrcs")) as m:
        m.set_data(np.random.default_rng(0).normal(size=(4, 16, 16)).astype(np.float32))
        m.voxel_size = 1.5
    optics = pd.DataFrame(dict(rlnOpticsGroup=[1], rlnImagePixelSize=[1.5], rlnImageSize=[16], rlnVoltage=[200.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1]))
    parts = pd.DataFrame(dict(rlnImageName=[f"{i + 1:06d}@b.mrcs" for i in range(4)], rlnOpticsGroup=[1, 1, 2, 2],
                              rlnDefocusU=[15000.0] * 4, rlnDefocusV=[15000.0] * 4, rlnDefocusAngle=[0.0] * 4))
    f = str(tmp_path / "p.star")
    write_star(f, dict(optics=optics, particles=parts))
    with pytest.raises(SourceError, match="optics group 2"):
        RelionSource(f)
    write_star(f, dict(optics=optics.drop(columns="rlnOpticsGroup"), particles=parts))      # one row: every particle's
    assert RelionSource(f).optics.voltage_kv == 200.0
    two = pd.concat([optics, optics], ignore_index=True).drop(columns="rlnOpticsGroup")
    write_star(f, dict(optics=two, particles=parts))
    with pytest.raises(SourceError, match="no rlnOpticsGroup"):
        RelionSource(f)


def test_cli_2d_star_of_a_refined_input_has_no_3d_poses(tmp_path):
    """The CLI / Session particle star of an input that came from a 3D refinement kept the input's rlnAngleRot / Tilt
    beside the new in-plane angle and shifts: three angles that are no pose, which RelionSource.poses (and any other
    reader) took for 3D poses. They are written 0, as a 2D classification's star has them."""
    from types import SimpleNamespace
    from celeris import cli
    from celeris.sources import RelionSource
    with mrcfile.new(str(tmp_path / "m.mrcs")) as m:
        m.set_data(np.random.default_rng(0).normal(size=(4, 16, 16)).astype(np.float32))
        m.voxel_size = 2.0
    optics = pd.DataFrame(dict(rlnOpticsGroup=[1], rlnImagePixelSize=[2.0], rlnImageSize=[16], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1]))
    parts = pd.DataFrame(dict(rlnImageName=[f"{i + 1:06d}@m.mrcs" for i in range(4)], rlnOpticsGroup=1,
                              rlnDefocusU=15000.0, rlnDefocusV=15000.0, rlnDefocusAngle=0.0,
                              rlnAngleRot=[10.0, 20.0, 30.0, 40.0], rlnAngleTilt=[50.0, 60.0, 70.0, 80.0],
                              rlnAnglePsi=[1.0, 2.0, 3.0, 4.0], rlnOriginXAngst=0.5, rlnOriginYAngst=-0.5))
    src = SimpleNamespace(parts=parts, blocks=dict(optics=optics), file_list=["m.mrcs"], apix=2.0, root=str(tmp_path))
    st = dict(idx=np.arange(4), cls=np.array([0, 1, 1, 0]), psi=np.array([30.0, -170.0, 5.0, 6.0]),
              offsets=np.zeros((4, 2)), maxprob=np.ones(4), nsig=np.ones(4), loglik=np.zeros(4))
    cli.write_relion_particles(str(tmp_path), None, src, st)
    out = RelionSource(str(tmp_path / "particles.star"))
    assert out.parts["rlnAngleRot"].tolist() == [0.0] * 4 and out.parts["rlnAngleTilt"].tolist() == [0.0] * 4
    assert np.allclose(out.parts["rlnAnglePsi"], [-30.0, 170.0, -5.0, -6.0])
    assert out.poses() is None                               # a 2D classification's star, not 3D poses
    assert parts["rlnAngleRot"].tolist() == [10.0, 20.0, 30.0, 40.0]         # (the source's own table is not changed)


def test_shifts_follow_a_pixel_size_given_over_the_files(tmp_path):
    """apix given over the file's own pixel size (a calibrated value): a shift is so many pixels of the images, so the
    file's A values (RELION 3.1+ rlnOriginXAngst, cryoSPARC shift x alignments3D/psize_A) scale with the given size, as
    RELION 3.0's pixel values did. They were kept as written: with the images read 5 % larger, every particle's
    centre was off by 5 % of its shift."""
    from celeris.sources import CryosparcSource, RelionSource
    with mrcfile.new(str(tmp_path / "b.mrcs")) as m:
        m.set_data(np.random.default_rng(0).normal(size=(3, 16, 16)).astype(np.float32))
        m.voxel_size = 2.0
    optics = pd.DataFrame(dict(rlnOpticsGroup=[1], rlnImagePixelSize=[2.0], rlnImageSize=[16], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1]))
    base = dict(rlnImageName=[f"{i + 1:06d}@b.mrcs" for i in range(3)], rlnOpticsGroup=[1] * 3,
                rlnDefocusU=[15000.0] * 3, rlnDefocusV=[15000.0] * 3, rlnDefocusAngle=[0.0] * 3,
                rlnAngleRot=[10.0, 20.0, 30.0], rlnAngleTilt=[40.0, 50.0, 60.0], rlnAnglePsi=[0.0] * 3)
    f = str(tmp_path / "p.star")
    write_star(f, dict(optics=optics, particles=pd.DataFrame(dict(base, rlnOriginXAngst=[4.0, -2.0, 1.0],
                                                                 rlnOriginYAngst=[0.0, 6.0, -8.0]))))
    assert RelionSource(f).poses()["shift_x_a"].tolist() == [-4.0, 2.0, -1.0]            # (no apix: as written)
    p = RelionSource(f, apix=2.1).poses()
    np.testing.assert_allclose(p["shift_x_a"], np.array([-4.0, 2.0, -1.0]) * 1.05)
    np.testing.assert_allclose(p["shift_y_a"], np.array([0.0, -6.0, 8.0]) * 1.05)
    write_star(f, {"": pd.DataFrame(dict(base, rlnOriginX=[2.0, -1.0, 0.5], rlnOriginY=[0.0, 3.0, -4.0],
                                         rlnDetectorPixelSize=5.0, rlnMagnification=25000.0, rlnVoltage=300.0,
                                         rlnSphericalAberration=2.7, rlnAmplitudeContrast=0.1))})
    np.testing.assert_allclose(RelionSource(f, apix=2.1).poses()["shift_x_a"], np.array([-4.0, 2.0, -1.0]) * 1.05)
    path = _cs_set(str(tmp_path / "cs"), poses=True)[0]
    s0, s1 = CryosparcSource(path).poses(), CryosparcSource(path, apix=APIX * 1.05).poses()
    np.testing.assert_allclose(s1["shift_x_a"], s0["shift_x_a"] * 1.05, rtol=1e-6)
    np.testing.assert_allclose(s1["shift_y_a"], s0["shift_y_a"] * 1.05, rtol=1e-6)
    assert np.abs(s0["shift_x_a"]).max() > 0.5


def test_star_values_split_at_star_white_space_only(tmp_path):
    """A name with a no-break space (macOS and Windows put one in copied folder names) is one value: read_star split
    lines at every Unicode space, the row had one value too many and was left out as malformed. And a value with a tab
    written by write_star comes back whole (to_csv quoted a value for a space only)."""
    from celeris.star import read_star
    f = tmp_path / "nb.star"
    f.write_text("data_particles\n\nloop_\n_rlnImageName #1\n_rlnMicrographName #2\n_rlnDefocusU #3\n"
                 "000001@a.mrcs My\u00a0Data/m1.mrc 15000.0\n000002@a.mrcs\tplain/m2.mrc\t16000.0\n"
                 "000003@a.mrcs 'quoted\u00a0and spaced/m3.mrc' 17000.0\n", encoding="utf-8")
    t = read_star(str(f))["particles"]
    assert "malformed_rows" not in t.attrs and t["rlnDefocusU"].tolist() == [15000.0, 16000.0, 17000.0]
    assert t["rlnMicrographName"].tolist() == ["My\u00a0Data/m1.mrc", "plain/m2.mrc", "quoted\u00a0and spaced/m3.mrc"]
    names = ["a\tb/m1.mrc", "My\u00a0Data/m2.mrc", "with space/m3.mrc", "x\x0cy.mrc", "plain.mrc"]
    g = str(tmp_path / "w.star")
    write_star(g, dict(micrographs=pd.DataFrame(dict(rlnMicrographName=names, rlnDefocusU=[1.0, 2.0, 3.0, 4.0, 5.0]))))
    back = read_star(g)["micrographs"]
    assert back["rlnMicrographName"].tolist() == names and back["rlnDefocusU"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]

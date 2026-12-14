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

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Interoperability without a GPU: STAR files with quoted values and key-value blocks; RELION / cryoSPARC particles
with 3D poses, half sets, phase shift and two optics groups imported (the ImportParticles job holds the poses, usable
as a refinement's poses=); every alignment job exported to RELION .star and cryoSPARC .cs and imported back with the
same poses; a multi-class InitialModel's per-class FSC files; the report's per-class rows; which refinements may start
each half set from its own half map.

    pytest -q tests/test_wpe_interop.py
"""
import json
import os

import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch

from celeris import export as ex_
from celeris.abinitio import euler_to_matrix
from celeris.importparticles import ImportParticlesSettings, import_job, run_import
from celeris.project import Project
from celeris.sources import CryosparcSource, RelionSource
from celeris.star import read_star, write_star

N_MIC, PER, BOX, APIX = 3, 12, 48, 2.0


def _relion_set(d, poses=True, groups=2, phase=True):
    """RELION particles: protein dark, 3D poses (rlnAngle*, rlnOriginX/YAngst, rlnRandomSubset), a phase shift per
    particle, `groups` optics groups with the same pixel size but their own beam tilt."""
    rng = np.random.default_rng(0)
    r = np.arange(BOX) - BOX // 2
    blob = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * 5.0 ** 2)).astype(np.float32)
    os.makedirs(os.path.join(d, "Extract"), exist_ok=True)
    rows = []
    for m in range(N_MIC):
        stack = f"Extract/mic {m}.mrcs"                                   # a space in the name: quoted in the star
        with mrcfile.new(os.path.join(d, stack)) as f:
            f.set_data(-3 * blob[None] + rng.normal(size=(PER, BOX, BOX)).astype(np.float32))
            f.voxel_size = APIX
        for i in range(PER):
            row = dict(rlnImageName=f"{i + 1:06d}@{stack}", rlnMicrographName=f"MotionCorr/mic{m}.mrc",
                       rlnCoordinateX=100.0 + 70 * (i % 4), rlnCoordinateY=100.0 + 70 * (i // 4),
                       rlnDefocusU=15000.0 + 100 * i, rlnDefocusV=14500.0 + 100 * i, rlnDefocusAngle=30.0,
                       rlnOpticsGroup=1 + (m % groups))
            if phase:
                row["rlnPhaseShift"] = 60.0 + i
            if poses:
                row.update(rlnAngleRot=rng.uniform(-180, 180), rlnAngleTilt=rng.uniform(5, 175),
                           rlnAnglePsi=rng.uniform(-180, 180), rlnOriginXAngst=rng.uniform(-6, 6),
                           rlnOriginYAngst=rng.uniform(-6, 6), rlnRandomSubset=1 + (i % 2))
            rows.append(row)
    optics = pd.DataFrame(dict(rlnOpticsGroupName=[f"opticsGroup{g + 1}" for g in range(groups)],
                               rlnOpticsGroup=list(range(1, groups + 1)), rlnVoltage=[300.0] * groups,
                               rlnSphericalAberration=[2.7] * groups, rlnAmplitudeContrast=[0.1] * groups,
                               rlnBeamTiltX=[0.1 * g for g in range(groups)], rlnBeamTiltY=[-0.2] * groups,
                               rlnImagePixelSize=[APIX] * groups, rlnImageSize=[BOX] * groups,
                               rlnImageDimensionality=[2] * groups, rlnMicrographPixelSize=[1.0] * groups))
    path = os.path.join(d, "particles.star")
    write_star(path, dict(optics=optics, particles=pd.DataFrame(rows)))
    return path, pd.DataFrame(rows)


def _A(rot, tilt, psi):
    return euler_to_matrix(torch.as_tensor(np.asarray(rot, np.float64)), torch.as_tensor(np.asarray(tilt, np.float64)),
                           torch.as_tensor(np.asarray(psi, np.float64)))


def _same_rotations(a, b, tol_deg=0.05):
    """Largest angle (deg) between two sets of rotations given as (rot, tilt, psi) triples."""
    R = _A(*a).transpose(1, 2) @ _A(*b)
    ang = torch.rad2deg(torch.arccos(((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    assert float(ang.max()) < tol_deg, float(ang.max())


def _imported(tmp_path, star, name="prj"):
    """An ImportParticles job run from the queue's function: (project, its job, the Extract job)."""
    prj = Project(str(tmp_path / name))
    j = import_job(prj, ImportParticlesSettings(path=star, particle_a=50, sym="C1"))
    run_import(prj, j, log=lambda *a: None)
    j = prj.job(j.id)
    return prj, j, prj.job(j.params["particles"])


def test_star_quotes_and_pairs(tmp_path):
    p = tmp_path / "a.star"
    p.write_text('\ndata_general\n\n_rlnFinalResolution   3.200000\n_rlnMaskName  "my mask.mrc"\n\n'
                 'data_fsc\n\nloop_\n_rlnSpectralIndex #1\n_rlnName #2\n_rlnFourierShellCorrelation #3\n'
                 '0  "a b c"  1.0\n1  plain  0.9\n', encoding="utf-8")
    b = read_star(str(p))
    assert b["general"]["rlnFinalResolution"].iloc[0] == 3.2 and b["general"]["rlnMaskName"].iloc[0] == "my mask.mrc"
    assert list(b["fsc"].columns) == ["rlnSpectralIndex", "rlnName", "rlnFourierShellCorrelation"]
    assert b["fsc"]["rlnName"].tolist() == ["a b c", "plain"] and len(b["fsc"]) == 2
    write_star(str(tmp_path / "b.star"), b)                              # and back, the same
    c = read_star(str(tmp_path / "b.star"))
    assert c["general"]["rlnMaskName"].iloc[0] == "my mask.mrc" and c["fsc"]["rlnName"].tolist() == ["a b c", "plain"]


def test_star_apostrophes_inside_names(tmp_path):
    """A quote opens a value only at its start (STAR / CIF): names with apostrophes (Kim's_data/...) are values as
    written - shell-style splitting joined two of them into one and every row of the loop was left out as malformed."""
    import pandas as pd
    df = pd.DataFrame(dict(rlnMicrographName=["Kim's_data/mic1.mrc", "Kim's_data/mic2.mrc"],
                           rlnImageName=["000001@Kim's_data/s1.mrcs", "000002@Kim's_data/s1.mrcs"],
                           rlnCoordinateX=[10.0, 20.0], rlnMaskName=["my mask.mrc", "o'brien mask.mrc"]))
    write_star(str(tmp_path / "a.star"), dict(particles=df))
    b = read_star(str(tmp_path / "a.star"))["particles"]
    assert "malformed_rows" not in b.attrs and len(b) == 2
    assert b["rlnImageName"].tolist() == df["rlnImageName"].tolist()
    assert b["rlnMaskName"].tolist() == ["my mask.mrc", "o'brien mask.mrc"]
    from celeris.star import _fields
    assert _fields("'a b' \"c 'd\" e'f '' x") == ["a b", "c 'd", "e'f", "", "x"]


def test_import_keeps_poses_phase_optics(tmp_path):
    star, rows = _relion_set(str(tmp_path / "relion"))
    src = RelionSource(star)
    assert src.N == N_MIC * PER and np.allclose(src.ctf[:, 3], rows["rlnPhaseShift"])     # quoted stack names read
    prj, j, ex = _imported(tmp_path, star)
    s = prj.summary_of(j)
    assert s["poses"] and s["half_sets"] and s["particles"] == N_MIC * PER
    p = prj.particles(ex)
    assert "phase_shift" in p and set(p["optics_group"].astype(int)) == {1, 2}
    assert len(ex.params["optics_groups"]) == 2
    t = prj.table(j, "particles").read()
    # the poses table in the input's order: matched by the particles' positions
    key = lambda x, y: np.round(x, 1) * 1e4 + np.round(y, 1)
    pk = dict(zip(key(p["x_a"].to_numpy(), p["y_a"].to_numpy()) + p["movie_id"].to_numpy() * 1e9, p["uid"]))
    mic = rows["rlnMicrographName"].str.extract(r"mic(\d)")[0].astype(int).to_numpy()
    mid = {int(m): int(r.movie_id) for m, r in zip(range(N_MIC), prj.micrographs(ex.params["micrographs"])
                                                    .sort_values("path").itertuples())}
    u_in = np.array([pk[k] for k in key(rows["rlnCoordinateX"].to_numpy(), rows["rlnCoordinateY"].to_numpy())
                     + np.array([mid[m] for m in mic]) * 1e9])
    o = np.argsort(t["uid"])
    i = o[np.searchsorted(t["uid"][o], u_in)]
    _same_rotations((t["rot"][i], t["tilt"][i], t["psi"][i]),
                    (rows["rlnAngleRot"], rows["rlnAngleTilt"], rows["rlnAnglePsi"]))
    assert np.allclose(t["shift_x_a"][i], -rows["rlnOriginXAngst"], atol=1e-4)
    assert np.array_equal(t["half"][i].astype(int), rows["rlnRandomSubset"].to_numpy() - 1)
    # the ImportParticles job is a poses job: the refinements' particle matching takes it
    from celeris.jobs import _posed_particles
    src2, poses, t_start, half, n_dup, dist = _posed_particles(prj, j, ex, j)
    uid2 = src2.parts["celUid"].to_numpy()
    k = o[np.searchsorted(t["uid"][o], uid2)]
    assert np.allclose(t_start[:, 0], t["shift_x_a"][k], atol=1e-4) and np.array_equal(half, t["half"][k])
    assert np.allclose(src2.ctf[:, 3], p.set_index("uid").loc[uid2, "phase_shift"])        # phase shift in the CTF


def _fake_job(prj, typ, params, inputs, cols, ex):
    """A finished job of type typ whose particle table is cols (rows on ex's particles)."""
    j = prj.new_job(typ, params, inputs, "")
    mv = prj.table(ex, "particles").read(["uid"])
    m = dict(zip(mv["uid"], mv["movie"]))
    prj.table(j, "particles").write(cols, np.array([m[u] for u in cols["uid"]]))
    prj.set_status(j, "finished", dict(particles=len(cols["uid"])))
    return prj.job(j.id)


def test_export_import_round_trip(tmp_path):
    star, _ = _relion_set(str(tmp_path / "relion"))
    prj, imp, ex = _imported(tmp_path, star)
    uid = prj.table(ex, "particles").read(["uid"])["uid"]
    n = len(uid)
    rng = np.random.default_rng(3)
    poses = dict(uid=uid, rot=rng.uniform(-180, 180, n).astype(np.float32),
                 tilt=rng.uniform(5, 175, n).astype(np.float32), psi=rng.uniform(-180, 180, n).astype(np.float32),
                 shift_x_a=rng.uniform(-5, 5, n).astype(np.float32), shift_y_a=rng.uniform(-5, 5, n).astype(np.float32),
                 half=(np.arange(n) % 2).astype(np.uint8), cls=(np.arange(n) % 3).astype(np.int16),
                 used=np.ones(n, bool))
    r3 = _fake_job(prj, "HeteroRefine", dict(particles=ex.id, poses=imp.id, sym="C1"), [ex, imp], poses, ex)
    # RELION: angles as they are, origin = -shift, subset = half + 1, class + 1, phase shift and both optics groups
    b = read_star(ex_.export(prj, r3, "relion"))
    df = b["particles"]
    o = np.argsort(uid)
    assert len(df) == n and set(b["optics"]["rlnOpticsGroup"].astype(int)) == {1, 2}
    assert "rlnBeamTiltX" in b["optics"] and set(df["rlnOpticsGroup"].astype(int)) == {1, 2}
    assert (df["rlnPhaseShift"] >= 60).all()
    # back in: another project, the poses as written
    prj2, imp2, ex2 = _imported(tmp_path, os.path.join(prj.root, os.path.relpath(r3.find("particles.star"),
                                                                                    prj.root)), "prj2")
    t2 = prj2.table(imp2, "particles").read()
    p1, p2 = prj.particles(ex), prj2.particles(ex2)
    k1 = np.lexsort((p1["y_a"].round(1), p1["x_a"].round(1), p1["mic_path"].map(os.path.basename)))
    k2 = np.lexsort((p2["y_a"].round(1), p2["x_a"].round(1), p2["mic_path"].map(os.path.basename)))
    u1, u2 = p1["uid"].to_numpy()[k1], p2["uid"].to_numpy()[k2]
    i1 = np.searchsorted(uid[o], u1)
    q = {k: v[o][i1] for k, v in poses.items()}
    j2 = np.argsort(t2["uid"])
    i2 = j2[np.searchsorted(t2["uid"][j2], u2)]
    _same_rotations((q["rot"], q["tilt"], q["psi"]), (t2["rot"][i2], t2["tilt"][i2], t2["psi"][i2]))
    assert np.allclose(q["shift_x_a"], t2["shift_x_a"][i2], atol=1e-3)
    assert np.array_equal(q["half"], t2["half"][i2]) and np.array_equal(q["cls"], t2["cls"][i2])
    assert np.allclose(p2["phase_shift"].to_numpy()[k2], p1["phase_shift"].to_numpy()[k1], atol=1e-4)
    # cryoSPARC: alignments3D read back by our CryosparcSource as the same poses
    cs_path = ex_.export(prj, r3, "cryosparc")
    cs = np.load(cs_path)
    assert "alignments3D/pose" in cs.dtype.names and len(np.unique(cs["uid"])) == n
    src = CryosparcSource(cs_path)
    sp = src.poses()
    io = np.argsort(cs["uid"].astype(np.int64))
    k = io[np.searchsorted(cs["uid"].astype(np.int64)[io], uid[o])]
    _same_rotations((poses["rot"][o], poses["tilt"][o], poses["psi"][o]), (sp["rot"][k], sp["tilt"][k], sp["psi"][k]))
    assert np.allclose(sp["shift_y_a"][k], poses["shift_y_a"][o], atol=1e-3)
    assert np.array_equal(sp["half"][k], poses["half"][o]) and np.array_equal(sp["cls"][k], poses["cls"][o])
    assert np.allclose(np.degrees(cs["ctf/phase_shift_rad"]), src.ctf[:, 3]) and (src.ctf[:, 3] >= 60).all()
    assert set(src.optics_group) == {1, 2}


def test_export_2d_and_select(tmp_path):
    star, _ = _relion_set(str(tmp_path / "relion"), poses=False, groups=1, phase=False)
    prj, imp, ex = _imported(tmp_path, star)
    assert not prj.summary_of(imp).get("poses")
    uid = prj.table(ex, "particles").read(["uid"])["uid"]
    n = len(uid)
    rng = np.random.default_rng(4)
    cols = dict(uid=uid, cls=(np.arange(n) % 4).astype(np.int16), psi=rng.uniform(-180, 180, n).astype(np.float32),
                shift_x_a=rng.uniform(-4, 4, n).astype(np.float32), shift_y_a=rng.uniform(-4, 4, n).astype(np.float32),
                maxprob=np.full(n, 0.9, np.float32))
    c2 = _fake_job(prj, "Class2D", dict(particles=ex.id, n_classes=4), [ex], cols, ex)
    df = read_star(ex_.export(prj, c2, "relion"))["particles"]
    o = np.argsort(uid)
    assert len(df) == n and "rlnAngleRot" not in df and "rlnPhaseShift" not in df
    psi = np.sort(((-cols["psi"] + 180) % 360) - 180)
    assert np.allclose(np.sort(df["rlnAnglePsi"].to_numpy(float)), psi, atol=1e-3)
    assert sorted(df["rlnClassNumber"].astype(int).unique()) == [1, 2, 3, 4]
    cs = np.load(ex_.export(prj, c2, "cryosparc"))
    k = np.argsort(cs["uid"].astype(np.int64))
    from celeris.cli import CS_POSE_SIGN, CS_SHIFT_SIGN
    assert np.allclose(cs["alignments2D/pose"][k], CS_POSE_SIGN * np.radians(cols["psi"][o]), atol=1e-5)
    assert np.allclose(cs["alignments2D/shift"][k][:, 0], CS_SHIFT_SIGN * cols["shift_x_a"][o] / APIX, atol=1e-4)
    sel = prj.select(c2, uid[cols["cls"] == 1], label="cls2")
    df = read_star(ex_.export(prj, sel, "relion"))["particles"]
    assert len(df) == int((cols["cls"] == 1).sum()) and set(df["rlnClassNumber"].astype(int)) == {2}
    with pytest.raises(ValueError, match="not exported"):
        ex_.export(prj, prj.new_job("Sharpen", {}, [], ""), "relion")


def _half_maps_job(prj, typ, params, inputs, b=24, cls=None):
    j = prj.new_job(typ, params, inputs, "")
    rng = np.random.default_rng(5)
    for pre in ([f"class{c:02d}_" for c in cls] if cls else [""]):
        for nm in ("half1_unfil", "half2_unfil", "mask", "map_nomask", "map"):
            v = rng.normal(size=(b, b, b)).astype(np.float32) if nm != "mask" else np.ones((b, b, b), np.float32)
            with mrcfile.new(j.out(f"{pre}{nm}.mrc")) as f:
                f.set_data(v)
                f.voxel_size = 3.0
    return j


def test_half_map_starts_and_class_fsc(tmp_path):
    from celeris.jobs import _initial_model_class_fsc, half_maps_start
    from celeris.subtract import _refinement_halves
    prj = Project(str(tmp_path / "prj"))
    r = _half_maps_job(prj, "Refine3D", dict(sym="C1"), [])
    other = _half_maps_job(prj, "Refine3D", dict(sym="C1"), [])
    half = np.arange(10) % 2
    hm = half_maps_start(prj, r, r, half)
    assert hm is not None and hm[0][0].shape == (24,) * 3 and hm[1] == 3.0
    assert half_maps_start(prj, r, r, None) is None                    # poses without half sets: split anew
    assert half_maps_start(prj, other, r, half) is None                # another refinement's half maps
    se = prj.new_job("SymExpand", dict(poses=r.id, sym="C2"), [r], "")   # its poses are r's, so are its halves
    assert half_maps_start(prj, r, se, half) is not None
    # InitialModel keeps the half sets its half maps were made from (the last refinement's), not a classification's
    from celeris import abinitio as ab
    from celeris.jobs import initial_model_halves
    keep = getattr(ab.refine_particles, "last_half", None)
    ab.refine_particles.last_half = torch.arange(10) % 2
    try:
        assert np.array_equal(initial_model_halves(1, "independent", None, 10), half)
        assert initial_model_halves(2, "independent", None, 10) is not None
        assert initial_model_halves(2, "consensus", None, 10) is None and initial_model_halves(1, "x", None, 9) is None
    finally:
        ab.refine_particles.last_half = keep
    # a multi-class InitialModel: classNN_fsc.json per class, read by Subtract / LocalRefine
    im = _half_maps_job(prj, "InitialModel", dict(n_models=2, sym="C1"), [], cls=(1, 2))
    summ = dict(models=[dict(model=1, particles=10, resolution_solvent_mask_a=9.0), dict(model=2, particles=5)])
    _initial_model_class_fsc(im, 2, summ)
    d = json.load(open(im.find("class01_fsc.json"), encoding="utf-8"))
    assert d["resolution_a"] == 9.0 and len(d["curves"]["corrected"]) == 13
    assert im.find("class02_fsc.json") is not None
    os.remove(im.find("class02_fsc.json"))                             # an older job: computed from the halves
    prj.set_status(im, "finished", dict(class_table=[dict(cls=1, particles=10), dict(cls=2, particles=5)]))
    out = _refinement_halves(prj, prj.job(im.id), 2)
    assert out[0].shape == (24,) * 3 and len(out[4]) == 13 and out[5] == 72.0


def test_report_multi_class_final(tmp_path):
    from celeris.report import project_report
    p = Project(str(tmp_path / "prj"))
    c3 = p.new_job("Class3D", dict(n_classes=2, sym="C1"), [], "k2")
    p.set_status(c3, "finished", dict(particles=1000, classes=2, best_resolution_a=4.1, class_table=[
        dict(cls=1, particles=700, share=0.7, resolution_a=4.5, resolution_solvent_mask_a=4.1, map="jobs/x/c1.mrc"),
        dict(cls=2, particles=300, share=0.3, resolution_a=6.2, resolution_solvent_mask_a=None, map="jobs/x/c2.mrc")]))
    p.mark_final(c3)
    text = open(p.abs(project_report(p)["methods"]), encoding="utf-8").read()
    assert "class 1 | Class3D | 700 | 4.1" in text and "class 2 | Class3D | 300 | 6.2" in text
    assert "2 classes: class 1 700 particles (70 %), 4.1 Å" in text

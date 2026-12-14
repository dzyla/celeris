# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The ExportParticles job without a GPU: a small project (Extract, Select kept / rejected, Refine3D with half sets, a
class of a classification) written as .star / .cs + .csg and read back with Celeris's readers (poses, half sets, classes,
image names); optics of an on-the-fly CtfRefine in RELION's columns (groups by exposure group, defocus in the corrected
frame), corrected stacks for cryoSPARC; dark protein read in place; the .cs schema as real cryoSPARC files have it. The
real imports: scripts/export_optics_check.py (relion_reconstruct), scripts/export_cryosparc_check.py.

    pytest -q tests/test_export_particles.py
"""
import json
import os

import mrcfile
import numpy as np
import pytest
from celeris import particlestore
import torch

from celeris import export as ex_
from celeris import exportjob as xj
from celeris import jobs
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.abinitio import euler_to_matrix
from celeris.optics import OpticsFit, transform_defocus
from celeris.project import Project
from celeris.sources import CryosparcSource, RelionSource
from celeris.star import read_star

BOX, APIX, MICS, PER = 32, 2.0, 2, 10
N = MICS * PER


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    return _project(tmp_path_factory.mktemp("xp"))


def _project(tmp):
    prj = Project(str(tmp / "prj"))
    particlestore.set_project_format(prj, "mrcs")          # (these tests read MRC stacks and their links; compact stacks: test_particlestore.py)
    movies = []
    for i in range(MICS):
        f = tmp / "raw" / f"mov_{i}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 4096)
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, bin=1, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(15000.0 + i, 14000.0 + i, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=40.0,
                                     dark=False), [mc], "sim")
    g = np.random.default_rng(0)
    uids = []
    for mid in mids:
        xy = np.stack([300.0 + 100 * np.arange(PER), np.full(PER, 500.0)], 1)
        uids.append(prj.add_particles(ex, mid, xy, g.normal(size=(PER, BOX, BOX)).astype(np.float32), APIX,
                                      columns=dict(score=np.ones(PER))))
    uid = np.concatenate(uids)
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    movie = np.repeat(mids, PER)

    def poses(type_, label, extra=None):
        j = prj.new_job(type_, dict(particles=ex.id, sym="C1"), [ex], label)
        cols = dict(uid=uid, rot=g.uniform(-180, 180, N), tilt=g.uniform(5, 175, N), psi=g.uniform(-180, 180, N),
                    shift_x_a=g.uniform(-4, 4, N), shift_y_a=g.uniform(-4, 4, N), half=np.arange(N) % 2,
                    fit=np.ones(N, np.float32), used=np.ones(N, bool), **(extra or {}))
        prj.table(j, "particles").write(cols, movie)
        prj.consolidate(j)
        prj.set_status(j, "finished", dict(particles=N))
        return j
    r3 = poses("Refine3D", "r")
    c3 = poses("Class3D", "c", dict(cls=np.arange(N) % 3))
    c3u = poses("Class3D", "u", dict(cls=np.where(np.arange(N) % 4 == 0, -1, np.arange(N) % 3)))   # -1: no class
    sel = prj.new_job("Select", dict(source=ex.id), [ex], "s")
    prj.table(sel, "particles").write(dict(uid=uid[::2]), movie[::2])
    prj.table(sel, "rejected").write(dict(uid=uid[1::2]), movie[1::2])
    prj.consolidate(sel)
    prj.set_status(sel, "finished", dict(particles=len(uid[::2])))
    return dict(prj=prj, ex=ex, uid=uid, r3=r3, c3=c3, c3u=c3u, sel=sel, movie=movie, mc=mc)


def _run(P, inputs, **st):
    prj = P["prj"]
    j = jobs.new_job(prj, "ExportParticles", inputs, st)
    xj.run_exportparticles(prj, j, log=lambda *a: None)
    return prj.job(j.id), prj.summary_of(j)


def _files(j):
    return os.path.join(j.path, "export")


def test_extract_no_poses_both_formats(P):
    j, s = _run(P, {"particles": P["ex"].id})
    assert s["particles"] == N and s["poses"] == "none" and set(s["files"]) == {"relion", "cryosparc", "cryosparc_cs", "cryosparc_group"}
    b = read_star(os.path.join(_files(j), "particles.star"))
    p = b["particles"]
    assert "rlnAngleRot" not in p and "rlnOriginXAngst" not in p and "celUid" not in p
    names = p["rlnImageName"].astype(str)
    stack = names.iloc[0].split("@", 1)[1]
    assert any(n.startswith("000001@") and os.path.isabs(n.split("@", 1)[1]) for n in names)      # 1-based, absolute
    assert stack.endswith(".mrcs") and os.path.islink(stack) and os.path.dirname(stack).endswith("stacks")
    with mrcfile.open(stack, permissive=True) as f:
        assert f.data.shape == (PER, BOX, BOX)
    assert (p["rlnOpticsGroup"].astype(int) == 1).all()
    assert float(b["optics"]["rlnImagePixelSize"].iloc[0]) == APIX and int(b["optics"]["rlnImageSize"].iloc[0]) == BOX
    # the .cs: blob index 0-based, schema as real cryoSPARC files
    a = np.load(os.path.join(_files(j), "particles.cs"))
    assert a["blob/idx"].min() == 0 and len(a) == N
    assert (a["ctf/anisomag"] == 0).all() and (a["blob/sign"] == -1).all() and (a["ctf/type"] == b"imported").all()
    assert (a["blob/shape"] == BOX).all() and np.isclose(a["blob/psize_A"][0], APIX)
    assert "alignments3D/pose" not in a.dtype.names
    assert a["blob/path"][0].decode().endswith(".mrcs")
    assert "metafile: '>particles.cs'" in open(os.path.join(_files(j), "particles.csg"), encoding="utf-8").read()
    src = CryosparcSource(os.path.join(_files(j), "particles.cs"), project_dir="/")
    assert src.N == N and np.allclose(src.ctf[:, 0][:PER], 15000.0)
    r = RelionSource(os.path.join(_files(j), "particles.star"))
    assert r.N == N and r.box == BOX
    assert os.path.isfile(os.path.join(_files(j), "IMPORT.txt"))
    assert "relion_star_printtable" in " ".join(s["import_steps"]["relion"]["commands"])
    steps = " ".join(s["import_steps"]["cryosparc"]["steps"])
    assert "Particle meta path" in steps and "particles_cryosparc.star" in steps     # a .cs is refused by Import Particle Stack
    assert len(read_star(os.path.join(_files(j), "particles_cryosparc.star"))["particles"]) == N


def test_select_kept_and_rejected(P):
    _, s = _run(P, {"particles": P["sel"].id})
    assert s["particles"] == N // 2 and s["poses"] == "none"
    j, s = _run(P, {"particles": P["sel"].id}, rejected=True)
    assert s["particles"] == N // 2
    a = np.load(os.path.join(_files(j), "particles.cs"))
    assert set(a["uid"].astype(np.int64)) == set(P["uid"][1::2])
    with pytest.raises(ValueError):
        jobs.new_job(P["prj"], "ExportParticles", {"particles": P["ex"].id}, dict(rejected=True))


def test_refine3d_poses_round_trip(P):
    prj, r3 = P["prj"], P["r3"]
    q = prj.table(r3, "particles").read()
    j, s = _run(P, {"particles": r3.id})
    assert s["poses"] == "3d" and s["half_sets"]
    p = read_star(os.path.join(_files(j), "particles.star"))["particles"]
    assert np.allclose(p["rlnAngleRot"].astype(float), q["rot"], atol=1e-4)
    assert np.allclose(p["rlnOriginXAngst"].astype(float), -q["shift_x_a"], atol=1e-4)
    assert set(p["rlnRandomSubset"].astype(int)) == {1, 2}
    src = CryosparcSource(os.path.join(_files(j), "particles.cs"), project_dir="/")
    rot, tilt, psi, tx, ty, half, cls = (lambda d: (d["rot"], d["tilt"], d["psi"], d["shift_x_a"], d["shift_y_a"], d.get("half"), d.get("cls")))(src.poses())
    A0 = euler_to_matrix(*(torch.as_tensor(np.asarray(q[k], np.float64)) for k in ("rot", "tilt", "psi")))
    A1 = euler_to_matrix(*(torch.as_tensor(np.asarray(v, np.float64)) for v in (rot, tilt, psi)))
    assert float((A0 - A1).abs().max()) < 1e-3
    assert np.allclose(tx, q["shift_x_a"], atol=1e-3)


def test_class_reference(P):
    j, s = _run(P, {"particles": f"{P['c3'].id}:2"})
    assert s["particles"] == sum(np.arange(N) % 3 == 1) and j.params["classes"] == [2]
    p = read_star(os.path.join(_files(j), "particles.star"))["particles"]
    assert set(p["rlnClassNumber"].astype(int)) == {2}


def test_unassigned_class_round_trip(P):
    """Class -1 (StatePathway's "no state"): RELION rlnClassNumber 0, cryoSPARC one past the last class with
    class_posterior 0 - never the uint32-wrapped 4294967295 - and both read back as -1."""
    cls = np.where(np.arange(N) % 4 == 0, -1, np.arange(N) % 3)
    j, s = _run(P, {"particles": P["c3u"].id})
    assert s["classes"] == 3 and any("no class" in x for x in s["notes"])
    p = read_star(os.path.join(_files(j), "particles.star"))["particles"]
    num = p["rlnClassNumber"].astype(int).to_numpy()
    assert set(num) == {0, 1, 2, 3} and (num == 0).sum() == (cls < 0).sum()
    r = RelionSource(os.path.join(_files(j), "particles.star"))
    assert sorted(r.poses()["cls"]) == sorted(cls)
    a = np.load(os.path.join(_files(j), "particles.cs"))
    assert a["alignments3D/class"].max() == 3 and (a["alignments3D/class_posterior"][a["alignments3D/class"] == 3] == 0).all()
    src = CryosparcSource(os.path.join(_files(j), "particles.cs"), project_dir="/")
    got = dict(zip(a["uid"].astype(np.int64), src.poses()["cls"]))
    assert [got[u] for u in P["uid"]] == list(cls)


def _ctf_job(P, fit, images="on_the_fly", even=None):
    prj = P["prj"]
    ex, r3, uid, movie = P["ex"], P["r3"], P["uid"], P["movie"]
    j = prj.new_job("CtfRefine", dict(ex.params, particles=ex.id, refine=r3.id), [r3], images)
    t = prj.table(ex, "particles").read()
    t = {k: v for k, v in t.items()}
    t["optics_group"] = (np.arange(N) % max(1, len(fit.odd))).astype(np.int16)
    prj.table(j, "particles").write({k: v for k, v in t.items() if k != "movie"}, movie)
    with prj._db() as c:
        c.execute("INSERT OR REPLACE INTO chunks SELECT ?, movie_id, table_path, stack_path, n, box, apix, ? FROM "
                  "chunks WHERE job_id=?", (j.id, 0.0, ex.id))
    prj.consolidate(j)
    even_applied = even is not None
    prj.set_status(j, "finished", dict(particles=N, optics=dict(fit.to_json(), corrected=True, images=images,
                                                                even_applied=even_applied)))
    return j


def test_on_the_fly_optics(P):
    prj = P["prj"]
    M = [[1.002, 0.0005], [-0.0002, 0.999]]
    odd = [[0, 0, 0.5, -0.3, 0.2, 0.1], [0, 0, -0.4, 0.2, 0.0, 0.0]]
    fit = OpticsFit(mag=M, odd=odd, even=[0, 0, 0, 0.6, 0.3, 0, 0.1, 0], s_max=1 / 3.0)
    cj = _ctf_job(P, fit, even=True)
    j, s = _run(P, {"particles": cj.id})
    assert s["optics"] == "on the fly" and s["notes"]
    b = read_star(os.path.join(_files(j), "particles.star"))
    opt, part = b["optics"], b["particles"]
    assert len(opt) == 2 and set(part["rlnOpticsGroup"].astype(int)) == {1, 2}
    for c in ("rlnBeamTiltX", "rlnBeamTiltY", "rlnOddZernike", "rlnEvenZernike", "rlnMagMat00", "rlnMagMat11"):
        assert c in opt
    assert np.isclose(float(opt["rlnMagMat01"].iloc[0]), 0.0005, atol=2e-6)
    ez = [float(x) for x in str(opt["rlnEvenZernike"].iloc[0]).strip("[]").split(",")]
    assert len(ez) == 9
    du0, dv0, an0 = 15000.0, 14000.0, 30.0
    du, dv, an = transform_defocus(du0, dv0, an0, M)
    assert np.isclose(float(part["rlnDefocusU"].iloc[0]), du, atol=1e-2)
    # RELION's own stacks stay; cryoSPARC gets corrected ones, defocus in their frame
    assert os.path.islink(part["rlnImageName"].iloc[0].split("@", 1)[1])
    a = np.load(os.path.join(_files(j), "particles.cs"))
    assert b"stacks_corrected" in a["blob/path"][0] and np.isclose(a["ctf/df1_A"][0], du, atol=1e-1)
    assert (a["ctf/tilt_A"] == 0).all() and (a["ctf/anisomag"] == 0).all()
    assert a["ctf/cs_mm"][0] != 2.7                              # the spherical term went into Cs
    with mrcfile.open(a["blob/path"][0].decode(), permissive=True) as f:
        assert f.data.shape[1:] == (BOX, BOX)
    # corrected images for RELION too: no tilt columns, the same corrected stacks
    j2, s2 = _run(P, {"particles": cj.id}, relion_optics="corrected")
    o2 = read_star(os.path.join(_files(j2), "particles.star"))["optics"]
    assert "rlnBeamTiltX" not in o2 and "rlnMagMat00" not in o2 and "rlnEvenZernike" in o2
    assert prj.job(j2.id).status == "finished"


def test_optics_groups_not_exposure_groups(P):
    """A corrected-stack CtfRefine (images in its own stacks): nothing left in the optics table; its 0-based exposure
    groups never become rlnOpticsGroup."""
    fit = OpticsFit(mag=np.eye(2).tolist(), odd=[[0] * 6, [0] * 6], even=[0.0] * 8, s_max=1 / 3.0)
    cj = _ctf_job(P, fit, images="stacks")
    j, s = _run(P, {"particles": cj.id})
    b = read_star(os.path.join(_files(j), "particles.star"))
    assert s["optics"] == "none" and "rlnBeamTiltX" not in b["optics"]
    assert (b["particles"]["rlnOpticsGroup"].astype(int) == 1).all()
    a = np.load(os.path.join(_files(j), "particles.cs"))
    assert (a["ctf/exp_group_id"] == 1).all()


def test_dark_in_place(P):
    """An import read in place with dark protein: blob/sign +1 in the .cs; negated copies for RELION."""
    prj, ex = P["prj"], P["ex"]
    j2 = prj.new_job("Extract", dict(micrographs=P["mc"].id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=40.0,
                                     dark=False, in_place=True, imported=True), [P["mc"]], "dark")
    # as ImportParticles writes it (Project.write_particles with stacks): the sign in the job's stacks.json, one
    # stack_id per particle, no sign column in the table (a table column the importer never writes hid that the export
    # did not read the sign: the files went out dark)
    p_ex = prj.particles(ex)
    files = list(dict.fromkeys(prj.abs(x) for x in p_ex["stack"]))
    cols = dict(uid=p_ex["uid"].to_numpy(), x_a=p_ex["x_a"].to_numpy(), y_a=p_ex["y_a"].to_numpy(),
                slice=p_ex["slice"].to_numpy(), score=p_ex["score"].to_numpy(), stack_id=np.array([files.index(prj.abs(x)) for x in p_ex["stack"]]))
    prj.write_particles(j2, p_ex["movie_id"].to_numpy(), cols, BOX, APIX, stacks=files, sign=-1.0)
    assert "sign" not in prj.table(j2, "particles").columns and (prj.particles(j2)["sign"] == -1).all()
    prj.consolidate(j2)
    prj.set_status(j2, "finished", dict(particles=N))
    j, s = _run(P, {"particles": j2.id})
    a = np.load(os.path.join(_files(j), "particles.cs"))
    assert (a["blob/sign"] == 1).all()
    part = read_star(os.path.join(_files(j), "particles.star"))["particles"]
    st, name = part["rlnImageName"].iloc[0].split("@", 1)[1], part["rlnImageName"].iloc[0].split("@", 1)[0]
    assert "stacks_white" in st
    cs_star = read_star(os.path.join(_files(j), "particles_cryosparc.star"))["particles"]       # its import sets blob/sign -1
    assert "stacks_white" in cs_star["rlnImageName"].iloc[0]
    with mrcfile.open(st, permissive=True) as f:
        new = np.asarray(f.data[int(name) - 1])
    p0 = prj.particles(ex)
    with mrcfile.open(prj.abs(p0["stack"].iloc[0]), permissive=True) as f:
        old = np.asarray(f.data[int(p0["slice"].iloc[0])])
    assert np.allclose(new, -old, atol=1e-5)


def test_even_zernike_is_pure_quartic():
    """rlnEvenZernike's sum over RELION's radial polynomials is exactly s^4 (a + b cos 2t + ...): no s^2, no constant."""
    def Z(m, n, r, t):
        R = {(0, 0): 1 + 0 * r, (2, 2): r ** 2, (0, 2): 2 * r ** 2 - 1, (4, 4): r ** 4, (2, 4): 4 * r ** 4 - 3 * r ** 2,
             (0, 4): 6 * r ** 4 - 6 * r ** 2 + 1}[(abs(m), n)]
        return R * (np.cos(m * t) if m >= 0 else np.sin(-m * t))
    a, b, c, d, e = 1.0, -2.0, 0.5, 3.0, -1.5
    z = ex_.relion_even_zernike(a, b, c, d, e)
    idx = [(2 * (i - int(i ** 0.5) ** 2 - int(i ** 0.5)), 2 * int(i ** 0.5)) for i in range(9)]
    r, t = np.meshgrid(np.linspace(0.05, 0.5, 8), np.linspace(0, 6.28, 21))
    got = sum(zi * Z(m, n, r, t) for zi, (m, n) in zip(z, idx))
    want = r ** 4 * (a + b * np.cos(2 * t) + c * np.sin(2 * t) + d * np.cos(4 * t) + e * np.sin(4 * t))
    assert np.allclose(got, want, atol=1e-10)


def test_relion_odd_signs():
    """Signs measured with relion_reconstruct (scripts/export_optics_check.py): tilt opposite to the phase, trefoil as it."""
    from celeris.engine import Optics
    o = Optics(300.0, 2.7, 0.1)
    fit = OpticsFit(mag=np.eye(2).tolist(), odd=[[0, 0, 0.5, -0.3, 0.2, 0.1]], even=[0.0] * 8, s_max=1 / 3.0)
    tx, ty, tc, ts = ex_.relion_odd_values(fit, 0, o)
    f = 2 * np.pi * o.cs_mm * 1e7 * o.wavelength ** 2 * (1 / 3.0) ** 3
    assert np.allclose([tx, ty], [-0.5 / f * 1e3, 0.3 / f * 1e3])
    assert np.allclose([tc, ts], [0.2 * 27, 0.1 * 27])


def test_suggested_and_registered(P):
    from celeris import jobinputs as ji
    from celeris.scheduler import CPU_JOBS, LIGHT_JOBS
    assert "ExportParticles" in LIGHT_JOBS and "ExportParticles" in CPU_JOBS
    for k in ("ex", "r3", "sel"):
        assert any(x["type"] == "ExportParticles" for x in ji.suggest_next(P["prj"], P[k]))
    assert json.dumps(jobs.registry()["ExportParticles"].holds) == "[]"


def test_empty_extract_refused_as_input(P):
    """A finished Extract with 0 particles: not offered as an input, and new jobs say why instead of an IndexError at run time."""
    from celeris import jobinputs
    from celeris.jobs import new_job
    prj = P["prj"]
    j0 = prj.new_job("Extract", dict(micrographs=P["mc"].id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=40.0),
                     [P["mc"]], "empty")
    prj.set_status(j0, "finished", dict(particles=0))
    with pytest.raises(ValueError, match="0 particles"):
        new_job(prj, "Class2D", {"particles": j0.id}, {})
    ids = [c["id"] for c in jobinputs.candidates(prj, "Class2D", "particles")]
    assert j0.id not in ids and P["ex"].id in ids


def test_particle_sets_shifts_follow_their_images(P):
    """A ParticleSets whose images were cut at other centres than its poses' particles (a Polish: aligned centre +
    displacement) gets the centre difference on its shifts, as ExportParticles' explicit poses do; it wrote the
    refinement's shifts unchanged, so the move counted twice."""
    prj, r3, uid, movie = P["prj"], P["r3"], P["uid"], P["movie"]
    D = np.array([5.0, -3.0])                             # the new boxes' centres, A from the old ones
    ex2 = prj.new_job("Extract", dict(micrographs=P["mc"].id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX,
                                      particle_a=40.0, dark=False), [P["mc"]], "moved")
    for mid in np.unique(movie):
        m = movie == mid
        xy = np.stack([300.0 + 100 * np.arange(PER), np.full(PER, 500.0)], 1)
        prj.add_particles(ex2, int(mid), xy + D, np.zeros((PER, BOX, BOX), np.float32), APIX, uid=uid[m],
                          pick_xy_a=xy)
    prj.consolidate(ex2)
    prj.set_status(ex2, "finished", dict(particles=N, box=BOX))
    ps = prj.new_job("ParticleSets", dict(source=ex2.id, poses=r3.id), [ex2, r3], "moved_sets")
    prj.table(ps, "particles").write(dict(uid=uid), movie)
    prj.consolidate(ps)
    prj.set_status(ps, "finished", dict(particles=N))
    pj, t, kind = ex_.aligned_rows(prj, ps)
    _, t0, _ = ex_.aligned_rows(prj, r3)
    assert pj.id == ex2.id and kind == "3d"
    o = {int(u): i for i, u in enumerate(t0["uid"])}
    k = np.array([o[int(u)] for u in t["uid"]])
    assert np.allclose(t["shift_x_a"], t0["shift_x_a"][k] - D[0], atol=1e-3)
    assert np.allclose(t["shift_y_a"], t0["shift_y_a"][k] - D[1], atol=1e-3)


def test_no_ctf_set_stays_without_ctf(P):
    """A chain without CTF (MotionCtf ctf none): the .cs wrote ctf/df1_A (0) and the microscope's optics, and
    CryosparcSource read the field's presence as a CTF - re-imported, the set gained a CTF of defocus 0 and Cs 2.7 mm.
    The .cs has no ctf/ fields now (the export's note: "the files have no CTF values"), and reads back without CTF."""
    prj, mc = P["prj"], P["mc"]
    old = prj.job(mc.id).params.get("ctf")
    prj.set_params(mc, ctf="none")
    try:
        j, s = _run(P, {"particles": P["ex"].id}, format="cryosparc")
        a = np.load(os.path.join(_files(j), "particles.cs"))
        assert not [k for k in a.dtype.names if k.startswith("ctf/")], a.dtype.names
        assert (a["location/exp_group_id"] >= 1).all()
        src = CryosparcSource(os.path.join(_files(j), "particles.cs"), project_dir="/")
        assert src.optics.no_ctf and src.N == N
    finally:
        prj.set_params(mc, ctf=old)


def test_symexpand_relion_export_carries_the_optics(P):
    """A SymExpand on the particles of an on-the-fly CtfRefine, written as relion_particle_symmetry_expand does: its
    star took the raw particle blocks, without the CtfRefine's beam tilt / magnification columns and with the defocus in
    the detector's frame - every copy as if no optics had been fitted. Now as the ExportParticles star of the same
    particles, one row per copy (by image, then copy)."""
    prj, uid, movie = P["prj"], P["uid"], P["movie"]
    M = [[1.002, 0.0005], [-0.0002, 0.999]]
    fit = OpticsFit(mag=M, odd=[[0, 0, 0.5, -0.3, 0.2, 0.1], [0, 0, -0.4, 0.2, 0.0, 0.0]],
                    even=[0, 0, 0, 0.6, 0.3, 0, 0.1, 0], s_max=1 / 3.0)
    cj = _ctf_job(P, fit, even=True)
    se = prj.new_job("SymExpand", dict(particles=cj.id, sym="C2"), [cj], "se")
    g = np.random.default_rng(3)
    u2, c2 = np.repeat(uid, 2), np.tile([0, 1], N)
    prj.table(se, "particles").write(dict(uid=u2, copy=c2, rot=g.uniform(-180, 180, 2 * N), tilt=g.uniform(5, 175, 2 * N),
                                          psi=g.uniform(-180, 180, 2 * N), shift_x_a=g.uniform(-4, 4, 2 * N),
                                          shift_y_a=g.uniform(-4, 4, 2 * N), half=np.repeat(np.arange(N) % 2, 2)),
                                     np.repeat(movie, 2))
    prj.consolidate(se)
    prj.set_status(se, "finished", dict(particles=2 * N))
    b = read_star(ex_._relion_symexpand(prj, prj.job(se.id)))
    opt, part = b["optics"], b["particles"]
    assert len(part) == 2 * N and (part["celCopy"].astype(int).to_numpy() == c2).all()
    for c in ("rlnBeamTiltX", "rlnOddZernike", "rlnMagMat00", "rlnEvenZernike"):
        assert c in opt, c
    du, dv, an = transform_defocus(15000.0, 14000.0, 30.0, M)
    assert np.isclose(float(part["rlnDefocusU"].iloc[0]), du, atol=1e-2)
    assert set(part["rlnOpticsGroup"].astype(int)) == {1, 2}


def test_copy_export_says_how_to_move_it(P, tmp_path):
    """stacks copy promised a folder that can be moved, but with the default out_dir its stacks/ is a link to the job's
    data/NNN/export/stacks (heavy files stay purgeable there): moved as it is (links kept), the relative image paths
    resolve through a link to the project. The steps (page, IMPORT.txt) now say where the stacks are and to copy the
    folder with links followed; so copied, it reads without the project's data folder."""
    import shutil
    j, s = _run(P, {"particles": P["ex"].id}, stacks="copy")
    out = _files(j)
    assert os.path.islink(os.path.join(out, "stacks"))
    txt = open(os.path.join(out, "IMPORT.txt"), encoding="utf-8").read()
    for k in ("relion", "cryosparc"):
        steps = " ".join(s["import_steps"][k]["steps"])
        assert "links followed" in steps and os.path.join(j.data_path, "export") in steps, steps
    assert "links followed" in txt
    moved = str(tmp_path / "moved")
    shutil.copytree(out, moved, symlinks=False)                  # cp -rL
    data = os.path.join(j.data_path, "export")
    shutil.move(data, data + ".away")
    try:
        r = RelionSource(os.path.join(moved, "particles.star"))
        assert r.N == N and not r.parts["rlnImageName"].astype(str).str.contains("@/").any()
        first = r.parts["rlnImageName"].astype(str).iloc[0].split("@")[1]
        assert os.path.isfile(os.path.join(moved, first))
    finally:
        shutil.move(data + ".away", data)


def test_out_dir_copy_export_holds_its_stacks(P, tmp_path):
    j, s = _run(P, {"particles": P["ex"].id}, stacks="copy", out_dir=str(tmp_path / "exp"))
    st = os.path.join(str(tmp_path / "exp"), "stacks")
    assert os.path.isdir(st) and not os.path.islink(st)
    assert "links followed" not in " ".join(s["import_steps"]["relion"]["steps"])


def test_2d_export_keeps_the_classification_half_sets(P):
    """A Class2D table had no half sets, so the export named the output row's parity as the split (RELION
    rlnRandomSubset none, cryoSPARC alignments2D/split = row % 2): a selection's rows are not the classified indices,
    and filament segments the engine kept in one half per filament could land in both. Class2D keeps the engine's
    half sets as half_2d (not "half": 3D jobs would take those as a refinement's halves) and the export writes them."""
    prj, ex, uid, movie = P["prj"], P["ex"], P["uid"], P["movie"]
    g = np.random.default_rng(3)
    h2 = (np.arange(N) // 3) % 2                                 # "filaments" of three segments, one half each
    j = prj.new_job("Class2D", dict(particles=ex.id), [ex], "h2")
    prj.table(j, "particles").write(dict(uid=uid, cls=(np.arange(N) % 2).astype(np.int16),
                                         psi=g.uniform(-180, 180, N).astype(np.float32),
                                         shift_x_a=np.zeros(N, np.float32), shift_y_a=np.zeros(N, np.float32),
                                         maxprob=np.ones(N, np.float32), half_2d=h2.astype(np.int8)), movie)
    prj.consolidate(j)
    prj.set_status(j, "finished", dict(particles=N, classes=2))
    sel = prj.new_job("Select", dict(source=j.id), [j], "h2s")
    prj.table(sel, "particles").write(dict(uid=uid[1::2]), movie[1::2])
    prj.consolidate(sel)
    prj.set_status(sel, "finished", dict(particles=len(uid[1::2])))
    for src, want in ((j, h2), (sel, h2[1::2])):
        xj_, s = _run(P, {"particles": src.id})
        assert s["half_sets"] is True               # (the summary said False while the files held them)
        p = read_star(os.path.join(_files(xj_), "particles.star"))["particles"]
        u = p["celUid"].to_numpy(np.int64) if "celUid" in p else None
        want_u = dict(zip(uid if src is j else uid[1::2], want))
        a = np.load(os.path.join(_files(xj_), "particles.cs"))
        got = (p["rlnRandomSubset"].to_numpy(np.int64) - 1).tolist()
        assert sorted(got) == sorted(want.tolist()) and len(a) == len(want)
        if u is not None:
            assert [want_u[x] for x in u] == got
        assert (a["alignments2D/split"].astype(int) == np.asarray(got)).all()


def test_cli_cryosparc_split_is_the_engine_half(tmp_path):
    """CLI: alignments2D/split was the output row's parity - for --subset rows [0, 2, 3] that is 0, 1, 0 while the
    classification's halves were 0, 0, 1 (and by filament for segments)."""
    import torch
    from types import SimpleNamespace
    from celeris import cli
    n = 6
    clf = SimpleNamespace(N=n, cls=torch.zeros(n, dtype=torch.int64), psi=torch.zeros(n), offsets=torch.zeros(n, 2),
                          maxprob=torch.ones(n), nsig=torch.ones(n), loglik=torch.zeros(n),
                          _half=lambda rows: np.asarray([0, 0, 1, 1, 0, 1])[np.asarray(rows)])
    cs = np.zeros(n, dtype=[("uid", "<u8"), ("blob/idx", "<u4")])
    cs["uid"] = np.arange(n) + 10
    src = SimpleNamespace(N=n, cs=cs, apix=1.0, subsetted=True, cs_groups={})
    st = cli.snapshot(clf, [0, 2, 3])
    d = tmp_path
    cli._write_cs_particles(str(d), clf, src, "full", st)
    a = np.load(os.path.join(str(d), "particles.cs"))
    assert a["alignments2D/split"].tolist() == [0, 1, 1]


def test_rewritten_images_streamed_in_chunks(P, tmp_path, monkeypatch):
    """write_images read every selected image of a stack into one array (negated / corrected) before writing it: a
    consolidated stack of 100k 512 px images was a 98 GiB array. It reads, corrects and writes chunk_bytes at a time
    into a stack written in parts; the images are those of one pass, in the same order."""
    from celeris import particlestore as ps
    prj = P["prj"]
    p0 = prj.particles(P["ex"])
    stack = p0["stack"].to_numpy(object)
    sl = p0["slice"].to_numpy(np.int64)[::-1].copy()            # rows in another order than the file's
    stack = stack[::-1].copy()
    sign = -np.ones(len(sl))
    seen = []
    real = ps.read_images

    def spy(path, rows=None, native16=False):
        seen.append(len(rows))
        return real(path, rows, native16)
    monkeypatch.setattr(ps, "read_images", spy)
    outs = {}
    for tag, cb in (("one", 1 << 30), ("chunks", 4 * BOX * BOX * 2)):
        seen.clear()
        st = xj._Stacks(prj, P["ex"], str(tmp_path / tag), False, True)
        path, idx = xj.write_images(prj, st, "stacks_white", stack, sl, sign, None, None, APIX, BOX,
                                    log=lambda *a: None, batch=1, chunk_bytes=cb)
        outs[tag] = np.stack([real(str(tmp_path / tag / p), [i])[0] for p, i in zip(path, idx)])
        if tag == "chunks":
            assert max(seen) == 2 and sum(seen) == len(np.unique(np.stack([stack.astype(str), sl.astype(str)], 1),
                                                                 axis=0))
    np.testing.assert_array_equal(outs["one"], outs["chunks"])
    orig = np.stack([real(prj.abs(s), [i])[0] for s, i in zip(stack, sl)])
    np.testing.assert_allclose(outs["chunks"], -orig, atol=1e-6)


def test_streamed_optics_correction_with_a_chunk_not_a_multiple_of_the_batch(P, tmp_path):
    """The optics correction's group slice ran to a + i + batch, past the chunk's end b: with chunks not a multiple of
    the batch (300 px box: 2,982 images a chunk, batches of 64) the last batch of a chunk held 38 images and got 64
    group ids, and correct_images failed on the default combined export. Every batch takes the groups of its own
    images; the result equals one whole pass."""
    from celeris import particlestore as ps
    from celeris.optics import OpticsFit
    prj = P["prj"]
    p0 = prj.particles(P["ex"])
    n = len(p0)
    assert n >= 5
    stack = p0["stack"].to_numpy(object)
    sl = p0["slice"].to_numpy(np.int64)
    sign = np.ones(n)
    fit = OpticsFit(mag=[[1.002, 0.0], [0.0, 0.999]], odd=[[0.4, -0.2, 0.0, 0.0, 0.1, 0.0], [-0.3, 0.1, 0.0, 0.0, 0.0, 0.2]],
                    even=[0.0] * 8, s_max=1 / (2 * APIX), groups=[0, 1])
    group = (np.arange(n) % 2).astype(np.int64)
    outs = {}
    for tag, cb in (("one", 1 << 30), ("chunks", 4 * BOX * BOX * 3)):    # chunks of 3 images, batches of 2
        st = xj._Stacks(prj, P["ex"], str(tmp_path / tag), False, True)
        path, idx = xj.write_images(prj, st, "stacks_white", stack, sl, sign, fit, group, APIX, BOX,
                                    log=lambda *a: None, batch=2, chunk_bytes=cb)
        outs[tag] = np.stack([ps.read_images(str(tmp_path / tag / p), [i])[0] for p, i in zip(path, idx)])
    np.testing.assert_allclose(outs["one"], outs["chunks"], atol=1e-5)


def test_non_ascii_paths_kept_whole_in_the_cs(tmp_path):
    """The .cs path fields were sized in characters and filled with UTF-8 bytes: under a folder named with non-ASCII
    letters every stack and micrograph path was cut short (the export then failed: 'particle stack ... is not
    there')."""
    d = tmp_path / "研究"
    d.mkdir()
    Q = _project(d)
    j, s = _run(Q, {"particles": Q["ex"].id})
    a = np.load(os.path.join(_files(j), "particles.cs"))
    assert all(x.decode().endswith(".mrcs") and os.path.exists(x.decode()) for x in a["blob/path"])
    mics = {x.decode() for x in a["location/micrograph_path"]}
    assert mics == {Q["prj"].abs(p) for p in Q["prj"].particles(Q["ex"])["mic_path"].unique()}


def test_select_without_rejected_particles(P):
    """A Select that kept every particle, exported with rejected on: the job wrote an empty particles.star and then
    crashed (KeyError 0 / max() of an empty sequence). It is refused when made, and at run time before any file (a
    job made while the Select was still running)."""
    prj, ex, uid, movie = P["prj"], P["ex"], P["uid"], P["movie"]
    sel = prj.new_job("Select", dict(source=ex.id), [ex], "all")
    prj.table(sel, "particles").write(dict(uid=uid), movie)
    prj.table(sel, "rejected").write(dict(uid=uid[:0]), movie[:0])
    prj.consolidate(sel)
    prj.set_status(sel, "running", {})
    j = jobs.new_job(prj, "ExportParticles", {"particles": sel.id}, dict(rejected=True))
    prj.set_status(sel, "finished", dict(particles=N))
    with pytest.raises(ValueError, match="rejected none"):
        xj.run_exportparticles(prj, j, log=lambda *a: None)
    assert not os.path.exists(os.path.join(_files(prj.job(j.id)), "particles.star"))
    with pytest.raises(ValueError, match="rejected no particles"):
        jobs.new_job(prj, "ExportParticles", {"particles": sel.id}, dict(rejected=True))


def test_import_commands_survive_a_space_in_the_path(tmp_path):
    """IMPORT.txt's RELION commands named the star file unquoted (a project folder with a space split it into two
    shell words), and with stacks copy - stack paths relative to the export folder - the text did not say where to run
    them."""
    import shlex
    d = tmp_path / "my data"
    d.mkdir()
    Q = _project(d)
    for st in ({}, dict(stacks="copy")):
        j, s = _run(Q, {"particles": Q["ex"].id}, format="relion", **st)
        r = s["import_steps"]["relion"]
        star = r["file"]
        for c in r["commands"]:
            w = shlex.split(c.split("  #")[0])
            assert star in w, c
        with open(os.path.join(_files(j), "IMPORT.txt"), encoding="utf-8") as f:
            txt = f.read()
        if st:
            assert f"Run the commands in {r['where']}." in txt and os.path.isdir(r["where"])

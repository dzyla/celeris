# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Interoperability round trips judged by content (CPU, ~1-2 min): particles simulated with RELION's documented
conventions (scripts/interop_roundtrip.py: Euler matrix, projection F2D(k) = F3D(A^T k), origin, CTF - from RELION's
documentation and the published methods it names, no Celeris code), imported into Celeris, reconstructed by Celeris,
exported to RELION .star and cryoSPARC .cs, and the map / class averages rebuilt from the exported values by an
independent reconstructor (3D) or by the existing scripts/evaluate_frc.py / evaluate_cs.py (2D). A sign or axis error
anywhere (pose, origin, astigmatism angle, phase shift, hand) lowers the rebuilt map's agreement with the truth; the
oracle's own controls show by how much. Also the MRC header (pixel size, origin) of a map Celeris writes, and of a
mask made from an imported map.

    CELERIS_DEVICE=cpu pytest -q tests/test_interop_roundtrip.py
"""
import os
import sys

import mrcfile
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import interop_roundtrip as ir  # noqa: E402

from celeris import gpu  # noqa: E402
from celeris.star import write_star  # noqa: E402

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

B, APIX, N_MIC, PER = 48, 2.0, 4, 375
KV, CS, Q0 = 300.0, 2.7, 0.1
Q = lambda *a, **k: None                                                   # noqa: E731


def _object(b, seed=1):
    rng = np.random.default_rng(seed)
    c = np.arange(b) - b // 2
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    v = np.zeros((b, b, b))
    k = 0
    while k < 30:
        p = rng.uniform(-15, 15, 3)
        if np.linalg.norm(p) > 15:
            continue
        v += rng.uniform(0.6, 1.2) * np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2)
                                             / (2 * rng.uniform(1.2, 2.0) ** 2))
        k += 1
    return v


def _particles(n, rng):
    """RELION values: poses over the sphere, origins +-10 A, astigmatic CTF (6000 A, any angle), phase 0 / 60 deg."""
    rot, psi = rng.uniform(-180, 180, n), rng.uniform(-180, 180, n)
    tilt = np.degrees(np.arccos(rng.uniform(-1, 1, n)))
    dfu = rng.uniform(8000, 20000, n)
    ctf = np.stack([dfu, dfu - 6000, rng.uniform(0, 180, n), np.where(np.arange(n) % 2, 0.0, 60.0)], 1)
    return rot, tilt, psi, rng.uniform(-10, 10, (n, 2)), ctf


def _write_stacks(d, img):
    os.makedirs(os.path.join(d, "Extract"), exist_ok=True)
    names, mics, xy = [], [], []
    for m in range(N_MIC):
        stack = f"Extract/mic{m:03d}.mrcs"
        with mrcfile.new(os.path.join(d, stack), overwrite=True) as f:
            f.set_data(img[m * PER:(m + 1) * PER])
            f.voxel_size = APIX
        for i in range(PER):
            names.append(f"{i + 1:06d}@{stack}")
            mics.append(f"MotionCorr/mic{m:03d}.mrc")
            xy.append((60.0 + 100 * (i % 38), 60.0 + 100 * (i // 38)))
    return names, mics, np.array(xy)


def _optics(groups=2):
    return pd.DataFrame(dict(rlnOpticsGroupName=[f"opticsGroup{g + 1}" for g in range(groups)],
                             rlnOpticsGroup=list(range(1, groups + 1)), rlnVoltage=[KV] * groups,
                             rlnSphericalAberration=[CS] * groups, rlnAmplitudeContrast=[Q0] * groups,
                             rlnImagePixelSize=[APIX] * groups, rlnImageSize=[B] * groups,
                             rlnImageDimensionality=[2] * groups, rlnMicrographPixelSize=[1.0] * groups))


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("relion"))
    rng = np.random.default_rng(7)
    n = N_MIC * PER
    vol = _object(B)
    rot, tilt, psi, origin, ctf = _particles(n, rng)
    A = ir.relion_matrix(rot, tilt, psi)
    img = ir.simulate_relion(vol, A, origin, ctf, APIX, KV, CS, Q0, noise=0.5, seed=3)
    names, mics, xy = _write_stacks(d, img)
    half = rng.permutation(np.arange(n) % 2)
    df = pd.DataFrame(dict(rlnImageName=names, rlnMicrographName=mics, rlnCoordinateX=xy[:, 0],
                           rlnCoordinateY=xy[:, 1], rlnDefocusU=ctf[:, 0], rlnDefocusV=ctf[:, 1],
                           rlnDefocusAngle=ctf[:, 2], rlnPhaseShift=ctf[:, 3],
                           rlnOpticsGroup=1 + (np.arange(n) // PER) % 2, rlnAngleRot=rot, rlnAngleTilt=tilt,
                           rlnAnglePsi=psi, rlnOriginXAngst=origin[:, 0], rlnOriginYAngst=origin[:, 1],
                           rlnRandomSubset=half + 1))
    star = os.path.join(d, "particles.star")
    write_star(star, dict(optics=_optics(), particles=df))
    orig = ir.read_relion_set(star)
    rebuilt = ir.reconstruct_set(orig)
    return dict(dir=d, star=star, vol=vol, A=A, origin=origin, ctf=ctf, half=half, img=img, names=names,
                mics=mics, xy=xy, orig=orig, rebuilt=rebuilt, rot=rot, tilt=tilt, psi=psi)


def _cc(a, b):
    return ir.masked_cc(a, b, ir.soft_sphere(B, 20, 2))


def test_the_independent_rebuild_tells_right_from_wrong(sim):
    """The oracle: RELION's values rebuild the truth; each single convention error rebuilds something clearly worse."""
    s, vol = sim["orig"], sim["vol"]
    assert np.allclose(s["A"], sim["A"], atol=1e-5) and np.allclose(s["origin_a"], sim["origin"], atol=1e-3)
    right = _cc(sim["rebuilt"], vol)
    outer = ir.compare_maps(sim["rebuilt"], vol, APIX)["fsc_outer"]
    assert right > 0.95 and outer > 0.3, (right, outer)
    rec = lambda A, o, c: ir.reconstruct_relion(s["images"], A, o, c, APIX, KV, CS, Q0)  # noqa: E731
    wrong = dict(origin_sign=rec(s["A"], -s["origin_a"], s["ctf"]),
                 transposed_pose=rec(s["A"].transpose(0, 2, 1), s["origin_a"], s["ctf"]),
                 psi_sign=rec(ir.relion_matrix(sim["rot"], sim["tilt"], -sim["psi"]), s["origin_a"], s["ctf"]),
                 astig_angle_90=rec(s["A"], s["origin_a"], s["ctf"] + [0, 0, 90, 0]),
                 phase_sign=rec(s["A"], s["origin_a"], s["ctf"] * [1, 1, 1, -1]))
    for nm, m in wrong.items():
        c, o = _cc(m, vol), ir.compare_maps(m, vol, APIX)["fsc_outer"]
        assert c < right - 0.1 and o < outer - 0.15, (nm, c, o, right, outer)
    assert _cc(sim["rebuilt"][::-1], vol) < 0.5                              # the hand


@pytest.fixture(scope="module")
def imported(sim, tmp_path_factory):
    from celeris.importparticles import ImportParticlesSettings, import_job, run_import
    from celeris.project import Project
    prj = Project(str(tmp_path_factory.mktemp("prj") / "p"))
    j = import_job(prj, ImportParticlesSettings(path=sim["star"], particle_a=60.0, sym="C1"))
    run_import(prj, j, log=Q)
    j = prj.job(j.id)
    assert prj.summary_of(j).get("poses")
    return prj, j


def _reconstruct(prj, imp):
    from celeris import jobs
    from celeris.maputil import read_mrc
    from celeris.reconstruct import run_reconstruct
    rj = jobs.new_job(prj, "Reconstruct", {"particles": imp.params["particles"], "poses": imp.id}, dict(sharpen=False))
    run_reconstruct(prj, rj, log=Q)
    rj = prj.job(rj.id)
    return rj, read_mrc(rj.find("map_nomask.mrc"))


def test_celeris_reads_relion_poses_ctf_and_hand(sim, imported):
    """Celeris' own reconstruction from the imported .star matches the truth as well as RELION's values do, the right
    hand; the written map says the particles' pixel size and origin 0."""
    prj, imp = imported
    rj, (m, ap) = _reconstruct(prj, imp)
    assert ap == pytest.approx(APIX) and m.shape == (B, B, B)
    c, mirror = _cc(m, sim["vol"]), _cc(m[::-1], sim["vol"])
    assert c > 0.93 and mirror < 0.5, (c, mirror)
    with mrcfile.open(rj.find("map_nomask.mrc"), permissive=True, header_only=True) as f:
        assert float(f.voxel_size.x) == pytest.approx(APIX)
        assert (float(f.header.origin.x), float(f.header.origin.y), float(f.header.origin.z)) == (0.0, 0.0, 0.0)
        assert (int(f.header.mapc), int(f.header.mapr), int(f.header.maps)) == (1, 2, 3)


def _same(orig, exp, rot_deg=0.01, shift_a=1e-3, df_a=0.5):
    d = ir.metadata_diff(orig, exp)
    assert d["missing"] == 0 and d["matched"] == len(orig["names"]), d
    assert d["rotation_deg_max"] < rot_deg and d["shift_a_max"] < shift_a, d
    assert d["defocus_u_a"] < df_a and d["defocus_v_a"] < df_a and d["defocus_angle_deg"] < 0.01, d
    assert d["phase_deg"] < 0.01 and d["apix"] < 1e-4 and d["voltage_kv"] < 1e-3 and d["q0"] < 1e-5, d
    assert d["cs_mm"] < 1e-4 and d["half_same"] == 1.0, d
    return d


def test_relion_export_rebuilds_the_same_map(sim, imported):
    from celeris import export as ex_
    prj, imp = imported
    exp = ir.read_relion_set(ex_.export(prj, imp, "relion"), prj.root)
    d = _same(sim["orig"], exp)
    assert d["image_sign_cc"] > 0.999, d                                     # the same images, the same contrast
    m = ir.reconstruct_set(exp)
    assert _cc(m, sim["rebuilt"]) > 0.999 and _cc(m, sim["vol"]) > 0.95


def test_cryosparc_export_rebuilds_the_same_map(sim, imported):
    from celeris import export as ex_
    prj, imp = imported
    exp = ir.read_cs_set(ex_.export(prj, imp, "cryosparc"), prj.root)
    d = _same(sim["orig"], exp)
    assert d["image_sign_cc"] > 0.999, d
    m = ir.reconstruct_set(exp)
    assert _cc(m, sim["rebuilt"]) > 0.999 and _cc(m, sim["vol"]) > 0.95


def _cs_file(sim, path):
    """The simulated set as cryoSPARC writes it (alignments3D pose = rotation vector of A^T, shift = rlnOrigin in
    pixels; white-protein stacks: blob/sign -1; stacks named .mrc, as cryoSPARC's extractions are)."""
    n = len(sim["names"])
    pose, shift = ir.relion_to_cs_pose(sim["A"], sim["origin"], np.full(n, APIX))
    root = sim["dir"]
    for nm in {x.partition("@")[2] for x in sim["names"]}:
        if not os.path.exists(os.path.join(root, nm[:-1])):
            os.symlink(os.path.basename(nm), os.path.join(root, nm[:-1]))          # Extract/mic000.mrc -> .mrcs
    blen = max(len(nm.partition("@")[2]) for nm in sim["names"]) + 1
    dt = [("uid", "<u8"), ("blob/path", f"S{blen}"), ("blob/idx", "<u4"), ("blob/shape", "<u4", (2,)),
          ("blob/psize_A", "<f4"), ("blob/sign", "<f4"), ("ctf/type", "S8"), ("ctf/exp_group_id", "<u4"),
          ("ctf/accel_kv", "<f4"), ("ctf/cs_mm", "<f4"), ("ctf/amp_contrast", "<f4"), ("ctf/df1_A", "<f4"),
          ("ctf/df2_A", "<f4"), ("ctf/df_angle_rad", "<f4"), ("ctf/phase_shift_rad", "<f4"), ("ctf/scale", "<f4"),
          ("ctf/scale_const", "<f4"), ("ctf/shift_A", "<f4", (2,)), ("ctf/tilt_A", "<f4", (2,)),
          ("ctf/trefoil_A", "<f4", (2,)), ("ctf/tetra_A", "<f4", (4,)), ("ctf/anisomag", "<f4", (4,)),
          ("ctf/bfactor", "<f4"), ("location/micrograph_uid", "<u8"), ("location/exp_group_id", "<u4"),
          ("location/micrograph_path", "S32"), ("location/micrograph_shape", "<u4", (2,)),
          ("location/micrograph_psize_A", "<f4"), ("location/center_x_frac", "<f4"), ("location/center_y_frac", "<f4"),
          ("alignments3D/split", "<u4"), ("alignments3D/shift", "<f4", (2,)), ("alignments3D/pose", "<f4", (3,)),
          ("alignments3D/psize_A", "<f4"), ("alignments3D/class_posterior", "<f4"), ("alignments3D/class", "<u4")]
    a = np.zeros(n, dt)
    a["uid"] = 1000 + np.arange(n)
    a["blob/path"] = [nm.partition("@")[2][:-1].encode() for nm in sim["names"]]
    a["blob/idx"] = [int(nm.partition("@")[0]) - 1 for nm in sim["names"]]
    a["blob/shape"], a["blob/psize_A"], a["blob/sign"] = B, APIX, -1.0
    a["ctf/type"], a["ctf/accel_kv"], a["ctf/cs_mm"], a["ctf/amp_contrast"] = b"imported", KV, CS, Q0
    a["ctf/df1_A"], a["ctf/df2_A"] = sim["ctf"][:, 0], sim["ctf"][:, 1]
    a["ctf/df_angle_rad"], a["ctf/phase_shift_rad"] = np.radians(sim["ctf"][:, 2]), np.radians(sim["ctf"][:, 3])
    a["ctf/scale"], a["ctf/exp_group_id"], a["location/exp_group_id"] = 1.0, 1, 1
    mic = np.array([int(m[-7:-4]) for m in sim["mics"]])
    a["location/micrograph_uid"] = 500 + mic
    a["location/micrograph_path"] = [m.encode() for m in sim["mics"]]
    a["location/micrograph_shape"], a["location/micrograph_psize_A"] = 4096, 1.0
    a["location/center_x_frac"], a["location/center_y_frac"] = sim["xy"][:, 0] / 4096, sim["xy"][:, 1] / 4096
    a["alignments3D/split"], a["alignments3D/pose"], a["alignments3D/shift"] = sim["half"], pose, shift
    a["alignments3D/psize_A"], a["alignments3D/class_posterior"] = APIX, 1.0
    with open(path, "wb") as f:
        np.save(f, a)
    assert os.path.isdir(root)
    return path


def test_cryosparc_import_and_both_exports(sim, tmp_path):
    """A cryoSPARC .cs of the same particles: Celeris reconstructs the truth from it, and both exports of that import
    carry the values back (rebuilt map the same as the original's)."""
    from celeris import export as ex_
    from celeris.importparticles import ImportParticlesSettings, import_job, run_import
    from celeris.project import Project
    cs = _cs_file(sim, os.path.join(sim["dir"], "particles.cs"))
    orig = ir.read_cs_set(cs, sim["dir"])
    assert np.abs(orig["images"] - sim["img"]).max() == 0
    prj = Project(str(tmp_path / "p"))
    j = import_job(prj, ImportParticlesSettings(path=cs, particle_a=60.0, sym="C1"))
    run_import(prj, j, log=Q)
    j = prj.job(j.id)
    _, (m, ap) = _reconstruct(prj, j)
    assert ap == pytest.approx(APIX) and _cc(m, sim["vol"]) > 0.93 and _cc(m[::-1], sim["vol"]) < 0.5
    for fmt, read in (("relion", lambda p: ir.read_relion_set(p, prj.root)),
                      ("cryosparc", lambda p: ir.read_cs_set(p, prj.root))):
        exp = read(ex_.export(prj, j, fmt))
        _same(orig, exp)
        assert _cc(ir.reconstruct_set(exp), sim["rebuilt"]) > 0.999, fmt
    # RELION reads a file named .mrc as one 3D map ("stacks of images in MRC-format should have extension .mrcs"):
    # the export names such stacks n@file.mrc:mrcs, RELION's form, and Celeris reads that form back
    from celeris.star import read_star
    star = ex_.export(prj, j, "relion")
    names = read_star(star)["particles"]["rlnImageName"].astype(str)
    assert names.str.endswith(".mrc:mrcs").all(), names.iloc[0]
    j2 = import_job(prj2 := Project(str(tmp_path / "p2")), ImportParticlesSettings(path=star, particle_a=60.0, sym="C1"))
    run_import(prj2, j2, log=Q)
    _same(orig, ir.read_relion_set(ex_.export(prj2, prj2.job(j2.id), "relion"), prj2.root))


# -- 2D ---------------------------------------------------------------------------------------------------------------

B2, K2, N2 = 48, 3, 900


def _templates(b):
    c = np.arange(b) - b // 2
    yy, xx = np.meshgrid(c, c, indexing="ij")
    g = lambda x0, y0, s: np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * s * s))  # noqa: E731
    return np.stack([g(-6, 0, 3) + 0.8 * g(5, 6, 2.5) + 0.6 * g(4, -8, 2),          # three asymmetric shapes
                     g(0, 8, 3) + g(0, -2, 3) + 0.7 * g(9, -8, 2),
                     g(-8, -6, 2.5) + 0.9 * g(7, 2, 3.5) + 0.5 * g(-3, 9, 2)])


@pytest.fixture(scope="module")
def sim2d(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("relion2d"))
    rng = np.random.default_rng(11)
    refs = _templates(B2)
    cls = np.arange(N2) % K2
    psi = rng.uniform(-180, 180, N2)
    origin = rng.uniform(-8, 8, (N2, 2))
    dfu = rng.uniform(8000, 20000, N2)
    ctf = np.stack([dfu, dfu - 3000, rng.uniform(0, 180, N2), np.zeros(N2)], 1)
    img = ir.simulate_relion_2d(refs, cls, psi, origin, ctf, APIX, KV, CS, Q0, noise=0.5, seed=5)
    os.makedirs(os.path.join(d, "Extract"), exist_ok=True)
    per = N2 // 3
    names, mics, xy = [], [], []
    for m in range(3):
        stack = f"Extract/mic{m:03d}.mrcs"
        with mrcfile.new(os.path.join(d, stack), overwrite=True) as f:
            f.set_data(img[m * per:(m + 1) * per])
            f.voxel_size = APIX
        for i in range(per):
            names.append(f"{i + 1:06d}@{stack}")
            mics.append(f"MotionCorr/mic{m:03d}.mrc")
            xy.append((60.0 + 100 * (i % 38), 60.0 + 100 * (i // 38)))
    xy = np.array(xy)
    base = dict(rlnImageName=names, rlnMicrographName=mics, rlnCoordinateX=xy[:, 0], rlnCoordinateY=xy[:, 1],
                rlnDefocusU=ctf[:, 0], rlnDefocusV=ctf[:, 1], rlnDefocusAngle=ctf[:, 2], rlnOpticsGroup=1)
    truth = os.path.join(d, "truth.star")
    write_star(truth, dict(optics=_optics(1), particles=pd.DataFrame(dict(
        base, rlnAnglePsi=psi, rlnOriginXAngst=origin[:, 0], rlnOriginYAngst=origin[:, 1], rlnClassNumber=cls + 1))))
    plain = os.path.join(d, "particles.star")
    write_star(plain, dict(optics=_optics(1), particles=pd.DataFrame(base)))
    return dict(dir=d, refs=refs, cls=cls, psi=psi, origin=origin, truth=truth, plain=plain, xy=xy, names=names,
                mics=mics)


def _cc2(a, b):
    n = a.shape[-1]
    c = np.arange(n) - n // 2
    yy, xx = np.meshgrid(c, c, indexing="ij")
    return ir.masked_cc(a, b, (np.sqrt(xx * xx + yy * yy) <= 0.4 * n).astype(float))


def test_evaluate_frc_reads_relion_2d_poses(sim2d, tmp_path):
    """scripts/evaluate_frc.py (the 2D yardstick) rebuilds RELION-convention 2D poses into the references; the psi sign
    flipped does not."""
    import evaluate_frc
    _, _, ks, avg = evaluate_frc.rebuild(sim2d["truth"], diameter=80.0, min_n=20, device="cpu", averages=True)
    assert ks == [1, 2, 3]
    for k in ks:
        assert _cc2(avg[k], sim2d["refs"][k - 1]) > 0.9, (k, _cc2(avg[k], sim2d["refs"][k - 1]))
    from celeris.star import read_star
    b = read_star(sim2d["truth"])
    b["particles"]["rlnAnglePsi"] = -b["particles"]["rlnAnglePsi"]
    bad = str(tmp_path / "bad.star")
    write_star(bad, b)
    os.symlink(os.path.join(sim2d["dir"], "Extract"), str(tmp_path / "Extract"))
    _, _, _, avg2 = evaluate_frc.rebuild(bad, diameter=80.0, min_n=20, device="cpu", averages=True)
    assert max(_cc2(avg2[k], sim2d["refs"][k - 1]) for k in ks) < 0.8


def test_2d_exports_rebuild_the_classes(sim2d, tmp_path):
    """A Class2D job's alignments (here: the truth, in Celeris' internal convention - psi = -rlnAnglePsi, shift =
    -origin) exported to RELION and cryoSPARC are rebuilt by evaluate_frc / evaluate_cs into the references."""
    import evaluate_cs
    import evaluate_frc
    from celeris import export as ex_
    from celeris.importparticles import ImportParticlesSettings, import_job, run_import
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    j = import_job(prj, ImportParticlesSettings(path=sim2d["plain"], particle_a=60.0, sym="C1"))
    run_import(prj, j, log=Q)
    ex = prj.job(prj.job(j.id).params["particles"])
    p = prj.particles(ex)
    # rows of the input by position (the import's particle keys): x_a = coordinate x micrograph pixel size (1.0)
    stem = lambda m: os.path.splitext(os.path.basename(m))[0]  # noqa: E731
    key = {(stem(m), round(x, 1), round(y, 1)): i for i, (m, x, y) in
           enumerate(zip(sim2d["mics"], sim2d["xy"][:, 0], sim2d["xy"][:, 1]))}
    row = np.array([key[(stem(m), round(x, 1), round(y, 1))] for m, x, y in zip(p["mic_path"], p["x_a"], p["y_a"])])
    cols = dict(uid=p["uid"].to_numpy(), cls=sim2d["cls"][row].astype(np.int16),
                psi=(-sim2d["psi"][row]).astype(np.float32), shift_x_a=(-sim2d["origin"][row, 0]).astype(np.float32),
                shift_y_a=(-sim2d["origin"][row, 1]).astype(np.float32), maxprob=np.full(len(row), 0.9, np.float32))
    c2 = prj.new_job("Class2D", dict(particles=ex.id, n_classes=K2), [ex], "")
    mv = prj.table(ex, "particles").read(["uid"])
    m = dict(zip(mv["uid"], mv["movie"]))
    prj.table(c2, "particles").write(cols, np.array([m[u] for u in cols["uid"]]))
    prj.set_status(c2, "finished", dict(particles=len(row)))
    c2 = prj.job(c2.id)
    _, _, ks, avg = evaluate_frc.rebuild(ex_.export(prj, c2, "relion"), prj.root, 80.0, 20, device="cpu",
                                         averages=True)
    assert ks == [1, 2, 3] and min(_cc2(avg[k], sim2d["refs"][k - 1]) for k in ks) > 0.9
    e = evaluate_cs.evaluate(ex_.export(prj, c2, "cryosparc"), 1000, 80.0, 0, prj.root, dev="cpu", averages=True)
    assert sorted(e["averages"]) == [0, 1, 2]
    assert min(_cc2(e["averages"][k], sim2d["refs"][k]) for k in range(K2)) > 0.9


def test_celeris_2d_classes_rebuilt_from_its_star(sim2d, tmp_path):
    """Celeris' 2D classification of the particles, written as particles.star + classes.mrcs (cli.write_outputs):
    evaluate_frc's rebuild from the written poses is Celeris' own class images."""
    import evaluate_frc
    from celeris.cli import write_outputs
    from celeris.engine import Classifier2D, Params
    from celeris.sources import open_source
    src = open_source(sim2d["plain"])
    clf = Classifier2D(src, Params(n_classes=K2, diameter_a=80.0, max_res_a=8.0, seed=1, polarity=1),
                       devices=[gpu.default()], log=Q)
    clf.run()
    out = str(tmp_path / "c2d")
    write_outputs(out, clf, src, sim2d["plain"])
    with mrcfile.open(os.path.join(out, "classes.mrcs"), permissive=True) as f:
        cls_img, cls_apix = np.asarray(f.data, np.float32), float(f.voxel_size.x)
    os.symlink(os.path.join(sim2d["dir"], "Extract"), os.path.join(out, "Extract"))
    _, pops, ks, avg = evaluate_frc.rebuild(os.path.join(out, "particles.star"), out, 80.0, 50, device="cpu",
                                            averages=True)
    assert len(ks) >= 2
    for k in ks:
        assert ir._cc_resampled(avg[k], cls_img[k - 1], APIX, cls_apix, 80.0) > 0.9, k
        assert ir._cc_resampled(avg[k][:, ::-1], cls_img[k - 1], APIX, cls_apix, 80.0) < 0.8, k


# -- maps -------------------------------------------------------------------------------------------------------------

def test_map_header_pixel_size_and_origin(tmp_path):
    """write_mrc / read_mrc: pixel size and origin kept, data (z, y, x) as given; a file whose axes are (y, x, z)
    (MAPC 2, MAPR 1, MAPS 3) is read back the same."""
    from celeris.maputil import mrc_origin, read_mrc, write_mrc
    v = np.random.default_rng(0).normal(size=(20, 22, 24)).astype(np.float32)
    p = write_mrc(str(tmp_path / "a.mrc"), v, 1.37, origin_a=(10.5, -3.0, 7.25))
    w, ap = read_mrc(p)
    assert ap == pytest.approx(1.37) and np.array_equal(w, v)
    assert mrc_origin(p, ap) == pytest.approx((10.5, -3.0, 7.25))
    with mrcfile.new(str(tmp_path / "b.mrc")) as f:          # the file's sections = z, rows = x, columns = y
        f.set_data(np.ascontiguousarray(v.transpose(0, 2, 1)))
        f.header.mapc, f.header.mapr, f.header.maps = 2, 1, 3
        f.voxel_size = 1.37
    w, ap = read_mrc(str(tmp_path / "b.mrc"))
    assert np.array_equal(w, v)


def test_maps_made_from_an_imported_map_keep_its_frame(tmp_path):
    """ImportMap keeps a map's origin (a model in its frame fits: ModelValidate places atoms by the map file's
    origin). A map or mask made from it on the same grid - MaskCreate's mask, Sharpen's sharpened map, local
    resolution and mask, DensityModify's maps - must say the same origin and pixel size: written with origin 0 they
    open apart from it in any viewer, and a model checked against them is shifted by the origin."""
    from celeris import jobs
    from celeris.denmod import run_density_modify
    from celeris.importmap import ImportMapSettings, import_map_job, run_import_map
    from celeris.maputil import mrc_origin, write_mrc
    from celeris.masking import run_mask
    from celeris.project import Project
    from celeris.sharpen import run_sharpen
    ap, org = 1.6, (32.0, -16.0, 48.0)
    vol = _object(B).astype(np.float32)
    rng = np.random.default_rng(2)
    paths = {}
    for nm, v in (("map", vol), ("half1", vol + 0.05 * rng.normal(size=vol.shape)),
                  ("half2", vol + 0.05 * rng.normal(size=vol.shape))):
        paths[nm] = write_mrc(str(tmp_path / f"emd_{nm}.mrc"), np.asarray(v, np.float32), ap, origin_a=org)
    prj = Project(str(tmp_path / "p"))
    j = import_map_job(prj, ImportMapSettings(path=paths["map"], half1=paths["half1"], half2=paths["half2"]))
    run_import_map(prj, j, log=Q)
    j = prj.job(j.id)
    assert mrc_origin(j.find("map.mrc"), ap) == pytest.approx(org)
    made = {}
    mj = jobs.new_job(prj, "MaskCreate", {"map": j.id}, {})
    run_mask(prj, mj, log=Q)
    made["MaskCreate"] = (prj.job(mj.id), ("mask.mrc",))
    sj = jobs.new_job(prj, "Sharpen", {"refine": j.id}, dict(local_res=True, local="model_free"))
    run_sharpen(prj, sj, log=Q)
    made["Sharpen"] = (prj.job(sj.id), ("sharpened.mrc", "sharpened_masked.mrc", "mask.mrc", "localres.mrc"))
    optional = ("sharpened_local.mrc", "local_b.mrc", "localres_filtered.mrc")    # (made when the maps allow it)
    dj = jobs.new_job(prj, "DensityModify", {"maps": j.id}, {})
    run_density_modify(prj, dj, log=Q)
    made["DensityModify"] = (prj.job(dj.id), ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc"))
    wrong = []
    for typ, (job, files) in made.items():
        for f in files + (optional if typ == "Sharpen" else ()):
            p = job.find(f)
            if not p:
                assert f in optional, (typ, f, "not written")
                continue
            with mrcfile.open(p, permissive=True, header_only=True) as fh:
                assert float(fh.voxel_size.x) == pytest.approx(ap), (typ, f)
            if mrc_origin(p, ap) != pytest.approx(org):
                wrong.append((typ, f, mrc_origin(p, ap)))
    assert not wrong, wrong

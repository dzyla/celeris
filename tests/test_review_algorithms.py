# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Single-particle and map-tool regression tests (no GPU): every test here failed before its fix.

    CELERIS_DEVICE=cpu pytest -q tests/test_review_algorithms.py
"""
import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch

from celeris import export as ex_
from celeris import picking as pk
from celeris.class3d import Class3DSettings, class3d_job, run_class3d
from celeris.sources import RelionSource
from celeris.star import read_star, write_star
from test_wpe_interop import N_MIC, PER, _imported, _relion_set


def test_ctfrefine_exposure_groups_are_not_relion_optics_groups(tmp_path):
    """A CtfRefine table's optics_group is the exposure group, an index from 0 into its odd terms (polish._groups_of):
    written as rlnOpticsGroup it made an optics table with group 0, which RELION does not read (groups start at 1) and
    hid an imported set's own groups."""
    for groups, want in ((1, {1}), (2, {1, 2})):
        star, _ = _relion_set(str(tmp_path / f"relion{groups}"), poses=False, groups=groups, phase=False)
        prj, imp, ex = _imported(tmp_path, star, f"prj{groups}")
        tab = prj.table(ex, "particles").read()
        cols = {k: v for k, v in tab.items() if k != "movie"}
        cols["optics_group"] = np.zeros(len(tab["uid"]), np.int16)
        j = prj.new_job("CtfRefine", dict(particles=ex.id, micrographs=ex.params["micrographs"], box=ex.params["box"],
                                          out_apix=ex.params["out_apix"], box_a_used=ex.params["box_a_used"],
                                          particle_a=ex.params["particle_a"]), [ex], "")
        prj.table(j, "particles").write(cols, tab["movie"])
        with prj._db() as c:
            c.execute("INSERT OR REPLACE INTO chunks SELECT ?, movie_id, table_path, stack_path, n, box, apix, 0 FROM "
                      "chunks WHERE job_id=?", (j.id, ex.id))
        prj.set_status(j, "finished", dict(particles=len(tab["uid"])))
        b = read_star(ex_.export(prj, prj.job(j.id), "relion"))
        assert set(b["particles"]["rlnOpticsGroup"].astype(int)) == want
        assert set(b["optics"]["rlnOpticsGroup"].astype(int)) == want
        cs = np.load(ex_.export(prj, prj.job(j.id), "cryosparc"))
        assert set(cs["ctf/exp_group_id"].astype(int)) == want


def _class3d(prj, imp, ex):
    s = Class3DSettings(n_classes=2, n_iter=1, res_a=12.0, sharpen=False, local_res=False, diameter_a=40, scratch="off")
    return run_class3d(prj, class3d_job(prj, ex, imp, None, s), log=lambda *a, **k: None)


def _set_with(tmp_path, name, edit):
    star, _ = _relion_set(str(tmp_path / (name + "_r")), poses=True, groups=1, phase=False)
    b = read_star(star)
    edit(b)
    write_star(star, b)
    return _imported(tmp_path, star, name)


def test_poses_all_in_one_half_set_are_split_again(tmp_path):
    """Imported poses with every rlnRandomSubset 1 (one half of a RELION run): Class3D stopped with "probability tensor
    contains inf, nan" in its k-means (nothing in half 2, so a zero consensus), and a Reconstruct reported 96 A."""
    prj, imp, ex = _set_with(tmp_path, "onehalf", lambda b: b["particles"].__setitem__("rlnRandomSubset", 1))
    assert sum(t["particles"] for t in _class3d(prj, imp, ex)["class_table"]) == N_MIC * PER


def test_class3d_of_one_particle_says_so(tmp_path):
    """One particle: a clear error, not the k-means' "probability tensor contains inf, nan"."""
    def one(b):
        b["particles"] = b["particles"].iloc[:1].reset_index(drop=True)
    prj, imp, ex = _set_with(tmp_path, "one", one)
    with pytest.raises(ValueError, match="at least 2 particles"):
        _class3d(prj, imp, ex)


def test_template_rotation_keeps_the_centre_pixel():
    """Templates turn about their centre pixel b // 2: a point 2 px right of it goes to exactly 2 px away at 90, 180 and
    270 deg (about the grid's centre (b - 1) / 2 it went to (-3, 0), (-1, -3), (2, -1))."""
    t = torch.zeros(1, 32, 32)
    t[0, 16, 18] = 1
    got = []
    for a in (0.0, 90.0, 180.0, 270.0):
        r = pk._rotate2d(t, torch.tensor([a]))[0]
        i = int(r.argmax())
        got.append((i // 32 - 16, i % 32 - 16))
        assert float(r.max()) > 0.99
    assert got == [(0, 2), (-2, 0), (0, -2), (2, 0)]


def test_template_picks_land_on_the_particles():
    """An asymmetric template in four orientations on a micrograph: the picks within a quarter working pixel of the
    particles on average (the off-centre rotation, 4 A working pixels: mean 3.28 A; 4.0 A at 90 / 270 deg, 5.6 A at
    180 deg; about the centre pixel 0.07 A)."""
    box, apix, d = 64, 2.0, 80.0
    r = (torch.arange(box) - box // 2).float()
    y, x = torch.meshgrid(r, r, indexing="ij")
    blob = lambda cx, cy, s: torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))      # noqa: E731
    tpl = blob(-6, 0, 3.0) + 0.7 * blob(5, 7, 3.0) + 0.5 * blob(7, -8, 2.5)
    n = 512
    mic = torch.randn(n, n, generator=torch.Generator().manual_seed(0)) * 0.05
    truth = []
    for i, py in enumerate(range(80, n - 60, 88)):
        for j, px in enumerate(range(80, n - 60, 88)):
            k = (i + j) % 4
            # k x 90 deg about pixel box // 2: rot90 turns about (box - 1) / 2, so roll the centre back onto box // 2
            o = torch.rot90(tpl, k).roll(((k in (1, 2)) * 1, (k in (2, 3)) * 1), (0, 1))
            mic[py - box // 2:py + box // 2, px - box // 2:px + box // 2] += o
            truth.append((px * apix, py * apix))
    truth = np.array(truth)
    c = pk.template_candidates(mic, apix, d, tpl[None].numpy(), apix, dark=False, angle_step=90.0)
    m, _ = pk.match(c.xy_a, truth, 0.3 * d)
    from scipy.spatial import cKDTree
    dist = cKDTree(truth).query(c.xy_a[m])[0]
    assert m.sum() >= 0.9 * len(truth)
    wa = apix * 512 / (2 * round(512 * apix / (d / 20) / 2))
    assert float(np.mean(dist)) < 0.25 * wa, (float(np.mean(dist)), wa)


def test_relion30_pixel_size_from_detector_and_magnification(tmp_path):
    """RELION 3.0 particles have no rlnImagePixelSize: rlnDetectorPixelSize is in microns, the pixel size is
    rlnDetectorPixelSize x 10000 / rlnMagnification (5 um at 50,000 x is 1 A, not 5 A)."""
    d = tmp_path / "r30"
    d.mkdir()
    with mrcfile.new(str(d / "s.mrcs")) as f:
        f.set_data(np.zeros((2, 16, 16), np.float32))
        f.voxel_size = 3.0                          # (a stale header: the star file decides)
    df = pd.DataFrame(dict(rlnImageName=["000001@s.mrcs", "000002@s.mrcs"], rlnMagnification=[50000.0, 50000.0],
                           rlnDetectorPixelSize=[5.0, 5.0], rlnDefocusU=[1e4, 1e4], rlnDefocusV=[1e4, 1e4],
                           rlnDefocusAngle=[0.0, 0.0], rlnVoltage=[300.0, 300.0], rlnSphericalAberration=[2.7, 2.7],
                           rlnAmplitudeContrast=[0.1, 0.1], rlnOriginX=[2.0, -2.0], rlnOriginY=[0.0, 0.0],
                           rlnAngleRot=[0.0, 0.0], rlnAngleTilt=[0.0, 0.0], rlnAnglePsi=[0.0, 0.0]))
    write_star(str(d / "p.star"), {"images": df})
    src = RelionSource(str(d / "p.star"))
    assert abs(src.apix - 1.0) < 1e-6
    assert abs(src.poses()["shift_x_a"][0] + 2.0) < 1e-6


def _isac_session(tmp_path, labels):
    from celeris.session import Result, Session
    s = Session(str(tmp_path / "s"), log=lambda *a: None)
    n, K = len(labels), int(max(labels)) + 1
    r = Result(name="g", kind="isac", idx=np.arange(n), images=np.zeros((K, 8, 8), np.float32),
               pops=np.bincount(np.maximum(labels, 0), minlength=K), conf=np.ones(K), res_a=np.full(K, np.nan),
               labels=np.asarray(labels), psi=np.full(n, 30.0), offsets=np.zeros((n, 2)), maxprob=np.ones(n),
               loglik=np.zeros(n), good=np.ones(K, bool))
    s.results["g"] = r
    return s


def test_session_class_numbers_start_at_1(tmp_path, monkeypatch):
    """Session.abinitio's classes and deep2D / multi-seed stability's good_classes are 1-based: 0 was taken as the
    last class (numpy's index -1) and -1 as the one before it, an initial model of the wrong classes. Refused as
    Session.select refuses them."""
    from celeris import abinitio as ab
    from celeris import stability
    s = _isac_session(tmp_path, [0, 1, 2, 0, 1, 2])
    s.clf = object()
    seen = {}
    monkeypatch.setattr(ab, "run", lambda clf, r, out, prm, classes=None, **kw: seen.update(c=classes) or {})
    with pytest.raises(ValueError, match="start at 1"):
        s.abinitio("m", "g", classes=[0])
    assert "c" not in seen

    class _Clf:
        _auto_hard = _auto_prior = True

        def run(self, **kw):
            pass
    monkeypatch.setattr(stability, "class_table", lambda clf, d, t: (pd.DataFrame(dict(x=np.zeros(4))), None))
    monkeypatch.setattr(stability, "learn_standard", lambda *a, **k: (_ for _ in ()).throw(AssertionError("taken")))
    with pytest.raises(ValueError, match="start at 1"):
        stability.run_seeds(_Clf(), np.arange(10), 4, [0], 100.0, good_classes=[0, 2])


def test_session_export_leaves_out_particles_of_no_group(tmp_path, monkeypatch):
    """An ISAC result's particles no stable group took (label -1) were written as class 1 at a zero pose in the
    'ambiguous' set (np.maximum(labels, 0)). RELION / cryoSPARC files have no 'no class' value: they are left out
    and counted."""
    from celeris import cli
    s = _isac_session(tmp_path, [0, 1, -1, 0, -1, 1])

    class _Src:
        kind = "relion"
    s.src, s.clf, s.path = _Src(), object(), "x.star"
    got = {}
    monkeypatch.setattr(cli, "write_relion_particles", lambda outdir, clf, src, st, fn: got.__setitem__(fn, st))
    s.results["g"].good = np.array([True, False])
    out = s.export("g", str(tmp_path / "e"))
    assert all((st["cls"] >= 0).all() for st in got.values()), got
    assert sorted(np.concatenate([st["idx"] for st in got.values()]).tolist()) == [0, 1, 3, 5]
    assert out["unassigned_not_written"] == {"ambiguous": 2}

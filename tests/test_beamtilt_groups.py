# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Beam-tilt (exposure) groups (beamtilt.py): EPU_beamtiltclasses' rule on EPU names, beam-shift clustering of synthetic
EPU .xml positions, RELION optics groups / beam-tilt classes read from a .star and matched to movies, the Import job's
groups and figure, ImportParticles' groups, RELION beam tilt <-> our odd terms, and - on simulated particles of two
groups with known beam tilt - the per-group fit (optics.refine_optics) and a CtfRefine job taking the groups from an
Import job's RELION star, its fits recovering each group's tilt and the export writing them back as optics groups.

    CELERIS_DEVICE=cpu pytest -q tests/test_beamtilt_groups.py
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from celeris import beamtilt as bt
from celeris import gpu
from celeris import optics as op
from celeris.engine import Optics
from celeris.project import Project
from celeris.star import write_star

sys.path.insert(0, os.path.dirname(__file__))

OPTICS = Optics(300.0, 2.7, 0.1)
# a 4-shot template (EPU's third number) at four beam-shift positions; holes on a grid
TEMPLATE = {"1149084": (-0.6, -0.6), "1149087": (0.6, -0.6), "1149090": (0.6, 0.6), "1149093": (-0.6, 0.6)}


def _epu_name(hole, cls, k, prefix=""):
    a = int(cls) - 2
    return f"{prefix}FoilHole_{hole}_Data_{a}_{cls}_20240101_{162631 + k:06d}_fractions.tiff"


def _epu_movies(d, n_holes=6, xml=True, noise=0.01, prefix=""):
    """EPU-named movie files (a few bytes) and, beside them, EPU .xml files with each shot's beam shift."""
    os.makedirs(d, exist_ok=True)
    g = np.random.default_rng(0)
    paths, truth = [], []
    for h in range(n_holes):
        for k, (cls, (x, y)) in enumerate(TEMPLATE.items()):
            p = os.path.join(d, _epu_name(2104553 + h, cls, 10 * h + k, prefix))
            with open(p, "wb") as f:
                f.write(np.random.default_rng(len(paths)).bytes(256))
            if xml:
                stem = p[:-len("_fractions.tiff")]
                with open(stem + ".xml", "w", encoding="utf-8") as f:
                    f.write(f'<MicroscopeImage><BeamShift xmlns:a="http://schemas.datacontract.org/2004/07/Fei.Types">'
                            f"<a:_x>{x + g.normal(0, noise):.5f}</a:_x><a:_y>{y + g.normal(0, noise):.5f}</a:_y>"
                            f"</BeamShift></MicroscopeImage>")
            paths.append(p)
            truth.append(cls)
    return paths, np.array(truth)


def test_epu_class_rule():
    """The third number of FoilHole_<hole>_Data_<a>_<b>: also behind a date prefix (as in some facilities' file names) or
    a folder with digits, where taking the third run of digits of the whole name would not; non-EPU names: None."""
    n = "FoilHole_10218182_Data_10216707_10216709_20231010_225333_fractions.tiff"
    assert bt.epu_class(n) == "10216709"
    assert bt.epu_class("2024_01_01_sample_" + n) == "10216709"
    assert bt.epu_class("/data/MotionCorr/job002/Movies/" + n.replace(".tiff", ".mrc")) == "10216709"
    assert bt.epu_class("12345678901234567890_" + n) == "10216709"          # cryoSPARC's uid prefix
    assert bt.epu_class("mic_0001.tif") is None and bt.epu_class("grid1_0001_fractions.tiff") is None
    assert bt.normal_stem("/x/FoilHole_1_Data_2_3_4_5_fractions.tiff") == bt.normal_stem("MotionCorr/FoilHole_1_Data_2_3_4_5.mrc")


def test_epu_names_and_beam_shifts_give_the_same_classes(tmp_path):
    """24 EPU movies of a 4-shot template: the names give the 4 classes; the beam shifts in their .xml, clustered,
    give the same partition; auto takes the names (and reads the shifts for the figure)."""
    paths, truth = _epu_movies(str(tmp_path / "Data"))
    r = bt.assign(paths, "epu_name")
    assert r["method"] == "epu_name" and len(r["names"]) == 4
    assert all(r["names"][g] == c for g, c in zip(r["group"], truth))
    s = bt.assign(paths, "beam_shift")
    assert s["method"] == "beam_shift" and len(s["names"]) == 4
    pairs = set(zip(s["group"].tolist(), r["group"].tolist()))
    assert len(pairs) == 4                                         # one-to-one: the same classes
    a = bt.assign(paths, "auto")
    assert a["method"] == "epu_name" and np.isfinite(a["shift"]).all()
    k = bt.assign(paths, "beam_shift", n_groups=2)                 # a given number of groups
    assert len(k["names"]) == 2
    assert bt.assign(paths, "none")["names"] == ["1"]


def test_auto_without_epu_names_clusters_beam_shifts(tmp_path):
    d = tmp_path / "serialem"
    d.mkdir()
    paths = []
    for i in range(30):
        p = d / f"mov_{i:03d}.tif"
        p.write_bytes(b"x")
        x, y = [(-1.0, 0.0), (0.0, 1.0), (1.0, 0.0)][i % 3]
        (d / f"mov_{i:03d}.tif.mdoc").write_text(f"ImageShift = {x + 0.01 * (i % 5):.3f} {y:.3f}\n", encoding="utf-8")
        paths.append(str(p))
    r = bt.assign(paths, "auto")
    assert r["method"] == "beam_shift" and len(r["names"]) == 3
    assert all(len(np.unique(r["group"][q::3])) == 1 for q in range(3))
    bare = [str(tmp_path / f"m{i}.tif") for i in range(4)]
    assert bt.assign(bare, "auto")["method"] == "none"


def test_multi_hole_pattern_clusters():
    """A 3 x 3-hole x 4-shot pattern (36 positions, noise 5 % of the shot spacing): the spanning tree's gap finds all
    36 (k-means' tight-cluster rule alone stopped at 28); uniformly spread shifts have no gap; a given number wins."""
    g = np.random.default_rng(0)
    pos = np.array([(hx * 2 + sx, hy * 2 + sy) for hx in (-1, 0, 1) for hy in (-1, 0, 1)
                    for sx, sy in ((-.3, -.3), (.3, -.3), (.3, .3), (-.3, .3))])
    X = np.repeat(pos, 40, 0) + g.normal(0, 0.03, (len(pos) * 40, 2))
    lab, c = bt.kmeans(X)
    assert len(c) == 36
    truth = np.repeat(np.arange(36), 40)
    assert len(set(zip(lab.tolist(), truth.tolist()))) == 36
    assert bt.gap_clusters(g.uniform(-1, 1, (1500, 2))) is None
    assert len(bt.kmeans(X, 9)[1]) == 9


def _micrographs_star(path, names, groups, tilts, version="3.1"):
    """A RELION micrographs.star of these movie names with optics groups (3.1+: optics table with rlnBeamTiltX / Y and
    a trefoil in rlnOddZernike) or 3.0's rlnBeamTiltClass with the beam tilt per row."""
    rows = pd.DataFrame(dict(rlnMicrographName=[f"MotionCorr/job002/Movies/{os.path.basename(n).replace('.tiff', '.mrc')}"
                                                for n in names], rlnDefocusU=15000.0, rlnDefocusV=14000.0))
    if version == "3.0":
        rows["rlnBeamTiltClass"] = np.asarray(groups) + 1
        rows["rlnBeamTiltX"] = [tilts[g][0] for g in groups]
        rows["rlnBeamTiltY"] = [tilts[g][1] for g in groups]
        write_star(path, {"micrographs": rows})
        return path
    rows["rlnOpticsGroup"] = np.asarray(groups) + 1
    G = len(tilts)
    optics = pd.DataFrame(dict(rlnOpticsGroupName=[f"shot{g + 1}" for g in range(G)], rlnOpticsGroup=np.arange(1, G + 1),
                               rlnVoltage=300.0, rlnSphericalAberration=2.7, rlnAmplitudeContrast=0.1,
                               rlnMicrographPixelSize=0.8, rlnBeamTiltX=[t[0] for t in tilts],
                               rlnBeamTiltY=[t[1] for t in tilts],
                               rlnOddZernike=[f"[0,0,{0.01 * (g + 1)},0,0,{-0.02 * (g + 1)}]" for g in range(G)]))
    write_star(path, dict(optics=optics, micrographs=rows))
    return path


@pytest.mark.parametrize("version", ["3.1", "3.0"])
def test_relion_groups_read_and_matched(tmp_path, version):
    paths, truth = _epu_movies(str(tmp_path / "Data"), xml=False)
    grp = np.array([list(TEMPLATE).index(c) % 2 for c in truth])            # two groups
    star = _micrographs_star(str(tmp_path / "micrographs.star"), paths, grp, [(0.3, -0.2), (-0.25, 0.4)], version)
    r = bt.read_relion(star)
    assert len(r["names"]) == 2 and r["column"] == ("rlnBeamTiltClass" if version == "3.0" else "rlnOpticsGroup")
    a = bt.assign(paths[:-2], "relion", optics_star=star)                   # (movies matched by stem: .tiff vs .mrc)
    assert a["method"] == "relion" and not a.get("unmatched")
    first = r["names"][0]
    assert a["optics"][a["names"].index(first)]["rlnBeamTiltX"] == pytest.approx(0.3)
    assert all((a["names"][g] == first) == (q == 0) for g, q in zip(a["group"], grp[:-2]))
    if version == "3.1":
        assert "rlnOddZernike" in a["optics"][0]


def test_import_job_groups_figure_and_late_movies(tmp_path):
    """The Import job: groups in exposure_groups.json, the figure (with its plot.json), the summary's numbers and the
    page's data; a movie added later (a live session) is placed by the same rule; relion from an optics_star."""
    from celeris import jobview
    from celeris.moviejobs import ImportSettings, import_job
    paths, truth = _epu_movies(str(tmp_path / "Data"))
    late = paths.pop()
    os.rename(late, late + ".later")
    prj = Project(str(tmp_path / "prj"))
    j = import_job(prj, ImportSettings(movies=str(tmp_path / "Data")))
    s = prj.summary_of(j)
    assert s["beam_tilt_groups"] == 4 and s["beam_tilt_method"] == "epu_name"
    doc = bt.load(prj, j)
    assert sorted(doc["names"]) == sorted(TEMPLATE) and sum(doc["counts"]) == len(paths)
    fig = prj.job(j).find("exposure_groups.png")
    assert fig and os.path.exists(fig.replace(".png", ".plot.json"))
    spec = json.load(open(fig.replace(".png", ".plot.json"), encoding="utf-8"))
    assert spec["panels"][0]["scatter"]                            # the positions, one series per group
    info = jobview.import_info(prj, j)
    assert len(info["beam_tilt"]["groups"]) == 4 and info["beam_tilt"]["shifts"] == len(paths)
    mv = prj.movies(j)
    r = bt.movie_groups(prj, mv["id"])
    assert len(r["names"]) == 4
    os.rename(late + ".later", late)
    prj.import_movies([late], job=prj.job(j), live=True)          # added later: placed by its name
    m = prj.movies(j)
    r = bt.movie_groups(prj, m["id"])
    i = int(np.flatnonzero(m["path"].to_numpy() == os.path.abspath(late))[0])
    assert r["names"][r["group"][i]] == truth[-1]
    # relion: the star's groups and beam tilt
    grp = np.array([list(TEMPLATE).index(c) % 2 for c in truth])
    star = _micrographs_star(str(tmp_path / "micrographs.star"), paths + [late], grp, [(0.3, -0.2), (-0.25, 0.4)])
    prj2 = Project(str(tmp_path / "prj2"))
    j2 = import_job(prj2, ImportSettings(movies=str(tmp_path / "Data"), beam_tilt_groups="relion", optics_star=star))
    s2 = prj2.summary_of(j2)
    assert s2["beam_tilt_groups"] == 2 and s2["beam_tilt_method"] == "relion"
    r2 = bt.movie_groups(prj2, prj2.movies(j2)["id"])
    assert sorted(r2["names"]) == ["shot1", "shot2"] and r2["optics"][0]["rlnBeamTiltX"] in (0.3, -0.25)
    with pytest.raises(ValueError):
        import_job(Project(str(tmp_path / "prj3")), ImportSettings(movies=str(tmp_path / "Data"), beam_tilt_groups="relion"))


def test_old_import_jobs_have_no_groups(tmp_path):
    """An Import job made without groups (before them, or by an imported particle set): movie_groups says None, so
    CtfRefine falls back to the beam shifts as before."""
    paths, _ = _epu_movies(str(tmp_path / "Data"), xml=False)
    prj = Project(str(tmp_path / "prj"))
    j = prj.import_movies(paths)
    assert bt.load(prj, j) is None and bt.movie_groups(prj, prj.movies(j)["id"]) is None
    pg = bt.particle_groups(prj, None, np.zeros(3, np.int64), prj.movies(j)["id"].to_numpy()[:3], "import")
    assert pg["names"] == ["1"]
    # auto (and epu_name) read the EPU names of such movies before the beam shifts: the same classes the Import rule gives
    ids = prj.movies(j)["id"].to_numpy()
    want = [bt.epu_class(p) for p in paths]
    for mode in ("auto", "epu_name"):
        pg = bt.particle_groups(prj, None, np.zeros(len(ids), np.int64), ids, mode)
        assert "EPU" in pg["source"] and len(pg["names"]) == len(set(want)) >= 2
        assert [pg["names"][g] for g in pg["group"]] == want


def test_relion_odd_values_round_trip():
    """odd_from_relion inverts export.relion_odd_values (magnification 1): coma and trefoil back."""
    from celeris.export import relion_odd_values
    s_max = 1 / 3.0
    odd = [0.0, 0.0, 0.8, -0.5, 0.3, -0.2]
    fit = op.OpticsFit(mag=np.eye(2).tolist(), odd=[odd], even=[0.0] * 8, s_max=s_max)
    tx, ty, tc, ts = relion_odd_values(fit, 0, OPTICS)
    back = op.odd_from_relion(dict(rlnBeamTiltX=tx, rlnBeamTiltY=ty, rlnOddZernike=f"[0,0,{ts},0,0,{tc}]"), OPTICS, s_max)
    np.testing.assert_allclose(back[2:], odd[2:], atol=1e-6)
    assert op.odd_from_relion({}, OPTICS, s_max) is None
    # a coma Zernike Z(3,1) is coma (3 s^3) plus a shift (-2 s)
    c = op.odd_from_relion(dict(rlnOddZernike="[0,0,0,0,0.5,0]"), OPTICS, s_max)
    assert c[2] == pytest.approx(1.5 * s_max ** 3) and c[0] == pytest.approx(-1.0 * s_max)


def test_import_particles_epu_groups(tmp_path):
    """ImportParticles on a RELION set of EPU micrographs with one optics group: auto makes EPU_beamtiltclasses'
    groups (the optics group column, the optics rows named by class); input keeps the one group."""
    from celeris.importparticles import import_particles
    from test_import_formats import _relion_set
    root = str(tmp_path / "relion")
    path, imgs, parts = _relion_set(root, n_mic=4, per=5)
    txt = open(path, encoding="utf-8").read()
    names = {}
    for m in range(4):
        cls = list(TEMPLATE)[m % 2]
        names[m] = _epu_name(2104553 + m, cls, m).replace(".tiff", ".mrc")
        txt = txt.replace(f"MotionCorr/job002/Movies/mic{m:03d}.mrc", f"MotionCorr/job002/Movies/{names[m]}")
    open(path, "w", encoding="utf-8").write(txt)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, path, particle_a=40, beam_tilt_groups="auto", log=lambda *a: None))
    p = prj.particles(ex)
    assert sorted(np.unique(p["optics_group"].astype(int))) == [1, 2]
    rows = ex.params["optics_groups"]
    assert sorted(r["rlnOpticsGroupName"] for r in rows) == sorted(list(TEMPLATE)[:2])
    pg = bt.particle_groups(prj, ex, p["uid"].to_numpy(), p["movie_id"].to_numpy())
    assert len(pg["names"]) == 2 and pg["source"] == "the particles' optics groups"
    from celeris.export import relion_particle_blocks
    b = relion_particle_blocks(prj, ex)
    assert len(b["optics"]) == 2 and set(b["particles"]["rlnOpticsGroup"]) == {1, 2}
    prj2 = Project(str(tmp_path / "prj2"))
    ex2 = prj2.job(import_particles(prj2, path, particle_a=40, beam_tilt_groups="input", log=lambda *a: None))
    assert "optics_group" not in prj2.particles(ex2)


# --------------------------------------------------------------------------------------------- the fits
B, APIX = 64, 1.2
TILTS = np.array([[0.5, -0.3], [-0.4, 0.35]])        # mrad, per group (in the fit's sign)


def _atoms(n=400, seed=3):
    g = np.random.default_rng(seed)
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    v = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (4 * n, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:n] * 20
    for cx, cy, cz in pts:
        v += torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * 0.8 ** 2))
    return v


def _odd_of(tilt_mrad, s_max):
    coma = 2 * math.pi * OPTICS.cs_mm * 1e7 * OPTICS.wavelength ** 2 * s_max ** 3
    return [0.0, 0.0, coma * tilt_mrad[0] * 1e-3, coma * tilt_mrad[1] * 1e-3, 0.0, 0.0]


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_per_group_fit_recovers_each_groups_tilt():
    """Particles of two groups with different beam tilt: the per-group odd fit recovers each; a start near the truth
    (a RELION beam tilt given with the groups) ends at the same values; one group for both gives neither."""
    from celeris import abinitio as ab
    dev = gpu.default()
    g = torch.Generator().manual_seed(1)
    n = 2400
    vol = _atoms().to(dev)
    vols = []
    for _ in range(2):
        V = ab.Volume(B, dev)
        V.set_real(vol)
        vols.append(V)
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1)),
                           torch.rand(n, generator=g) * 360).to(dev)
    t = (torch.rand(n, 2, generator=g) - 0.5).to(dev) * 2 * APIX
    df = 8000 + 12000 * torch.rand(n, generator=g)
    ctfp = torch.stack([df + 200, df - 200, torch.full((n,), 30.0), torch.zeros(n), torch.zeros(n), torch.ones(n)], 1).to(dev)
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= box_a / 30) & (kr <= box_a / (2.2 * APIX))
    full = torch.ones_like(band)
    grp = torch.arange(n) % 2
    s_max = float(kr[band].max()) / box_a
    truth = op.OpticsFit(mag=np.eye(2).tolist(), odd=[_odd_of(TILTS[0], s_max), _odd_of(TILTS[1], s_max)],
                         even=[0.0] * 8, s_max=s_max)
    d0 = op.Particles(lambda r: torch.zeros((len(r), B, B // 2 + 1), dtype=torch.complex64, device=dev), A, t,
                      torch.arange(n) % 2, ctfp, grp, vols, full, box_a, OPTICS)
    clean = torch.cat([d0.model(i, min(i + 256, n), truth)[1] for i in range(0, n, 256)])
    sig = float(clean.abs().pow(2).mean().sqrt())
    noise = torch.complex(torch.randn(clean.shape, generator=g), torch.randn(clean.shape, generator=g)).to(dev)
    data = torch.zeros((n, B, B // 2 + 1), dtype=torch.complex64, device=dev)
    data[:, full] = clean + 0.7 * sig * noise

    def parts(group):
        return op.Particles(lambda r: data[r.to(dev)], A, t, torch.arange(n) % 2, ctfp, group, vols, band, box_a, OPTICS)
    fit = op.refine_optics(parts(grp), ("odd",), log=lambda *a: None)
    np.testing.assert_allclose(fit.beam_tilt_mrad, TILTS, atol=0.06)
    start = [op.odd_from_relion(dict(rlnBeamTiltX=-x, rlnBeamTiltY=-y), OPTICS, s_max) for x, y in TILTS + 0.1]
    fit2 = op.refine_optics(parts(grp), ("odd",), log=lambda *a: None, odd0=start)
    np.testing.assert_allclose(fit2.beam_tilt_mrad, fit.beam_tilt_mrad, atol=0.01)
    applied = op.refine_optics(parts(grp), (), log=lambda *a: None, odd0=start)     # applied as given: no odd stage
    np.testing.assert_allclose(applied.beam_tilt_mrad, TILTS + 0.1, atol=1e-4)
    one = op.refine_optics(parts(torch.zeros(n, dtype=torch.long)), ("odd",), log=lambda *a: None)
    assert np.abs(np.asarray(one.beam_tilt_mrad[0]) - TILTS).min(0).max() > 0.2      # the mixture fits neither


@pytest.fixture(scope="module")
def two_group_project(tmp_path_factory):
    """A project from EPU movies (4 micrographs, two shot positions) whose particles carry each group's beam tilt; an
    Import job with the groups from a RELION micrographs.star (beam tilt given for both); a "refinement" at the true
    poses with the true map as half maps (as tests/test_optics_on_the_fly.py)."""
    from celeris import abinitio as ab
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.engine import TWO_PI
    from celeris.moviejobs import ImportSettings, import_job
    dev = gpu.default()
    tmp = tmp_path_factory.mktemp("btg")
    N, defocus = 2000, (1500.0, 2000.0, 2500.0, 3000.0)
    g = torch.Generator().manual_seed(4)
    vol = _atoms(400).to(dev)
    V = ab.Volume(B, dev)
    V.set_real(vol)
    A = ab.euler_to_matrix(torch.rand(N, generator=g) * 360, torch.rad2deg(torch.arccos(torch.rand(N, generator=g) * 2 - 1)),
                           torch.rand(N, generator=g) * 360)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 2 * APIX
    mic = torch.arange(N) % 4
    grp = mic % 2                                         # movies 0, 2: shot 1; 1, 3: shot 2
    ctfp = torch.zeros(N, 6)
    ctfp[:, 0], ctfp[:, 1], ctfp[:, 2] = torch.tensor(defocus)[mic] + 150, torch.tensor(defocus)[mic] - 150, 30.0
    ctfp[:, 5] = 1.0
    res = 3.0
    s_max = 1 / res
    box_a = B * APIX
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kx, ky = fx[None, :].expand(B, -1).reshape(-1), fy[:, None].expand(-1, B // 2 + 1).reshape(-1)
    s = torch.sqrt(kx ** 2 + ky ** 2) / box_a
    truth = op.OpticsFit(mag=np.eye(2).tolist(), odd=[_odd_of(TILTS[0], s_max), _odd_of(TILTS[1], s_max)],
                         even=[0.0] * 8, s_max=s_max)
    u, th = s / s_max, torch.atan2(ky, kx)
    oddp = torch.stack([torch.exp(1j * truth.odd_phase(u, th, q, applied=True)) for q in range(2)])
    imgs = []
    for i in range(0, N, 256):
        j = min(i + 256, N)
        P = V.project(A[i:j].to(dev)).reshape(j - i, -1)
        chi, env = op.ctf_phase(ctfp[i:j].to(dev), OPTICS, kx, ky, box_a)
        tt = t[i:j].to(dev)
        e = torch.exp(-1j * TWO_PI / box_a * (kx * tt[:, 0, None] + ky * tt[:, 1, None]))
        X = (P * env * torch.sin(chi) * oddp[grp[i:j].to(dev)] * e).reshape(j - i, B, -1)
        imgs.append(torch.fft.irfft2(X, s=(B, B), norm="forward").cpu())
    x = torch.cat(imgs)
    x = x / float(x.std())
    x = (x + 1.0 * torch.randn(x.shape, generator=g)).numpy()

    movies = []
    for i in range(4):
        cls = list(TEMPLATE)[i % 2]
        p = tmp / "Data" / _epu_name(2104553 + i, cls, i)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(p))
    # RELION's groups for these movies, with a beam tilt RELION fitted near the truth (its sign: the opposite)
    star = _micrographs_star(str(tmp / "micrographs.star"), movies, [0, 1, 0, 1],
                             [(-TILTS[0][0] + 0.08, -TILTS[0][1] - 0.05), (-TILTS[1][0] - 0.06, -TILTS[1][1] + 0.07)])
    prj = Project(str(tmp / "prj"))
    imp = import_job(prj, ImportSettings(movies=str(tmp / "Data"), beam_tilt_groups="relion", optics_star=star))
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none"))
    mv = prj.movies(imp).set_index("path")
    mids = [int(mv.at[os.path.abspath(p), "id"]) for p in movies]
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                           pp.CTFFit(defocus[i] + 150, defocus[i] - 150, 30.0, 4.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=B, out_apix=APIX, box_a_used=box_a, particle_a=60.0,
                                     dark=False), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 200.0 * (k % 40), 300.0 + 200.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=B))
    half = (torch.randperm(N, generator=g) % 2).numpy()
    rj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    rr, tt_, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    prj.table(rj, "particles").write(dict(uid=uid, rot=rr, tilt=tt_, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)),
                                     np.array(mids)[mic.numpy()])
    r = torch.arange(B, dtype=torch.float32) - B // 2
    zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
    mask = (0.5 + 0.5 * torch.cos(math.pi * ((torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2) - 24) / 4).clamp(0, 1)))
    for nm, v in (("half1_unfil.mrc", vol), ("half2_unfil.mrc", vol), ("map.mrc", vol), ("map_nomask.mrc", vol),
                  ("mask.mrc", mask)):
        ab._save_mrc(rj.out(nm), v.cpu(), APIX)
    prj.set_status(rj, "finished", dict(resolution_a=res, fsc_solvent=[1.0] * (B // 2 + 1), box=B, apix=APIX))
    return dict(prj=prj, ex=ex, rj=rj, imp=imp, mids=mids)


def _ctf_refine(prj, rj, label, **kw):
    from celeris import ctfrefine as cr
    j = cr.ctf_refine_job(prj, rj, cr.CtfRefineSettings(range_a=300.0, fit_mag=False, optics_particles=4000, **kw),
                          label=label)
    cr.run_ctf_refine(prj, j, log=lambda *a: None)
    return prj.job(j.id)


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_ctfrefine_fits_the_imported_groups_and_export_writes_them(two_group_project):
    """CtfRefine (auto) takes the Import job's RELION groups, starts from their beam tilt and recovers each group's;
    the particles' export writes the groups back as optics groups (named, with the fitted beam tilt in RELION's sign);
    a job made before groups_from existed takes the movies' beam shifts (none here: one group)."""
    from celeris.export import relion_export_blocks, relion_particle_blocks
    prj, rj, ex = two_group_project["prj"], two_group_project["rj"], two_group_project["ex"]
    # 4 micrographs: below optics.MIN_CLUSTERS the held-out test refuses, so these runs apply by the in-sample
    # gain rule (the default heldout rule's refusal is checked on the old job below)
    j = _ctf_refine(prj, rj, "groups", optics_apply="threshold")
    o = prj.summary_of(j)["optics"]
    assert o["exposure_groups"] == 2 and o["group_names"] == ["shot1", "shot2"] and o["given_tilt"] == "start"
    assert "Import" in o["groups_from"] and o["corrected"]
    np.testing.assert_allclose(o["beam_tilt_mrad"], TILTS, atol=0.08)
    rep = o["aberrations"]["groups"]
    assert [g["name"] for g in rep] == ["shot1", "shot2"] and rep[0]["given_tilt_mrad"]
    # the extraction's export: the movies' groups as optics groups, the RELION star's beam tilt in its rows
    b = relion_particle_blocks(prj, ex)
    assert list(b["optics"]["rlnOpticsGroupName"]) == ["shot1", "shot2"] and "rlnBeamTiltX" in b["optics"]
    mid = b["particles"]["celMovie"].to_numpy()
    assert (b["particles"]["rlnOpticsGroup"].to_numpy() == np.where(np.isin(mid, two_group_project["mids"][::2]), 1, 2)).all()
    # the CtfRefine's export: per group the fitted beam tilt (RELION's sign: minus ours)
    bb, _ = relion_export_blocks(prj, j)
    opt = bb["optics"].set_index("rlnOpticsGroupName")
    for k, nm in enumerate(("shot1", "shot2")):
        assert opt.at[nm, "rlnBeamTiltX"] == pytest.approx(-TILTS[k][0], abs=0.08)
        assert opt.at[nm, "rlnBeamTiltY"] == pytest.approx(-TILTS[k][1], abs=0.08)
    # applied as given (not fitted): the RELION values, corrected when they help
    a = _ctf_refine(prj, rj, "given", given_tilt="apply", optics_apply="threshold")
    oa = prj.summary_of(a)["optics"]
    assert oa["given_tilt"] == "applied"
    np.testing.assert_allclose(oa["beam_tilt_mrad"], [[TILTS[0][0] - 0.08, TILTS[0][1] + 0.05],
                                                      [TILTS[1][0] + 0.06, TILTS[1][1] - 0.07]], atol=0.01)
    # an old job (no groups_from in its params): the beam shifts of the movies' metadata - none here
    from celeris import ctfrefine as cr
    old = cr.ctf_refine_job(prj, rj, cr.CtfRefineSettings(range_a=300.0, fit_mag=False, optics_particles=4000), "old")
    params = {k: v for k, v in old.params.items() if k not in ("groups_from", "given_tilt")}
    with prj._db() as c:
        c.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(params), old.id))
    cr.run_ctf_refine(prj, prj.job(old.id), log=lambda *a: None)
    oo = prj.summary_of(old)["optics"]
    assert oo["exposure_groups"] == 1
    # the default rule (held out) on 4 micrographs: refused, not applied, and the summary says why
    assert oo["apply_rule"] == "heldout" and not oo["corrected"] and "too few micrographs" in oo["apply_why"]


@pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
def test_optics_fitted_in_a_coarse_band_are_reported_not_applied(two_group_project):
    """The coarse-band guard (ctfrefine.coarse_band): the same planted beam tilt, fitted in a band that ends at 12 A
    (the map's resolution of a poor start), passes the in-sample rule (here any gain) but is not applied - the summary keeps the fit,
    says why and warns, and the log says so in one line; the band to 3 A (the test above) applies it."""
    from celeris import ctfrefine as cr
    prj, rj = two_group_project["prj"], two_group_project["rj"]
    lines = []
    j = cr.ctf_refine_job(prj, rj, cr.CtfRefineSettings(range_a=300.0, fit_mag=False, optics_particles=4000,
                                                        optics_apply="threshold", optics_min_gain_pct=0.0,
                                                        res_lo_a=30.0, res_hi_a=12.0),
                          label="coarse")
    cr.run_ctf_refine(prj, j, log=lines.append)
    sm = prj.summary_of(j)
    o = sm["optics"]
    g = o["band_guard"]
    assert not o["corrected"] and o["images"] == "none" and not sm["optics_corrected"]
    assert g["refused"] == ["tilt", "trefoil"] and g["res_hi_a"] == 12.0 and g["passed_rule"]
    assert "too coarse for the optics" in o["apply_why"]
    assert any("too coarse for the optics" in w for w in sm["warnings"])
    assert sum("too coarse for the optics" in str(x) for x in lines) >= 1
    assert len(o["beam_tilt_mrad"]) == 2                                  # measured and reported


def test_groups_made_later_for_an_old_import(tmp_path):
    """beamtilt.regroup: an Import made without groups gets them afterwards (EPU names here), the summary says so, and
    movie_groups / CtfRefine's particle_groups read them from the Import job; not an Import job: refused."""
    paths, _ = _epu_movies(str(tmp_path / "Data"), xml=False)
    prj = Project(str(tmp_path / "prj"))
    j = prj.import_movies(paths)
    ids = prj.movies(j)["id"].to_numpy()
    assert bt.movie_groups(prj, ids) is None
    summ = bt.regroup(prj, j, "epu_name")
    want = [bt.epu_class(p) for p in paths]
    assert summ["beam_tilt_groups"] == len(set(want)) >= 2 and summ["beam_tilt_method"] == "epu_name"
    assert prj.summary_of(prj.job(j))["beam_tilt_groups"] == summ["beam_tilt_groups"]
    pg = bt.particle_groups(prj, None, np.zeros(len(ids), np.int64), ids, "import")
    assert pg["source"].startswith("Import") and [pg["names"][g] for g in pg["group"]] == want
    assert bt.regroup(prj, j, "none")["beam_tilt_groups"] == 1          # made again: one group
    with pytest.raises(ValueError):
        bt.regroup(prj, j, "relion")                                    # no star given

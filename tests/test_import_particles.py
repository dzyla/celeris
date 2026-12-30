# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Importing a RELION particle set into a project: three jobs like our own chain, dark protein inverted to white,
per-particle defocus kept, Fourier binning, and the Extract job usable as a particle source."""
import os

import mrcfile
import numpy as np
import pandas as pd
import pytest

from celeris.importparticles import import_particles
from celeris.jobs import particle_source
from celeris.project import Project
from celeris.star import write_star


def _relion_set(d, n_mic=3, per=20, box=64, apix=2.0):
    rng = np.random.default_rng(0)
    r = np.arange(box) - box // 2
    blob = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * 6.0 ** 2)).astype(np.float32)
    rows = []
    os.makedirs(os.path.join(d, "Extract"))
    for m in range(n_mic):
        imgs = -3 * blob[None] + rng.normal(size=(per, box, box)).astype(np.float32)   # protein dark
        stack = f"Extract/mic{m}.mrcs"
        with mrcfile.new(os.path.join(d, stack)) as f:
            f.set_data(imgs)
            f.voxel_size = apix
        for i in range(per):
            rows.append(dict(rlnImageName=f"{i + 1:06d}@{stack}", rlnMicrographName=f"MotionCorr/mic{m}.mrc",
                             rlnCoordinateX=100.0 + 70 * (i % 5), rlnCoordinateY=100.0 + 70 * (i // 5),
                             rlnDefocusU=15000.0 + 100 * i, rlnDefocusV=14500.0 + 100 * i, rlnDefocusAngle=30.0,
                             rlnOpticsGroup=1))
    optics = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1], rlnImagePixelSize=[apix],
                               rlnImageSize=[box], rlnImageDimensionality=[2], rlnMicrographPixelSize=[1.0]))
    write_star(os.path.join(d, "particles.star"), dict(optics=optics, particles=pd.DataFrame(rows)))
    return os.path.join(d, "particles.star")


def test_import_relion(tmp_path):
    star = _relion_set(str(tmp_path / "relion"))
    prj = Project(str(tmp_path / "prj"))
    ex = import_particles(prj, star, particle_a=60, particle_apix=4.0, log=lambda *a: None)
    ex = prj.job(ex)
    assert ex.type == "Extract" and ex.params["imported"] and ex.status == "finished"
    assert ex.params["box"] == 32 and abs(ex.params["out_apix"] - 4.0) < 1e-6
    assert ex.params["image_offsets"] is False               # (picks: no origin columns - InitialModel's shift range)
    assert prj.summary_of(ex)["inverted"]
    p = prj.particles(ex)
    assert len(p) == 60 and p["movie_id"].nunique() == 3
    assert np.allclose(np.sort(p["defocus_u"].unique())[:2], [15000, 15100])
    p3 = Project(str(tmp_path / "prj3"))                     # apix over the star's 2 A: said (it was silent)
    w3 = p3.summary_of(p3.job(import_particles(p3, star, particle_a=60, apix=3.0, log=lambda *a: None)))["warnings"]
    assert any("replaces the file's pixel size 2" in w for w in w3), w3
    assert not any("replaces the file" in w for w in prj.summary_of(ex).get("warnings", []))
    with pytest.raises(ValueError, match="only bins"):      # a finer pixel was dropped silently (no upsampling)
        import_particles(Project(str(tmp_path / "prj2")), star, particle_a=60, particle_apix=0.5, log=lambda *a: None)
    assert np.allclose(p["x_a"].min(), 100.0)                      # coordinates x micrograph pixel size (1 A)
    src = particle_source(prj, ex)
    assert src.N == 60 and src.box == 32
    imgs = src.read_all()
    assert imgs[:, 14:18, 14:18].mean() > imgs[:, :4, :4].mean() + 0.5      # protein white after the import
    mc = prj.job(ex.params["micrographs"])
    assert mc.type == "MotionCtf" and mc.params["imported"] and len(prj.micrographs(mc)) == 3


def test_import_twice(tmp_path):
    """A second set on micrographs the project already has (e.g. a curated subset of the same data) imports too."""
    star = _relion_set(str(tmp_path / "relion"))
    prj = Project(str(tmp_path / "prj"))
    import_particles(prj, star, particle_a=60, log=lambda *a: None)
    ex = prj.job(import_particles(prj, star, particle_a=60, label="again", log=lambda *a: None))
    assert ex.status == "finished" and len(prj.particles(ex)) == 60
    if os.name == "nt":                                 # the same folder in another letter case: the same micrographs
        other = os.path.join(os.path.dirname(star).upper(), "particles.star")
        ex = prj.job(import_particles(prj, other, particle_a=60, label="third", log=lambda *a: None))
        assert len(prj.particles(ex)) == 60 and len(prj.movies()) == 3


def test_import_job_from_queue(tmp_path):
    """The registered ImportParticles job (dashboard form, MCP new_job) runs from the queue and names its Extract job."""
    from celeris.scheduler import queue_job, run_job
    star = _relion_set(str(tmp_path / "relion"), n_mic=2, per=10)
    prj = Project(str(tmp_path / "prj"))
    j = queue_job(prj, "ImportParticles", {}, dict(path=star, particle_a=60), "set1")
    run_job(prj, j, log=lambda *a: None)
    s = prj.summary_of(j)
    assert prj.job(j).status == "finished" and s["particles"] == 20
    assert prj.job(s["particles_job"]).type == "Extract"


def _segments(d, box=64, apix=2.0, step=28.0, track=True):
    """Two micrographs of RELION filament segments, step apart along x, 15 per filament."""
    os.makedirs(os.path.join(d, "E"))
    rows = []
    for m in range(2):
        with mrcfile.new(os.path.join(d, "E", f"m{m}.mrcs")) as f:
            f.set_data(np.random.default_rng(m).normal(size=(30, box, box)).astype(np.float32))
            f.voxel_size = apix
        for i in range(30):
            rows.append(dict(rlnImageName=f"{i + 1:06d}@E/m{m}.mrcs", rlnMicrographName=f"MC/m{m}.mrc",
                             rlnCoordinateX=100.0 + step / apix * i, rlnCoordinateY=500.0 + 400.0 * (i // 15),
                             rlnDefocusU=15000.0, rlnDefocusV=14500.0, rlnDefocusAngle=30.0, rlnOpticsGroup=1,
                             rlnHelicalTubeID=1 + i // 15, rlnAnglePsiPrior=180.0,
                             **(dict(rlnHelicalTrackLengthAngst=(i % 15) * step) if track else {})))
    optics = pd.DataFrame(dict(rlnOpticsGroupName=["o"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1], rlnImagePixelSize=[apix],
                               rlnImageSize=[box], rlnImageDimensionality=[2], rlnMicrographPixelSize=[apix]))
    write_star(os.path.join(d, "p.star"), dict(optics=optics, particles=pd.DataFrame(rows)))
    return os.path.join(d, "p.star")


def test_imported_segments_are_not_duplicates(tmp_path):
    """Imported helical segments overlap on purpose: no picking job gives their step, and the fallback (a quarter of
    the particle size, here 160 A -> 40 A) called neighbours 28 A apart duplicates - half of them were left out of every
    InitialModel and refinement."""
    from celeris.jobs import drop_duplicates, duplicate_distance
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, _segments(str(tmp_path)), particle_a=160.0, invert="no",
                                  log=lambda *a: None))                     # noise images
    dist = duplicate_distance(prj, ex)
    assert dist == pytest.approx(14.0), dist
    p = prj.particles(ex)
    keep = drop_duplicates(p[["x_a", "y_a"]].to_numpy(), p["movie_id"].to_numpy(), np.ones(len(p)), dist)
    assert keep.all(), int(keep.sum())


def test_imported_single_particles_keep_the_duplicate_rule(tmp_path):
    from celeris.jobs import duplicate_distance
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, _relion_set(str(tmp_path)), log=lambda *a: None))
    assert duplicate_distance(prj, ex) == pytest.approx(ex.params.get("particle_a", 0) / 4)


def test_relion_star_without_micrograph_pixel_size(tmp_path):
    """relion_preprocess's particle star has rlnMicrographOriginalPixelSize (the movies') and no rlnMicrographPixelSize
    (RELION 5.1's output, checked); super-resolution movies binned 2 put the coordinates in 1 A pixels where the movie
    pixel is 0.5 A. With the micrographs on disk their header gives it (positions were half their size: wrong
    duplicate distances and re-centring); without them the star's value stays."""
    d = str(tmp_path / "relion")
    star = _relion_set(d)
    from celeris.star import read_star
    b = read_star(star)
    b["optics"] = b["optics"].drop(columns=["rlnMicrographPixelSize"]).assign(rlnMicrographOriginalPixelSize=0.5)
    write_star(star, b)
    p0 = Project(str(tmp_path / "prj0"))
    ex = p0.job(import_particles(p0, star, particle_a=60, particle_apix=4.0, log=lambda *a: None))
    assert np.allclose(p0.particles(ex)["x_a"].min(), 50.0)       # no micrograph to say otherwise: the movie pixel
    os.makedirs(os.path.join(d, "MotionCorr"))
    for m in range(3):
        with mrcfile.new(os.path.join(d, f"MotionCorr/mic{m}.mrc")) as f:
            f.set_data(np.zeros((512, 512), np.float32))
            f.voxel_size = 1.0
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, star, particle_a=60, particle_apix=4.0, log=lambda *a: None))
    assert np.allclose(prj.particles(ex)["x_a"].min(), 100.0)      # coordinates x the micrographs' 1 A


def test_no_particle_size_warns_and_marks_the_fallback(tmp_path):
    """Without particle_a the import takes 60 % of the box (as before), says so, and marks the made Extract
    (particle_a_from "box"); a Class2D on those particles warns unless its mask is given (class2d-separation-2026-11.md
    "Diagnosis" 1: a 284 A fallback mask cost 2 A on a ~165 A particle). Imports made before the marker are recognised
    by particle_a = 0.6 x box_a_used."""
    from types import SimpleNamespace
    from celeris.jobs import fallback_mask_warning, size_from_box
    star = _relion_set(str(tmp_path / "relion"))
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, star, log=lambda *a: None))
    assert ex.params["particle_a_from"] == "box" and abs(ex.params["particle_a"] - 0.6 * 128.0) < 1e-6
    warns = prj.summary_of(ex).get("warnings") or []
    assert any("no particle size given" in w and "96 A" in w for w in warns), warns    # 1.25 x 0.6 x 128 A
    assert "no particle size given" in fallback_mask_warning(prj, ex.id, 0.0)
    assert fallback_mask_warning(prj, ex.id, 90.0) is None                             # a mask given: no warning
    given = prj.job(import_particles(prj, star, particle_a=60, label="sized", log=lambda *a: None))
    assert given.params["particle_a_from"] == "given"
    assert not any("no particle size" in w for w in prj.summary_of(given).get("warnings") or [])
    assert fallback_mask_warning(prj, given.id, 0.0) is None
    old = dict(imported=True, box_a_used=128.0)                                        # before particle_a_from
    imp_job = {7: SimpleNamespace(params=dict(particle_a=0.0)), 8: SimpleNamespace(params=dict(particle_a=76.8))}
    fake = SimpleNamespace(job=lambda i: imp_job[int(i)])                               # (project.job)
    assert size_from_box(fake, SimpleNamespace(params=dict(old, particle_a=76.8, made_by=7))) == "box"
    assert size_from_box(fake, SimpleNamespace(params=dict(old, particle_a=76.8, made_by=8))) is None  # given 76.8
    assert size_from_box(fake, SimpleNamespace(params=dict(old, particle_a=76.8))) == "maybe"          # no record
    assert size_from_box(fake, SimpleNamespace(params=dict(old, particle_a=60.0))) is None
    assert size_from_box(fake, SimpleNamespace(params=dict(box_a_used=128.0, particle_a=76.8))) is None  # not imported
    from celeris.importparticles import no_size_warning
    assert no_size_warning(128.0, certain=False).startswith("the particle size may be the box fallback")


def test_class2d_on_particles_without_a_size_warns(tmp_path):
    """The warning reaches the Class2D's summary (its job page) when the mask is the fallback, not when diameter_a is
    given."""
    from celeris.jobs import new_job, run_class2d
    star = _relion_set(str(tmp_path / "relion"))
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, star, log=lambda *a: None))
    for diameter, warned in ((0.0, True), (90.0, False)):
        j = new_job(prj, "Class2D", {"particles": ex.id}, dict(n_classes=2, n_iter=3, max_res_a=12.0, diameter_a=diameter,
                                                              scratch="off", gpus="0"))
        summ = run_class2d(prj, j, log=lambda *a: None)
        assert any("no particle size given" in w for w in summ.get("warnings") or []) is warned, summ.get("warnings")


def test_undecided_contrast_is_refused(tmp_path):
    """invert auto on images whose average shows no particle: the import stops and asks for invert yes / no (it does
    not keep the stack as read with a warning); invert no imports the same file."""
    prj = Project(str(tmp_path / "prj"))
    star = _segments(str(tmp_path))
    with pytest.raises(ValueError, match=r"invert auto: the protein contrast could not be decided.*invert yes.*no"):
        import_particles(prj, star, particle_a=160.0, log=lambda *a: None)
    assert not len(prj.jobs("Extract"))
    ex = prj.job(import_particles(prj, star, particle_a=160.0, invert="no", log=lambda *a: None))
    assert ex.status == "finished" and not prj.summary_of(ex)["inverted"]


def test_segments_without_micrograph_names_keep_their_filaments_apart(tmp_path):
    """rlnHelicalTubeID counts per micrograph. A star without micrograph names puts each stack file on one stand-in
    micrograph, so tube 1 of every micrograph in one combined stack was one filament (polarity vote, neighbours along
    a filament, per-filament classes). The filaments are told apart by the micrograph name when there is one, else by
    the runs of rows with one tube id and rising track length; rows out of filament order keep their ids and warn."""
    from celeris.importparticles import stand_in_filaments
    box, apix, per, n_mic = 32, 2.0, 10, 3
    n = n_mic * 2 * per
    tube = np.tile(np.repeat([1, 2], per), n_mic)
    track = np.tile(np.arange(per) * 28.0, n_mic * 2)
    mic = np.repeat([f"m{k}.mrc" for k in range(n_mic)], 2 * per)
    f0 = np.zeros(n, np.int64)
    truth = np.repeat(np.arange(n_mic * 2), per)

    def same(ids):
        return len(np.unique(ids)) == 6 and all(len(np.unique(ids[truth == k])) == 1 for k in range(6))
    ids, note, warn = stand_in_filaments(pd.DataFrame(dict(rlnHelicalTubeID=tube, rlnHelicalTrackLengthAngst=track)), f0)
    assert same(ids) and note and not warn
    ids, note, warn = stand_in_filaments(pd.DataFrame(dict(rlnHelicalTubeID=tube)), f0)          # no track length
    assert same(ids) and not warn
    ids, note, warn = stand_in_filaments(pd.DataFrame(dict(rlnHelicalTubeID=tube, rlnMicrographName=mic))
                                         .sample(frac=1.0, random_state=1), f0)                   # names: any order
    assert len(np.unique(ids)) == 6 and not warn
    sh = np.random.default_rng(0).permutation(n)                                                  # shuffled, no names
    ids, note, warn = stand_in_filaments(pd.DataFrame(dict(rlnHelicalTubeID=tube[sh], rlnHelicalTrackLengthAngst=track[sh])), f0)
    assert np.array_equal(ids, tube[sh]) and "not in filament order" in warn
    ids, note, warn = stand_in_filaments(pd.DataFrame(dict(rlnHelicalTubeID=np.repeat([1, 2, 3], per))), np.zeros(30, int))
    assert np.array_equal(ids, np.repeat([1, 2, 3], per)) and not note and not warn               # nothing repeated
    # the import itself: one combined stack, image names only
    d = str(tmp_path / "relion")
    os.makedirs(os.path.join(d, "E"))
    with mrcfile.new(os.path.join(d, "E", "all.mrcs")) as f:
        f.set_data(np.random.default_rng(0).normal(size=(n, box, box)).astype(np.float32))
        f.voxel_size = apix
    rows = pd.DataFrame(dict(rlnImageName=[f"{i + 1:06d}@E/all.mrcs" for i in range(n)], rlnDefocusU=15000.0,
                             rlnDefocusV=14500.0, rlnDefocusAngle=30.0, rlnOpticsGroup=1, rlnHelicalTubeID=tube,
                             rlnAnglePsiPrior=180.0, rlnHelicalTrackLengthAngst=track))
    optics = pd.DataFrame(dict(rlnOpticsGroupName=["o"], rlnOpticsGroup=[1], rlnVoltage=[300.0],
                               rlnSphericalAberration=[2.7], rlnAmplitudeContrast=[0.1], rlnImagePixelSize=[apix],
                               rlnImageSize=[box], rlnImageDimensionality=[2]))
    write_star(os.path.join(d, "p.star"), dict(optics=optics, particles=rows))
    prj = Project(str(tmp_path / "prj"))
    ex = prj.job(import_particles(prj, os.path.join(d, "p.star"), particle_a=50.0, invert="no", log=lambda *a: None))
    p = prj.particles(ex)
    key = p["movie_id"].to_numpy(np.int64) * 1000 + p["filament_id"].to_numpy(np.int64)
    assert len(np.unique(key)) == 6, len(np.unique(key))

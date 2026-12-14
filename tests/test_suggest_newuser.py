# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Next-step suggestions a new user follows (jobinputs.suggest_next / prefill), from a fresh beta-gal run: a map at its
particles' Nyquist suggests a re-centred extraction at a finer pixel size first; the refinement after it takes the
poses of the job the extraction was re-centred on (not a newer 3D classification of the old particles) and the
symmetry of the map they come from. A synthetic catalog: nothing runs, no GPU.

    pytest -q tests/test_suggest_newuser.py
"""
import numpy as np

from celeris import jobinputs as ji
from celeris.project import Project


def _poses(n):
    rng = np.random.default_rng(0)
    return dict(uid=np.arange(n, dtype=np.int64), rot=rng.uniform(-180, 180, n).astype(np.float32),
                tilt=rng.uniform(0, 180, n).astype(np.float32), psi=rng.uniform(-180, 180, n).astype(np.float32),
                shift_x_a=np.zeros(n, np.float32), shift_y_a=np.zeros(n, np.float32),
                half=(np.arange(n) % 2).astype(np.uint8))


def _project(tmp_path):
    p = Project(str(tmp_path / "prj"))
    n = 40
    mc = p.new_job("MotionCtf", dict(apix=0.885, bin=1, kv=200, cs_mm=1.4, amp_contrast=0.1), [], "mc")
    p.set_status(mc, "finished", {})
    pk = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=150.0), [mc], "pick")
    p.set_status(pk, "finished", {})
    ex = p.new_job("Extract", dict(picks=pk.id, micrographs=mc.id, box=64, out_apix=4.729), [pk], "bin64")
    p.table(ex, "particles").write(dict(uid=np.arange(n, dtype=np.int64)), np.ones(n, np.uint32))
    p.set_status(ex, "finished", dict(particles=n, box=64))
    c2 = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2")
    p.table(c2, "particles").write(dict(uid=np.arange(n, dtype=np.int64), cls=np.zeros(n, np.int16)),
                                   np.ones(n, np.uint32))
    p.set_status(c2, "finished", dict(particles=n, classes=5))
    im = p.new_job("InitialModel", dict(class2d=c2.id, sym="D2", n_models=1), [c2], "D2")
    p.table(im, "particles").write(_poses(n), np.ones(n, np.uint32))
    p.set_status(im, "finished", dict(resolution_a=10.4, resolution_solvent_mask_a=9.46, apix=4.729, box=64,
                                      sym="D2", particles=n))
    return p, mc, pk, ex, c2, im


def test_nyquist_map_suggests_finer_reextraction(tmp_path):
    p, mc, pk, ex, c2, im = _project(tmp_path)
    nx = ji.suggest_next(p, im.id)
    assert nx[0]["type"] == "Extract" and nx[0]["inputs"] == {"picks": pk.id}
    st = nx[0]["settings"]                                       # the automatic raw box (450 px at 0.885 A/px)
    assert st["recenter"] == im.id and "Nyquist" in nx[0]["why"]  # saved at ~res / 4 = 2.37 A/px
    assert 2.2 < 450 * 0.885 / st["box_px"] < 2.6
    r = next(x for x in nx if x["type"] == "Refine3D")
    assert r["settings"]["sym"] == "D2"                          # the ab initio map's point group, not the form's C1


def test_reextraction_takes_the_recentre_jobs_poses(tmp_path):
    p, mc, pk, ex, c2, im = _project(tmp_path)
    ex2 = p.new_job("Extract", dict(picks=pk.id, micrographs=mc.id, recenter=im.id, box=180, out_apix=2.38),
                    [pk, im], "rc")
    p.table(ex2, "particles").write(dict(uid=np.arange(40, dtype=np.int64)), np.ones(40, np.uint32))
    p.set_status(ex2, "finished", dict(particles=40, box=180))
    c3 = p.new_job("Class3D", dict(particles=ex.id, poses=im.id, sym="C1"), [ex, im], "K4")   # newer, old particles
    p.table(c3, "particles").write(dict(_poses(40), cls=np.zeros(40, np.int16)), np.ones(40, np.uint32))
    p.set_status(c3, "finished", dict(particles=40, classes=4, class_table=[dict(cls=1, particles=40)]))
    r = next(x for x in ji.suggest_next(p, ex2.id) if x["type"] == "Refine3D")
    assert r["inputs"] == {"particles": ex2.id, "poses": im.id} and r["settings"]["sym"] == "D2"
    assert ji.prefill(p, "Refine3D", {"particles": ex2.id})["inputs"]["poses"] == im.id
    # a resolution well inside Nyquist: no re-extraction suggested
    p.write_summary(im, dict(p.summary_of(im), resolution_solvent_mask_a=4.1, resolution_a=4.1, apix=0.885))
    assert all(x["type"] != "Extract" for x in ji.suggest_next(p, im.id))


def test_polish_before_a_second_ctf_refinement(tmp_path):
    """A refinement of CTF-refined particles at 2.9 A: Next is Polish (it offered CtfRefine again first)."""
    p, mc, pk, ex, c2, im = _project(tmp_path)
    r1 = p.new_job("Refine3D", dict(particles=ex.id, poses=im.id, sym="D2"), [ex, im], "r1")
    p.table(r1, "particles").write(_poses(40), np.ones(40, np.uint32))
    p.set_status(r1, "finished", dict(resolution_a=3.02, apix=0.885, sym="D2", particles=40))
    assert ji.suggest_next(p, r1.id)[0]["type"] == "CtfRefine"   # before any CTF refinement: CtfRefine leads
    ctf = p.new_job("CtfRefine", dict(refine=r1.id, particles=ex.id), [r1, ex], "ctf")
    p.set_status(ctf, "finished", dict(refined=40))
    r2 = p.new_job("Refine3D", dict(particles=ctf.id, poses=r1.id, sym="D2"), [ctf, r1], "r2")
    p.table(r2, "particles").write(_poses(40), np.ones(40, np.uint32))
    p.set_status(r2, "finished", dict(resolution_a=2.91, apix=0.885, sym="D2", particles=40))
    types = [x["type"] for x in ji.suggest_next(p, r2.id)]
    assert types[0] == "Polish" and "CtfRefine" in types


def test_density_modification_after_the_full_chain(tmp_path):
    """Refine3D -> CtfRefine -> Refine3D -> Polish -> Refine3D: Next is DensityModify. A refinement of template-matched
    particles (its template from that polished map) is neither polished nor CTF-refined: it was told it was."""
    p, mc, pk, ex, c2, im = _project(tmp_path)
    r1 = p.new_job("Refine3D", dict(particles=ex.id, poses=im.id, sym="D2"), [ex, im], "r1")
    p.set_status(r1, "finished", dict(resolution_a=3.0, apix=0.885, sym="D2", sharpened=True))
    ctf = p.new_job("CtfRefine", dict(refine=r1.id, particles=ex.id), [r1, ex], "ctf")
    p.set_status(ctf, "finished", {})
    r1b = p.new_job("Refine3D", dict(particles=ctf.id, poses=r1.id, sym="D2"), [ctf, r1], "r1b")
    p.set_status(r1b, "finished", dict(resolution_a=2.91, apix=0.885, sym="D2", sharpened=True))
    pol = p.new_job("Polish", dict(refine=r1b.id), [r1b], "pol")
    p.set_status(pol, "finished", {})
    r2 = p.new_job("Refine3D", dict(particles=pol.id, poses=r1b.id, sym="D2"), [pol, r1b], "r2")
    p.set_status(r2, "finished", dict(resolution_a=2.87, apix=0.885, sym="D2", sharpened=True))
    nx = ji.suggest_next(p, r2.id)
    assert nx[0]["type"] == "DensityModify" and nx[0]["inputs"] == {"maps": r2.id}
    tm = p.new_job("TemplateMatch", dict(micrographs=mc.id, template=r2.id, sym="D2"), [mc, r2], "tm")
    p.set_status(tm, "finished", dict(picks=40))
    ex3 = p.new_job("Extract", dict(picks=tm.id, micrographs=mc.id), [tm], "tmx")
    p.set_status(ex3, "finished", dict(particles=40))
    r3 = p.new_job("Refine3D", dict(particles=ex3.id, poses=tm.id, sym="D2"), [ex3, tm], "r3")
    p.set_status(r3, "finished", dict(resolution_a=2.96, apix=0.885, sym="D2", sharpened=True))
    assert ji.suggest_next(p, r3.id)[0]["type"] == "CtfRefine"


def test_a_plain_extraction_suggests_2d_before_3d(tmp_path):
    """The tutorial's Extract page offered "3D refinement" first once a refinement of a 2D selection of it had run: its
    poses on every particle of the extraction, also those the selection left out. A plain extraction (not re-centred,
    not of a selection) offers 2D classification first, and says what that refinement would take."""
    p, mc, pk, ex, c2, im = _project(tmp_path)
    nx = ji.suggest_next(p, ex.id)
    assert nx[0]["type"] == "Class2D"
    r = next(x for x in nx if x["type"] == "Refine3D")
    assert r["inputs"] == {"particles": ex.id, "poses": im.id} and "left out" in r["why"]


def test_template_match_next_steps(tmp_path):
    """TemplateMatch's page offered no next step; its extraction refines from its poses with its symmetry. No
    ReviewPicks: refused on TemplateMatch picks (jobinputs.REFUSED: a review by hand keeps neither
    their poses nor their depths), so it is not offered either."""
    p, mc, pk, ex, c2, im = _project(tmp_path)
    tm = p.new_job("TemplateMatch", dict(micrographs=mc.id, template=im.id, sym="D2"), [mc, im], "tm")
    p.set_status(tm, "finished", dict(picks=40))
    nx = [x["type"] for x in ji.suggest_next(p, tm.id)]
    assert nx[0] == "Extract" and "ReviewPicks" not in nx
    ex3 = p.new_job("Extract", dict(picks=tm.id, micrographs=mc.id, box=450, out_apix=0.885), [tm], "tmx")
    p.set_status(ex3, "finished", dict(particles=40, box=450))
    r = next(x for x in ji.suggest_next(p, ex3.id) if x["type"] == "Refine3D")
    assert r["inputs"] == {"particles": ex3.id, "poses": tm.id} and r["settings"]["sym"] == "D2"


def test_required_map_input_is_prefilled(tmp_path):
    """New job -> Sharpen: the form said "Choose one." with refinements in the project; now the newest is chosen."""
    p, mc, pk, ex, c2, im = _project(tmp_path)
    for lab in ("r1", "r2"):
        r = p.new_job("Refine3D", dict(particles=ex.id, poses=im.id, sym="D2"), [ex, im], lab)
        p.set_status(r, "finished", dict(resolution_a=3.0, apix=0.885))
    assert ji.prefill(p, "Sharpen", {})["inputs"]["refine"] == r.id
    assert ji.prefill(p, "DensityModify", {})["inputs"]["maps"] == r.id
    assert ji.prefill(p, "Sharpen", {"refine": 99})["inputs"]["refine"] == 99      # a given one stays


def test_no_reextraction_at_the_particles_own_pixel_size(tmp_path):
    """scripts/e2e_bench.py: beta-gal particles cut at 0.885 A/px gave a 5.86 A InitialModel on its 2.89 A/px
    working box, and its Next button was "extract again at 1.38 A/px" instead of Refine3D; T20S particles at the
    micrographs' 1.315 A/px refined to 2.85 A were told to extract again "at the micrographs' 1.31 A/px"."""
    p = Project(str(tmp_path / "prj"))
    n = 40
    mc = p.new_job("MotionCtf", dict(apix=0.885, bin=1, kv=200, cs_mm=1.4, amp_contrast=0.1), [], "mc")
    p.set_status(mc, "finished", {})
    pk = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=150.0), [mc], "pick")
    p.set_status(pk, "finished", {})
    ex = p.new_job("Extract", dict(picks=pk.id, micrographs=mc.id, box=450, out_apix=0.885), [pk], "full")
    p.table(ex, "particles").write(dict(uid=np.arange(n, dtype=np.int64)), np.ones(n, np.uint32))
    p.set_status(ex, "finished", dict(particles=n, box=450, apix=0.885))
    c2 = p.new_job("Class2D", dict(particles=ex.id), [ex], "c2")
    p.table(c2, "particles").write(dict(uid=np.arange(n, dtype=np.int64), cls=np.zeros(n, np.int16)),
                                   np.ones(n, np.uint32))
    p.set_status(c2, "finished", dict(particles=n, classes=5))
    im = p.new_job("InitialModel", dict(class2d=c2.id, sym="D2", n_models=1), [c2], "D2")
    p.table(im, "particles").write(_poses(n), np.ones(n, np.uint32))
    p.set_status(im, "finished", dict(resolution_a=5.86, apix=2.886, box=138, sym="D2", particles=n))
    nx = ji.suggest_next(p, im.id)
    assert all(x["type"] != "Extract" for x in nx) and any(x["type"] == "Refine3D" for x in nx)
    r = p.new_job("Refine3D", dict(particles=ex.id, poses=im.id, sym="D2"), [ex, im], "r")
    p.table(r, "particles").write(_poses(n), np.ones(n, np.uint32))
    p.set_status(r, "finished", dict(resolution_a=1.85, apix=0.885, sym="D2", particles=n))   # at Nyquist
    assert all(x["type"] != "Extract" for x in ji.suggest_next(p, r.id))   # nothing finer to cut


def test_tomo_import_next_follows_what_came_along(tmp_path):
    """An imported tilt series goes on by what came with it (the page's route line says the same): aligned images ->
    Reconstruct tomograms, images without an alignment -> Align, movies -> motion correction (as before)."""
    p = Project(str(tmp_path / "prj"))
    nxt = lambda s: [x["type"] for x in ji.suggest_next(p, _tomo_import(p, s).id)]
    assert nxt(dict(tilt_series=2, micrographs=True, ctf=True, aligned=True, movies=0))[:2] == \
        ["TomoReconstruct", "TomoAlign"]
    assert "TomoMotionCtf" not in nxt(dict(tilt_series=2, micrographs=True, ctf=True, aligned=True, movies=0))
    assert nxt(dict(tilt_series=2, micrographs=True, aligned=False, movies=0))[0] == "TomoAlign"
    assert nxt(dict(tilt_series=2, micrographs=False, movies=80))[0] == "TomoMotionCtf"


def _tomo_import(p, summary):
    j = p.new_job("TomoImport", {}, [], "ti")
    p.set_status(j, "finished", summary)
    return j

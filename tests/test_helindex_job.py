# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HelicalIndex (helindexjob.py), "Helical symmetry from layer lines": candidate helical symmetries from a map's side
views and from the stored spectra of a filament 2D classification, a symmetry the user chooses, and that choice as a
Refine3D input (made, not run: the refinement itself is tested elsewhere; the segments' spectra are the Class2D's
stored ones, not computed from images here). A C3 helix of Gaussian blobs (rise 12 A, twist 30 deg; tests/test_helindex.py's case) as a map and
as segments: the truth is among the first candidates of both; the job holds "helix" only after a choice; a Refine3D
made with it gets the helical settings, refuses other values and is refused while nothing is chosen; a choice made
again after a job used it answers needs_choice, or makes a copy. CPU, ~1 min.

    pytest -q tests/test_helindex_job.py
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import fidelity_project as fp                      # noqa: E402
from test_helindex import _segments                 # noqa: E402

from celeris import helical as hx                   # noqa: E402
from celeris import helindexjob as hj               # noqa: E402
from celeris import helspectra as hs                # noqa: E402
from celeris import jobinputs, jobs, jobspec        # noqa: E402

RISE, TWIST, SYM = 12.0, 30.0, "C3"
UNITS = [(60.0, 0, 0), (35.0, 20, 3)]               # (radius A, phi deg, z A)
BOX, APIX = 160, 2.0


def _phantom():
    unit = np.array([[r * np.cos(np.radians(p)), r * np.sin(np.radians(p)), z] for r, p, z in UNITS])
    pts = hx.helix_points(RISE, TWIST, unit, (-BOX * APIX / 2, BOX * APIX / 2), SYM)
    return hx.points_to_map(pts, BOX, APIX, 3.0, dev=torch.device("cpu")).numpy()


def _rank(rows, source):
    for r in rows:
        if r["source"] == source and r["sym"] == SYM and abs(r["rise_a"] - RISE) < 0.15 and \
                abs(abs(r["twist_deg"]) - TWIST) < 0.5:
            return r["rank"]
    return None


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    P = fp.build(tmp_path_factory.mktemp("hx") / "prj")
    prj, rng = P["prj"], np.random.default_rng(3)
    sel = P["sel"]
    # a helical C1 refinement's map (a map job) of the phantom
    rh = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(particles=sel.id), [sel], "c1")
    prj.table(rh, "particles").write(fp.poses(50, rng), np.ones(50, np.uint32))
    v = _phantom()
    for nm in ("map", "map_nomask", "half1_unfil", "half2_unfil"):
        prj.write_mrc(rh.out(f"{nm}.mrc"), v, APIX)
    prj.set_status(rh, "finished", dict(resolution_a=8.0, sym="C1", particles=50, box=BOX, apix=APIX))
    # filament segments: an Extract with psi priors and a Class2D whose spectra were stored at the end of its run
    n = 60
    ex = prj.new_job("Extract", dict(picks=P["ex"].params["picks"], micrographs=P["ex"].params["micrographs"],
                                     box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=150.0, dark=True),
                     [P["ex"]], "fil")
    prj.table(ex, "particles").write(dict(uid=np.arange(n, dtype=np.int64), x_a=np.arange(n, dtype=np.float32) * 300,
                                          y_a=np.zeros(n, np.float32), psi_prior_deg=np.zeros(n, np.float32),
                                          filament_id=1 + np.arange(n) // 10), np.ones(n, np.uint32))
    prj.set_status(ex, "finished", dict(particles=n, box=BOX, apix=APIX, box_a=BOX * APIX))
    c2 = prj.new_job("Class2D", jobspec.params_of(jobs.Class2DSettings()) | dict(particles=ex.id, n_classes=1), [ex],
                     "fil")
    prj.table(c2, "particles").write(dict(uid=np.arange(n, dtype=np.int64), cls=np.zeros(n, np.int16)),
                                     np.ones(n, np.uint32))
    segs = _segments(RISE, TWIST, 3, UNITS, n, BOX, APIX, 3.0, 1.0)
    mask = torch.as_tensor(np.clip((0.48 * BOX - np.hypot(*np.meshgrid(np.arange(BOX) - BOX // 2,
                                                                       np.arange(BOX) - BOX // 2))) / 8, 0, 1))
    segs = (torch.as_tensor(segs) * mask).numpy()
    ps = hs.spectra_of_images(segs, BOX, hs.PAD).mean(0)
    avg = segs.mean(0)
    pss = hs.spectra_of_images(avg[None], BOX, hs.PAD)[0]
    res = hs._result("class2d", np.stack([ps, ps]), np.stack([pss, pss]), np.stack([avg, avg]), [n, n], APIX, BOX,
                     hs.PAD, [0, 1], [0.0, 0.0], job=c2.name)
    hs.save(c2.out(hs.FILE), res)
    prj.write_mrc(c2.out("classes.mrcs"), avg[None].astype(np.float32), APIX)
    prj.set_status(c2, "finished", dict(particles=n, classes=1))
    P.update(rh=rh, fex=ex, fc2=c2)
    return P


@pytest.fixture(scope="module")
def hi(P):
    """The HelicalIndex of the map and the segments, run once (nothing chosen); every test that needs it asks for it,
    so each runs alone too (-k)."""
    prj = P["prj"]
    j = jobs.new_job(prj, "HelicalIndex", {"map": P["rh"].id, "segments": P["fc2"].id},
                     dict(axis="z", azimuths=24, point_group="C3"))
    assert "helix" not in jobinputs.holds(prj, j)
    s = jobs.registry()["HelicalIndex"].run(prj, j, log=lambda *a: None)
    P["hi"] = prj.job(j.id)
    return s


def test_index_a_map_and_segments(P, hi):
    prj, s, j = P["prj"], hi, P["hi"]
    assert s["sources"] == ["segments", "map"]
    assert s["segments"]["reused"], "the Class2D's stored spectra are used, no images read"
    rm, rs = _rank(s["candidates"], "map"), _rank(s["candidates"], "segments")
    assert rm is not None and rm <= 3 and rs is not None and rs <= 3, s["candidates"]
    for f in (hs.FILE, hs.MAP_FILE, "aligned.mrc", hj.INDEX_FILES["map"], hj.INDEX_FILES["segments"]):
        assert j.find(f), f
    # the viewer's endpoints read this job's own two sets of spectra
    st = hs.state(prj, j.id)
    assert [v["tag"] for v in st["variants"]] == ["segments", "map"] and st["variant_groups"]["map"][0]["n"] == 24
    assert "helix" not in jobinputs.holds(prj, j)            # nothing chosen: no symmetry held


def test_map_axis_found(P):
    """The default axis "auto" (the density's principal axis put on z) on the phantom: the truth ranks as with "z"."""
    prj = P["prj"]
    j = jobs.new_job(prj, "HelicalIndex", {"map": P["rh"].id}, dict(azimuths=24, point_group="C3"))
    s = jobs.registry()["HelicalIndex"].run(prj, j, log=lambda *a: None)
    r = _rank(s["candidates"], "map")
    assert r is not None and r <= 3, s["candidates"]


def test_choose_then_refine(P, hi):
    prj, j = P["prj"], P["hi"]
    with pytest.raises(ValueError, match="choose a symmetry on HelicalIndex"):
        jobs.new_job(prj, "Refine3D", {"particles": P["rh"].id, "helix": j.id})
    from celeris.jobworkflows import context
    assert context(prj, "Refine3D", {"helix": str(j.id)})["from_helix"] == []
    best =next(r for r in prj.summary_of(j)["candidates"] if r["source"] == "map" and r["sym"] == SYM)
    out = hj.choose(prj, j.id, best["rise_a"], best["twist_deg"], best["sym"], source=f"map #{best['rank']}")
    assert out["chosen"]["sym"] == SYM and not out["copied"]
    assert "helix" in jobinputs.holds(prj, prj.job(j.id))
    assert jobs.registry()["HelicalIndex"].key(prj.summary_of(j)).startswith("chosen")
    cx = context(prj, "Refine3D", {"helix": str(j.id)})           # the form's fill (/api/project/context)
    assert cx["from_helix"] == ["helical_rise_a", "helical_sym", "helical_twist_deg"]
    assert cx["settings"]["helical_sym"] == SYM and cx["helix_source"] == f"HelicalIndex {j.id:03d}"
    r = jobs.new_job(prj, "Refine3D", {"particles": P["rh"].id, "helix": j.id})
    assert r.params["helix"] == j.id and r.params["helical_sym"] == SYM
    assert r.params["helical_rise_a"] == best["rise_a"] and r.params["helical_twist_deg"] == best["twist_deg"]
    # the other hand of the twist is the user's choice; another rise is refused
    r2 = jobs.new_job(prj, "Refine3D", {"particles": P["rh"].id, "helix": j.id},
                      {"helical_twist_deg": -best["twist_deg"]})
    assert r2.params["helical_twist_deg"] == -best["twist_deg"]
    with pytest.raises(ValueError, match="holds rise"):
        jobs.new_job(prj, "Refine3D", {"particles": P["rh"].id, "helix": j.id}, {"helical_rise_a": 9.0})
    # a choice made again once a job used it: asked, then a copy carries it
    again = hj.choose(prj, j.id, RISE, TWIST, "C1")
    assert again.get("needs_choice") and {u["id"] for u in again["users"]} >= {r.id}
    assert prj.summary_of(j)["chosen"]["sym"] == SYM
    cp = hj.choose(prj, j.id, RISE, TWIST, "C1", copy=True)
    c = prj.job(cp["job"])
    assert cp["copied"] and c.id != j.id and prj.summary_of(c)["chosen"]["sym"] == "C1"
    assert c.find(hs.MAP_FILE) and "helix" in jobinputs.holds(prj, c)
    for x in (r, r2):
        prj.set_status(x, "cancelled")


def test_refused_inputs(P, hi):
    prj = P["prj"]
    with pytest.raises(ValueError, match="give the filament segments"):
        jobs.new_job(prj, "HelicalIndex", {}, {})
    with pytest.raises(ValueError, match="no filament segments"):
        jobs.new_job(prj, "HelicalIndex", {"segments": P["c2"].id}, {})
    sug = jobinputs.suggest_next(prj, P["fc2"].id)
    assert any(x["type"] == "HelicalSymmetry" and x["inputs"] == {"segments": P["fc2"].id} for x in sug), sug
    c = hj.copy_job(prj, P["hi"])                     # (a choice of its own: not the one test_choose_then_refine makes)
    hj.choose(prj, c.id, RISE, TWIST, SYM)
    sug = jobinputs.suggest_next(prj, c.id)
    assert any(x["type"] == "Refine3D" and x["inputs"].get("helix") == c.id for x in sug), sug


def test_lattice_follow_up_takes_the_chosen_symmetry(P, hi):
    """A HelicalSearch with a HelicalIndex as its index and then_refine lattice refines the symmetry the user chose
    there, in the user's hand - not the index's best candidate with its twist made positive."""
    import torch

    from celeris import helsearch as hsr
    prj = P["prj"]
    c = hj.copy_job(prj, P["hi"])                     # a fresh finished HelicalIndex: no job uses its choice
    out = hj.choose(prj, c.id, RISE, -TWIST, SYM, source="typed")
    assert not out.get("needs_choice") and out["chosen"]["twist_deg"] == -TWIST
    s = hsr.HelicalSearchSettings(then_refine="lattice")
    seeds, info = hsr.index_seeds(prj, c.id, s, log=lambda *a: None)
    assert info["chosen"]["twist_deg"] == -TWIST and info["top"]
    sj = prj.new_job("HelicalSearch", dict(map=P["rh"].id, index=c.id, then_refine="lattice"), [P["rh"], c], "hs")
    r = dict(index_info=info, warnings=[], n=1, landscape=dict(peaks=None), aligned=torch.zeros(4, 4, 4), apix=1.0)
    plan = hsr.queue_then(prj, sj, s, dict(rise_a=2.5, twist_deg=0.0, sym="C1"), r, log=lambda *a: None)
    assert plan["kind"] == "lattice"
    lj = prj.job(plan["refine"])
    assert lj.params["helical_start"] == "lattice"
    assert (lj.params["helical_rise_a"], lj.params["helical_twist_deg"], lj.params["helical_sym"]) == \
        (RISE, -TWIST, SYM), lj.params
    prj.set_status(lj, "cancelled")


def test_fourier_crop_keeps_the_centre_voxel_of_odd_boxes():
    """The map cropped for the spectra (and written as aligned.mrc) keeps its centre voxel n // 2 at b // 2 for odd
    sizes too (an odd box put it up to half a voxel off); even sizes as before."""
    for n, b in ((41, 20), (41, 21), (40, 21), (40, 20)):
        c = torch.arange(n, dtype=torch.float32) - n // 2
        z, y, x = torch.meshgrid(c, c, c, indexing="ij")
        v = torch.exp(-(x ** 2 + y ** 2 + z ** 2) / (2 * 3.0 ** 2))
        out = hj.fourier_crop(v, b)
        g = torch.arange(b, dtype=torch.float32)
        w = out.clamp_min(0)
        com = [float((w.sum(dims) * g).sum() / w.sum()) for dims in ((1, 2), (0, 2), (0, 1))]
        assert all(abs(cm - b // 2) < 0.02 for cm in com), (n, b, com)
        assert abs(float(out.sum()) * (n / b) ** 3 - float(v.sum())) < 1e-3 * float(v.sum())


def test_a_search_that_read_the_choice_stops_a_change_in_place(P, hi):
    """A HelicalSearch that ran with a HelicalIndex as its index (it read the choice), and a Refine3D made with the
    choice that was stopped after it started: the choice is not changed in place, a copy is offered."""
    prj = P["prj"]
    c = hj.copy_job(prj, P["hi"])
    assert not hj.choose(prj, c.id, RISE, TWIST, SYM).get("needs_choice")
    sj = prj.new_job("HelicalSearch", dict(map=P["rh"].id, index=c.id), [P["rh"], c], "hs_read")
    prj.set_status(sj, "queued", {})
    assert not hj.users_of(prj, c)                       # queued: it has not read the choice yet
    prj.set_status(sj, "finished", {})
    again = hj.choose(prj, c.id, RISE, -TWIST, SYM)
    assert again.get("needs_choice") and [u["id"] for u in again["users"]] == [sj.id]
    assert prj.summary_of(c)["chosen"]["twist_deg"] == TWIST
    cp = hj.choose(prj, c.id, RISE, -TWIST, SYM, copy=True)
    assert cp["copied"] and prj.summary_of(prj.job(cp["job"]))["chosen"]["twist_deg"] == -TWIST
    prj.set_status(sj, "cancelled", {})
    c2 = hj.copy_job(prj, P["hi"])
    hj.choose(prj, c2.id, RISE, TWIST, SYM)
    r = jobs.new_job(prj, "Refine3D", {"particles": P["rh"].id, "helix": c2.id})
    prj.update_params(prj.job(r.id), run_started=1.0)
    prj.set_status(prj.job(r.id), "cancelled", {})
    assert [u["id"] for u in hj.users_of(prj, c2)] == [r.id]      # it ran with the choice


@pytest.mark.parametrize("kind", ["HelicalIndex", "HelicalScan"])
def test_a_choice_clears_the_nothing_chosen_warning(tmp_path, kind):
    """A finished index / scan says "nothing is chosen yet" until a symmetry is chosen on its page. A successful choice
    wrote `chosen` and left the warning, so the page showed the chosen values and the warning together."""
    from celeris.project import Project
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job(kind, {}, [], "x")
    prj.set_status(j, "finished", dict(warnings=["nothing is chosen yet: choose a symmetry on this page", "other"]))
    out = hj.choose(prj, j.id, 4.75, -1.0, "C1")
    s = prj.summary_of(prj.job(j.id))
    assert out["chosen"]["rise_a"] == 4.75 and s["warnings"] == ["other"], s


def test_a_typed_hand_reaches_a_per_class_consumer(tmp_path):
    """A helix input on a job whose helical settings are one per class (HeteroRefine): a twist typed with the other
    hand keeps it - as one value (coerce's (-94,)), as a text list and per class, a class left at 0 taking the held
    twist in its place. One typed value lost its sign (the held +94 was refined: the mirrored screw)."""
    from dataclasses import dataclass
    from types import SimpleNamespace as NS
    with open(tmp_path / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(dict(chosen=dict(rise_a=8.0, twist_deg=94.0, sym="C1")), fh)
    job = NS(type="HelicalIndex", status="finished", path=str(tmp_path), id=7, name="007_HelicalIndex")
    prj = NS(job=lambda r: job)

    @dataclass
    class Per:
        helical_rise_a: tuple = ()

    @dataclass
    class One:
        helical_rise_a: float = 0.0
    per, one = NS(type="HeteroRefine", settings=Per), NS(type="Refine3D", settings=One)

    def twist(spec, v):
        return hj.fill_settings(prj, spec, 7, dict(helical_twist_deg=v))[1]["helical_twist_deg"]
    assert twist(one, -94.0) == -94.0
    assert twist(per, (-94.0,)) == (-94.0,)
    assert twist(per, "-94") == (-94.0,)
    assert twist(per, "-94,-94") == (-94.0, -94.0)
    assert twist(per, (-94.0, -94.0)) == (-94.0, -94.0)
    assert twist(per, [94.0, 0, -94.0]) == (94.0, 94.0, -94.0)
    assert twist(per, ()) == (94.0,) and twist(per, (0.0, 0.0)) == (94.0,) and twist(per, None) == (94.0,)
    with pytest.raises(ValueError, match="several values"):
        twist(per, (94.0, 30.0))
    # one rule for an empty entry where the values are compared and where the hands are restored: -0.0 counted as a
    # second value ("several values") and a trailing comma made a second class
    assert twist(per, (-94.0, -0.0)) == (-94.0, 94.0)
    assert twist(per, "-94, -0.0, 0e0") == (-94.0, 94.0, 94.0)
    assert twist(per, "-94,") == (-94.0,) and twist(per, "-94;;") == (-94.0,)
    assert twist(per, "-94,,94") == (-94.0, 94.0, 94.0)
    assert twist(per, (-0.0,)) == (94.0,) and twist(per, "0,") == (94.0,)
    # a list keeps its positions: a blank last entry is a class left empty (it takes the held twist), not dropped
    assert twist(per, [-94.0, ""]) == (-94.0, 94.0) and twist(per, (-94.0, None)) == (-94.0, 94.0)
    with pytest.raises(ValueError, match="not a list of numbers"):
        twist(per, "94,abc")
    # the job type whose helical settings are one per class
    from celeris import jobs
    het = jobs.registry()["HeteroRefine"]
    out = hj.fill_settings(prj, het, 7, dict(helical_twist_deg="-94,0,", helical_rise_a="8,"))[1]
    assert out["helical_twist_deg"] == (-94.0, 94.0) and out["helical_rise_a"] == (8.0,)
    assert out["helical_sym"] == ("C1",)

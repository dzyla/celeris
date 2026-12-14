# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Results gallery (results_api.py, web/results.js): every finished 2D class set, particle set and 3D map of a
project as cards, from the catalog, the summaries and the map catalog; sorted by job number, resolution (none last),
newest, particles; a class map as "job:class"; the rejected half of a 2D selection listed as such; a 300-job catalog
listed fast. A synthetic project: nothing runs, no GPU.

    pytest -q tests/test_results_gallery.py
"""
import time

import numpy as np
import pytest
import torch

from celeris import jobs, jobspec
from celeris import results_api as ra
from celeris.project import Project

N = 40


def _poses(n, rng, **extra):
    return dict(uid=np.arange(n, dtype=np.int64), rot=rng.uniform(-180, 180, n).astype(np.float32),
                tilt=rng.uniform(0, 180, n).astype(np.float32), psi=rng.uniform(-180, 180, n).astype(np.float32),
                shift_x_a=np.zeros(n, np.float32), shift_y_a=np.zeros(n, np.float32),
                half=(np.arange(n) % 2).astype(np.uint8), **extra)


def _maps(job, prefix="", box=16, apix=2.0):
    from celeris import abinitio as ab
    g = torch.linspace(-1, 1, box)
    r = torch.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    for nm in ("map", "map_nomask", "half1_unfil", "half2_unfil"):
        ab._save_mrc(job.out(f"{prefix}{nm}.mrc"), torch.exp(-(r / 0.4) ** 2), apix)
    ab._save_mrc(job.out(f"{prefix}mask.mrc"), (r < 0.8).float(), apix)


def _refine(prj, parts, res, rng, label="r3"):
    r3 = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(particles=parts.id), [parts], label)
    prj.table(r3, "particles").write(_poses(N, rng), np.ones(N, np.uint32))
    _maps(r3)
    prj.set_status(r3, "finished", dict(resolution_a=res, sym="C1", particles=N, box=16, apix=2.0))
    return r3


@pytest.fixture()
def P(tmp_path):
    rng = np.random.default_rng(0)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.new_job("Extract", dict(picks=99, micrographs=98, box=16, out_apix=2.0), [], "ex")
    prj.table(ex, "particles").write(dict(uid=np.arange(N, dtype=np.int64)), np.ones(N, np.uint32))
    prj.set_status(ex, "finished", dict(particles=N, box=16, apix=2.0))
    c2 = prj.new_job("Class2D", dict(particles=ex.id), [ex], "c2")
    prj.table(c2, "particles").write(dict(uid=np.arange(N, dtype=np.int64), cls=(np.arange(N) % 4).astype(np.int16)),
                                     np.ones(N, np.uint32))
    prj.write_mrc(c2.out("classes.mrcs"), rng.normal(size=(4, 16, 16)).astype(np.float32), 2.0)
    prj.set_status(c2, "finished", dict(particles=N, classes=4))
    sel = jobs.select_classes(prj, c2, [1, 3])
    rej = prj.job(sel.params["rejected_job"])
    r_bad = _refine(prj, sel, 6.0, rng, "bad")
    r_good = _refine(prj, sel, 3.1, rng, "good")
    het = prj.new_job("HeteroRefine", dict(particles=sel.id, poses=r_good.id, references=[str(r_good.id)] * 2),
                      [sel, r_good], "het")
    prj.table(het, "particles").write(_poses(N, rng, cls=(np.arange(N) % 2).astype(np.int16)), np.ones(N, np.uint32))
    for k in (1, 2):
        _maps(het, f"class{k:02d}_")
    prj.set_status(het, "finished", dict(particles=N, classes=2, class_table=[
        dict(cls=1, particles=25, share=0.62, resolution_a=4.5), dict(cls=2, particles=15, share=0.38, resolution_a=8.0)]))
    imp = prj.new_job("ImportMap", dict(), [], "emdb")          # a map with no resolution
    from celeris import abinitio as ab
    ab._save_mrc(imp.out("map.mrc"), torch.rand(16, 16, 16), 2.0)
    prj.set_status(imp, "finished", dict(box=16, apix=2.0))
    q = prj.new_job("Refine3D", dict(particles=sel.id), [sel], "queued")      # not finished: not listed
    mc = prj.new_job("MotionCtf", dict(), [], "mics")                          # micrographs, picks, model, mask
    prj.set_status(mc, "finished", dict(micrographs=24))
    import os
    os.makedirs(os.path.join(mc.data_path, "Preview"), exist_ok=True)
    from PIL import Image
    Image.new("L", (8, 8)).save(os.path.join(mc.data_path, "Preview", "m1.png"))
    pk = prj.new_job("Pick", dict(micrographs=mc.id), [mc], "picks")
    prj.set_status(pk, "finished", dict(picks=1234))
    fm = prj.new_job("FitModel", dict(), [], "fit")
    prj.set_status(fm, "finished", dict(cc_mask=0.81, atoms=5000))
    mk = prj.new_job("MaskCreate", dict(), [], "mask")
    ab._save_mrc(mk.out("mask.mrc"), torch.ones(16, 16, 16), 2.0)
    prj.set_status(mk, "finished", dict(box=16, apix=2.0))
    return dict(prj=prj, ex=ex, c2=c2, sel=sel, rej=rej, bad=r_bad, good=r_good, het=het, imp=imp, q=q, mc=mc, pk=pk,
                fm=fm, mk=mk)


def h_path_ok(P, by):
    from celeris.jobinputs import map_file
    return all(by[("map", f"{P['het'].id}:{k}")]["path"] == P["prj"].rel(map_file(P["het"], k)) for k in (1, 2))


def test_cards_kinds_and_refs(P):
    cards = ra.results(P["prj"])
    by = {(c["kind"], c["ref"]): c for c in cards}
    ids = {c["id"] for c in cards}
    assert P["q"].id not in ids
    assert ("2d", str(P["c2"].id)) in by and by[("2d", str(P["c2"].id))]["classes"] == 4
    s = by[("2d", str(P["sel"].id))]                         # a 2D selection: a class set and a particle set
    assert s["kinds"] == ["2d", "particles"] and s["particles"] == 20 and s["classes"] == 2 and not s.get("rejected")
    assert s["picture"] == "classpreview" and s["box"] == 16 and s["apix"] == 2.0
    r = by[("2d", str(P["rej"].id))]                         # its rejected half, listed as such
    assert r["rejected"] and r["rejected_of"] == P["sel"].name and r["particles"] == 20
    e = by[("particles", str(P["ex"].id))]
    assert e["kinds"] == ["particles"] and e["particles"] == N and e["picture"] == "particles" and e["poses"] is None
    m = by[("map", str(P["good"].id))]
    assert m["resolution_a"] == 3.1 and m["sym"] == "C1" and m["box"] == 16
    from celeris.jobinputs import map_file                   # the 3D button opens the map its picture shows
    assert m["path"] == P["prj"].rel(map_file(P["good"])) and m["path"].endswith("_map.mrc")
    assert h_path_ok(P, by)
    h1, h2 = by[("map", f"{P['het'].id}:1")], by[("map", f"{P['het'].id}:2")]     # class maps as "job:class"
    assert (h1["cls"], h1["particles"], h1["resolution_a"]) == (1, 25, 4.5) and h2["resolution_a"] == 8.0
    assert by[("map", str(P["imp"].id))]["resolution_a"] is None
    assert sum(c["kind"] == "map" for c in cards) == 6        # bad, good, het 1 / 2, the import, the MaskCreate mask


def test_2d_cards_give_the_class_images_grid(P):
    """A 2D card names the class images' grid (the Class2D's working box: 8 px at 4 A here) beside the particles' (16 px
    at 2 A): the Results page shows the first under 2D classes, the second under Particles."""
    prj = P["prj"]
    prj.write_mrc(P["c2"].out("classes.mrcs"), np.zeros((4, 8, 8), np.float32), 4.0)
    by = {(c["kind"], c["ref"]): c for c in ra.results(prj)}
    for job in (P["c2"], P["sel"], P["rej"]):
        c = by[("2d", str(job.id))]
        assert (c["class_box"], c["class_apix"]) == (8, 4.0) and (c["box"], c["apix"]) == (16, 2.0), c


def test_sort_orders(P):
    cards = ra.results(P["prj"])
    ids = [c["id"] for c in ra.sort_cards(cards, "id-desc")]
    assert ids == sorted(ids, reverse=True)
    assert [c["id"] for c in ra.sort_cards(cards, "id-asc")] == sorted(ids)
    res = [c["resolution_a"] for c in ra.sort_cards(cards, "res")]
    known = [x for x in res if x is not None]
    assert known == sorted(known) and known[0] == 3.1
    assert all(x is None for x in res[len(known):])           # none last
    n = [c["particles"] for c in ra.sort_cards(cards, "particles")]
    assert [x for x in n if x is not None] == sorted([x for x in n if x is not None], reverse=True)
    assert n[-1] is None or all(x is None for x in n[n.index(None):])
    with pytest.raises(ValueError):
        ra.sort_cards(cards, "size")


def test_map_cards_preserve_validation_evidence(P):
    prj, job = P["prj"], P["good"]
    record = dict(status="compromised", summary="The half maps share a reference")
    prj.write_summary(job, dict(prj.summary_of(job), validation=record))
    card = next(c for c in ra.results(prj) if c["kind"] == "map" and c["id"] == job.id)
    assert card["validation"] == record
    legacy = next(c for c in ra.results(prj) if c["kind"] == "map" and c["id"] == P["bad"].id)
    assert legacy["validation"] is None


def test_api(P, tmp_path):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    from celeris import abinitio as ab
    prj = P["prj"]
    c = TestClient(create(str(tmp_path / "web"), project_dir=prj.root))
    d = c.get("/api/project/results", params={"sort": "res"}).json()
    assert d["counts"] == {"2d": 3, "particles": 3, "map": 6, "mask": 1, "micrographs": 1, "picks": 1, "model": 1,
                           "tomo": 0}
    assert d["cards"][0]["ref"] == str(P["good"].id) and d["cards"][-1]["resolution_a"] is None
    assert c.get("/api/project/results", params={"since": d["key"]}).json() == {"key": d["key"], "unchanged": True}
    m = c.get("/api/project/results", params={"kind": "map"}).json()["cards"]
    assert {x["kind"] for x in m} == {"map"} and len(m) == 6
    mask = [x for x in m if x.get("mask")]
    assert len(mask) == 1 and mask[0]["type"] == "MaskCreate"                  # once, though it is also a main row
    by = {x["kind"]: x for x in d["cards"] if x["kind"] in ("micrographs", "picks", "model")}
    assert by["micrographs"]["count"] == 24 and by["picks"]["count"] == 1234 and by["model"]["model"]["cc"] == 0.81
    assert c.get("/api/project/results/thumb", params={"job": P["mc"].id}).status_code == 200   # its preview
    assert c.get("/api/project/results/thumb", params={"job": P["fm"].id}).status_code == 204   # nothing drawn yet
    png = b"\x89PNG\r\n\x1a\n" + bytes(64)
    for f in ("model_fsc.png", "residue_scores.png"):                 # a model's plots are no picture of it: the icon
        with open(P["fm"].out(f), "wb") as fh:
            fh.write(png)
    assert c.get("/api/project/results/thumb", params={"job": P["fm"].id}).status_code == 204
    with open(P["fm"].out("model_views.png"), "wb") as fh:
        fh.write(png)
    r = c.get("/api/project/results/thumb", params={"job": P["fm"].id})
    assert r.status_code == 200 and r.content == png
    assert c.get("/api/project/results", params={"kind": "nope"}).status_code == 400
    _maps(P["q"])
    prj.set_status(P["q"], "finished", dict(resolution_a=2.5, particles=N))     # a new result: a new key
    d2 = c.get("/api/project/results", params={"since": d["key"]}).json()
    assert d2["key"] != d["key"] and any(x["id"] == P["q"].id for x in d2["cards"])
    # an ImportMap holds a model only when it was given a PDB entry (jobinputs.OPTIONAL_HOLDS): the one above has none
    # (no model card); one that wrote its model.cif has one
    pdb = prj.new_job("ImportMap", dict(pdb_id="1ABC"), [], "pdb")
    ab._save_mrc(pdb.out("map.mrc"), torch.rand(16, 16, 16), 2.0)
    with open(pdb.out("model.cif"), "w", encoding="utf-8") as f:
        f.write("data_x\n")
    prj.set_status(pdb, "finished", dict(box=16, apix=2.0))
    models = c.get("/api/project/results", params={"kind": "model"}).json()["cards"]
    assert sorted(x["id"] for x in models) == sorted([P["fm"].id, pdb.id])
    assert c.get("/api/project/classpreview", params={"job": P["sel"].id}).status_code == 200
    assert c.get("/api/project/results/particles.png", params={"job": P["ex"].id}).status_code == 404   # no stacks


def test_many_jobs_fast(tmp_path):
    """300 finished jobs (extractions, 2D runs and selections, refinements with maps): listed in seconds, every one."""
    rng = np.random.default_rng(1)
    prj = Project(str(tmp_path / "big"))
    n_ref = 0
    for i in range(60):
        ex = prj.new_job("Extract", dict(picks=99, micrographs=98, box=16, out_apix=2.0), [], f"ex{i}")
        prj.table(ex, "particles").write(dict(uid=np.arange(N, dtype=np.int64)), np.ones(N, np.uint32))
        prj.set_status(ex, "finished", dict(particles=N, box=16, apix=2.0))
        c2 = prj.new_job("Class2D", dict(particles=ex.id), [ex], f"c{i}")
        prj.table(c2, "particles").write(dict(uid=np.arange(N, dtype=np.int64), cls=(np.arange(N) % 4).astype(np.int16)),
                                         np.ones(N, np.uint32))
        prj.set_status(c2, "finished", dict(particles=N, classes=4))
        sel = jobs.select_classes(prj, c2, [1, 2])           # (and its rejected half: 4 jobs so far)
        _refine(prj, sel, float(rng.uniform(3, 9)), rng, f"r{i}")
        n_ref += 1
    rows = prj.jobs()
    assert len(rows) == 300
    t0 = time.perf_counter()
    cards = ra.results(prj)
    dt = time.perf_counter() - t0
    assert sum(c["kind"] == "map" for c in cards) == n_ref and sum("2d" in c["kinds"] for c in cards) == 180
    assert dt < 20, dt

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Final marks, the publication report (flowchart, methods, settings) from the final jobs' lineage, and jobs whose
process died no longer shown running.

    pytest -q tests/test_report.py
"""
import json
import os

from celeris.project import Project
from celeris.report import chain, job_settings, project_report


def _project(tmp_path):
    p = Project(str(tmp_path / "prj"))
    imp = p.new_job("Import", dict(root="/data", pattern="*.tif"), [], "movies")
    p.set_status(imp, "finished", dict(movies=24))
    c2 = p.new_job("Class2D", dict(n_classes=80, diameter_a=180.0), [imp], "k80")
    p.set_status(c2, "finished", dict(particles=1000, classes=80))
    r1 = p.new_job("Refine3D", dict(sym="C8", local_reg=True, particles=c2.id), [c2], "lr")
    p.set_status(r1, "finished", dict(particles=1000, particles_used=900, resolution_solvent_mask_a=3.6,
                                     resolution_unmasked_a=4.0, map="jobs/x/map.mrc"))
    side = p.new_job("Refine3D", dict(sym="C1"), [c2], "side")     # not in the final chain
    p.set_status(side, "finished", dict(resolution_solvent_mask_a=4.5))
    return p, imp, c2, r1, side


def test_final_report(tmp_path):
    p, imp, c2, r1, side = _project(tmp_path)
    p.mark_final(r1, note="Figure 2")
    assert list(p.final_marks()) == [r1.id] and p.final_marks()[r1.id]["note"] == "Figure 2"
    assert [j.id for j in chain(p, [r1.id])] == [imp.id, c2.id, r1.id]           # the side branch is not in it
    shown, full = job_settings(p.job(r1.id))
    assert shown["sym"] == "C8" and shown["local_reg"] is True and "particles" not in full and "run_pid" not in full
    r = project_report(p)
    for k in ("flowchart", "flowchart_svg", "methods", "settings"):
        assert os.path.exists(p.abs(r[k])), k
    text = open(p.abs(r["methods"]), encoding="utf-8").read()
    assert "Refine3D" in text and "3.6" in text and "Figure 2" in text and f"job {side.id:03d}" not in text
    p.mark_final(r1, final=False)
    assert p.final_marks() == {}


def _full_project(tmp_path):
    """Import -> MotionCtf -> Extract -> Refine3D -> Sharpen (final) -> ModelValidate (final), and a side branch."""
    p = Project(str(tmp_path / "prj"))
    imp = p.new_job("Import", dict(root="/data", pattern="*.tif"), [], "movies")
    p.set_status(imp, "finished", dict(movies=24))
    mc = p.new_job("MotionCtf", dict(apix=0.885, bin=1, kv=300, dose_total=50.0, movie_frames=40), [imp], "mc")
    p.set_status(mc, "finished", dict(micrographs=24, defocus_a=dict(min=8000.0, max=21000.0)))
    ex = p.new_job("Extract", dict(box_px=256), [mc], "ex")
    p.set_status(ex, "finished", dict(particles=7000))
    side = p.new_job("Class2D", dict(n_classes=50), [ex], "side")
    p.set_status(side, "finished", dict(particles=7000, classes=50))
    r = p.new_job("Refine3D", dict(sym="D2", particles=ex.id), [ex], "r")
    p.set_status(r, "finished", dict(particles=7000, particles_used=5000, resolution_solvent_mask_a=2.9, apix=0.885,
                                    box=256, sym="D2", resolution_unmasked_a=3.5))
    sh = p.new_job("Sharpen", dict(refine=r.id), [r], "sh")
    p.set_status(sh, "finished", dict(resolution_solvent_mask_a=2.88, b_factor=-60.0,
                                     local_resolution=dict(median_a=3.0, p05_a=2.5, p95_a=6.0)))
    os.makedirs(os.path.join(sh.path, "data"), exist_ok=True)
    with open(os.path.join(sh.path, "data", f"j{sh.id:03d}_fsc.json"), "w", encoding="utf-8") as f:
        json.dump(dict(spatial_frequency_inv_a=[i / 200 for i in range(100)], main_curve="corrected", resolution_a=2.88,
                       curves=dict(corrected=[1 - i / 120 for i in range(100)])), f)
    mv = p.new_job("ModelValidate", dict(map=sh.id), [sh], "mv")
    p.set_status(mv, "finished", {"map_model_masked_0.5_a": 2.95, "cc_mask": 0.84, "q_mean": 0.61, "atoms": 9000,
                                  "heavy_atoms": 4800, "chains": 4, "bond_rmsd": 0.004, "rama_favoured_pct": 97.1, "clash_score": 1.5})
    p.mark_final(sh, note="Figure 2")
    p.mark_final(mv, note="model")
    return p, dict(imp=imp, mc=mc, ex=ex, side=side, r=r, sh=sh, mv=mv)


def test_report_data_table1_and_route(tmp_path):
    from celeris.report import report_data, table1, table1_csv, lanes
    p, j = _full_project(tmp_path)
    d = report_data(p)
    ids = [s["id"] for s in d["steps"]]
    assert ids == [j[k].id for k in ("imp", "mc", "ex", "r", "sh", "mv")]                  # the side branch is out
    assert d["lanes"] >= 1 and all(0 <= s["lane"] < d["lanes"] for s in d["steps"])
    st = {s["id"]: s for s in d["steps"]}
    assert st[j["sh"].id]["final"] and st[j["sh"].id]["note"] == "Figure 2" and not st[j["r"].id]["final"]
    assert st[j["mv"].id]["quality"] == dict(v=2.95, u="Å", c="map-model FSC 0.5")       # the model's fit, not the map's
    assert any(lab == "Symmetry" or lab.startswith("Symmetry") for lab, _ in st[j["r"].id]["chips"])
    card = {c["type"]: c for c in d["finals"]}
    assert card["Sharpen"]["resolution_a"] == 2.88 and card["Sharpen"]["particles"] == 5000
    assert card["Sharpen"]["fsc"]["resolution_a"] == 2.88 and len(card["Sharpen"]["fsc"]["x"]) <= 100
    assert card["ModelValidate"]["model"]["cc_mask"] == 0.84 and card["ModelValidate"]["map_job"] == j["sh"].name
    assert d["references"] and d["methods"] and card["Sharpen"]["note"] == "Figure 2" and "Sharpen" in d["methods_md"]
    # Table 1: one column (the final model joins its map's), values with their source job, missing ones None
    t = table1(p, [j["sh"].id, j["mv"].id])
    assert [c["head"] for c in t["columns"]] == [f"{j['sh'].id:03d} Sharpen + {j['mv'].id:03d} ModelValidate"]
    rows = {r["key"]: r["cells"][0] for s in t["sections"] for r in s["rows"]}
    assert rows["voltage"]["v"] == "300" and rows["voltage"]["src"] == f"{j['mc'].id:03d}"
    assert rows["defocus"]["v"] == "0.80–2.10" and rows["dose_frame"]["v"] == "1.25"
    assert rows["initial"]["v"] == "7,000" and rows["final"]["v"] == "5,000" and rows["b"]["v"] == "-60"
    assert rows["magnification"] is None and rows["molprobity"] is None                  # not held: stays missing
    assert rows["bond"]["v"] == "0.004" and rows["cc_mask"]["v"] == "0.84"
    assert rows["atoms"]["v"] == "4,800"                                   # non-hydrogen atoms, not every atom
    csv_text = table1_csv(t)
    assert "Voltage (kV),300" in csv_text.replace('"', "") and "Magnification" in csv_text
    # a model alone (its map not final) gets a column with its map
    t2 = table1(p, [j["mv"].id])
    assert len(t2["columns"]) == 1 and t2["columns"][0]["map"] == j["sh"].name
    lane, n = lanes([j[k] for k in ("imp", "mc", "ex", "side", "r")])
    assert n == 2 and lane[j["side"].id] != lane[j["r"].id] and lane[j["imp"].id] == lane[j["mc"].id]


def test_report_files_flowchart_themes_and_endpoints(tmp_path):
    import zipfile
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.report import project_report, bundle
    p, j = _full_project(tmp_path)
    light = project_report(p, theme="light")
    dark = project_report(p, theme="dark")
    for r in (light, dark):
        for k in ("flowchart", "flowchart_svg", "methods", "settings", "table1", "table1_md", "bib"):
            assert os.path.exists(p.abs(r[k])), k
    svg_l, svg_d = (open(p.abs(r["flowchart_svg"]), encoding="utf-8").read() for r in (light, dark))
    assert "Processing workflow" in svg_l and svg_l != svg_d and "FINAL" in svg_l
    md = open(p.abs(light["methods"]), encoding="utf-8").read()
    assert "Table 1" in md and "| Voltage (kV) | 300 |" in md.replace("  ", " ")
    z = zipfile.ZipFile(p.abs(bundle(p)))
    names = set(z.namelist())
    assert {"methods.md", "table1.csv", "settings.csv", "references.bib", "flowchart.svg", "flowchart.dark.svg"} <= {
        os.path.basename(n) for n in names}

    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    H = {"x-celeris-project": p.root}
    d = c.get("/api/project/report/data", headers=H).json()
    assert [f["type"] for f in d["finals"]] == ["Sharpen", "ModelValidate"]
    d1 = c.get("/api/project/report/data", params=dict(jobs=str(j["sh"].id)), headers=H).json()
    assert [f["type"] for f in d1["finals"]] == ["Sharpen"]
    r = c.get("/api/project/report/download", params=dict(what="table1"), headers=H)
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"] and b"Voltage" in r.content
    r = c.get("/api/project/report/download", params=dict(what="flowchart", theme="dark"), headers=H)
    assert r.status_code == 200 and r.content.startswith(b"<?xml")
    assert c.get("/api/project/report/download", params=dict(what="nothing"), headers=H).status_code == 400
    assert c.get("/web/report.js").status_code == 200
    p.mark_final(j["sh"], final=False)
    p.mark_final(j["mv"], final=False)
    r = c.get("/api/project/report/data", headers=H)                    # nothing final: an empty report, not an error
    assert r.status_code == 200 and r.json()["empty"] and r.json()["finals"] == []


def test_dead_running_job_is_failed(tmp_path):
    p, *_ = _project(tmp_path)
    j = p.new_job("Class2D", dict(n_classes=10), [], "dies")                  # status running, this process
    assert p.reap_stale() == []                                              # its process is alive
    p.update_params(j, run_pid=2 ** 22 + 12345)                              # a process that does not exist
    assert p.reap_stale() == [j.name] and p.job(j.id).status == "failed"


def test_report_pdf_pages_bundle_and_endpoint(tmp_path):
    """report.pdf: A4 pages of the final results, the route (a page of its own), Table 1, methods and references;
    in the .zip, and sent by /report/download what=pdf."""
    import re
    import zipfile
    from fastapi.testclient import TestClient
    from celeris import reportpdf, webapp
    from celeris.report import bundle
    p, j = _full_project(tmp_path)
    out = reportpdf.write(p)
    assert out == os.path.join(p.root, "report", "report.pdf")
    data = open(out, "rb").read()
    assert data.startswith(b"%PDF")
    pages = len(re.findall(rb"/Type\s*/Page\b", data))
    assert pages >= 4                                   # results, route, Table 1, methods (+ references)
    assert re.search(rb"/MediaBox\s*\[\s*0 0 595\.44 841\.68", data)           # A4 (the route's page is its own size)
    assert not [f for f in os.listdir(os.path.dirname(out)) if f.endswith(".tmp")]
    z = zipfile.ZipFile(p.abs(bundle(p)))
    assert "report.pdf" in z.namelist()
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    r = c.get("/api/project/report/download", params=dict(what="pdf"), headers={"x-celeris-project": p.root})
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf" and r.content.startswith(b"%PDF")
    assert "report.pdf" in r.headers["content-disposition"]


def _class_project(tmp_path):
    """Extract -> Class2D (6 classes, classes.mrcs) -> Select (4 kept) -> HeteroRefine (2 class maps) -> Refine3D (final)."""
    import numpy as np
    from celeris.maputil import write_mrc
    p = Project(str(tmp_path / "prj"))
    ex = p.new_job("Extract", dict(box_px=32), [], "ex")
    p.set_status(ex, "finished", dict(particles=600))
    c2 = p.new_job("Class2D", dict(n_classes=6), [ex], "k6")
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:32, :32] - 16
    imgs = np.stack([np.exp(-((xx - k) ** 2 + yy ** 2) / 20.0) + 0.05 * rng.standard_normal((32, 32)) for k in range(6)]).astype(np.float32)
    write_mrc(c2.out("classes.mrcs"), imgs, 2.0)
    p.set_status(c2, "finished", dict(particles=600, classes=6, table=[dict(cls=str(k + 1), particles=50 + 20 * k) for k in range(6)]))
    sel = p.new_job("Select", dict(source=c2.id, classes=[2, 4, 5, 6]), [c2], "sel")
    p.set_status(sel, "finished", dict(particles=420))
    h = p.new_job("HeteroRefine", dict(n_classes=2, sym="C1"), [sel], "h2")
    z, y, x = np.meshgrid(*(np.arange(32) - 16,) * 3, indexing="ij")
    for k in (1, 2):
        write_mrc(h.out(f"class{k:02d}_map.mrc"), np.exp(-((x - 3 * k) ** 2 + y ** 2 + z ** 2) / 30.0).astype(np.float32), 2.0)
    p.set_status(h, "finished", dict(class_table=[dict(cls=1, particles=250, share=0.6, resolution_a=8.1),
                                                  dict(cls=2, particles=170, share=0.4, resolution_a=9.3)]))
    r = p.new_job("Refine3D", dict(sym="C1", particles=h.id), [h], "r")
    p.set_status(r, "finished", dict(resolution_solvent_mask_a=7.5))
    p.mark_final(r)
    return p, dict(ex=ex, c2=c2, sel=sel, h=h, r=r)


def test_report_classes_page_pdf_and_bundle(tmp_path):
    """The route's classes (reportclasses.py): listed in the report's data, drawn as PNG (2D with the selection's kept
    classes, 3D class surfaces) by /report/classes, in the PDF and the .zip only when asked."""
    import re
    import zipfile
    from fastapi.testclient import TestClient
    from celeris import reportpdf, webapp
    from celeris.report import bundle, report_data
    p, j = _class_project(tmp_path)
    d = report_data(p)
    by = {c["id"]: c for c in d["classes"]}
    assert set(by) == {j["c2"].id, j["h"].id}
    assert by[j["c2"].id]["kind"] == "2d" and by[j["c2"].id]["kept"] == [2, 4, 5, 6] and by[j["c2"].id]["by"] == f"{j['sel'].id:03d}"
    assert by[j["h"].id]["kind"] == "3d" and by[j["h"].id]["classes"] == 2
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    hd = {"x-celeris-project": p.root}
    for job in (j["c2"].id, j["h"].id):
        for q in ("preview", "high"):
            r = c.get("/api/project/report/classes", params=dict(job=job, quality=q, theme="dark"), headers=hd)
            assert r.status_code == 200 and r.content.startswith(b"\x89PNG"), (job, q, r.text[:200])
    pages = lambda b: len(re.findall(rb"/Type\s*/Page\b", b))
    plain = pages(open(reportpdf.write(p), "rb").read())
    with_cls = pages(open(reportpdf.write(p, classes="preview"), "rb").read())
    assert with_cls == plain + 2
    names = zipfile.ZipFile(p.abs(bundle(p, classes="preview"))).namelist()
    assert f"classes/classes_{j['c2'].id:03d}.png" in names and f"classes/classes_{j['h'].id:03d}.png" in names
    assert not [n for n in zipfile.ZipFile(p.abs(bundle(p))).namelist() if n.startswith("classes/")]
    r = c.get("/api/project/report/download", params=dict(what="pdf", classes="high"), headers=hd)
    assert r.status_code == 200 and pages(r.content) == plain + 2


def test_table1_states_the_all_atom_clashscore_when_the_validation_made_it(tmp_path):
    """A validation that placed hydrogens holds two numbers: clashscore (all-atom, the model page's Clashscore) and
    clash_score (heavy atoms, far lower). Table 1, the methods and the final card stated the heavy-atom one as
    "Clashscore": the tutorial's beta-galactosidase map with 6CVM read 0.12 there and 3.59 on the model page."""
    from celeris.report import report_data, table1, CLASH_ALL, CLASH_HEAVY
    p, j = _full_project(tmp_path)

    def clash():
        t = table1(p, [j["sh"].id, j["mv"].id])
        return {r["key"]: r["cells"][0] for s in t["sections"] for r in s["rows"]}["clash"]
    c = clash()                                                     # the fixture: a report without placed hydrogens
    assert c["v"] == "1.50" and c["note"] == CLASH_HEAVY
    assert "heavy-atom contacts 1.5" in report_data(p)["methods_md"]
    s = dict(p.summary_of(j["mv"]), clash_score=0.12, clashscore=3.59)
    p.write_summary(p.job(j["mv"].id), s)
    c = clash()
    assert c["v"] == "3.59" and c["note"] == CLASH_ALL
    d = report_data(p)
    assert "clashscore (all-atom) 3.59" in d["methods_md"] and "0.12" not in d["methods_md"]
    card = {x["type"]: x for x in d["finals"]}["ModelValidate"]
    assert card["model"]["clashscore"] == 3.59


def test_report_says_when_the_model_was_compared_with_the_mirrored_map(tmp_path):
    """An ab initio map has either hand. When FitModel finds the model in the mirrored map, it and the validation of
    its model compare the model with the mirror image of the map job's map; Table 1, its summary sentence and the
    methods gave those numbers beside that map with no word of it (the tutorial's beta-galactosidase run: cc 0.787
    mirrored against 0.140 as written)."""
    from celeris.report import report_data, table1
    p, j = _full_project(tmp_path)
    fm = p.new_job("FitModel", dict(map=j["sh"].id, model="6CVM"), [j["sh"]], "fit")
    p.set_status(fm, "finished", {"cc": 0.787, "cc_other_hand": 0.14, "hand_flipped": True, "cc_mask": 0.84,
                                  "map_model_masked_0.5_a": 3.04, "q_mean": 0.57, "heavy_atoms": 4800})
    with open(p.job(fm.id).out("map_fitted_into.mrc"), "wb") as f:
        f.write(b"\0" * 1024)
    mv = p.new_job("ModelValidate", dict(map=j["sh"].id, model_job=fm.id), [j["sh"], fm], "mv2")
    p.set_status(mv, "finished", {"map_model_masked_0.5_a": 3.04, "cc_mask": 0.84, "q_mean": 0.57, "heavy_atoms": 4800})
    p.mark_final(j["mv"], final=False)
    p.mark_final(mv, note="model")
    d = report_data(p, [j["sh"].id, mv.id])
    rows = {r["key"]: r["cells"][0] for s in d["table1"]["sections"] for r in s["rows"]}
    assert rows["model_hand"]["v"] == "mirrored map" and rows["model_hand"]["src"] == f"{fm.id:03d}"
    assert "mirror image of the map" in d["summary"][0]
    paras = {x["id"]: x for x in d["methods"]}
    assert paras[fm.id]["results"][0].startswith("compared with the MIRRORED map")
    assert f"fit {fm.id:03d}" in paras[mv.id]["results"][0]
    # the model in the map as written: no such row, the plain sentence
    p.write_summary(p.job(fm.id), dict(p.summary_of(fm), hand_flipped=False))
    d = report_data(p, [j["sh"].id, mv.id])
    assert "model_hand" not in {r["key"] for s in d["table1"]["sections"] for r in s["rows"]}
    assert "fits the map with" in d["summary"][0] and "MIRRORED" not in d["methods_md"]
    t = table1(p, [j["sh"].id, j["mv"].id])                        # a validation without a fit: nothing said
    assert "model_hand" not in {r["key"] for s in t["sections"] for r in s["rows"]}


def test_import_methods_list_its_settings_not_the_job_bookkeeping(tmp_path):
    """Import has its settings class in the movie registry, which the report did not look in: every parameter of the
    job counted as a setting changed by the user, so the methods of the tutorial's run read "Movies were imported.
    Settings: ... Number of beam-shift groups 0; RELION optics groups file ; ... Fsc bridge rule 2; Fsc leakage 2"."""
    from celeris.report import report_data
    p = Project(str(tmp_path / "prj"))
    imp = p.new_job("Import", dict(movies="/data/Movies/*.tiff", beam_tilt_groups="auto", n_beam_tilt_groups=0, optics_star="",
                                   root="/data/Movies"), [], "movies")
    p.set_status(imp, "finished", dict(movies=24))
    assert "fsc_bridge_rule" in p.job(imp.id).params                # (stamped on every new job: Project.new_job)
    shown, full = job_settings(p.job(imp.id))
    assert set(shown) == {"movies", "root"}, shown
    assert full["beam_tilt_groups"] == "auto"                       # (all of them stay in settings.csv)
    p.mark_final(imp)
    text = report_data(p)["methods_md"]
    assert "Fsc" not in text and "beam-shift groups" not in text and "*.tiff" in text


def test_imported_micrographs_are_not_said_to_be_motion_corrected(tmp_path):
    """The Import / MotionCtf / Extract jobs ImportMicrographs and ImportParticles make stand for data processed
    elsewhere: the methods said "Beam-induced motion was corrected ... and the CTF fitted per micrograph" of them, and
    Table 1 (and the EMDB recording details) gave 1 frame per movie and the whole dose as the exposure per frame."""
    from celeris import report
    p = Project(str(tmp_path / "prj"))
    imp = p.new_job("Import", dict(micrographs_of=1, made_by=1), [], "files")
    p.set_status(imp, "finished", dict(movies=3, frames=1, single_images=True))
    mc = p.new_job("MotionCtf", dict(from_micrographs=1, ctf_source="relion", in_place=True, made_by=1, apix=1.0,
                                     kv=300.0, dose_total=50.0, movie_frames=1), [imp], "mics")
    p.set_status(mc, "finished", dict(micrographs=3))
    ex = p.new_job("Extract", dict(), [mc], "ex")
    p.set_status(ex, "finished", dict(particles=100))
    rc = p.new_job("Reconstruct", dict(), [ex], "rec")
    p.set_status(rc, "finished", dict(resolution_a=4.0, particles=100))
    says = {j.type: report.paragraph_parts(p, p.job(j.id), 1)["sentence"] for j in (imp, mc)}
    assert "motion was corrected" not in says["MotionCtf"].lower() and "imported" in says["MotionCtf"]
    assert "CTF file" in says["MotionCtf"] and not says["Import"].startswith("Movies")
    cells = report._column(p, p.job(rc.id), None, {}, {})["cells"]
    assert {"frames", "dose_frame", "movies"}.isdisjoint(cells) and cells["dose"]["v"] == "50"
    # ImportParticles' stand-in jobs, and a plain MotionCtf (unchanged)
    pi = p.new_job("MotionCtf", dict(imported=True, made_by=9), [], "imp")
    ei = p.new_job("Extract", dict(imported=True, made_by=9), [pi], "imp")
    assert "taken from the imported particles" in report.job_sentence(p.job(pi.id))
    assert "imported particle stacks" in report.job_sentence(p.job(ei.id))
    own = p.new_job("MotionCtf", dict(apix=1.0), [], "own")
    assert report.job_sentence(p.job(own.id)).startswith("Beam-induced motion was corrected")


def test_methods_sentence_of_imported_micrographs_with_an_in_place_ctf_fit(tmp_path):
    """ImportMicrographs' MotionCtf carries imported=True (in-place files: never purged) beside from_micrographs; the
    methods read imported first and said the CTF came from imported particles with no fit, of micrographs whose CTF
    was fitted here (ctf fit, the default)."""
    from celeris.report import job_sentence
    p = Project(str(tmp_path / "prj"))
    for src, words in (("fit", "the CTF was fitted per micrograph"), ("relion", "imported CTF file")):
        j = p.new_job("MotionCtf", dict(from_micrographs=True, imported=True, in_place=True, ctf_source=src), [], src)
        s = job_sentence(j)
        assert words in s and "particles" not in s, s
    j = p.new_job("MotionCtf", dict(imported=True), [], "particles")          # ImportParticles' stand-in: as before
    assert "imported particles" in job_sentence(j)


def test_class_averages_of_3d_views_reported_as_views(tmp_path):
    """A ClassAverages of 3D poses (view bins): the methods say averaged by viewing direction (they said "from the 2D
    alignments") and its job report's class table has the bins' view angles, not resolution / confidence columns
    the job never writes."""
    from celeris import jobreport as jrep
    from celeris.report import job_sentence
    p = Project(str(tmp_path / "prj"))
    a2 = p.new_job("ClassAverages", dict(classes_job=1, select=0, particles=1), [], "of2d")
    assert "2D alignments" in job_sentence(a2)
    a3 = p.new_job("ClassAverages", dict(poses_from=2, poses=2, particles=2, classes_job=0, select=0), [], "views")
    assert "viewing direction" in job_sentence(a3) and "2D alignments" not in job_sentence(a3)
    s = dict(particles=30, classes=2, views=True, table=[dict(cls=1, particles=20, rot=10.0, tilt=90.0),
                                                         dict(cls=2, particles=10, rot=-45.5, tilt=30.0)])
    p.set_status(a3, "finished", s)
    sec = jrep._classes2d_section(p, p.job(a3.id), s, {})
    tab = next(b for b in sec["blocks"] if b["type"] == "table")
    assert tab["head"][3:] == ["View rot (°)", "View tilt (°)"] and tab["rows"][0][3:] == ["10", "90"], tab


def test_helical_symmetry_sentence_says_chosen_only_when_chosen(tmp_path):
    """A Helical symmetry job's methods sentence says a symmetry was chosen only when the user chose one."""
    from celeris import report
    p, imp, c2, r1, side = _project(tmp_path)
    hs = p.new_job("HelicalSymmetry", dict(segments=c2.id), [c2], "hs")
    p.set_status(hs, "finished", dict(routes=["layer_lines"], candidates=[]))
    assert "chosen" not in report.paragraph_parts(p, p.job(hs.id), 1)["sentence"]
    p.write_summary(p.job(hs.id), dict(routes=["layer_lines"], candidates=[],
                                       chosen=dict(rise_a=4.75, twist_deg=-1.2, sym="C1", source="typed")))
    assert report.paragraph_parts(p, p.job(hs.id), 1)["sentence"].endswith(", and one was chosen")


def test_mode_maps_sentence_follows_its_kind():
    """A ModeMaps series or path makes its frames from the Modes3D mean and modes without reading an image, but the
    methods said its maps "were reconstructed"; bins and clusters are reconstructions at fixed poses."""
    from types import SimpleNamespace

    from celeris.report import job_sentence
    say = {k: job_sentence(SimpleNamespace(type="ModeMaps", params=dict(kind=k))) for k in ("series", "path", "bins", "clusters")}
    assert "reconstructed" not in say["series"] and "reconstructed" not in say["path"], say
    assert "no reconstruction" in say["series"] and "path" in say["path"]
    assert "reconstructed at fixed poses" in say["bins"] and "bins" in say["bins"]
    assert "reconstructed at fixed poses" in say["clusters"] and "clusters" in say["clusters"]


def test_mode_maps_sentence_says_which_groups_have_maps():
    """Bins of 20 or more particles that each hold one half set are not reconstructed, but the methods said every
    group was, and the run's warning said no bin had 20 particles. Both now follow what was reconstructed."""
    from types import SimpleNamespace

    from celeris import modes as md
    from celeris.report import job_sentence
    j = SimpleNamespace(type="ModeMaps", params=dict(kind="bins"))
    none = dict(class_table=[dict(cls=k, particles=40, resolution_a=None) for k in (1, 2, 3)])
    some = dict(class_table=[dict(cls=1, particles=40, resolution_a=8.0), dict(cls=2, particles=40, resolution_a=None),
                             dict(cls=3, particles=40, resolution_a=9.0)])
    assert "no group was reconstructed" in job_sentence(j, none) and "fixed poses" not in job_sentence(j, none)
    assert "2 of 3 groups" in job_sentence(j, some)
    assert "each group was reconstructed at fixed poses" in job_sentence(
        j, dict(class_table=[dict(cls=1, particles=40, resolution_a=8.0)]))
    w = md.no_maps_warning([40, 40, 40], "bins")
    assert "one half set only" in w and "had 20 particles" not in w
    assert "had 20 particles" in md.no_maps_warning([5, 5], "bins")
    # a tilt-stack run (its summary has `tomo`): a group needs 2 subtomograms from both half sets, not 20 - a bin of 10
    # reconstructed beside a skipped one was said to be one "with 20 or more particles"
    from celeris import report, tomo_modes
    tilt = dict(tomo=dict(extraction="x"), class_table=[dict(cls=1, particles=10, resolution_a=12.0),
                                                        dict(cls=2, particles=1, resolution_a=None)])
    say = job_sentence(j, tilt)
    assert "1 of 2 groups with particles in both half sets" in say and "20" not in say, say
    assert "none had particles in both half sets" in job_sentence(j, dict(tilt, class_table=tilt["class_table"][1:]))
    assert "20 or more particles, from both half sets" in job_sentence(j, some)
    assert report._GROUP_MIN == dict(spa=md.MIN_GROUP, tomo=tomo_modes.MIN_GROUP)



def test_summary_names_no_project_files_and_says_shared_sentences_once():
    """Two final results: the movies / extraction sentences once, each map by its job; a starting model is named only
    by its PDB id (the 0.4.0 report said 'The atomic model (from j041_fitted.cif)')."""
    from celeris.report import summary_text

    def col(name, res, start):
        return dict(map=name, model="041_fitmodel", cells=dict(movies=dict(v="3,988"), initial=dict(v="589,270"),
                                                               res=dict(v=res), model_res=dict(v="3.3"),
                                                               start_model=dict(v=start)))
    keys = ("movies", "initial", "res", "model_res", "start_model")
    cols = [col("053_densitymodify", "3.21", "j041_fitted.cif"), col("066_densitymodify", "3.06", "6CVM")]
    t = dict(columns=[dict(map=c["map"], model=True) for c in cols],
             sections=[dict(rows=[dict(key=k, cells=[c["cells"].get(k) for c in cols]) for k in keys])])
    a, b = summary_text(t, "0.4.0")
    assert "3,988 movies" in a and "589,270 particles" in a and "3,988" not in b and "589,270" not in b
    assert "The final map of job 053" in a and "The final map of job 066" in b
    assert "j041" not in a and "fitted.cif" not in a and "The atomic model fits" in a
    assert "The atomic model (from PDB 6CVM) fits" in b
    cols[1]["cells"]["movies"] = dict(v="3,988", src="102")         # other movies with the same count: said again
    t["sections"] = [dict(rows=[dict(key=k, cells=[c["cells"].get(k) for c in cols]) for k in keys])]
    assert "3,988 movies" in summary_text(t, "0.4.0")[1]
    from celeris.report import _pdb_name
    assert _pdb_name("6CVM") == "6CVM" and _pdb_name("/x/6cvm.cif") == "6cvm.cif"
    assert _pdb_name("models/2025.draft.cif") == "2025.draft.cif"


def test_model_start_follows_only_this_projects_model_files(tmp_path):
    """A model file in this project's jobs/ folder is followed to its job's start (a PDB id); a path in another
    project's jobs/ folder names no job here."""
    from celeris.report import _model_start
    p = Project(str(tmp_path / "prj"))
    fit = p.new_job("FitModel", dict(model="6CVM"), [], "fit")
    ref = p.new_job("RefineModel", dict(model=f"jobs/{fit.name}/models/j{fit.id:03d}_fitted.cif"), [], "ref")
    assert _model_start(p, ref) == ("6CVM", f"{fit.id:03d}")
    other = p.new_job("RefineModel", dict(model=f"/elsewhere/prj/jobs/{fit.name}/models/j{fit.id:03d}_fitted.cif"), [], "o")
    assert _model_start(p, other) == (f"j{fit.id:03d}_fitted.cif", f"{other.id:03d}")


def test_pdb_id_only_when_given_as_one(tmp_path):
    """An uploaded or fetched model file is a file name, never a PDB id; an ImportMap's pdb_id is followed."""
    from celeris.report import _model_start, _pdb_name
    assert _pdb_name("6cvm") == "6CVM" and _pdb_name("uploads/models/2025.cif") == "2025.cif"
    assert _pdb_name("models/6cvm.cif") == "6cvm.cif" and _pdb_name("pdb_00006cvm") == "PDB_00006CVM"
    assert _pdb_name("uploads/models/6cvm") == "uploads/models/6cvm"          # a file named like an id: no id
    p = Project(str(tmp_path / "prj"))
    im = p.new_job("ImportMap", dict(pdb_id="7A4M"), [], "emdb")
    ref = p.new_job("RefineModel", dict(model=f"jobs/{im.name}/model.cif"), [], "ref")
    assert _model_start(p, ref) == ("7A4M", f"{im.id:03d}")
    up = p.new_job("RefineModel", dict(model="uploads/models/2025.cif"), [], "up")
    assert _model_start(p, up) == ("2025.cif", f"{up.id:03d}")

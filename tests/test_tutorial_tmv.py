# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The helical tutorial (tmv): its manifest, its chain of ordinary jobs with the stated screw, and its lessons."""
import os
import re

import numpy as np
import pytest

from celeris import citations, learn
from celeris import tutorial as tut

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["import", "motion", "pick", "extract", "class2d", "select", "initial", "c1", "search", "helical",
         "extract_full", "full", "ctf1", "refine1", "ctf2", "refine", "sharpen"]


def _anchors(guide):
    from celeris import mdpage
    with open(os.path.join(ROOT, "docs", guide + ".md"), encoding="utf-8") as f:
        return {mdpage._slug(mdpage._inline(h)) for h in re.findall(r"^#{1,4}\s+(.*)$", f.read(), re.M)}


def test_manifest():
    ds = tut.dataset("tmv")
    assert ds.kind == "helical" and ds.sym == "C1" and ds.emdb == "55006"
    assert all(k in citations.REFS for k in ds.refs) and "chinmaya2026" in ds.refs
    assert 50 <= len(ds.files) <= 100 and len({f.name for f in ds.files}) == len(ds.files)
    for f in ds.files:
        assert re.fullmatch(r"micrographs/[^/]+\.mrc", f.name)
        assert f.urls[0].startswith("https://ftp.ebi.ac.uk/empiar/world_availability/13339/data/MotionCorr/")
        assert f.urls[0].endswith(f.name.split("/", 1)[1]) and f.size > 0 and re.fullmatch(r"[0-9a-f]{64}", f.sha256)
    r = ds.route                                                     # the stated screw: the deposited entry's
    assert (r["helical_rise_a"], r["helical_twist_deg"], r["helical_sym"]) == (1.40, 22.035, "C1")
    i = tut.info("tmv")
    assert i["kind"] == "helical" and i["hosts"] == ["ftp.ebi.ac.uk"] and i["download_bytes"] == sum(f.size for f in ds.files)


def _project(tmp_path):
    mrcfile = pytest.importorskip("mrcfile")
    root = str(tmp_path / "p")
    data = tmp_path / "d"
    (data / "micrographs").mkdir(parents=True)
    from celeris.project import Project
    Project(root)
    tut.write_state(root, dict(dataset="tmv", data_dir=str(data), chain={}))
    for i in range(3):                                               # single images, as the deposit's
        with mrcfile.new(str(data / "micrographs" / f"m{i}.mrc")) as m:
            m.set_data(np.zeros((32, 32), np.float32))
    return root


def test_chain_is_ordinary_jobs_with_the_stated_screw(tmp_path):
    from celeris import jobs, moviejobs
    from celeris.project import Project
    root = _project(tmp_path)
    st = tut.build_chain(root, "tmv")
    prj = Project(root)
    assert list(st["chain"]) == ORDER
    js = {k: prj.job(v) for k, v in st["chain"].items()}
    assert set(j.type for j in js.values()) <= set(jobs.registry()) | set(moviejobs.movie_registry())
    assert js["select"].params["mode"] == "wait" and js["select"].status == "queued"
    ds = tut.dataset("tmv")
    for k in ("apix", "kv", "cs_mm", "bin"):
        assert js["motion"].params[k] == ds.params[k]
    assert js["pick"].params["filament_width_a"] == 180.0 and js["pick"].params["filament_step_a"] == 28.16
    assert js["initial"].params["sym"] == "C1" and js["c1"].params["sym"] == "C1" and js["c1"].params["max_res_a"] == 8.0
    # the symmetry check reads the C1 map at the stated point group and queues nothing; no refinement waits for it
    assert js["search"].params["point_group"] == "C1" and js["search"].params["then_refine"] == "off"
    for k in ("helical", "full", "refine1", "refine"):
        p = js[k].params
        assert (p["helical_rise_a"], p["helical_twist_deg"], p["helical_sym"]) == (1.40, 22.035, "C1"), k
        assert p["helical_search"] and p["helical_start"] == "map", k    # refined from the stated values
        assert js["search"].id not in js[k].inputs, k                  # (job numbers it was made from)
    assert js["full"].params["poses"] == js["helical"].id and js["refine"].params["poses"] == js["refine1"].id
    n = len(prj.jobs())
    tut.build_chain(root, "tmv")                                     # again: nothing new
    assert len(Project(root).jobs()) == n


def test_lessons_cover_the_route():
    from celeris import jobs, moviejobs
    known = set(jobs.registry()) | set(moviejobs.movie_registry())
    tg, hg = _anchors("guide-tutorial"), _anchors("guide-helical")
    ss = learn.steps_for("tmv")
    assert learn.mode_of("tmv") == "helical"
    assert ss[0]["id"] == "data" and ss[-1]["id"] == "next" and len({s["id"] for s in ss}) == len(ss)
    covered = set()
    for s in ss:
        assert s["title"] and s["does"] and (not s["type"] or s["type"] in known), s["id"]
        for st in (s.get("stages") or ([s["stage"]] if s["stage"] else [])):
            assert st in ORDER, (s["id"], st)
            covered.add(st)
        page, anchor = s["guide"].split("#")
        assert anchor in {"/docs/guide-tutorial": tg, "/docs/guide-helical": hg}[page], s["guide"]
    assert covered == set(ORDER)                                     # every job of the route has its lesson
    assert next(s for s in ss if s["id"] == "compare")["try"]["form"]["params"]["emdb_id"] == "55006"
    assert all(s.get("measured") for s in ss if s["id"] in learn.MEASURED["tmv"]) and learn.MEASURED["tmv"]
    plain = learn.steps_for("", "helical")                           # another project's helical route
    assert plain[0]["id"] == "tour" and not any(s.get("measured") or s["id"] in ("data", "compare") for s in plain)


def test_helical_lessons_are_generic_and_tmv_facts_are_the_datasets():
    """Another project's helical route (multi-frame movies, any filament) gets no TMV facts; the tutorial's own
    lessons carry them in `stated` (learn.STATED), as the SPA route's numbers go through MEASURED."""
    import json
    plain = learn.steps_for("", "helical")
    text = json.dumps(plain, ensure_ascii=False)
    for fact in ("TMV", "0.4568", "0.91 Å", "28.16", "180 Å", "1.40 Å", "22.035", "22.04", "With one image per file",
                 "Each file holds one image", "55006"):
        assert fact not in text, fact
    assert not any(s.get("stated") for s in plain)
    ss = {s["id"]: s for s in learn.steps_for("tmv")}
    assert learn.STATED["tmv"] and all(ss[k].get("stated") for k in learn.STATED["tmv"])
    assert "0.4568" in ss["motion"]["stated"] and "0.91" in ss["motion"]["stated"]
    assert "180 Å" in ss["pick"]["stated"] and "28.16" in ss["pick"]["stated"]
    assert "1.40 Å" in ss["search"]["stated"] and "22.035" in ss["search"]["stated"] and "C1" in ss["search"]["stated"]
    # the CTF refinements fit the magnification by default: the lesson expects the rise to follow it
    h = ss["helical"]
    assert "fit_mag" in h["good"] and "1.39" in h["stated"] and "1.40" in h["stated"]
    assert not any(k in learn.STATED["tmv"] for k in ("data", "compare"))   # tutorial-only steps hold their own text


def test_learn_js_offers_the_helical_route():
    with open(os.path.join(ROOT, "celeris", "web", "learn.js"), encoding="utf-8") as f:
        js = f.read()
    assert "helical: 'Helical filaments'" in js and "/docs/guide-helical" in js
    assert "st.stated" in js                                         # the panel shows the dataset's facts

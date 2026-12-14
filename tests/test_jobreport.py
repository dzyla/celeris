# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Job reports (jobreport.py): every registered job type gives a report, the sections follow what the job holds, the
HTML is one self-contained page, the share bundle holds what it says, the light figures, the API route. CPU, no GPU.

    pytest -q tests/test_jobreport.py
"""
import io
import json
import os
import re
import zipfile

import numpy as np
import pytest

from celeris import jobreport as jr
from celeris.jobinputs import _reg

from fidelity_project import build as build_fidelity


def _figure(path):
    """A themed-style figure: the PNG in the dark theme and its plot data (figjson), as a job writes them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from celeris import figjson, plotstyle as ps
    with ps._lock:
        ps.apply("dark")
        fig = plt.figure(figsize=(4, 2.5))
        ax = fig.add_axes([0.15, 0.2, 0.8, 0.65])
        x = np.linspace(0, 0.5, 30)
        ax.plot(x, np.exp(-10 * x), color=ps.T.series[0], label="corrected")
        ax.axhline(0.143, color=ps.T.ink3, ls="--")
        ax.set_xlabel("1/Å")
        ax.legend()
        fig.text(0.02, 0.97, "Half-map FSC", va="top")
        fig.savefig(path, facecolor=ps.T.surface)
        figjson.write(fig, path)
        plt.close(fig)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("jr") / "prj"
    J = build_fidelity(str(root))
    prj = J["prj"]
    r3, mc, pk = J["r3"], J["mc"], J["pk"]
    # small result files a refinement and a micrograph job write
    x = [i / 48 for i in range(13)]
    os.makedirs(os.path.dirname(r3.out("fsc.json")), exist_ok=True)
    with open(r3.out("fsc.json"), "w", encoding="utf-8") as f:
        json.dump(dict(spatial_frequency_inv_a=x, curves=dict(corrected=[1 - i / 13 for i in range(13)],
                                                               unmasked=[1 - i / 10 for i in range(13)]),
                       main_curve="corrected", fsc_rule="relion"), f)
    _figure(r3.out("views.png"))
    s = prj.summary_of(r3)
    s.update(resolution_corrected_a=3.2, resolution_unmasked_a=3.9, scf=0.91,
             warnings=["a warning the job wrote"], figures=["views.png"])
    prj.write_summary(r3, s)
    with open(mc.out("micrographs.csv"), "w", encoding="utf-8") as f:
        f.write("stem,defocus_a,astigmatism_a,ctf_fit_a,drift_a\n")
        for i in range(3):
            f.write(f"m{i},{12000 + 900 * i},{200 + i},{3.5 + i / 4},{20 + i}\n")
    with open(pk.out("micrographs.csv"), "w", encoding="utf-8") as f:
        f.write("stem,candidates,picks,threshold\n" + "".join(f"m{i},{30 + i},{20 + i},0.2\n" for i in range(3)))
    # one finished job of every registered type the fidelity project does not have (an empty summary: the report must
    # still come out, with "not available" where nothing was recorded)
    have = set(prj.jobs()["type"])
    extra = {}
    for t in sorted(_reg()):
        if t == "RefitCtf":                      # stored as a MotionCtf job (refit_from): reported as that type
            continue
        if t not in have:
            j = prj.new_job(t, {}, [], "t")
            prj.set_status(j, "finished", {})
            extra[t] = j
    J["extra"] = extra
    return J


def _keys(d):
    return [s["key"] for s in d["sections"]]


def _blocks(d, kind):
    return [b for s in d["sections"] for b in s["blocks"] if b.get("type") == kind]


def test_every_type_reports(project):
    prj = project["prj"]
    types = {}
    for j in prj.jobs().to_dict("records"):
        if j["status"] == "finished":
            types.setdefault(j["type"], j["id"])
    assert set(_reg()) - {"RefitCtf"} <= set(types), set(_reg()) - set(types)    # (RefitCtf's jobs are MotionCtf jobs)
    pics = jr.Pictures(prj)
    for t, i in sorted(types.items()):
        d = jr.build(prj, i, dict(log=True))
        assert d["job"]["type"] == t and d["job"]["id"] == i
        assert d["sources"]["summary"].endswith("summary.json")
        assert not any(s["key"] == "error" for s in d["sections"]), (t, d["sections"])
        page = jr.render_html(d, pics)
        assert page.startswith("<!doctype html>") and "</html>" in page
        assert "<script" not in page.lower(), t
        assert not re.search(r'(src|href)="(?!data:|#|https://doi|https://github|http)[^"]', page), t
        json.dumps(d, default=str)                                     # the json format


def test_sections_follow_holds(project):
    prj = project["prj"]
    d = jr.build(prj, project["r3"].id)
    assert {"particles", "map", "fsc"} <= set(_keys(d))
    assert _blocks(d, "mapviews") and _blocks(d, "fsc")              # no fsc figure of its own: the drawn curve
    fsc = next(s for s in d["sections"] if s["key"] == "fsc")
    rows = next(b for b in fsc["blocks"] if b["type"] == "table")["rows"]
    assert rows[0][1] == "3.2" and any(r[0] == "Unmasked" and r[1] == "3.9" for r in rows)
    assert d["warnings"] == ["a warning the job wrote"]
    assert [os.path.basename(f["path"]) for f in d["figures"]] == ["j%03d_views.png" % project["r3"].id]
    assert d["figures"][0]["title"] == "Half-map FSC" and d["figures"][0]["data"].endswith(".plot.json")
    assert d["lineage"][-1]["this"] and [r["n"] for r in d["lineage"]] == sorted(r["n"] for r in d["lineage"])
    d = jr.build(prj, project["c2"].id)
    assert _keys(d) == ["classes2d"] and _blocks(d, "gallery2d")
    d = jr.build(prj, project["sel"].id)
    assert "classes2d" in _keys(d)
    for c in (project["c3"], project["het"], project["im2"]):         # several classes: the class table, no one map
        d = jr.build(prj, c.id)
        assert "classes3d" in _keys(d) and "map" not in _keys(d) and "fsc" not in _keys(d), (c.type, _keys(d))
    d = jr.build(prj, project["mc"].id)
    mic = next(s for s in d["sections"] if s["key"] == "micrographs")
    tab = next(b for b in mic["blocks"] if b["type"] == "table")
    assert tab["rows"][0][0] == "Defocus (µm)" and tab["rows"][0][1] == "1.29"
    assert _blocks(d, "hists")
    d = jr.build(prj, project["pk"].id)
    assert "picks" in _keys(d)
    d = jr.build(prj, project["mask"].id)
    assert _keys(d) == ["map"] and next(s for s in d["sections"])["title"] == "Mask"
    d = jr.build(prj, project["extra"]["Import"].id)                  # nothing recorded: no results, no made-up values
    assert d["sections"] == [] and d["numbers"] == [] and d["run"]["started"] == jr.NA


def test_html_and_pictures(project):
    prj = project["prj"]
    pics = jr.Pictures(prj)
    page = jr.render_html(jr.build(prj, project["r3"].id, dict(author="A. Author", org="Lab", footer="Internal")), pics)
    for want in ("A. Author", "Lab", "Internal", "Contents", "Settings", "Methods and references", "Appendix",
                 "counter(pages)", "@page"):
        assert want in page, want
    imgs = re.findall(r'<img src="([^"]+)"', page)
    assert imgs and all(s.startswith("data:image/") for s in imgs)
    png, how = pics.figure(prj.rel(project["r3"].find("views.png")))
    assert how == "redrawn" and png[:4] == b"\x89PNG"
    from PIL import Image
    im = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), float)
    assert im[2:6, 2:6].mean() > 245                                  # white paper, not the dark surface
    page2 = jr.render_html([jr.build(prj, project["r3"].id), jr.build(prj, project["c2"].id)], pics)
    assert page2.count('class="chapter"') == 2 and "Report on 2 jobs" in page2


def test_bundle_and_export(project, tmp_path):
    prj = project["prj"]
    r3 = project["r3"]
    big = jr.large_files(prj, r3.id)
    assert big and all(f["size"] >= 0 for f in big) and any(f["path"].endswith(".mrc") for f in big)
    out = jr.export(prj, r3.id, "zip", str(tmp_path / "b.zip"))
    names = zipfile.ZipFile(out).namelist()
    for want in ("report.html", "README.txt", "settings.json", "preset.json", "summary.json", "job.json"):
        assert want in names, want
    assert any(n.startswith("figures/") for n in names) and any(n.startswith("data/") for n in names)
    assert not any(n.startswith("large/") or n.endswith(".mrc") for n in names)
    pre = json.loads(zipfile.ZipFile(out).read("preset.json"))["presets"][0]
    assert pre["type"] == "Refine3D" and isinstance(pre["values"], dict)
    st = json.loads(zipfile.ZipFile(out).read("settings.json"))
    assert st["type"] == "Refine3D" and st["settings"] and all("help" in r for r in st["settings"])
    one = next(f for f in big if f["path"].endswith("map.mrc"))
    out = jr.export(prj, r3.id, "zip", str(tmp_path / "c.zip"), large=one["path"])
    assert "large/" + one["path"] in zipfile.ZipFile(out).namelist()
    p = jr.export(prj, r3.id, "html")                                 # default place: <project>/report/jobs/
    assert p == os.path.join(prj.root, "report", "jobs", f"{r3.name}_report.html") and os.path.getsize(p) > 1000
    d = json.load(open(jr.export(prj, r3.id, "json", str(tmp_path)), encoding="utf-8"))
    assert d["job"]["name"] == r3.name
    with pytest.raises(ValueError):
        jr.export(prj, r3.id, "docx")
    from celeris import api                                           # JobResult.report and the command line
    assert api.open(prj.root).job(r3.id).report(str(tmp_path / "r.html")) == str(tmp_path / "r.html")
    assert jr.main([str(r3.id), "--project", prj.root, "-f", "zip", "-o", str(tmp_path / "cli.zip")]) == 0
    assert "report.html" in zipfile.ZipFile(tmp_path / "cli.zip").namelist()


def test_numbers_never_invented(project):
    rows = jr.numbers({"particles": 1234, "resolution_a": 3.21, "x_share": 0.25, "defocus_a": {"median": 1.5e4, "min": 1e4,
                                                                                                  "max": 2e4},
                       "warnings": ["w"], "map": "jobs/x/map.mrc", "flag": True, "none": None}, "s.json")
    by = {r["key"]: r["value"] for r in rows}
    assert by == {"particles": "1,234", "resolution_a": "3.21 Å", "x_share": "25.0 %",
                  "defocus_a": "15,000 (range 10,000–20,000)", "flag": "yes"}
    assert jr.fmt(None) == jr.NA and jr.fmt(float("nan")) == jr.NA


def test_api_route(project):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj = project["prj"]
    c = TestClient(webapp.create(os.path.join(os.path.dirname(prj.root), "web"), project_dir=prj.root))
    r3 = project["r3"]
    info = c.get(f"/api/project/jobreport/info?job={r3.id}").json()
    assert info["jobs"] == [r3.name] and info["large"] and "pdf" in info
    r = c.get(f"/api/project/jobreport?job={r3.id}&format=html&author=Me")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html") and "Me" in r.text
    assert "attachment" in r.headers.get("content-disposition", "")
    r = c.get(f"/api/project/jobreport?job={r3.id},{project['c2'].id}&format=zip")
    assert r.status_code == 200 and "report.html" in zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert c.get("/api/project/jobreport?job=999&format=html").status_code == 400


def test_refinement_input_vs_refined(project):
    """A RefineModel's compare_input.json (its input model scored as the refined one) is the report's input -> refined ->
    change table, with the direction of each number."""
    prj = project["prj"]
    j = project["extra"]["RefineModel"]
    os.makedirs(os.path.dirname(j.out("compare_input.json")), exist_ok=True)
    with open(j.out("compare_input.json"), "w", encoding="utf-8") as f:
        json.dump(dict(summary=[dict(key="cc_mask", a=0.71, b=0.78, dir=1), dict(key="clash_score", a=12.0, b=4.5, dir=-1),
                                dict(key="rama_z_whole", a=-1.0, b=-0.5, dir=0)], other="input model"), f)
    d = jr.build(prj, j.id)
    t = [b for b in _blocks(d, "table") if "Input model" in (b.get("head") or b.get("header") or [])]
    assert t, _blocks(d, "table")
    rows = t[0]["rows"]
    assert len(rows) == 3 and "better" in rows[0][3] and "better" in rows[1][3] and "better" not in rows[2][3] and "worse" not in rows[2][3]

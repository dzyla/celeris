# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The citation registry (citations.py): well-formed references, every registered job type mapped (an empty tuple:
nothing published), settings-dependent references, and where they appear - the report's methods.md, the API
(cel.citations), the CLI (celeris cite), the MCP tool and the job page's endpoint. CPU only, a few seconds.

    pytest -q tests/test_citations.py
"""
import importlib
import importlib.util
import inspect
import os
import re

import pytest

import celeris as cel

PKG = cel.__name__
cit = importlib.import_module(f"{PKG}.citations")


def _registry():
    jobs = importlib.import_module(f"{PKG}.jobs")
    movie = importlib.import_module(f"{PKG}.moviejobs")
    tomo = importlib.import_module(f"{PKG}.tomojobs")
    r = dict(movie.movie_registry())
    r.update(jobs.registry())
    r.update(tomo.tomo_registry())
    return r


def test_references_are_well_formed():
    src = inspect.getsource(cit)
    keys = re.findall(r"^\s+_r\(['\"]([a-z0-9_]+)['\"]", src, re.M)
    assert len(keys) == len(set(keys)) == len(cit.REFS), "duplicate keys in REFS"
    for k, r in cit.REFS.items():
        assert r.key == k and re.fullmatch(r"[a-z][a-z0-9_]*", k)
        assert r.group in cit.GROUPS, k
        assert r.authors and r.title and r.journal and r.used_for, k
        assert isinstance(r.year, int) and 1900 < r.year <= 2100, k
        assert r.doi or r.url, f"{k}: neither a DOI nor a URL"
        if r.doi:
            assert re.fullmatch(r"10\.\d{4,9}/\S+", r.doi), f"{k}: DOI {r.doi!r}"
            assert not r.doi.lower().startswith(("doi:", "http")), k
            assert r.link == "https://doi.org/" + r.doi
        if r.url:
            assert r.url.startswith("https://"), k
        assert r.short and str(r.year) in r.short
        assert r.text.startswith(r.authors) and (r.doi in r.text if r.doi else r.url in r.text)
    shorts = [r.short for r in cit.REFS.values()]
    assert len(shorts) == len(set(shorts)), "two references read the same (short)"
    assert "celeris" in cit.REFS


def test_every_job_type_is_mapped():
    reg = _registry()
    assert len(reg) >= 40
    missing = sorted(set(reg) - set(cit.JOB_REFS))
    assert not missing, f"job types without an entry in citations.JOB_REFS (an empty tuple if none): {missing}"
    stale = sorted(set(cit.JOB_REFS) - set(reg))
    assert not stale, f"JOB_REFS names job types that are not registered: {stale}"
    assert set(cit.WHEN) <= set(reg)
    for t in reg:
        for k in cit.keys_for(t):                      # base and every settings-dependent reference
            assert k in cit.REFS, f"{t}: unknown key {k}"
    for m, ks in cit.MODULE_REFS.items():
        assert importlib.util.find_spec(f"{PKG}.{m}") is not None, m
        assert all(k in cit.REFS for k in ks), m
    for t, conds in cit.WHEN.items():                 # each condition: a label, a test of the settings, keys
        for label, test, ks in conds:
            assert label and callable(test) and ks and isinstance(test({}), bool), t
    # the settings a WHEN condition reads are settings of that job type
    import dataclasses
    for t, conds in cit.WHEN.items():
        fields = {f.name for f in dataclasses.fields(reg[t].settings)}
        for label, _test, _ks in conds:
            name = label.split()[0]
            # (two read what the job records when it is made: the movies' files, the poses job's type)
            assert name in fields or label in ("EER movies", "poses from TemplateMatch"), \
                f"{t}: WHEN on {label!r}, not a setting"


def test_settings_dependent_references():
    assert "stein1981" not in cit.keys_for("Refine3D", {"local_reg": False})
    assert "stein1981" in cit.keys_for("Refine3D", {"local_reg": True})
    assert "stein1981" in cit.keys_for("Refine3D")                         # no settings: every one it may use
    assert {"egelman2000", "he_scheres2017"} <= set(cit.keys_for("Refine3D", {"helical_rise_a": 1.4}))
    assert "otsu1979" in cit.keys_for("Select", {"mode": "auto"}) and not cit.keys_for("Select", {"mode": "wait"})
    assert "guo2020" in cit.keys_for("Import", {"movies": ["a/b.eer"]})
    assert "guo2020" not in cit.keys_for("Import", {"movies": ["a/b.tif"]})
    assert "frangakis2002" not in cit.keys_for("TomoPick", {"mode": "blob"})
    assert cit.keys_for("refine3d") == cit.keys_for("Refine3D")           # spelling
    rows = cit.citations("Refine3D")
    when = {r["key"]: r["when"] for r in rows}
    assert when["scheres_chen2012"] == "" and when["stein1981"] == "local_reg"
    with pytest.raises(ValueError):
        cit.keys_for("NoSuchJob")
    refs = cit.for_jobs([("Class2D", {}), ("Refine3D", {"local_reg": True}), ("NoSuchJob", {})])
    assert refs[0].key == "celeris" and len({r.key for r in refs}) == len(refs)
    assert "stein1981" in [r.key for r in refs]


def test_reconstruct_at_template_matching_poses():
    """A Reconstruct made at TemplateMatch poses (params poses_type, recorded by reconstruct_job) cites 2DTM
    reconstruction; one at a refinement's poses does not."""
    assert "zhang2026" in cit.keys_for("TemplateMatch")
    assert {"lucas2023", "zhang2026"} <= set(cit.keys_for("Reconstruct", {"poses_type": "TemplateMatch"}))
    assert "zhang2026" not in cit.keys_for("Reconstruct", {"poses_type": "Refine3D"})
    assert "zhang2026" not in cit.keys_for("Reconstruct", {})


def test_formats():
    one = [cit.REFS["scheres_chen2012"], cit.REFS["kiryo2017"], cit.REFS["celeris"]]
    bib = cit.bibtex(one)
    assert bib.count("@") == 3 and "doi = {10.1038/nmeth.2115}" in bib and "pages = {853--854}" in bib
    assert bib.count("{") == bib.count("}")
    md = cit.markdown(one)
    assert md[0].startswith("1. Scheres SHW, Chen S (2012)") and "(https://doi.org/10.1038/nmeth.2115)" in md[0]
    assert "Movies and micrographs" in cit.text()


def test_api_and_cli(capsys):
    allrefs = cel.citations()
    assert len(allrefs) == len(cit.REFS) and {"key", "short", "text", "doi", "link", "used_for"} <= set(allrefs[0])
    keys = [r["key"] for r in cel.citations("Polish")]
    assert keys[:2] == ["zivanov2019", "scheres2014"]
    assert [r["key"] for r in cel.citations("import_movies")] == cit.keys_for("Import")   # the API's method name
    api = importlib.import_module(f"{PKG}.api")
    assert "citations" in api.__all__ and [r["key"] for r in api.citations("Refine3D", {"local_reg": True})] == \
        cit.keys_for("Refine3D", {"local_reg": True})
    cli = importlib.import_module(f"{PKG}.cli")
    with pytest.raises(SystemExit) as e:
        cli.main(["cite", "Refine3D", "--bibtex"])
    assert e.value.code == 0 and "@article{scheres_chen2012," in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        cli.main(["--cite"])
    out = capsys.readouterr().out
    assert e.value.code == 0 and "doi:10.1038/nmeth.2115" in out and "Tomography" in out


def test_mcp_tool():
    pytest.importorskip("mcp")
    mcp = importlib.import_module(f"{PKG}.mcp_server")
    import json
    rows = json.loads(mcp.citations("CtfRefine"))
    assert [r["key"] for r in rows] == ["zivanov2018", "zivanov2020",            # + the Ewald sphere check (default on)
                                        "russo_henderson2018", "derosier2000",   # and the fits on the Ewald sphere
                                        "downing2018", "wolf2006"]
    assert "@article{zivanov2018," in mcp.citations("CtfRefine", bibtex=True)
    assert "error" in json.loads(mcp.citations("NoSuchJob"))


def test_report_and_job_page(tmp_path):
    from fastapi.testclient import TestClient
    Project = importlib.import_module(f"{PKG}.project").Project
    report = importlib.import_module(f"{PKG}.report")
    webapp = importlib.import_module(f"{PKG}.webapp")
    p = Project(str(tmp_path / "prj"))
    c2 = p.new_job("Class2D", dict(n_classes=50), [], "k50")
    p.set_status(c2, "finished", dict(particles=1000, classes=50))
    r1 = p.new_job("Refine3D", dict(sym="C1", local_reg=True, particles=c2.id), [c2], "lr")
    p.set_status(r1, "finished", dict(particles=1000, resolution_solvent_mask_a=3.6))
    p.mark_final(r1)
    text = open(p.abs(report.project_report(p)["methods"]), encoding="utf-8").read()
    refs = text.split("## References", 1)[1]
    assert "https://doi.org/10.1038/nmeth.2115" in refs and "Stein CM (1981)" in refs
    assert "zenodo.25214788" in refs and "Sigworth FJ (1998)" in refs
    assert re.search(r"refined in 3D in two half sets \[[0-9, ]+\]", text)     # numbers in the text
    assert "Mastronarde" not in refs                                                          # only what was used

    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    H = {"x-celeris-project": p.root}
    d = c.get("/api/project/citations", params=dict(job=r1.name), headers=H).json()
    used = {r["key"]: r["used"] for r in d["refs"]}
    assert d["type"] == "Refine3D" and used["stein1981"] and not used["egelman2000"] and used["scheres_chen2012"]
    assert len(c.get("/api/citations").json()["refs"]) == len(cit.REFS)
    assert c.get("/api/citations", params=dict(type="NoSuchJob")).status_code == 400
    assert c.get("/web/cite.js").status_code == 200
    html = open(os.path.join(os.path.dirname(webapp.__file__), "web", "project.html"), encoding="utf-8").read()
    assert '<script src="/web/cite.js"></script>' in html and ".citecard" in html


def test_references_page_lists_every_reference():
    """docs/references.md (linked from the README's Citations and acknowledgements) lists every reference of
    citations.REFS with its link and its 'used for' line."""
    page = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(cit.__file__))), "docs", "references.md")
    if not os.path.isfile(page):
        pytest.skip("no docs/references.md next to the package")
    sec = open(page, encoding="utf-8").read().split("## The methods, programs and data Celeris builds on", 1)[1]
    for r in cit.REFS.values():
        if r.key != "celeris":
            assert (f"doi:{r.doi}]" if r.doi else r.url) in sec, f"docs/references.md misses {r.key}"
            assert r.used_for[1:] in sec, f"docs/references.md's 'used for' of {r.key} differs from citations.py"


def test_celeris_reference_names_the_version_and_its_archive():
    """The README asks for the archived version used (Zenodo, CITATION.cff); `celeris cite --bibtex`, the job page's
    References card and the report's methods text gave the repository URL alone, with no version or DOI."""
    import celeris
    root = os.path.dirname(os.path.dirname(os.path.abspath(cit.__file__)))
    cff = os.path.join(root, "CITATION.cff")
    r = cit.REFS["celeris"]
    if os.path.isfile(cff):
        assert f"doi: {r.doi}" in open(cff, encoding="utf-8").read()
    assert f"version {celeris.__version__}" in r.text and f"doi:{r.doi}" in r.text
    bib = cit.bibtex([r])
    assert f"doi = {{{r.doi}}}" in bib and f"version {celeris.__version__}" in bib and "github.com/dzyla/celeris" in bib

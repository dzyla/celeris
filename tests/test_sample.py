# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The project's sample (celeris/sample.py, sample_api.py, web/samplepick.js): the record in project.json, masses from
sequences against published values, Fetch parsing from saved RCSB / UniProt / EMDB / AlphaFold DB answers (no network),
the forms' context defaults (the particle size from the sample; symmetry never), the pickers' choices per component,
the model's sequence check, the mask hint, the report's Sample section and the Python API. CPU, a few seconds.

    pytest -q tests/test_sample.py
"""
import json
import os
import re

import numpy as np
import pytest

from celeris import sample as sm
from celeris.project import Project

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample")
LYSOZYME_MATURE = ("KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSD"
                   "GNGMNAWVAWRNRCKGTDVQAWIRGCRL")


def fixture_get(url, cache=None):
    """The fetchers' get_json, answered from tests/data/sample (saved, trimmed answers of the real endpoints)."""
    m = re.search(r"core/(\w+)/(\w+)(?:/(\w+))?$", url)
    if m:
        f = f"rcsb_{m.group(1)}_{m.group(2)}{'_' + m.group(3) if m.group(3) else ''}.json"
    elif "uniprot" in url:
        f = f"uniprot_{url.rsplit('/', 1)[1][:-5]}.json"
    elif "emdb" in url:
        f = f"emdb_{url.rsplit('/', 1)[1]}.json"
    else:
        f = f"alphafold_{url.rsplit('/', 1)[1]}.json"
    with open(os.path.join(DATA, f), encoding="utf-8") as fh:
        return json.load(fh)


def _uniprot(acc):
    return fixture_get(sm.UNIPROT.format(acc=acc))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """A test that would reach the network fails instead."""
    def refuse(*a, **k):
        raise AssertionError("a test went to the network")
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", refuse)


# ------------------------------------------------------------------------------------------------- masses
def test_mass_from_sequence_matches_published():
    """Residue masses: beta-galactosidase (P00722, 1024 aa) and hen lysozyme (P00698) against UniProt's average masses,
    mature lysozyme (129 aa) against its published 14,305 Da - all within 0.1 %; nucleic acids and FASTA too."""
    for acc in ("P00722", "P00698"):
        u = _uniprot(acc)
        m = sm.mass_of(u["sequence"]["value"])
        assert abs(m - u["sequence"]["molWeight"]) / u["sequence"]["molWeight"] < 1e-3, (acc, m)
    assert abs(sm.mass_of(LYSOZYME_MATURE) - 14305) / 14305 < 1e-3
    assert abs(sm.mass_of(">sp|P00698 lysozyme\n" + LYSOZYME_MATURE[:60] + "\n" + LYSOZYME_MATURE[60:]) -
               sm.mass_of(LYSOZYME_MATURE)) < 1e-6                          # FASTA header and line breaks
    assert sm.guess_kind("ACGTACGTAC") == "dna" and sm.guess_kind("ACGUACGUAC") == "rna"
    assert abs(sm.mass_of("T" * 10, "dna") - 2980.0) < 1.0                  # dT10: 10 x 304.2 - 61.96
    assert sm.mass_of("") == 0.0
    v = sm.volume_of(116483)                                                # 1.21 A^3 / Da (0.73 cm^3/g)
    assert 140e3 < v < 142e3 and abs(sm.sphere_diameter(4 / 3 * np.pi * 50 ** 3) - 100) < 1e-6
    assert abs(sm.solvent_fraction(0.25e6, 100.0) - 0.75) < 1e-9


# ------------------------------------------------------------------------------------------------- the record
def test_store_round_trip(tmp_path):
    p = Project(str(tmp_path / "prj"))
    pj = os.path.join(p.root, "project.json")
    before = json.load(open(pj, encoding="utf-8"))
    assert sm.is_empty(sm.read(p)) and sm.read(p)["version"] == sm.VERSION
    s = sm.save(p, dict(name="Fab complex", particle_type="membrane", symmetry="c3", pdb="6cvm, 7XYZ", emdb="7770",
                        components=[dict(name="Channel", chains="A B C", copies=3, sequence=LYSOZYME_MATURE),
                                    dict(name="Fab", chains=["H", "L"], copies=3, mass_da=50000),
                                    dict(name="")],                          # empty rows dropped
                        ligands=[dict(name="ATP", ccd="atp", copies=3, mass_da=507.2)], bogus=1))
    assert s["symmetry"] == "C3" and s["pdb"] == ["6CVM", "7XYZ"] and s["emdb"] == ["EMD-7770"] and "bogus" not in s
    assert [c["name"] for c in s["components"]] == ["Channel", "Fab"] and s["components"][1]["chains"] == "H, L"
    assert s["components"][0]["mass_from"] == "sequence" and s["components"][1]["mass_from"] == "typed"
    assert s["ligands"][0]["ccd"] == "ATP"
    back = json.load(open(pj, encoding="utf-8"))
    assert back["name"] == before["name"] and back["sample"]["name"] == "Fab complex"   # other keys kept
    assert sm.read(p) == s                                                   # written and read the same
    sm.update(p, collection=dict(grid="Quantifoil"))
    assert sm.read(p)["collection"]["grid"] == "Quantifoil" and sm.read(p)["name"] == "Fab complex"
    with pytest.raises(ValueError):
        sm.update(p, symmetry="C3v")                                        # not a point group
    with pytest.raises(ValueError):
        sm.update(p, colour="red")                                           # not a field
    d = sm.derived(sm.read(p))
    want = 3 * sm.mass_of(LYSOZYME_MATURE) + 3 * 50000 + 3 * 507.2
    assert abs(d["mass_da"] - want) < 1 and "C3" in d["summary"] and "Fab complex" in d["summary"]
    assert sm.rev(p) != "0"


@pytest.mark.parametrize("legacy", ["D01", "D001"])
def test_legacy_sample_d1_keeps_its_operators_on_rename(tmp_path, legacy):
    from celeris import projectfile, structor_sym, structor_trace

    p = Project(str(tmp_path / "prj"))
    projectfile.change(p.root, lambda pj: pj.__setitem__("sample", dict(name="Old", symmetry=legacy,
                                                                       helical_sym=legacy)))
    sym = structor_sym.resolve(p, "sample")
    assert (sym["group"], sym["source"]) == ("D1", "sample")
    _, info = structor_sym.place([], np.empty((0, 3)), [], structor_trace.RegisterParams(), sym)
    assert info["group"] == "D1"
    np.testing.assert_allclose(structor_sym.ops_of(sym["group"]), [np.eye(3), np.diag([1, -1, -1])])

    sm.update(p, name="Renamed")
    saved = json.loads((tmp_path / "prj" / "project.json").read_text(encoding="utf-8"))["sample"]
    assert (saved["name"], saved["symmetry"], saved["helical_sym"]) == ("Renamed", "D1", "D1")
    assert structor_sym.resolve(p, "sample") == sym

    picked = sm.choices(sm.read(p))["symmetry"][0]["value"]
    assert structor_sym.check_setting(picked) == "D1"
    explicit = structor_sym.resolve(p, picked)
    _, info = structor_sym.place([], np.empty((0, 3)), [], structor_trace.RegisterParams(), explicit)
    assert (info["group"], info["source"]) == ("D1", "setting")


def test_fetch_parses_saved_answers(tmp_path):
    """RCSB entry + entities + assembly, EMDB, UniProt and AlphaFold DB answers (saved JSON) merged into the sample:
    one beta-galactosidase component (chains A-D, 4 copies, UniProt P00722), ligands without water, ids, DOI; the
    deposited D2 in ref_info only - the sample's symmetry stays empty (the user states it)."""
    p = Project(str(tmp_path / "prj"))
    sm.save(p, dict(name="my beta-gal"))
    r = sm.fetch(p, pdb="6cvm", emdb="EMD-7770", uniprot="P00722", alphafold="P00722", get=fixture_get)
    s = r["sample"]
    assert not r["errors"] and s["name"] == "my beta-gal"                   # a filled field is not replaced
    assert len(s["components"]) == 1
    c = s["components"][0]
    assert c["name"] == "Beta-galactosidase" and c["chains"] == "A, B, C, D" and c["copies"] == 4 and c["uniprot"] == "P00722"
    assert c["organism"].startswith("Escherichia coli") and len(c["sequence"]) > 1000
    assert {g["ccd"] for g in s["ligands"]} == {"PTQ", "MG", "NA"}           # water left out
    assert s["pdb"] == ["6CVM"] and s["emdb"] == ["EMD-7770"] and s["uniprot"] == ["P00722"]
    assert s["alphafold"] == ["AF-P00722-F1"] and "10.1016/j.str.2018.04.004" in s["doi"]
    assert s["symmetry"] == "" and s["helical_rise_a"] == 0                  # never filled by a fetch
    info = s["ref_info"]
    assert info["PDB 6CVM"]["symmetry"] == "D2" and info["EMD-7770"]["symmetry"] == "D2"
    assert info["EMD-7770"]["contour"] == 0.52 and info["EMD-7770"]["resolution_a"] == 1.9
    assert info["UniProt P00722"]["mass_da"] == 116483 and info["AF-P00722-F1"]["cif"].endswith(".cif")
    assert 450e3 < r["derived"]["mass_da"] < 470e3                          # 4 x 116 kDa + ligands
    assert sm.read(p)["components"] == []                                    # not saved without apply
    sm.fetch(p, pdb="6CVM", apply=True, get=fixture_get)
    assert sm.read(p)["components"][0]["uniprot"] == "P00722"
    bad = sm.fetch(p, pdb="9ZZZ", get=lambda u, c=None: (_ for _ in ()).throw(OSError("offline")))
    assert bad["errors"] and "9ZZZ" in bad["errors"][0]
    with pytest.raises(ValueError):
        sm.fetch(p)


def test_merge_keeps_entities_of_one_precursor():
    """A PDB entry whose two entities share a UniProt id and a name (a cleaved precursor: 8UT2's F2 on A, C, E and F1
    on B, D, F) gives two components - the second was merged into the first and its sequence lost, so Structor built
    the F1 chains as poly-Ala. A sample saved with only the first gets the second on a new fetch; fetching again or a
    UniProt record of the precursor adds nothing."""
    f2, f1 = LYSOZYME_MATURE[:60], LYSOZYME_MATURE[60:]
    rec = dict(components=[dict(name="Fusion glycoprotein F0", chains="A, C, E", copies=3, sequence=f2, uniprot="Q786F3"),
                           dict(name="Fusion glycoprotein F0", chains="B, D, F", copies=3, sequence=f1, uniprot="Q786F3"),
                           dict(name="Fab heavy", chains="H", copies=1, sequence=LYSOZYME_MATURE)])
    s, _ = sm.merge(sm.empty(), rec)
    assert [(c["chains"], c["sequence"]) for c in s["components"]] == [("A, C, E", f2), ("B, D, F", f1),
                                                                        ("H", LYSOZYME_MATURE)]
    again, filled = sm.merge(s, rec)
    assert again["components"] == s["components"] and not [f for f in filled if f.startswith("component")]
    old = sm.normalize(dict(components=[rec["components"][0]]))           # a sample saved by an earlier version
    s2, filled = sm.merge(old, rec)
    assert [c["chains"] for c in s2["components"]] == ["A, C, E", "B, D, F", "H"]
    up, _ = sm.merge(s2, dict(components=[dict(name="Fusion glycoprotein F0", sequence=f2 + f1, uniprot="Q786F3")]))
    assert len(up["components"]) == 3                                       # the precursor fills, never adds


def test_merge_exact_sequence_first():
    """Every fetched entity with a saved component's exact sequence takes that one before any falls back to a UniProt
    id / name: a saved chainless KLAEMD and a fetch of chain A MKGWVV then chain B KLAEMD (one name and accession) gave
    A's chain to the saved KLAEMD and appended B - Structor threaded KLAEMD on both chains."""
    from celeris.structor import sample_sequences
    saved = sm.normalize(dict(components=[dict(name="Shared", sequence="KLAEMDKLAEMD", uniprot="P12345")]))
    rec = dict(components=[dict(name="Shared", chains="A", sequence="MKGWVVMKGWVV", uniprot="P12345"),
                           dict(name="Shared", chains="B", sequence="KLAEMDKLAEMD", uniprot="P12345")])
    s, _ = sm.merge(saved, rec)
    got = sorted((c["chains"], c["sequence"]) for c in s["components"])
    assert got == [("A", "MKGWVVMKGWVV"), ("B", "KLAEMDKLAEMD")]
    seqs, chains, _ = sample_sequences(None, "", s["components"])
    assert sorted((tuple(chains[k]), v) for k, v in seqs.items()) == [(("A",), "MKGWVVMKGWVV"), (("B",), "KLAEMDKLAEMD")]


def test_merge_fills_a_named_empty_component():
    """A saved component with a name and no sequence is filled by the fetched entity of that name, even when another
    saved component already has the entity's sequence (the base revision filled it by name; matching the sequence first
    left it empty and out of Structor's sequences)."""
    saved = sm.normalize(dict(components=[dict(name="Alpha", chains="A", sequence="KLAEMDKLAEMD"),
                                          dict(name="Beta", chains="B")]))
    s, _ = sm.merge(saved, dict(components=[dict(name="Beta", chains="B", sequence="KLAEMDKLAEMD")]))
    by = {c["name"]: c for c in s["components"]}
    assert len(s["components"]) == 2 and by["Beta"]["sequence"] == "KLAEMDKLAEMD"
    assert by["Alpha"]["sequence"] == "KLAEMDKLAEMD"
    saved = sm.normalize(dict(components=[dict(name="Alpha", chains="A", sequence="KLAEMDKLAEMD"),
                                          dict(chains="B")]))              # (empty, on chain B, no name)
    s, _ = sm.merge(saved, dict(components=[dict(name="Beta", chains="B", sequence="KLAEMDKLAEMD")]))
    assert [(c["chains"], c["sequence"]) for c in s["components"]] == [("A", "KLAEMDKLAEMD"), ("B", "KLAEMDKLAEMD")]


def test_components_by_a_shared_name(tmp_path):
    """Two components named alike (a fetch keeps two entities of one name: a cleaved precursor's chains) are both
    chosen by that name in a job's components (Structor, Model from sequence, the sequence check); a single-component
    lookup by that name says it names two."""
    from celeris.structor import sample_sequences
    p = Project(str(tmp_path / "prj"))
    s = sm.normalize(dict(components=[dict(name="Shared", chains="A", sequence="MKGWVVMKGWVV"),
                                      dict(name="Shared", chains="B", sequence="KLAEMDKLAEMD"),
                                      dict(name="Other", chains="C", sequence="WWWWWWWWWW")]))
    sm.save(p, s)
    seqs, chains, _ = sample_sequences(p, "Shared")
    assert sorted(seqs.values()) == ["KLAEMDKLAEMD", "MKGWVVMKGWVV"]
    assert [c["chains"] for c in sm.components_of(s, "Shared, C")] == ["A", "B", "C"]
    with pytest.raises(KeyError, match="2 components"):
        sm.component_of(s, "Shared")
    assert sm.component_of(s, "B")["sequence"] == "KLAEMDKLAEMD"


def test_merge_filled_sequence_takes_its_kind():
    """An empty component (kind protein by default) filled from an RNA entity takes the entity's kind, so Structor
    threads it as RNA, not as a protein sequence."""
    from celeris.structor import sample_sequences
    from celeris.structor_nucleic import sample_na_sequences
    saved = sm.normalize(dict(components=[dict(name="Guide")]))
    assert saved["components"][0]["kind"] == "protein"
    for kind in ("rna", None):                                  # given by the fetch, or read from the letters
        c = dict(name="Guide", chains="R", sequence="acgucaguacgu")
        if kind:
            c["kind"] = kind
        s, _ = sm.merge(saved, dict(components=[c]))
        g = s["components"][0]
        assert g["kind"] == "rna" and g["sequence"] == "ACGUCAGUACGU"
        assert sample_sequences(None, "", s["components"])[0] == {}
        assert sample_na_sequences(None, "", s["components"]) == {"Guide": ("rna", "ACGUCAGUACGU")}


# ------------------------------------------------------------------------------------------------- forms
def test_form_defaults_size_never_symmetry(tmp_path):
    """The particle size goes to the Pick / Extract / Class2D forms; no form gets the symmetry or helical values from
    the sample (/api/project/context and form_defaults), whatever the sample says."""
    from celeris import jobs, moviejobs
    p = Project(str(tmp_path / "prj"))
    assert sm.form_defaults(p, "Pick")["settings"] == {}
    sm.save(p, dict(name="X", symmetry="D2", diameter_a=120, longest_a=160, helical_rise_a=4.75, helical_twist_deg=-1))
    assert sm.form_defaults(p, "Pick")["settings"] == {"diameter_a": 120}
    assert sm.form_defaults(p, "Extract")["settings"] == {"particle_a": 160}
    assert sm.form_defaults(p, "Class2D")["settings"] == {"diameter_a": 200}
    for t in {**moviejobs.movie_registry(), **jobs.registry()}:
        got = sm.form_defaults(p, t)["settings"]
        assert not {k for k in got if "sym" in k or k.startswith("helical")}, t
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    h = {"X-Celeris-Project": p.root}
    r = c.post("/api/project/context", json={"type": "Pick", "inputs": {}}, headers=h).json()
    assert r["settings"] == {"diameter_a": 120} and "diameter" in r["why"]["diameter_a"] and r["sample_source"] == "X"
    for t in ("Refine3D", "InitialModel", "Class3D", "HeteroRefine", "Reconstruct", "LocalRefine"):
        r = c.post("/api/project/context", json={"type": t, "inputs": {}}, headers=h).json()
        assert not any("sym" in k or k.startswith("helical") for k in r["settings"]), t
    d = c.get("/api/project/sample", headers=h).json()
    assert d["sample"]["symmetry"] == "D2" and d["choices"]["symmetry"][0]["value"] == "D2"
    assert c.get(f"/api/project/sample?since={d['rev']}", headers=h).json() == {"rev": d["rev"], "unchanged": True}
    s = d["sample"]
    s["name"] = "Y"
    assert c.post("/api/project/sample", json={"sample": s}, headers=h).json()["sample"]["name"] == "Y"
    s["symmetry"] = "nonsense"
    assert c.post("/api/project/sample", json={"sample": s}, headers=h).status_code == 400
    col = c.get("/api/project/sample?collection=1", headers=h).json()["collection"]
    assert col == {}                                                         # no MotionCtf job yet


def test_choices_per_component(tmp_path):
    """The picker offers the whole complex and each component: sizes, volumes, chains, sequences; symmetry only as
    the user's statement; the Python API's Sample picks the same."""
    s = sm.normalize(dict(name="Channel + Fab", symmetry="C4", diameter_a=140, longest_a=180, pdb=["6CVM"],
                          alphafold=["P00722"], emdb=["11638"],
                          components=[dict(name="Channel", chains="A, B, C, D", copies=4, sequence=LYSOZYME_MATURE * 4),
                                      dict(name="Fab heavy", chains="H", copies=1, sequence=LYSOZYME_MATURE, longest_a=70),
                                      dict(name="Fab light", chains="L", copies=1, sequence=LYSOZYME_MATURE[:100])]))
    ch = sm.choices(s)
    assert [x["what"] for x in ch["size"] if not x["of"]] == ["diameter", "longest", "sphere"]
    assert {x["of"] for x in ch["size"]} >= {"", "Channel", "Fab heavy", "Fab light"}
    assert any(x["of"] == "Fab heavy" and x["value"] == 70 for x in ch["size"])     # its own size wins over the estimate
    assert ch["chains"][0]["value"] == "A, B, C, D, H, L" and len(ch["chains"]) == 4
    assert [x["value"] for x in ch["volume"]][0] == sm.derived(s)["volume_a3"] and len(ch["volume"]) == 4
    assert ch["symmetry"][0]["value"] == "C4" and ch["helix"] == []
    assert ch["alphafold"][0]["value"] == "AF-P00722-F1" and ch["emdb"][0]["value"] == "EMD-11638"
    S = sm.Sample(s)
    assert S.component("fab h").name == "Fab heavy" and S.component("L").name == "Fab light"
    assert S.component("all") is S and S.component("Channel").chains == ["A", "B", "C", "D"]
    assert S.diameter_a == 140 and S.ids("pdb") == ["6CVM"] and S.component("Fab heavy").diameter_a == 70
    with pytest.raises(KeyError):
        S.component("Fab")                                                   # two components start with it
    assert 0 < S.solvent_fraction(300) < 1 and S.solvent_fraction(300, "Fab light") > S.solvent_fraction(300)
    assert "C4" in repr(S)


# ------------------------------------------------------------------------------------------------- models, masks
def _pdb(path, chains):
    """A minimal PDB file: chains {id: [(number, three-letter name), ...]}, one CA per residue along a line."""
    three = {v: k for k, v in sm.RESIDUE_1.items() if len(k) == 3 and k not in ("MSE", "SEC", "PYL", "HSD", "HSE", "HSP",
                                                                                 "HIE", "HID", "HIP", "CYX", "ASX", "GLX", "UNK")}
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for ch, res in chains.items():
            for num, aa in res:
                n += 1
                f.write(f"ATOM  {n:5d}  CA  {three[aa]} {ch}{num:4d}    {n * 3.8:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00           C\n")
        f.write("END\n")


def test_sequence_check(tmp_path):
    """Chain A = the sample's sequence 1-60 with one substitution and 61-90 not modelled; chain B = another protein:
    A matched (identity, substitution named with its number, missing range), B matches none."""
    from celeris.modelval import read_model
    ref = LYSOZYME_MATURE
    a = [(i + 1, ref[i]) for i in range(60)]
    a[9] = (10, "W" if ref[9] != "W" else "A")
    other = "MSTNPKPQRKTKRNTNRRPQDVKFPGG"
    path = str(tmp_path / "m.pdb")
    _pdb(path, {"A": a, "B": [(i + 1, c) for i, c in enumerate(other)]})
    s = sm.normalize(dict(components=[dict(name="Lysozyme", chains="A", sequence=ref)]))
    r = sm.sequence_check(read_model(path), s)
    rows = {x["chain"]: x for x in r["chains"]}
    assert rows["A"]["component"] == "Lysozyme" and rows["A"]["substitutions"] == 1
    assert abs(rows["A"]["identity"] - 59 / 60) < 1e-4 and rows["A"]["mutations"][0] == f"{ref[9]}10{a[9][1]}"
    assert rows["A"]["missing"] == len(ref) - 60 and rows["A"]["missing_ranges"] == f"61-{len(ref)}"
    assert rows["B"]["identity"] is None and r["matched"] == 1 and r["total"] == 2
    assert any("chain B" in w for w in r["warnings"])
    assert sm.sequence_check(read_model(path), sm.normalize({})) is None    # no sequences: no check
    m = sm.measure_model(path)                                               # CAs on a line, 3.8 A apart
    assert abs(m["longest_a"] - (len(a) + len(other) - 1) * 3.8) < 0.1 and m["source"] == "model m.pdb"


def test_map_level_and_volume_note(tmp_path):
    """The level above which a volume lies (MaskCreate's threshold hint), and a mask against the expected volume."""
    v = np.zeros((20, 20, 20), np.float32)
    v[5:15, 5:15, 5:15] = 1.0 + np.linspace(0, 0.1, 1000).reshape(10, 10, 10)
    lev = sm.map_level(v, 1000 * 2.0 ** 3, 2.0)                             # 1000 voxels of 8 A^3
    assert 1.0 <= lev <= 1.0001 and (v >= lev).sum() == 1000
    with pytest.raises(ValueError):
        sm.map_level(v, 1e9, 2.0)
    p = Project(str(tmp_path / "prj"))
    assert sm.volume_note(p, 1e6) is None                                    # no mass: no hint
    sm.save(p, dict(components=[dict(name="x", copies=2, mass_da=100000)]))
    n = sm.volume_note(p, 2 * 121000)
    assert abs(n["share"] - 1.0) < 1e-3 and "100 %" in n["note"]


def test_report_section(tmp_path):
    from celeris.report import project_report
    p = Project(str(tmp_path / "prj"))
    imp = p.new_job("Import", dict(root="/data", pattern="*.tif"), [], "movies")
    p.set_status(imp, "finished", dict(movies=24))
    p.mark_final(imp)
    text = open(p.abs(project_report(p)["methods"]), encoding="utf-8").read()
    assert "## Sample" not in text                                           # nothing stated: no section
    sm.save(p, dict(name="Beta-galactosidase", organism="E. coli", symmetry="D2", pdb=["6CVM"],
                    components=[dict(name="LacZ", chains="A, B, C, D", copies=4, sequence=_uniprot("P00722")["sequence"]["value"])]))
    text = open(p.abs(project_report(p)["methods"]), encoding="utf-8").read()
    assert "## Sample" in text and text.index("## Sample") < text.index("## Methods")
    assert "**Beta-galactosidase**" in text and "| LacZ | A, B, C, D | 4 | 1024 | 116.5 |" in text
    assert "465.9 kDa" in text and "symmetry D2 (as stated)" in text and "PDB: 6CVM" in text


def test_python_api(tmp_path):
    from celeris import api
    prj = api.open(str(tmp_path / "prj"), create=True)
    assert "not described" in repr(prj.sample)
    S = prj.set_sample(name="Fab complex", components=[dict(name="Antigen", chains="A", sequence=LYSOZYME_MATURE),
                                                       dict(name="Fab", chains="H, L", mass_da=48000)], diameter_a=110)
    assert S.component("Fab").chains == ["H", "L"] and prj.sample.diameter_a == 110
    assert abs(prj.sample.mass_da - sm.mass_of(LYSOZYME_MATURE) - 48000) < 1
    assert prj.sample.choices("chains")[0]["value"] == "A, H, L" and prj.sample.sequences == {"Antigen": LYSOZYME_MATURE}
    import celeris.sample as mod
    orig = mod.get_json
    mod.get_json = fixture_get
    try:
        s2, filled, errors = prj.fetch_sample(uniprot="P00698")
    finally:
        mod.get_json = orig
    assert not errors and any("component" in f for f in filled) and prj.sample.ids("uniprot") == ["P00698"]


def test_map_measure_and_level_endpoints(tmp_path):
    """A map job holding an ellipsoid (semi-axes 40 / 25 / 15 A, 2 A voxels): Measure finds its longest dimension and
    the level endpoint the threshold enclosing a volume; both through /api/project/sample/*."""
    import torch
    from celeris import abinitio as ab
    p = Project(str(tmp_path / "prj"))
    b, apix = 64, 2.0
    c = (torch.arange(b, dtype=torch.float32) - b // 2) * apix
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = ((x / 40) ** 2 + (y / 25) ** 2 + (z / 15) ** 2 <= 1).float()
    j = p.new_job("ImportMap", dict(path="x.mrc", sym="C1"), [], "ell")
    ab._save_mrc(j.out("map.mrc"), v, apix)
    p.set_status(j, "finished", dict(box=b, apix=apix, resolution_a=6.0))
    ell = 4 / 3 * np.pi * 40 * 25 * 15
    m = sm.measure_map(p, j.id, mass_da=ell / 1.21)
    assert abs(m["longest_a"] - 80) < 10 and j.name in m["source"]
    lev = sm.volume_level(p, j.id, ell)
    assert 0 < lev["threshold"] < 1 and lev["lowpass_a"] == 9.0
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    cl = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    h = {"X-Celeris-Project": p.root}
    r = cl.post("/api/project/sample/level", json={"job": j.name, "volume_a3": ell}, headers=h).json()
    assert r["threshold"] == lev["threshold"]
    r = cl.post("/api/project/sample/measure", json={"job": j.name}, headers=h).json()
    assert abs(r["longest_a"] - 80) < 10
    assert cl.post("/api/project/sample/measure", json={}, headers=h).status_code == 400


def test_membrane_sample_refines_with_membrane_preset(tmp_path):
    """A membrane sample's Refine3D starts from the Membrane or flexible preset (micelle floor, wider band), in the form's context and
    in jobs.new_job's settings, under what the user gives; other samples and job types get nothing."""
    from celeris.jobworkflows import context
    p = Project(str(tmp_path / "p"))
    assert sm.membrane_defaults(p, "Refine3D")["settings"] == {}
    sm.update(p, particle_type="membrane")
    d = sm.membrane_defaults(p, "Refine3D")
    assert d["settings"].get("local_reg_mask_floor") == 0.6
    assert sm.membrane_defaults(p, "Class2D")["settings"] == {}
    assert context(p, "Refine3D", {})["settings"].get("align_res_factor") == 2.0
    im = sm.membrane_defaults(p, "InitialModel")["settings"]             # ab initio from the particles, three starts
    assert im.get("start") == "particles" and im.get("sgd_starts") == 3 and im.get("sgd_res_end_a") == 10.0
    sm.update(p, particle_type="soluble", membrane_mimetic="nanodisc")
    assert sm.membrane_defaults(p, "Refine3D")["settings"].get("local_reg_mask_floor") == 0.6
    for word in ("none", "None", " N/A ", "no", "-", "nan"):      # the free-text field saying "no mimetic"
        sm.update(p, particle_type="soluble", membrane_mimetic=word)
        assert sm.membrane_defaults(p, "Refine3D")["settings"] == {}, word
    sm.update(p, particle_type="", membrane_mimetic="None.")
    assert sm.membrane_defaults(p, "Refine3D")["settings"] == {}


def test_measure_uses_the_samples_volume_not_protein_density(tmp_path):
    """Measure thresholds a map at the sample's expected volume: derived() gives each component its own partial specific
    volume (RNA 0.91 A^3 / Da), but the measure turned the total mass into a volume at the protein's 1.21 A^3 / Da - a
    third more volume for an RNA sample, a lower level and a larger particle."""
    import torch
    from celeris import abinitio as ab
    from celeris import api
    prj = api.open(str(tmp_path / "prj"), create=True)
    p = prj.store
    b, apix = 64, 2.0
    c = (torch.arange(b, dtype=torch.float32) - b // 2) * apix
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    r2 = (x / 40) ** 2 + (y / 25) ** 2 + (z / 15) ** 2
    v = torch.clamp(1.5 - r2, 0, 1)                                 # a soft edge: the level decides the size
    j = p.new_job("ImportMap", dict(path="x.mrc", sym="C1"), [], "ell")
    ab._save_mrc(j.out("map.mrc"), v, apix)
    p.set_status(j, "finished", dict(box=b, apix=apix, resolution_a=6.0))
    ell = 4 / 3 * np.pi * 40 * 25 * 15
    prj.set_sample(name="RNA", components=[dict(name="rna", kind="rna", mass_da=round(ell / 0.91))])
    d = sm.derived(sm.read(p))
    assert abs(d["volume_a3"] - ell) < 0.01 * ell
    got = prj.measure_sample(map=j.id)
    want = sm.measure_map(p, j.id, cls=0, volume_a3=d["volume_a3"])
    old = sm.measure_map(p, j.id, mass_da=d["mass_da"])             # the protein density: 1.33 x the volume
    assert got["longest_a"] == want["longest_a"] and got["extents_a"] == want["extents_a"]
    assert old["extents_a"][0] > want["extents_a"][0]


def test_measure_reads_only_the_projects_model_files(tmp_path):
    """Measure is a read any user of the project may ask: a model it names by path must be a file of the project
    (filesend.project_file), never another file of the account - outside, through ../ or a link inside the project."""
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    p = Project(str(tmp_path / "prj"))
    out = tmp_path / "outside"
    out.mkdir()
    pdb = ("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
           "ATOM      2  CA  ALA A   2      30.000   0.000   0.000  1.00 20.00           C\nEND\n")
    (out / "m.pdb").write_text(pdb)
    os.makedirs(os.path.join(p.root, "models"), exist_ok=True)
    with open(os.path.join(p.root, "models", "m.pdb"), "w") as f:
        f.write(pdb)
    if os.name != "nt":
        os.symlink(str(out / "m.pdb"), os.path.join(p.root, "models", "link.pdb"))
    cl = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    h = {"X-Celeris-Project": p.root}
    for spec in (str(out / "m.pdb"), "../outside/m.pdb", "models/../../outside/m.pdb") + (
            ("models/link.pdb",) if os.name != "nt" else ()):
        r = cl.post("/api/project/sample/measure", json={"model": spec}, headers=h)
        assert r.status_code == 404, (spec, r.status_code, r.text)
    r = cl.post("/api/project/sample/measure", json={"model": "models/m.pdb"}, headers=h)
    assert r.status_code == 200 and r.json()["longest_a"] >= 29, r.text

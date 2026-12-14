# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Model from sequence (sample.py FASTA, seqfind.py, fragments.py, fragfit.py, seqmodel.py), with known answers and no
network (every fetch mocked):

    - FASTA: UniProt / RCSB / plain headers, copies and chains from headers, identical entries joined; the sample's
      components from a FASTA (add / update / replace);
    - alignment (BLOSUM62, affine gaps, free end gaps): identity and coverage of a mutated, truncated sequence;
    - structure lookup: the AlphaFold DB MD5 lookup, a UniProt id, the RCSB sequence search and EBI BLAST mocked;
      hits ordered by identity x coverage; the e-mail check; AlphaFold DB files downloaded once;
    - fragments: pLDDT trimming, the PAE domain split of a synthetic three-domain matrix (greedy modularity; the
      same partition as networkx's when it is installed); a model put on a query with a mismatch mutated;
    - placement: a two-domain map whose domains moved apart (a hinge the prediction does not have) - every order
      places both domains (C-alpha RMSD < 1.5 A); joint links them into one chain; a third fragment that is not in the
      map stays unplaced;
    - the job on a small project: fitted.cif, fragments.json / .csv, the report, the table's statuses.

    pytest -q tests/test_seqmodel.py
"""
import json
import os

import numpy as np
import pytest
import torch

from celeris import fragfit as ff
from celeris import fragments as fg
from celeris import modelfit as mf
from celeris import modelval as mv
from celeris import sample as sm
from celeris import seqfind as sf

BGAL = ("MTMITDSLAVVLQRRDWENPGVTQLNRLAAHPPFASWRNSEEARTDRPSQQLRSLNGEWRFAWFPAPEAVPESWLECDLPEADTVVVPSNWQMHGYDAPIYTNVTYPI"
        "TVNPPFVPTENPTGCYSLTFNVDESWLQEGQTRIIFDGVNSAFHLWCNGRWVGYGQDSRLPSEFDLSAFLRAGENRLAVMVLRWSDGSYLEDQDMWRMSGIFRDVSLL")


# ------------------------------------------------------------------------------------------------- FASTA
def test_fasta_headers_and_components():
    txt = (">sp|P00722|BGAL_ECOLI Beta-galactosidase OS=Escherichia coli (strain K12) OX=83333 GN=lacZ\n"
           + BGAL[:60] + "\n" + BGAL[60:] + "*\n"
           ">6CVM_2|Chains B, C|Other protein|Escherichia coli (562)\nMKKLLPTAAAGLLLLAAQPAMA\n"
           ">Fab heavy chain copies=2 chains=H,K\nEVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKG\n"
           ">again\n" + BGAL[:60] + BGAL[60:] + "\n")
    e = sm.parse_fasta(txt)
    assert [x["name"] for x in e] == ["Beta-galactosidase", "Other protein", "Fab heavy chain", "again"]
    assert e[0]["uniprot"] == "P00722" and e[0]["organism"].startswith("Escherichia coli") and e[0]["sequence"] == BGAL
    assert e[1]["chains"] == "B, C" and e[1]["copies"] == 2 and e[1]["organism"] == "Escherichia coli"
    assert e[2]["copies"] == 2 and e[2]["chains"] == "H, K"
    comps = sm.components_from_fasta(txt)
    assert len(comps) == 3 and comps[0]["copies"] == 2           # the identical entry joined
    assert comps[0]["mass_da"] == sm.mass_of(BGAL)
    assert sm.parse_fasta("ACDEFGHIKLMNPQ")[0]["sequence"] == "ACDEFGHIKLMNPQ"
    au = sm.parse_fasta(">7K8M_1|Chains A, C[auth E]|Spike|virus (2697049)\nMKKLLPTAAAGLLLLAAQPAMA\n")[0]
    assert au["chains"] == "A, E" and au["copies"] == 2         # the author's chain id, as the model files have it


def test_job_fasta_file_missing(tmp_path):
    """A FASTA path that does not exist is refused; it was read as a protein sequence ('seqs/complex.fasta' ->
    SEQSCOMPLEXFASTA) and the job made on it."""
    from celeris import seqmodel as smd
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    for f in ("seqs/complex.fasta", "complex_typo.fa", str(tmp_path / "none.fasta")):
        with pytest.raises(ValueError, match="no such file"):
            smd.components_of(p, smd.ModelFromSequenceSettings(fasta=f))
    with open(p.abs("ok.fasta"), "w", encoding="utf-8") as fh:
        fh.write(">a\n" + BGAL + "\n")
    assert smd.components_of(p, smd.ModelFromSequenceSettings(fasta="ok.fasta"))[0]["sequence"] == BGAL
    assert smd.components_of(p, smd.ModelFromSequenceSettings(fasta=BGAL))[0]["sequence"] == BGAL


def test_add_fasta_to_the_sample(tmp_path):
    p = str(tmp_path)
    sm.save(p, dict(name="complex", components=[dict(name="old", sequence="MKKLLPTAAAGLLLLAAQPAMA", copies=1)]))
    r = sm.add_fasta(p, ">new x3\n" + BGAL + "\n>renamed\nMKKLLPTAAAGLLLLAAQPAMA\n")
    s = sm.read(p)
    assert r["added"] == ["new"] and r["updated"] == ["renamed"]
    assert [c["name"] for c in s["components"]] == ["renamed", "new"] and s["components"][1]["copies"] == 3
    sm.add_fasta(p, ">sp|P00722|BGAL_ECOLI Beta-galactosidase\n" + BGAL)       # (no copies in the header: kept, not 1)
    assert sm.read(p)["components"][1]["copies"] == 3
    sm.add_fasta(p, ">sp|P00722|BGAL_ECOLI Beta-galactosidase\n" + BGAL, copies=4)
    assert sm.read(p)["components"][1]["copies"] == 4
    sm.add_fasta(p, ">only\n" + BGAL[:40], replace=True)
    assert [c["name"] for c in sm.read(p)["components"]] == ["only"]
    c = sm.normalize(dict(components=[dict(name="a", sequence=BGAL, structure="AF-P00722-F1",
                                           hits=[dict(id="AF-P00722-F1", identity="1", coverage=0.9, junk=3)])]))
    assert c["components"][0]["hits"] == [dict(id="AF-P00722-F1", identity=1.0, coverage=0.9)]
    assert c["components"][0]["structure"] == "AF-P00722-F1" and c["version"] == sm.VERSION


# ------------------------------------------------------------------------------------------------- alignment
def test_alignment_identity_and_coverage():
    assert np.allclose(sf.BLOSUM62, sf.BLOSUM62.T)
    q = BGAL
    t = q[20:200]
    t = t[:50] + "W" + t[51:100] + t[105:]                   # one substitution, a 5-residue deletion
    a = sf.align(q, t)
    assert a["aligned"] == len(t) and a["identical"] == len(t) - 1
    assert abs(a["coverage"] - len(t) / len(q)) < 1e-3
    assert a["qi"][0] == 20 and a["ti"][0] == 0
    assert a["qi"][50] == 70 and a["qi"][100] == 125          # past the deletion: the query jumps by 5
    b = sf.align("MKTAYIAKQRQISFVKSHFSRQ", "MKTAYIAKQRQISFVKSHFSRQ")
    assert b["identity"] == 1.0 and b["coverage"] == 1.0


# ------------------------------------------------------------------------------------------------- lookups (mocked)
def _fake_get(url, cache=None, timeout=30.0):
    if "sequence/summary" in url:
        if sf.md5(BGAL) in url:
            return {"structures": [{"summary": {"model_identifier": "AF-P00722-F1"}}]}
        raise OSError("HTTP Error 404: Not Found")
    if "/api/prediction/" in url:
        acc = url.rsplit("/", 1)[1]
        seq = BGAL if acc == "P00722" else BGAL[:150] + "A" * 30
        return [dict(entryId=f"AF-{acc}-F1", uniprotAccession=acc, uniprotSequence=seq, globalMetricValue=90.0,
                     uniprotDescription="beta-galactosidase", organismScientificName="E. coli", latestVersion=6,
                     cifUrl=f"https://x/AF-{acc}-F1-model_v6.cif", paeDocUrl=f"https://x/AF-{acc}-F1-pae_v6.json")]
    if "/result/" in url:
        return {"hits": [{"hit_acc": "AF-Q99999-F1", "hit_id": "AFDB:AF-Q99999-F1", "hit_desc": "x"}]}
    raise AssertionError(url)


def _fake_post(url, body, cache=None, timeout=60.0, form=False, raw=False):
    if "rcsbsearch" in url:
        return {"result_set": [{"identifier": "AF_AFP00722F1_1"}, {"identifier": "AF_AFQ11111F1_1"}]}
    if url.endswith("/run"):
        assert body["email"] == "someone@example.org" and body["database"] == "afdb"
        return "ncbiblast-R1"
    raise AssertionError(url)


def test_find_structures_mocked():
    r = sf.find_structures(BGAL, get=_fake_get, post=_fake_post, rows=4)
    ids = [h["id"] for h in r["hits"]]
    assert ids[0] == "AF-P00722-F1" and r["hits"][0]["identity"] == 1.0 and r["hits"][0]["coverage"] == 1.0
    assert "identical sequence" in r["hits"][0]["source"]
    assert "AF-Q11111-F1" in ids and r["hits"][1]["coverage"] < 1.0
    assert not r["errors"]
    calls = []
    r2 = sf.find_structures(BGAL[:200], email="someone@example.org", get=_fake_get, post=_fake_post,
                            get_txt=lambda u: calls.append(u) or ("RUNNING" if len(calls) < 2 else "FINISHED"),
                            sleep=lambda s: None, rows=4)
    assert "AF-Q99999-F1" in [h["id"] for h in r2["hits"]] and len(calls) == 2
    with pytest.raises(ValueError, match="e-mail"):
        sf.ebi_blast(BGAL, "not an address")
    assert sf.af_id("AF_AFP00722F1_1") == "AF-P00722-F1" and sf.af_id("p00722") == "AF-P00722-F1"
    assert sf.af_id("AF-P00722-F1-model_v4") == "AF-P00722-F1"


def test_afdb_ids_without_accession_and_isoforms(tmp_path):
    """The AlphaFold DB's ids of 2025 (AF-0000000365840314: P0DTC2, spike, a ColabFold model; the record's entryId and
    modelEntityId) and isoform models (AF-P04637-2-F1), as its MD5 lookup and prediction API answered when checked:
    found, fetched by their own id, and their files named by it (two such entries once shared '-model_v1.cif')."""
    for x, want in (("AF-0000000365840314", "AF-0000000365840314"), ("AF-0000000365840314-model_v1", "AF-0000000365840314"),
                    ("AF-P04637-2-F1", "AF-P04637-2-F1"), ("P04637-2", "AF-P04637-2-F1"), ("P04637", "AF-P04637-F1")):
        assert sf.af_id(x) == want, x
    recs = {"AF-0000000365840314": "P0DTC2", "AF-0000000015840890": "P0DTC9"}
    asked = []

    def get(url, cache=None, timeout=30.0):
        asked.append(url)
        if "sequence/summary" in url:
            return {"structures": [{"summary": {"model_identifier": i}} for i in
                                   ("AF-0000000365840314", "AF-P04637-2-F1")]}
        q = url.rsplit("/", 1)[1]
        acc = recs.get(q, q)
        eid = q if q in recs else f"AF-{q}-F1"
        return [dict(entryId=eid, modelEntityId=eid, uniprotAccession=acc, uniprotSequence=BGAL, latestVersion=1,
                     cifUrl=f"https://x/{eid}-model_v1.cif", paeDocUrl=f"https://x/{eid}-predicted_aligned_error_v1.json")]
    assert sf.afdb_exact(BGAL, get) == ["AF-0000000365840314", "AF-P04637-2-F1"]
    assert sf.afdb_record("AF-P04637-2-F1", get)["entryId"] == "AF-P04637-2-F1" and asked[-1].endswith("/P04637-2")

    def fetch(url):
        return f"data_x\nloop_\n_atom_site.id\n1\n# {url}\n".encode() if url.endswith(".cif") else b"[]"
    a = sf.afdb_files("AF-0000000365840314", str(tmp_path), get=get, fetch=fetch, log=lambda *a: None)
    b = sf.afdb_files("AF-0000000015840890", str(tmp_path), get=get, fetch=fetch, log=lambda *a: None)
    assert a["id"] == "AF-0000000365840314" and asked[-1].endswith("/AF-0000000015840890")
    assert a["cif"] != b["cif"] and "365840314" in open(a["cif"], encoding="utf-8").read() and "15840890" in open(b["cif"], encoding="utf-8").read()


def test_identical_hits_prefer_the_components_organism():
    """An identical sequence predicted for several species and UniProt entries: the component's organism wins the tie,
    then the 6-character (reviewed-style) accession - not the id's alphabetical order (A0A... before P / Q)."""
    org = {"A0A6P5QUI2": "Mus caroli", "A0A8C6IL63": "Mus spicilegus", "Q9CZB6": "Mus musculus",
           "A0A8C6AAAA": "Mus musculus", "P99999": "Rattus norvegicus"}

    def get(url, cache=None, timeout=30.0):
        if "sequence/summary" in url:
            return {"structures": [{"summary": {"model_identifier": f"AF-{a}-F1"}} for a in org]}
        if "/api/prediction/" in url:
            acc = url.rsplit("/", 1)[1]
            return [dict(entryId=f"AF-{acc}-F1", uniprotAccession=acc, uniprotSequence=BGAL, globalMetricValue=80.0,
                         organismScientificName=org[acc], latestVersion=6)]
        raise AssertionError(url)

    def post(url, body, **kw):
        return {"result_set": []}
    hits = sf.find_structures(BGAL, get=get, post=post)["hits"]
    assert [h["id"] for h in hits[:2]] == ["AF-P99999-F1", "AF-Q9CZB6-F1"]    # no organism: 6-character accessions
    hits = sf.find_structures(BGAL, get=get, post=post, organism="Mus musculus (10090)")["hits"]
    assert [h["id"] for h in hits[:2]] == ["AF-Q9CZB6-F1", "AF-A0A8C6AAAA-F1"]
    hits = sf.find_structures(BGAL, "A0A8C6IL63", get=get, post=post, organism="Mus musculus")["hits"]
    assert hits[0]["id"] == "AF-A0A8C6IL63-F1"                                   # the named accession first
    assert sf.same_organism("mus  Musculus", "Mus musculus (10090)") and not sf.same_organism("", "")
    assert not sf.same_organism("Mus caroli", "Mus musculus")
    assert not sf.same_organism("Human immunodeficiency virus 1", "Human immunodeficiency virus 2")
    assert not sf.same_organism("Severe acute respiratory syndrome coronavirus 2",
                                "Severe acute respiratory syndrome coronavirus")
    assert sf.same_organism("Escherichia coli (strain K12)", "Escherichia coli")
    assert sf.same_organism("Saccharomyces cerevisiae strain ATCC 204508 / S288c", "Saccharomyces cerevisiae")
    assert sf.same_organism("Saccharomyces cerevisiae S288C", "Saccharomyces cerevisiae (strain ATCC 204508 / S288c)")
    assert sf.same_organism("Escherichia coli K-12", "Escherichia coli (strain K12)")
    # a 10-character Swiss-Prot-style accession counts as reviewed; A0A... ones are the TrEMBL kind
    h = [dict(identity=1.0, coverage=1.0, kind="alphafold", accession=a_, organism="", id=f"AF-{a_}-F1")
         for a_ in ("A0A0A0AAA1", "Q9ZZZZ", "B7Z1A2C3D4", "")]
    assert [x["accession"] for x in sorted(h, key=lambda x: sf._hit_order(x, set(), ""))] == \
        ["B7Z1A2C3D4", "Q9ZZZZ", "A0A0A0AAA1", ""]                    # (no accession: a newer AF-0000... model)
    h2 = [dict(identity=1.0, coverage=1.0, kind="alphafold", accession="Q9NZ42", organism="", id=i)
          for i in ("AF-0000000210947902", "AF-Q9NZ42-F1")]
    assert sorted(h2, key=lambda x: sf._hit_order(x, set(), ""))[0]["id"] == "AF-Q9NZ42-F1"


def test_isoform_falls_back_to_the_canonical_model():
    """Most UniProt isoforms have no AlphaFold DB model: an isoform id that the database does not hold gives the
    canonical accession's record (marked isoform_of)."""
    calls = []

    def get(url, cache=None, timeout=30.0):
        calls.append(url)
        if url.endswith("/P04637-2"):
            raise OSError("HTTP Error 404: Not Found")
        return [dict(entryId="AF-P04637-F1", uniprotAccession="P04637", uniprotSequence="MEEPQSDPSV")]
    rec = sf.afdb_record("P04637-2", get=get)
    assert rec["entryId"] == "AF-P04637-F1" and rec["isoform_of"] == "P04637-2"
    assert calls[0].endswith("/P04637-2") and calls[1].endswith("/P04637")
    with pytest.raises(OSError):
        sf.afdb_record("P04637", get=lambda *a, **k: (_ for _ in ()).throw(OSError("down")))


def test_afdb_files_downloaded_once(tmp_path):
    got = []

    def fetch(url):
        got.append(url)
        return b"data_x\nloop_\n_atom_site.id\n1\n" if url.endswith(".cif") else b'[{"predicted_aligned_error": [[0]]}]'
    d = sf.afdb_files("P00722", str(tmp_path), get=_fake_get, fetch=fetch, log=lambda *a: None)
    d2 = sf.afdb_files("AF-P00722-F1", str(tmp_path), get=_fake_get, fetch=fetch, log=lambda *a: None)
    assert d["cif"] == d2["cif"] and os.path.exists(d["pae"]) and len(got) == 2


def test_afdb_files_gzip_body_and_missing_pae(tmp_path):
    """Newer AF-<number> entries: the .cif comes gzip-compressed without Content-Encoding and the PAE file may be
    refused (403): the model is unpacked, the PAE left out with a reason."""
    import gzip
    import urllib.error
    said = []

    def fetch(url):
        if url.endswith(".cif"):
            return gzip.compress(b"data_x\nloop_\n_atom_site.id\n1\n")
        raise urllib.error.HTTPError(url, 403, "Forbidden", None, None)
    d = sf.afdb_files("P00722", str(tmp_path), get=_fake_get, fetch=fetch, log=said.append)
    assert open(d["cif"], "rb").read().startswith(b"data_x") and d["pae"] is None
    assert any("no PAE" in s and "403" in s for s in said)
    with pytest.raises(ValueError, match="holds no atoms"):
        sf.afdb_files("Q12345", str(tmp_path), get=_fake_get, fetch=lambda u: gzip.compress(b"<html>403</html>"),
                      log=said.append)


def test_choose_structures_tries_the_next_hit(monkeypatch):
    """A found hit whose files cannot be used: the next hit is taken, the failure logged."""
    from celeris import seqmodel as smod
    hits = [dict(id=f"AF-{a}-F1", source="s", identity=1.0, coverage=1.0) for a in ("Q11111", "Q22222")]
    monkeypatch.setattr(sf, "find_structures", lambda *a, **k: dict(hits=hits, errors=[], steps=[]))

    def files(project, comp, choice, log=print):
        if choice == "AF-Q11111-F1":
            raise ValueError("holds no atoms")
        return dict(id=choice, kind="alphafold", cif="x.cif", pae=None, chain="", record={})
    monkeypatch.setattr(smod, "structure_files", files)
    said = []
    s = smod.ModelFromSequenceSettings()
    out = smod.choose_structures(None, [dict(name="A", sequence=BGAL)], s, log=said.append)
    assert out[0]["source"]["id"] == "AF-Q22222-F1" and "source_error" not in out[0]
    assert any("holds no atoms - trying AF-Q22222-F1" in x for x in said)


def test_a_short_peptide_does_not_stop_the_lookup(monkeypatch):
    """A FASTA with a peptide under 10 residues (an H3K27me3 tail with PRC2, DAMGO with the mu receptor: the model
    benchmark's 9KOF / 9PU5) stopped the whole job in find_structures; the peptide now stays without a structure and the
    other components are looked up."""
    from celeris import seqmodel as smod
    real = sf.find_structures
    monkeypatch.setattr(sf, "find_structures", lambda seq, *a, **k: real(seq, *a, **k) if len(seq) < 10 else
                        dict(hits=[dict(id="AF-Q22222-F1", source="s", identity=1.0, coverage=1.0)], errors=[], steps=[]))
    monkeypatch.setattr(smod, "structure_files", lambda project, comp, choice, log=print: dict(
        id=choice, kind="alphafold", cif="x.cif", pae=None, chain="", record={}))
    said = []
    out = smod.choose_structures(None, [dict(name="tail", sequence="ATKAARKS"), dict(name="A", sequence=BGAL)],
                                 smod.ModelFromSequenceSettings(), log=said.append)
    assert out[0]["source"] is None and "at least 10 residues" in out[0]["source_error"]
    assert out[1]["source"]["id"] == "AF-Q22222-F1"
    assert any("tail: not looked up" in x for x in said)


# ------------------------------------------------------------------------------------------------- fragments
def test_plddt_trimming_and_b():
    p = np.array([90] * 20 + [40] * 10 + [85] * 4 + [30] * 3 + [95] * 30)
    k = fg.confident(p, 70)
    assert k[:20].all() and not k[20:37].any() and k[37:].all()          # the 4-residue run is too short
    m = _globule(40, 4, 10.0)                                 # a deposited model: B 30 is no pLDDT, nothing trimmed
    m.b[:] = 30.0
    qm, info = fg.to_query(m, "A" * 40)
    r = fg.make_fragments(qm, info, plddt=None, min_residues=10)
    assert sum(f["n_res"] for f in r["fragments"]) == 40 and r["n_removed_low"] == 0
    assert fg.make_fragments(qm, info, min_residues=10)["n_removed_low"] == 40     # info's B read as pLDDT
    b = fg.plddt_to_b([100, 70, 50])
    assert b[0] < b[1] < b[2] and abs(b[1] - 8 * np.pi ** 2 * 1.5 ** 2 / 3) < 1e-6


def _pae_blocks(sizes, seed=0, inner=2.0, outer=22.0):
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    P = np.full((n, n), outer) + rng.normal(0, 1.5, (n, n))
    s = 0
    for k in sizes:
        P[s:s + k, s:s + k] = inner + np.abs(rng.normal(0, 0.8, (k, k)))
        s += k
    return np.clip(P, 0.2, 31.75)


def test_pae_domains_of_three_blocks():
    sizes = (80, 45, 120)
    P = _pae_blocks(sizes)
    lab = fg.pae_domains(P, np.arange(sum(sizes)))
    want = np.repeat(np.arange(3), sizes)
    assert (lab == want).all()
    keep = np.r_[0:70, 90:125, 125:245]                       # a gap in the second domain
    lab2 = fg.pae_domains(P, keep)
    assert (lab2 == want[keep]).all()
    nx = pytest.importorskip("networkx")
    W = np.where(P < 5, 1 / P, 0.0)
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0)
    g = nx.from_numpy_array(W)
    com = nx.algorithms.community.greedy_modularity_communities(g, weight="weight")
    assert sorted(len(c) for c in com) == sorted(sizes)


def _globule(n_res, seed, rad, start=1, chain="A"):
    """A compact chain (tests/test_modelfit.py's globule: backbone + CB per residue) numbered from start."""
    rng = np.random.default_rng(seed)
    ca, fails = [np.zeros(3)], 0
    while len(ca) < n_res:
        d = rng.normal(size=3)
        p = ca[-1] + 3.8 * d / np.linalg.norm(d)
        if np.linalg.norm(p) < rad and (len(ca) < 2 or np.min(np.linalg.norm(np.array(ca[:-1]) - p, axis=1)) > 4.0):
            ca.append(p)
            fails = 0
        else:
            fails += 1
            if fails > 200:
                del ca[-5:]
                ca, fails = ca or [np.zeros(3)], 0
    xyz, el, nm, rs = [], [], [], []
    for i, p in enumerate(ca):
        for a, e in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C")):
            off = np.zeros(3) if a == "CA" else rng.normal(size=3)
            if a != "CA":
                off = 1.5 * off / np.linalg.norm(off)
            xyz += [p + off]
            el.append(e)
            nm.append(a)
            rs.append(str(i + 1))
    n = len(xyz)
    m = mv.Model(xyz=np.array(xyz), element=np.array(el), b=np.full(n, 30.0, np.float32), occ=np.ones(n, np.float32),
                 name=np.array(nm), resname=np.array(["ALA"] * n), chain=np.array([chain] * n), resseq=np.array(rs),
                 het=np.zeros(n, bool))
    num = np.asarray(m.resseq).astype(int) + start - 1
    return mv.Model(xyz=m.xyz, element=m.element, b=np.full(len(m), 90.0, np.float32), occ=m.occ, name=m.name,
                    resname=m.resname, chain=m.chain, resseq=num.astype(str), het=m.het)


def test_to_query_renumbers_and_mutates():
    q = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWUAQRALL"[:120]
    m = _globule(120, 3, 18.0, start=101)
    m.resname = np.array([fg.THREE.get(q[int(x) - 101], "ALA") for x in m.resseq])
    m.resname[np.asarray(m.resseq) == "151"] = "GLY"           # one residue differs from the query (an Ala there)
    qm, info = fg.to_query(m, "MS" + q)                       # the query starts two residues earlier
    nums = np.unique(mf._resnum(qm))
    assert nums.min() == 3 and nums.max() == 122 and info["coverage"] > 0.98
    assert [(p, a, b) for p, a, b in info["changed"]] == [(53, "GLY", "ALA")]   # model 151 = query 53
    assert len(info["rows"]) == 120


def test_to_query_takes_the_chain_of_the_sequence():
    """A predicted complex (an AlphaFold 3 / ColabFold file: chain A another protein, chain B this one, one PAE matrix
    over both): the chain whose sequence it is, and PAE rows past chain A's. Taking the first chain places an unrelated
    chain aligned at identity 0.22, coverage 0.92 as the component."""
    rng = np.random.default_rng(1)
    qa = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 120))
    qb = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 100))
    A = _globule(120, 3, 18.0, chain="A")
    A.resname = np.array([fg.THREE[qa[int(x) - 1]] for x in A.resseq])
    B = _globule(100, 4, 16.0, chain="B")
    B.resname = np.array([fg.THREE[qb[int(x) - 1]] for x in B.resseq])
    m = mf._concat([A, B])
    qm, info = fg.to_query(m, qb)
    assert set(qm.chain.astype(str)) == {"B"} and info["identity"] == 1.0 and info["chain"] == "B"
    assert info["rows"][0] == 120 and info["rows"][-1] == 219
    P = _pae_blocks((120, 50, 50), seed=3)
    r = fg.make_fragments(qm, info, pae=P, min_residues=10)
    assert sorted(f["n_res"] for f in r["fragments"]) == [50, 50] and r["method"] == "pae"
    assert fg.to_query(m, qa)[1]["chain"] == "A" and fg.to_query(m, qb, chain="A")[1]["identity"] < 0.5


# ------------------------------------------------------------------------------------------------- placement
def _rot(deg, axis):
    a = np.radians(deg)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


N, APIX = 96, 1.5


@pytest.fixture(scope="module")
def two_domains():
    """A predicted two-domain chain (residues 1-150 and 156-245) and a map of it with domain B turned 35 deg about a
    hinge near the link (the prediction's arrangement is off): what each domain's own fit must find."""
    A = _globule(150, 21, 16.0, start=1)
    B = _globule(90, 22, 13.0, start=156)
    ctr = (N // 2) * APIX
    A = mv.moved(A, np.eye(3), np.array([ctr - 14.0, ctr, ctr]) - A.xyz.mean(0))
    B = mv.moved(B, np.eye(3), np.array([ctr + 18.0, ctr + 2.0, ctr]) - B.xyz.mean(0))
    pred = mf._concat([A, B])
    seq = "".join(np.random.default_rng(9).choice(list("ACDEFGHIKLMNPQRSTVWY"), 245))
    pred.resname = np.array([fg.THREE[seq[int(x) - 1]] for x in pred.resseq])
    hinge = np.array([ctr + 2.0, ctr, ctr])
    Rh = _rot(35, (0, 0.3, 1))
    Bt = mv.moved(B, Rh, hinge - Rh @ hinge)
    truth = mf._concat([A, Bt])
    v = mf.lowpass(mv.model_map(truth, N, APIX), APIX, 5.0)
    g = torch.Generator(device=v.device).manual_seed(5)
    vol = (v + 0.3 * v.std() * torch.randn(v.shape, generator=g, device=v.device)).cpu().numpy()
    P = _pae_blocks((150, 90), seed=2)
    return dict(pred=pred, truth=truth, vol=vol, pae=P, seq=seq)


def _frags_of(d, extra=None):
    m = d["pred"]
    res = fg.residues(m)
    info = dict(rows=np.arange(len(res)), plddt=np.full(len(res), 90.0))
    r = fg.make_fragments(m, info, pae=d["pae"], name="P")
    out = []
    for f in r["fragments"]:
        # each fragment from a random pose: placement must not depend on where the prediction put it
        R = mf.quat_to_matrix(torch.as_tensor(np.random.default_rng(f["n_res"]).normal(size=(1, 4)))).numpy()[0]
        f["model"] = mv.moved(f["model"], R, np.array([5.0, -7.0, 3.0]))
        f.update(key=f["name"], comp=0, copies=1)
        out.append(f)
    if extra is not None:
        out.append(dict(name="X/1", key="X/1", comp=1, copies=1, n_res=extra.xyz.shape[0] // 5, model=extra))
    return r, out


def _rmsd_to_truth(p, frs, truth):
    f = frs[p["frag"]]
    num = f["ca_num"]
    tca = truth.xyz[np.asarray(truth.name) == "CA"]
    tnum = mf._resnum(truth)[np.asarray(truth.name) == "CA"]
    ref = np.stack([tca[tnum == k][0] for k in num]) - (N // 2) * APIX
    return float(np.sqrt(((p["ca"] - ref) ** 2).sum(1).mean()))


@pytest.mark.parametrize("order", ["sequential", "pursuit", "joint"])
def test_two_domain_placement(two_domains, order):
    r0, frags = _frags_of(two_domains)
    assert len(frags) == 2 and r0["method"] == "pae"
    r = ff.place_fragments(frags, two_domains["vol"], APIX, 5.0, order=order, check_hand=False, hand=False,
                           log=lambda *a: None)
    assert len(r["placements"]) == 2 and not r["unplaced"]
    for p in r["placements"]:
        assert _rmsd_to_truth(p, r["frags"], two_domains["truth"]) < 1.5
    if order == "joint":
        assert len({p["chain"] for p in r["placements"]}) == 1      # linked: one chain
        assert all("cc_final" in p for p in r["placements"])


def test_absent_fragment_stays_out(two_domains):
    stray = _globule(70, 77, 12.0, start=1, chain="X")
    _, frags = _frags_of(two_domains, extra=stray)
    r = ff.place_fragments(frags, two_domains["vol"], APIX, 5.0, order="pursuit", check_hand=False, hand=False,
                           log=lambda *a: None)
    keys = {p["key"] for p in r["placements"]}
    assert keys == {"P/1", "P/2"} and [u["key"] for u in r["unplaced"]] == ["X/1"], \
        [(p["key"], round(p["z"], 2), p["gap"]) for p in r["placements"]]


def test_hand_is_found(two_domains):
    from celeris.voltools import flip_hand
    _, frags = _frags_of(two_domains)
    v = flip_hand(torch.as_tensor(two_domains["vol"])).numpy()
    lines = []
    r = ff.place_fragments(frags, v, APIX, 5.0, order="pursuit", check_hand=True, log=lines.append)
    assert r["hand_flipped"] and r["hand_z"][True] > r["hand_z"][False]
    assert len(r["placements"]) == 2
    # every search of the first pass logged with its count (2 fragments x 2 hands; the pool reuses the hand's)
    searched = [x for x in lines if x.startswith("[fragments] search ")]
    assert [x.split(":")[0] for x in searched] == [f"[fragments] search {k} of 4" for k in range(1, 5)]
    assert sum("mirrored map" in x for x in searched) == 2


@pytest.fixture(scope="module")
def c3_pairs():
    """A C3 map (axis z through the centre voxel) of three copies of a pair of touching domains (an Fv's two chains)."""
    from celeris.abinitio import symmetry_ops
    ctr = (N // 2) * APIX
    A = _globule(90, 31, 12.0, chain="A")
    B = _globule(80, 32, 11.0, chain="B")
    A = mv.moved(A, np.eye(3), np.array([ctr + 24.0, ctr, ctr + 4.0]) - A.xyz.mean(0))
    B = mv.moved(B, np.eye(3), np.array([ctr + 26.0, ctr + 22.0, ctr - 3.0]) - B.xyz.mean(0))
    c = np.full(3, ctr)
    ops = symmetry_ops("C3").double().numpy()
    truth = mf._concat([mv.moved(x, S, c - S @ c) for S in ops for x in (A, B)])
    v = mf.lowpass(mv.model_map(truth, N, APIX), APIX, 5.0)
    g = torch.Generator(device=v.device).manual_seed(7)
    vol = (v + 0.3 * v.std() * torch.randn(v.shape, generator=g, device=v.device)).cpu().numpy()
    frags = []
    for k, m in enumerate((A, B)):
        R = mf.quat_to_matrix(torch.as_tensor(np.random.default_rng(40 + k).normal(size=(1, 4)))).numpy()[0]
        frags.append(dict(name=f"{'AB'[k]}/1", key=f"{'AB'[k]}/1", comp=k, copies=1, n_res=len(m.xyz) // 5,
                          model=mv.moved(m, R, np.array([3.0, -5.0, 2.0]))))
    return dict(vol=vol, frags=frags)


def test_symmetry_mates_are_copies_not_rivals(c3_pairs):
    """One copy asked for in a C3 map: the fragment's three symmetry-equivalent sites gave it no gap over its 'rivals'
    (gap ~0 < gap_min) and nothing was placed. With the map's point group, mates are copies: placed, the second domain
    next to the first, and the two missing copies named."""
    q = lambda *a: None                                                   # noqa: E731
    r0 = ff.place_fragments(c3_pairs["frags"], c3_pairs["vol"], APIX, 5.0, order="joint", hand=False, log=q)
    assert not r0["placements"]
    lines = []
    r = ff.place_fragments(c3_pairs["frags"], c3_pairs["vol"], APIX, 5.0, order="joint", hand=False, sym="C3",
                           log=lines.append)
    assert sorted(p["key"] for p in r["placements"]) == ["A/1", "B/1"] and r["sym"] == "C3"
    a, b = r["placements"]
    assert ff._min_dist(a["ca"], b["ca"]) < 8.0                         # one protomer's pair, not two protomers'
    assert len(r["sym_notes"]) == 2 and all("copies=3" in x for x in r["sym_notes"])
    r3 = ff.place_fragments([dict(f, copies=3) for f in c3_pairs["frags"]], c3_pairs["vol"], APIX, 5.0,
                            order="joint", hand=False, sym="C3", log=q)
    assert len(r3["placements"]) == 6 and not r3["sym_notes"]
    ra = ff.place_fragments(c3_pairs["frags"], c3_pairs["vol"], APIX, 5.0, order="assign", hand=False, sym="C3", log=q)
    assert sorted(p["key"] for p in ra["placements"]) == ["A/1", "B/1"]   # (the choice's confidence: mates no rivals)


def test_a_point_group_the_map_does_not_hold_is_named(c3_pairs):
    """A stated point group the map does not hold (D2 on a C3 map) is dropped to C1 as before, and now said: the result
    carries the stated and the used point group and a note (the job's warnings; it was only a log line)."""
    q = lambda *a: None                                                   # noqa: E731
    r = ff.place_fragments(c3_pairs["frags"], c3_pairs["vol"], APIX, 5.0, order="joint", hand=False, sym="D2", log=q)
    assert r["sym"] is None and r["sym_stated"] == "D2" and r["sym_refused"] is not None
    assert r["sym_notes"] and "does not hold D2" in r["sym_notes"][0]
    r3 = ff.place_fragments(c3_pairs["frags"], c3_pairs["vol"], APIX, 5.0, order="joint", hand=False, sym="C3", log=q)
    assert r3["sym"] == "C3" and r3["sym_refused"] is None and not any("does not hold" in x for x in r3["sym_notes"])


def test_chain_labels_of_unlinked_pieces():
    """Pieces of a one-copy component that the sequence links do not join stay one chain with the component's own id,
    and a free chain id never takes another component's own id (an unplaced subunit's letter stayed free and a second
    piece of another subunit was written under it)."""
    from celeris import seqmodel as smod
    comps = [dict(name="S4", chains="B", copies=1), dict(name="S6", chains="C", copies=1),
             dict(name="S14", chains="D", copies=2)]
    frs = [dict(key=f"f{i}", n_res=n) for i, n in enumerate((60, 50, 300, 100, 80))]
    pls = [dict(comp=0, chain=0, frag=0), dict(comp=0, chain=1, frag=1),          # S4: two unlinked pieces
           dict(comp=2, chain=0, frag=2), dict(comp=2, chain=1, frag=2),          # S14: a fragment in both copies
           dict(comp=2, chain=2, frag=3)]                                         # ... and a third unlinked piece
    labels, notes = smod.copy_labels(dict(frags=frs, placements=pls), comps)
    assert labels[:2] == [0, 0] and labels[2:4] == [0, 1] and labels[4] == 0
    assert len(notes) == 2 and notes[0].startswith("S4: f1 not linked") and "f2" in notes[1]
    ids = smod._chain_ids(comps, {0: 1, 2: 2})
    assert ids[(0, 0)] == "B" and ids[(2, 0)] == "D" and ids[(2, 1)] not in ("B", "C", "D")


# ------------------------------------------------------------------------------------------------- the job
def test_job(tmp_path, two_domains):
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "two_domains")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(two_domains["vol"]), APIX)
    p.set_status(rj, "finished", dict(resolution_a=5.0, box=N, apix=APIX))
    pred = two_domains["pred"]
    seq = two_domains["seq"]                                  # the chain 1-245 (151-155: not modelled)
    mv.write_cif(p.abs("pred.cif"), pred)
    with open(p.abs("pred_pae.json"), "w", encoding="utf-8") as f:
        json.dump([{"predicted_aligned_error": two_domains["pae"].round(2).tolist()}], f)
    sm.save(p, dict(name="two domains", components=[dict(name="P", sequence=seq, copies=1, structure="pred.cif")]))
    j = jobs.new_job(p, "ModelFromSequence", {"map": rj.id}, dict(refine=False, validate=False, morph="off",
                                                                 check_hand=False, plddt_min=0))
    s = jobs.registry()["ModelFromSequence"].run(p, j, log=lambda *a: None)
    assert s["placements"] == 2 and s["placements_wanted"] == 2 and not s["hand_flipped"]
    assert os.path.exists(j.find("fitted.cif")) and os.path.exists(j.find("fragments.csv"))
    with open(j.find("fragments.json"), encoding="utf-8") as f:
        d = json.load(f)
    assert [x["status"] for x in d["fragments"]] == ["placed", "placed"]
    fit = mv.read_model(j.find("fitted.cif"))
    assert set(fit.chain.astype(str)) == {"A"} and mv.model_file(p.job(j.id)) == j.find("fitted.cif")
    assert "fragments placed" in jobs.registry()["ModelFromSequence"].key(s)


def test_one_bad_structure_does_not_stop_the_others(tmp_path, two_domains):
    """A component whose structure cannot be cut (here its PAE file is for another model) is reported and left out;
    the others are built. It used to end the whole job with that one error."""
    from celeris import seqmodel as smd
    mv.write_cif(str(tmp_path / "pred.cif"), two_domains["pred"])
    with open(tmp_path / "pae_ok.json", "w", encoding="utf-8") as f:
        json.dump([{"predicted_aligned_error": two_domains["pae"].round(2).tolist()}], f)
    with open(tmp_path / "pae_bad.json", "w", encoding="utf-8") as f:
        json.dump([{"predicted_aligned_error": [[0.0] * 30] * 30}], f)
    src = dict(id="pred.cif", kind="file", cif=str(tmp_path / "pred.cif"), chain="", how="given")
    comps = [dict(name="good", sequence=two_domains["seq"], source=dict(src, pae=str(tmp_path / "pae_ok.json"))),
             dict(name="bad", sequence=two_domains["seq"], source=dict(src, pae=str(tmp_path / "pae_bad.json")))]
    frags, recs = smd.fragments_of(comps, smd.ModelFromSequenceSettings(plddt_min=0), log=lambda *a: None)
    assert len(frags) == 2 and all(f["comp"] == 0 for f in frags)
    assert "error" not in recs[0] and "does not match" in recs[1]["error"]


def test_written_model_is_not_read_as_a_prediction(tmp_path):
    """fitted.pdb carries the AlphaFold DB licence note (REMARK 250) and B factors already made from the pLDDT (12-59
    A^2 for pLDDT 70-98): read again (ModelValidate / RefineModel naming the file), its B was taken for pLDDT
    because of the word AlphaFold in the header - B 12 read as pLDDT 12 became 300."""
    from celeris import seqmodel as smd
    m = _globule(60, 1, 12.0)
    m.b = fg.plddt_to_b(np.linspace(70, 98, len(m))).astype(np.float32)
    p = str(tmp_path / "fitted.cif")
    smd.write_model(p, m, "x", {"A": "P"}, True)
    for f in (p, p[:-4] + ".pdb"):
        with open(f, encoding="utf-8") as fh:
            assert "CC-BY" in fh.read()
        mm = mv.read_model(f)
        assert mv.predicted_model(f, mm) is None, f
        assert np.allclose(mv.plddt_as_b(f, mm)[0].b, mm.b)
    af = str(tmp_path / "af.pdb")                               # an AlphaFold DB file is still recognised
    mv.write_pdb(af, m)
    with open(af, encoding="utf-8") as fh:
        txt = fh.read()
    with open(af, "w", encoding="utf-8") as fh:
        fh.write("TITLE     ALPHAFOLD MONOMER V2.0 PREDICTION FOR X\n" + txt)
    assert mv.predicted_model(af, mv.read_model(af)) == "AlphaFold header record"


def test_dashboard_and_api_endpoints(tmp_path, monkeypatch):
    """/api/project/sample/fasta (unsaved, then saved), /structures (the lookup mocked), the Python API's methods."""
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from celeris.project import Project
    from celeris.webapp import create
    p = Project(str(tmp_path / "prj"))
    monkeypatch.setattr(sf, "find_structures", lambda seq, uniprot="", **k: dict(
        hits=[dict(id="AF-P00722-F1", kind="alphafold", identity=1.0, coverage=1.0, aligned=len(seq), source="mock")],
        errors=[], steps=[]))
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    h = {"X-Celeris-Project": p.root}
    r = c.post("/api/project/sample/fasta", json={"text": ">bgal copies=4\n" + BGAL}, headers=h).json()
    assert r["added"] == ["bgal"] and r["sample"]["components"][0]["copies"] == 4 and not sm.read(p)["components"]
    c.post("/api/project/sample/fasta", json={"text": ">bgal copies=4\n" + BGAL, "apply": True}, headers=h)
    assert sm.read(p)["components"][0]["name"] == "bgal"
    r = c.post("/api/project/sample/structures", json={"component": "bgal", "apply": True}, headers=h).json()
    assert r["hits"][0]["id"] == "AF-P00722-F1" and sm.read(p)["components"][0]["structure"] == "AF-P00722-F1"
    assert c.post("/api/project/sample/fasta", json={"text": "> \n"}, headers=h).status_code == 400
    import celeris as cel
    prj = cel.open(p.root)
    s, added, updated = prj.sample_fasta(">other\nMKKLLPTAAAGLLLLAAQPAMA\n")
    assert added == ["other"] and len(s.components) == 2
    assert prj.find_structures("other")[0]["id"] == "AF-P00722-F1"


def test_plddt_on_a_0_1_scale_is_not_trimmed_away():
    """A prediction with pLDDT as 0 - 1 (ESMFold): read x 100, so 0.9 is kept at plddt_min 70 and its B is pLDDT 90's
    (read as 0 - 1, every residue is under 70 and the fragment is trimmed away)."""
    m = _globule(40, 4, 10.0)
    m.b[:] = 0.9
    qm, info = fg.to_query(m, "A" * 40)
    r = fg.make_fragments(qm, info, min_residues=10)
    assert r["n_removed_low"] == 0 and sum(f["n_res"] for f in r["fragments"]) == 40, r["removed_low"]
    assert all(f["plddt_mean"] == 90.0 for f in r["fragments"])
    assert all(abs(float(f["model"].b.mean()) - fg.plddt_to_b([90.0])[0]) < 1e-3 for f in r["fragments"])


def test_a_failed_morph_is_a_warning(tmp_path, two_domains, monkeypatch):
    """The default morph raising after the fragments were placed: the job keeps the rigid placement (as before) and
    its summary's warnings say so - the error was only in the run log and in summary.morph.error, so a finished build
    looked morphed on the job page."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris.project import Project

    def boom(*a, **k):
        raise RuntimeError("out of memory in the morph")
    monkeypatch.setattr(mf, "morph_into_map", boom)
    p = Project(str(tmp_path / "prj"))
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "two_domains")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(two_domains["vol"]), APIX)
    p.set_status(rj, "finished", dict(resolution_a=5.0, box=N, apix=APIX))
    mv.write_cif(p.abs("pred.cif"), two_domains["pred"])
    with open(p.abs("pred_pae.json"), "w", encoding="utf-8") as f:
        json.dump([{"predicted_aligned_error": two_domains["pae"].round(2).tolist()}], f)
    sm.save(p, dict(name="two domains", components=[dict(name="P", sequence=two_domains["seq"], copies=1,
                                                         structure="pred.cif")]))
    j = jobs.new_job(p, "ModelFromSequence", {"map": rj.id}, dict(refine=False, validate=False, check_hand=False,
                                                                 plddt_min=0))
    s = jobs.registry()["ModelFromSequence"].run(p, j, log=lambda *a: None)
    assert s["morph"] == {"error": "out of memory in the morph"} and s["placements"] == 2
    assert any("morph into the map failed (out of memory in the morph)" in w for w in s["warnings"]), s["warnings"]
    # refine on where no RefineModel can be queued (a cluster node): the warning must not say one starts
    j2 = jobs.new_job(p, "ModelFromSequence", {"map": rj.id}, dict(refine=True, validate=False, check_hand=False,
                                                                  plddt_min=0))
    monkeypatch.setattr(p, "remote", True)
    s2 = jobs.registry()["ModelFromSequence"].run(p, j2, log=lambda *a: None)
    assert "refine_job" not in s2 and any("cannot be queued" in w for w in s2["warnings"]), s2["warnings"]
    assert not any("starts from" in w for w in s2["warnings"]), s2["warnings"]


def test_a_prediction_without_its_pae_file_says_plddt_was_not_used(tmp_path, two_domains):
    """A local prediction (a ModelCIF with a pLDDT metric) without its PAE file beside it: its pLDDT is not read, so
    plddt_min (70 by default) removed nothing - silently. The fragments are as before (a change of which residues are
    placed is left to a measured fix); the component's record and the job's warnings now say pLDDT was not used."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "two_domains")
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), torch.as_tensor(two_domains["vol"]), APIX)
    p.set_status(rj, "finished", dict(resolution_a=5.0, box=N, apix=APIX))
    pred = two_domains["pred"]
    pred = mv.subset(pred, np.arange(len(pred)))
    pred.b = np.full(len(pred), 90.0, np.float32)
    mv.write_cif(p.abs("pred.cif"), pred)
    with open(p.abs("pred.cif"), "a", encoding="utf-8") as f:       # a ModelCIF pLDDT metric (AlphaFold DB's files)
        f.write("#\n_ma_qa_metric.id 1\n_ma_qa_metric.name pLDDT\n_ma_qa_metric.mode local\n")
    assert mv.predicted_model(p.abs("pred.cif"), mv.read_model(p.abs("pred.cif")))
    sm.save(p, dict(name="two domains", components=[dict(name="P", sequence=two_domains["seq"], copies=1,
                                                         structure="pred.cif")]))
    j = jobs.new_job(p, "ModelFromSequence", {"map": rj.id}, dict(refine=False, validate=False, morph="off",
                                                                 check_hand=False))
    s = jobs.registry()["ModelFromSequence"].run(p, j, log=lambda *a: None)
    assert any("pLDDT was not used" in w and "plddt_min 70" in w for w in s["warnings"]), s["warnings"]

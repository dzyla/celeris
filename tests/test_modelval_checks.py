# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModelValidate's model checks on a real protein fragment (tests/data/frag_protein.pdb, CPU, a few seconds):

    - clashes are heavy-atom only: a polar H placed on an N-H...O hydrogen bond (H...O 1.9 A) is no clash, and the
      clash score of the model with such hydrogens equals the one without;
    - alternate conformers: one per residue (highest occupancy, then the first label) before validation, so a residue
      with a second side-chain conformer adds no clashes and the counts match the model without it;

    pytest -q tests/test_modelval_checks.py
"""
import os
from dataclasses import fields

import numpy as np

from celeris import modelgeom as mg
from celeris import modelval as mv

DATA = os.path.join(os.path.dirname(__file__), "data")


def _frag():
    return mv.read_model(os.path.join(DATA, "frag_protein.pdb"))


def _cat(models):
    m0 = models[0]
    for m in models:
        m.alternate_ids()
    return mv.Model(**{f.name: np.concatenate([getattr(m, f.name) for m in models]) for f in fields(m0)
                       if f.name not in ("ss", "links")})


def _with_hbond_hydrogens(m):
    """Backbone H on every N that has an O 2.6-3.2 A away (not its own residue's), 1.0 A along N -> O: H...O 1.6-2.2 A,
    as an H-bond. Returns the model (H after the heavy atoms) and the number of H added."""
    nm, el = m.name.astype(str), m.element.astype(str)
    N, O = np.flatnonzero(nm == "N"), np.flatnonzero(el == "O")
    res = m.residues()
    rows = []
    for i in N:
        d = np.linalg.norm(m.xyz[O] - m.xyz[i], axis=1)
        ok = (d > 2.6) & (d < 3.2) & (res[O] != res[i])
        if not ok.any():
            continue
        j = O[ok][np.argmin(d[ok])]
        u = (m.xyz[j] - m.xyz[i]) / np.linalg.norm(m.xyz[j] - m.xyz[i])
        h = mv.subset(m, [i])
        h.xyz = m.xyz[i][None] + 1.0 * u[None]
        h.name, h.element = np.array(["H"]), np.array(["H"])
        rows.append(h)
    return _cat([m] + rows), len(rows)


def test_hydrogen_bonds_are_no_clashes():
    m = _frag()
    mh, nh = _with_hbond_hydrogens(m)
    assert nh >= 5
    hh = np.flatnonzero(mh.element.astype(str) == "H")
    # the H really sit at hydrogen-bond distance from an O (what a rule with H radius 1.1 A calls a clash)
    o = mh.xyz[mh.element.astype(str) == "O"]
    dmin = np.array([np.linalg.norm(o - mh.xyz[i], axis=1).min() for i in hh])
    assert (dmin < 2.2).sum() >= 5
    a = mg.geometry(m)["summary"]
    b = mg.geometry(mh)["summary"]
    assert b["clashes"] == a["clashes"]
    assert b["clash_score"] == a["clash_score"]            # per 1000 heavy atoms: the H do not dilute it either
    pairs = mg.clashes(mh, mg.residues(mh))["pairs"]
    assert not np.isin(pairs[:, :2].astype(int), hh).any()


def _with_alternates(m, every=3):
    """A second conformer (B, occupancy 0.4; A 0.6) of the side chain of every k-th residue with one beyond CB, rotated
    120 deg about CA-CB (clashes with the first, as a real alternative would if both were kept)."""
    r = mg.residues(m)
    nm = m.name.astype(str)
    alt = np.full(len(m), "", "U1")
    occ = m.occ.copy()
    extra, n_alt = [], 0
    for k, (s, e) in enumerate(zip(r["start"], r["end"])):
        idx = np.arange(s, e)
        sc = idx[~np.isin(nm[idx], ("N", "CA", "C", "O", "CB"))]
        if k % every or len(sc) < 2 or "CB" not in nm[idx]:
            continue
        ca, cb = m.xyz[idx[nm[idx] == "CA"][0]], m.xyz[idx[nm[idx] == "CB"][0]]
        a = (cb - ca) / np.linalg.norm(cb - ca)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + np.sin(2.1) * K + (1 - np.cos(2.1)) * K @ K
        alt[sc], occ[sc] = "A", 0.6
        b = mv.subset(m, sc)
        b.xyz = (m.xyz[sc] - cb) @ R.T + cb
        b.altloc, b.occ = np.full(len(sc), "B", "U1"), np.full(len(sc), 0.4, np.float32)
        extra.append((e, b))
        n_alt += 1
    m2 = mv.subset(m, np.arange(len(m)))
    m2.altloc, m2.occ = alt, occ
    # insert each residue's B atoms right after it (as files order them)
    parts, last = [], 0
    for e, b in extra:
        parts += [mv.subset(m2, np.arange(last, e)), b]
        last = e
    parts.append(mv.subset(m2, np.arange(last, len(m2))))
    return _cat(parts), n_alt


def test_one_conformer_before_validation():
    m = _frag()
    ma, n_alt = _with_alternates(m)
    assert n_alt >= 5
    both = mg.geometry(ma)["summary"]
    one = mv.one_conformer(ma)
    assert len(one) == len(m)
    assert np.allclose(one.xyz, m.xyz)                     # conformer A (occupancy 0.6) kept, B dropped
    s = mg.geometry(one)["summary"]
    s0 = mg.geometry(m)["summary"]
    assert both["clashes"] > s0["clashes"]                 # both conformers: they clash with each other
    assert s["clashes"] == s0["clashes"]
    # highest occupancy wins over the label: B at 0.7 is kept
    mb = mv.subset(ma, np.arange(len(ma)))
    al = mb.altloc.astype(str)
    mb.occ = np.where(al == "A", 0.3, np.where(al == "B", 0.7, mb.occ)).astype(np.float32)
    kept = mv.one_conformer(mb).altloc.astype(str)
    assert (kept == "B").sum() > 0 and (kept == "A").sum() == 0
    # validate() works on one conformer: the same atom count and Q-score points as the model without alternates
    n = 96
    o = m.xyz.mean(0) - n / 2
    vol = mv.model_map(m, n, 1.0, o, dev=None).cpu().numpy()
    va = mv.validate(vol, ma, 1.0, origin_a=o, q=True, log=lambda *a: None)["summary"]
    v0 = mv.validate(vol, m, 1.0, origin_a=o, q=True, log=lambda *a: None)["summary"]
    assert va["alternate_conformers"] == n_alt
    assert va["atoms"] == v0["atoms"] == len(m)
    assert abs(va["q_mean"] - v0["q_mean"]) < 1e-4


def test_heavy_atom_count():
    """summary atoms = every atom read, heavy_atoms = without H / D (Table 1's "Non-hydrogen atoms")."""
    m = _frag()
    mh, nh = _with_hbond_hydrogens(m)
    n = 96
    o = m.xyz.mean(0) - n / 2
    vol = mv.model_map(m, n, 1.0, o, dev=None).cpu().numpy()
    s = mv.validate(vol, mh, 1.0, origin_a=o, q=False, log=lambda *a: None)["summary"]
    assert s["atoms"] == len(mh) == len(m) + nh
    assert s["heavy_atoms"] == len(m)


def _map(m, n=96, seed=0):
    o = m.xyz.mean(0) - n / 2
    v = mv.model_map(m, n, 1.0, o, dev=None).cpu().numpy()
    rng = np.random.default_rng(seed)
    s = v.std()
    return v, [v + 0.3 * s * rng.standard_normal(v.shape).astype(np.float32) for _ in range(2)], o


def test_resolution_source_never_the_models_own_fit():
    """report(): res given > the map job's > the half maps' corrected FSC 0.143 > none, never the map-model FSC 0.5
    crossing; expected Q only inside 1.5 - 5 A."""
    m = _frag()
    v, (h1, h2), o = _map(m)
    q = lambda *a: None  # noqa: E731
    s = mv.report(v, m, 1.0, o, log=q, geometry=False)["summary"]
    assert s["resolution_source"] == "none" and s["resolution_a"] is None and "q_expected" not in s
    assert "not graded" in s["grading"] and s["cc_resolution_a"] == max(s["map_model_masked_0.5_a"], 2.0)
    s = mv.report(v, m, 1.0, o, log=q, geometry=False, stated_res_a=3.2)["summary"]
    assert s["resolution_source"] == "map job" and s["resolution_a"] == 3.2 and s["q_expected"] == mv.expected_q(3.2)
    s = mv.report(v, m, 1.0, o, h1, h2, log=q, geometry=False, stated_res_a=3.2)["summary"]
    assert s["resolution_source"] == "map job"
    s = mv.report(v, m, 1.0, o, h1, h2, log=q, geometry=False)["summary"]
    assert s["resolution_source"].startswith("half maps") and s["resolution_a"] == max(s["half_maps_corrected_0.143_a"], 2.0)
    s = mv.report(v, m, 1.0, o, res_a=9.0, log=q, geometry=False)["summary"]
    assert s["resolution_source"] == "given" and "q_expected" not in s and "not graded" in s["q_grading"]
    assert any("not graded" in w for w in mv.warnings_for(s))


def test_expected_q_range():
    lo, hi = mv.EXPECTED_Q_RANGE
    assert (lo, hi) == (1.5, 5.0)
    assert mv.expected_q(11.0) == mv.expected_q(5.0) > 0.2           # clamped (the cubic: 0.13 at 11 A, < 0 past 13.6)
    assert mv.q_expected_graded(11.0) is None and mv.q_expected_graded(1.2) is None
    assert mv.q_expected_graded(3.0) == mv.expected_q(3.0)
    assert np.all(np.diff([mv.expected_q(x) for x in np.linspace(lo, hi, 30)]) < 0)


def test_predicted_model_plddt_to_b(tmp_path):
    """A ModelCIF pLDDT metric or an AlphaFold PDB header: the B column (pLDDT) turned into B (Oeffner et al. 2022);
    an ordinary model keeps its B."""
    m = _frag()
    m.b = np.linspace(40, 95, len(m)).astype(np.float32)
    cif, pdb, plain = str(tmp_path / "af.cif"), str(tmp_path / "af.pdb"), str(tmp_path / "plain.cif")
    mv.write_cif(cif, m)
    with open(cif, "a", encoding="utf-8") as f:
        f.write("loop_\n_ma_qa_metric.id\n_ma_qa_metric.mode\n_ma_qa_metric.name\n1 global pLDDT\n#\n")
    mv.write_cif(plain, m)
    mv.write_pdb(pdb, m)
    with open(pdb, encoding="utf-8") as f:
        body = f.read()
    with open(pdb, "w", encoding="utf-8") as f:
        f.write("TITLE     ALPHAFOLD MONOMER V2.0 PREDICTION FOR TEST\n" + body)
    for p in (cif, pdb):
        r = mv.read_model(p)
        out, info = mv.plddt_as_b(p, r)
        assert info is not None, p
        assert out.b[np.argmax(r.b)] < out.b[np.argmin(r.b)]       # confident atoms sharp, not blurred
    r = mv.read_model(plain)
    out, info = mv.plddt_as_b(plain, r)
    assert info is None and np.array_equal(out.b, r.b)
    big = mv.subset(mv.read_model(cif), np.arange(len(m)))
    big.b = big.b + 100.0                                            # B beyond 100: not pLDDT whatever the file says
    assert mv.predicted_model(cif, big) is None
    from celeris.fragments import plddt_to_b
    assert np.allclose(plddt_to_b([90, 70, 50]), [11.96, 59.22, 293.31], atol=0.01)
    # a deposited experimental entry that names AlphaFold in its title (8T0B: "... SOLVED WITH ALPHAFOLD", EXPDTA X-RAY
    # DIFFRACTION, B 36 - 66): its B is B - it was read as pLDDT and rewritten to a mean of 257 A^2
    exp = str(tmp_path / "exp.pdb")
    with open(exp, "w", encoding="utf-8") as f:
        f.write("HEADER    UNKNOWN FUNCTION                        15-MAY-23   XXXX\n"
                "TITLE     NOVEL DOMAIN OF UNKNOWN FUNCTION SOLVED WITH ALPHAFOLD\n"
                "EXPDTA    X-RAY DIFFRACTION\n" + body)
    r = mv.read_model(exp)
    out, info = mv.plddt_as_b(exp, r)
    assert info is None and np.array_equal(out.b, r.b)
    with open(exp, "w", encoding="utf-8") as f:                        # a prediction's own EXPDTA stays one
        f.write("TITLE     ALPHAFOLD MONOMER V2.0 PREDICTION FOR TEST\nEXPDTA    THEORETICAL MODEL\n" + body)
    assert mv.plddt_as_b(exp, mv.read_model(exp))[1] is not None


def test_masked_fsc_and_cc_ignore_a_solvent_offset():
    """A constant added to the map (a solvent level) leaves the masked map-model FSC and the model-mask CC as they were
    (the solvent median is subtracted); the CC is the one inside the mask, below the whole-box correlation of the
    masked maps that the zeros outside inflate."""
    import torch
    m = _frag()
    v, (h1, h2), o = _map(m)
    q = lambda *a: None  # noqa: E731
    a = mv.validate(h1, m, 1.0, h1, h2, o, q=False, log=q)
    off = 5.0 * float(v.std())
    b = mv.validate(h1 + off, m, 1.0, h1 + off, h2 + off, o, q=False, log=q)
    for k in ("map_model_masked_0.5_a", "half1_masked_0.5_a", "half_maps_masked_0.143_a"):
        assert a["summary"][k] == b["summary"][k], k
    assert abs(a["summary"]["cc_model_mask"] - b["summary"]["cc_model_mask"]) < 1e-6
    assert abs(b["summary"]["solvent_level"] - off) < 0.2 * off
    assert "cc_mask" not in a["summary"]
    mk, mm = a["mask"], a["model_map"]
    vt = torch.as_tensor(h1, device=mk.device)           # (the mask is on the report's device: a GPU where there is one)
    box = float(torch.corrcoef(torch.stack([(vt * mk).flatten(), (mm * mk).flatten()]))[0, 1])
    assert a["summary"]["cc_model_mask"] < box


def test_page_grades_only_comparable_numbers():
    """web/modelreport.js gradeOf: no colour for the heavy-atom clash score, for atom inclusion at the model-volume
    contour, for Q without an expected value; the usual colours otherwise (node runs the function)."""
    import json
    import re
    import shutil
    import subprocess
    import pytest
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    js = open(os.path.join(os.path.dirname(mv.__file__), "web", "modelreport.js"), encoding="utf-8").read()
    src = "\n".join([re.search(r"^const isNum = .*$", js, re.M).group(0), re.search(r"^const grade = .*$", js, re.M).group(0),
                     re.search(r"^function gradeOf\(k, v, S\) \{.*?^\}", js, re.M | re.S).group(0)])
    cases = [("clash_score", 2.0, {}), ("atom_inclusion", 0.9, {"contour_source": "model volume"}),
             ("atom_inclusion", 0.9, {"contour_source": "EMDB recommended"}), ("q_mean", 0.7, {}),
             ("q_mean", 0.7, {"q_expected": None}), ("q_mean", 0.7, {"q_expected": 0.72}),
             ("rama_outliers_pct", 0.1, {})]
    body = src + f"\nprocess.stdout.write(JSON.stringify({json.dumps(cases)}.map(([k, v, S]) => gradeOf(k, v, S))));"
    r = subprocess.run([node, "-e", body], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["", "", "g-good", "", "", "g-good", "g-good"]


def test_cif_tokens_quotes():
    """mmCIF tokens: plain lines split on blanks; quoted values whole, a quote inside a word kept (O5'), a quote ends
    only before white space; ;-text fields one token."""
    lines = ["data_x\n", "_a.b 'two words' \"O5'\" O5' it's 'a'b' \n", ";line one\n", "line two\n", ";\n", "1 2.5 ? .\n"]
    assert list(mv._cif_tokens(iter(lines))) == ["data_x", "_a.b", "two words", "O5'", "O5'", "it's", "a'b",
                                                 "line one\nline two", "1", "2.5", "?", "."]


def test_pdb_round_trip_keeps_chains_numbers_and_conformers(tmp_path):
    """write_pdb -> read_pdb and write_cif -> read_cif keep chains (two-character ids of a model with > 62 chains,
    written in columns 21-22: they were read from column 22 alone, 70 chains came back as 3), negative residue numbers,
    insertion codes and alternate locations."""
    n = 70
    ch = np.repeat([f"{chr(65 + i % 26)}{chr(97 + i // 26)}" for i in range(n)], 3)
    m = mv.Model(xyz=np.random.default_rng(0).uniform(-50, 50, (3 * n, 3)), element=np.array(["N", "C", "O"] * n),
                 b=np.full(3 * n, 20, np.float32), occ=np.ones(3 * n, np.float32), name=np.array(["N", "CA", "O"] * n),
                 resname=np.array(["ALA"] * (3 * n)), chain=ch, resseq=np.array(["-5", "12A", "7"] * n),
                 het=np.zeros(3 * n, bool), altloc=np.array(["", "A", "B"] * n))
    for ext, write in (("pdb", mv.write_pdb), ("cif", mv.write_cif)):
        p = str(tmp_path / f"m.{ext}")
        write(p, m)
        r = mv.read_model(p)
        assert (r.chain == m.chain).all(), ext
        assert (r.resseq == m.resseq).all() and (r.altloc == m.altloc).all(), ext
        assert np.abs(r.xyz - m.xyz).max() < 1e-3


def test_model_map_radius_per_atom():
    """model_map: one atom at B 500 widens only its own neighbourhood; the map is the sum of each atom's map."""
    m = _frag()
    n = 64
    o = m.xyz.mean(0) - n / 2
    a = mv.model_map(mv.subset(m, np.arange(len(m) - 1)), n, 1.0, o)
    w = mv.subset(m, np.array([len(m) - 1]))
    w.b = np.array([500.0], np.float32)
    b = mv.model_map(w, n, 1.0, o)
    both = mv.subset(m, np.arange(len(m)))
    both.b = np.concatenate([m.b[:-1], [500.0]]).astype(np.float32)
    c = mv.model_map(both, n, 1.0, o)
    assert float(c.abs().max()) > 0 and float(b.abs().max()) > 0
    assert float((c - a - b).abs().max()) < 1e-5 * float(c.abs().max())


def test_rotamers_ignore_methyl_labels_without_changing_atoms():
    m = _frag()
    m = mv.subset(m, np.isin(m.resseq, ["64", "81", "101"]))
    expected = mg.side_chains(m)
    # Standard VAL, LEU, VAL. For the last VAL the other methyl scores *higher*.
    np.testing.assert_allclose(expected["rotamer"], [0.075853, 0.024880, 0.075146], atol=1e-5)
    for num in ("64", "81", "101"):
        pair = np.flatnonzero(m.resseq == num)[-2:]
        m.name[pair] = m.name[pair[::-1]]
    names, xyz = m.name.copy(), m.xyz.copy()
    actual = mg.side_chains(m)
    np.testing.assert_array_equal(actual["rotamer"], expected["rotamer"])
    assert actual["summary"] == expected["summary"]
    np.testing.assert_array_equal(m.name, names)
    np.testing.assert_array_equal(m.xyz, xyz)


def test_side_chains_and_rama_z():
    """side_chains: an ideal C-beta reads ~0 A, one moved 0.4 A is an outlier; rama_z: every residue at its class's
    most populated point reads high (too ideal), every one in a sparse region low; report() carries both."""
    m = _frag()
    sc = mg.side_chains(m)
    cb0 = sc["cbeta"].copy()
    assert np.nanmedian(cb0) < 0.1 and sc["summary"]["cbeta_outliers"] == 0
    r = mg.residues(m)
    j = int(np.flatnonzero(np.isfinite(cb0))[0])
    a = r["start"][j] + int(np.flatnonzero(m.name[r["start"][j]:r["end"][j]] == "CB")[0])
    mm = mv.subset(m, np.arange(len(m)))
    mm.xyz = m.xyz.copy()
    mm.xyz[a] += np.array([0.4, 0.0, 0.0])
    s2 = mg.side_chains(mm)
    assert s2["cbeta"][j] > 0.3 and s2["summary"]["cbeta_outliers"] == 1
    t = mg.rama_z_terms(m)
    ok = np.isfinite(t["value"])
    assert ok.sum() >= 10
    hi = dict(t, value=np.where(ok, 1.0, np.nan))
    lo = dict(t, value=np.where(ok, 0.001, np.nan))
    zh, zl = mg.rama_z(m, hi)["whole"], mg.rama_z(m, lo)["whole"]
    assert zh["z"] > 3 and zl["z"] < -3 and zh["n"] == int(ok.sum())
    v, (h1, h2), o = _map(m)
    s = mv.report(v, m, 1.0, o, h1, h2, 3.0, log=lambda *a: None)["summary"]
    for k in ("rama_z_whole", "rama_z_whole_sd", "rotamer_outliers", "cbeta_outliers", "cbeta_deviation_median_a"):
        assert k in s, k


def test_restrained_by_walks_the_model_line():
    """restrained_by: a validation of a fit of a RefineModel's model names the RefineModel; a rigid fit of a deposited
    model names nothing; a FitModel with its morph on counts."""
    from types import SimpleNamespace as NS
    jobs = {1: NS(type="RefineModel", params={}, name="001_refinemodel"),
            2: NS(type="FitModel", params={"model_job": 1, "morph": "off"}, name="002_fitmodel"),
            3: NS(type="FitModel", params={"morph": "off"}, name="003_fitmodel"),
            4: NS(type="FitModel", params={"morph": "refine"}, name="004_fitmodel")}
    prj = NS(job=lambda i: jobs[int(i)])
    assert mv.restrained_by(prj, jobs[2]) == "001_refinemodel"
    assert mv.restrained_by(prj, jobs[3]) is None
    assert mv.restrained_by(prj, jobs[4]) == "004_fitmodel"
    assert mv.restrained_by(prj, None) is None


def test_compare_reports_across_cc_definitions():
    """A report written before the CCs became phenix.map_model_cc's (no cc_mask_atom_radius) and a newer one:
    their CCs are not differenced (an old RefineModel job's input report made on request mixed the two)."""
    from celeris import modelrefine as mr
    from celeris import modelval as mv
    res = dict(key=["A:1:ALA", "A:2:GLY"], q=[0.5, 0.6], cc=[0.8, 0.7])
    old = dict(summary=dict(cc_mask=0.85, cc_box=0.7, q_mean=0.5), residues=res)
    new = dict(summary=dict(cc_mask=0.80, cc_box=0.6, cc_mask_atom_radius=0.86, q_mean=0.55),
               residues=dict(res, q=[0.55, 0.6], cc=[0.75, 0.72]))
    c = mv.compare_reports(new, old)
    rows = {r["key"]: r for r in c["summary"]}
    assert rows["cc_mask"]["a"] is None and rows["cc_mask"]["b"] == 0.85 and rows["cc_mask"]["a_raw"] == 0.80
    assert rows["q_mean"]["a"] == 0.55 and rows["q_mean"]["b"] == 0.5
    assert c["residues"]["dcc"] == [None, None] and c["residues"]["dq"] == [-0.05, 0.0] and "cc_note" in c
    assert "CC_mask" not in mr.improvement_line(c) and "Q" in mr.improvement_line(c)
    c2 = mv.compare_reports(new, dict(new, summary=dict(new["summary"], cc_mask=0.9)))
    assert {r["key"]: r for r in c2["summary"]}["cc_mask"]["b"] == 0.9 and "cc_note" not in c2


def test_compare_reports_says_when_the_maps_differ():
    """Two reports scored on different maps (or pixel sizes, or resolutions) are compared with a note: their FSC / CC /
    Q differences mix the models with the maps. Before, a ModelValidate `compare` of a model on a sharpened map with
    one on the unsharpened map listed the differences as the models' own."""
    from celeris import modelval as mv
    res = dict(key=["A:1:ALA"], q=[0.5], cc=[0.8])
    a = dict(summary=dict(cc_mask=0.8, cc_mask_atom_radius=0.8, q_mean=0.5, cc_resolution_a=3.0), residues=res,
             map="jobs/001_refine3d/maps/map.mrc", apix=1.0, box_a=64.0)
    same = mv.compare_reports(a, dict(a, summary=dict(a["summary"], q_mean=0.6)))
    assert "unlike" not in same and mv.unlike_reports(a, dict(a)) == []
    other_map = mv.compare_reports(a, dict(a, map="jobs/002_sharpen/maps/map.mrc"))
    assert len(other_map["unlike"]) == 1 and "002_sharpen" in other_map["unlike_note"]
    b = dict(a, apix=1.2, box_a=76.8, summary=dict(a["summary"], cc_resolution_a=3.4))
    assert len(mv.compare_reports(a, b)["unlike"]) == 3
    assert mv.unlike_reports(a, dict(summary={}, residues=res)) == []      # (an older report without the values)


def test_fetch_model_second_mirror_serves_assemblies(tmp_path, monkeypatch):
    """A biological assembly falls back to PDBe's assembly files (static/entry/download/<id>-assembly-<n>.cif.gz); the
    address used before answers 404, so with RCSB unreachable no assembly could be downloaded. No network: urlopen is
    replaced."""
    import gzip
    import io
    import urllib.request
    from celeris import modelval as mv
    assert mv.pdb_urls("1stp") == ["https://files.rcsb.org/download/1STP.cif.gz",
                                   "https://www.ebi.ac.uk/pdbe/entry-files/download/1stp.cif"]
    assert mv.pdb_urls("1STP", "1") == ["https://files.rcsb.org/download/1STP-assembly1.cif.gz",
                                        "https://www.ebi.ac.uk/pdbe/static/entry/download/1stp-assembly-1.cif.gz"]
    asked = []

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(req, timeout=0):
        asked.append(req.full_url)
        if "rcsb" in req.full_url:
            raise OSError("unreachable")
        return R(gzip.compress(b"data_x\nloop_\n_atom_site.id\n1\n"))
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    p = mv.fetch_model("1STP", str(tmp_path), "1", log=lambda *a: None)
    assert asked[-1].endswith("/static/entry/download/1stp-assembly-1.cif.gz") and open(p, encoding="utf-8").read().startswith("data_x")


def test_non_cubic_map_is_refused_not_misread():
    """validate / q_scores work on cubes (every job's map is one; others are padded by importmap._cube first): a
    (z, y, x) array that is not a cube is refused with what to do, not read with z's size for every
    axis."""
    import pytest
    import torch
    m = _frag()
    v = torch.zeros((24, 48, 48))
    with pytest.raises(ValueError, match="not a cube"):
        mv.validate(v, m, 1.0, q=False, log=lambda *a, **k: None)
    with pytest.raises(ValueError, match="not a cube"):
        mv.q_scores(v, m, 1.0)
    s = mv.validate(torch.zeros((48, 48, 48)), m, 1.0, q=False, log=lambda *a, **k: None)["summary"]
    assert "atoms_in_box" in s or s


def test_padded_map_keeps_its_frame(tmp_path):
    """voltools._read pads a non-cubic map file to a cube about its centre; cube_origin moves the origin with the
    padding, so a point in A is the same voxel of the density in the file and in the padded cube (the header's origin
    with the padded array put models off by the padding)."""
    import mrcfile
    from celeris.voltools import _read, cube_origin
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 30, 40)).astype(np.float32)          # z, y, x
    p = str(tmp_path / "m.mrc")
    with mrcfile.new(p) as m:
        m.set_data(a)
        m.voxel_size = 1.5
        m.header.origin.x, m.header.origin.y, m.header.origin.z = 10.0, -4.0, 7.0
    v, ap = _read(p)
    assert v.shape == (40, 40, 40) and ap == 1.5
    o_file = np.array([10.0, -4.0, 7.0])
    o = cube_origin(p, ap, v.shape[0])
    for i_xyz in ([0, 0, 0], [39, 29, 19], [17, 3, 11]):
        pt = o_file + np.array(i_xyz) * ap                          # this voxel's position in A
        j = np.rint((pt - o) / ap).astype(int)
        assert v[j[2], j[1], j[0]] == a[i_xyz[2], i_xyz[1], i_xyz[0]]
    q = str(tmp_path / "c.mrc")
    with mrcfile.new(q) as m:
        m.set_data(np.zeros((16, 16, 16), np.float32))
        m.voxel_size = 2.0
        m.header.origin.x = 3.0
    assert np.allclose(cube_origin(q, 2.0, 16), [3.0, 0.0, 0.0])


def test_pdb_elements_without_element_columns(tmp_path):
    """No element columns (77-78 blank): the PDB convention, not the name's first letter - an ion residue's element is
    its name (HETATM CA CA = calcium, FE = iron), a two-letter element starts in column 13 of a ligand's atom name,
    one-letter ones are in column 14; protein atom names (C-alpha " CA ", hydrogens "HD21", "1HB ") as before."""
    lines = [
        "ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00 20.00",
        "ATOM      2  CA  ALA A   1      11.639   6.071  -5.147  1.00 20.00",
        "ATOM      3 HD21 ASN A   2      12.000   6.000  -5.000  1.00 20.00",
        "ATOM      4 1HB  ALA A   1      12.500   6.000  -5.000  1.00 20.00",
        "HETATM    5 CA    CA A 101      15.000   5.000  -2.000  1.00 30.00",
        "HETATM    6 FE   HEM A 102      16.000   5.000  -2.000  1.00 30.00",
        "HETATM    7  CHA HEM A 102      17.000   5.000  -2.000  1.00 30.00",
        "HETATM    8 FE    FE A 103      18.000   5.000  -2.000  1.00 30.00",
        "HETATM    9 ZN    ZN A 104      19.000   5.000  -2.000  1.00 30.00",
        "HETATM   10 CL    CL A 105      20.000   5.000  -2.000  1.00 30.00",
        "HETATM   11 MG    MG A 106      21.000   5.000  -2.000  1.00 30.00",
        "HETATM   12  C1  NAG A 107      22.000   5.000  -2.000  1.00 30.00",
        "HETATM   13 NA    NA A 108      23.000   5.000  -2.000  1.00 30.00",
        "HETATM   14  K     K A 109      24.000   5.000  -2.000  1.00 30.00",
    ]
    p = tmp_path / "noel.pdb"
    p.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    m = mv.read_pdb(str(p))
    assert list(m.element) == ["N", "C", "H", "H", "CA", "FE", "C", "FE", "ZN", "CL", "MG", "C", "NA", "K"]


def test_cis_pro_rama_class_is_molprobitys():
    """The Ramachandran class's cis-Pro is MolProbity's is_cislike_peptide (-90 < omega < 90), not the +-30 deg of the
    cis-peptide count: a Pro after a 60 deg (twisted) peptide is scored as cis-Pro, after 120 deg as trans-Pro."""
    rc = mg.rama_class(np.array(["PRO", "PRO", "PRO", "ALA"]), np.array(["ALA", "ALA", "ALA", "PRO"]),
                       np.array([60.0, -89.0, 120.0, 10.0]))
    assert list(rc) == ["cispro", "cispro", "transpro", "prepro"]


def test_entity_names_with_apostrophes(tmp_path):
    """Entity descriptions with an apostrophe inside quotes (CIF closes a quote only before white space): shlex read
    'Fab's heavy chain' as unbalanced and fell back to splitting on blanks, so the names came out cut and shifted."""
    cif = tmp_path / "m.cif"
    cif.write_text("""data_x
loop_
_entity.id
_entity.type
_entity.pdbx_description
1 polymer 'Fab's heavy chain'
2 polymer "DNA (5'-D(*AP*TP)-3')"
3 non-polymer O5'
#
loop_
_struct_asym.id
_struct_asym.entity_id
H 1
D 2
L 3
#
""", encoding="utf-8")
    assert mv.entity_names(str(cif)) == {"H": "Fab's heavy chain", "D": "DNA (5'-D(*AP*TP)-3')", "L": "O5'"}


def test_gzipped_entity_names_limit_counts_bytes(tmp_path, monkeypatch):
    import gzip
    text = "data_x\n_entity.id 1\n_entity.pdbx_description 'ββββ'\n_struct_asym.id A\n_struct_asym.entity_id 1\n"
    path = tmp_path / "entity.cif.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:     # (Windows text mode would write \r\n)
        f.write(text)
    monkeypatch.setattr(mv, "MODEL_GZ_MAX", len(text))
    assert mv.entity_names(path) == {}
    monkeypatch.setattr(mv, "MODEL_GZ_MAX", len(text.encode("utf-8")))
    assert mv.entity_names(path) == {"A": "ββββ"}

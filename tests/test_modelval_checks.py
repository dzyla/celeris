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
    np.testing.assert_allclose(expected["rotamer"], [0.076573, 0.024284, 0.073813], atol=1e-5)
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


def test_map_model_cc_in_chunks_sized_from_free_memory(monkeypatch):
    """map_model_cc's voxels near the atoms are found in chunks sized from the free memory (engine.gpu_free; the host's
    on the CPU): with a budget of a few atoms per chunk - a chain far larger than a chunk, made in pieces - every CC,
    per residue and per chain, is the one of the unchunked run (a fine map's chain asked for one allocation of 21 GiB)."""
    import torch
    from celeris import engine
    from celeris.modelfit import lowpass
    dev = torch.device("cpu")
    m = _frag()
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    apix, res = 0.9, 3.0
    n = int((np.ptp(m.xyz, axis=0).max() + 24.0) / apix) // 2 * 2
    o = m.xyz.mean(0) - (n // 2) * apix
    v = lowpass(mv.model_map(m, n, apix, o, dev=dev), apix, res)
    v = v + 0.3 * float(v.std()) * torch.randn(v.shape, generator=torch.Generator().manual_seed(1))
    mm = mv.cc_model_map(mv.model_map(m, n, apix, o, dev=dev), apix, res)
    xyz = torch.as_tensor((m.xyz - o) / apix, dtype=torch.float32, device=dev)
    rr = mg.residues(m)
    nres = len(rr["start"])
    chain = (rr["atom_res"] >= nres // 2).astype(np.int64)          # (two chains of the one fragment)
    b_mean = float(np.mean(m.b))
    rv = mv.atom_radius(res, b_mean) / apix
    L = 2 * int(np.ceil(rv)) + 1

    def cc():
        return mv.map_model_cc(v, mm, xyz, apix, res, b_mean, rr["atom_res"], chain, nres, 2, element=m.element)

    full = cc()
    near, (gc, vc) = mv._near_atoms(xyz, n, rv), mv._near_atoms(xyz, n, rv, torch.as_tensor(chain))
    assert len(list(mv._near_chunks(xyz, n, rv))) == 1                # (ample memory: one chunk, as before)
    seen = []
    cube = mv._near_cube
    monkeypatch.setattr(mv, "_near_cube", lambda p, o, *a: seen.append(len(p) * len(o) ** 3) or cube(p, o, *a))
    budget = 2 * mv.NEAR_PAIR_BYTES * 20 * L ** 3                   # (20 atoms per chunk: residues fit, chains do not)
    monkeypatch.setattr(engine, "gpu_free", lambda d: budget)
    monkeypatch.setattr(engine, "_host_available", lambda: float(budget))
    assert mv._near_pairs(dev) == 20 * L ** 3
    assert len(list(mv._near_chunks(xyz, n, rv))) == -(-len(m) // 20)
    seen.clear()
    small = cc()
    assert seen and max(seen) <= 20 * L ** 3                         # (every chunk, the molecular mask's too, in budget)
    sliced = list(mv._near_chunks(xyz, n, rv, torch.as_tensor(chain)))  # (a chain read back in slices of a chunk's size)
    assert len(sliced) > 2 and max(len(k) for k in sliced) <= 20 * L ** 3
    assert np.array_equal(mv._near_atoms(xyz, n, rv).numpy(), near.numpy())
    gc2, vc2 = mv._near_atoms(xyz, n, rv, torch.as_tensor(chain))
    assert np.array_equal(gc2.numpy(), gc.numpy()) and np.array_equal(vc2.numpy(), vc.numpy())
    assert set(small) == set(full)
    for k in full:
        if isinstance(full[k], np.ndarray):
            assert np.array_equal(np.isnan(small[k]), np.isnan(full[k])), k
            np.testing.assert_allclose(small[k], full[k], rtol=1e-12, atol=1e-12, err_msg=k)
        else:
            assert small[k] == full[k], k
    assert np.isfinite(full["residue_cc"]).sum() > nres // 2 and np.all(np.isfinite(full["chain_cc"]))


def test_unmasked_map_model_crossing_skips_a_low_resolution_dip():
    """Density the model lacks (here a blob 6 A wide away from it) pulls the first shells of the unmasked map-model FSC
    below 0.5, and the curve rises above it again until the resolution: the 0.5 crossing is the fall after that run, not
    the box size (EMD-10418 / 6T9N read 180.8 A against phenix.mtriage's 3.30 A). Curves that fall once are read by
    resolution_from_fsc's rule as before."""
    from celeris.maputil import resolution_from_fsc
    m = _frag()
    v, (h1, h2), o = _map(m)
    n = v.shape[0]
    z, y, x = np.meshgrid(*(np.arange(n),) * 3, indexing="ij")
    blob = np.exp(-((x - 12) ** 2 + (y - 12) ** 2 + (z - 80) ** 2) / (2 * 6.0 ** 2)).astype(np.float32)
    q = lambda *a: None  # noqa: E731
    plain = mv.validate(h1, m, 1.0, None, None, o, q=False, log=q)
    r = mv.validate(h1 + float(v.max()) * blob, m, 1.0, None, None, o, q=False, log=q)
    c = r["curves"]["map_model"]
    assert c[1] < 0.5 and (c[6:20] > 0.5).all()                     # the dip and the recovery
    assert resolution_from_fsc(c, float(n), 0.5) == float(n)          # the shell rule alone: the box size
    s = r["summary"]
    assert s["map_model_0.5_a"] < 3.0 and abs(s["map_model_0.5_a"] - plain["summary"]["map_model_0.5_a"]) < 0.15
    assert s["map_model_masked_0.5_a"] == plain["summary"]["map_model_masked_0.5_a"]
    # a curve that falls once: the rule as before; one that never reaches the threshold: the box size
    f = np.array([1.0, 0.9, 0.8, 0.6, 0.4, 0.45, 0.3, 0.1])
    assert mv.model_crossing(f, 80.0, 0.5) == resolution_from_fsc(f, 80.0, 0.5) == 80.0 / 3
    assert mv.model_crossing(np.array([1.0, 0.3, 0.2, 0.1]), 80.0, 0.5) == 80.0


def test_expected_map_model_curve_comes_from_the_corrected_half_map_fsc():
    """Halves sharing signal only to 6 A: the expected map-model curve sqrt(2 F / (1 + F)) falls to ~0 past 6 A. From
    the uncorrected FSC in the tight model mask it read 0.99 - 0.89 there (the mask's own correlation)."""
    m = _frag()
    v, _, o = _map(m)
    n = v.shape[0]
    f = np.fft.fftfreq(n)
    k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + np.fft.rfftfreq(n)[None, None, :] ** 2)
    lp = np.fft.irfftn(np.fft.rfftn(v) * (k < 1 / 6.0), s=v.shape, axes=(0, 1, 2)).astype(np.float32)
    rng = np.random.default_rng(3)
    a, b = (lp + 0.5 * lp.std() * rng.standard_normal(v.shape).astype(np.float32) for _ in range(2))
    c = mv.validate(0.5 * (a + b), m, 1.0, a, b, o, q=False, log=lambda *x: None)["curves"]
    edge = n // 6
    assert c["half_maps_masked"][edge + 3:edge + 12].min() > 0.5      # the mask's correlation in the raw curve
    assert c["expected_map_model"][edge + 3:n // 2].mean() < 0.2
    assert c["expected_map_model"][2:edge - 2].min() > 0.9


def test_a_file_of_several_models_says_that_only_the_first_is_used(tmp_path):
    """A deposited entry of several models (an ensemble) is read as its first model: the reader counts the others, and
    the job that takes the file says so - a validation of one tenth of the entry must not read as one of the entry."""
    from types import SimpleNamespace
    from celeris.modelmorph import write_models_pdb
    m = _frag()
    others = [m.xyz + 0.5 * k for k in range(1, 3)]
    mv.write_states(str(tmp_path / "three.cif"), m, [m.xyz] + others)
    from dataclasses import replace
    write_models_pdb(str(tmp_path / "three.pdb"), [replace(m, xyz=x) for x in [m.xyz] + others])
    mv.write_cif(str(tmp_path / "one.cif"), m)
    mv.write_pdb(str(tmp_path / "one.pdb"), m)
    for name, k in (("three.cif", 3), ("three.pdb", 3), ("one.cif", 1), ("one.pdb", 1)):
        r = mv.read_model(str(tmp_path / name))
        assert len(r) == len(m) and r.n_models == k, name
        assert (mv.models_note(r, name) is None) == (k == 1)
    said = []
    p, r = mv.resolve_model(str(tmp_path), SimpleNamespace(model=str(tmp_path / "three.cif")), log=said.append)
    assert len(r) == len(m) and any("3 models" in x and "first" in x for x in said), said


def test_cbeta_deviation_is_lovells_as_molprobity_measures_it():
    """The C-beta deviation is built as Lovell et al. 2003 build it (the mean of the positions set from C and from N by
    the class's ideal angles and dihedrals): the fragment's values are those phenix.cbetadev 1.21.2 prints (three
    decimals), every class among them (Ala, Pro, Val / Thr / Ile, the rest). The construction from the two angles
    alone read them with a correlation of 0.4 - 0.6 and missed deviations made by a distorted N-CA-C angle."""
    phenix = {"61": 0.018, "62": 0.021, "63": 0.012, "64": 0.066, "65": 0.025, "67": 0.012, "68": 0.007, "69": 0.041,
              "70": 0.046, "71": 0.007, "72": 0.026, "78": 0.027, "79": 0.032, "88": 0.016, "93": 0.042, "96": 0.008,
              "97": 0.020, "101": 0.053, "102": 0.022, "103": 0.029, "105": 0.017}
    m = _frag()
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    rr = mg.residues(m)
    sc = mg.side_chains(m, rr)
    got = {str(n): float(v) for n, v in zip(rr["num"], sc["cbeta"]) if np.isfinite(v)}
    assert set(phenix) <= set(got)
    worst = max(abs(got[k] - v) for k, v in phenix.items())
    assert worst < 0.0011, {k: (round(got[k], 4), v) for k, v in phenix.items() if abs(got[k] - v) >= 0.0011}
    # a widened N-CA-C angle with CB kept at its angles to N and C: off the ideal position, as MolProbity reads it
    a = mg._atoms(m, rr)
    i = list(rr["num"].astype(str)).index("80")
    x = m.xyz.copy()
    n, ca, c = (x[a[k][i]] for k in ("N", "CA", "C"))
    axis = np.cross(n - ca, c - ca)
    axis /= np.linalg.norm(axis)
    th = np.radians(12.0)
    v = c - ca
    x[a["C"][i]] = ca + v * np.cos(th) + np.cross(axis, v) * np.sin(th) + axis * (axis @ v) * (1 - np.cos(th))
    from dataclasses import replace
    s2 = mg.side_chains(replace(m, xyz=x), rr)
    assert s2["cbeta"][i] > got["80"] + 0.08


def _ala_pro(omega, c_n_ca):
    """ALA-PRO backbone from internal coordinates (Engh & Huber values) with the peptide's omega and C-N-CA given."""
    P = lambda a, b, c, d, ang, tor: mg._placed(np.array([a]), np.array([b]), np.array([c]), np.array([d]), np.array([ang]), np.array([tor]))[0]   # noqa: E731
    n1, ca1 = np.zeros(3), np.array([1.459, 0.0, 0.0])
    c1 = ca1 + 1.525 * np.array([-np.cos(np.radians(111.0)), np.sin(np.radians(111.0)), 0.0])
    n2 = P(n1, ca1, c1, 1.336, 117.2, 150.0)
    o1 = P(n1, ca1, c1, 1.229, 120.1, -30.0)
    ca2 = P(ca1, c1, n2, 1.468, c_n_ca, omega)
    c2 = P(c1, n2, ca2, 1.525, 112.1, -75.0)
    rows = [("N", "ALA", 1, "N", n1), ("CA", "ALA", 1, "C", ca1), ("C", "ALA", 1, "C", c1), ("O", "ALA", 1, "O", o1),
            ("N", "PRO", 2, "N", n2), ("CA", "PRO", 2, "C", ca2), ("C", "PRO", 2, "C", c2)]
    n = len(rows)
    return mv.Model(xyz=np.asarray([r[4] for r in rows], float), element=np.asarray([r[3] for r in rows]), b=np.full(n, 20.0),
                    occ=np.ones(n), name=np.asarray([r[0] for r in rows]), resname=np.asarray([r[1] for r in rows]),
                    chain=np.asarray(["A"] * n), resseq=np.asarray([str(r[2]) for r in rows]), het=np.asarray([False] * n))


def test_a_cis_proline_is_no_angle_outlier():
    """C-N-CA of a proline after a cis peptide is 127.0 +- 2.4 deg (Engh & Huber's cis-proline value; 39 cis-prolines
    of X-ray entries at <= 1.6 A: mean 127.4, sd 1.7), not the trans proline's 119.3 +- 1.5, which called 35 of
    those 39 angle outliers (5 sigma) - and every cis-proline of a well-built model with them."""
    def z_of(omega, angle):
        m = _ala_pro(omega, angle)
        r = mg.residues(m)
        bb = mg.backbone(m, r)
        assert abs(((bb["omega"][0] - omega + 180) % 360) - 180) < 0.1
        g = mg.bond_geometry(m, r, bb)
        return g["angle_outliers"], float(g["angle_wz"][0]), str(g["angle_ww"][0])
    out, z, what = z_of(0.0, 127.0)                    # an ideal cis-proline
    assert out == 0 and z < 0.5, (out, z, what)
    out, z, what = z_of(180.0, 119.3)                  # an ideal trans-proline
    assert out == 0 and z < 0.5, (out, z, what)
    out, z, what = z_of(180.0, 127.0)                  # the cis angle on a trans peptide: (127 - 119.3) / 1.5
    assert out == 1 and what == "angle C-N-CA" and abs(z - 5.13) < 0.05
    out, z, what = z_of(0.0, 117.0)                    # (127 - 117) / 2.4
    assert out == 1 and what == "angle C-N-CA" and abs(z - 4.17) < 0.05


def test_residue_inclusion_counts_heavy_atoms_as_the_summary_does():
    """A residue's atom inclusion is the share of its heavy atoms inside the contour - the summary's atom_inclusion and
    the wwPDB report's residue_inclusion leave hydrogens out (8DS6 in EMD-27684, a model with 5,107 H: 669 of 669
    residues equal the report's value so, 13 % with the hydrogens counted, mean difference 0.12; 7A4M in EMD-11638:
    174 of 174, 5 % before). The same model with and without its hydrogens reads the same per residue and per chain."""
    q = lambda *a: None
    heavy = _frag()
    m, nh = _with_hbond_hydrogens(heavy)
    assert nh > 10
    first = {k: i for i, k in reversed(list(enumerate(heavy.residues())))}
    m = mv.subset(m, np.argsort([first[k] for k in m.residues()], kind="stable"))   # each H in its residue
    is_h = m.element.astype(str) == "H"
    v, _, o = _map(heavy)
    at = mv.sample_at(mv._on(v, "cpu"), mv._on((m.xyz - o[None]), "cpu"))
    lev = float(np.percentile(at[~is_h], 40))
    assert (at[is_h] < lev).sum() > 5                            # hydrogens under the contour
    a = mv.report(v, m, 1.0, o, res_a=3.0, contour=lev, log=q, geometry=False, q=False)
    b = mv.report(v, heavy, 1.0, o, res_a=3.0, contour=lev, log=q, geometry=False, q=False)
    assert a["summary"]["atom_inclusion"] == b["summary"]["atom_inclusion"]
    ia, ib = np.array(a["residues"]["inclusion"], float), np.array(b["residues"]["inclusion"], float)
    assert a["residues"]["key"] == b["residues"]["key"]
    assert 0.2 < ib.mean() < 0.9 and ib.std() > 0.05             # a contour that tells residues apart
    assert np.allclose(ia, ib), float(np.abs(ia - ib).max())
    assert [c["inclusion"] for c in a["chains"]] == [c["inclusion"] for c in b["chains"]]


def test_a_chains_cc_leaves_its_waters_out():
    """A chain's CC is taken at its residues' atoms; waters that carry its chain id are not part of the region, as its
    residue count, Q and inclusion leave them out and as phenix.map_model_cc lists them (a chain of their own: 6CVM in
    EMD-7770, protein chain A 0.8897 in Phenix 1.21.2, 0.889 here; with its 1,047 waters in the region 0.872).
    Waters modelled in empty solvent, 9 A and more from the protein: the chain's CC stays the protein's."""
    q = lambda *a: None
    m = _frag()
    v, _, o = _map(m)
    rng = np.random.default_rng(3)
    c = m.xyz.mean(0)
    rows = []
    while len(rows) < 40:
        p = c + rng.uniform(-40, 40, 3)
        if np.linalg.norm(m.xyz - p[None], axis=1).min() > 9.0 and (np.abs(p - c) < 44).all():
            w = mv.subset(m, [0])
            w.xyz = p[None].astype(m.xyz.dtype)
            w.name, w.element, w.resname = np.array(["O"]), np.array(["O"]), np.array(["HOH"])
            w.resseq, w.het = np.array([str(900 + len(rows))]), np.array([True])
            rows.append(w)
    wet = _cat([m] + rows)
    dry = mv.report(v, m, 1.0, o, res_a=3.0, log=q, geometry=False, q=False)["chains"]
    got = mv.report(v, wet, 1.0, o, res_a=3.0, log=q, geometry=False, q=False)["chains"]
    assert [x["chain"] for x in got] == [x["chain"] for x in dry] and [x["residues"] for x in got] == [x["residues"] for x in dry]
    assert all(abs(a["cc"] - b["cc"]) < 0.01 for a, b in zip(got, dry)), [(a["cc"], b["cc"]) for a, b in zip(got, dry)]

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's colour schemes computed on the server (molcolor.py) and the scene keys that use them (viewspec.py):
hydrophobicity values from the Kyte-Doolittle scale, the Coulombic potential of a two-charge system against Coulomb's
law with the distance-dependent dielectric, formal charges of a peptide, the alignment readers (FASTA, A3M,
Stockholm), sequence weights and per-column conservation on toy alignments, the chain-to-alignment mapping, the
molecular surface options (solvent excluded surface of one atom, per-chain union) and the new scene keys' checks.
CPU only. Also these cases: points on a sphere's surface, capped and cut termini, alignment formats read in
full, unknown residues, size limits, uploads that never replace a file, the scene version."""
import hashlib
import math
import os

import numpy as np
import pytest

from celeris import molcolor as mc
from celeris import viewspec


def test_kyte_doolittle_scale():
    # Kyte & Doolittle 1982, Table 2: every amino acid, Ile the most and Arg the least hydrophobic
    assert len(mc.KYTE_DOOLITTLE) == 20
    assert mc.KYTE_DOOLITTLE["ILE"] == 4.5 and mc.KYTE_DOOLITTLE["ARG"] == -4.5
    assert mc.KYTE_DOOLITTLE["GLY"] == -0.4 and mc.KYTE_DOOLITTLE["TRP"] == -0.9 and mc.KYTE_DOOLITTLE["ALA"] == 1.8
    assert mc.HYDRO_RANGE == (-4.5, 4.5)
    from celeris import studio
    assert studio.KYTE_DOOLITTLE is mc.KYTE_DOOLITTLE          # (the trace's per-residue values come from the same table)


def test_coulombic_two_charges():
    # +1 at the origin, -1 at x = 6 A; the potential at points on the axis and off it, against the closed form
    X = np.array([[0.0, 0, 0], [6.0, 0, 0]])
    q = np.array([1.0, -1.0])
    P = np.array([[3.0, 0, 0], [0, 4.0, 0], [-2.0, 0, 0], [6.0, 3.0, 4.0]])
    got = mc.coulombic(P, X, q)
    kT = 0.0019872043 * 298.15
    for p, g in zip(P, got):
        r1, r2 = np.linalg.norm(p - X[0]), np.linalg.norm(p - X[1])
        want = 332.0636 * (1 / (4 * r1 * r1) - 1 / (4 * r2 * r2)) / kT       # eps = 4 r: q / (4 r^2), kcal/(mol e) -> kT/e
        assert abs(g - want) < 1e-9 * max(1, abs(want))
    assert abs(got[0]) < 1e-12                                   # the midpoint of + and -: zero
    assert got[2] > 0 and got[3] < 0                             # nearer the + / the - charge
    assert abs(kT - 0.5925) < 1e-3
    # no charges: zero everywhere; uncharged atoms are left out
    assert not mc.coulombic(P, X, np.zeros(2)).any()


def test_formal_charges_of_a_peptide():
    # a three-residue chain Asp - Lys - Arg and a magnesium ion: termini +1 / -1 (OXT present: shared with O)
    res = ["ASP"] * 6 + ["LYS"] * 5 + ["ARG"] * 8 + ["MG"]
    name = ["N", "CA", "C", "O", "OD1", "OD2", "N", "CA", "C", "O", "NZ", "N", "CA", "C", "O", "NH1", "NH2", "NE", "OXT", "MG"]
    chain = ["A"] * 19 + ["B"]
    seq = ["1"] * 6 + ["2"] * 5 + ["3"] * 8 + ["101"]
    q = mc.formal_charges(res, name, chain, seq)
    by = dict(zip([f"{r}{s}:{n}" for r, s, n in zip(res, seq, name)], q))
    assert by["ASP1:N"] == 1.0 and by["ASP1:OD1"] == -0.5 and by["ASP1:OD2"] == -0.5
    assert by["LYS2:NZ"] == 1.0 and by["ARG3:NH1"] == 0.5 and by["ARG3:NH2"] == 0.5 and by["ARG3:NE"] == 0
    assert by["ARG3:O"] == -0.5 and by["ARG3:OXT"] == -0.5 and by["MG101:MG"] == 2.0
    assert abs(q.sum() - (1 - 1 + 1 + 1 - 1 + 2)) < 1e-12
    assert mc.formal_charges(["HIS", "HIS"], ["ND1", "NE2"], ["A", "A"], ["5", "5"], his=0.5)[0] == 0.25 + 0  # (no terminus: N absent)


FASTA = ">ref\nACDE-F\n>s1\nACDEGF\n>s2\nACKE-W\n"


def test_alignment_formats_agree():
    fmt, rows = mc.parse_alignment(FASTA)
    assert fmt == "fasta" and [r[1] for r in rows] == ["ACDE-F", "ACDEGF", "ACKE-W"]
    a3m = ">ref\nACDEF\n>s1\nACDEgF\n>s2\nACK-W\n"             # lower case: an insertion against the first row
    fmt2, rows2 = mc.parse_alignment(a3m)
    assert fmt2 == "a3m" and [r[1] for r in rows2] == ["ACDEF", "ACDEF", "ACK-W"]
    sto = "# STOCKHOLM 1.0\n#=GF ID toy\nref ACDE-F\ns1  ACDEGF\n#=GC SS_cons ......\ns2  ACKE.W\n//\n"
    fmt3, rows3 = mc.parse_alignment(sto)
    assert fmt3 == "stockholm" and rows3 == rows
    for bad, why in (("ACDE", "not an alignment"), (">a\nACD\n>b\nAC\n", "different lengths"), (">a\nAC1\n", "not residues")):
        with pytest.raises(ValueError, match=why):
            mc.parse_alignment(bad)


def test_conservation_of_toy_columns():
    aa = "ACDEFGHIKLMNPQRSTVWY"
    rows = [(f"s{k}", "A" + aa[k]) for k in range(20)]
    w = mc.henikoff_weights(rows)
    assert abs(w.sum() - 1) < 1e-12 and np.allclose(w, 0.05)
    c = mc.column_conservation(rows)
    assert abs(c[0] - 1.0) < 1e-12                               # one residue type: fully conserved
    assert abs(c[1]) < 1e-9                                     # all 20 equally (equal weights): entropy ln 20, none
    gappy = mc.column_conservation([(f"s{k}", "A" + ("-" if k < 12 else "K")) for k in range(20)])
    assert math.isnan(gappy[1]) and gappy[0] == 1.0              # 12 of 20 gaps: more than half the weight, no value
    # weights: a sequence repeated counts less than a unique one
    w2 = mc.henikoff_weights([("a", "AAAA"), ("b", "AAAA"), ("c", "CCCC")])
    assert abs(w2[0] - w2[1]) < 1e-12 and w2[2] > w2[0]
    # nucleic acids: K = 4
    assert mc.is_nucleic([("a", "ACGU"), ("b", "ACGA")])
    cn = mc.column_conservation([("a", "AC"), ("b", "AG"), ("c", "AU"), ("d", "AA")])
    assert abs(cn[1]) < 1e-9 and abs(cn[0] - 1) < 1e-12


def test_chain_mapped_to_the_alignment():
    rows = [("ref", "MKT-AYIAKQR"), ("a", "MKTWAYIAKHR"), ("b", "MRT-AFIAKQR")]
    pos = mc.global_align("MKTAYIAKQR", "XXMKTAYAKQRYY")
    assert list(pos) == [2, 3, 4, 5, 6, -1, 7, 8, 9, 10]         # the I has no partner; the ends are free
    vals, ident, n = mc.residue_conservation("GSMKTAYIAKQR", rows)  # (a tag before the reference's start)
    assert n == 10 and ident == 1.0 and np.isnan(vals[:2]).all()
    cons = mc.column_conservation(rows)
    assert vals[2] == cons[0] and vals[3] == cons[1] and vals[5] == cons[4]   # the gap column 3 is skipped


def test_molecular_surface_options(tmp_path):
    from celeris import studio
    # one carbon (radius 1.7): its solvent excluded surface is its van der Waals sphere, whatever the probe
    X, R = np.zeros((1, 3)), np.array([1.7])
    n, sp, origin = studio._grid(X.min(0) - 8, X.max(0) + 8, 0.25, 224, 0.25)
    f = studio._surface_field(X, R, origin, (n, n, n), sp, {"kind": "ses", "probe": 1.4, "per_chain": False})
    ax = origin[0] + sp * np.arange(n)
    line = f[n // 2, n // 2, :]                                  # along x through the atom (y = z = 0 at n // 2)
    inside = ax[line >= studio.SURFACE_LEVEL]
    assert abs(inside.max() - 1.7) <= sp and abs(inside.min() + 1.7) <= sp
    # two chains: the per-chain surface is the union of each chain's own (where they overlap, each chain's)
    X2 = np.array([[0.0, 0, 0], [2.0, 0, 0]])
    G = np.array(["0|A", "0|B"])
    o = {"kind": "gaussian", "probe": 1.4, "per_chain": True}
    vol, sp2, org = studio._surface_groups(X2, np.array([1.7, 1.7]), G, X2.min(0) - 6, X2.max(0) + 6, 0.5, o)
    one, _, _ = studio._surface_groups(X2[:1], np.array([1.7]), G[:1], X2.min(0) - 6, X2.max(0) + 6, 0.5, o)
    joint, _, _ = studio._surface_groups(X2, np.array([1.7, 1.7]), G, X2.min(0) - 6, X2.max(0) + 6, 0.5, dict(o, per_chain=False))
    assert (vol >= one - 1e-6).all() and (joint >= vol - 1e-6).all() and (joint > vol + 1e-3).any()


def test_scene_keys_checked():
    sp = viewspec.normalize({"objects": [{"model": {"pdb": "1ABC"}, "color_by": "coulombic", "color_range": [-5, 5]},
                                         {"model": {"pdb": "2ABC"}, "color_by": "conservation", "alignment": "kinases"}],
                             "molecular_surface": {"kind": "ses", "probe": 1.2, "per_chain": True}, "legend": "top-left",
                             "reps": [{"select": "*:100-120", "style": "keep", "color": "#ff0000"}],
                             "graphics": {"rtFill": 2, "rtRim": 0.5, "azimuth": -120}})
    assert sp["objects"][0]["color_range"] == [-5.0, 5.0] and sp["objects"][1]["alignment"] == "kinases"
    assert sp["molecular_surface"] == {"kind": "ses", "probe": 1.2, "per_chain": True} and sp["legend"] == "top-left"
    assert viewspec.normalize(sp) == sp                          # (a saved scene reopens exactly)
    from celeris import studio
    assert viewspec.normalize(studio.compact(sp)) == sp
    # an old scene: the new keys at their defaults (nothing changes how it looks)
    old = viewspec.normalize({"objects": [{"model": {"pdb": "1ABC"}}]})
    assert old["molecular_surface"] is None and old["legend"] is False and old["color_ramps"] == "legacy"
    assert "color_range" not in old["objects"][0]
    assert viewspec.normalize({"objects": [{"model": {"pdb": "1ABC"}}], "molecular_surface": {"kind": "gaussian"}})["molecular_surface"] is None
    for bad, why in (({"molecular_surface": {"probe": 5}}, "probe"), ({"molecular_surface": {"kind": "vdw"}}, "kind"),
                     ({"legend": "middle"}, "legend"), ({"graphics": {"rtFill": 9}}, "rtFill")):
        with pytest.raises(ValueError, match=why):
            viewspec.normalize(dict({"objects": [{"model": {"pdb": "1ABC"}}]}, **bad))
    for obj, why in (({"color_by": "conservation"}, "needs an alignment"), ({"color_range": [1, 1]}, "equal"),
                     ({"alignment": "../x"}, "alignment"), ({"color_by": "charge"}, "color_by")):
        with pytest.raises(ValueError, match=why):
            viewspec.normalize({"objects": [dict({"model": {"pdb": "1ABC"}}, **obj)]})


# ---------------------------------------------------------------------------------------------- fixes
@pytest.mark.parametrize("spacing", [2.0, 1.0, 0.5])
def test_surface_points_lie_outside_a_sphere(spacing):
    """One atom's Gaussian surface (the Studio's sharpness, radius 1.7 A): every point where the potential is taken is
    1.4 A outside the surface (3.1 A from the centre), never inside; a unit charge at the centre gives 14.58 kT/e
    there (332.0636 / (4 x 3.1^2) / kT). Before, a cell at a stationary point of the density was evaluated at the
    atom's centre (560 kT/e)."""
    from celeris.interfacejob import SURFACE_K
    R, half = 1.7, 8.0
    n = int(round(2 * half / spacing)) + 1
    origin = np.full(3, -half)
    ax = origin[0] + spacing * np.arange(n)
    zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij")
    vol = np.exp(-SURFACE_K * ((xx ** 2 + yy ** 2 + zz ** 2) / R ** 2 - 1)).astype(np.float32)
    keep, pts = mc.surface_points(vol, 1.0, spacing, origin, cells=128)
    assert keep.sum() == len(pts) > 6
    r = np.linalg.norm(pts, axis=1)
    tol = 0.12 if spacing <= 0.5 else 0.25 if spacing <= 1 else 0.45
    assert r.min() > 3.1 - tol and r.max() < 3.1 + tol, (spacing, r.min(), r.max())
    phi = mc.coulombic(pts, [[0.0, 0, 0]], [1.0])
    want = 332.0636 / (4 * 3.1 ** 2) / mc.KT_KCAL
    assert abs(want - 14.58) < 0.01
    assert phi.max() < 1.4 * want and abs(np.median(phi) / want - 1) < 0.15, (spacing, phi.min(), phi.max())


def _line(res, names, seq, step=1.33):
    """atoms 1.33 A apart along x"""
    xyz = np.zeros((len(res), 3))
    xyz[:, 0] = step * np.arange(len(res))
    return res, names, ["A"] * len(res), seq, xyz


def test_capped_and_cut_termini_are_not_charged():
    # ACE - ALA - NME: both ends capped, no charge anywhere (with coordinates, and by the caps' names alone)
    res, nm, ch, seq, xyz = _line(["ACE", "ACE", "ALA", "ALA", "ALA", "ALA", "ALA", "NME", "NME"],
                                  ["CH3", "C", "N", "CA", "O", "OXT", "C", "N", "C"],
                                  ["0", "0", "1", "1", "1", "1", "1", "2", "2"])
    assert not mc.formal_charges(res, nm, ch, seq, xyz=xyz).any()
    assert not mc.formal_charges(res, nm, ch, seq).any()
    # the same caps far away (not bonded to the termini): the termini stay charged
    far = xyz.copy()
    far[[0, 1, 7, 8]] += 100.0
    q = mc.formal_charges(res, nm, ch, seq, xyz=far)
    assert q[2] == 1.0 and q[4] == -0.5 and q[5] == -0.5
    # an N-terminus that starts later (residue 100: a model cut short) is neutral, unless it has its amine hydrogens
    assert not mc.formal_charges(["ALA"] * 4, ["N", "CA", "C", "O"], ["A"] * 4, ["100"] * 4).any()
    assert mc.formal_charges(["ALA"] * 5, ["N", "H1", "CA", "C", "O"], ["A"] * 5, ["100"] * 5)[0] == 1.0
    assert mc.formal_charges(["ALA"] * 4, ["N", "CA", "C", "O"], ["A"] * 4, ["-3"] * 4)[0] == 1.0   # (a tag numbered before 1)
    # a cap the table does not name, bonded to the N (C - N 1.33 A): not charged either
    res2, nm2, ch2, seq2, xyz2 = _line(["XCP", "XCP", "ALA", "ALA", "ALA", "ALA"], ["CA", "C", "N", "CA", "C", "O"],
                                       ["0", "0", "1", "1", "1", "1"])
    assert not mc.formal_charges(res2, nm2, ch2, seq2, xyz=xyz2).any()
    # a free N-terminus +1; a C-terminus without OXT (a model cut short) none; with OXT -1
    assert mc.formal_charges(["GLY"] * 4, ["N", "CA", "C", "O"], ["A"] * 4, ["1"] * 4).tolist() == [1.0, 0, 0, 0]
    assert mc.formal_charges(["GLY"] * 5, ["N", "CA", "C", "O", "OXT"], ["A"] * 5, ["1"] * 5).tolist() == \
        [1.0, 0, 0, -0.5, -0.5]
    # iron: FE is Fe3+, FE2 Fe2+ (the PDB's names); other ligands none
    q = mc.formal_charges(["FE", "FE2", "ATP", "ATP"], ["FE", "FE", "PG", "O1G"], ["B"] * 4, ["1", "2", "3", "3"])
    assert q.tolist() == [3.0, 2.0, 0.0, 0.0]


def test_alignment_format_scans_every_row():
    # an A3M whose first insertion is in row 250: read as A3M (the lengths differ), every row checked
    rows = [">ref\nACDEF"] + [f">s{k}\nACDEF" for k in range(248)] + [">late\nACdDEF"]
    fmt, got = mc.parse_alignment("\n".join(rows) + "\n")
    assert fmt == "a3m" and len(got) == 250 and all(s == "ACDEF" for _, s in got)
    # aligned FASTA with lower-case residues (equal lengths): residues, not insertions
    fmt, got = mc.parse_alignment(">a\nACdEF\n>b\nACDEF\n")
    assert fmt == "fasta" and got[0][1] == "ACDEF"
    # the format by the file's extension: A3M insertions dropped even where the lengths happen to agree
    assert mc.format_of("x.a3m") == "a3m" and mc.format_of("x.fasta") == "fasta" and mc.format_of("x.sto") == "stockholm"
    assert mc.format_of("x.txt") is None
    with pytest.raises(ValueError, match="different lengths"):
        mc.parse_alignment(">a\nACdEF\n>b\nACDEF\n", "a3m")
    with pytest.raises(ValueError, match="different lengths"):
        mc.parse_alignment(">a\nACDEF\n>b\nACDEFGH\n", "fasta")


def test_unknown_residues_are_not_conserved():
    c = mc.column_conservation([("a", "AXE"), ("b", "AXE")])
    assert c[0] == 1.0 and math.isnan(c[1]) and c[2] == 1.0     # X: unknown, counted as a gap
    n = mc.column_conservation([("a", "ACGN"), ("b", "ACGN")])
    assert mc.is_nucleic([("a", "ACGN")]) and math.isnan(n[3]) and n[0] == 1.0
    _, ident, k = mc.residue_conservation("AXXXE", [("r", "AXXXE")])
    assert k == 5 and abs(ident - 2 / 5) < 1e-9                  # an unknown letter is never an identity
    # the alphabet from the share of A C G T U N (>= 90 %): IUPAC codes do not make a nucleotide alignment a protein one
    nuc = [("a", "ACGNRYACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT")] * 2
    assert mc.is_nucleic(nuc) and not mc.is_nucleic([("p", "MKTAYIAKQR")])
    c = mc.column_conservation(nuc)
    assert all(math.isnan(c[j]) for j in (3, 4, 5)) and c[0] == 1.0       # (N, R, Y: unknown)
    # N never an identity when a nucleic chain is matched; U and T the same base
    _, ident, k = mc.residue_conservation("ACGNACGNACGN", [("r", "ACGNACGNACGN")])
    assert k == 12 and abs(ident - 9 / 12) < 1e-9
    _, ident, k = mc.residue_conservation("ACGUACGUACGU", [("r", "ACGTACGTACGT")])
    assert k == 12 and ident == 1.0


def test_alignment_sizes_are_bounded(monkeypatch):
    monkeypatch.setattr(mc, "MAX_DP", 1000)
    with pytest.raises(ValueError, match="alignment cells"):
        mc.global_align("A" * 50, "A" * 50)
    assert list(mc.global_align("A" * 20, "A" * 20)) == list(range(20))
    monkeypatch.setattr(mc, "MAX_CELLS", 100)
    with pytest.raises(ValueError, match="million residues"):
        mc.parse_alignment("".join(f">s{k}\n{'A' * 20}\n" for k in range(10)))
    monkeypatch.setattr(mc, "MAX_CELLS", 10 ** 9)
    monkeypatch.setattr(mc, "MAX_REFERENCE", 10)
    with pytest.raises(ValueError, match="first sequence"):
        mc.parse_alignment(">a\n" + "A" * 11 + "\n")
    assert mc._score_row("A", np.array([0, 1]), np.frombuffer(b"AR", np.uint8)).dtype == np.int32


def test_uploads_never_replace_another_file(tmp_path):
    from celeris import studio
    d = tmp_path / "uploads"
    d.mkdir()

    def put(data, k):
        tmp = d / f".up{k}.part"
        tmp.write_bytes(data)
        return studio.claim_upload(str(d), "model.pdb", str(tmp), hashlib.sha256(data).hexdigest())
    p1, r1 = put(b"first", 1)
    p2, r2 = put(b"first", 2)                                   # the same bytes: the same file
    p3, r3 = put(b"second", 3)                                  # other bytes: a name of their own
    p4, r4 = put(b"second", 4)
    assert (os.path.basename(p1), r1) == ("model.pdb", False) and (p2, r2) == (p1, True)
    assert (os.path.basename(p3), r3) == ("model_2.pdb", False) and (p4, r4) == (p3, True)
    assert open(p1, "rb").read() == b"first" and open(p3, "rb").read() == b"second"
    assert not [f for f in os.listdir(d) if f.endswith(".part")]


def test_scene_versions_migrate_once():
    """One version for every old spec (viewspec SPEC_VERSION, its list of versions): none / 1 - the soft / bright model,
    the old ramps and no colour key; 2 (the Render tab's scenes) - its preset's model, the old ramps, no key; 3 - the
    current ramps and the key; 4 - 8, 10 and 11 add settings that are off unless given (maps, lights, fog; a colourless depth
    fog's fade, test_studio_maps; volumetric media; placements; annotations; a model's move and attributes; specks), so a model
    alone migrates as 3; from 9 (NUC_SINCE)
    its nucleotides are slabs, so one saved before keeps 'classic' (test_nucleotides); from 12 (LAYERED_SINCE) an
    atom-style layer keeps the cartoon, so one saved before gets cartoon false (test_studio, test_studio_display); from 13
    (CARTOON_SINCE) the cartoon is the modern one, so one saved before keeps cartoon_style 'classic' (test_cartoon); from 14
    (SPECK_LIGHT_SINCE) glowing specks light the scene, so one saved before with specks gets rtSpeckLight 0 (test_studio_maps); 15
    adds a model's copies and the tube look, off unless given (test_studio_symmetry); 16 the clip planes (a slab of any
    version read as its two planes: test_studio_clip). normalize writes SPEC_VERSION with the
    migrated values in the spec, so a scene reopens the same (a second normalize changes nothing)."""
    from celeris import studio
    one = {"objects": [{"model": {"pdb": "1ABC"}}]}
    assert viewspec.SPEC_VERSION == 16          # (a new version: its migration here and in the list above)
    got = {v: viewspec.normalize(dict(one, **({"version": v} if v else {}))) for v in (None, *range(1, viewspec.SPEC_VERSION + 1))}
    for v, sp in got.items():
        assert sp["version"] == viewspec.SPEC_VERSION
        assert viewspec.normalize(sp) == sp and viewspec.normalize(studio.compact(sp)) == sp, v
    for v in range(4, viewspec.SPEC_VERSION + 1):                   # (nothing else to migrate for a model alone)
        want = dict(got[3], **({"nucleotide_style": None} if v >= viewspec.NUC_SINCE else {}),
                    **({"cartoon_style": None} if v >= viewspec.CARTOON_SINCE else {}))
        assert got[v] == want, v
    assert got[3]["nucleotide_style"] == "classic"
    assert (got[None]["material"], got[None]["look"], got[None]["color_ramps"], got[None]["legend"]) == ("soft", "bright", "legacy", False)
    assert got[1] == got[None]
    assert (got[2]["material"], got[2]["color_ramps"], got[2]["legend"]) == (None, "legacy", False)
    assert (got[3]["material"], got[3]["color_ramps"], got[3]["legend"]) == (None, "current", "bottom-right")
    # an old scene that names its own key or ramps keeps them
    assert viewspec.normalize(dict(one, legend="top-left"))["legend"] == "top-left"
    assert viewspec.normalize(dict(one, version=2, color_ramps="current"))["color_ramps"] == "current"
    for bad in (viewspec.SPEC_VERSION + 1, 0, "2", True, 1.5):
        with pytest.raises(ValueError, match="version"):
            viewspec.normalize(dict(one, version=bad))
    with pytest.raises(ValueError, match="color_ramps"):
        viewspec.normalize(dict(one, color_ramps="old"))
    # a scene saved with studio_version (the older key): read, never written
    s1 = viewspec.normalize(dict(one, studio_version=1))
    s2 = viewspec.normalize(dict(one, studio_version=2))
    assert "studio_version" not in s1 and "studio_version" not in s2
    assert (s1["material"], s1["color_ramps"], s1["legend"]) == ("soft", "legacy", False)
    assert (s2["material"], s2["color_ramps"], s2["legend"]) == ("soft", "current", "bottom-right")
    assert viewspec.normalize(dict(one, studio_version=2, legend="top-left"))["legend"] == "top-left"
    for sp in (s1, s2):
        assert viewspec.normalize(studio.compact(sp)) == sp
    with pytest.raises(ValueError, match="studio_version"):
        viewspec.normalize(dict(one, studio_version=3))


def test_review3_alphabet_stockholm_and_far_coordinates():
    # a short alignment of nucleotides and IUPAC codes: protein by its letters alone, nucleic for a nucleic chain
    rows = [("a", "ACGNRY"), ("b", "ACGNRY")]
    assert not mc.alphabet_of(rows) and mc.alphabet_of(rows, chain_nucleic=True)
    assert not mc.alphabet_of([("p", "MKTAYI")], chain_nucleic=True)       # (letters no nucleotide has: protein)
    c = mc.column_conservation(rows, nucleic=True)
    assert c[0] == 1.0 and all(math.isnan(c[j]) for j in (3, 4, 5))
    # a Stockholm file of two records: refused, not joined; text after one record's end likewise
    two = "# STOCKHOLM 1.0\na AC\nb AG\n//\n# STOCKHOLM 1.0\na GT\nb GT\n//\n"
    with pytest.raises(ValueError, match="more than one alignment"):
        mc.parse_alignment(two)
    fmt, got = mc.parse_alignment("# STOCKHOLM 1.0\na AC\nb AG\na GT\nb GT\n//\n\n")
    assert got == [("a", "ACGT"), ("b", "AGGT")]                # (interleaved blocks of one record: joined)
    # far from the origin (1e7 A): the same potential as at the origin
    X = np.array([[0.0, 0, 0], [6.0, 0, 0]])
    P = np.array([[3.0, 2, 0], [-2.0, 1, 1], [9.0, 0, 0]])
    near = mc.coulombic(P, X, [1.0, -1.0])
    far = mc.coulombic(P + 1e7, X + 1e7, [1.0, -1.0])
    assert np.allclose(near, far, atol=1e-6)
    # fill_nearest: the shell's values, every other cell its nearest shell cell's
    shell = np.zeros((4, 4, 4), bool)
    shell[0, 0, 0] = shell[3, 3, 3] = True
    g = mc.fill_nearest(shell, np.array([1.0, 2.0]))
    assert g[0, 0, 1] == 1.0 and g[3, 3, 2] == 2.0

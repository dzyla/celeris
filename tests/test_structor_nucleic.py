# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's nucleic-acid step (celeris/structor_nucleic.py) on a synthetic strand: P peaks, strand direction, base
size, the register against a sequence, protein residues on the nucleic acid removed. CPU, a few seconds."""
import numpy as np
import pytest
import torch

from celeris import structor_nucleic as sna

N = 96          # grid (1 A voxels)


def _strand(bases, kind="rna"):
    """Nucleotides of the library's largest conformer cluster on P positions along a helix (radius 8.7 A, rise 2.8 A,
    twist 32.7 deg about z through the box centre), spin 0: names, residue index, xyz; the P positions (incl. the
    last residue's next P)."""
    lib = sna.load_library()
    L = lib[kind]
    c = N / 2
    n = len(bases) + 1
    t = np.radians(32.7) * np.arange(n)
    P = np.stack([c + 8.7 * np.cos(t), c + 8.7 * np.sin(t), c - 1.4 * n + 2.8 * np.arange(n)], 1)
    names, res, xyz = [], [], []
    for i, b in enumerate(bases):
        bi = sna.BASES[kind].index(b)
        tt = int(np.flatnonzero(L["base"] == bi)[0])           # the most populated cluster's conformer of that base
        nm, X = sna._atoms(lib, kind, tt, P[i], P[i + 1], 0)
        names += nm
        res += [i] * len(nm)
        xyz.append(X)
    return names, np.array(res), np.concatenate(xyz), P


def _density(xyz, sigma=1.0):
    g = np.arange(N, dtype=np.float32)
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    v = np.zeros((N, N, N), np.float32)
    for p in xyz:
        lo = np.maximum(np.floor(p - 4).astype(int), 0)
        hi = np.minimum(np.ceil(p + 4).astype(int) + 1, N)
        sl = (slice(lo[2], hi[2]), slice(lo[1], hi[1]), slice(lo[0], hi[0]))
        v[sl] += np.exp(-((x[sl] - p[0]) ** 2 + (y[sl] - p[1]) ** 2 + (z[sl] - p[2]) ** 2) / (2 * sigma ** 2))
    return v / np.percentile(v, 99.99)


def _heat(P):
    d = _density(P, 0.8)
    return 0.95 * d / d.max()


def test_strand_built_in_direction_with_bases():
    bases = ["A", "G", "C", "U", "A", "A", "C", "G", "U", "C"]
    names, res, xyz, P = _strand(bases)
    v = _density(xyz)
    out = sna.build_na(v, (1.0, 1.0, 1.0), _heat(P[:-1]), "cpu")
    assert out["stats"]["strands"] == 1
    ch = out["strands"][0]
    # 5' -> 3' as built: the strand's P in the order of the deposited ones
    got = out["p"][ch]
    d = np.linalg.norm(got[:, None] - P[None, :-1], axis=2).argmin(1)
    assert list(d) == list(range(len(bases)))
    assert out["kinds"][0] == "rna"
    rows = out["rows"]
    assert len(rows) >= len(bases) - 1
    pur = np.array([r["residue"] in ("A", "G") for r in rows[:len(bases) - 1]])
    want = np.array([b in ("A", "G") for b in bases[:len(bases) - 1]])
    assert (pur == want).mean() >= 0.8
    # built atoms on the true ones: P exactly, the rest within 1 A on most
    m = out["model"]
    pm = m.xyz[np.asarray(m.name) == "P"]
    assert np.linalg.norm(pm[:len(bases) - 1] - P[:len(bases) - 1], axis=1).max() < 0.8


def test_register_places_strand_in_sequence():
    """28 nucleotides: the density tells purine from pyrimidine (C / U have the same atoms), about 0.3 nats a
    nucleotide, so a strand this long is placed in a short sequence; a 12-nucleotide one is not."""
    bases = list(np.random.default_rng(2).choice(list("AGCU"), 28))
    names, res, xyz, P = _strand(bases)
    v = _density(xyz)
    seq = "UUUUCCCC" + "".join(bases) + "AAAAGGGG"
    out = sna.build_na(v, (1.0, 1.0, 1.0), _heat(P[:-1]), "cpu", seqs={"rna1": ("rna", seq)})
    placed = [r for r in out["rows"] if r["named_by"] == "sequence"]
    assert placed, out["regs"]
    assert all(r["number"] == 9 + i for i, r in enumerate(placed))
    assert [r["residue"] for r in placed] == bases[:len(placed)]
    # a sequence it is not in: left as base guesses
    other = "".join(np.random.default_rng(7).choice(list("AGCU"), 60))
    out = sna.build_na(v, (1.0, 1.0, 1.0), _heat(P[:-1]), "cpu", seqs={"rna1": ("rna", other)})
    assert not [r for r in out["rows"] if r["named_by"] == "sequence"], out["regs"]


def test_steps_and_assembly():
    pos = np.array([[0, 0, 0], [6, 0, 0], [12, 0, 0], [30, 0, 0]], float)
    st = sna.candidate_steps(pos)
    assert {tuple(x) for x in st} == {(0, 1), (1, 0), (1, 2), (2, 1)}
    score = {(0, 1): 5.0, (1, 0): 4.0, (1, 2): 4.5, (2, 1): 3.0}     # 0->1 and 1->2 win
    w = np.array([score[tuple(x)] for x in st])
    succ, pred, used = sna.assemble(len(pos), st, w)
    assert list(succ[:3]) == [1, 2, -1] and pred[0] == -1
    assert sna.strands(succ, pred) == [[0, 1, 2]]


def test_protein_on_na_removed():
    from celeris import modelval as mv
    na = mv.Model(xyz=np.array([[0.0, 0, 0]]), element=np.array(["P"]), b=np.zeros(1), occ=np.ones(1),
                  name=np.array(["P"]), resname=np.array(["A"]), chain=np.array(["B"]), resseq=np.array(["1"]),
                  het=np.zeros(1, bool))
    prot = mv.Model(xyz=np.array([[0.5, 0, 0], [1.5, 0, 0], [10.0, 0, 0], [11, 0, 0]]), element=np.array(["C"] * 4),
                    b=np.zeros(4), occ=np.ones(4), name=np.array(["CA", "C", "CA", "C"]), resname=np.array(["ALA"] * 4),
                    chain=np.array(["A"] * 4), resseq=np.array(["1", "1", "2", "2"]), het=np.zeros(4, bool))
    kept, bad = sna.drop_protein_on_na(prot, na)
    assert bad == {("A", "1")} and len(kept) == 2


def test_p_peaks_subvoxel():
    pp = np.zeros((20, 20, 20), np.float32)
    g = np.arange(20)
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    c = np.array([10.3, 7.0, 12.6])         # x y z
    pp += 0.9 * np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / 2)
    pos, sc = sna.p_peaks(pp, (1.0, 1.0, 1.0), thr=0.3)
    assert len(pos) == 1 and np.linalg.norm(pos[0] - c) < 0.35


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
def test_fit_steps_gpu_matches_cpu():
    names, res, xyz, P = _strand(["A", "C", "G"])
    v = _density(xyz)
    lib = sna.load_library()
    a, b = P[:-1], P[1:]
    out = []
    for dev in ("cpu", "cuda"):
        d = sna.Density(v, (1.0, 1.0, 1.0), dev, ref=1.0)
        out.append(sna.fit_steps(d, a, b, lib)[0])
    assert np.allclose(out[0], out[1], atol=1e-3)


def test_kind_from_sample_with_one_kind():
    """A sample holding only DNA makes every strand DNA, whatever the conformer fit says."""
    bases = ["A", "G", "C", "U", "A", "A", "C", "G"]
    names, res, xyz, P = _strand(bases)
    out = sna.build_na(_density(xyz), (1.0, 1.0, 1.0), _heat(P[:-1]), "cpu", seqs={"d": ("dna", "ACGTTGCA" * 4)})
    assert out["kinds"] and set(out["kinds"]) == {"dna"}
    assert all(r["residue"].startswith("D") for r in out["rows"])

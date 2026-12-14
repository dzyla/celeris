# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's glycans and waters (celeris/structor_extras.py) on small real fragments in synthetic maps, on the CPU: sequons
found by name and bonding, N-glycans grown on an Asn where the sugars' density is and not where it is not (half maps
with independent noise: built on half 1, tested on half 2), waters next to carbonyl / hydroxyl oxygens found at their
peaks, and the auto switches.

    CELERIS_DEVICE=cpu pytest -q tests/test_structor_extras.py
"""
import numpy as np
import pytest
import torch

from celeris import modelval as mv
from celeris import modelzone as mz
from celeris import structor_extras as sx

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


def heavy(m):
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


def halves(v, sd=0.25, seed=0):
    g = np.random.default_rng(seed)
    s = float(v.std())
    return (v + g.normal(size=v.shape).astype(np.float32) * sd * s, v + g.normal(size=v.shape).astype(np.float32) * sd * s)


def test_mode_switches():
    assert sx.mode_on("auto", "glycans", 3.0, registered=True) and not sx.mode_on("auto", "glycans", 3.0, registered=False)
    assert sx.mode_on("auto", "waters", 2.5) and not sx.mode_on("auto", "waters", 3.4)
    assert sx.mode_on("on", "waters", 4.0) and not sx.mode_on("off", "glycans", 2.0, True)
    with pytest.raises(ValueError):
        sx.mode_on("maybe", "waters", 2.0)


def test_sequons_by_name_and_bond():
    m = heavy(frag("protein"))
    from celeris import modelgeom as mg
    r = mg.residues(m)
    rn = m.resname.astype(str).copy()
    k = 2                                          # residues k, k+1, k+2 renamed N, X, T (bonded in the fragment)
    for j, name in ((k, "ASN"), (k + 1, "GLY"), (k + 2, "THR")):
        rn[r["start"][j]:r["end"][j]] = name
    m2 = mv.subset(m, np.arange(len(m)))
    m2.resname = rn
    s = sx.sequons(m2)
    assert [q["res"] for q in s] == [k] and s[0]["nd2"] == -1            # no ND2 atom in the renamed residue
    rn[r["start"][k + 1]:r["end"][k + 1]] = "PRO"                         # N-P-T is not a sequon
    m2.resname = rn
    assert sx.sequons(m2) == []


def test_glycans_where_the_density_is():
    """The fragment's two NAG removed: both grown back on the Asn within 1 A, tested on the other half map; with no
    sugar density in the maps nothing is kept."""
    m = heavy(frag("glycan"))
    keep = m.resname.astype(str) != "NAG"
    prot, nag = mv.subset(m, np.flatnonzero(keep)), mv.subset(m, np.flatnonzero(~keep))
    v, o = synth(m)
    h1, h2 = halves(v)
    from celeris import modelgeom as mg
    asn = [k for k, n in enumerate(mg.residues(prot)["name"]) if n == "ASN"]
    g = sx.build_glycans(prot, v, APIX, o, RES, h1, h2, map_weight=10.0, device="cpu", asn=asn, log=SILENT)
    assert g["summary"]["glycans_built"] == 2 and g["summary"]["glycosylated_asn"] == 1
    out = g["model"]
    assert len(out) == len(prot) + len(nag)
    built = mv.subset(out, np.flatnonzero(out.resname.astype(str) == "NAG"))
    for want, got in zip(sorted(set(nag.resseq.astype(str)), key=int), sorted(set(built.resseq.astype(str)), key=int)):
        a = {str(n): x for n, x, q in zip(nag.name, nag.xyz, nag.resseq.astype(str)) if q == want}
        b = {str(n): x for n, x, q in zip(built.name, built.xyz, built.resseq.astype(str)) if q == got}
        ring = [k for k in sx.SUGAR_RING if k in a and k in b]
        assert np.sqrt(np.mean([np.sum((a[k] - b[k]) ** 2) for k in ring])) < 1.0
    assert all(r["kept"] for r in g["rows"] if r["kind"] == "sugar")
    assert {"step", "residue", "kind", "test_density", "kept", "reason"} <= set(g["rows"][0])
    # no sugar in the maps: nothing kept
    from celeris.modelfit import lowpass
    n = v.shape[0]
    v0 = lowpass(mv.model_map(prot, n, APIX, o), APIX, RES).cpu().numpy()
    a1, a2 = halves(v0, seed=4)
    g0 = sx.build_glycans(prot, v0, APIX, o, RES, a1, a2, map_weight=10.0, device="cpu", asn=asn, log=SILENT)
    assert g0["summary"]["glycans_built"] == 0 and len(g0["model"]) == len(prot)


def test_waters_next_to_oxygens():
    """Waters 2.8 A from O / N atoms of the fragment, in its map, then removed: placed back at their peaks."""
    from scipy.spatial import cKDTree
    m = heavy(frag("protein"))
    g = np.random.default_rng(1)
    tree = cKDTree(m.xyz)
    pol = np.flatnonzero(np.isin(m.element.astype(str), ("O", "N")))
    pts = []
    for a in g.permutation(pol):
        u = g.normal(size=3)
        p = m.xyz[a] + 2.8 * u / np.linalg.norm(u)
        if tree.query(p)[0] >= 2.7 and all(np.linalg.norm(p - q) > 3.0 for q in pts):
            pts.append(p)
        if len(pts) == 6:
            break
    pts = np.array(pts)
    n = len(pts)
    w = mv.Model(xyz=pts, element=np.array(["O"] * n), b=np.full(n, 20.0), occ=np.ones(n), name=np.array(["O"] * n),
                 resname=np.array(["HOH"] * n), chain=np.array(["A"] * n), resseq=np.array([str(900 + k) for k in range(n)]),
                 het=np.ones(n, bool))
    v, o = synth(mz.cat_models([m, w]))
    # shape test off: at this synthetic map's 3 A a water's peak runs into its partner atom's density (the test's limit
    # was set on real maps at 2.0 - 3.3 A); test_water_shape_drops_a_chain checks it
    out = sx.build_waters(m, v, APIX, o, RES, map_weight=10.0, device="cpu", level=3.0, shape_max=None, log=SILENT)
    S = out["summary"]
    assert S["waters_placed"] == S["waters_first_shell"] + S["waters_second_shell"]
    fm = out["model"]
    wo = fm.xyz[fm.resname.astype(str) == "HOH"]
    assert len(wo) == S["waters_placed"] and len(wo) >= 4
    d = cKDTree(pts).query(wo)[0]
    assert (d < 0.8).sum() >= 4 and (d < 0.8).mean() >= 0.75, d
    assert all(r["kind"] == "water" and r["residue"].endswith("HOH") for r in out["rows"] if r["kept"])


def test_water_shape_drops_a_chain():
    """At 2 A an isolated oxygen's peak falls off on every side (share 0.20); the middle of a flat patch of carbons
    (unbuilt ring / stacked density) stays high in its plane. A single line of carbons reads 0.40, at the limit."""
    from scipy.spatial import cKDTree
    from celeris.modelfit import lowpass
    m = heavy(frag("protein"))
    v, o = synth(m)
    n = v.shape[0]
    lo, hi = np.asarray(o, float) + 5.0, np.asarray(o, float) + n * APIX - 5.0
    tree = cKDTree(m.xyz)
    g = np.random.default_rng(3)
    free = [p for p in g.uniform(lo, hi, size=(4000, 3)) if tree.query(p)[0] >= 9.0]
    p1 = free[0]
    p2 = next(p for p in free if np.linalg.norm(p - p1) >= 12.0)
    chain = p2[None] + np.array([(i, j, 0.0) for i in (-1, 0, 1) for j in (-1, 0, 1)]) * 1.5
    xyz = np.vstack([p1[None], chain])
    k = len(xyz)
    extra = mv.Model(xyz=xyz, element=np.array(["O"] + ["C"] * (k - 1)), b=np.full(k, 20.0), occ=np.ones(k),
                     name=np.array(["O"] + ["C"] * (k - 1)), resname=np.array(["HOH"] + ["LIG"] * (k - 1)),
                     chain=np.array(["Z"] * k), resseq=np.array(["1"] + ["2"] * (k - 1)), het=np.ones(k, bool))
    v2 = lowpass(mv.model_map(mz.cat_models([m, extra]), n, APIX, o), APIX, 2.0).cpu().numpy()
    mean, _mx = sx.shape_share(v2, np.array([p1, p2]), m.xyz, o, APIX)
    assert mean[0] <= sx.WATER_SHAPE_MAX < mean[1], mean


def test_mirrored_half_maps_left_out():
    """Half maps that show the model are used; a half map off the model's grid (moved by a third of the box, as a
    mirrored deposited half map is) does not show it: both are left out."""
    m = heavy(frag("protein"))
    v, o = synth(m)
    h1, h2 = halves(v)
    a, b, note = sx.usable_halves(m, v, h1, h2, APIX, o, RES, torch.device("cpu"), log=SILENT)
    assert a is h1 and b is h2 and note == "used"
    a, b, note = sx.usable_halves(m, v, h1, np.roll(h2, h2.shape[0] // 3, axis=0), APIX, o, RES, torch.device("cpu"),
                                  log=SILENT)
    assert a is None and b is None and "half map 2" in note
    assert sx.usable_halves(m, v, None, h2, APIX, o, RES, torch.device("cpu"), log=SILENT)[2] == "no half maps"


def test_add_extras_writes_rows(tmp_path):
    m = heavy(frag("protein"))
    v, o = synth(m)
    out = sx.add_extras(m, v, APIX, RES, glycans=True, waters=False, origin=o, device="cpu", map_weight=10.0, log=SILENT)
    assert out["summary"]["glycans_built"] == 0 and out["summary"]["waters_placed"] == 0 and len(out["model"]) == len(m)
    p = tmp_path / "x.csv"
    sx.write_rows(str(p), out["rows"])
    assert p.read_text().splitlines()[0].split(",") == list(sx.ROW_KEYS)

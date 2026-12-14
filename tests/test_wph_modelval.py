# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""modelval on a synthetic model with a known answer (~10 s).

A chain of atoms (a random walk at 1.5 A steps, residues of 8 atoms: C / N / O / S) is turned into a map with
modelval.model_map; two half maps = the map at B 60 + independent noise. Then:
    - PDB and mmCIF written and read back give the same atoms;
    - the map-vs-model FSC is ~1 at low resolution and crosses 0.5 where the noise takes over, close to the
      expectation from the half maps, sqrt(2 FSC_half / (1 + FSC_half));
    - FSC_work ~ FSC_free (no half was fitted), and a model moved by 2 A loses the high resolutions;
    - Q-scores: high for the true model, lower for a model whose atoms are jittered by 1 A.

    pytest -q tests/test_wph_modelval.py
"""
import numpy as np
import torch

from celeris import modelval as mv

B, APIX = 80, 1.0


def _chain(n_res=150, seed=0):
    rng = np.random.default_rng(seed)
    pts = [np.zeros(3)]
    while len(pts) < n_res * 8:
        d = rng.normal(size=3)
        p = pts[-1] + 1.5 * d / np.linalg.norm(d)
        if np.linalg.norm(p) < 22 and all(np.linalg.norm(p - q) > 1.3 for q in pts[-40:]):
            pts.append(p)
    xyz = np.array(pts) + B * APIX / 2                       # in the box (origin at the corner)
    n = len(xyz)
    el = np.array(["N", "C", "C", "O", "C", "C", "S" if True else "C", "C"] * n_res)[:n]
    names = np.array(["N", "CA", "C", "O", "CB", "CG", "SD", "CE"] * n_res)[:n]
    res = np.repeat(np.arange(1, n_res + 1), 8)[:n]
    return mv.Model(xyz=xyz, element=el, b=np.full(n, 20.0, np.float32), occ=np.ones(n, np.float32), name=names,
                    resname=np.array(["MET"] * n), chain=np.array(["A"] * n), resseq=res.astype(str),
                    het=np.zeros(n, bool))


def _write_cif(path, m):
    with open(path, "w", encoding="utf-8") as f:
        f.write("data_test\n#\nloop_\n")
        for c in ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
                  "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "auth_seq_id",
                  "auth_asym_id", "pdbx_PDB_model_num"):
            f.write(f"_atom_site.{c}\n")
        for i in range(len(m)):
            x, y, z = m.xyz[i]
            f.write(f"ATOM {i + 1} {m.element[i]} \"{m.name[i]}\" . {m.resname[i]} {m.chain[i]} {m.resseq[i]} "
                    f"{x:.3f} {y:.3f} {z:.3f} {m.occ[i]:.2f} {m.b[i]:.2f} {m.resseq[i]} {m.chain[i]} 1\n")
        f.write("#\nloop_\n_other.x\n1\n")


def test_readers_roundtrip(tmp_path):
    m = _chain(20)
    mv.write_pdb(str(tmp_path / "m.pdb"), m)
    _write_cif(str(tmp_path / "m.cif"), m)
    for p in ("m.pdb", "m.cif"):
        r = mv.read_model(str(tmp_path / p))
        assert len(r) == len(m), p
        assert np.abs(r.xyz - m.xyz).max() < 2e-3, p
        assert list(r.element) == list(m.element) and list(r.name) == list(m.name), p
        assert np.allclose(r.b, m.b) and list(r.resseq) == list(m.resseq), p
    try:
        import gemmi
    except ImportError:
        return
    st = gemmi.read_structure(str(tmp_path / "m.pdb"))
    assert sum(len(r_) for ch in st[0] for r_ in ch) == len(m)


def test_write_cif_has_entity_ids(tmp_path):
    """Phenix 1.21.2 refuses an _atom_site loop without label_entity_id: one entity per chain, read back unchanged."""
    m = _chain(10)
    m.chain[len(m) // 2:] = "B"
    p = str(tmp_path / "w.cif")
    mv.write_cif(p, m)
    text = open(p, encoding="utf-8").read().split("\n")
    keys = [ln.split(".", 1)[1] for ln in text if ln.startswith("_atom_site.")]
    rows = [ln.split() for ln in text if ln.startswith(("ATOM", "HETATM"))]
    ent, ch = keys.index("label_entity_id"), keys.index("label_asym_id")
    assert {(r[ch], r[ent]) for r in rows} == {("A", "1"), ("B", "2")}
    r = mv.read_model(p)
    assert len(r) == len(m) and np.abs(r.xyz - m.xyz).max() < 2e-3
    assert list(r.chain) == list(m.chain) and list(r.resseq) == list(m.resseq)


def _bfactor(v, b_fac):
    n = v.shape[0]
    k = torch.fft.fftfreq(n, d=APIX)
    s2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2
    return torch.fft.ifftn(torch.fft.fftn(v) * torch.exp(-b_fac * s2 / 4)).real


def test_map_model_fsc_and_q():
    m = _chain()
    mm = mv.model_map(m, B, APIX, dev="cpu")
    assert float(mm.min()) >= 0 and float(mm.sum()) > 0
    # the density is where the atoms are: peak near an atom
    i = np.unravel_index(int(mm.argmax()), mm.shape)
    d = np.linalg.norm(m.xyz - np.array([i[2], i[1], i[0]]) * APIX, axis=1).min()
    assert d < 1.0, d
    sig = _bfactor(mm, 60.0)
    g = torch.Generator().manual_seed(0)
    sd = 0.6 * float(sig[sig > 0.1 * sig.max()].std())
    h1, h2 = (sig + sd * torch.randn(sig.shape, generator=g) for _ in range(2))
    full = 0.5 * (h1 + h2)
    r = mv.validate(full.numpy(), m, APIX, h1.numpy(), h2.numpy(), work_half=1, log=print)   # (work / free: a half
    s, c = r["summary"], r["curves"]                                                         # named; the default is 0)
    box_a = B * APIX
    k10 = int(box_a / 10)
    assert c["map_model_masked"][1:k10].min() > 0.9, c["map_model_masked"][1:k10]
    # crossing close to the half maps' expectation
    exp = c["expected_map_model"]
    kk = np.arange(len(exp))
    k_obs = next(k for k in kk[1:] if c["map_model_masked"][k] < 0.5)
    k_exp = next(k for k in kk[1:] if exp[k] < 0.5)
    print(f"\n[modelval] map vs model FSC 0.5 at {box_a / k_obs:.2f} A (expected from the half maps {box_a / k_exp:.2f} A),"
          f" work - free {s['work_minus_free_mean']:+.4f}, Q mean {s['q_mean']:.3f}, CC {s['cc_model_mask']:.3f}")
    assert abs(k_obs - k_exp) <= max(2, 0.12 * k_exp), (k_obs, k_exp)
    assert abs(s["work_minus_free_mean"]) < 0.03, s["work_minus_free_mean"]
    # a model moved by 2 A: the high resolutions go
    m2 = mv.Model(**{**m.__dict__, "xyz": m.xyz + np.array([2.0, 0, 0])})
    r2 = mv.validate(full.numpy(), m2, APIX, q=False, log=print)
    assert r2["summary"]["map_model_masked_0.5_a"] > s["map_model_masked_0.5_a"] + 1.0
    # Q: the true model scores higher than one with its atoms jittered by ~1 A
    m3 = mv.Model(**{**m.__dict__, "xyz": m.xyz + np.random.default_rng(1).normal(scale=1.0 / 3 ** 0.5, size=m.xyz.shape)})
    q3 = mv.q_scores(torch.as_tensor(full), m3, APIX)
    print(f"[modelval] Q true {s['q_mean']:.3f}, jittered {np.nanmean(q3):.3f}")
    assert s["q_mean"] > 0.5 and np.nanmean(q3) < s["q_mean"] - 0.1


def test_q_scores_sub_voxel_shifts():
    """The model and its map moved together by fractions of a voxel (1.3 A pixels): the mean Q-score stays with either
    sampling; per atom the tricubic one is steadier (half a voxel: median change 0.050 vs 0.066 trilinear). Trilinear
    stays the default (MapQ samples with Chimera's interpolated_values, trilinear: comparable numbers)."""
    apix = 1.3
    m0 = _chain()
    m0 = mv.Model(**{**m0.__dict__, "xyz": m0.xyz + B * (apix - 1.0) / 2})
    v = torch.rand(9, 9, 9, dtype=torch.float64)
    p = torch.tensor([[3.0, 4.0, 5.0], [0.0, 8.0, 2.0]], dtype=torch.float64)
    assert torch.allclose(mv._cubic(v, p), torch.stack([v[5, 4, 3], v[2, 8, 0]]))   # exact at voxel centres
    out = {}
    for interp in ("linear", "cubic"):
        qs, per = [], []
        for s in (0.0, 0.25, 0.5, 0.75):
            m = mv.Model(**{**m0.__dict__, "xyz": m0.xyz + apix * s * np.array([1.0, 0.7, 0.3])})
            q = mv.q_scores(mv.model_map(m, B, apix, dev="cpu"), m, apix, interp=interp)
            qs.append(float(np.nanmean(q)))
            per.append(q)
        assert min(qs) > 0.65 and np.ptp(qs) < 0.01, (interp, qs)
        out[interp] = float(np.nanmedian(np.abs(per[2] - per[0])))
    assert out["cubic"] < 0.85 * out["linear"], out


def test_read_cif_quoted_atom_site_values_elsewhere(tmp_path):
    """Remediated mmCIFs (6VXX) name atom_site items as values of another loop: those are not its columns."""
    from celeris.modelval import read_cif
    p = tmp_path / "m.cif"
    p.write_text("""data_x
loop_
_pdbx_audit_revision_item.ordinal
_pdbx_audit_revision_item.item
1 '_atom_site.Cartn_x'
2 '_atom_site.Cartn_y'
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM C CA ALA A 1 1.5 2.5 3.5 1.0 20.0
ATOM N N ALA A 1 4.5 5.5 6.5 1.0 30.0
#
""", encoding="utf-8")
    m = read_cif(str(p))
    assert m.xyz.shape == (2, 3) and abs(float(m.xyz[1, 2]) - 6.5) < 1e-5


def test_read_cif_item_names_any_case(tmp_path):
    """CIF item names are case-insensitive: Coot / gemmi write _atom_site.cartn_x (a FitModel on such a file failed
    with "could not convert string to float: ''"), and the _esd columns beside them are not the coordinates."""
    from celeris.modelval import read_cif
    p = tmp_path / "coot.cif"
    p.write_text("""data_x
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.cartn_x
_atom_site.cartn_y
_atom_site.cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.cartn_x_esd
_atom_site.auth_seq_id
_atom_site.AUTH_ASYM_ID
ATOM C CA ALA A 1.5 2.5 3.5 1 20 ? 149 A0
ATOM N N ALA A 4.5 5.5 6.5 1 30 ? 149 A0
#
""", encoding="utf-8")
    m = read_cif(str(p))
    assert m.xyz.shape == (2, 3) and abs(float(m.xyz[1, 2]) - 6.5) < 1e-5
    assert list(m.chain) == ["A0", "A0"] and list(m.resseq) == ["149", "149"] and abs(float(m.b[1]) - 30) < 1e-5

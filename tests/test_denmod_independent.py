# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/denmod_independent.py: the omit geometry (segments, zones, cores, the solvent shift, the
fill), the amplitude matching, the sequence file and the pre-registered decision rules, on synthetic data (CPU)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import denmod_independent as di  # noqa: E402
from celeris import modelval  # noqa: E402


def chain_model(n_res=40, chains=("A", "B"), seed=0):
    """A random-walk 'protein': per residue N, CA, C, O, CB, 3.8 A between residues, in a 60 A box."""
    rng = np.random.default_rng(seed)
    xyz, names, rn, ch, num = [], [], [], [], []
    for c in chains:
        p = np.array([30.0, 30.0, 30.0]) + rng.normal(size=3) * 3
        for i in range(n_res):
            step = rng.normal(size=3)
            p = np.clip(p + 3.8 * step / np.linalg.norm(step), 12, 48)
            for a in ("N", "CA", "C", "O", "CB"):
                xyz.append(p + rng.normal(size=3) * 0.8)
                names.append(a)
                rn.append("ALA")
                ch.append(c)
                num.append(str(i + 1))
    k = len(xyz)
    el = np.array([x[0] for x in names])
    return modelval.Model(xyz=np.array(xyz), element=el, b=np.full(k, 20.0), occ=np.ones(k), name=np.array(names),
                          resname=np.array(rn), chain=np.array(ch), resseq=np.array(num), het=np.zeros(k, bool))


def test_segments_cover_every_residue_once_in_equal_consecutive_groups():
    m = chain_model(n_res=43)
    segs = di.segments(m, 20)
    assert len(segs) == 20
    allidx = np.concatenate(segs)
    assert np.array_equal(np.sort(allidx), np.arange(len(m)))
    sizes = [len(s) // 5 for s in segs]                            # residues per segment (5 atoms each)
    assert max(sizes) - min(sizes) <= 1
    assert all(np.all(np.diff(s) == 1) for s in segs)              # consecutive atoms = consecutive residues


def test_polymer_heavy_drops_water_hydrogen_ligand_and_chains():
    m = chain_model(n_res=5)
    k = len(m)
    extra = modelval.Model(xyz=np.zeros((3, 3)), element=np.array(["O", "H", "FE"]), b=np.full(3, 20.0),
                           occ=np.ones(3), name=np.array(["O", "H", "FE"]), resname=np.array(["HOH", "ALA", "HEM"]),
                           chain=np.array(["A", "A", "A"]), resseq=np.array(["99", "1", "100"]), het=np.ones(3, bool))
    both = modelval.Model(**{f: np.concatenate([getattr(m, f), getattr(extra, f)]) for f in
                             ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")})
    out = di.polymer_heavy(both)
    assert len(out) == k
    assert set(di.polymer_heavy(both, ("B",)).chain.astype(str)) == {"A"}


def test_zone_core_and_fill_weight():
    m = chain_model(n_res=30, chains=("A",))
    n, apix = 64, 1.0
    seg = di.segments(m, 20)[7]
    zone, core, w = di.zone_maps(m.xyz, seg, n, apix)
    assert zone.any() and core.any()
    from scipy.spatial import cKDTree
    pz = np.argwhere(zone)[:, ::-1] * apix
    other = np.delete(m.xyz, seg, axis=0)
    ds, do = cKDTree(m.xyz[seg]).query(pz)[0], cKDTree(other).query(pz)[0]
    assert (ds <= di.ZONE_A + 1e-9).all() and (ds <= do + 1e-9).all()
    pc = np.argwhere(core)[:, ::-1] * apix
    assert (cKDTree(other).query(pc)[0] >= di.CORE_GAP_A - 1e-9).all()
    assert (cKDTree(m.xyz[seg]).query(pc)[0] <= di.CORE_A + 1e-9).all()
    assert np.all(w[zone] == 1) and w.min() >= 0 and w.max() <= 1
    assert (w[~zone] > 0).any()                                     # a soft edge outside the zone


def test_solvent_shift_moves_the_zone_out_of_the_mask_and_apply_omit():
    n, apix = 64, 1.0
    g = np.indices((n, n, n)) - n // 2
    r = np.sqrt((g ** 2).sum(0))
    mask = (r < 14).astype(np.float32)
    zone = np.zeros((n, n, n), bool)
    zone[30:34, 30:34, 30:34] = True
    t = di.solvent_shift(zone, mask, apix)
    assert t is not None
    Z = di._dilate(zone, di.ZONE_PAD_A / apix)
    M = di._dilate(mask > 0.01, di.MASK_PAD_A / apix)
    moved = np.roll(Z, shift=t, axis=(0, 1, 2))
    assert not (moved & M).any()
    assert np.linalg.norm(t) < n / 2                                 # the shortest, not any
    h = np.random.default_rng(1).normal(size=(n, n, n)).astype(np.float32)
    w = zone.astype(np.float32)
    o = di.apply_omit(h, w, t)
    assert np.array_equal(o[~zone], h[~zone])
    src = np.roll(h, shift=tuple(-x for x in t), axis=(0, 1, 2))
    assert np.allclose(o[zone], src[zone])
    zz = np.argwhere(zone)[0]
    assert np.isclose(o[tuple(zz)], h[tuple((zz + np.array(t)) % n)])   # o(x) = h(x + t)


def test_no_shift_when_the_mask_fills_the_box():
    n = 32
    zone = np.zeros((n, n, n), bool)
    zone[14:18, 14:18, 14:18] = True
    assert di.solvent_shift(zone, np.ones((n, n, n), np.float32), 1.0) is None


def test_amplitude_matched_takes_the_target_profile_and_cuts_past_d_end():
    n, apix = 32, 1.0
    rng = np.random.default_rng(2)
    v = torch.as_tensor(rng.normal(size=(n, n, n)), dtype=torch.float32)
    tgt = torch.as_tensor(rng.normal(size=(n, n, n)) * 3, dtype=torch.float32)
    mask = torch.ones(n, n, n)
    out = di.amplitude_matched(v, tgt, mask, apix, 4.0)
    from celeris.maputil import kgrid3
    sh = torch.round(kgrid3(n, "cpu")).long().clamp(max=n // 2)

    def amp(x):
        p = torch.fft.rfftn(x).abs().double() ** 2
        return torch.zeros(n // 2 + 1, dtype=torch.float64).index_add_(0, sh.reshape(-1), p.reshape(-1))
    a_o, a_t = amp(out), amp(tgt)
    k_end = int(n * apix / 4.0)
    assert torch.allclose(a_o[1:k_end + 1], a_t[1:k_end + 1], rtol=1e-3)
    assert float(a_o[k_end + 1:].max()) < 1e-6 * float(a_t.max())
    # a per-shell filter leaves the phases: the correlation per shell with v is 1 up to d_end
    from celeris.abinitio import fsc_maps
    f = fsc_maps(out, v)
    assert float(f[1:k_end + 1].min()) > 0.999


def test_write_sequences_one_record_per_chain_copy(tmp_path):
    fa = tmp_path / "x.fa"
    fa.write_text(">1XYZ_1|Chains A, B[auth C]|protein|organism\nMKV\nLA\n>1XYZ_2|Chain D|other|x\nGGG\n", encoding="utf-8")
    m = chain_model(n_res=2, chains=("A", "A-2", "C"))
    out = tmp_path / "seq.fa"
    assert di.write_sequences(str(fa), m, str(out)) == 3
    recs = out.read_text(encoding="utf-8").split(">")[1:]
    assert all(r.split("\n")[1] == "MKVLA" for r in recs)


def test_residue_mean_and_q_summary():
    m = chain_model(n_res=4, chains=("A",))
    v = np.arange(len(m), dtype=float)
    v[0] = np.nan
    r = di.residue_mean(v, m)
    assert np.isclose(r[0], np.mean([1, 2, 3, 4])) and np.isclose(r[1], np.mean(np.arange(5, 10)))
    s = di.q_summary(np.array([0.5, 0.6, 0.4, np.nan]), np.array([0.4, 0.6, 0.5, 0.3]))
    assert s["residues"] == 3 and np.isclose(s["mean_diff"], 0.0) and np.isclose(s["frac_up"], 1 / 3, atol=1e-3)
    assert np.isclose(s["frac_down_005"], 1 / 3, atol=1e-3)


def test_decision_rules_as_pre_registered():
    q_ok = dict(mean_diff=0.02, frac_down_005=0.05)
    m3_ok = dict(raw=dict(input=0.01, celeris=0.03), lp6=dict(input=0.02, celeris=0.05))
    d = di.decide(0.02, q_ok, m3_ok)
    assert d["M1"] == "improved" and d["M2"] == "improved" and not d["M3_hallucination_flag"]
    assert d["entry"] == "improved without regression"
    assert di.decide(0.005, q_ok, m3_ok)["entry"] == "no change"
    assert di.decide(-0.011, q_ok, m3_ok)["entry"] == "regression"
    assert di.decide(0.02, dict(mean_diff=-0.02, frac_down_005=0.0), m3_ok)["entry"] == "regression"
    m3_bad = dict(raw=dict(input=0.0, celeris=0.02), lp6=dict(input=0.0, celeris=0.08))
    d = di.decide(0.02, q_ok, m3_bad)
    assert d["M3_hallucination_flag"] and d["entry"] == "hallucination flagged"
    assert di.decide(0.02, dict(mean_diff=0.0, frac_down_005=0.2), m3_ok)["M2_local_loss_flag"]


def test_summarise_row_carries_the_primary_numbers():
    band = lambda v: dict(band=v, band_6_res=v + 0.3)  # noqa: E731
    q = lambda m, d: dict(mean=m, mean_diff=d)  # noqa: E731
    r = dict(id="e6_00", status="primary", resolution_input_a=3.2, resolution_cv_a=3.1,
             M1=dict(xray=dict(input=band(0.30), celeris=band(0.33))),
             M2=dict(delivered=dict(input=q(0.5, 0.0), celeris=q(0.52, 0.02)),
                     amplitude_matched=dict(input=q(0.5, 0.0), celeris=q(0.51, 0.01))),
             M3=dict(full_data=1, auto_mask=2, full_mask=3), decision=dict(entry="improved without regression"))
    row = di.summarise(r)
    assert row["m1"] == dict(input=0.30, celeris=0.33) and row["dq_delivered"] == 0.02 and row["dq_amp"] == 0.01
    assert row["m3"] == dict(full_data=1, auto_mask=2, full_mask=3) and row["status"] == "primary"


def test_scale_grid_never_leaves_the_pre_registered_range():
    g = di.scale_grid()
    assert np.isclose(g.min(), 0.97) and np.isclose(g.max(), 1.03) and len(g) == 13
    fine = di.scale_grid(1.03)                                     # the case that reached 1.034 before the clamp
    assert fine.max() <= 1.03 + 1e-9 and np.isclose(fine.min(), 1.026)
    assert di.scale_grid(0.97).min() >= 0.97 - 1e-9
    assert len(di.scale_grid(1.0)) == 9


def test_amplitude_matching_ignores_a_constant_offset():
    n, apix = 32, 1.0
    rng = np.random.default_rng(3)
    v = torch.as_tensor(rng.normal(size=(n, n, n)), dtype=torch.float32)
    tgt = torch.as_tensor(rng.normal(size=(n, n, n)), dtype=torch.float32)
    g = np.indices((n, n, n)) - n // 2
    mask = torch.as_tensor((np.sqrt((g ** 2).sum(0)) < 10).astype(np.float32))
    a = di.amplitude_matched(v, tgt, mask, apix, 4.0)
    b = di.amplitude_matched(v + 5.0, tgt, mask, apix, 4.0)
    assert torch.allclose(a - a.mean(), b - b.mean(), atol=1e-3)


def test_omit_difference_tolerates_edge_voxels_only():
    a = [dict(segment=0, atoms=10, zone_voxels=6000, core_voxels=3000, shift_a=[1.0, 2.0, 3.0])]
    b = [dict(a[0], zone_voxels=6002, core_voxels=2999)]
    assert di.omit_difference(a, b) == 2
    assert di.omit_difference(a, [dict(a[0], shift_a=[1.0, 2.0, 4.0])]) is None
    assert di.omit_difference(a, [dict(a[0], zone_voxels=6100)]) is None
    assert di.omit_difference(a, []) is None

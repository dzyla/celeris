# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HelicalSearch's second stage (helmodel.py) on phantoms of known symmetry: the mock lattice model and the
cross-validated symmetrisation score the true screw above its multiple, its finer lattice, a screw along the groove
and random screws; the continuous-helix term is an exact projection; the layer-line indexing obeys the selection
rule; the job writes the scores into candidates.json and the summary and keeps the first stage's family 1.

    pytest -q tests/test_helsearch_model.py        (CPU: CELERIS_DEVICE=cpu, ~1 min)
"""
import json
import math

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import helical as hx
from celeris import helmodel as hm
from celeris import helsearch as hs

UNIT = np.array([[60.0, 0.0, 0.0], [70.0, 15.0, 8.0], [45.0, -10.0, -5.0]])
B, APIX, SIG = 96, 4.0, 4.0
RISE, TWIST = 22.0, 60.0
OUTER = 92.0


def _map(rise=RISE, twist=TWIST, sym="C1", groove=0.0):
    dev = gpu.default()
    zr = (-B * APIX / 2, B * APIX / 2)
    v = hx.points_to_map(hx.helix_points(rise, twist, UNIT, zr, sym), B, APIX, SIG, dev=dev)
    if groove:                                  # a ridge along the 1-start helix through the subunits
        g = hx.points_to_map(hx.helix_points(rise / 12, twist / 12, UNIT[:1], zr, sym), B, APIX, 1.2 * SIG, dev=dev)
        v = v + groove * g * (float(v.max()) / float(g.max()))
    return v


def _halves(v, snr, seed=0):
    """Two half maps with independent noise (white, low-passed to 12 A) at signal / noise variance snr in the
    filament's cylinder."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    m = hx.cylinder_mask(v.shape, APIX, OUTER, dev=v.device) > 0.5
    sv = float(v[m].var())
    out = []
    for _ in range(2):
        nz = hx._lowpass(torch.randn(v.shape, generator=g).to(v.device), APIX, 12.0)
        out.append(v + nz * math.sqrt(sv / snr / float(nz[m].var())))
    return out


@pytest.fixture(scope="module")
def noisy():
    v = _map()
    return v, _halves(v, 0.3)


def test_mock_model_prefers_the_generator(noisy):
    """With half maps (fit on one, score on the other): the truth above 2 g (every 2nd subunit empty), g / 2 (blobs
    in the gaps), a near-miss along the groove and random screws."""
    _, (h1, h2) = noisy
    cyl = [hm.cylinder_samples(h, APIX, 0.0, OUTER) for h in (h1, h2)]
    mm = hm.MockModel(cyl)
    true = mm.score(RISE, TWIST)
    others = {"2 g": mm.score(2 * RISE, 2 * TWIST), "g / 2": mm.score(RISE / 2, TWIST / 2),
              "groove 8/7 g": mm.score(RISE * 8 / 7, TWIST * 8 / 7), "other hand": mm.score(RISE, -TWIST)}
    for name, s in others.items():
        assert s < true - 0.02, (name, s, true)
    rnd = [mm.score(c["rise_a"], c["twist_deg"]) for c in hm.null_screws((10, 60), 1, 8, avoid=[dict(rise_a=RISE,
                                                                                                     twist_deg=TWIST)])]
    assert max(rnd) < 0.6 * true, (rnd, true)
    info = mm.info()["bands"]
    assert info and all(1.5 < b["sigma_z_a"] < 12 for b in info), info      # the subunit's size from the map


def test_mock_model_on_a_groove():
    """Subunits on a continuous ridge along the 1-start helix: the generator and g / 2 both fit that line; the blobs
    decide (g / 2 puts every second blob between subunits)."""
    v = _map(groove=0.7)
    mm = hm.MockModel([hm.cylinder_samples(v, APIX, 0.0, OUTER)])
    true, half = mm.fit(RISE, TWIST), mm.fit(RISE / 2, TWIST / 2)
    assert true["cc"] > half["cc"] + 0.01, (true, half)
    assert true["cc_line"] > 0.2 and half["cc_line"] > 0.2, (true, half)


def test_mock_model_penalises_a_multiple_on_strands():
    """Subunits on 4 strands of a 4-start helix (MAVS-like: rise 5.06 A, twist -101.2 deg; 4 g = 20.2 A / -44.8 deg
    runs along one strand): the line of 4 g covers one strand of four, so the generator fits clearly better."""
    rise, tw = 5.06, -101.21
    unit = np.array([[30.0, 0.0, 0.0], [38.0, 6.0, 3.0]])
    dev = gpu.default()
    zr = (-B * 2.0 / 2, B * 2.0 / 2)
    v = hx.points_to_map(hx.helix_points(rise, tw, unit, zr, "C1"), B, 2.0, 3.0, dev=dev)
    mm = hm.MockModel([hm.cylinder_samples(v, 2.0, 0.0, 48.0)])
    g, g4 = mm.fit(rise, tw), mm.fit(4 * rise, float(hm._wrapn(4 * tw, 1)))
    assert g["cc"] > g4["cc"] + 0.05, (g, g4)


def test_ridge_is_a_projection():
    """_ridge keeps a function constant along the screw's continuous helix and removes one along another."""
    v = _map()
    mm = hm.MockModel([hm.cylinder_samples(v, APIX, 0.0, OUTER)])
    phi = torch.arange(mm.nphi, dtype=torch.float64) * (2 * math.pi / mm.nphi)
    z = (torch.arange(mm.nz, dtype=torch.float64) - mm.nzh) * APIX
    P = 360.0 * RISE / TWIST
    on = torch.cos(3 * (phi[:, None] - 2 * math.pi * z[None] / P)).float().to(mm.dev)
    off = torch.cos(3 * (phi[:, None] + 2 * math.pi * z[None] / P)).float().to(mm.dev)
    assert torch.allclose(mm._ridge(on, RISE, TWIST), on, atol=1e-4)
    assert float(mm._ridge(off, RISE, TWIST).abs().max()) < 0.05
    r = mm._ridge(on + off, RISE, TWIST)
    assert torch.allclose(mm._ridge(r, RISE, TWIST), r, atol=1e-4)          # idempotent


def test_cross_validated_symmetrisation(noisy):
    """Half map 1 symmetrised against half map 2 (and back): the truth above the halves' own correlation (its copies
    average the noise down), a wrong hand and random screws near 0, the multiple 2 g (a symmetry too) close to it."""
    _, (h1, h2) = noisy
    cv = hm.CVSymmetry(h1, h2, APIX, 0.0, OUTER)
    true, ident = cv.score(RISE, TWIST), cv.identity()
    assert true > ident + 0.05, (true, ident)
    assert cv.score(RISE, -TWIST) < 0.5 * true
    assert cv.score(2 * RISE, 2 * TWIST) > 0.8 * true
    rnd = [cv.score(c["rise_a"], c["twist_deg"]) for c in hm.null_screws((10, 60), 1, 6, seed=1,
                                                                          avoid=[dict(rise_a=RISE, twist_deg=TWIST)])]
    assert max(rnd) < 0.5 * true, (rnd, true)


def test_null_screws_avoid_the_candidates():
    c = [dict(rise_a=20.0, twist_deg=50.0)]
    out = hm.null_screws((5, 60), 1, 200, avoid=c, tol=(0.5, 2.0), seed=3)
    assert len(out) == 200
    for x in out:
        for q in range(1, 5):
            assert not (abs(x["rise_a"] - q * 20) <= 0.5 and abs(hm._wrapn(x["twist_deg"] - q * 50, 1)) <= 2.0)
    assert all(5 <= x["rise_a"] <= 60 and -180 <= x["twist_deg"] <= 180 for x in out)


def test_line_indexing_selection_rule():
    """Lines placed at Z = n twist / (360 rise) + m / rise are indexed back to (n, m), n signed with the hand."""
    rise, tw = 5.0, -101.0
    a, b = abs(tw) / (360 * rise), 1 / rise
    want = [(1, 0), (-2, 1), (3, -1), (-1, 1)]                  # (|n| sign as the left hand gives it below)
    lines = []
    for n, m in want:
        Z = abs(n) * a * (1 if n > 0 else -1) + m * b
        lines.append(dict(Z=abs(Z), z=8.0, r1=0.0, n_max=30, n_min=0))
    ix = dict(lines=lines, dk=1e-4)
    li = hm.line_indexing(ix, rise, tw)
    assert li["explained"] == 1.0, li
    for l, got in zip(lines, li["lines"]):
        n, m = got["n"], got["m"]
        assert abs(abs(n * abs(tw) / (360 * rise) * (-1 if tw < 0 else 1) + m / rise) - l["Z"]) < 1e-4, got


def test_second_stage_in_the_search(noisy):
    """helical_search with half maps: family 1 unchanged, the table carries the scores, the truth ranks first in the
    second stage with its z well above every random screw's; without half maps only the mock score, said so."""
    v, (h1, h2) = noisy
    s = hs.HelicalSearchSettings(axis="z", rise_min_a=10, rise_max_a=60, model_null=12)
    r = hs.helical_search(v, APIX, s, halves=[h1, h2], log=None)
    b = r["best"]
    assert abs(b["rise_a"] - RISE) < 0.1 and abs(b["twist_deg"] - TWIST) < 0.3
    m = r["model"]
    top = m["ranked"][0]
    assert abs(top["rise_a"] - RISE) < 0.1 and abs(top["twist_deg"] - TWIST) < 0.3, top
    assert b["model_rank"] == 1 and b["cv_z"] > 3 and b["mock_z"] > 3, b
    assert b["cv_cc"] > m["identity"] and m["null"]["cv"]["n"] >= 8
    assert not any("second stage" in w for w in r["warnings"]), r["warnings"]
    assert not any("one pitch" in x for x in m["notes"]), m["notes"]     # the generator's multiples tie: no note
    d = hs.model_data(m)
    json.dumps(d)                                                # (the page's file)
    assert d["ranked"][0]["model_rank"] == 1 and "mock" in d and d["null"]["mock"]["sd"] > 0
    r2 = hs.helical_search(v, APIX, s, halves=None, log=None)
    m2 = r2["model"]
    assert all("cv_cc" not in x for x in m2["ranked"]) and any("no half maps" in x for x in m2["notes"])
    assert r2["best"]["model_rank"] == 1
    r3 = hs.helical_search(v, APIX, hs.HelicalSearchSettings(axis="z", rise_min_a=10, rise_max_a=60,
                                                             model_score=False), log=None)
    assert r3["model"] is None and "model_rank" not in r3["best"]


def test_job_writes_the_scores(tmp_path):
    """The job on a map file: candidates.json gains the second stage (rows' fields and its own table), the summary its
    best few; the symmetry held is still family 1's (nothing imposed)."""
    import mrcfile
    from celeris import jobs
    from celeris import project as pr
    p = pr.Project(str(tmp_path / "prj"))
    path = str(tmp_path / "helix.mrc")
    with mrcfile.new(path) as m:
        m.set_data(_map().cpu().numpy().astype(np.float32))
        m.voxel_size = APIX
    j = jobs.new_job(p, "HelicalSearch", {}, dict(map_path=path, axis="z", maps=1, rise_min_a=10, rise_max_a=60,
                                                  model_null=8))
    s = jobs.registry()["HelicalSearch"].run(p, j, log=lambda *a: None)
    j = p.job(j.id)
    d = json.load(open(j.find("candidates.json"), encoding="utf-8"))
    assert d["model"] and d["model"]["ranked"][0]["model_rank"] == 1
    assert "mock_z" in d["rows"][0] and "model_rank" in d["rows"][0]
    assert s["model"]["ranked"] and abs(s["rise_a"] - RISE) < 0.1


def test_translation_control_flags_a_map_without_subunits():
    """A map that does not change along z (rods parallel to the axis: no subunits resolved about it): every screw's
    best is a stack without twist, the translation control scores as well, and the search says so."""
    dev = gpu.default()
    zr = (-B * APIX / 2, B * APIX / 2)
    rod = np.array([[60.0, 0.0, 0.0], [40.0, 50.0, 0.0], [-55.0, 20.0, 0.0]])
    v = hx.points_to_map(hx.helix_points(2.0, 0.0, rod, zr, "C1"), B, APIX, SIG, dev=dev)
    s = hs.HelicalSearchSettings(axis="z", rise_min_a=10, rise_max_a=60, model_null=12)
    r = hs.helical_search(v, APIX, s, halves=_halves(v, 1.0), log=None)
    m = r["model"]
    assert m["control"]["above"] < 1.0, (m["control"], m["ranked"][0])
    assert any("changes little along its axis" in w for w in r["warnings"]), r["warnings"]


def test_point_group_search_keeps_a_c1_helix_near_cn():
    """A C1 helix with 11.85 subunits per turn and a rise under the blobs' size passes the Cn test (detected C11):
    the C1 search beside it joins the second stage, whose half maps rank the C1 screw first and warn; the first
    stage's family 1 is left as it is (nothing imposed)."""
    v = _map(5.0, -30.37, sym="C1")
    s = hs.HelicalSearchSettings(axis="z", rise_min_a=2, rise_max_a=30, model_null=12)
    r = hs.helical_search(v, APIX, s, halves=_halves(v, 1.0), log=None)
    assert r["n"] > 1, r["cn"]                                       # the trap itself
    b = r["model"]["ranked"][0]
    assert b["sym"] == "C1" and abs(b["rise_a"] - 5.0) < 0.05 and abs(b["twist_deg"] + 30.37) < 0.3, b
    assert any("passes the C" in w and "point group C1" in w for w in r["warnings"]), r["warnings"]
    assert r["sym"] == f"C{r['n']}"                                  # family 1 untouched
    d = hs.model_data(r["model"])
    assert d["ranked"][0]["sym"] == "C1"


@pytest.mark.parametrize("sym,twist", [("C3", 60.0), ("C4", 40.0)])
def test_point_group_search_keeps_a_true_cn(sym, twist):
    """A true C3 / C4 helix: detected, its Cn screw first in the second stage above every C1 screw, no warning."""
    v = _map(RISE, twist, sym=sym)
    s = hs.HelicalSearchSettings(axis="z", rise_min_a=10, rise_max_a=60, model_null=12)
    r = hs.helical_search(v, APIX, s, halves=_halves(v, 0.3), log=None)
    assert r["sym"] == sym, (r["sym"], r["cn"])
    b = r["model"]["ranked"][0]
    assert b["sym"] == sym and abs(b["rise_a"] - RISE) < 0.1, b
    assert any(c["sym"] == "C1" for c in r["model"]["ranked"])      # the C1 search was scored beside it
    assert not any("point group" in w or "C1 screw" in w for w in r["warnings"]), r["warnings"]


def test_second_stage_never_fails_the_search(noisy, monkeypatch):
    """An error inside the second stage leaves the first stage's result, with a warning."""
    v, (h1, h2) = noisy
    def boom(*a, **k):
        raise KeyError("a bug in the second stage")
    monkeypatch.setattr(hm, "second_stage", boom)
    r = hs.helical_search(v, APIX, hs.HelicalSearchSettings(axis="z", rise_min_a=10, rise_max_a=60, model_null=8),
                          halves=[h1, h2], log=None)
    assert abs(r["best"]["rise_a"] - RISE) < 0.1 and r["model"] is None
    assert any("second stage" in w or "model scores" in w for w in r["warnings"]), r["warnings"]


def test_point_group_note_and_json_safety():
    """A C1 screw ranked first beside a detected D2 says D2; non-finite scores are None in the page's file; a row
    takes the scores of its own pool screw before a neighbour's within the correlation peak."""
    null = dict(cv=dict(mean=0.0, sd=0.05, p95=0.1, max=0.12, n=8), mock=dict(mean=0.0, sd=0.05, p95=0.1, max=0.1, n=8))
    ranked = [dict(rise_a=5.0, twist_deg=-30.0, n=1, sym="C1", cv_cc=0.40, cv_z=8.0, model_rank=1),
              dict(rise_a=60.0, twist_deg=10.0, n=2, sym="C2", cv_cc=0.39, cv_z=7.8, model_rank=2),
              dict(rise_a=60.2, twist_deg=10.05, n=2, sym="C2", cv_cc=0.30, cv_z=6.0, model_rank=3),
              dict(rise_a=900.0, twist_deg=1.0, n=2, sym="C2", cv_cc=float("nan"), model_rank=4)]
    model = dict(ranked=ranked, null=null, null_by_group={"C1": null, "C2": null}, identity=0.1, control=None,
                 mock={}, lines=[], fourier=[], null_screws=[], seconds=1.0, seconds_per_candidate=0.1, notes=[])
    w = hs.point_group_warnings(model, 2, dihedral=True)
    assert len(w) == 1 and "detected D2" in w[0], w
    d = hs.model_data(model)
    txt = json.dumps(d, allow_nan=False)
    assert "NaN" not in txt and d["ranked"][3]["cv_cc"] is None
    rows = [dict(rise_a=60.2, twist_deg=10.05), dict(rise_a=60.0, twist_deg=10.0)]
    hs.annotate_rows(rows, model, 2, 1.0, 1.0)
    assert rows[0]["model_rank"] == 3 and rows[1]["model_rank"] == 2

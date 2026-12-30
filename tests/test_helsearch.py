# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical symmetry search (helsearch.py) on phantoms (Gaussian blobs on a helix of known symmetry): the best family's
generator is the truth for a 22 A / 60 deg helix, an amyloid-like 4.75 A / -1 deg stack and a C3 and a D2 helix;
multiples and too-fine lattices are grouped into families with the generator first; a tilted, off-centre map has its
axis found; the HelicalSearch job writes the symmetrised map (a map job) and offers a helical refinement with it.

    pytest -q tests/test_helsearch.py        (CPU: CELERIS_DEVICE=cpu, ~1-2 min)
"""
import json
import math

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import helical as hx
from celeris import helsearch as hs

UNIT = np.array([[60.0, 0.0, 0.0], [70.0, 15.0, 8.0], [45.0, -10.0, -5.0]])
CASES = {
    "22/60": dict(rise=22.0, twist=60.0, sym="C1", b=96, apix=4.0, sig=4.0, unit=UNIT, s=dict(rise_min_a=10, rise_max_a=60)),
    "4.75/-1": dict(rise=4.75, twist=-1.0, sym="C1", b=96, apix=1.2, sig=2.0,
                    unit=np.array([[12.0, 0.0, 0.0], [20.0, 6.0, 1.0], [6.0, -9.0, -1.0], [28.0, -4.0, 0.5]]),
                    s=dict(rise_min_a=3.0, rise_max_a=10.0, twist_min_deg=-10.0, twist_max_deg=10.0)),
    "22/60 C3": dict(rise=22.0, twist=60.0, sym="C3", b=96, apix=4.0, sig=4.0, unit=UNIT, s=dict(rise_min_a=10, rise_max_a=60)),
    "22/60 D2": dict(rise=22.0, twist=60.0, sym="D2", b=96, apix=4.0, sig=4.0,
                     unit=np.array([[60.0, 0.0, 10.0], [70.0, 15.0, 18.0], [45.0, -10.0, 5.0]]),
                     s=dict(rise_min_a=10, rise_max_a=60)),
}


def _map(c):
    pts = hx.helix_points(c["rise"], c["twist"], c["unit"], (-c["b"] * c["apix"] / 2, c["b"] * c["apix"] / 2), c["sym"])
    return hx.points_to_map(pts, c["b"], c["apix"], c["sig"], dev=gpu.default())


def _same_twist(a, b, n):
    return abs(hs._wrapn(a - b, n)) < 0.05


@pytest.mark.parametrize("name", list(CASES))
def test_search_finds_the_generator(name):
    c = CASES[name]
    r = hs.helical_search(_map(c), c["apix"], hs.HelicalSearchSettings(axis="z", point_group=c["sym"], **c["s"]),
                          log=None)
    best = r["best"]
    n = hx.parse_point_group(c["sym"])[0]
    assert r["sym"] == c["sym"], (r["sym"], r["dihedral"])
    assert abs(best["rise_a"] - c["rise"]) < 0.005 * c["rise"] and _same_twist(best["twist_deg"], c["twist"], n), best
    assert best["family"] == 1 and best["role"] == "generator" and best["coverage"] > 0.95 and best["peaks"] > 0.95
    assert best["symmetry_cc"] > 0.99                      # the symmetrised map is the map
    assert best["handedness"] == ("right" if c["twist"] > 0 else "left")
    assert best["layer_line_pct"] < 10                    # the layer lines agree (|twist|, one side view)


def test_families_group_multiples_and_fine_lattices():
    c = CASES["22/60"]
    r = hs.helical_search(_map(c), c["apix"], hs.HelicalSearchSettings(axis="z", **c["s"]), log=None)
    fam1 = [x for x in r["rows"] if x["family"] == 1]
    assert fam1[0]["role"] == "generator"
    # 2 x the generator (44 A, 120 deg) is listed as a member of family 1, not as a family of its own
    two = [x for x in fam1 if x["multiple"] == 2]
    assert two and abs(two[0]["rise_a"] - 44.0) < 0.3 and abs(hs._wrapn(two[0]["twist_deg"] - 120.0, 1)) < 0.5
    # a finer lattice (11 A, 30 deg: every 2nd step is the helix) ranks below, with a note saying so
    # (the two screws whose 2nd step is the helix: (60 + 360 j) / 2 = 30 or -150 deg; other 11 A screws are near-misses)
    fine = [x for x in r["rows"] if abs(x["rise_a"] - 11.0) < 0.2 and x["role"] == "generator"
            and abs(hs._wrapn(2 * x["twist_deg"] - 60.0, 1)) < 1.0]
    assert fine and all(x["family"] > 1 and "finer lattice than family 1" in x["note"] for x in fine)
    assert all(x["rank_score"] < 0.6 * fam1[0]["rank_score"] for x in fine)


def test_families_logic():
    """families() on hand-made candidates: the generator found after its multiple takes over the family."""
    g = dict(rise_a=1.4, twist_deg=-22.0, score=0.20, coverage=1.0, peaks=1.0, k_max=150)
    m16 = dict(rise_a=22.4, twist_deg=float(hs._wrapn(-22.0 * 16, 1)), score=0.24, coverage=1.0, peaks=1.0, k_max=9)
    half = dict(rise_a=0.7, twist_deg=-11.0, score=0.16, coverage=1.0, peaks=0.54, k_max=300)
    other = dict(rise_a=17.2, twist_deg=90.0, score=0.24, coverage=0.3, peaks=1.0, k_max=12)
    for x in (g, m16, half, other):
        x["rank"] = x["score"] * x["coverage"] * x["peaks"]
    m16["rank"] = 0.30                                    # a multiple ranked first (e.g. found by the landscape)
    cands = sorted([g, m16, half, other], key=lambda x: -x["rank"])
    fams = hs.families(cands, 1, 1.8, 2.6)
    assert fams[0]["generator"] is g and m16 in fams[0]["members"] and m16["multiple"] == 16
    assert half["family"] > 1 and "finer lattice" in half["note"]
    assert other["family"] > 1


def test_axis_found_on_a_tilted_map():
    c = CASES["22/60"]
    v = _map(c)
    R = hx._rxy(6.0, -4.0, v.device)
    v = hx.moved_map(v, R, torch.tensor([2.0, -1.5, 0.0], device=v.device))
    r = hs.helical_search(v, c["apix"], hs.HelicalSearchSettings(axis="auto", **c["s"]), log=None)
    b = r["best"]
    assert abs(b["rise_a"] - 22.0) < 0.15 and abs(b["twist_deg"] - 60.0) < 0.3, b
    assert 5.0 < r["axis"]["tilt_deg"] < 9.5 and b["symmetry_cc"] > 0.9, (r["axis"], b)


def test_dihedral_frame_found():
    """A D2 helix turned about z and moved along it: the 2-fold axis is found and put on x at z = 0."""
    c = CASES["22/60 D2"]
    v = _map(c)
    Rz = hs._rz_matrix(25.0, v.device)
    v = hx.moved_map(v, Rz, torch.tensor([0.0, 0.0, 0.75], device=v.device))      # 3 A along z
    r = hs.helical_search(v, c["apix"], hs.HelicalSearchSettings(axis="z", point_group="D2", **c["s"]), log=None)
    # turned by -25 deg and moved by -3 A: the 2-fold axes at -25 + 90 m (+ 30 deg per 11 A, half a screw step)
    d = r["dihedral"]
    assert r["sym"] == "D2" and d["cc"] > 0.9, d
    assert abs(hs._wrapn(d["phi0_deg"] - (-25.0 + 30.0), 2)) < 1.5 and abs(d["z0_a"] - 8.0) < 0.5, d
    assert r["best"]["symmetry_cc"] > 0.95, r["best"]


def test_helical_search_job(tmp_path):
    """The job on a map file and on a map job: map.mrc (the symmetrised map, read by other jobs as a map job),
    the input on the helical frame, the candidate table and figures; the next step is a helical refinement."""
    import mrcfile
    from celeris import jobinputs, jobs, uimeta, voltools
    from celeris import project as pr
    c = CASES["22/60 C3"]
    p = pr.Project(str(tmp_path / "prj"))
    path = str(tmp_path / "helix.mrc")
    with mrcfile.new(path) as m:
        m.set_data(_map(c).cpu().numpy().astype(np.float32))
        m.voxel_size = c["apix"]
    j = jobs.new_job(p, "HelicalSearch", {}, dict(map_path=path, axis="z", maps=2, point_group="C3", **c["s"]))
    s = jobs.registry()["HelicalSearch"].run(p, j, log=lambda *a: None)
    j = p.job(j.id)
    for f in ("map.mrc", "aligned.mrc", "family02_map.mrc", "candidates.json", "landscape.png", "layer_lines.png",
              "lags.png", "map_views.png"):
        assert j.find(f), f
    assert abs(s["rise_a"] - 22.0) < 0.1 and abs(s["twist_deg"] - 60.0) < 0.1 and s["helical_sym"] == "C3", s
    d = json.load(open(j.find("candidates.json"), encoding="utf-8"))
    assert d["rows"][0]["map"] == 1 and d["maps"]["1"] == "map.mrc" and d["landscape"]["values"]
    assert "HelicalSearch" in uimeta.MAP_JOBS and voltools.job_maps(p, j.id)["map"].shape == (96, 96, 96)
    assert "map" in jobinputs.type_holds("HelicalSearch")
    sug = jobinputs.suggest_next(p, j.id)
    ref = [x for x in sug if x["type"] == "Refine3D"]
    assert ref and ref[0]["settings"]["helical_rise_a"] == s["rise_a"] and ref[0]["settings"]["helical_sym"] == "C3"
    assert ref[0]["inputs"] == {"reference": j.id, "helix": j.id}
    # a second search on the first one's map (a map job input)
    j2 = jobs.new_job(p, "HelicalSearch", {"map": j.id}, dict(axis="z", maps=1, halves=False, **c["s"]))
    s2 = jobs.registry()["HelicalSearch"].run(p, j2, log=lambda *a: None)
    assert abs(s2["rise_a"] - 22.0) < 0.1 and s2["symmetry_cc"] > 0.99
    assert jobs.registry()["HelicalSearch"].key(s2).startswith("22.0")


def test_a_lattice_the_map_does_not_resolve_is_warned_about():
    """A map low-passed past its lattice's nearest subunits (4.8 A / 179.4 deg, 9.6 A apart, at 10.6 A) is a
    continuous ridge to the search: whatever comes out best, the result says the map does not determine it. A fine
    rise on a map that resolves the lattice (TMV: 1.4 A on a 4 A map, subunits 20 A apart) is not warned about."""
    c = dict(rise=4.8, twist=179.4, sym="C1", b=128, apix=1.2, sig=1.3,
             unit=np.array([[20.0, 0.0, 0.0], [28.0, 6.0, 0.5], [12.0, -5.0, -0.4], [34.0, -9.0, 0.3]]))
    v = _map(c)
    st = dict(rise_min_a=2.0, rise_max_a=20.0, axis="z", model_score=False, maps=1)
    r = hs.helical_search(v, c["apix"], hs.HelicalSearchSettings(lowpass_a=10.56, **st), log=None)
    b = r["best"]
    right = abs(b["rise_a"] - 4.8) < 0.05 and _same_twist(b["twist_deg"], 179.4, 1)
    assert right or any("does not resolve" in w for w in r["warnings"]), (b["rise_a"], b["twist_deg"], r["warnings"])
    r = hs.helical_search(v, c["apix"], hs.HelicalSearchSettings(lowpass_a=4.0, **st), log=None)
    b = r["best"]
    assert abs(b["rise_a"] - 4.8) < 0.05 and _same_twist(b["twist_deg"], 179.4, 1)
    assert not any("does not resolve" in w for w in r["warnings"]), r["warnings"]
    # the rule itself
    assert hs.unresolved_warnings(dict(rise_a=2.0, twist_deg=-0.25), 2, 43.0, 10.56)
    assert not hs.unresolved_warnings(dict(rise_a=1.408, twist_deg=22.03), 1, 90.0, 4.0)       # TMV on a 4 A map
    assert not hs.unresolved_warnings(dict(rise_a=22.41, twist_deg=-7.56), 1, 90.0, 8.0)       # its 16-subunit point
    assert not hs.unresolved_warnings(dict(rise_a=2.0, twist_deg=-0.25), 2, 43.0, 0.0)         # resolution not known


def test_translation_like_best_is_warned_about():
    """A best screw that is nearly a translation (TMV's 16-subunit lattice point) with room for finer lattices in the
    window carries the caveat; a generator with a real twist, a window without room and a given axis do not."""
    ax = dict(mode="auto", sub_multiples=dict(scored=252, frames=0))
    w = hs.translation_warnings(dict(rise_a=22.5, twist_deg=-7.5), 1, 1.0, ax)
    assert w and "nearly a translation" in w[0] and "252" in w[0]
    assert not hs.translation_warnings(dict(rise_a=1.408, twist_deg=22.03), 1, 1.0, ax)
    assert not hs.translation_warnings(dict(rise_a=22.0, twist_deg=60.0), 1, 1.0, ax)
    assert not hs.translation_warnings(dict(rise_a=4.75, twist_deg=-1.0), 1, 3.0, ax)       # no finer rise in the window
    assert not hs.translation_warnings(dict(rise_a=22.5, twist_deg=-7.5), 1, 1.0, dict(mode="z"))
    assert hs.translation_warnings(dict(rise_a=22.5, twist_deg=127.5), 3, 1.0, ax)          # C3: 127.5 = 7.5 mod 120
    assert not hs.translation_warnings(dict(rise_a=22.5, twist_deg=40.0), 3, 1.0, ax)


def test_fine_lattice_found_on_a_tilted_map():
    """A wide helix with a fine rise (1.408 A / 22.03 deg, 16.3 subunits per turn, radius 70 A in a 160 A box), its
    axis 7 deg off z: the passes used to settle on the 16-subunit lattice point (22.5 A / -7.5 deg), whose symmetry
    correlation leaves the axis 2.5 deg off, where the fine lattice is blurred. With the polished alignment and the
    sub-multiples' own axes the generator comes first and the axis is the helix's. (GPU: ~1 min; minutes on a CPU.)"""
    if not gpu.is_gpu(gpu.default()):
        pytest.skip("box 160 with a 1.4 A rise: a GPU test")
    unit = np.array([[60.0, 0.0, 0.0], [45.0, 9.0, 2.0], [30.0, -6.0, -3.0], [70.0, 4.0, 1.0]])
    b, apix, rise, twist = 160, 1.0, 1.408, 22.03
    pts = hx.helix_points(rise, twist, unit, (-b * apix, b * apix), "C1")
    R = hx._rxy(6.0, -4.0, torch.device("cpu")).numpy().astype(np.float64)
    v = hx.points_to_map(pts @ R.T + np.array([1.5, -1.0, 0.0]), b, apix, 0.9, dev=gpu.default())   # no interpolation
    r = hs.helical_search(v, apix, hs.HelicalSearchSettings(axis="auto", model_score=False, rise_min_a=1.0,
                                                            rise_max_a=30.0, maps=1), log=None)
    g = r["best"]
    assert abs(g["rise_a"] - rise) < 0.01 and _same_twist(g["twist_deg"], twist, 1), (g["rise_a"], g["twist_deg"])
    ax = np.asarray(r["axis"]["R"], np.float64)[:, 2]
    err = np.degrees(np.arccos(min(1.0, abs(float(ax @ (R @ np.array([0.0, 0.0, 1.0])))))))
    assert err < 0.3, err
    assert hx.symmetry_cc(r["aligned"], apix, rise, twist) > 0.98
    assert not any("nearly a translation" in w for w in r["warnings"])


def test_candidates_json_is_strict_when_no_layer_line_grid_scores(tmp_path, monkeypatch):
    """A twist window narrower than the layer-line comparison grid's first step (0.05 deg) leaves that grid with no
    scored point: the share of it above each candidate was the mean of nothing (NaN), written as a bare NaN the
    dashboard's JSON parser refuses (the panel lost). It is null now, and the file is strict JSON."""
    import mrcfile
    from celeris import jobs
    from celeris import project as pr
    real, calls = hx.layer_line_scores, []

    def none_on_the_grid(ll, rises, twists, **kw):
        gs, gn = real(ll, rises, twists, **kw)
        calls.append(1)
        return (gs, np.zeros_like(gn)) if len(calls) == 1 and gs is not None else (gs, gn)
    monkeypatch.setattr(hx, "layer_line_scores", none_on_the_grid)
    c = CASES["22/60"]
    p = pr.Project(str(tmp_path / "prj"))
    path = str(tmp_path / "helix.mrc")
    with mrcfile.new(path) as m:
        m.set_data(_map(c).cpu().numpy().astype(np.float32))
        m.voxel_size = c["apix"]
    j = jobs.new_job(p, "HelicalSearch", {}, dict(map_path=path, axis="z", maps=1, halves=False, **c["s"]))
    jobs.registry()["HelicalSearch"].run(p, j, log=lambda *a: None)

    def refuse(x):
        raise ValueError(f"not JSON: {x}")
    with open(p.job(j.id).find("candidates.json"), encoding="utf-8") as fh:
        d = json.load(fh, parse_constant=refuse)
    assert calls and all(r.get("layer_line_pct") is None for r in d["rows"] if "layer_line_score" in r)


def test_a_search_maps_point_group_is_read_by_map_readers(tmp_path):
    """A finished HelicalSearch writes its symmetrised map's point group as helical_sym. voltools.map_symmetry (FitModel
    sym auto, ModelFromSequence) read only sym, so a C3 or D2 search map was docked in C1 with its screw."""
    from celeris import voltools
    from celeris import project as pr
    p = pr.Project(str(tmp_path / "prj"))
    j = p.new_job("HelicalSearch", {}, [], "s")
    p.set_status(j, "finished", dict(rise_a=22.0, twist_deg=60.0, helical_sym="D2"))
    assert voltools.map_symmetry(p, p.job(j.id)) == "D2"


def test_candidates_json_is_never_left_half_written(tmp_path):
    """candidates.json (the job page polls it while the job writes): a write that fails part way (a value json cannot
    write, as a full disk would stop it) leaves the earlier file as it was and no temporary file; a write that ends
    replaces it whole."""
    p = tmp_path / "candidates.json"
    hs.write_candidates(str(p), dict(rows=[dict(rise_a=1.0)]))
    before = p.read_text(encoding="utf-8")
    with pytest.raises(TypeError):
        hs.write_candidates(str(p), dict(rows=[dict(rise_a=2.0)], bad=object()))
    assert p.read_text(encoding="utf-8") == before and json.loads(before)["rows"][0]["rise_a"] == 1.0
    assert [f.name for f in tmp_path.iterdir()] == ["candidates.json"]
    hs.write_candidates(str(p), dict(rows=[dict(rise_a=float("nan"))]))
    assert json.loads(p.read_text(encoding="utf-8")) == dict(rows=[dict(rise_a=None)])


def test_twist_window_of_a_cn_helix_is_taken_modulo_its_rotation():
    """A C6 helix of 9 A / 50 deg (the same screw as -10 deg, twist being defined modulo 60 deg) searched with the
    point group stated and a window about the published twist: 40 .. 60 deg was cut to the Cn range, came out empty
    and raised in torch.arange; 20 .. 100 deg became 20 .. 30 deg and returned 27 A / 30 deg without the helix."""
    from celeris import helsearch as hs
    assert hs.twist_window((40, 60), 6) == pytest.approx((-10.0, 10.0))
    assert hs.twist_window((20, 100), 6) == pytest.approx((0.0, 30.0))        # (as wide as the circle: all of it)
    assert hs.twist_window((-20, 10), 6) == pytest.approx((-5.0, 15.0))       # (inside the Cn range: itself)
    assert hs.twist_window((-180, 180), 1) == pytest.approx((0.0, 180.0))
    assert hs.in_twist_window(-25.0, hs.twist_window((20, 40), 6), 6)         # (35 deg = -25 deg modulo 60)
    assert not hs.in_twist_window(0.0, hs.twist_window((20, 40), 6), 6)
    dev = torch.device("cpu")
    R = 22.0
    unit = np.array([[R, 0, 0], [0.7 * R, 0.27 * R, 1.5], [1.2 * R, -0.18 * R, -1.0], [0.85 * R, 0.14 * R, 3.0]])
    v = hx.points_to_map(hx.helix_points(9.0, 50.0, unit, (-128.0, 128.0), "C6"), 64, 2.0, 2.0, dev=dev)
    for lo, hi in ((40, 60), (20, 100)):
        r = hs.helical_search(v, 2.0, hs.HelicalSearchSettings(axis="z", rise_min_a=4, rise_max_a=30, model_score=False,
                                                               point_group="C6", twist_min_deg=lo, twist_max_deg=hi),
                              log=None, dev=dev)
        assert abs(r["best"]["rise_a"] - 9.0) < 0.1 and abs(r["best"]["twist_deg"] + 10.0) < 0.2, (lo, hi, r["best"])


@pytest.mark.parametrize("name", ["22/60 C3", "22/60 D2"])
def test_the_point_group_is_the_stated_one_never_read_from_the_map(name):
    """Symmetry is stated by the user: a map that holds C3 (or D2) searched without a stated group is searched in C1 -
    no Cn is taken from its rotation correlation, no 2-fold from the flipped copy - and the result names C1."""
    c = CASES[name]
    assert hs.HelicalSearchSettings().point_group == "C1" and not hasattr(hs.HelicalSearchSettings(), "cn_max")
    r = hs.helical_search(_map(c), c["apix"], hs.HelicalSearchSettings(axis="z", model_score=False, **c["s"]),
                          log=None)
    assert r["sym"] == "C1" and r["n"] == 1 and r["dihedral"] is None, (r["sym"], r["n"], r["dihedral"])
    assert {x["sym"] for x in r["rows"]} == {"C1"}
    assert "cn" not in r and "cn_threshold" not in r


def test_a_search_of_the_point_group_is_refused_with_what_to_state():
    """ "search" / "auto" in point_group (a saved setting, a script) are refused by the settings check of all four
    helical symmetry jobs and by the search itself, in one sentence that says to state the group."""
    from celeris import helindexjob, helscanjob, helsymjob, jobspec
    for cls in (hs.HelicalSearchSettings, helsymjob.HelicalSymmetrySettings, helindexjob.HelicalIndexSettings,
                helscanjob.HelicalScanSettings):
        assert cls().point_group == "C1"
        for word in ("search", "auto", "Search"):
            with pytest.raises(ValueError, match="point_group: the point group about the helical axis is not "
                                                 "searched: state it in point_group") as e:
                jobspec.coerce(cls, {"point_group": word})
            assert str(e.value).count(". ") == 0                     # one sentence
        assert jobspec.coerce(cls, {"point_group": "d 3"})["point_group"] == "D3"
        assert jobspec.coerce(cls, {"point_group": "c1"})["point_group"] == "C1"
        with pytest.raises(ValueError, match="unknown settings"):
            jobspec.coerce(cls, {"cn_max": 6})
        with pytest.raises(ValueError, match="not a point group"):
            jobspec.coerce(cls, {"point_group": "T"})
    c = CASES["22/60"]
    with pytest.raises(ValueError, match="not searched"):
        hs.helical_search(_map(c), c["apix"], hs.HelicalSearchSettings(axis="z", point_group="search", **c["s"]),
                          log=None)
    assert not hasattr(hs, "detect_cn") and not hasattr(hs, "point_group_warnings")

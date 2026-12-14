# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Candidate helical symmetries decided by trials (Refine3D helical_candidates: jobs.helical_candidates_of,
choose_candidate, trial_rows, wrong_screw_warning) and the search's route to them (helsearch.is_translation,
coarse_operator, plan_then, trial_candidates). CPU-quick: no refinement runs here (the trials themselves:
tests/test_helical_refine.py::test_candidate_choice_between_same_pitch_lattices)."""
import numpy as np
import pandas as pd
import pytest

from celeris import diagnostics as dg
from celeris import helsearch as hs
from celeris import jobs as J

# TMV's layer-line index (13,186 segments of EMPIAR-13339): the 50 / 3 lattice before the true 49 / 3 one
INDEX = [dict(rise_a=1.3696, twist_deg=21.6043, sym="C1"), dict(rise_a=1.3985, twist_deg=22.0401, sym="C1"),
         dict(rise_a=1.4882, twist_deg=23.473, sym="C1")]
# the correlation peaks of an 8 A symmetry-free map of it whose search returned 11.45 A / 0.02 deg: translations only
TRANSLATIONS = dict(z_a=[69.07, 23.28, 45.71, 11.14, 34.49], phi_deg=[0.0, 0.33, 0.0, 1.0, 0.0],
                    c=[0.84, 0.663, 0.644, 0.542, 0.514])
BEST = dict(rise_a=11.4462, twist_deg=0.0185, sym="C1")


def test_candidates_text():
    c = J.helical_candidates_of("1.3696 / 21.6043; 1.3985/22.0401/C1\n1.4882, 23.473")
    assert [(x["rise_a"], x["twist_deg"], x["sym"]) for x in c] == [(1.3696, 21.6043, "C1"), (1.3985, 22.0401, "C1"),
                                                                    (1.4882, 23.473, "C1")]
    # the job's own symmetry first, once; the other hand of a candidate is the same lattice start
    c = J.helical_candidates_of("1.3985 / -22.0401; 4.75 / -1.1 / c2", dict(rise_a=1.3985, twist_deg=22.0401, sym="C1"))
    assert [(x["rise_a"], x["sym"]) for x in c] == [(1.3985, "C1"), (4.75, "C2")]
    assert J.helical_candidates_of("") == []
    for bad in ("1.4", "a / b", "0 / 20", "-2 / 20"):
        with pytest.raises(ValueError, match="helical_candidates"):
            J.helical_candidates_of(bad)


def test_the_best_fitting_candidate_goes_on_not_the_resolution():
    # (TMV's trials: 5,000 of 13,163 segments, every one at 3.7 A)
    rows = [dict(rise_a=1.3696, twist_deg=21.6, cfar=0.91, fit=0.2813, resolution_a=3.7),
            dict(rise_a=1.3985, twist_deg=22.04, cfar=0.94, fit=0.3091, resolution_a=3.7),
            dict(rise_a=1.4882, twist_deg=23.47, cfar=0.83, fit=0.2806, resolution_a=3.7)]
    assert J.choose_candidate(rows) == (1, [])
    rows[0]["cfar"] = 0.99                                  # an even map does not outvote a clearly better fit
    assert J.choose_candidate(rows) == (1, [])
    # fits alike (MAVS's trials): the order given stands, whichever is a hair ahead, and the job says so
    rows = [dict(rise_a=5.0188, twist_deg=101.3, cfar=None, fit=0.1861), dict(rise_a=7.2914, twist_deg=147.2, cfar=None,
                                                                             fit=0.1863)]
    k, w = J.choose_candidate(rows)
    assert k == 0 and len(w) == 1 and "do not decide" in w[0] and "7.2914" in w[0]
    rows[0]["failed"] = "RuntimeError: x"                   # a failed trial is never chosen
    assert J.choose_candidate(rows) == (1, [])
    with pytest.raises(ValueError, match="every candidate"):
        J.choose_candidate([dict(failed="x"), dict(failed="y")])


def test_trial_rows_are_whole_filaments():
    g = np.random.default_rng(0)
    fil = np.repeat(np.arange(200), g.integers(5, 40, 200))
    parts = pd.DataFrame(dict(celMovie=fil // 10, rlnHelicalTubeID=fil % 10))
    img = np.arange(len(fil))
    assert len(J.trial_rows(img, parts, 0)) == len(fil) and len(J.trial_rows(img, parts, 10 ** 6)) == len(fil)
    r = J.trial_rows(img, parts, 1000, seed=1)
    assert 1000 <= len(r) <= 1040 and np.all(np.diff(r) > 0)
    took = set(fil[r])
    assert all((fil == f).sum() == (fil[r] == f).sum() for f in took)        # every filament whole
    assert not np.array_equal(r, J.trial_rows(img, parts, 1000, seed=2))
    assert len(J.trial_rows(img, pd.DataFrame(dict(x=img)), 300)) == 300        # no filament columns: random rows


def test_a_translation_is_not_a_coarse_operator():
    assert hs.is_translation(0.33) and hs.is_translation(359.0) and not hs.is_translation(7.38)
    assert hs.is_translation(60.5, n=6) and not hs.is_translation(30.0, n=6)        # C6: a turn by 60 deg is none
    # only translations in the map: no operator, with the index (strict or preferred) or without it
    for kw in (dict(index_cands=INDEX), dict(prefer=INDEX), {}):
        assert hs.coarse_operator(BEST, 7.65, TRANSLATIONS, 110.0, **kw) is None
    # a 16-subunit screw among them is taken though the translations are stronger; with the index it is on its lattice
    pk = dict(z_a=TRANSLATIONS["z_a"] + [22.41, 26.0], phi_deg=TRANSLATIONS["phi_deg"] + [7.38, 40.0],
              c=TRANSLATIONS["c"] + [0.40, 0.45])
    co = hs.coarse_operator(BEST, 7.65, pk, 110.0, index_cands=INDEX)
    assert (co["rise_a"], co["twist_deg"]) == (22.41, 7.38)
    assert hs.index_multiple(dict(rise_a=22.41, twist_deg=7.38), INDEX[1:2]) == 16
    co = hs.coarse_operator(BEST, 7.65, pk, 110.0, prefer=INDEX)            # preferred over a stronger screw off it
    assert co["rise_a"] == 22.41
    co = hs.coarse_operator(BEST, 7.65, pk, 110.0)                          # no index: the strongest screw
    assert co["rise_a"] == 26.0
    # the fallback k x the best candidate still stands for a best that is a screw
    co = hs.coarse_operator(dict(rise_a=1.856, twist_deg=29.18), 7.65, None, 110.0)
    assert co["k"] == 5 and abs(co["rise_a"] - 9.28) < 1e-6
    # ... but not, with an index, for a best on none of its lattices
    assert hs.coarse_operator(dict(rise_a=1.856, twist_deg=29.18), 7.65, None, 110.0, prefer=INDEX) is None


def test_the_route_hands_the_index_lattices_to_trials():
    s = hs.HelicalSearchSettings(then_refine="auto")
    top = dict(INDEX[0], rank=1)
    plan = hs.plan_then(s, BEST, 7.65, [], TRANSLATIONS, 110.0, 1, top, INDEX)
    assert plan["kind"] == "lattice" and plan["rise_a"] == 1.3696
    cands = J.helical_candidates_of(plan["candidates"])
    assert [c["rise_a"] for c in cands] == [1.3696, 1.3985, 1.4882] and "trials" in plan["why"]
    # asked for the coarse operator whatever the index says: the same (nothing but translations to refine first)
    plan = hs.plan_then(hs.HelicalSearchSettings(then_refine="coarse_first"), BEST, 7.65, [], TRANSLATIONS, 110.0, 1,
                        top, INDEX)
    assert plan["kind"] == "lattice" and plan.get("candidates")
    # a lattice the user chose is not put to trials
    plan = hs.plan_then(hs.HelicalSearchSettings(then_refine="lattice"), BEST, 7.65, [], TRANSLATIONS, 110.0, 1,
                        dict(INDEX[1], rank=0, chosen=True), INDEX)
    assert plan["kind"] == "lattice" and not plan.get("candidates") and plan["rise_a"] == 1.3985
    # one index lattice: nothing to decide
    assert hs.trial_candidates(top, INDEX[:1]) == ""
    # two index lattices a refinement's own search would join are one start (MAVS's first two)
    mavs = [dict(rise_a=5.0188, twist_deg=101.301, sym="C1"), dict(rise_a=5.0428, twist_deg=101.268, sym="C1"),
            dict(rise_a=7.2914, twist_deg=147.166, sym="C1")]
    assert [c["rise_a"] for c in J.helical_candidates_of(hs.trial_candidates(mavs[0], mavs))] == [5.0188, 7.2914]
    # a screw peak on an index lattice: the coarse operator first, as before
    pk = dict(z_a=[23.28, 22.41], phi_deg=[0.33, 7.38], c=[0.66, 0.40])
    plan = hs.plan_then(s, BEST, 7.65, [], pk, 110.0, 1, top, INDEX)
    assert plan["kind"] == "coarse_first" and plan["rise_a"] == 22.41
    # no index, a map of translations only: refined as found, with a warning that it is no helical symmetry
    plan = hs.plan_then(hs.HelicalSearchSettings(then_refine="coarse_first"), BEST, 7.65, [], TRANSLATIONS, 110.0, 1)
    assert plan["kind"] == "fine" and "translation" in plan["warning"]


def test_a_helical_map_uneven_over_directions_is_warned_about():
    df = dict(status="measured", cfar=0.18, cfar_axis=0.18, noise_null=dict(ratio=6.0))
    w = J.wrong_screw_warning(df)
    assert len(w) == 1 and "may be wrong" in w[0] and "helical_candidates" in w[0]
    assert "other candidates" in J.wrong_screw_warning(df, dict(candidates=dict(table=[{}, {}, {}])))[0]
    assert not J.wrong_screw_warning(dict(status="measured", cfar=0.85, cfar_axis=0.9))
    assert not J.wrong_screw_warning(dict(status="not measured", cfar=None))
    assert not J.wrong_screw_warning(dict(status="measured", cfar=0.3, cfar_axis=0.3,
                                          noise_null=dict(ratio=1.2)))                     # noise alone
    # a low plain cFAR with the cones agreeing about the axis: the side views' anisotropy, no warning
    assert not J.wrong_screw_warning(dict(status="measured", cfar=0.33, cfar_axis=0.85, noise_null=dict(ratio=4.2)))
    assert not J.wrong_screw_warning(None)


def _cones(fn, n=300, shells=40):
    """A directional FSC dict whose cone i falls through 0.5 at shell fn(theta_deg to z, phi_deg) (0.143 about 3.6
    shells later)."""
    from celeris.diagnostics import _hemisphere
    u = _hemisphere(n)
    th = np.degrees(np.arccos(np.clip(np.abs(u[:, 2]), 0, 1)))
    ph = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
    k = np.arange(shells)[None, :]
    kc = np.array([fn(a, b) for a, b in zip(th, ph)], float)[:, None]
    curves = 1.0 / (1.0 + np.exp((k - kc) / 2.0))
    return dict(status="measured", cfar=dg.cfar_of(curves), directions=u, fsc_used=curves, fsc=curves,
                cone_measured=np.ones(n, bool))



def test_cfar_about_axis_reads_the_side_views_falloff_as_even():
    # FSC area falling from the axis to the equator (side views): plain cFAR low, about the axis near 1
    side = _cones(lambda th, ph: 30 - 12 * np.sin(np.radians(th)))
    assert side["cfar"] < 0.4 and dg.cfar_about_axis(side) > 0.85
    # cones at one angle to the axis that disagree (half the azimuths poorer at the equator)
    azim = _cones(lambda th, ph: 30 - 12 * np.sin(np.radians(th)) ** 2 * (np.cos(np.radians(ph)) > 0))
    assert dg.cfar_about_axis(azim) < 0.4
    # the cones along the axis worse than the others
    axial = _cones(lambda th, ph: 18 if th < 15 else 30)
    assert dg.cfar_about_axis(axial) < 0.4 and abs(dg.cfar_about_axis(axial) - axial["cfar"]) < 0.05
    # no direction dependence: both 1; not measured: None
    flat = _cones(lambda th, ph: 25)
    assert dg.cfar_about_axis(flat) == pytest.approx(1.0) and flat["cfar"] == pytest.approx(1.0)
    assert dg.cfar_about_axis(dict(status="not measured", cfar=None)) is None


def _half_maps(noise_w, n=80, seed=0):
    """Two half maps: one signal falling with resolution plus each half's own noise, its power per Fourier voxel
    noise_w(cos of the angle to z, sin of it, azimuth)."""
    g = np.random.default_rng(seed)
    kz = np.fft.fftfreq(n) * n
    Z, Y, X = np.meshgrid(kz, kz, np.arange(n // 2 + 1), indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    c = np.abs(Z) / np.maximum(r, 1e-9)
    w = noise_w(c, np.sqrt(1 - c ** 2), np.arctan2(Y, X))
    S = np.fft.rfftn(g.standard_normal((n,) * 3)) * np.exp(-(r / (0.19 * n)) ** 2)
    return [np.fft.irfftn(S + np.fft.rfftn(g.standard_normal((n,) * 3)) * 0.25 * np.sqrt(w), s=(n,) * 3,
                          axes=(0, 1, 2)).astype(np.float32) for _ in range(2)]


def test_a_right_helical_maps_side_view_anisotropy_is_no_wrong_screw(tmp_path):
    """Side views of a filament: noise power rising as sin^3 of the angle to the axis (SNR highest along it). The plain
    cFAR reads 0.26 beyond the isotropic null - a plain cFAR rule would warn, as on the right MAVS / TMV maps - and the
    cFAR about the axis 0.76: no warning. Noise 6 x stronger in the cones along the axis: warned."""
    h1, h2 = _half_maps(lambda c, s, ph: np.clip(s, 0.05, 1) ** 3)
    d = dg.write_directional_fsc(str(tmp_path), h1, h2, 1.5, None, device="cpu", axis=(0, 0, 1), log=lambda *a: None)
    assert d["status"] == "measured" and d["cfar"] < 0.4 and d["noise_null"]["ratio"] > dg.ANISO_NOISE_RATIO
    assert d["cfar_axis"] > 0.6 and not J.wrong_screw_warning(d)
    # explained by the axis: no preferred-orientation / anisotropy warning of a single-particle map either; the json
    # keeps the cFAR about the axis
    assert not [w for w in d["warnings"] if "anisotropic" in w or "preferred orientation" in w], d["warnings"]
    import json
    assert json.load(open(tmp_path / "fsc_directional.json", encoding="utf-8"))["cfar_axis"] == pytest.approx(d["cfar_axis"], abs=1e-3)
    h1, h2 = _half_maps(lambda c, s, ph: np.where(c > 0.94, 6.0, 1.0), seed=1)
    d = dg.write_directional_fsc(str(tmp_path), h1, h2, 1.5, None, device="cpu", axis=(0, 0, 1), log=lambda *a: None)
    assert d["status"] == "measured" and d["cfar_axis"] < J.HELICAL_CFAR_WARN
    assert len(J.wrong_screw_warning(d)) == 1
    # without an axis (a single-particle map) there is no cFAR about it
    assert "cfar_axis" not in dg.write_directional_fsc(str(tmp_path), h1, h2, 1.5, None, device="cpu",
                                                       log=lambda *a: None)


def test_cfar_about_axis_edge_cases():
    """Any axis direction (sign and length free; the same answer as z on the rotated cones), cones left out by
    cone_measured, non-finite values (a cone with NaN before its crossing is left out, never a NaN result), a zero axis,
    too few cones."""
    side = _cones(lambda th, ph: 30 - 12 * np.sin(np.radians(th)))
    ref = dg.cfar_about_axis(side)
    assert dg.cfar_about_axis(side, axis=(0, 0, -3.0)) == pytest.approx(ref)
    rot = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)          # z -> x
    turned = dict(side, directions=side["directions"] @ rot.T)
    assert dg.cfar_about_axis(turned, axis=(1, 0, 0)) == pytest.approx(ref)
    assert dg.cfar_about_axis(turned, axis=(0, 0, 1)) < 0.6                # about the wrong axis: uneven
    part = dict(side, cone_measured=np.arange(len(side["directions"])) % 3 > 0)
    assert dg.cfar_about_axis(part) > 0.85
    bad = dict(side, fsc_used=side["fsc_used"].copy())
    bad["fsc_used"][5, 3] = np.nan
    v = dg.cfar_about_axis(bad)
    assert v is not None and np.isfinite(v) and v > 0.85
    assert dg.cfar_about_axis(side, axis=(0, 0, 0)) is None
    few = dict(side, cone_measured=np.arange(len(side["directions"])) < dg.AXIS_CFAR_MIN_CONES - 1)
    assert dg.cfar_about_axis(few) is None
    assert dg.cfar_about_axis(dict(side, directions=side["directions"][:0], fsc_used=side["fsc_used"][:0],
                                   cone_measured=np.ones(0, bool))) is None


def test_wrong_screw_warning_fails_closed_and_reads_plainly():
    """No warning from a NaN cFAR about the axis or a NaN / missing noise ratio; the threshold is strict; the text is one
    sentence that names what was measured and what to do."""
    base = dict(status="measured", cfar=0.2)
    assert not J.wrong_screw_warning(dict(base, cfar_axis=float("nan"), noise_null=dict(ratio=5.0)))
    assert not J.wrong_screw_warning(dict(base, cfar_axis=0.2, noise_null=dict(ratio=float("nan"))))
    assert not J.wrong_screw_warning(dict(base, cfar_axis=0.2, noise_null=dict()))
    assert not J.wrong_screw_warning(dict(base, cfar_axis=J.HELICAL_CFAR_WARN, noise_null=dict(ratio=5.0)))
    w = J.wrong_screw_warning(dict(base, cfar_axis=J.HELICAL_CFAR_WARN - 0.01, noise_null=dict(ratio=5.0)))
    assert len(w) == 1 and w[0].count(". ") == 0 and "cFAR about the axis 0.39" in w[0]
    assert "helical_candidates" in w[0] and "known structure" in w[0]

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The FSC bridge rules (maputil.bridge_dip; CPU, seconds). Rule 1 (jobs of earlier versions, kept for them): a dip
below 0.143 right past the randomisation shell k_r, where the mask alone correlates the phase-randomised halves
(f_r >= 0.66), is bridged by a line when the first two measured shells after it are >= 0.143. Rule 2 (default): never
bridged - such a dip flags the mask (maputil.TIGHT_MASK) and the curve returned for every use (the reported
resolution, a refinement's alignment band, FSC and Wiener weights) is the unmasked FSC, the computed masked curve
beside it as secondary; the masked FSC of the halves high-passed at k_r is a diagnostic only.

  - a null case (32^3, 2 A/px, halves 2 + independent noise, seed 33, a mask of 0.25 % of the box):
    rule 1 4.92 A (and a checked bridge alike); rule 2 64 A, and the refinement loop's formulas on its curve give the
    unmasked band (first-below 64 A, not rule 1's 4.57 A) and weights (0 - 0.29 at shells 2 - 8, not 0.85 - 0.98);
  - nulls (no signal past a shared offset / blob, small off-centre masks): rule 1 bridged each to 5.8 - 12.8 A,
    rule 2 uses the unmasked FSC;
  - a signal dip (a lumpy particle cut by a 1.5 % mask): rule 1 bridges it as before, rule 2 flags it;
  - a signal truncated at 8 A (2 A/px) with a 0.4 % mask: rule 1 read 6.74 A, rule 2 not finer than 8 A;
  - jobs keep the rule they were made with (logged; sharpen_in_job also outside the run); reports carry each curve's
    own decision (the reported one, a spherical comparator) with one formatter (maputil.dip_note).
Ground truth on phantoms and real maps was measured separately.

    pytest -q tests/test_fsc_bridge_rule.py
"""
import numpy as np
import pytest
import torch

from celeris import abinitio as ab, fscset
from celeris.maputil import (TIGHT_MASK, bridge_rule, bridge_rule_scope, job_bridge_rule, kgrid3,
                             resolution_from_fsc)

N = 64
APIX = 2.0


def _particle(n=N, seed=0, n_blobs=300, spread=5.0, width=1.5):
    rng = np.random.default_rng(seed)
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((n, n, n))
    for _ in range(n_blobs):
        c = rng.normal(0, spread, 3)
        vol += np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * width ** 2))
    s = torch.as_tensor(vol / vol.std(), dtype=torch.float32)
    return s, (torch.as_tensor(x), torch.as_tensor(y), torch.as_tensor(z))


def _case(kind, seed):
    """Halves and a soft sphere mask off the box centre (seeded centre, radius, edge, noise)."""
    s, (x, y, z) = _particle()
    kk = kgrid3(N, "cpu")
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    c = rng.normal(0, 4, 3)
    rad = float(rng.uniform(5, 10 if kind == "offset" else 11))
    edge = float(rng.choice([1.0, 3.0] if kind == "offset" else [1.0, 2.0, 3.0]))
    sd = 1.0 if kind == "offset" else float(rng.choice([0.5, 1.0, 2.0, 4.0]))
    r = torch.sqrt(((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2).float())
    m = ((rad + edge - r) / edge).clamp(0, 1)
    e1, e2 = sd * torch.randn(s.shape, generator=g), sd * torch.randn(s.shape, generator=g)
    if kind == "offset":                            # the mask alone correlates c m: no signal at all
        return e1 + 2.0, e2 + 2.0, m
    if kind == "blob":                              # shared density with nothing past ~16 A
        b = torch.fft.irfftn(torch.fft.rfftn(s) * torch.exp(-(kk / 4.0) ** 2), s=s.shape)
        b = 3 * b / b.std()
        return b + e1, b + e2, m
    st = torch.fft.irfftn(torch.fft.rfftn(s) * (kk <= 16), s=s.shape)    # truncated at shell 16: 8 A
    st = st / st.std()
    return st + e1, st + e2, m


def _signal():
    s, (x, y, z) = _particle()
    h1 = s + 4.0 * torch.randn(s.shape, generator=torch.Generator().manual_seed(1))
    h2 = s + 4.0 * torch.randn(s.shape, generator=torch.Generator().manual_seed(2))
    m = ((9 + 1.5 - torch.sqrt(((x - 3) ** 2 + y ** 2 + z ** 2).float())) / 1.5).clamp(0, 1)
    return h1, h2, m


def _review_null():
    """The null case: 32^3 at 2 A/px, halves 2 + independent noise (one generator, seed 33), the mask
    clamp(3 - |r - (3, -1, 2)|, 0, 1) in centred coordinates (0.25 % of the box above 0.5)."""
    n = 32
    g = torch.Generator().manual_seed(33)
    e1, e2 = torch.randn((n,) * 3, generator=g), torch.randn((n,) * 3, generator=g)
    o = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(o, o, o, indexing="ij")
    m = (3 - torch.sqrt((x - 3.0) ** 2 + (y + 1.0) ** 2 + (z - 2.0) ** 2)).clamp(0, 1)
    return 2 + e1, 2 + e2, m


def _res(f, box_a=N * APIX):
    return resolution_from_fsc(np.asarray(f), box_a)


def test_review_null_is_not_bridged():
    h1, h2, m = _review_null()
    raw = ab.corrected_masked_fsc(h1, h2, m, bridge=False)
    i1, i2 = {}, {}
    f1 = ab.corrected_masked_fsc(h1, h2, m, bridge=1, info=i1)
    f2 = ab.corrected_masked_fsc(h1, h2, m, info=i2)                    # the default: rule 2
    assert abs(float((m > 0.5).float().mean()) - 0.00247) < 1e-4
    f_un = ab.fsc_maps(h1, h2)
    assert i1["status"] == "bridged" and abs(_res(f1, 64.0) - 4.923) < 0.01      # rule 1: 4.92 A from no signal
    assert i2["status"] == TIGHT_MASK and i2["span"] == i1["span"] and i2["source"] == "unmasked"
    assert torch.allclose(f2, f_un) and _res(f2, 64.0) == 64.0 and _res(raw, 64.0) == 64.0
    assert abs(64.0 / i2["computed_shell"] - _res(raw, 64.0)) < 1e-6    # the masked curve kept as secondary
    assert min(i2["high_passed_fsc"]) > 0.5                             # (the diagnostic would have "confirmed" it)
    assert ab.fsc_info_of(f2)["status"] == TIGHT_MASK                   # the decision travels with the curve


def test_refinement_control_on_the_review_null():
    """The refinement loop's formulas (abinitio.refine_particles: band = first shell below 0.143, FSC weights
    sqrt(2F / (1 + F))) on the curve corrected_masked_fsc returns for the null as a start with its tight mask: rule 2
    gives the unmasked curve's band and weights, never past what that supports; rule 1 widened the band to 4.57 A
    with near-unit weights on noise (measured on this case)."""
    h1, h2, m = _review_null()
    band = lambda f: resolution_from_fsc(np.asarray(f), 64.0, rule="first_below")        # noqa: E731
    wts = lambda f: np.sqrt(np.clip(2 * np.asarray(f) / (1 + np.asarray(f)), 0, 1))      # noqa: E731
    f_un = ab.fsc_maps(h1, h2).numpy()
    with bridge_rule_scope(2):
        f2 = ab.corrected_masked_fsc(h1, h2, m).numpy()
    with bridge_rule_scope(1):
        f1 = ab.corrected_masked_fsc(h1, h2, m).numpy()
    assert band(f2) == band(f_un) == 64.0 and band(f1) < 5.0
    assert (wts(f2)[2:9] <= wts(f_un)[2:9] + 1e-6).all() and wts(f2)[2:9].max() < 0.35 and wts(f1)[2:9].min() > 0.8


NULLS = [("offset", s) for s in (11, 12, 16, 19, 32, 35, 46, 59)] + [("blob", s) for s in (1034, 1097, 1119, 1134)]


@pytest.mark.parametrize("kind,seed", NULLS)
def test_null_halves_are_not_bridged(kind, seed, monkeypatch):
    h1, h2, m = _case(kind, seed)
    i1, i0 = {}, {}
    with monkeypatch.context() as mp:       # rule 1 as it read before abinitio.LEAK_TH's correction (which, on two of
        mp.setenv("CELERIS_FSC_LEAKAGE", "0")   # these nulls, takes back what rule 1 bridged)
        raw = ab.corrected_masked_fsc(h1, h2, m, bridge=False)
        f1 = ab.corrected_masked_fsc(h1, h2, m, bridge=1, info=i1)
    f0 = ab.corrected_masked_fsc(h1, h2, m, info=i0)                    # the default: rule 2
    assert i1["status"] == "bridged" and _res(f1) < 13.0 < _res(raw)     # rule 1 made a resolution from no signal
    assert i0["rule"] == bridge_rule() == 2 and i0["status"] == TIGHT_MASK and i0["source"] == "unmasked"
    assert torch.allclose(f0, ab.fsc_maps(h1, h2)) and _res(f0) > 13.0


def test_signal_dip_is_flagged_not_bridged():
    h1, h2, m = _signal()
    raw = ab.corrected_masked_fsc(h1, h2, m, bridge=False)
    i1, i2 = {}, {}
    f1 = ab.corrected_masked_fsc(h1, h2, m, bridge=1, info=i1)
    f2 = ab.corrected_masked_fsc(h1, h2, m, info=i2)
    assert i1["status"] == "bridged" and _res(f1) < 0.5 * _res(raw)     # rule 1 as before
    assert i2["status"] == TIGHT_MASK and torch.allclose(f2, ab.fsc_maps(h1, h2)) and min(i2["high_passed_fsc"]) > 0.8
    assert abs(N * APIX / i2["computed_shell"] - _res(raw)) < 1e-6


def test_truncated_8A_is_not_over_read(monkeypatch):
    h1, h2, m = _case("trunc", 1084)
    i1, il = {}, {}
    f2 = ab.corrected_masked_fsc(h1, h2, m)
    fl = ab.corrected_masked_fsc(h1, h2, m, bridge=1, info=il)       # rule 1 with abinitio.LEAK_TH's correction
    monkeypatch.setenv("CELERIS_FSC_LEAKAGE", "0")
    f1 = ab.corrected_masked_fsc(h1, h2, m, bridge=1, info=i1)
    assert i1["status"] == "bridged" and _res(f1) < 7.0                  # rule 1: 6.74 A from a signal ending at 8 A
    assert _res(f2) >= 8.0 and _res(fl) >= 8.0, (_res(f2), _res(fl))


def test_jobs_keep_the_rule_they_were_made_with(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    from celeris.project import Project, logged
    prj = Project(str(tmp_path / "p"))
    new = prj.new_job("Refine3D", dict(anneal_iters=0))
    old = prj.new_job("Refine3D", dict(anneal_iters=0))
    one = prj.new_job("Refine3D", dict(anneal_iters=0, fsc_bridge_rule=1))
    with prj._db() as c:                                                 # a job made before the rule was recorded
        c.execute("UPDATE jobs SET params=json_remove(params, '$.fsc_bridge_rule') WHERE id=?", (old.id,))
    assert prj.job(new.id).params["fsc_bridge_rule"] == 2 and "fsc_bridge_rule" not in prj.job(old.id).params
    assert job_bridge_rule(prj.job(old.id).params) == 1 and job_bridge_rule(prj.job(one.id).params) == 1
    h1, h2, m = _case("offset", 12)

    @logged
    def measure(project, job, log=print):
        info = {}
        f = ab.corrected_masked_fsc(h1, h2, m, info=info)
        return _res(f), info["rule"], info["status"]
    r_old, r_one, r_new = (measure(prj, j.id, log=lambda *a: None) for j in (old, one, new))
    assert r_old[1:] == (1, "bridged") == r_one[1:] and r_new[1:] == (2, TIGHT_MASK) and r_old[0] < r_new[0]
    assert r_new[0] == _res(ab.fsc_maps(h1, h2))                        # rule 2: the unmasked FSC's
    assert bridge_rule() == 2                                            # (restored after the run)
    with bridge_rule_scope(1):
        assert _res(ab.corrected_masked_fsc(h1, h2, m)) == r_old[0]


def test_refresh_sharpening_keeps_the_job_rule(tmp_path, monkeypatch):
    """sharpen_in_job (a refinement's own sharpening, also run by refreshdiag.resharpen outside the job's run) computes
    under the job's stored rule: no key or 1 -> rule 1, 2 -> rule 2."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    from celeris import sharpen
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    seen = []
    monkeypatch.setattr(sharpen, "sharpen_maps", lambda *a, **k: seen.append(bridge_rule()) or {})
    for params in (dict(), dict(fsc_bridge_rule=1), dict(fsc_bridge_rule=2)):
        j = prj.new_job("Refine3D", dict(anneal_iters=0, **params))
        if not params:
            with prj._db() as c:
                c.execute("UPDATE jobs SET params=json_remove(params, '$.fsc_bridge_rule') WHERE id=?", (j.id,))
        sharpen.sharpen_in_job(prj, prj.job(j.id))
    assert seen == [1, 1, 2] and bridge_rule() == 2


def test_reports_carry_the_curves_own_decision(monkeypatch):
    from celeris import api
    from celeris.jobreport import _bridge_text
    from celeris.maputil import dip_entry
    from celeris.sharpen import SharpenSettings, postprocess
    h1, h2, m = _case("offset", 12)
    f = ab.corrected_masked_fsc(h1, h2, m)
    # a report given the curve takes its decision from it: no correction made here (would fail if called)
    called = []
    real = ab.corrected_masked_fsc
    monkeypatch.setattr(ab, "corrected_masked_fsc", lambda *a, **k: called.append(k) or real(*a, **k))
    cur = fscset.fsc_set(h1, h2, m, APIX, diameter_a=60.0, corrected=f, bridge_note=True)
    assert cur.pop("_bridge")["status"] == TIGHT_MASK and "_bridge_diagnostic" not in cur
    assert all(k.get("parts") is not True for k in called)              # (the spherical curve's own call only)
    monkeypatch.setattr(ab, "corrected_masked_fsc", real)
    w = fscset.set_warnings(dict(resolution_unmasked_a=9.9), cur, N * APIX, bridge=ab.fsc_info_of(f))
    assert any(x.startswith(TIGHT_MASK) and "unmasked FSC is used and reported (9.90 A)" in x and "(secondary)" in x
               and "looser mask" in x for x in w), w
    e = dip_entry(ab.fsc_info_of(f), N * APIX, 9.9)
    from celeris.maputil import dip_note
    assert _bridge_text(e) == dip_note(e) and e["resolution_masked_corrected_a"] > 0  # (one formatter)
    # a copy keeps it when told (HeteroRefine / MultiBody / elastic: keep_fsc_info)
    assert ab.fsc_info_of(ab.keep_fsc_info(f.clone(), f)) is ab.fsc_info_of(f)
    # postprocess (Sharpen jobs, MCP, api.sharpen_maps) and api.fsc
    r = postprocess(h1.numpy(), h2.numpy(), m.numpy(), APIX, SharpenSettings(), dev=torch.device("cpu"),
                    statistics_only=True)
    assert r["fsc_dip"]["status"] == TIGHT_MASK and r["fsc_dip"]["resolution_unmasked_a"]
    fa = api.fsc(h1.numpy(), h2.numpy(), APIX, mask=m.numpy())
    assert fa.curves.attrs["fsc_dip"]["status"] == TIGHT_MASK and fa.curves.attrs["warnings"][0].startswith(TIGHT_MASK)
    h1, h2, m = _signal()                                               # rule 1 jobs: the bridge note
    with bridge_rule_scope(1):
        f1 = ab.corrected_masked_fsc(h1, h2, m)
    cur = fscset.fsc_set(h1, h2, m, APIX, diameter_a=40.0, corrected=f1, bridge_note=True)
    w = fscset.set_warnings({}, cur, N * APIX, bridge=cur.pop("_bridge"))
    assert any("were bridged" in x for x in w), w


def test_comparator_curve_keeps_its_own_decision(tmp_path):
    """An unflagged reported curve and a flagged comparator (the spherical-mask curve of a 12 A sphere on halves
    with signal and an offset): the report says the comparator's flag, labelled, with its own entry."""
    s, (x, y, z) = _particle()
    g = torch.Generator().manual_seed(5)
    h1 = s * 3 + torch.randn(s.shape, generator=g) + 2
    h2 = s * 3 + torch.randn(s.shape, generator=g) + 2
    big = ((26 - torch.sqrt((x ** 2 + y ** 2 + z ** 2).float())) / 6).clamp(0, 1)
    rep = fscset.report_halves(str(tmp_path), "c_", h1, h2, big, APIX, diameter_a=12.0, directional=False,
                               regularised=False, band_edge=False, log=lambda *a: None)
    assert "fsc_dip" not in rep and rep["fsc_dip_spherical"]["status"] == TIGHT_MASK
    assert any(w.startswith("the spherical-mask curve: " + TIGHT_MASK) for w in rep["warnings"]), rep["warnings"]


# ---- downstream users of the fallback: one support per measurement, never mixed

def test_sharpen_weights_follow_the_unmasked_fallback():
    """sharpen.postprocess: a flagged curve is the unmasked FSC; its FSC 0.5 and weights come from it, not from
    maputil.conditioned on the failed mask's FSC_random (which moved shell 6 from 0.22 to 0.45); the masked corrected
    curve is kept as fsc['corrected_masked'] (its fsc.json)."""
    from celeris.sharpen import SharpenSettings, postprocess
    h1, h2, m = _signal()
    r = postprocess(h1.numpy(), h2.numpy(), m.numpy(), APIX, SharpenSettings(), dev=torch.device("cpu"),
                    statistics_only=True)
    f_un = ab.fsc_maps(h1, h2).numpy()[:len(r["fsc"]["corrected"])]
    assert r["fsc_dip"]["source"] == "unmasked"
    assert np.allclose(r["fsc"]["corrected"], f_un, equal_nan=True) and "corrected_masked" in r["fsc"]
    full = postprocess(h1.numpy(), h2.numpy(), m.numpy(), APIX, SharpenSettings(local_res=False),
                       dev=torch.device("cpu"))
    assert full["resolution_05_a"] == resolution_from_fsc(f_un, N * APIX, 0.5)


def test_density_modification_ratio_on_one_support():
    """denmod.cross_validated: modified halves equal to the input inside the mask and doubled outside it. The input
    curve falls back to unmasked; numerators and denominator are then all unmasked (mixed, shells 6 - 8 read 1.0)."""
    from celeris import denmod
    h1, h2, m = _signal()
    u1, u2 = h1 * m + 2 * h1 * (1 - m), h2 * m + 2 * h2 * (1 - m)
    f12 = ab.corrected_masked_fsc(h1, h2, m)
    assert ab.fsc_info_of(f12)["source"] == "unmasked"
    f1o, f2o, f_cv, f12_cv, sup = denmod.cross_validated(h1, h2, u1, u2, m, f12.double(), True)
    want = [ab.fsc_maps(x, y)[:len(f12)].double() for x, y in ((u1, h2), (u2, h1), (h1, h2))]
    # the mixed ratio this replaces: masked numerators over the unmasked denominator, clamped to 1 at shells 6 - 8
    mixed = (denmod._fsc(u1, h2, m) * denmod._fsc(u2, h1, m) / f12.double().clamp_min(1e-3)).clamp(-1, 1)
    assert float(mixed[6:9].max()) > 0.99 and bool((mixed[6:9] > f_cv[6:9]).all())
    assert sup == "unmasked" and torch.allclose(f1o, want[0]) and torch.allclose(f2o, want[1])
    assert torch.allclose(f12_cv, want[2]) and float(f_cv[6:9].max()) < 0.9


def test_refine_chain_rounds_on_one_support(monkeypatch):
    """refinechain._pin_source: a round whose measurement fell back to unmasked re-measures the earlier rounds
    unmasked (and their gains); a masked round after unmasked ones is measured unmasked."""
    from celeris import refinechain as rc
    calls = []

    def fake(rj, mask, band, dev, source=None):
        calls.append((rj, source))
        return dict(mean_fsc=0.5 if source == "unmasked" else 0.8, res_a=4.0, fsc05_a=6.0, source=source or "masked")
    monkeypatch.setattr(rc, "_measure", fake)
    rows = [dict(round=0, mean_fsc=0.8, source="masked"), dict(round=1, mean_fsc=0.55, gain=-0.25, source="unmasked")]
    rc._pin_source(rows, {0: "j0", 1: "j1"}, None, None, None, log=lambda *a: None)
    assert calls == [("j0", "unmasked")] and rows[0]["source"] == "unmasked" and rows[1]["gain"] == round(0.55 - 0.5, 4)
    calls.clear()
    rows.append(dict(round=2, mean_fsc=0.9, gain=0.35, source="masked"))
    rc._pin_source(rows, {0: "j0", 1: "j1", 2: "j2"}, None, None, None, log=lambda *a: None)
    assert calls == [("j2", "unmasked")] and rows[2]["source"] == "unmasked" and rows[2]["gain"] == round(0.5 - 0.55, 4)


def test_local_regularisation_noise_not_from_the_fallback():
    """localreg: an fsc that is rule 2's unmasked fallback does not set the masked half's noise share (box-wide 1 -
    FSC on masked power changed with amplitudes outside the mask only): noise "fsc" becomes the solvent estimator."""
    from celeris import localreg as lreg
    h1, h2, m = _signal()
    f = ab.corrected_masked_fsc(h1, h2, m)
    assert ab.fsc_info_of(f)["source"] == "unmasked"
    res = resolution_from_fsc(f.numpy(), N * APIX, rule="first_below")
    info = {}
    a = lreg.local_regularise(h1, APIX, res, mask=m, fsc=f, noise="fsc", info=info)
    b = lreg.local_regularise(h1, APIX, res, mask=m, fsc=f.clone(), noise="solvent")
    assert info["noise_from"].startswith("solvent") and torch.allclose(a, b)
    # a masked (unflagged) curve keeps the FSC noise estimator
    info2 = {}
    lreg.local_regularise(h1, APIX, res, mask=m, fsc=f.clone(), noise="fsc", info=info2)
    assert "noise_from" not in info2


def test_helical_fallback_is_the_corrected_fsc_in_the_face_taper():
    """A helix: rule 2's fallback is the phase-randomisation corrected FSC in the box's face-tapered window (the
    untapered unmasked FSC reads the face step as signal; the tapered one spreads a sharp fall past the band - a helix
    band-limited at 4.2 A read 3.45 A tapered, 4.2 A corrected in the taper: tests/test_helical_fsc.py), and the
    value said beside the flag is that curve's own (a measured case: a fallback of 14.2 A shown beside 18.3 A)."""
    from celeris.abinitio import FALLBACK_WINDOW_TEXT
    from celeris.fscset import face_taper
    h1, h2, m = _signal()
    zr = torch.linspace(-0.5, 0.5, N)[:, None, None].expand(N, N, N)
    h1, h2 = h1 + zr, h2 + zr
    ft = face_taper(N, APIX, torch.device("cpu"))
    info = {}
    f = ab.corrected_masked_fsc(h1, h2, m, fallback_window=ft, info=info)
    assert info["source"] == "unmasked" and info["fallback"] == FALLBACK_WINDOW_TEXT
    assert torch.allclose(f, ab.corrected_masked_fsc(h1, h2, ft, bridge=False))
    cur = fscset.fsc_set(h1, h2, m, APIX, diameter_a=40.0, helical=True, bridge_note=True)
    assert np.allclose(cur["corrected"], f.numpy()[:len(cur["corrected"])], equal_nan=True)


def test_flag_states_the_fallback_curves_own_value(tmp_path):
    from celeris.fscset import face_taper, report_halves
    h1, h2, m = _signal()
    zr = torch.linspace(-0.5, 0.5, N)[:, None, None].expand(N, N, N)
    rep = report_halves(str(tmp_path), "h_", h1 + zr, h2 + zr, m, APIX, diameter_a=40.0, helical=True,
                        directional=False, regularised=False, band_edge=False, log=lambda *a: None)
    fb = rep["fsc_dip"]
    assert fb["source"] == "unmasked" and fb["resolution_unmasked_a"] == round(rep["resolution_corrected_a"], 3)
    assert any(f"is used and reported ({rep['resolution_corrected_a']:.2f} A)" in w for w in rep["warnings"])


def test_reports_name_the_fallback():
    """The report text and the job report table call a fallback resolution what it is (not 'corrected masked'), with
    the masked corrected value as a secondary row."""
    from celeris import jobreport
    from celeris.report import _result_phrases
    fb = dict(rule=2, status=TIGHT_MASK, dip_a=[21.3, 16.0], source="unmasked", resolution_masked_corrected_a=21.3,
              resolution_unmasked_a=4.1)
    s = dict(resolution_solvent_mask_a=4.1, resolution_unmasked_a=4.1, fsc_dip=fb)

    class J:
        type, params = "Refine3D", {}
    ph = _result_phrases(J(), s)
    assert any(p.startswith("resolution (unmasked FSC 0.143: the mask is too tight") and "21.3" in p for p in ph), ph
    assert jobreport._fallback(s, {}) and not jobreport._fallback({}, {})


# ---- further users of the decision (DensityModify, regularised halves, helical window, Sharpen)

def test_denmod_fsc_keeps_its_decision_for_the_ratio():
    """denmod._fsc's wide-precision copy keeps the curve's decision, so cross_validated sees a fallback numerator:
    inputs doubled outside the mask, modified halves = the originals (measured: support 'masked', shell-6 CV 0.126
    vs 0.165 all unmasked)."""
    from celeris import denmod
    h1, h2, m = _signal()
    a1, a2 = h1 * m + 2 * h1 * (1 - m), h2 * m + 2 * h2 * (1 - m)
    f12 = denmod._fsc(a1, a2, m)
    assert ab.fsc_info_of(f12) is not None
    f1o, f2o, f_cv, f12_cv, sup = denmod.cross_validated(a1, a2, h1, h2, m, f12, False)
    u = [ab.fsc_maps(x, y)[:len(f12)].to(f12.dtype) for x, y in ((h1, a2), (h2, a1), (a1, a2))]
    want = (u[0] * u[1] / u[2].clamp_min(1e-3)).clamp(-1, 1)
    want = torch.where(u[2] > 0.02, want, u[2])
    assert sup == "unmasked" and torch.allclose(f_cv, want)


def test_reported_regularised_halves_see_the_fallback(tmp_path, monkeypatch):
    """report_halves' regularised-halves FSC: the curve handed to local regularisation is an array, so its decision
    goes along explicitly (a fallback curve does not set the noise: localreg's solvent estimator)."""
    from celeris import localreg as lreg
    seen = []
    real = lreg.local_regularise

    def spy(*a, **k):
        seen.append((getattr(k.get("fsc"), "fsc_info", None) or {}).get("source"))
        return real(*a, **k)
    monkeypatch.setattr(lreg, "local_regularise", spy)
    h1, h2, m = _signal()
    fscset.report_halves(str(tmp_path), "r_", h1, h2, m, APIX, diameter_a=40.0, directional=False, regularised=True,
                         band_edge=False, log=lambda *a: None)
    assert seen and set(seen) == {"unmasked"}, seen


def test_every_refinement_loop_curve_gets_the_helical_window():
    """refine_particles: each corrected curve of the iterations (the resumed first search, the masked iterations, the
    sphere) passes fallback_window=hel_window() - a helix's fallback is the corrected FSC in the face taper (the
    resumed path read 14.22 A untapered against 21.33 A)."""
    import inspect
    import re
    src = inspect.getsource(ab.refine_particles)
    calls = re.findall(r"fscs\[m\] = corrected_masked_fsc\((.*?)\)\n", src, re.S)
    loop = [c for c in calls if "vols[m][0].real(), vols[m][1].real(), fmask" not in c or "fallback_window" in c]
    assert len(loop) >= 3 and all("fallback_window=hel_window()" in c for c in loop), calls


def test_sharpen_report_phrase_names_the_fallback():
    from celeris.report import _result_phrases

    class J:
        type, params = "Sharpen", {}
    s = dict(resolution_a=4.1, fsc_resolution_a=4.1, fsc_dip=dict(rule=2, status=TIGHT_MASK, dip_a=[21.3, 16.0],
                                                                  source="unmasked", fallback="no mask",
                                                                  resolution_masked_corrected_a=21.3))
    ph = _result_phrases(J(), s)
    assert any("unmasked FSC 0.143: the mask is too tight" in p and "21.3" in p for p in ph), ph
    assert not any("corrected masked FSC 0.143" in p for p in ph), ph


# ---- a fallback is never silent (maputil.note_fallback / fallback_scope, project.note_fsc_fallbacks)

def test_fallback_outside_a_job_warns():
    """A corrected masked FSC computed outside a job (a script, the api) that comes back as the unmasked FSC raises a
    FscFallbackWarning naming it, at the caller's line (not abinitio's); one that measures does not."""
    import warnings
    from celeris.maputil import FscFallbackWarning
    h1, h2, m = _review_null()
    with pytest.warns(FscFallbackWarning, match="not a masked one") as rec:
        ab.corrected_masked_fsc(h1, h2, m)
    assert rec[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error", FscFallbackWarning)
        ab.corrected_masked_fsc(h1, h2, m, bridge=False)                 # no rule 2: nothing to say
        ab.corrected_masked_fsc(h1, h2, m, bridge=1)


def test_window_fallback_names_the_window():
    from celeris.maputil import fallback_text
    e = dict(box=64, k_r=4, dip_shells=[5, 8], masked_shell=6.0, fallback=ab.FALLBACK_WINDOW_TEXT)
    t = fallback_text(e)
    assert ab.FALLBACK_WINDOW_TEXT in t and "not one in the given mask" in t and "not a masked one" not in t


def _nulls(seeds=(33, 35, 44)):
    """Null cases at one box (_review_null's, other noise seeds) whose dip and masked shell differ, all falling back:
    a refinement's iterations."""
    n = 32
    o = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(o, o, o, indexing="ij")
    m = (3 - torch.sqrt((x - 3.0) ** 2 + (y + 1.0) ** 2 + (z - 2.0) ** 2)).clamp(0, 1)
    out = []
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        out.append((2 + torch.randn((n,) * 3, generator=g), 2 + torch.randn((n,) * 3, generator=g), m))
    return out


def test_fallback_scope_one_case_per_box_latest_kept():
    """Iterations of one curve are one case (box, fallback kind), logged once; the latest state is kept, every
    computation counted."""
    from celeris.maputil import fallback_scope
    lines, infos = [], []
    with fallback_scope(lines.append) as fb:
        for h1, h2, m in _nulls((33, 35, 44, 39)):
            i = {}
            ab.corrected_masked_fsc(h1, h2, m, info=i)
            infos.append(i)
    assert all(i.get("source") == "unmasked" for i in infos) and len({str(i["span"]) + str(i["computed_shell"])
                                                                       for i in infos}) == 3     # (3 distinct states)
    assert fb.computed == 4 and len(fb.events) == 1 and len(lines) == 1 and "not a masked one" in lines[0]
    e = fb.events[0]
    assert e["box"] == 32 and e["fallback"] == "the unmasked FSC" and e["times"] == 4
    assert e["k_r"] == infos[-1]["k_r"] and e["masked_shell"] == infos[-1]["computed_shell"]   # the latest


def test_fallback_scope_caps_cases():
    from celeris.maputil import MAX_FALLBACK_CASES, fallback_scope
    with fallback_scope() as fb:
        for n in range(MAX_FALLBACK_CASES + 5):
            fb.add(dict(box=n, fallback="the unmasked FSC"), "")
    assert len(fb.events) == MAX_FALLBACK_CASES and fb.computed == MAX_FALLBACK_CASES + 5


def test_worker_threads_report_to_their_jobs_scope():
    """abinitio.on_devices' workers carry the caller's context: their fallbacks reach the job's scope (and run under
    its bridge rule); a thread started without it warns instead of reaching any scope."""
    import threading
    import warnings
    from celeris.maputil import FscFallbackWarning, fallback_scope

    class Clf:
        devs = [torch.device("cpu")] * 2
    h1, h2, m = _review_null()
    rules = []

    def work(lo, hi, dev):
        rules.append(bridge_rule())
        ab.corrected_masked_fsc(h1, h2, m)
    with bridge_rule_scope(2), fallback_scope() as fb:
        ab.on_devices(Clf(), 4, work, min_share=1)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", FscFallbackWarning)
            t = threading.Thread(target=ab.corrected_masked_fsc, args=(h1, h2, m))
            t.start()
            t.join()
    assert fb.computed == 2 and rules == [2, 2]
    assert sum(issubclass(x.category, FscFallbackWarning) for x in w) == 1


def test_two_scopes_in_one_process_keep_their_own():
    """Two jobs in one process (api inline, in-process MCP jobs): each thread's fallbacks go to its own scope, and
    scopes closed in any order leave none behind."""
    import threading
    from celeris.maputil import current_fallback_scope, fallback_scope
    h1, h2, m = _review_null()
    scopes, go, done = {}, threading.Barrier(2), threading.Barrier(2)

    def job(name, halves, n):
        with fallback_scope(job_id=name) as fb:
            scopes[name] = fb
            go.wait()
            for _ in range(n):
                ab.corrected_masked_fsc(*halves)
            done.wait()
    ts = [threading.Thread(target=job, args=("a", (h1, h2, m), 3)), threading.Thread(target=job, args=("b", (h1, h2, m), 2))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert scopes["a"].computed == 3 and scopes["b"].computed == 2
    assert current_fallback_scope() is None
    a, b = fallback_scope(), fallback_scope()                    # out of order in one thread
    a.__enter__()
    b.__enter__()
    a.__exit__(None, None, None)
    assert current_fallback_scope() is b
    b.__exit__(None, None, None)
    assert current_fallback_scope() is None
    with fallback_scope() as c:                                 # closed from another thread: skipped here
        t = threading.Thread(target=c.__exit__, args=(None, None, None))
        t.start()
        t.join()
        assert current_fallback_scope() is None
    assert current_fallback_scope() is None


def test_bridge_rule_scopes_closed_out_of_order():
    """bridge_rule_scope: a thread's own scope wins in that thread; a scope closed out of order leaves no stale rule
    for the process."""
    import threading
    seen = {}
    a = bridge_rule_scope(1)
    a.__enter__()

    def other():
        with bridge_rule_scope(2):
            seen["other"] = bridge_rule()
    t = threading.Thread(target=other)
    t.start()
    t.join()
    seen["mine"] = bridge_rule()
    b = bridge_rule_scope(2)
    b.__enter__()
    a.__exit__(None, None, None)
    assert bridge_rule() == 2
    b.__exit__(None, None, None)
    assert seen == dict(other=2, mine=1) and bridge_rule() == 2   # (the default)
    with bridge_rule_scope(1):
        assert bridge_rule() == 1
    assert bridge_rule() == 2


def _project(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    from celeris.project import Project
    return Project(str(tmp_path / "p"))


def test_a_job_whose_fsc_fell_back_says_so(tmp_path, monkeypatch):
    """Inside a job's run the fallback is logged and the job's summary gets fsc_fallbacks and one warning (shown on
    the job page with the others) when its reported curve carries no fsc_dip of its own (a comparison FSC, a
    selection score); merged by set_status, so finishing the job writes no summary_changed audit entry."""
    from celeris import audit
    from celeris.project import logged
    prj = _project(tmp_path, monkeypatch)
    job = prj.new_job("Reconstruct", {})
    lines = []

    @logged
    def run(project, job, log=print):
        for h1, h2, m in _nulls():                                     # three iterations: one case
            f = ab.corrected_masked_fsc(h1, h2, m)
        project.set_status(job, "finished", dict(resolution_a=round(_res(f, 64.0), 2)))
    run(prj, job.id, log=lines.append)
    s = prj.summary_of(prj.job(job.id))
    assert s["fsc_fallbacks"]["computed"] == 3 and len(s["fsc_fallbacks"]["cases"]) == 1
    assert sum("came back as the unmasked FSC" in w for w in s["warnings"]) == 1, s
    assert sum("[fsc] warning" in str(x) for x in lines) == 1
    assert not audit.entries(prj, job=prj.job(job.id), action="job.summary_changed")


def test_a_reported_fallback_is_not_warned_twice(tmp_path, monkeypatch):
    """A job whose reported curve already carries the fallback (fsc_dip, source unmasked, with its own warning) gets
    the record but no second warning, however many iterations fell back."""
    from celeris.project import logged
    prj = _project(tmp_path, monkeypatch)
    job = prj.new_job("Reconstruct", {})

    @logged
    def run(project, job, log=print):
        for h1, h2, m in _nulls():
            f = ab.corrected_masked_fsc(h1, h2, m)
        project.set_status(job, "finished", dict(fsc_dip=dict(source="unmasked", rule=2), warnings=["the job's own"],
                                                 resolution_a=round(_res(f, 64.0), 2)))
    run(prj, job.id, log=lambda *a: None)
    s = prj.summary_of(prj.job(job.id))
    assert s["fsc_fallbacks"]["computed"] == 3 and s["warnings"] == ["the job's own"]


def test_a_stored_fallback_warning_of_an_older_wording_is_replaced():
    """A summary holding any earlier wording of the warning (the first one counted the distinct curves, both named
    "FSC bridge rule 2") gets the current warning in their place, not a second one beside them."""
    from types import SimpleNamespace
    from celeris.project import FSC_FALLBACK_WARNING, fsc_fallback_fields
    oldest = ("1 distinct corrected masked FSC curve(s) in this job (2 computed) came back as the unmasked FSC "
              "because the mask was too tight for the mask correction (FSC bridge rule 2): any resolution, band or "
              "weight taken from them is unmasked - first: ...")
    old = ("corrected masked FSC curves in this job came back as the unmasked FSC because the mask was too tight for "
           "the mask correction (FSC bridge rule 2): a resolution, band or weight taken from them is unmasked "
           "(2 computed) - latest: ...")
    fb = SimpleNamespace(computed=3, events=[dict(box=64, k_r=10, dip_shells=(12, 14))])
    current = fsc_fallback_fields({}, fb)["warnings"][0]
    s = fsc_fallback_fields(dict(warnings=["the job's own", oldest, old, current]), fb)
    assert s["warnings"][0] == "the job's own" and len(s["warnings"]) == 2, s["warnings"]
    assert s["warnings"][1].startswith(FSC_FALLBACK_WARNING + " (3 computed)")
    assert fsc_fallback_fields(s, fb)["warnings"] == s["warnings"]          # (and again: still one)


def test_a_failed_job_keeps_its_fallback_record(tmp_path, monkeypatch):
    from celeris.project import logged
    prj = _project(tmp_path, monkeypatch)
    job = prj.new_job("Reconstruct", {})
    h1, h2, m = _review_null()

    @logged
    def run(project, job, log=print):
        ab.corrected_masked_fsc(h1, h2, m)
        raise RuntimeError("out of memory")
    with pytest.raises(RuntimeError):
        run(prj, job.id, log=lambda *a: None)
    s = prj.summary_of(prj.job(job.id))
    assert s["fsc_fallbacks"]["computed"] == 1 and any("unmasked FSC" in w for w in s["warnings"])


def test_tomo_summary_labels_a_fallback_resolution():
    from celeris.tomo_refine import _fallback_labels
    h1, h2, m = _review_null()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fb = ab.corrected_masked_fsc(h1, h2, m)
        ok = ab.corrected_masked_fsc(h1, h2, m, bridge=False)
    lab = _fallback_labels(fsc_sol=fb, fsc_sph=ok)
    assert list(lab) == ["resolution_solvent_mask_from"] and lab["resolution_solvent_mask_from"].startswith("unmasked")


def test_report_names_the_curve_behind_the_resolution(tmp_path):
    """report_halves: resolution_from says the reported resolution is the unmasked FSC when it is; absent otherwise."""
    import warnings
    h1, h2, m = _review_null()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = fscset.report_halves(str(tmp_path), "a_", h1, h2, m, APIX, "t", 20.0, directional=False,
                                   regularised=False, log=lambda *a: None)
    assert rep["fsc_dip"]["source"] == "unmasked" and rep["resolution_from"] == fscset.RESOLUTION_FROM_UNMASKED
    h1, h2, m = _signal()
    rep = fscset.report_halves(str(tmp_path), "b_", h1, h2, m, APIX, "t", 40.0, directional=False,
                               corrected=ab.corrected_masked_fsc(h1, h2, m, bridge=False), regularised=False,
                               log=lambda *a: None)
    assert "resolution_from" not in rep

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The FSC of helical half maps cannot be inflated by the symmetrisation, the box or the masks (CPU: small boxes).

symmetrize_helical once filled the shells past a map's data with copies of its in-band signal - the same in both half
maps - through the 2 px slab edge (aliasing of the sub-voxel z shift) and the bicubic in-plane rotation; and a helical
map that runs through the box's z faces makes a step there that the DFT sees at every kz. Numbers of the real case and
the variants measured: helical.SLAB_EDGE_PX's comment, fscset.FACE_TAPER_A, scripts/helical_fsc_check.py."""
import numpy as np
import pandas as pd
import pytest
import torch
from types import SimpleNamespace

from celeris import fscset
from celeris import helical as hx
from celeris import validation as vl

B, APIX = 128, 1.05
RISE, TWIST, ZP = 5.0586, -101.197, 0.3        # EMPIAR-10031 MAVS's symmetry; 4.82 px rise
R_A = 40.0                                     # outer radius of the helix (A)


def _kk(b):
    k = torch.fft.fftfreq(b)
    kz = torch.fft.rfftfreq(b)
    return torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)


KK = _kk(B)


def _lowpass(v, f0):
    return torch.fft.irfftn(torch.fft.rfftn(v) * hx._cosine_edge(KK, f0 - 0.03, f0), s=v.shape)


def _past_power(v, fm, f0=0.45):
    """Mean power of v x fm in the shells past f0 (cycles / px) up to Nyquist, over its mean power below 0.2."""
    p = torch.fft.rfftn(v * fm).abs() ** 2
    return float(p[(KK > f0) & (KK <= 0.5)].mean() / p[KK < 0.2].mean())


@pytest.fixture(scope="module")
def helix():
    """A helix of blobs low-passed to 0.25 cycles / px (unit sd), its FSC mask, and the helix symmetrised the plain way
    (2 px slab edge, no oversampling), with the iterations' defaults and with the final maps' oversampling. (At a
    64 box the mask's own spread of the band dominated those shells and hid the difference.)"""
    cpu = torch.device("cpu")
    unit = np.array([[0.6 * R_A, 0, 0], [0.95 * R_A, 3.0, 1.0], [0.4 * R_A, -2.0, -1.0], [0.8 * R_A, -6.0, 2.0]])
    pts = hx.helix_points(RISE, TWIST, unit, (-0.7 * B * APIX, 0.7 * B * APIX))
    s = _lowpass(hx.points_to_map(pts, B, APIX, 1.2, dev=cpu), 0.25)
    s = s / s.std()
    _, fm = hx.helical_masks(B, APIX, R_A + 5, 0.0, ZP, cpu)
    sym = dict(old=hx.symmetrize_helical(s, APIX, RISE, TWIST, "C1", ZP, edge_px=2.0, oversample=1),
               iter=hx.symmetrize_helical(s, APIX, RISE, TWIST, "C1", ZP),
               final=hx.symmetrize_helical(s, APIX, RISE, TWIST, "C1", ZP, oversample=hx.SLAB_UP_FINAL))
    return s, fm, sym


def test_symmetrisation_adds_little_past_the_band(helix):
    """What the symmetriser adds past a band-limited helix's band (shells 0.45 - 0.5), inside the FSC mask, over the
    mask's own spread of the band (base): measured 4.7e-6 the plain way, 1.5e-6 with the iterations' 8 px edge, 3.4e-7
    with the final maps' oversampling."""
    s, fm, sym = helix
    base = _past_power(s, fm)
    added = {k: _past_power(v, fm) - base for k, v in sym.items()}
    assert added["iter"] < added["old"] / 2 and added["final"] < added["old"] / 8, (base, added)


def test_symmetrised_map_keeps_the_signal(helix):
    """The defaults keep the in-band signal (FSC with the input in the mask, shells to 0.24 cycles / px)."""
    s, fm, sym = helix
    from celeris.abinitio import fsc_maps
    for k in ("iter", "final"):
        f = fsc_maps(sym[k] * fm, s * fm)
        assert float(f[1:int(0.24 * B)].min()) > 0.999, k


def test_noise_halves_have_no_fsc(helix):
    """Independent white-noise halves through symmetrisation, the helical masks and fsc_set: no curve departs from 0
    (beyond the few-sample noise of a small box), no curve rises again, no guard."""
    _, fm, _ = helix
    g = torch.Generator().manual_seed(4)
    a, c = (hx.symmetrize_helical(torch.randn((B, B, B), generator=g), APIX, RISE, TWIST, "C1", ZP,
                                  oversample=hx.SLAB_UP_FINAL) for _ in range(2))
    cur = fscset.fsc_set(a, c, fm, APIX, diameter_a=2 * R_A + 10, k_end=B // 2, helical=True)
    for k in ("corrected", "tight", "unmasked"):
        assert abs(float(np.nanmean(cur[k][3:]))) < 0.05, (k, np.nanmean(cur[k][3:]))
    assert fscset.guards(cur, B * APIX) == {}


def test_corrected_fsc_does_not_rise_past_the_data(helix):
    """Halves = the symmetrised helix + independent noise added after it, noise power past the band 1e-5 of the
    band's (between the plain way's artefact and the iterations' one): the plain way's halves correlate past the band, the final
    maps' as little as the unsymmetrised helix's (control); the control reads the band's resolution (~4.1 A)."""
    s, fm, sym = helix
    g = torch.Generator().manual_seed(7)
    n1, n2 = (torch.randn((B, B, B), generator=g) for _ in range(2))
    p_s = float((torch.fft.rfftn(s * fm).abs() ** 2)[KK < 0.2].mean())
    p_n = float((torch.fft.rfftn(n1 * fm).abs() ** 2)[(KK > 0.45) & (KK <= 0.5)].mean())
    sc = (1e-5 * p_s / p_n) ** 0.5
    past = {}
    for k, v in (("control", s), ("old", sym["old"]), ("final", sym["final"])):
        cur = fscset.fsc_set(v + sc * n1, v + sc * n2, fm, APIX, diameter_a=2 * R_A + 10, k_end=B // 2, helical=True)
        past[k] = float(np.nanmean(cur["corrected"][int(0.45 * B):]))
        if k == "control":
            assert 3.6 < fscset._res(cur["corrected"], B * APIX) < 4.6
    assert past["old"] > 0.2 and past["final"] < 0.08 and abs(past["control"]) < 0.03, past


def test_unmasked_curve_of_a_helix_tapers_the_z_faces(helix):
    """A symmetrised helix fills the box along z, and the box is not periodic: the plain unmasked FSC of two noisy
    copies reads the face step as signal at every kz; with helical=True the faces are tapered."""
    _, fm, sym = helix
    g = torch.Generator().manual_seed(9)
    a, c = (sym["final"] + 0.05 * torch.randn((B, B, B), generator=g) for _ in range(2))
    plain = fscset.fsc_set(a, c, fm, APIX, diameter_a=2 * R_A + 10, k_end=B // 2)["unmasked"]
    hel = fscset.fsc_set(a, c, fm, APIX, diameter_a=2 * R_A + 10, k_end=B // 2, helical=True)["unmasked"]
    k = int(0.36 * B)
    assert np.nanmean(plain[k:]) > 0.3 and np.nanmean(hel[k:]) < 0.5 * np.nanmean(plain[k:]), \
        (np.nanmean(plain[k:]), np.nanmean(hel[k:]))


def test_rise_guard():
    f = np.r_[np.ones(10), np.linspace(1, 0.0, 10), np.zeros(10), np.full(10, 0.5)]
    clean, rec = fscset.rise_guard(f, box_a=100.0)
    k0 = int(np.flatnonzero(f[1:] < 0.143)[0]) + 1
    assert rec is not None and rec["cut"] == k0 + 1 and rec["peak"] == 0.5
    assert np.all(clean[k0 + 1:] == 0) and np.array_equal(clean[:k0 + 1], f[:k0 + 1])
    t = torch.as_tensor(f, dtype=torch.float32)
    tc, trec = fscset.rise_guard(t)
    assert torch.is_tensor(tc) and float(tc[k0 + 1:].abs().max()) == 0 and trec["cut"] == rec["cut"]
    falls = np.r_[np.ones(10), np.linspace(1, 0.0, 10), np.zeros(20)]
    same, none = fscset.rise_guard(falls)
    assert none is None and same is falls
    # resolutions read the clean curve: the RELION rule's shell, never one past the rise
    r = fscset.resolutions(dict(corrected=f, tight=f), 40.0)
    assert r["resolution_corrected_a"] == fscset._res(clean, 40.0)
    assert set(fscset.guards(dict(corrected=f, unmasked=falls), 40.0)) == {"corrected"}


def _segments(rows):
    """parts of filament segments: (movie, tube, x, y, psi) per row."""
    a = np.asarray(rows, float)
    return SimpleNamespace(parts=pd.DataFrame(dict(
        celUid=np.arange(len(a)), celMovie=a[:, 0].astype(int), rlnHelicalTubeID=a[:, 1].astype(int),
        rlnCoordinateX=a[:, 2], rlnCoordinateY=a[:, 3], rlnAnglePsiPrior=a[:, 4])))


def _filament(movie, tube, x0, y0, n, step=10.0, psi=0.0, along=(1.0, 0.0)):
    return [(movie, tube, x0 + i * step * along[0], y0 + i * step * along[1], psi) for i in range(n)]


def test_filament_checks():
    # two filaments far apart, one per half: clean
    rows = _filament(0, 1, 0, 0, 10) + _filament(0, 2, 0, 500, 10)
    src = _segments(rows)
    half = np.r_[np.zeros(10), np.ones(10)].astype(int)
    c = vl.filament_checks(src, np.arange(20), half)
    assert c["filaments_checked"] == 2 and c["touching"] == 0 and c["parallel_overlap"] == 0 and c["crossing"] == 0
    # one filament traced twice beside itself (7 px apart: closer than a step, more than half a step) in both halves
    rows = _filament(0, 1, 0, 0, 10) + _filament(0, 2, 0, 7, 10)
    c = vl.filament_checks(_segments(rows), np.arange(20), half)
    assert c["touching"] == 0 and c["parallel_overlap"] == 20
    rec = vl.decide(dict(job="009_x", fresh=True, leaks=c, resolution_a=4.0))      # (a bundle would look the same)
    assert rec["status"] == "verified" and "filament_traced_twice" in [r["code"] for r in rec["reasons"]]
    # a crossing: noted as checked, not a leak
    rows = _filament(0, 1, -50, 0, 11) + _filament(0, 2, 5, -45, 10, psi=90.0, along=(0.0, 1.0))
    c = vl.filament_checks(_segments(rows), np.arange(21), np.r_[np.zeros(11), np.ones(10)].astype(int))
    assert c["touching"] == 0 and c["parallel_overlap"] == 0 and c["crossing"] > 0   # nearest 7 px: > half a step
    rec = vl.decide(dict(job="009_x", fresh=True, leaks=c, resolution_a=4.0))
    assert rec["status"] == "verified" and "filament_crossings" in [k["code"] for k in rec["checks"]]
    # touching (closer than half a step) in both halves: compromised
    rows = _filament(0, 1, 0, 0, 10) + _filament(0, 2, 0, 3, 10)
    c = vl.filament_checks(_segments(rows), np.arange(20), half)
    assert c["touching"] == 1
    assert vl.decide(dict(job="009_x", fresh=True, leaks=c))["status"] == "compromised"


def test_cylinder_start_is_a_note_carried_to_children():
    """A cylinder start with a lock band: verified (the halves are independent beyond the band), the note and the
    check say so; a child refining from its half maps carries the note."""
    lock = dict(iters=8, declared_res_a=12.0, finest_align_a=9.46, passes=9, final_joined=False)
    cyl = vl._reason("cylinder_start", "note", "Started from a featureless cylinder.", inherit=True)
    be = lambda r: dict(reported_shell=round(300.0 / r), crossing_shell=round(300.0 / r))   # noqa: E731 (agreeing)
    p = vl.decide(dict(job="009_c", fresh=True, resolution_a=4.1, box_a=300.0, lock=lock, extra=[cyl], band_edge=be(4.1),
                       leaks=dict(particles=0, filaments=0, filaments_checked=40, touching=0, parallel_overlap=0,
                                  crossing=0)))
    assert p["status"] == "verified" and p["shared_reference_a"] == 9.46
    codes = [c["code"] for c in p["checks"]]
    assert {"independent_after_lock", "one_half_per_filament", "one_half_per_touching_group"} <= set(codes)
    assert "featureless cylinder" in p["summary"]
    child = vl.decide(dict(job="013_r", resolution_a=3.3, box_a=300.0, parent_kind="record", parent=p,
                           parent_job="009_c", own_half_start=True, split="kept", band_edge=be(3.3)))
    assert child["status"] == "verified" and "cylinder_start" in [r["code"] for r in child["reasons"]]
    # a parent recorded before cylinder starts were notes (status unknown there): read as a note now
    old = dict(p, status="unknown", reasons=[dict(code="cylinder_start", status="unknown", text="Started from a "
                                                  "featureless cylinder.")])
    child = vl.decide(dict(job="013_r", resolution_a=3.3, box_a=300.0, parent_kind="record", parent=old,
                           parent_job="009_c", own_half_start=True, split="kept", band_edge=be(3.3)))
    assert child["status"] == "verified" and [r["status"] for r in child["reasons"]] == ["note"]
    # inside the lock band: not a test of independence
    assert vl.decide(dict(job="009_c", fresh=True, resolution_a=10.0, box_a=300.0, lock=lock,
                          extra=[cyl]))["status"] == "unknown"


def test_crossing_near_the_shared_band_does_not_verify():
    """A crossing a few shells past the band the halves shared (lock or start) does not test independence: pure-noise
    helical runs crossed 0.3-3.3 shells past the lock's band (records/benchmarks/helical-null.md). At least
    validation.SHARED_MARGIN_SHELLS past it, and the check says how far the curve stayed above 0.143."""
    lock = dict(iters=8, declared_res_a=12.0, finest_align_a=8.67, passes=9, final_joined=False)
    box_a = 153.6                                               # 8.67 A = shell 17.7
    near = vl.decide(dict(job="n", fresh=True, resolution_a=box_a / 19.0, box_a=box_a, lock=lock))
    assert near["status"] == "unknown" and [r["code"] for r in near["reasons"]][-1] == "fsc_near_shared_band"
    r = next(r for r in near["reasons"] if r["code"] == "fsc_near_shared_band")
    assert r["shells_past"] == pytest.approx(1.3, abs=0.05) and r["margin_shells"] == vl.SHARED_MARGIN_SHELLS
    far = vl.decide(dict(job="f", fresh=True, resolution_a=box_a / 25.0, box_a=box_a, lock=lock,
                         band_edge=dict(reported_shell=25, crossing_shell=24)))
    assert far["status"] == "verified"
    chk = next(c for c in far["checks"] if c["code"] == "independent_after_lock")
    assert "stays above 0.143 for 7 shells" in chk["text"]
    # a start map's band: the same rule
    start = vl.decide(dict(job="s", fresh=True, resolution_a=box_a / 17.0, box_a=box_a, shared=[(box_a / 14.0, "start")]))
    assert "fsc_near_shared_band" in [r["code"] for r in start["reasons"]]
    # a child refining past its parent's crossing is judged on its own (the parent's near crossing is its own)
    child = vl.decide(dict(job="c", resolution_a=3.0, box_a=box_a, parent_kind="record", parent=near, parent_job="n",
                           own_half_start=True, split="kept", band_edge=dict(reported_shell=51, crossing_shell=51)))
    assert child["status"] == "verified"


def test_screw_average_is_band_preserving_for_a_helix_that_fits_the_box():
    """symmetrize_helical put on a helical, band-limited map once more moves < 0.05 % of the power just inside the band
    edge to just past it, when the helix's repeat fits the box (measured 0.009-0.012 %, RTX 5090, box 160). A repeat
    that does not fit the periodic box leaves a seam at the box's z faces (0.1-1.1 % there): outside the FSC mask, and
    not what made the noise-substitution tail (helical-null.md)."""
    cpu = torch.device("cpu")
    b, rise, twist, edge = 64, 4.0, -9 * 360 / 16, 16           # 16 subunits of 4 px fill the 64 px box
    kk = _kk(b) * b
    band = lambda v: torch.fft.irfftn(torch.fft.rfftn(v) * (kk <= edge), s=v.shape)      # noqa: E731
    unit = np.array([[8.0, 0, 0], [12, 3, 1], [5, -2, -1], [14, -6, 2]])
    x = band(hx.points_to_map(hx.helix_points(rise, twist, unit, (-1.2 * b, 1.2 * b)), b, 1.0, 1.2, dev=cpu))
    y = hx.symmetrize_helical(x, 1.0, rise, twist, "C1", 0.3)

    def leak(v):
        p = torch.fft.rfftn(v).abs() ** 2
        return float(p[(kk > edge + 1.5) & (kk <= edge + 6.5)].mean() / p[(kk > edge - 6.5) & (kk <= edge - 1.5)].mean())
    assert leak(x) < 1e-9 and leak(y) < 5e-4
    assert float(((y - x) ** 2).mean() / (x ** 2).mean()) < 0.01


def test_band_edge_check_on_a_null_past_the_band(tmp_path, monkeypatch):
    """Halves = screw average of (one band-limited helix + independent noise): nothing shared past the band. The
    corrected curve carries the tight mask's spread of the shells just inside the band a few shells past it (TMV with
    phases randomised past 4 A: 0.1-0.25 over shells +2..+6); the band-edge check (each shell without the shells below
    it, before the mask) does not, and still reads the band itself. report_halves gives it for helical maps."""
    cpu = torch.device("cpu")
    b, rise, twist, edge = 96, 4.0, -9 * 360 / 24, 24           # 24 subunits of 4 px fill the box
    kk = _kk(b) * b
    band = lambda v: torch.fft.irfftn(torch.fft.rfftn(v) * (kk <= edge), s=v.shape)      # noqa: E731
    unit = np.array([[12.0, 0, 0], [18, 3, 1], [7, -2, -1], [21, -6, 2]])
    s = band(hx.points_to_map(hx.helix_points(rise, twist, unit, (-1.2 * b, 1.2 * b)), b, 1.0, 1.2, dev=cpu))
    s = s / s.std()
    g = torch.Generator().manual_seed(0)
    h1, h2 = (hx.symmetrize_helical(s + 3.0 * torch.randn((b, b, b), generator=g), 1.0, rise, twist, "C1", 0.3)
              for _ in range(2))
    _, fm = hx.helical_masks(b, 1.0, 26.0, 0.0, 0.3, cpu)
    from celeris import abinitio as ab
    f_now = ab.corrected_masked_fsc(h1, h2, fm)
    with monkeypatch.context() as mp_:              # RELION's correction alone (jobs before abinitio.LEAK_TH's)
        mp_.setenv("CELERIS_FSC_LEAKAGE", "0")
        f = ab.corrected_masked_fsc(h1, h2, fm)
    be = fscset.band_edge_curve(h1, h2, fm, 1.0, edge)
    e = dict(zip(be["shells"], be["fsc"]))
    past = [e[k] for k in range(edge + 2, edge + 7)]
    corr = [float(f[k]) for k in range(edge + 2, edge + 7)]
    # (box 96, seed 0, CPU: corrected 0.17 0.11 0.07 0.08 0.08, band-edge 0.10 0.06 0.07 0.05 0.07; a small box is noisy)
    assert max(past) < 0.15 and float(np.mean(past)) < float(np.mean(corr)) - 0.02
    # with the leakage correction the corrected curve no longer carries it (0.08 0.06 0.05 0.06 0.07)
    assert max(float(f_now[k]) for k in range(edge + 2, edge + 7)) < 0.15
    assert e[edge - 4] > 0.5 and abs(e[edge - 4] - float(f[edge - 4])) < 0.1
    assert be["crossing_shell"] is not None and edge - 1 <= be["crossing_shell"] <= edge + 1
    rep = fscset.report_halves(str(tmp_path), "", h1, h2, fm, 1.0, "null", 52.0, directional=False, helical=True,
                               regularised=False, log=lambda *a: None)
    assert rep["band_edge"]["gap"] == fscset.EDGE_GAP and rep["band_edge"]["fsc"]


def test_fsc_guard_notes():
    summ = dict(fsc_guard=dict(corrected=dict(peak=0.45, at_a=2.13, cut=80)), fsc_guard_iterations=[dict(it=3)])
    codes = [r["code"] for r in vl.fsc_guard_notes(summ)]
    assert codes == ["fsc_rises_after_crossing", "fsc_guard_iterations"]
    assert vl.fsc_guard_notes({}) == []


def _fixed_curve(monkeypatch, curve):
    """band_edge_curve's per-shell FSC replaced by a fixed curve (the crossing logic alone)."""
    from celeris import abinitio as ab
    c = torch.as_tensor(np.asarray(curve, np.float64))
    monkeypatch.setattr(ab, "_fsc_spectra", lambda *a, **k: c)


@pytest.mark.parametrize("curve, k_cross, want", [
    ([1.0] * 13 + [0.0] * 20, 14, dict(crossing_shell=12, censored=None)),       # the window 11..17 holds it
    ([1.0] * 13 + [0.0] * 20, 28, dict(crossing_shell=12, censored=None)),       # first shell below: extended down
    ([1.0] * 13 + [np.nan] + [0.0] * 19, 28, dict(crossing_shell=12, censored=None)),   # a missing shell skipped
    ([1.0] * 30 + [0.0] * 3, 20, dict(crossing_shell=29, censored=None)),        # never below in 17..23: extended up
    ([0.0] * 33, 20, dict(crossing_shell=None, censored="left", bound_shell=2)),
    ([1.0] * 33, 5, dict(crossing_shell=None, censored="right", bound_shell=31)),
    ([np.nan] * 33, 20, dict(crossing_shell=None, censored="empty", bound_shell=None)),
    # re-entry: above to 12, below 13-18, above 19-20, below after: the first crossing, 12, not 20
    ([1.0] * 13 + [0.0] * 6 + [1.0] * 2 + [0.0] * 12, 20, dict(crossing_shell=12, censored=None)),
    ([1.0] * 13 + [0.0] * 6 + [1.0] * 2 + [0.0] * 12, 17, dict(crossing_shell=12, censored=None)),
    # no initial run above (below from shell 2, a later peak): left-censored, not the peak's edge
    ([1.0] * 2 + [0.0] * 17 + [1.0] * 2 + [0.0] * 12, 20, dict(crossing_shell=None, censored="left", bound_shell=2)),
])
def test_band_edge_crossing_is_bracketed(monkeypatch, curve, k_cross, want):
    """A window's edge is never reported as a crossing (a window from 15 on a curve crossing at 12 must not
    report 14): the search is extended until an above- and a below-threshold shell bracket it, else censored."""
    _fixed_curve(monkeypatch, curve)
    h = torch.zeros(64, 64, 64)
    be = fscset.band_edge_curve(h, h, torch.ones(64, 64, 64), 1.0, k_cross, window=3)
    assert {k: be[k] for k in want} == want, be
    assert be["crossing_a"] == (None if want["crossing_shell"] is None else round(64 / want["crossing_shell"], 3))


def test_band_edge_runs_where_the_fsc_set_ran(tmp_path, monkeypatch):
    """After the FSC set's out-of-memory fallback the band-edge check runs on the CPU too (not back on the GPU, where a
    second OOM would drop it); an OOM in the check itself is retried on the CPU."""
    from celeris import gpu
    seen = []
    real_set, real_edge = fscset.fsc_set, fscset.band_edge_curve

    def fsc_set(*a, device=None, **k):
        if str(device) != "cpu":
            raise gpu.OutOfMemoryError("no room")
        return real_set(*a, device=device, **k)

    def edge(*a, device=None, **k):
        seen.append(str(device))
        if str(device) != "cpu":
            raise gpu.OutOfMemoryError("no room")
        return real_edge(*a, device=device, **k)
    monkeypatch.setattr(fscset, "fsc_set", fsc_set)
    monkeypatch.setattr(fscset, "band_edge_curve", edge)
    g = torch.Generator().manual_seed(0)
    b = 32
    s = torch.randn((b, b, b), generator=g)
    h1, h2 = s + 0.5 * torch.randn((b, b, b), generator=g), s + 0.5 * torch.randn((b, b, b), generator=g)
    m = torch.ones(b, b, b)
    rep = fscset.report_halves(str(tmp_path), "", h1, h2, m, 1.0, "t", 20.0, directional=False, regularised=False,
                               device=torch.device("meta"), log=lambda *a: None)
    assert seen == ["cpu"] and rep["band_edge"]["device"] == "cpu"
    seen.clear()
    be = fscset._band_edge_entry(h1, h2, m, 1.0, 32.0, 4.0, torch.device("meta"), log=lambda *a: None)
    assert seen == ["meta", "cpu"] and be["device"] == "cpu"


def test_filament_checks_collinear_pieces():
    """One filament traced as two collinear pieces with a gap shorter than the box: a split inherited from before
    new splits kept such pieces together (filament.split_groups) can hold them in both halves - their boxes overlap
    across the gap. The record is compromised (a check when they share a half; neither when they cannot be grouped)."""
    rows = _filament(0, 1, 0, 0, 10) + _filament(0, 2, 120, 0, 10)          # step 10 px, a gap of 30 px
    src = _segments(rows)
    src.parts["rlnHelicalTrackLengthAngst"] = np.r_[np.arange(10), np.arange(10)] * 20.0     # 2 A / px
    src.box, src.apix = 64, 2.0                                              # a 128 A box: wider than the gap
    half = np.r_[np.zeros(10), np.ones(10)].astype(int)
    c = vl.filament_checks(src, np.arange(20), half)
    assert c["touching"] == 0 and c["collinear"] == 1, c
    rec = vl.decide(dict(job="009_x", fresh=True, leaks=c, resolution_a=4.0))
    assert "collinear_pieces_in_both_halves" in [r["code"] for r in rec["reasons"]]
    assert rec["status"] == "compromised", rec["status"]                    # (every segment: not a small effect)
    c = vl.filament_checks(src, np.arange(20), np.zeros(20, int))
    assert c["collinear"] == 0
    rec = vl.decide(dict(job="009_x", fresh=True, leaks=c, resolution_a=4.0))
    assert "one_half_per_collinear_group" in [k["code"] for k in rec["checks"]]
    for col in ("rlnHelicalTrackLengthAngst", "rlnAnglePsiPrior"):           # cannot be grouped: not checked (no
        p0 = src.parts                                                       # passing check either)
        src.parts = p0.drop(columns=[col])
        assert "collinear" not in vl.filament_checks(src, np.arange(20), half)
        src.parts = p0
    del src.box                                                              # no box length: not checked
    assert "collinear" not in vl.filament_checks(src, np.arange(20), half)
    rows = _filament(0, 1, 0, 0, 2) + _filament(0, 2, 40, 0, 2)              # two segments each: 2 track steps, too
    src = _segments(rows)                                                    # few to scale the coordinates
    src.parts["rlnHelicalTrackLengthAngst"] = np.r_[np.arange(2), np.arange(2)] * 20.0
    src.box, src.apix = 64, 2.0
    c = vl.filament_checks(src, np.arange(4), np.r_[0, 0, 1, 1])
    assert "collinear" not in c, c
    rec = vl.decide(dict(job="009_x", fresh=True, leaks=c, resolution_a=4.0))
    assert "one_half_per_collinear_group" not in [k["code"] for k in rec["checks"]]


def test_a_resplit_does_not_inherit_the_parents_collinear_leak():
    """A parent compromised by collinear pieces in both halves; a child that made its halves again reports its own
    resplit, not the parent's split; one that kept the parent's halves inherits it."""
    leaks = dict(collinear=3, collinear_segments=60, segments=100)
    parent = vl.decide(dict(job="002", resolution_a=8.0, box_a=256.0, fresh=True, leaks=leaks))
    assert parent["status"] == "compromised"
    child = vl.decide(dict(job="003", resolution_a=6.0, box_a=256.0, split="filament_redone", parent_kind="record",
                           parent=parent, parent_job="002", parent_res_a=8.0))
    assert "collinear_pieces_in_both_halves" not in {r["code"] for r in child["reasons"]}
    assert child["status"] == "unknown"
    kept = vl.decide(dict(job="004", resolution_a=6.0, box_a=256.0, split="kept", parent_kind="record",
                          parent=parent, parent_job="002", parent_res_a=8.0))
    assert kept["status"] == "compromised"




def test_align_of_a_helical_map_is_scored_in_its_helical_mask(tmp_path):
    """VolumeTools align of a helical refinement's map (voltools.helical_fsc_mask): the map is tapered along z and a
    deposited reference runs through the box, so their unmasked FSC is not a measure of agreement (TMV against
    EMD-55006: 0.5 near 36 A for the right lattice and the neighbouring one alike). The map's own helical FSC mask, moved
    with it, is used and reported: the same density reads near Nyquist, unrelated density coarse. Other maps (no
    helical record) get no such mask."""
    from celeris import voltools as vt
    cpu = torch.device("cpu")
    b, apix, outer = 64, 2.0, 50.0
    _, fmask = hx.helical_masks(b, apix, outer, 0.0, 0.5, cpu)
    cyl = hx.cylinder_mask((b, b, b), apix, outer, soft_a=4.0, dev=cpu).float()

    def density(seed):
        g = torch.Generator().manual_seed(seed)
        F_ = torch.fft.rfftn(torch.randn(b, b, b, generator=g))
        return torch.fft.irfftn(F_ * torch.exp(-(_kk(b) * 8.0 / apix) ** 2), s=(b, b, b)) * cyl    # ~8 A
    ref = density(1)
    J = lambda i, ty, summ=None, **p: SimpleNamespace(id=i, type=ty, name=f"{i:03d}", params=p, summ=summ or {})
    jobs = {1: J(1, "Refine3D", dict(helical=dict(outer_diameter_a=2 * outer, z_percentage=0.5))),
            2: J(2, "Sharpen", refine=1), 3: J(3, "Refine3D")}
    prj = SimpleNamespace(job=lambda r: jobs[int(r)], summary_of=lambda j: j.summ)
    got_m = vt.helical_fsc_mask(prj, 2, ref, apix)                 # on the map's device: compared with the mask made there
    assert torch.allclose(got_m, hx.helical_masks(b, apix, outer, 0.0, 0.5, got_m.device)[1])
    assert vt.helical_fsc_mask(prj, 3, ref, apix) is None and vt.helical_fsc_mask(prj, None, ref, apix) is None
    s = SimpleNamespace(check_hand=False, local=True, max_angle_deg=5.0)
    job = SimpleNamespace(name="009_volumetools", out=lambda n: str(tmp_path / n))
    got = {}
    for name, mov in (("same", ref), ("unrelated", density(2))):
        _, info, _ = vt._align_one(job, s, dict(map=(mov * fmask).numpy(), apix=apix), None, ref.numpy(), apix, "ref",
                                   None, name, lambda *a: None, hmask=fmask)
        assert info["fsc_mask"].startswith("the map's helical FSC mask")
        got[name] = info["fsc_masked_05_a"]
    assert got["same"] < 3 * apix, got
    assert got["unrelated"] > 20.0, got

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical symmetry on phantoms (Gaussian blobs on a helix of known rise / twist): a 22 A / 60 deg helix and an
amyloid-like 4.75 A / -1 deg cross-beta stack. symmetrize_helical leaves a symmetric map unchanged and brings a noisy
one closer to the truth (FSC), a wrong symmetry averages density away, and search_helical_symmetry finds the rise and
twist (within 1 %) from the clean and the noisy map."""
import math

import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import helical as hx

UNIT_22 = np.array([[38, 0, 0], [30, 12, 6], [44, -8, -5], [24, -10, 3], [35, 5, -9]], float)


def _amyloid_unit():
    t = np.linspace(0, 1, 24)                         # one cross-beta layer: an S-shaped chain across the axis
    return np.stack([-40 + 80 * t, 12 * np.sin(2 * np.pi * t * 1.5) + 4, np.zeros_like(t)], 1)


CASES = {"22/60": dict(rise=22.0, twist=60.0, apix=2.0, b=96, sig=3.0, unit=UNIT_22),
         "4.75/-1": dict(rise=4.75, twist=-1.0, apix=1.0, b=128, sig=1.2, unit=_amyloid_unit())}


def _map(c, sym="C1"):
    pts = hx.helix_points(c["rise"], c["twist"], c["unit"], (-c["b"] * c["apix"] / 2, c["b"] * c["apix"] / 2), sym)
    return hx.points_to_map(pts, c["b"], c["apix"], c["sig"], dev=gpu.default())


def _fsc(a, b):
    A, B = torch.fft.rfftn(a), torch.fft.rfftn(b)
    n = a.shape[0]
    k = torch.fft.fftfreq(n, device=a.device)
    kz = torch.fft.rfftfreq(n, device=a.device)
    sh = (torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2) * n).round().long()
    sh = sh.clamp(max=n // 2).flatten()
    z = lambda v: torch.zeros(n // 2 + 1, device=a.device).index_add_(0, sh, v.flatten())   # noqa: E731
    return (z((A * B.conj()).real) / (z(A.abs() ** 2) * z(B.abs() ** 2)).sqrt().clamp_min(1e-12)).cpu().numpy()


def _res(f, n, apix):
    i = np.flatnonzero(f[1:] < 0.5)
    i = i[0] + 1 if len(i) else n // 2
    return n * apix / max(i - 0.5, 1)


def _cc_central(a, b, frac=0.8):
    h = int(0.5 * frac * a.shape[0])
    c = a.shape[0] // 2
    x, y = a[c - h:c + h].flatten(), b[c - h:c + h].flatten()
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


def test_geometry():
    s = hx.HelicalSymmetry(4.75, -1.0)
    assert s.handedness == "left" and math.isclose(s.pitch_a, 1710.0) and math.isclose(s.crossover_a, 855.0)
    assert hx.HelicalSymmetry(22.0, 60.0).subunits_per_turn == 6.0
    assert hx.HelicalSymmetry(1.0, 190.0).twist_deg == -170.0
    ang, dz = hx.screw_operators(22.0, 60.0, 100.0, "C2")
    assert len(ang) == 5 * 2 and ang[0] == 0 and dz[0] == 0             # k = -2..2, two Cn copies each
    # every operator maps the helix onto itself (as point sets)
    from scipy.spatial import cKDTree
    pts = hx.helix_points(22.0, 60.0, UNIT_22, (-300, 300), "D2")
    R, t = hx.screw_matrices(22.0, 60.0, 200.0, "D2")
    tree = cKDTree(pts)
    inner = pts[np.abs(pts[:, 2]) < 150]
    for Ri, ti in zip(R.numpy(), t.numpy()):
        d, _ = tree.query(inner @ Ri.T + ti)
        assert d.max() < 1e-3


@pytest.mark.parametrize("name", list(CASES))
def test_symmetrize_symmetric_map_unchanged(name):
    c = CASES[name]
    v = _map(c)
    s = hx.symmetrize_helical(v, c["apix"], c["rise"], c["twist"], z_percentage=0.3)
    cc = _cc_central(v, s)
    f = _fsc(v, s)
    print(f"{name}: cc {cc:.5f}, FSC(original, symmetrised) min {f[1:].min():.3f}, at Nyquist {f[-2]:.3f}")
    assert cc > 0.999
    assert f[1:-1].min() > 0.75
    # a wrong symmetry averages density away
    s2 = hx.symmetrize_helical(v, c["apix"], c["rise"] * 1.03, c["twist"] + (2.0 if abs(c["twist"]) > 10 else 0.3))
    assert _cc_central(v, s2) < 0.9
    assert hx.symmetry_cc(v, c["apix"], c["rise"], c["twist"]) > 0.999


def test_symmetrize_point_groups():
    c = dict(CASES["22/60"], twist=25.0)
    for sym in ("C3", "D1", "D3"):
        v = _map(c, sym)
        s = hx.symmetrize_helical(v, c["apix"], c["rise"], c["twist"], sym)
        assert _cc_central(v, s) > 0.998, sym
    v = _map(c, "C1")                                    # a C1 helix symmetrised as C3: changed
    assert _cc_central(v, hx.symmetrize_helical(v, c["apix"], c["rise"], c["twist"], "C3")) < 0.9


@pytest.mark.parametrize("name", list(CASES))
def test_symmetrize_improves_noisy_map(name):
    c = CASES[name]
    v = _map(c)
    g = torch.Generator(device="cpu").manual_seed(0)
    noisy = v + 3 * float(v.std()) * torch.randn(v.shape, generator=g).to(v.device)
    zp = 0.3 if c["rise"] < 10 else 0.6                  # 22 A rise: ~2.6 copies per voxel at 30 %, 5 at 60 %
    s = hx.symmetrize_helical(noisy, c["apix"], c["rise"], c["twist"], z_percentage=zp)
    f0, f1 = _fsc(v, noisy), _fsc(v, s)
    r0, r1 = _res(f0, c["b"], c["apix"]), _res(f1, c["b"], c["apix"])
    print(f"{name}: FSC 0.5 to the truth {r0:.2f} -> {r1:.2f} A, mean FSC {f0[1:].mean():.3f} -> {f1[1:].mean():.3f}")
    assert f1[1:].mean() > f0[1:].mean() + 0.05
    assert r1 < r0


@pytest.mark.parametrize("name", list(CASES))
def test_search_recovers_rise_and_twist(name):
    c = CASES[name]
    v = _map(c)
    g = torch.Generator(device="cpu").manual_seed(1)
    noisy = v + 3 * float(v.std()) * torch.randn(v.shape, generator=g).to(v.device)
    rr = (0.5 * c["rise"], 2.2 * c["rise"]) if c["rise"] > 10 else (3.0, 7.0)
    tr = (-180.0, 180.0) if c["rise"] > 10 else (-5.0, 5.0)
    for label, m in (("clean", v), ("noisy", noisy)):
        cands, info = hx.search_helical_symmetry(m, c["apix"], rr, tr, log=None)
        best = cands[0]
        print(f"{name} {label}: rise {best.rise_a:.4f} A, twist {best.twist_deg:.4f} deg (score {best.score:.3f}, "
              f"{best.k_max} steps), {info['seconds']} s")
        assert abs(best.rise_a - c["rise"]) <= 0.01 * c["rise"]
        assert abs(best.twist_deg - c["twist"]) <= 0.01 * abs(c["twist"])


def test_search_reports_cn():
    c = dict(CASES["22/60"], twist=25.0)
    v = _map(c, "C3")
    cands, info = hx.search_helical_symmetry(v, c["apix"], (15.0, 30.0), (-60.0, 60.0), sym="C3", log=None)
    on, ctrl = info["cn_scores"]["C3"]
    assert on > 0.95 and ctrl < 0.6
    assert abs(cands[0].rise_a - 22.0) < 0.22 and abs(cands[0].twist_deg - 25.0) < 0.25


def test_search_figure(tmp_path):
    c = CASES["22/60"]
    cands, info = hx.search_helical_symmetry(_map(c), c["apix"], (10.0, 50.0), (-180.0, 180.0), log=None)
    hx.search_figure(str(tmp_path / "search.png"), info, cands)
    assert (tmp_path / "search.png").exists()


def test_lowpass_any_box_shape():
    """helical._lowpass filters a box cut along z ((bz, b, b), e.g. a filament map's central part) per axis, as the
    cube it came from; CylindricalCorrelation(res_a=) low-passes such boxes too (it used to skip them)."""
    from celeris.masking import _lowpass as cube_lowpass
    dev = gpu.default()
    g = torch.Generator(device="cpu").manual_seed(4)
    v = torch.randn(48, 48, 48, generator=g).to(dev)
    assert torch.allclose(hx._lowpass(v, 2.0, 10.0), cube_lowpass(v, 2.0, 10.0), atol=1e-5)
    # plane waves along each axis of a (32, 48, 40) box: 6 A period removed at 12 A, 30 A kept
    bz, by, bx = 32, 48, 40
    z, y, x = torch.meshgrid(*(torch.arange(n, device=dev, dtype=torch.float32) for n in (bz, by, bx)), indexing="ij")
    for coord, n in ((z, bz), (y, by), (x, bx)):
        for period_px, kept in ((3.0 * n / round(n / 3.0), False), (n / round(n / 15.0), True)):
            w = torch.cos(2 * math.pi * coord / period_px)
            out = hx._lowpass(w, 2.0, 12.0)
            assert (float(out.norm() / w.norm()) > 0.99) == kept, (n, period_px)
    # the correlation of a cut box with res_a: its lag-0 peak is that of the low-passed box
    c = CASES["22/60"]
    m = _map(c)[24:72]
    noisy = m + 2 * float(m.std()) * torch.randn(m.shape, generator=g).to(m.device)
    cc_lp = hx.CylindricalCorrelation(noisy, c["apix"], res_a=12.0)
    cc_ref = hx.CylindricalCorrelation(hx._lowpass(noisy, c["apix"], 12.0), c["apix"])
    cc_raw = hx.CylindricalCorrelation(noisy, c["apix"])
    assert abs(cc_lp.width_z_a - cc_ref.width_z_a) < 1e-3 and cc_lp.width_z_a > 1.5 * cc_raw.width_z_a


def test_dihedral_axis_recentred():
    """A D2 helix whose 2-fold axes drifted (turned 6 deg about z, moved 0.3 rise along it, as a refinement's map can):
    a flip about x at z = 0 averages two misaligned copies; dihedral_axis="find" flips about the 2-fold nearest it
    (one of the drifted lattice (6 + j twist / 2 + 90 m deg, 0.3 rise + j rise / 2)) and keeps the map."""
    c = dict(CASES["22/60"], twist=25.0)
    rise, tw, apix = c["rise"], c["twist"], c["apix"]
    al, dz = 6.0, 0.3 * rise
    pts = hx.helix_points(rise, tw, c["unit"], (-c["b"] * apix / 2 - 30, c["b"] * apix / 2 + 30), "D2")
    a = math.radians(al)
    pts = np.stack([pts[:, 0] * math.cos(a) - pts[:, 1] * math.sin(a), pts[:, 0] * math.sin(a) + pts[:, 1] * math.cos(a),
                    pts[:, 2] + dz], 1)
    v = hx.points_to_map(pts, c["b"], apix, c["sig"], dev=gpu.default())
    g = torch.Generator(device="cpu").manual_seed(2)
    noisy = v + 1.0 * float(v.std()) * torch.randn(v.shape, generator=g).to(v.device)
    fd = hx.find_dihedral_axis(hx.symmetrize_helical(noisy, apix, rise, tw, "C2"), apix, rise, tw, 2)
    j = round((fd["z0_a"] - dz) / (0.5 * rise))
    assert abs(fd["z0_a"] - dz - j * 0.5 * rise) < 0.15, fd
    dphi = (fd["phi0_deg"] - al - j * 0.5 * tw) % 90.0
    assert min(dphi, 90.0 - dphi) < 0.5, fd
    assert fd["cc"] > fd["cc_at_origin"] + 0.1, fd
    s_fixed = hx.symmetrize_helical(noisy, apix, rise, tw, "D2")
    s_found = hx.symmetrize_helical(noisy, apix, rise, tw, "D2", dihedral_axis="find")
    s_true = hx.symmetrize_helical(noisy, apix, rise, tw, "D2", dihedral_axis=(al - 0.5 * tw, dz - 0.5 * rise))
    s_c2 = hx.symmetrize_helical(noisy, apix, rise, tw, "C2")
    cc_fixed, cc_found, cc_true, cc_c2 = (_cc_central(v, m) for m in (s_fixed, s_found, s_true, s_c2))
    print(f"D2 drifted: cc with the truth, 2-fold fixed {cc_fixed:.4f}, found {cc_found:.4f}, true {cc_true:.4f}, "
          f"C2 only {cc_c2:.4f} ({fd})")
    assert cc_found > cc_c2 + 0.005 and cc_found > cc_true - 0.003 and cc_found > cc_fixed + 0.1
    # an undrifted D2 helix: the axis found is x at z = 0 (or an equivalent), the map unchanged
    v0 = _map(c, "D2")
    fd0 = hx.find_dihedral_axis(v0, apix, rise, tw, 2)
    assert abs(fd0["z0_a"]) < 0.15 and min(abs(fd0["phi0_deg"]) % 90, 90 - abs(fd0["phi0_deg"]) % 90) < 0.5, fd0
    assert _cc_central(v0, hx.symmetrize_helical(v0, apix, rise, tw, "D2", dihedral_axis="find")) > 0.998


@pytest.mark.parametrize("rise,twist,apix", [(4.75, -1.0, 1.0), (1.3997, 22.0363, 0.9136)])
def test_symmetrize_weights_match_the_shifted_data(rise, twist, apix):
    """A constant map stays constant: each copy's weight is shifted with the same Fourier phase as its data (the
    analytic slab weights were up to 0.7 % off: a modulation along z)."""
    v = torch.ones(128, 64, 64, device=gpu.default())
    s = hx.symmetrize_helical(v, apix, rise, twist, z_percentage=0.3)
    assert float((s[:, 22:42, 22:42] - 1).abs().max()) < 1e-4


@pytest.mark.parametrize("b", [64, 65])
@pytest.mark.parametrize("sym,rise,twist", [("C1", 9.0, 37.0), ("C3", 9.0, 37.0), ("C4", 9.0, 37.0),
                                            ("D1", 9.0, 37.0), ("D2", 9.0, 37.0), ("C1", 1.3, 22.0)])
def test_symmetrize_rows_equals_the_full_map_in_its_rows(b, sym, rise, twist):
    """symmetrize_helical(rows=) (symmetry_cc's central slab) gives the full result in those rows, for Cn and Dn (a
    Dn map's 2-fold reads the mirrored rows: rows is ignored there), even and odd boxes; symmetry_cc is unchanged."""
    torch.manual_seed(0)
    apix, zp = 2.0, 0.3
    unit = np.array([[30.0, 0.0, 0.0], [36.0, 8.0, 4.0]])
    v = hx.points_to_map(hx.helix_points(rise, twist, unit, (-b * apix / 2, b * apix / 2), sym), b, apix, 3.0,
                         dev=torch.device("cpu"))
    v = v + 0.3 * torch.randn(v.shape)
    h = max(1, int(0.5 * zp * b))
    rows = (b // 2 - h, b // 2 + h)
    full = hx.symmetrize_helical(v, apix, rise, twist, sym, zp)
    part = hx.symmetrize_helical(v, apix, rise, twist, sym, zp, rows=rows)
    a, c = full[rows[0]:rows[1]], part[rows[0]:rows[1]]
    assert float((a - c).abs().max()) <= 1e-5 * float(a.abs().max())
    x, y = v[rows[0]:rows[1]].double(), a.double()
    x, y = x - x.mean(), y - y.mean()
    ref = float((x * y).sum() / (x.norm() * y.norm()))
    assert abs(hx.symmetry_cc(v, apix, rise, twist, sym, zp) - ref) < 1e-6


def test_refine_symmetry_keeps_to_its_window_on_a_map_smooth_along_z():
    """refine_symmetry's first grid has a step of the lag-0 peak's width / K / 3. On a map whose correlation along z
    barely falls (subunits unresolved along the axis, the density faded towards the box's ends) that step was five
    times the window, so the first grid was rise +- step and the finer levels searched +- 3 steps about it: a 4.75 A
    rise "refined within 2 %" came back 2.43 A (the caller's bounds, where given, were the only limit). The first
    step is FIRST_STEP_WINDOWS windows at most (two: a step of up to two windows is an ordinary short box at low
    resolution, whose grid stays as it was), so the result stays within ten windows of the start."""
    b, apix, rise, twist = 96, 2.0, 4.75, -1.1
    dev = gpu.default()
    pts = hx.helix_points(rise, twist, np.array([[30.0, 0, 0], [22.0, 6.0, 2.0]]), (-b * apix / 2, b * apix / 2))
    v = hx.points_to_map(pts, b, apix, 3.0, dev=dev)
    c = torch.arange(b, dtype=torch.float32, device=dev) - b // 2
    Z, Y, X = torch.meshgrid(c, c, c, indexing="ij")
    env = hx._cosine_edge(torch.sqrt(X * X + Y * Y + Z * Z), 0.35 * b - 4, 0.35 * b + 4)
    g = torch.Generator().manual_seed(0)
    m = v * env + 0.3 * float(v.std()) * torch.randn(v.shape, generator=g).to(dev)
    cc = hx.CylindricalCorrelation(m, apix, 0.0, 40.0, 0.9)
    start, frac = rise * 1.005, 0.02
    assert cc.width_z_a / cc.k_max(start) / 3 > frac * start          # the case: a step wider than the window
    r = hx.refine_symmetry(None, apix, start, twist + 0.3, cc=cc, rise_frac=frac, twist_range_deg=1.0)
    # (one first step, the second level's 3 steps and the third's 3 / 5 about the best: 4.6 steps of <= 2 windows)
    reach = 5 * hx.FIRST_STEP_WINDOWS
    assert abs(r["rise_a"] - start) <= reach * frac * start, r
    assert abs(r["twist_deg"] - (twist + 0.3)) <= reach * 1.0, r
    assert 4.6 * cc.width_z_a / cc.k_max(start) / 3 > 2 * reach * frac * start   # (unlimited: twice as far and more)
    # a resolved lattice (first step far inside the window) is searched as before
    cc2 = hx.CylindricalCorrelation(v, apix, 0.0, 40.0, 0.9)
    assert cc2.width_z_a / cc2.k_max(start) / 3 < frac * start
    r2 = hx.refine_symmetry(None, apix, start, twist + 0.3, cc=cc2, rise_frac=frac, twist_range_deg=1.0)
    assert abs(r2["rise_a"] - rise) < 0.02 and abs(r2["twist_deg"] - twist) < 0.02, r2

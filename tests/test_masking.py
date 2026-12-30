# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Solvent masks (masking.py) on a synthetic map with known density: the automatic mask holds all of it and little
else, the threshold comes from the half-map noise, and the user choices (segments, include / exclude regions,
inversion) do what they say.

    pytest -q tests/test_masking.py
"""
import math

import torch

from celeris import masking as mk

N, APIX = 96, 2.0


def _maps(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = (torch.arange(N, dtype=torch.float32) + 0.5) * APIX
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    blob = lambda cx, cy, cz, s: torch.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * s * s))
    v = blob(70, 96, 96, 12) + blob(122, 96, 96, 12)                       # two domains 52 A apart, along x
    noise = lambda: 0.05 * torch.randn(v.shape, generator=g)
    return v, v + noise(), v + noise()


def test_auto_mask_holds_the_density():
    v, h1, h2 = _maps()
    info = {}
    m = mk.auto_mask(0.5 * (h1 + h2), APIX, res_a=8.0, k_sigma=5.0, halves=(h1, h2), info=info)
    dens = v > 0.1 * v.max()
    assert float(m[dens].min()) > 0.99                                    # nothing of the particle cut
    assert float(m.mean()) < 0.25                                         # and not the whole box
    assert info["threshold_sigma"] >= 4.9 and info["pieces_kept"] == 1


def test_user_choices():
    v, h1, h2 = _maps()
    avg = 0.5 * (h1 + h2)
    m_all, _, lab = mk.make_mask(avg, APIX, lowpass_a=10.0, threshold=0.2, n_segments=4)
    assert lab is not None and int(lab.max()) >= 2
    # the segment holding the left domain's centre only
    s_left = int(lab[48, 48, 35])
    m_left, _, _ = mk.make_mask(avg, APIX, lowpass_a=10.0, threshold=0.2, n_segments=4, segments=(s_left,))
    assert float(m_left[48, 48, 35]) > 0.99 and float(m_left[48, 48, 61]) < 0.01
    # exclude the right domain with a sphere, include an empty region with a box
    m_ex, _, _ = mk.make_mask(avg, APIX, lowpass_a=10.0, threshold=0.2, n_segments=0,
                              exclude=[mk.parse_region("sphere 122 96 96 30")],
                              include=[mk.parse_region("box 20 20 20 30 30 30")])
    assert float(m_ex[48, 48, 61]) < 0.01 and float(m_ex[48, 48, 35]) > 0.99 and float(m_ex[12, 12, 12]) > 0.99
    m_inv, _, _ = mk.make_mask(avg, APIX, lowpass_a=10.0, threshold=0.2, n_segments=0, invert=True)
    assert torch.allclose(m_inv, 1 - m_all, atol=1e-6)


def test_mask_report_flags_a_cut():
    v, h1, h2 = _maps()
    m, _, _ = mk.make_mask(0.5 * (h1 + h2), APIX, lowpass_a=10.0, threshold=0.2, n_segments=0,
                           exclude=[mk.parse_region("sphere 122 96 96 30")])
    r = mk.mask_report(m, APIX, 0.5 * (h1 + h2))
    assert r["density_outside"] > 0.2


def test_refinement_mask_modes():
    """Refinement mask settings: auto (dynamic), static (made once from the starting map), none / sphere, and a clear
    error for anything else."""
    import pytest
    from celeris.jobs import solvent_mask_arg
    v, h1, h2 = _maps()
    sig = 0.5 * (h1 + h2)
    args = (None, N, APIX, [sig], 8.0, 150.0)
    assert solvent_mask_arg(None, "auto", *args[1:], log=lambda *a: None) == "auto"
    assert solvent_mask_arg(None, "none", *args[1:]) is None and solvent_mask_arg(None, "sphere", *args[1:]) is None
    m = solvent_mask_arg(None, "static", *args[1:], log=lambda *a: None)
    assert torch.is_tensor(m) and m.shape == sig.shape and 0.01 < float(m.mean()) < 0.6
    assert float(m[v > 0.1 * v.max()].min()) > 0.99
    two = solvent_mask_arg(None, "static", N, APIX, [sig, sig], 8.0, 150.0, log=lambda *a: None)
    assert isinstance(two, list) and len(two) == 2
    with pytest.raises(ValueError):
        solvent_mask_arg(None, "bogus", *args[1:])


def test_gpu_soft_edge_is_scipys():
    """auto_mask's edge on a GPU (_soften_near: distances only up to extend + soft, three 1D passes) equals scipy's
    exact distance transform (_soften), here on the CPU."""
    import numpy as np
    from scipy import ndimage
    rng = np.random.default_rng(0)
    core = ndimage.binary_dilation(rng.random((48, 48, 48)) > 0.997, iterations=3)
    core[:4, :4, :4] = True                     # touching the box's edge
    for vox, ext, soft in ((1.0, 3.0, 6.0), (1.7, 1.0, 4.0), (2.5, 0.0, 2.0), (0.8, 6.0, 8.0)):
        a = mk._soften(core, vox, ext, soft)
        b = mk._soften_near(torch.as_tensor(core), vox, ext, soft).numpy()
        assert np.abs(a - b).max() < 1e-5, (vox, ext, soft, np.abs(a - b).max())


# ------------------------------------------------------------------------------------------------ the cut check
def _tube(seed=0, noise=0.6, n=64, apix=5.0):
    """A hollow tube along z (wall at radius 100 A), one side 4 x the other with the bright side turning with z (a
    helical modulation), at ~30 A resolution, and two noisy half maps: white noise, so auto_mask's 15 A low-pass keeps
    noise the 30 A map holds no signal in - the case where the automatic mask kept one side of each section."""
    g = torch.Generator().manual_seed(seed)
    r = (torch.arange(n, dtype=torch.float32) - n // 2) * apix
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    rho, phi = torch.sqrt(x ** 2 + y ** 2), torch.atan2(y, x)
    v = torch.exp(-((rho - 100.0) ** 2) / (2 * 15.0 ** 2)) * (1 + 0.6 * torch.cos(phi - 2 * math.pi * z / 160.0))
    v = mk._lowpass(v, apix, 30.0)
    h1, h2 = (v + noise * torch.randn(v.shape, generator=g) for _ in range(2))
    return v, h1, h2, mk._lowpass(0.5 * (h1 + h2), apix, 30.0)     # (the map: filtered as a job's FSC weighting does)


def test_checked_mask_covers_a_tube_with_one_bright_side():
    """auto_mask at the map's own resolution (lowpass_for: 1.5 x 30 A, no 15 A cap) keeps the whole wall; the old 15 A
    low-pass cut it (one side of each section), and the check widens such a mask (the safety net)."""
    v, h1, h2, avg = _tube()
    wall = v > 0.2 * v.max()
    rec0 = {}
    m0 = mk.checked_auto_mask(avg, 5.0, res_a=30.0, record=rec0, k_sigma=5.0, halves=(h1, h2))
    assert rec0["kind"] == "auto" and rec0["lowpass_a"] == 45.0 and rec0["density_outside"] <= mk.OUTSIDE_MAX
    assert torch.equal(m0, mk.auto_mask(avg, 5.0, res_a=30.0, k_sigma=5.0, halves=(h1, h2)))
    assert float((m0[wall] < 0.05).float().mean()) < 0.01 and float(m0.mean()) < 0.6
    old = mk.auto_mask(avg, 5.0, lowpass_a=15.0, k_sigma=5.0, halves=(h1, h2))      # a low-pass capped at 15 A
    assert float((old[wall] < 0.05).float().mean()) > 0.2            # leaves part of the wall out ...
    assert mk.density_outside(avg, old, 5.0) > 0.2                   # ... and the check sees it
    rec = {}
    m = mk.checked_auto_mask(avg, 5.0, lowpass_a=15.0, record=rec, k_sigma=5.0, halves=(h1, h2))
    assert rec["kind"] == "auto widened" and rec["density_outside"] <= mk.OUTSIDE_MAX < rec["density_outside_first"]
    assert rec["steps"] and rec["warning"] and "widened" in rec["warning"]
    assert float((m[wall] < 0.05).float().mean()) < 0.01 and float(m[wall].mean()) > 0.95     # the whole circumference
    assert float(m.mean()) < 0.6                                      # and not the box


def test_lowpass_of_maps_finer_than_10_A_is_unchanged():
    """Maps finer than 10 A get exactly the mask of the rule min(15, max(8, 1.5 res)): the same
    low-pass and the same tensor for a compact SPA-like map at 3 - 8 A; coarser maps their own resolution, at most a
    quarter of the box."""
    for r in (2.0, 3.0, 4.5, 5.33, 8.0, 9.99, 10.0):
        for box in (40.0, 120.0, 300.0, 600.0):
            assert mk.lowpass_for(r, box) == min(15.0, max(8.0, 1.5 * r)), (r, box)
    assert mk.lowpass_for(30.0, 600.0) == 45.0 and mk.lowpass_for(30.0, 144 * 5.0) == 45.0
    assert mk.lowpass_for(60.0, 200.0) == 50.0 and mk.lowpass_for(30.0, 40.0) == 15.0    # a quarter of the box, >= 15
    v, h1, h2 = _maps()
    avg = 0.5 * (h1 + h2)
    for r in (3.0, 4.0, 5.5, 8.0):
        old_lp = min(15.0, max(8.0, 1.5 * r))
        m_new = mk.auto_mask(avg, APIX, res_a=r, k_sigma=5.0, halves=(h1, h2))
        assert torch.equal(m_new, mk.auto_mask(avg, APIX, lowpass_a=old_lp, k_sigma=5.0, halves=(h1, h2))), r
        rec = {}
        assert mk.checked_auto_mask(avg, APIX, res_a=r, record=rec, k_sigma=5.0, halves=(h1, h2)) is not None
        assert rec["kind"] == "auto" and "warning" not in rec, (r, rec)


def _blobs(n=64, apix=5.0):
    """64 equal Gaussian blobs on a 4 x 4 x 4 lattice (80 A apart) and its centres (A from the box centre)."""
    r = (torch.arange(n, dtype=torch.float32) - n // 2) * apix
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    c = [(a, b, d) for a in (-120.0, -40.0, 40.0, 120.0) for b in (-120.0, -40.0, 40.0, 120.0)
         for d in (-120.0, -40.0, 40.0, 120.0)]
    v = sum(torch.exp(-((z - a) ** 2 + (y - b) ** 2 + (x - d) ** 2) / (2 * 8.0 ** 2)) for a, b, d in c)
    return v, (z, y, x), c


def test_guard_small_or_fragmented_mask():
    """The guard: one blob of 64 left out (~1.6 % of the strong density outside) passes in a mask of one piece, but
    not in a mask of 63 pieces (a fragmented mask may leave at most GUARD_OUTSIDE); checked_auto_mask widens such a
    first mask and says why."""
    v, (z, y, x), c = _blobs()
    apix = 5.0
    sd = mk.StrongDensity(v, apix)
    near = [((z - a) ** 2 + (y - b) ** 2 + (x - d) ** 2).sqrt() < 25.0 for a, b, d in c]
    pieces = torch.stack(near[:-1]).any(0).float()                   # 63 spheres
    one = (~near[-1]).float()                                         # everything but the last blob: one piece
    jp, jo = sd.judge(pieces), sd.judge(one)
    assert mk.GUARD_OUTSIDE < jp["density_outside"] < mk.OUTSIDE_MAX and abs(jo["density_outside"] - jp["density_outside"]) < 1e-3
    assert jp["pieces"] == 63 and jp["suspect"] and not jp["passes"] and jp["limit"] == mk.GUARD_OUTSIDE
    assert jo["pieces"] == 1 and not jo["suspect"] and jo["passes"]
    # checked_auto_mask: a first mask of that shape (here given by a stand-in auto_mask) is not kept silently
    real = mk.auto_mask

    def first_fragmented(vmap, apix_, res_a=None, lowpass_a=None, **kw):
        return pieces if lowpass_a is None else real(vmap, apix_, res_a=res_a, lowpass_a=lowpass_a, **kw)
    import pytest
    mp = pytest.MonkeyPatch()
    mp.setattr(mk, "auto_mask", first_fragmented)
    try:
        rec = {}
        m = mk.checked_auto_mask(v, apix, res_a=10.0, record=rec, k_sigma=5.0)
    finally:
        mp.undo()
    assert rec["kind"] in ("auto widened", "sphere") and rec["first_suspect"] and rec["first_pieces"] == 63
    assert "small or fragmented" in rec["warning"]
    if m is not None:
        assert sd.outside(m) <= mk.GUARD_OUTSIDE or sd.judge(m)["passes"]


def test_checked_mask_falls_back_to_the_sphere():
    """No automatic mask holds the density (a 'map' of pure noise: its strong voxels are everywhere): the sphere given,
    and the record says so."""
    g = torch.Generator().manual_seed(1)
    h1, h2 = torch.randn(N, N, N, generator=g), torch.randn(N, N, N, generator=g)
    sph = torch.ones(N, N, N) * 0.5
    rec = {}
    m = mk.checked_auto_mask(0.5 * (h1 + h2), APIX, res_a=8.0, sphere=sph, record=rec, k_sigma=5.0, halves=(h1, h2))
    assert rec["kind"] == "sphere" and m is sph and "soft sphere" in rec["warning"]
    assert len(rec["steps"]) == 4 and rec["density_outside_first"] > mk.OUTSIDE_MAX


def test_checked_mask_of_a_compact_particle_is_auto_masks():
    """A mask that passes is auto_mask's, bit for bit (SPA maps whose mask holds the particle do not change)."""
    v, h1, h2 = _maps()
    avg = 0.5 * (h1 + h2)
    m0 = mk.auto_mask(avg, APIX, res_a=8.0, k_sigma=5.0, halves=(h1, h2))
    rec = {}
    m = mk.checked_auto_mask(avg, APIX, res_a=8.0, record=rec, k_sigma=5.0, halves=(h1, h2))
    assert torch.equal(m, m0) and rec["kind"] == "auto" and not rec["steps"] and "warning" not in rec
    assert rec["density_outside"] <= mk.OUTSIDE_MAX
    from celeris.jobs import report_mask
    rec2 = {}
    assert torch.equal(report_mask(avg, APIX, 8.0, h1, h2, record=rec2), m0) and rec2["kind"] == "auto"


def test_helical_mask_is_checked_by_its_cross_section():
    """A helical FSC mask tapers beyond its central z_percentage by design: the check counts only what lies outside
    its cross-section (along_z), so a cylinder that holds the tube passes and one too narrow does not."""
    from celeris.helical import helical_masks
    v, h1, h2, avg = _tube(noise=0.1)
    wide = helical_masks(64, 5.0, 150.0, 0.0, 0.3, "cpu")[1]
    narrow = helical_masks(64, 5.0, 80.0, 0.0, 0.3, "cpu")[1]
    assert mk.density_outside(avg, wide, 5.0) > 0.3                  # the z taper, counted plainly
    assert mk.check_given_mask(avg, wide, 5.0, kind="helical")["density_outside"] <= mk.OUTSIDE_MAX
    rec = mk.check_given_mask(avg, narrow, 5.0, kind="helical")
    assert rec["density_outside"] > mk.OUTSIDE_MAX and "cuts the particle" in rec["warning"]


def test_model_files_replaces_a_cutting_automatic_mask(tmp_path, monkeypatch):
    """refinecore.model_files(check=True): a refinement's last automatic mask that cuts the particle is replaced by a
    checked report mask made from the map before masking - mask.mrc, map.mrc, the headline, the views and the FSC set
    all in the new mask, with the warning; a mask that holds the particle is kept; without the map before masking
    there is nothing to check (a note)."""
    from types import SimpleNamespace as N

    from celeris import abinitio as ab
    from celeris import fscset
    from celeris import refinecore as rc
    from celeris.jobs import solvent_mask_summary
    from celeris.maputil import read_mrc
    v, h1, h2, avg = _tube()
    apix, box_a = 5.0, 64 * 5.0
    cut = mk.auto_mask(avg, apix, lowpass_a=15.0, k_sigma=5.0, halves=(h1, h2))   # a cutting automatic mask (the old
                                                                                    # 15 A rule)
    assert mk.density_outside(avg, cut, apix) > 0.2
    job = N(out=lambda nm: str(tmp_path / nm))
    clf = N(p=N(diameter_a=300.0), envelope_a=None)
    rec = {}
    m = rc.model_files(job, clf, avg * cut, h1, h2, apix, 30.0, mask=cut, nomask=avg, check=True, record=rec)
    assert rec["kind"] == "dynamic" and rec["replaced"] and rec["density_outside"] > 0.2
    assert rec["report"]["kind"] == "auto" and rec["report"]["density_outside"] <= mk.OUTSIDE_MAX   # (30 A low-pass)
    assert rec["warning"].startswith("the refinement's last automatic mask cut the particle")
    assert "checked solvent mask" in rec["warning"]
    assert mk.density_outside(avg, m, apix) <= mk.OUTSIDE_MAX
    written, _ = read_mrc(str(tmp_path / "mask.mrc"))
    assert torch.allclose(torch.as_tensor(written), m.float(), atol=1e-5)               # mask.mrc = the new mask
    mp, _ = read_mrc(str(tmp_path / "map.mrc"))
    assert torch.allclose(torch.as_tensor(mp), (avg * m).float(), atol=1e-5)            # map.mrc in it
    assert torch.allclose(rc.masked_view(avg * cut, avg, m, rec), avg * m)               # the views too
    # the headline: the corrected FSC in the new mask, not the engine's number in its cutting mask
    fsc_new = ab.corrected_masked_fsc(h1, h2, m)
    res_new = ab.resolution_from_fsc(fsc_new, box_a)
    res_cut_now = ab.resolution_from_fsc(ab.corrected_masked_fsc(h1, h2, cut), box_a)
    with monkeypatch.context() as mp_:              # the cutting mask read finer (RELION's correction alone; with
        mp_.setenv("CELERIS_FSC_LEAKAGE", "0")      # abinitio.LEAK_TH's it reads no finer than the checked mask)
        res_cut = ab.resolution_from_fsc(ab.corrected_masked_fsc(h1, h2, cut), box_a)
    assert res_cut < res_new <= res_cut_now + 1e-6, (res_cut, res_new, res_cut_now)
    assert rc.headline_resolution(res_cut, True, rec, res_new) == res_new
    assert rc.headline_resolution(res_cut, True, {"kind": "dynamic"}, res_new) == res_cut    # kept: the engine's
    # the FSC set in the same mask agrees with that headline
    rep = fscset.report_halves(str(tmp_path), "", h1, h2, m, apix, diameter_a=300.0, corrected=fsc_new,
                               resolution_a=res_new, directional=False, regularised=False, band_edge=False,
                               log=lambda *a: None)
    assert abs(rep["fsc_set"]["resolution_corrected_a"] - res_new) < 0.01, rep["fsc_set"]
    # the summary: solvent_mask + the warning once
    summ = solvent_mask_summary({"warnings": []}, rec)
    assert summ["solvent_mask"] is rec and summ["warnings"] == [rec["warning"]]
    # a mask that holds the particle: kept (the same tensor), no warning
    rec2 = {}
    m2 = rc.model_files(job, clf, avg * m, h1, h2, apix, 30.0, mask=m, nomask=avg, check=True, record=rec2)
    assert m2 is m and not rec2.get("replaced") and "warning" not in rec2
    # no map before masking: not checked, said so
    rec3 = {}
    assert rc.model_files(job, clf, avg * cut, h1, h2, apix, 30.0, mask=cut, check=True, record=rec3) is cut
    assert "not checked" in rec3["note"]


def test_strong_density_falls_back_to_the_cpu(monkeypatch):
    """Out of memory while the check makes its strong-density map: made again on the CPU, the same number."""
    from celeris import gpu
    v, h1, h2, avg = _tube(noise=0.3)
    m = mk.auto_mask(avg, 5.0, res_a=30.0, k_sigma=5.0, halves=(h1, h2))
    want = mk.density_outside(avg, m, 5.0)
    make, calls = mk.StrongDensity._make, []

    def once(v_, nb, vox, lowpass_a=mk.OUTSIDE_LOWPASS_A):
        calls.append(1)
        if len(calls) == 1:
            raise gpu.OutOfMemoryError("test")
        return make(v_, nb, vox, lowpass_a)
    monkeypatch.setattr(mk.StrongDensity, "_make", staticmethod(once))
    sd = mk.StrongDensity(avg, 5.0)
    assert len(calls) == 2 and sd.device.type == "cpu" and sd.outside(m) == want


def test_report_mask_sphere_fallback_records_the_sphere():
    """report_mask builds the FSC sphere first: when no automatic mask holds the density, the record describes the
    sphere returned (its density outside, its share), not the rejected mask."""
    from celeris import abinitio as ab
    from celeris.jobs import report_mask
    g = torch.Generator().manual_seed(1)
    h1, h2 = torch.randn(N, N, N, generator=g), torch.randn(N, N, N, generator=g)
    rec, lines = {}, []
    m = report_mask(0.5 * (h1 + h2), APIX, 8.0, h1, h2, 150.0, record=rec, log=lines.append)
    sph = ab.fsc_sphere(N, 150.0, APIX, "cpu")
    assert rec["kind"] == "sphere" and torch.equal(m, sph)
    assert rec["box_share"] == round(float(sph.mean()), 4) and rec["density_outside"] < rec["density_outside_first"]
    assert "soft sphere" in rec["warning"] and "widened" not in rec["warning"] and any("warning" in x for x in lines)
    import pytest
    with pytest.raises(TypeError):
        report_mask(0.5 * (h1 + h2), APIX, 8.0, h1, h2, 150.0)             # no record: every caller must keep one


def test_model_files_keeps_a_peak_mask_and_warns(tmp_path):
    """mask_tighten peak / peak_edges (the kind of mask the user chose): check "warn" records the cut and warns, and
    keeps the mask (mask.mrc) - and the headline (refinecore.headline_resolution: not replaced)."""
    from types import SimpleNamespace as N_

    from celeris import refinecore as rc
    from celeris.maputil import read_mrc
    v, h1, h2, avg = _tube()
    apix = 5.0
    cut = mk.auto_mask(avg, apix, lowpass_a=15.0, k_sigma=5.0, halves=(h1, h2))
    job = N_(out=lambda nm: str(tmp_path / nm))
    clf = N_(p=N_(diameter_a=300.0), envelope_a=None)
    rec = {}
    m = rc.model_files(job, clf, avg * cut, h1, h2, apix, 30.0, mask=cut, nomask=avg, check="warn", record=rec)
    assert m is cut and rec["kept"] and not rec.get("replaced") and rec["density_outside"] > 0.2
    assert "cuts strong density" in rec["warning"] and "mask_tighten" in rec["warning"]
    written, _ = read_mrc(str(tmp_path / "mask.mrc"))
    assert torch.allclose(torch.as_tensor(written), cut.float(), atol=1e-5)
    assert rc.headline_resolution(9.0, True, rec, 20.0) == 9.0


def test_soft_edge_is_where_the_settings_put_it_on_a_coarse_map():
    """make_mask builds the soft edge on a grid fine enough for it: on a coarse map the working grid's voxel (a
    quarter of the low-pass) is larger than the whole edge, and the mask already fell off inside the thresholded
    surface (low-pass 22.5 A, extend 3 / soft 6: the 0.95 level 2.9 A inside, the 0.5 level at +2.8 A for +6 set;
    low-pass 45 A: extend 10 gave the 0.95 level at -1.8 A). A working voxel within half of soft_a is left as it was."""
    import math
    import numpy as np
    import torch
    from celeris import masking as mk

    def levels(n, apix, lp, ext, soft):
        g = torch.arange(n).float()
        c = (n // 2 + 0.37, n // 2 - 0.21, n // 2 + 0.13)
        z, y, x = torch.meshgrid(g, g, g, indexing="ij")
        d = torch.sqrt((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) * apix
        radius = 0.23 * n * apix
        m, info, _ = mk.make_mask((d <= radius).float(), apix, lowpass_a=lp, threshold=0.5, extend_a=ext, soft_a=soft)
        dd, v = d.reshape(-1).numpy(), m.reshape(-1).numpy()
        edges = np.linspace(0, dd.max(), int(dd.max() / (0.25 * apix)))
        i = np.digitize(dd, edges)
        p = (np.bincount(i, v, len(edges) + 1) / np.maximum(np.bincount(i, minlength=len(edges) + 1), 1))[1:-1]
        r = 0.5 * (edges[1:] + edges[:-1])[:len(p)]

        def cross(level):
            j = np.where((p[:-1] >= level) & (p[1:] < level))[0][-1]
            return r[j] + (p[j] - level) / (p[j] - p[j + 1]) * (r[j + 1] - r[j]) - radius
        return cross(0.95), cross(0.5), info
    hi, mid, info = levels(128, 2.0, 22.5, 3.0, 6.0)             # working voxel 5.6 A > soft_a / 2
    assert 128 * 2.0 / info["working_grid"] > 3.0
    assert hi > 1.0 and abs(mid - 6.0) < 1.5, (hi, mid)
    wide = levels(144, 5.0, 45.0, 10.0, 6.0)[0]                  # extend_a acts on a 45 A map (voxel 5 A)
    assert wide > 4.0, wide
    core = np.zeros((32, 32, 32), bool)
    core[10:20, 10:20, 10:20] = True
    same, vox = mk.edge_grid(core, 2.9, 128, 1.0, 6.0)           # voxel within soft_a / 2: the working grid
    assert same is core and vox == 2.9
    fine, vox = mk.edge_grid(core, 8.0, 128, 2.0, 6.0)
    assert fine.shape[0] == 128 and math.isclose(vox, 2.0) and fine.any()

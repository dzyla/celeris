# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The corrected masked FSC (abinitio.corrected_masked_fsc) on maps with a known answer (CPU, ~10 s).

Two half maps share a signal band-limited to shell K0 and carry independent noise above it, so their true FSC is 1 up
to K0 and 0 beyond; inside a tight mask the masked FSC stays high for many shells past K0 (the mask spreads the
correlation), and the phase-randomisation correction must bring it down right after the first randomised shell.

    pytest -q tests/test_wpa_fsc.py
"""
import torch

from celeris import abinitio as ab

N, K0 = 64, 12


def _shells(n):
    k = torch.fft.fftfreq(n) * n
    kz = torch.arange(n // 2 + 1, dtype=torch.float32)
    return torch.round(torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2))


def _halves(seed=0):
    g = torch.Generator().manual_seed(seed)
    kk = _shells(N)
    band = lambda v, lo: torch.fft.irfftn(torch.where((kk <= K0) == lo, torch.fft.rfftn(v), 0), s=(N,) * 3)
    s = band(torch.randn((N,) * 3, generator=g) * ab.sphere_mask(N, 12, 2, "cpu"), True)    # the object
    nz = lambda: band(torch.randn((N,) * 3, generator=g), False)
    return s + 0.05 * nz(), s + 0.05 * nz(), ab.sphere_mask(N, 12, 2, "cpu")


def test_correction_right_after_the_randomised_shell():
    h1, h2, mask = _halves()
    # (the correction itself: FSC bridge rule 1, which leaves a fall the measured shells confirm as it is; rule 2 flags
    # this fall inside the unmeasured run and returns the unmasked curve: tests/test_fsc_bridge_rule.py)
    f, f_m, f_r, f_un, k_r = ab.corrected_masked_fsc(h1, h2, mask, parts=True, bridge=1)
    assert k_r == K0 + 1
    assert float(f_m[K0 + 2]) > 0.8                         # the mask's correlation, uncorrected
    assert float(f[k_r + 1:k_r + 6].abs().max()) < 0.15, f[k_r:k_r + 6]
    # the 0.143 crossing: one shell past the band (shell k_r keeps the masked FSC); it was k_r + 3
    first_below = int(torch.nonzero(f[1:] < 0.143)[0]) + 1
    assert first_below == k_r + 1, (first_below, f[K0 - 1:K0 + 6])


def test_random_phases_hermitian_and_draws_averaged():
    """The randomised maps keep the power of every plane (kz = 0 included: independent random phases there are not
    Hermitian and irfftn dropped most of that plane), and averaging draws makes the result nearly seed-independent."""
    h1, h2, mask = _halves(1)
    one = [ab.corrected_masked_fsc(h1, h2, mask, seed=s, n_rand=1, bridge=False) for s in range(4)]
    four = [ab.corrected_masked_fsc(h1, h2, mask, seed=10 * s, n_rand=4, bridge=False) for s in range(4)]
    hi = slice(K0 + 2, N // 2)
    sd1 = torch.stack(one)[:, hi].std(0).mean()
    sd4 = torch.stack(four)[:, hi].std(0).mean()
    assert sd4 < 0.7 * sd1, (float(sd1), float(sd4))
    # Hermitian phases: a fully randomised map keeps the kz = 0 plane's power
    g = torch.Generator().manual_seed(0)
    ft = torch.fft.rfftn(h1)
    ph = torch.fft.rfftn(torch.randn(h1.shape, generator=g))
    x = torch.fft.rfftn(torch.fft.irfftn(ft.abs() * ph / ph.abs().clamp_min(1e-30), s=h1.shape))
    kept = float(x[:, :, 0].abs().pow(2).sum() / ft[:, :, 0].abs().pow(2).sum())
    assert 0.98 < kept < 1.02, kept


def test_sphere_fsc_is_the_sphere_masked_one():
    """The refinement report's "soft sphere" curve is the FSC inside the particle sphere: a shared particle inside it
    and independent noise everywhere correlate at low resolution only, like fsc_maps of the sphere-masked halves (not
    the refinement's own, solvent-mask corrected curve)."""
    import torch
    from celeris import abinitio as ab
    from celeris.jobs import sphere_fsc
    g = torch.Generator().manual_seed(0)
    b, apix = 48, 2.0
    zz, yy, xx = torch.meshgrid(*(torch.arange(b) - b // 2,) * 3, indexing="ij")
    blob = torch.exp(-(xx ** 2 + yy ** 2 + zz ** 2).float() / 30.0)
    h1 = blob + 0.05 * torch.randn(b, b, b, generator=g)
    h2 = blob + 0.05 * torch.randn(b, b, b, generator=g)
    f = sphere_fsc(h1, h2, 60.0, apix)
    m = ab.fsc_sphere(b, 60.0, apix, h1.device)
    assert f.shape == (b // 2 + 1,) and torch.allclose(f, ab.corrected_masked_fsc(h1, h2, m))
    assert f[2] > 0.9 and f[-3:].abs().max() < 0.3


def test_the_means_do_not_choose_the_randomisation_shell():
    """Shell 0 of the unmasked FSC is the correlation of two numbers, the maps' means: +1 or -1 by their signs. With
    means of opposite sign (zero-mean half maps) the randomisation started at shell 0: every shell randomised, the
    first correction did nothing and the tight-mask check never ran - another curve, and another resolution, for maps
    that differ only in their means."""
    from celeris.maputil import bridge_rule_scope, resolution_from_fsc
    h1, h2, mask = _halves()
    h1, h2 = h1 - h1.mean() + 1e-4, h2 - h2.mean() + 1e-4               # the same small positive mean
    g1, g2 = h1 - h1.mean() + 1e-4, h2 - h2.mean() - 1e-4               # means of opposite sign, all else equal
    assert float(ab.fsc_maps(g1, g2)[0]) < 0 < float(ab.fsc_maps(h1, h2)[0])
    for leak in (2, 0):                                                 # with and without the second correction
        with bridge_rule_scope(1, leak=leak):
            a = ab.corrected_masked_fsc(h1, h2, mask, parts=True)
            b = ab.corrected_masked_fsc(g1, g2, mask, parts=True)
        assert a[4] == b[4] == K0 + 1, (a[4], b[4])
        assert float((a[0] - b[0])[1:].abs().max()) < 0.02, (leak, a[0][K0 - 1:K0 + 6], b[0][K0 - 1:K0 + 6])
        assert resolution_from_fsc(a[0], float(N)) == resolution_from_fsc(b[0], float(N))
    many = ab.corrected_masked_fscs(g1, g2, [mask], bridge=1)[0]        # the several-masks version: the same shell
    with bridge_rule_scope(1):
        one = ab.corrected_masked_fsc(g1, g2, mask)
    assert float((many - one)[1:].abs().max()) < 1e-4
    assert ab.randomise_from(torch.tensor([-1.0, 0.99, 0.9, 0.7, 0.1])) == 3
    assert ab.randomise_from(torch.tensor([0.0, 0.99, 0.95])) == 2      # (never below 0.8: the last shell)


def test_fill_recovering_raises_only_dips_the_curve_leaves():
    """A dip right past the correction's start that the curve climbs back from (above 0.143) is raised to the value it
    recovers to, never above the curve before the correction; a fall that stays down, shells below 0.143 and a curve
    without a dip are left as they are."""
    cap = torch.full((12,), 0.95)
    dip = torch.tensor([1.0, 0.98, 0.95, 0.52, 0.63, 0.76, 0.84, 0.90, 0.88, 0.85, 0.80, 0.70])
    out, filled = ab.fill_recovering(dip, cap, 3, 11)
    assert filled == [3, 4, 5, 6] and torch.allclose(out[3:8], torch.tensor(0.90)) and out[8:].equal(dip[8:])
    out, filled = ab.fill_recovering(dip, torch.full((12,), 0.7), 3, 11)        # capped by the curve before it
    assert filled == [3, 4] and torch.allclose(out[3:5], torch.tensor(0.7)) and out[5:].equal(dip[5:])
    fall = torch.tensor([1.0, 0.98, 0.95, 0.05, 0.03, 0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert ab.fill_recovering(fall, cap, 3, 11)[1] == []
    low = dip.clone()
    low[3] = 0.10                                                               # below 0.143: never raised
    out, filled = ab.fill_recovering(low, cap, 3, 11)
    assert 3 not in filled and abs(float(out[3]) - 0.10) < 1e-6
    smooth = torch.linspace(0.99, 0.5, 12)
    assert ab.fill_recovering(smooth, cap, 3, 11)[1] == []
    out, filled = ab.fill_recovering(dip, cap, 3, 11, stop=5)                   # (the second correction: two shells)
    assert filled == [3, 4] and float(out[5]) == float(dip[5])


def test_relion_mode_is_relion_postprocess():
    """relion=True: randomised from the radius k_r (half of shell k_r stays intact), the masked FSC kept to shell
    k_r + 1, corrected from k_r + 2, no second correction (the rule the fixtures in tests/data/cleanroom pin)."""
    h1, h2, mask = _halves()
    f, f_m, f_r, f_un, k_r = ab.corrected_masked_fsc(h1, h2, mask, parts=True, bridge=False, relion=True)
    assert torch.allclose(f[:k_r + 2], f_m[:k_r + 2])
    j = k_r + 2
    assert abs(float(f[j]) - float((f_m[j] - f_r[j]) / (1 - f_r[j]))) < 1e-5
    assert (f.fsc_info or {}).get("leak_version") == 0 and "dip_filled" not in f.fsc_info
    g = ab.corrected_masked_fsc(h1, h2, mask, parts=True, bridge=False)
    assert float(f_r[k_r]) > float(g[2][k_r])               # fewer voxels of shell k_r randomised than by shells


def test_a_focus_mask_through_density_has_no_dip_and_the_same_crossing():
    """A rigid core joined to a moving domain, the mask on the core alone (cut on purpose through connected density, as
    a focus mask that leaves out a flexible domain): the first correction's formula dips past k_r and climbs back; with
    fill=True the curve does not, and its 0.143 crossing is the formula's (scripts/fsc_dip_eval.py's focus3 phantom).
    By default (abinitio.FILL_DIPS off) the curve keeps the formula's dip: inside a refinement the filled curve
    changed the run and lowered a held-out map's agreement with its model."""
    import numpy as np
    from scipy import ndimage
    from celeris.maputil import bridge_rule_scope, kgrid3, resolution_from_fsc
    n, apix = 96, 2.0
    k = kgrid3(n, "cpu")
    filt = lambda v, w: torch.fft.irfftn(torch.fft.rfftn(v) * w, s=v.shape)
    rng = np.random.default_rng(0)
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    core, dom = np.zeros((n,) * 3), np.zeros((n,) * 3)
    for _ in range(400):
        c = rng.normal(0, 6.5, 3) * np.array([1, 1, 1.6])
        b = np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * 1.2 ** 2))
        (core if c[2] < 0 else dom)[...] += b
    s = (core + dom).std()
    core = filt(torch.as_tensor(core / s, dtype=torch.float32), torch.exp(-300.0 * (k / (n * apix)) ** 2 / 4))
    dom = filt(torch.as_tensor(dom / s, dtype=torch.float32), (k <= n * apix / 12.0).float())   # the domain: 12 A
    t = core + dom
    gg = torch.Generator().manual_seed(7000)
    sd = 2.5 * float(t.std())
    h1, h2 = t + sd * torch.randn(t.shape, generator=gg), t + sd * torch.randn(t.shape, generator=gg)
    low = filt(core, (k <= n * apix / 8.0).float()).numpy()
    binary = low > np.quantile(low, 0.985)                  # the core only
    lab, nl = ndimage.label(binary)
    binary = lab == 1 + int(np.argmax(ndimage.sum(binary, lab, range(1, nl + 1))))
    d = ndimage.distance_transform_edt(~binary)
    mask = torch.as_tensor(np.where(d <= 1, 1.0, np.where(d <= 4, 0.5 * (1 + np.cos(np.pi * (d - 1) / 3)), 0.0)),
                           dtype=torch.float32)            # a 3 px cosine edge
    with bridge_rule_scope(2, leak=2):
        info = {}
        f, f_m, f_r, f_un, k_r = ab.corrected_masked_fsc(h1, h2, mask, parts=True, info=info, fill=True)
        dinfo = {}
        fd = ab.corrected_masked_fsc(h1, h2, mask, info=dinfo)               # the default: no fill
    formula = (f_m - f_r) / (1 - f_r)
    filled = info.get("dip_filled")
    assert filled, (info, formula[k_r + 1:k_r + 8])          # the case: a recovering dip
    assert filled[0] == k_r + 1
    p = filled[-1] + 1                                       # the shell the formula climbs back to
    assert float(formula[filled].min()) < float(formula[p]) - 0.02, formula[k_r + 1:p + 1]
    assert all(float(f[i]) >= float(formula[i]) - 1e-6 and float(f[i]) <= float(f_m[i]) + 1e-6 for i in filled)
    assert all(abs(float(f[i]) - min(float(f[p]), float(f_m[i]))) < 1e-5 for i in filled)     # raised to the recovery
    raw = f.clone()
    raw[filled] = formula[filled]
    assert resolution_from_fsc(f, float(n)) == resolution_from_fsc(raw, float(n))
    assert "dip_filled" not in dinfo and "leak_dip_filled" not in dinfo
    assert torch.allclose(fd[filled], formula[filled], atol=1e-5)           # the dip as the formula has it
    many = ab.corrected_masked_fscs(h1, h2, [mask], bridge=False)[0]        # the several-mask path: no fill either
    assert "dip_filled" not in (many.fsc_info or {})

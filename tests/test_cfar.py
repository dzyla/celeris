# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""cFAR as cryoSPARC defines it (diagnostics.cfar_of): min / max over cones of sum_r r^2 C_r from DC to each cone's first
crossing of 0.143. The plain sum of the clipped curve to Nyquist reads anisotropic maps too high.

    pytest -q tests/test_cfar.py
"""
import numpy as np

from celeris.diagnostics import cfar_of


def _cone(n, cross, tail=0.1):
    """A cone's FSC: 1 at DC, falling linearly to 0.143 at shell `cross`, then noise-level `tail` to Nyquist."""
    r = np.arange(n, dtype=float)
    c = np.where(r <= cross, 1 - (1 - 0.143) * r / cross, tail)
    c[0] = 1.0
    return c


def test_isotropic_is_one():
    curves = np.stack([_cone(48, 30)] * 5)
    assert cfar_of(curves) == 1.0


def test_weighted_to_the_crossing():
    n = 48
    curves = np.stack([_cone(n, 30), _cone(n, 30), _cone(n, 10)])
    r = np.arange(1, n)

    def area(c):                                   # by hand: r^2-weighted, shells before the first one under 0.143
        cc = c[1:]
        k = int(np.argmax(cc < 0.143)) if (cc < 0.143).any() else len(cc)
        return float((cc[:k] * r[:k] ** 2).sum())
    want = area(curves[2]) / area(curves[0])
    assert abs(cfar_of(curves) - want) < 1e-12
    old = np.clip(curves[:, 1:], 0, 1).sum(1)      # the old unweighted area to Nyquist: much higher
    assert old.min() / old.max() > 3 * cfar_of(curves)


def test_a_cone_that_never_crosses_counts_to_nyquist():
    n = 32
    curves = np.stack([np.ones(n), _cone(n, 16)])
    r = np.arange(1, n)
    # shells 1 .. 16 count: shell 16 is exactly 0.143, not below it
    assert abs(cfar_of(curves)
               - float(((1 - (1 - 0.143) * r[:16] / 16) * r[:16] ** 2).sum()) / float((r ** 2).sum())) < 1e-12


def test_cfar_leaves_out_a_cone_with_a_non_finite_shell_before_its_crossing():
    """cfar_of: NaN < 0.143 is False, so a NaN shell before a cone's crossing stayed in its area and made the cFAR NaN -
    which the anisotropy tests (cfar < 0.5) read as not anisotropic. That cone is left out (as cfar_about_axis does)."""
    import numpy as np
    from celeris.diagnostics import cfar_of
    x = np.linspace(0, 1, 21)
    good = np.clip(1 - x / 0.6, 0, 1)[None].repeat(3, 0)
    good[2] = np.clip(1 - x / 0.3, 0, 1)                   # a worse cone: cFAR below 1
    want = cfar_of(good)
    bad = np.vstack([good, good[:1]])
    bad[3, 4] = np.nan
    got = cfar_of(bad)
    assert np.isfinite(got) and abs(got - want) < 1e-9
    assert np.isnan(cfar_of(np.full((2, 21), np.nan)))
    inf = good.copy()                                      # -inf is no crossing: three equal cones, one with -inf
    inf[:] = good[0]
    inf[1, 3] = -np.inf
    assert cfar_of(inf) == 1.0


def test_directional_numbers_leave_a_non_finite_cone_out_of_coverage_and_shape():
    """directional_numbers: a cone with a NaN shell before its crossing was left out of the cFAR but still counted as
    measured (coverage) and in the sphericity and anisotropy; it is not measured now."""
    import numpy as np
    from celeris.diagnostics import directional_numbers
    rng = np.random.default_rng(0)
    u = rng.normal(size=(40, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    x = np.linspace(0, 1, 21)
    fsc = np.clip(1 - x / 0.6, 0, 1)[None].repeat(40, 0)
    fsc[5, 4] = np.nan
    out = directional_numbers(dict(directions=u, fsc=fsc, fsc_global=fsc[0], shells=np.arange(21), box_a=40.0,
                                   apix=1.0, half_angle_deg=20.0))
    assert not out["cone_measured"][5] and out["measured_share"] == round(39 / 40, 3)
    assert out["cfar"] == 1.0 and abs(out["anisotropy"] - 1.0) < 1e-9



def test_invalid_cones_leave_shell_coverage_the_noise_spread_and_the_report():
    """With five of eight cones holding a non-finite shell before their crossing (not measured), the shell coverage still
    counted them (100 %), the spread of the cones' band FSC that the isotropic null compares was NaN, and the report's
    worst / best direction and per-cone resolutions could be such a cone. They count nowhere now."""
    import numpy as np
    from celeris.diagnostics import _band_spread, directional_numbers, directional_summary
    rng = np.random.default_rng(1)
    u = rng.normal(size=(8, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    x = np.linspace(0, 1, 21)
    fsc = np.stack([np.clip(1 - x / (0.5 + 0.02 * i), 0, 1) for i in range(8)])
    for i in range(3, 8):
        fsc[i, 2] = np.nan if i % 2 else -np.inf
    d = directional_numbers(dict(directions=u, fsc=fsc, fsc_global=fsc[0], shells=np.arange(21), box_a=40.0, apix=1.0,
                                 half_angle_deg=20.0))
    assert d["status"] == "not measured"
    assert d["shell_measured_share"] == round(3 / 8, 4)                    # (only the three valid cones' shells)
    assert list(d["cone_valid"]) == [True] * 3 + [False] * 5
    assert np.isfinite(_band_spread(d["fsc_used"], 10.0, d["cone_valid"]))
    rep = directional_summary(d)
    valid_dirs = [list(np.round(v, 3)) for v in u[:3]]
    assert rep["worst_direction"] in valid_dirs and rep["best_direction"] in valid_dirs
    assert all(v is None for v in rep["res_a_per_cone"][str(min(d["res_a"]))][3:])

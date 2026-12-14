# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoPick hand_check: hand_compare's verdict from a reference search and its mirror's (CPU)."""
import numpy as np

from celeris.tomo_pick import HAND_T, hand_compare


def _sites(rng, n=150, box=2000.0):
    return rng.uniform(-box, box, (n, 3))


def test_hand_compare_calls_the_higher_search():
    rng = np.random.default_rng(0)
    X = _sites(rng)
    true = rng.normal(0.5, 0.05, len(X))
    noise_r, noise_m = rng.normal(0, 0.01, len(X)), rng.normal(0, 0.01, len(X))
    jitter = rng.normal(0, 5.0, X.shape)                             # the two searches place a site a few Å apart
    right = hand_compare(X, true + noise_r, X + jitter, true - 0.08 + noise_m, 125.0)
    assert right["verdict"] == "reference" and right["t"] <= -HAND_T and right["mirror_higher"] < 0.2
    mirrored = hand_compare(X, true - 0.08 + noise_r, X + jitter, true + noise_m, 125.0)
    assert mirrored["verdict"] == "mirror" and mirrored["t"] >= HAND_T


def test_hand_compare_unclear_without_a_difference():
    rng = np.random.default_rng(1)
    X = _sites(rng)
    true = rng.normal(0.5, 0.05, len(X))
    r = hand_compare(X, true + rng.normal(0, 0.02, len(X)), X, true + rng.normal(0, 0.02, len(X)), 125.0)
    assert r["verdict"] == "unclear" and abs(r["t"]) < HAND_T


def test_hand_compare_site_missing_in_one_search_counts_its_floor():
    rng = np.random.default_rng(2)
    X = _sites(rng, 60)
    s = rng.normal(0.5, 0.03, len(X))
    far = X + 1500.0                                                 # the mirror finds nothing at the particles
    r = hand_compare(X, s, far, np.full(len(X), 0.2), 125.0)
    assert r["verdict"] == "reference" and r["sites"] == 120


def test_hand_compare_too_few_picks():
    X = np.zeros((5, 3))
    assert hand_compare(X, np.ones(5), X, np.ones(5), 100.0)["verdict"] == "unclear"


def test_hand_compare_mirror_symmetric_reference_is_unclear():
    """A reference with a mirror plane: its mirror search is the same search, the scores equal up to rounding - a
    tiny systematic difference must not read as a hand (its t alone would be huge)."""
    rng = np.random.default_rng(3)
    X = _sites(rng)
    s = rng.normal(0.5, 0.05, len(X)).astype(np.float32).astype(float)
    tiny = s - 2e-7 + rng.normal(0, 1e-8, len(X))
    r = hand_compare(X, s, X, tiny, 125.0)
    assert abs(r["t"]) > HAND_T and r["verdict"] == "unclear"
    assert hand_compare(X, s, X, s, 125.0)["verdict"] == "unclear"


def test_hand_compare_ignores_non_finite_scores():
    rng = np.random.default_rng(4)
    X = _sites(rng)
    true = rng.normal(0.5, 0.05, len(X))
    sr, sm = true + rng.normal(0, 0.01, len(X)), true - 0.08 + rng.normal(0, 0.01, len(X))
    sr[:5], sm[5:10] = np.nan, np.inf
    r = hand_compare(X, sr, X, sm, 125.0)
    assert r["verdict"] == "reference" and np.isfinite([r["t"], r["mean_difference"], r["reference_top"]]).all()
    assert hand_compare(X, np.full(len(X), np.nan), X, sm, 125.0)["verdict"] == "unclear"


def test_hand_check_does_not_change_the_live_settings_hash():
    """Live STA: a TomoPick job made before hand_check existed (default on) keeps its series; turning it off or on
    changes no pick, so it redoes none either."""
    from celeris.tomo_pick import TomoPickSettings
    from celeris.tomo_stream import settings_hash
    base = TomoPickSettings(mode="template", reference="ref.mrc")
    assert settings_hash(base) == settings_hash(TomoPickSettings(mode="template", reference="ref.mrc",
                                                                 hand_check=False))


def test_mirror_reference_keeps_the_centre():
    from celeris.tomo_pick import mirror_reference
    for b in (19, 20):
        v = np.zeros((b, b, b), np.float32)
        c = b // 2
        v[c, c, c], v[c + 3, c - 2, c + 1] = 1.0, 2.0
        for axis in (0, 2):
            m = mirror_reference(v, axis)
            assert m[c, c, c] == 1.0 and m.flags.c_contiguous
            p = [c + 3, c - 2, c + 1]
            p[axis] = 2 * c - p[axis]
            assert m[tuple(p)] == 2.0
            assert np.array_equal(mirror_reference(m, axis), v)


def test_non_cubic_reference_is_padded_about_its_centre(tmp_path):
    """An EMDB template that is not a cube (EMD-5592: 250 x 274 x 261 voxels) was refused by TomoPick ("a cubic 3D
    map is needed"); it is padded to a cube about its centre with its edge value, the density where it was."""
    import mrcfile
    from celeris.tomo_pick import prepare_reference
    v = np.full((21, 26, 23), 0.5, np.float32)                  # (z, y, x)
    v[10, 13, 11] = 9.0                                           # the centre voxel of each axis (n // 2)
    p = str(tmp_path / "ref.mrc")
    with mrcfile.new(p) as m:
        m.set_data(v)
        m.voxel_size = 4.0
    r = prepare_reference(p, 4.0, 0.0, False)
    assert r.shape == (26, 26, 26)
    assert np.unravel_index(np.argmax(r), r.shape) == (13, 13, 13)
    assert np.allclose(r[0, 0, 0], 0.5)                           # the padding is the map's edge value


def test_odd_reference_resampled_keeps_its_zero_frequency(tmp_path):
    """A constant 23 x 27 x 25 reference at the tomogram's pixel size is padded to 27^3 and Fourier-padded to
    28^3; the copy put the zero frequency one bin off along each axis (an all-ones map came out between -1 and +1). The
    spectrum is now copied centre on centre: the constant map stays constant, an odd map's centre voxel lands on the
    even box's centre, and resampling down keeps both too."""
    import mrcfile
    from celeris.tomo_pick import prepare_reference, resample_map
    p = str(tmp_path / "ones.mrc")
    with mrcfile.new(p) as m:
        m.set_data(np.ones((23, 27, 25), np.float32))
        m.voxel_size = 4.0
    r = prepare_reference(p, 4.0, 0.0, False)
    assert r.shape == (28, 28, 28) and np.allclose(r, 1.0, atol=1e-4), (r.min(), r.max())
    n = 27
    g = np.arange(n) - n // 2
    blob = np.exp(-(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2) / (2 * 2.0 ** 2))
    up = resample_map(blob.astype(np.float32), 4.0, 4.0)
    assert up.shape == (28, 28, 28) and np.unravel_index(np.argmax(up), up.shape) == (14, 14, 14)
    down = resample_map(blob.astype(np.float32), 4.0, 5.5)
    m_ = down.shape[0]
    assert np.unravel_index(np.argmax(down), down.shape) == (m_ // 2,) * 3


def test_image_stack_is_not_a_reference(tmp_path):
    """A rectangular .mrcs image stack (sections = images, not a volume's z) was padded to a cube and used as a
    3D template; it is refused, as a non-cubic map was before."""
    import mrcfile
    import pytest
    from celeris.tomo_pick import prepare_reference
    p = str(tmp_path / "classes.mrcs")
    with mrcfile.new(p) as m:
        m.set_data(np.ones((5, 32, 32), np.float32))
        m.set_image_stack()
        m.voxel_size = 4.0
    with pytest.raises(ValueError, match="image stack"):
        prepare_reference(p, 4.0, 0.0, False)
    q = str(tmp_path / "reference.mrcs")              # (a cubic volume header named .mrcs is a map)
    with mrcfile.new(q) as m:
        m.set_data(np.ones((32, 32, 32), np.float32))
        m.set_volume()
        m.voxel_size = 4.0
    assert prepare_reference(q, 4.0, 0.0, False).shape == (32, 32, 32)

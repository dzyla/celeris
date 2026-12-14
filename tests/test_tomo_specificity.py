# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoPick `specificity` (tomo_specificity.py): control templates scored at the picks in the band above the search's
low-pass. Known answers on planted volumes (CPU): copies of the reference pass, copies of another object of the same
size and mass warn, copies of the reference's mirror image are not specific and the mirror scores higher, picks in an
empty (noise-only) tomogram warn (the selection bias the test band removes), no picks / no test band = not assessed."""
import numpy as np
import pytest
import torch

from celeris import tomo_pick as tk
from celeris import tomo_specificity as sp
from celeris import tomo_tm as tt

A_T = 5.0                    # the tomogram's voxel (Å)
A_S = 10.0                   # the search's voxel
B = 32                       # objects' box at A_T
SHAPE = (48, 160, 160)
BAND = (300.0, 25.0)         # the search band: the test band is 25 -> 11 Å
DIAM = 150.0
STEP = 20.0


def blobs(seed, n=120, rad=12.0):
    """A random object: n sharp Gaussian blobs in a ball of rad voxels (fine structure above the search band)."""
    g = np.random.default_rng(seed)
    r = np.arange(B) - B // 2
    Z, Y, X = np.meshgrid(r, r, r, indexing="ij")
    v = np.zeros((B, B, B), np.float32)
    k = 0
    while k < n:
        c = g.uniform(-rad, rad, 3)
        if np.linalg.norm(c) > rad - 1.5:
            continue
        s = g.uniform(0.7, 1.3)
        v += np.exp(-((Z - c[0]) ** 2 + (Y - c[1]) ** 2 + (X - c[2]) ** 2) / (2 * s * s)).astype(np.float32)
        k += 1
    return v


def centres():
    gy, gx = np.meshgrid(np.arange(24, SHAPE[1] - 23, 28), np.arange(24, SHAPE[2] - 23, 28), indexing="ij")
    return np.c_[np.full(gy.size, SHAPE[0] // 2), gy.ravel(), gx.ravel()]


def planted(obj, noise=1.0, seed=3):
    """(the tomogram at A_T, the planted centres (n, 3) voxels): obj turned at random at each centre, Gaussian noise."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(SHAPE, generator=g) * noise
    cen = centres()
    if obj is None:
        return v, cen
    M = tt.rotvec_matrix(torch.as_tensor(np.random.default_rng(seed).normal(size=(len(cen), 3)))).float()
    for c, t in zip(cen, tk.rotate(torch.as_tensor(obj), M)):
        v[tuple(slice(ci - B // 2, ci - B // 2 + B) for ci in c)] += t
    return v, cen


def run(v, X_a, ref, decoy=None):
    tomo_t = tk.Tomogram(v, (A_T,) * 3)
    tomo_s = tk.rebin(tomo_t, A_S)
    maps = sp.controls(ref, "C1", 0, decoy)
    return sp.check(tomo_s, tomo_t, maps, A_T, DIAM, BAND, tomo_s.to_voxel(X_a), STEP)["summary"]


@pytest.fixture(scope="module")
def objects():
    return blobs(1), blobs(2)


def at(cen):
    return tk.Tomogram(torch.zeros(SHAPE), (A_T,) * 3).to_angstrom(cen)


def test_planted_reference_is_specific(objects):
    A, Bo = objects
    v, cen = planted(A)
    sm = run(v, at(cen), A, decoy=Bo)
    assert sm["verdict"] == "specific", sm
    assert sm["effect"] >= 2 and sm["share"] >= 0.8 and sm["decoy"]["effect"] >= 1
    assert not sm.get("mirror_better")


def test_other_object_of_the_same_size_is_not_specific(objects):
    A, Bo = objects
    v, cen = planted(Bo)
    sm = run(v, at(cen), A)
    assert sm["verdict"] == "not specific", sm
    assert abs(sm["effect"]) < 1


def test_mirrored_object_is_not_specific_and_the_mirror_wins(objects):
    A, _ = objects
    v, cen = planted(tk.mirror_reference(A))
    sm = run(v, at(cen), A)
    assert sm["verdict"] == "not specific", sm
    assert sm.get("mirror_better"), sm


def test_picks_in_an_empty_tomogram_are_not_specific(objects):
    """Picks the reference's own search chose in pure noise: in the search band the reference leads the controls there
    by selection; in the test band it does not."""
    A, _ = objects
    v, _ = planted(None)
    tomo_s = tk.rebin(tk.Tomogram(v, (A_T,) * 3), A_S)
    idx, _, _, _ = tk.template_mode(tomo_s, None, tk.resample_map(A, A_T, A_S), DIAM, STEP, "C1", BAND, 0.8 * DIAM, 25,
                                    search="cascade")
    sm = run(v, tomo_s.to_angstrom(idx), A)
    assert sm["picks"] >= sp.SPEC_MIN_PICKS
    assert sm["verdict"] == "not specific", sm


def test_no_picks_and_no_band_are_not_assessed(objects):
    A, _ = objects
    v, _ = planted(None)
    assert run(v, np.zeros((0, 3)), A)["verdict"] == "not assessed"
    tomo_t = tk.Tomogram(v, (A_T,) * 3)
    out = sp.check(tomo_t, tomo_t, sp.controls(A, "C1", 0), A_T, DIAM, (300.0, 2.5 * A_T), at(centres()), STEP)
    assert out["summary"]["verdict"] == "not assessed" and "test band" in out["summary"]["reason"]


def test_scrambled_controls_keep_size_and_power(objects):
    A, _ = objects
    c = sp.scrambled(A, 5)
    s_ref, s_c = sp._shell_index(A.shape), None
    pa = np.bincount(s_ref.ravel(), (np.abs(np.fft.rfftn(A)) ** 2).ravel())
    pc = np.bincount(s_ref.ravel(), (np.abs(np.fft.rfftn(c)) ** 2).ravel())
    assert np.allclose(pa[1:B // 2], pc[1:B // 2], rtol=1e-3)
    ra, rc = sp.radial_average(A), sp.radial_average(c)
    assert np.corrcoef(ra.ravel(), rc.ravel())[0, 1] > 0.95      # the radial profile kept
    assert abs(np.corrcoef(A.ravel(), c.ravel())[0, 1]) < 0.6    # the shape not
    c6 = sp.scrambled(A, 5, "C6")
    turned = tk.rotate(torch.as_tensor(c6), torch.as_tensor(tk.matrices(np.array([[60.0, 0, 0]])), dtype=torch.float32))[0]
    assert np.corrcoef(c6.ravel(), turned.numpy().ravel())[0, 1] > 0.95


def test_summarise_verdicts():
    g = np.random.default_rng(0)
    n = 40
    C = {f"scrambled{j + 1}": g.normal(0, 0.01, n) for j in range(4)}
    same = sp.summarise(dict(reference=g.normal(0, 0.01, n), **C))
    assert same["verdict"] == "not specific" and abs(same["z"]) < 3
    lead = sp.summarise(dict(reference=g.normal(0.05, 0.01, n), **C))
    assert lead["verdict"] == "specific" and lead["share"] > 0.9
    m = 2000                                   # a lead well below the controls' spread, many picks: weak
    Cm = {f"scrambled{j + 1}": g.normal(0, 0.01, m) for j in range(4)}
    weak = sp.summarise(dict(reference=g.normal(0.004, 0.01, m), **Cm))
    assert weak["verdict"] == "weak" and weak["z"] >= 3 and weak["effect"] < 1
    few = sp.summarise(dict(reference=np.ones(5), **{k: v[:5] for k, v in C.items()}))
    assert few["verdict"] == "not assessed"
    nan = dict(reference=np.r_[g.normal(0.05, 0.01, n - 1), np.nan], **C)
    assert sp.summarise(nan)["picks"] == n - 1


def test_specificity_does_not_change_the_live_settings_hash():
    """Live STA: the check only reports, so turning it on redoes no series."""
    from celeris.tomo_pick import TomoPickSettings
    from celeris.tomo_stream import settings_hash
    base = TomoPickSettings(mode="template", reference="ref.mrc")
    assert settings_hash(base) == settings_hash(TomoPickSettings(mode="template", reference="ref.mrc",
                                                                 specificity=True, specificity_decoy="d.mrc"))


class _Job:
    def __init__(self, path):
        self.path, self.prefix = str(path), "j009_"

    def out(self, name):
        return f"{self.path}/{self.prefix}{name}"

    def find(self, name):
        import os
        p = self.out(name)
        return p if os.path.exists(p) else None


def test_job_summary_pools_series_and_warns(tmp_path):
    """_specificity_summary: the series' saved scores pooled into the job's verdict, a warning for a not-specific
    set, one naming the tomograms that are not specific in a set that is, and none for a specific one."""
    from celeris.tomo_pick import _save_specificity, _specificity_summary
    g = np.random.default_rng(1)
    job = _Job(tmp_path)

    def series(name, lead, n=30):
        sc = {f"scrambled{j + 1}": g.normal(0, 0.01, n) for j in range(4)}
        sc["reference"] = g.normal(lead, 0.01, n)
        sc["mirror"] = g.normal(0, 0.01, n)
        _save_specificity(job, name, dict(X=np.zeros((n, 3)), scores=sc, search={}))
        return dict(name=name, specificity=sp.summarise(sc))

    per = [series("TS_1", 0.05), series("TS_2", 0.05), series("TS_3", 0.0)]
    summ = dict(series=per)
    _specificity_summary(job, summ, [p["name"] for p in per])
    assert summ["specificity"]["picks"] == 90 and summ["specificity"]["verdict"] == "specific"
    assert summ["specificity"]["not_specific"] == ["TS_3"] and "TS_3" in summ["warnings"][0]
    per = [series("TS_4", 0.0), series("TS_5", 0.002)]
    summ = dict(series=per)
    _specificity_summary(job, summ, [p["name"] for p in per])
    assert summ["specificity"]["verdict"] == "not specific" and "not specific to the template" in summ["warnings"][0]
    per = [series("TS_6", 0.05)]
    summ = dict(series=per)
    _specificity_summary(job, summ, ["TS_6"])
    assert summ["specificity"]["verdict"] == "specific" and "warnings" not in summ


def test_band_patches_equal_the_whole_tomogram_band():
    """band_patches (the test band cut pick by pick) = test_band of the whole tomogram, away from its edges."""
    g = torch.Generator().manual_seed(0)
    v = torch.randn((40, 64, 64), generator=g)
    k_lo, k_hi = 1 / 25.0, 1 / 11.0
    whole = sp.test_band(v, (A_T,) * 3, k_lo, k_hi)
    cen = np.array([[20, 32, 32], [20, 25, 40]])
    c = 12
    P = sp.band_patches(v, cen, c, A_T, k_lo, k_hi, "cpu")
    for i, (z, y, x) in enumerate(cen):
        ref = whole[z - c // 2:z - c // 2 + c, y - c // 2:y - c // 2 + c, x - c // 2:x - c // 2 + c]
        assert np.corrcoef(P[i].numpy().ravel(), ref.numpy().ravel())[0, 1] > 0.99


def test_band_patches_sub_voxel_move_and_sub_bands():
    """frac moves each patch's content (a whole voxel: the neighbour's patch); the sub-bands add up to the band."""
    g = torch.Generator().manual_seed(1)
    v = torch.randn((40, 64, 64), generator=g)
    k_lo, k_hi = 1 / 25.0, 1 / 11.0
    cen = np.array([[20, 32, 32]])
    a = sp.band_patches(v, cen + [0, 0, 1], 12, A_T, k_lo, k_hi, "cpu")
    b = sp.band_patches(v, cen, 12, A_T, k_lo, k_hi, "cpu", frac=np.array([[0.0, 0.0, 1.0]]))
    assert np.corrcoef(a.numpy().ravel(), b.numpy().ravel())[0, 1] > 0.99
    parts = sp.band_patches(v, cen, 12, A_T, k_lo, k_hi, "cpu", nb=4)
    whole = sp.band_patches(v, cen, 12, A_T, k_lo, k_hi, "cpu")
    assert parts.shape[1] == 4 and np.allclose(parts.sum(1).numpy(), whole[:, 0].numpy(), atol=1e-4)


def test_wrong_ctf_sign_in_the_test_band_still_passes(objects):
    """A transfer function whose sign is wrong over the whole test band (a CTF model off by a lobe there): the plain
    test-band correlation is negative at the planted copies, the sub-bands turned by the other picks' lead pass
    (verdict specific) and the summary notes the anti-correlation."""
    A, _ = objects
    v, cen = planted(A)
    tomo_t = tk.Tomogram(v, (A_T,) * 3)
    tomo_s = tk.rebin(tomo_t, A_S)

    def transfer_of(b, a, dev):
        kz, ky, kx = tk.freq3((b,) * 3, a, dev)
        k = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
        return torch.where(k > 1 / BAND[1], -torch.ones_like(k), torch.ones_like(k))

    out = sp.check(tomo_s, tomo_t, sp.controls(A, "C1", 0), A_T, DIAM, BAND, tomo_s.to_voxel(at(cen)), STEP,
                   transfer_of=transfer_of)
    sm = out["summary"]
    assert sm["verdict"] == "specific", sm
    assert sm.get("anti_correlated") and sm["signed"]["z"] <= -3


def test_planted_copies_through_a_tilt_transfer_keep_the_sign(objects):
    """Copies filtered by a tilt series' transfer function (wedge, CTF at 1.5 um with zeros in the test band, dose)
    and the same transfer given to the check: specific, and the plain test-band correlation positive (the CTF's
    sign is followed through the sub-bands)."""
    from celeris.engine import Optics
    A, _ = objects
    tilts = np.radians(np.arange(-60, 61, 3.0))
    normals = np.c_[np.sin(tilts), np.zeros_like(tilts), np.cos(tilts)]
    tr = tk.TiltTransfer(normals, np.tile([15000.0, 15000.0, 0.0, 1.0], (len(tilts), 1)), np.arange(len(tilts)) * 3.0,
                         Optics(300.0, 2.7, 0.1), "none", 3.0)
    W = tr.weight(B, A_T, "cpu")
    g = torch.Generator().manual_seed(4)
    v = torch.randn(SHAPE, generator=g)
    cen = centres()
    M = tt.rotvec_matrix(torch.as_tensor(np.random.default_rng(4).normal(size=(len(cen), 3)))).float()
    for c, t in zip(cen, tk.rotate(torch.as_tensor(A), M)):
        t = torch.fft.irfftn(torch.fft.rfftn(t) * W, s=t.shape)
        v[tuple(slice(ci - B // 2, ci - B // 2 + B) for ci in c)] += 3 * t / t.std()
    tomo_t = tk.Tomogram(v, (A_T,) * 3)
    tomo_s = tk.rebin(tomo_t, A_S)
    sm = sp.check(tomo_s, tomo_t, sp.controls(A, "C1", 0), A_T, DIAM, BAND, tomo_s.to_voxel(at(cen)), STEP,
                  transfer_of=tr.weight)["summary"]
    assert sm["verdict"] == "specific", sm
    assert sm["signed"]["z"] >= 3 and not sm.get("anti_correlated")

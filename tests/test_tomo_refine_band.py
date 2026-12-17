# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoRefine3D's half maps past the iterations' insertion band (CPU, ~2 min).

refine() reconstructed every iteration to 1.3 x the resolution + 6 shells, the last one too, so the half maps it wrote
held nothing past that band; those empty shells carried only what the padded box's crop and the interpolation leak from
the halves' shared in-band density - the same in both halves and in every map of the same object. A box-filling object
(a lattice patch: here a sheet of copies of one particle, unrotated, every 28 px) makes that leak large: its unmasked
FSC past the band read 0.19 / 0.24 between the halves and 0.72 between maps of independent noise draws, from no data
at all (a tomography sub-particle set: 0.42 at 5 A from a band ending at 10 A; real vs decoy refinements 0.28 there).
tomo_refine.FINAL_TO_NYQUIST: the last reconstruction inserts every shell, so past the band the halves hold their own
noise (FSC ~0 between halves and between draws); the map refine() returns keeps the band.

One iteration from a 30 A reference: its reconstruction is the last one and inserts to the band of 30 A (shell ~21 of
28), so the band does not depend on how far the run gets.

    pytest -q tests/test_tomo_refine_band.py
"""
import numpy as np
import pytest
import torch

import test_tomo_refine as T
from celeris import abinitio as ab
from celeris import tomo_refine as tf
from celeris import tomo_refine_run

BOXP, CROP, SIZE = 128, 112, 384
LP_A = 40.0                   # the sheet's particle low-passed (Gaussian) to this: inside the 30 A band (to ~16 A)


def _sheet_draw(tmp_path, seed, monkeypatch):
    """A sheet of unrotated particles (each box tiles onto its neighbours), its tilt series with noise draw `seed`,
    picks at the particles, halves by side of the tomogram with a gap wider than the box (no shared pixels)."""
    with monkeypatch.context() as m:
        m.setattr(T, "random_rotations", lambda n, rng: np.repeat(np.eye(3)[None], n, 0))
        smooth = T._lp(T.particle(), LP_A).astype(np.float32)     # no detail past the band: past it, only noise
        star, X, sub, part, vmap = T.simulate(tmp_path, seed=seed, noise=1.0, size=SIZE, spacing=28, maps=[smooth])
        vmap = smooth
    keep = np.abs(X[:, 0]) > (CROP // 2 + 4) * T.APIX
    X, sub, part = X[keep], sub[keep], part[keep]
    P, reg, j3 = T.project_with_stacks(tmp_path, X, sub, part, np.where(X[:, 0] < 0, 1, 2), box=BOXP, crop=CROP)
    return P, j3.id, vmap


def _sheet_reference(vmap):
    v = np.zeros((CROP,) * 3, np.float32)
    o = (CROP - vmap.shape[0]) // 2
    v[o:o + vmap.shape[0], o:o + vmap.shape[0], o:o + vmap.shape[0]] = vmap
    v = sum(np.roll(np.roll(v, 28 * i, 2), 28 * j, 1) for i in range(-2, 3) for j in range(-2, 3))
    return torch.as_tensor(T._lp(v, 30.0), dtype=torch.float32)


@pytest.fixture(scope="module")
def draws(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        return [_sheet_draw(tmp_path_factory.mktemp(f"draw{s}"), s, mp) for s in (0, 1)]
    finally:
        mp.undo()


def _refine(P, j3, vmap, full):
    dev = torch.device("cpu")
    S = tf.TomoSet.load(P, j3, dev, log=lambda *a: None)
    old = tf.FINAL_TO_NYQUIST
    tf.FINAL_TO_NYQUIST = tomo_refine_run.FINAL_TO_NYQUIST = full       # (refine reads its module's binding)
    try:
        out = tf.refine(S, _sheet_reference(vmap), sym="C1", n_iter=1, res_start=30.0, step_start=2.0,
                        diameter_a=280.0, max_offset_a=6.0, solvent_mask=tf.sphere_for(S, S.c, 280.0, dev), dev=dev,
                        log=lambda *a: None)
    finally:
        tf.FINAL_TO_NYQUIST = tomo_refine_run.FINAL_TO_NYQUIST = old
    return out


def _past_band(a, b, k_band):
    f = ab.fsc_maps(a, b).numpy()
    n = a.shape[0]
    return float(np.mean(f[int(k_band) + 3:n // 2]))


def test_half_maps_past_the_band(draws):
    """Past the band: FINAL_TO_NYQUIST on - each half's own noise, nothing shared between halves or draws; off (the earlier
    behaviour) - the empty shells read the leak of the shared sheet. The poses and the returned map are the same."""
    (PA, jA, vA), (PB, jB, vB) = draws
    got = {}
    for full in (True, False):
        oA, oB = _refine(PA, jA, vA, full), _refine(PB, jB, vB, full)
        b, k = oA["b"], oA["k_band"]
        assert k < b / 2 - 5, k                                   # a band well inside Nyquist
        assert oA["kmax_final"] == (b / 2 - 1 if full else k)
        hA, hB = oA["halves"], oB["halves"]
        got[full] = dict(halves=[_past_band(hA[0], hA[1], k), _past_band(hB[0], hB[1], k)],
                         cross=_past_band(hA[0], hB[0], k), out=oA)
    new, old = got[True], got[False]
    assert max(abs(x) for x in new["halves"]) < 0.08 and abs(new["cross"]) < 0.08, new
    assert min(old["halves"]) > 0.15 and old["cross"] > 0.5, old    # (measured 0.19 / 0.24, 0.72; on: 0.002 / 0.006, -0.01)
    # the same search (the last reconstruction comes after it), and the returned map keeps the band: as before
    assert torch.equal(new["out"]["fit"], old["out"]["fit"])
    assert T.map_cc(new["out"]["map"].numpy(), old["out"]["map"].numpy()) > 0.999
    # ... band-limited as before: past the band only what the box crop leaks, as much as from the old (empty) shells
    from celeris.maputil import kgrid3
    kk = torch.round(kgrid3(new["out"]["b"], "cpu"))
    past = [float((torch.fft.rfftn(o_["out"]["map"]).abs() ** 2)[kk > new["out"]["k_band"] + 2].sum()) for o_ in (new, old)]
    assert past[0] < 2 * past[1], past


def test_live_view_gets_each_iterations_fsc(draws, monkeypatch):
    # the job page's FSC history (live.py fsc_history, as Refine3D's) needs every iteration's curve: refine() sent none
    seen = []
    monkeypatch.setattr(ab, "LIVE", lambda stage, it, n_iter, maps, res, apix, **kw: seen.append((stage, maps, kw)))
    P, j3, vmap = draws[0]
    out = _refine(P, j3, vmap, True)
    steps = [(maps, kw) for st, maps, kw in seen if st == "refine"]
    assert steps and all("fsc" in kw for _, kw in steps)
    maps, kw = steps[-1]
    h1, h2 = out["halves"]
    assert torch.equal(maps[0], (h1 + h2) * 0.5)
    f = kw["fsc"]
    assert f["box_a"] > 0 and len(f["curves"]) == 1 and len(f["curves"][0]) > 10 and max(f["curves"][0][2:6]) > 0.5

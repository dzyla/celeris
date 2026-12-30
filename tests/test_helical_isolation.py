# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A helical refinement's half sets, checked as tests/test_fscadd_isolation.py checks a single-particle one: the run
twice, half 2's images changed in the second, the permitted cross-half channels (per-shell FSC curves) replayed from
the first and the pooled particle statistics fixed. Outside the joined iterations (helical_lock_iters) and the register
move of helical_relax_k, nothing of half 2 may reach half 1: its poses, its fitted rise / twist and its map stay
bit-identical with the rise / twist search, the polarity vote, the neighbours' register candidates and the
neighbour-centred priors on. The joined iterations are the declared exception: with them half 1 does change.

The permitted cross-half channels of helical refinements are listed in DECLARED; the tomography refinement's
helical_axis_fit is one of them (the start's helical axis placed once for both half sets from the fit of their mean
map: one rigid move of two tilts and two offsets, as the halves share a start), checked below at its one function.

    CELERIS_DEVICE=cpu pytest -q tests/test_helical_isolation.py
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from celeris import abinitio as ab          # noqa: E402
from celeris import gpu                     # noqa: E402
from celeris import helical as hx           # noqa: E402

from test_fscadd_isolation import PERMITTED, _replayed                 # noqa: E402
from test_helical_refine import APIX, BOX, RISE, TWIST, series         # noqa: E402,F401

# the cross-half channels a helical refinement is permitted (setting: where the other half enters, and what of it)
DECLARED = {
    "helical_relax_k": ("celeris.abinitio", "refine_particles",
                        "half 2's map and poses moved by the j-subunit screw move chosen by the low-passed half-map "
                        "correlation; each half keeps its own fitted rise / twist"),
    "helical_lock_iters": ("celeris.abinitio", "refine_particles",
                           "the two half maps replaced by their mean for the first iterations (not gold-standard, "
                           "recorded)"),
    "helical_axis_fit": ("celeris.tomo_refine_terms", "place_axis",
                         "one rigid move of the start's helical axis (two tilts, two offsets) fitted on the mean of "
                         "the two half maps and applied to both half sets, or to neither"),
}

pytestmark = pytest.mark.skipif(gpu.is_gpu(gpu.default()) or not gpu.count(),
                                reason="bit-identity needs deterministic sums: CELERIS_DEVICE=cpu")


def _changed(fetch, half):
    """clf._fetch / _fetch_align with half 2's segments changed (a fixed half of each spectrum's frequencies negated)."""
    def g(idx, dev, b, *a, **k):
        x = fetch(idx, dev, b, *a, **k)
        sel = half[torch.as_tensor(idx).cpu().long()] == 1
        if bool(sel.any()):
            flip = (torch.rand(x.shape[1:], generator=torch.Generator().manual_seed(11 + b)) < 0.5).to(x.device)
            x = torch.where(sel.to(x.device)[:, None, None] & flip[None], -x, x)
        return x
    return g


def _run(clf, seg, half, monkeypatch, change, store, lock, registers=0):
    replay = bool(store)
    for mod, name in PERMITTED:
        monkeypatch.setattr(mod, name, _replayed(getattr(mod, name), name, store, replay))
    if change:
        monkeypatch.setattr(clf, "_fetch", _changed(clf._fetch, half))
        monkeypatch.setattr(clf, "_fetch_align", _changed(clf._fetch_align, half))
    init = ab.Volume(BOX, gpu.default())
    init.set_real(seg["vol"])
    ab.lowpass(init, 15.0, BOX * APIX)
    hel = hx.HelicalRefine(RISE * 1.004, TWIST - 0.2, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0,
                           psi_range_deg=10.0, perp_range_a=8.0, psi_prior=seg["prior"], filament=seg["fil"],
                           track=seg["track"], search=True, register=True, smooth=True, sigma_tilt_deg=3.0,
                           sigma_psi_deg=3.0, sigma_perp_a=4.0, sigma_phase_deg=20.0, lock_iters=lock)
    kw = {}
    if registers:       # Refine3D helical_relax_k's pass (jobs_refine3d.helical_relaxed_pass): the k-fold screw alone
        k = int(registers)
        hel = hx.HelicalRefine(k * RISE, k * TWIST, outer_a=60.0, z_percentage=0.5, tilt_range_deg=12.0,
                               psi_range_deg=10.0, perp_range_a=8.0, psi_prior=seg["prior"], filament=seg["fil"],
                               track=seg["track"])
        kw = dict(helical_registers=dict(k=k, rise=[RISE, RISE * 1.001], twist=[TWIST, TWIST + 0.05],
                                         vote="filament", loo=2), relax_register_res=15.0, relax_iters=4)
    n = clf.N
    g = torch.Generator().manual_seed(2)
    A0 = seg["A"] @ hx._rz(torch.randn(n, generator=g) * 4.0)
    try:
        maps, A, t, *_, vols = ab.refine_particles(
            clf, torch.arange(n), A0, seg["t"].clone(), [init.real()], n_iter=3, res_start=15.0, half=half, box=BOX,
            helical=hel, log=lambda *a: None, noise_model="white", particle_scale=False, drop_frac=0.0,
            step_scale=1.0, **kw)
    finally:
        monkeypatch.undo()
    h1, h2 = half == 0, half == 1
    return dict(A1=A.cpu()[h1].clone(), t1=t.cpu()[h1].clone(), A2=A.cpu()[h2].clone(), sym=list(hel.halves_sym),
                map1=vols[0][0].real().cpu().clone(), searched=sum(1 for h in hel.history if h.get("rise_a")),
                register=[h.get("register") for h in hel.history],
                registers=ab.refine_particles.last_helical_registers)


def _both(tmp_path, series, monkeypatch, lock, registers=0):
    from celeris.filament import half_sets
    from celeris.session import Session
    s = Session(str(tmp_path / "work"), log=lambda *a: None)
    s.load(series["path"], diameter=110, max_res=8.5, gpus="0", image_mask_a=-1.0)
    half = torch.as_tensor(half_sets(series["fil"])).long()
    store = {}
    a = _run(s.clf, series, half, monkeypatch, False, store, lock, registers)
    b = _run(s.clf, series, half, monkeypatch, True, store, lock, registers)
    assert not torch.equal(a["A2"], b["A2"])                    # (half 2 did change)
    return a, b


def test_half_one_of_a_helical_refinement_never_sees_half_two(tmp_path, series, monkeypatch):
    a, b = _both(tmp_path, series, monkeypatch, 0)
    assert a["searched"] >= 3 and any(r is not None for r in a["register"]), a["register"]   # (the paths ran)
    assert a["sym"][0] != (RISE * 1.004, TWIST - 0.2)           # (half 1's rise / twist were fitted)
    assert a["sym"][0] == b["sym"][0], (a["sym"], b["sym"])
    assert torch.equal(a["A1"], b["A1"]) and torch.equal(a["t1"], b["t1"])
    assert torch.equal(a["map1"], b["map1"])


def test_the_register_move_of_a_relaxed_helix_moves_half_two_only(tmp_path, series, monkeypatch):
    """helical_relax_k: every segment scored at its k registers (references without its fold, folds within a half
    set, each half's own screw and spread), and half 2's map and poses moved into half 1's register - half 1 is never
    moved, and nothing else of half 2 reaches it."""
    a, b = _both(tmp_path, series, monkeypatch, 0, registers=2)
    assert a["registers"] and a["registers"]["k"] == 2, a["registers"]
    assert torch.equal(a["A1"], b["A1"]) and torch.equal(a["t1"], b["t1"])
    assert torch.equal(a["map1"], b["map1"])


def test_the_joined_iterations_are_the_declared_exception(tmp_path, series, monkeypatch):
    """helical_lock_iters: both halves align to their mean - half 1 then depends on half 2 (the half-set record says
    so); the check above is not blind."""
    a, b = _both(tmp_path, series, monkeypatch, 1)
    assert not (torch.equal(a["A1"], b["A1"]) and torch.equal(a["map1"], b["map1"]))


def test_the_axis_fit_is_a_declared_channel_of_one_rigid_move(monkeypatch):
    """helical_axis_fit (TomoRefine3D): the declared channel is place_axis alone - every call of it is under the
    setting's switch, the move it returns is the fit of the two half maps' MEAN (four rigid parameters, the same for
    both half sets), and each half map's own fit is kept for the record only, never applied."""
    import ast
    import dataclasses
    import importlib
    import inspect
    from types import SimpleNamespace

    from celeris import tomo_refine, tomo_refine_run
    from celeris import tomo_refine_terms as tf
    for setting, (mod, fn, what) in DECLARED.items():
        assert callable(getattr(importlib.import_module(mod), fn)) and what, setting
    assert "helical_axis_fit" in {f.name for f in dataclasses.fields(tomo_refine.TomoRefine3DSettings)}
    calls = 0
    for m in (tomo_refine, tomo_refine_run, tf):           # every call sits under an `axis_fit` condition
        tree = ast.parse(inspect.getsource(m))
        guarded = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and "axis_fit" in ast.unparse(node.test):
                guarded |= {id(c) for b in node.body for c in ast.walk(b)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "place_axis":
                calls += 1
                assert id(node) in guarded, f"{m.__name__}:{node.lineno}: place_axis outside helical_axis_fit"
    assert calls >= 3
    seen = []

    def fit(maps, hel, apix, res_a, log=print):
        seen.append([m.clone() for m in maps])
        return [dict(R=torch.eye(3), c_a=torch.full((3,), float(m.mean())), tilt_deg=0.1, offset_a=0.0, cc=0.9,
                     cc_start=0.8, applied=True, work_apix=apix) for m in maps]
    monkeypatch.setattr(tf, "fit_helical_axis", fit)
    hel = SimpleNamespace(axis_screw=None, halves_sym=[(RISE, TWIST), (RISE * 1.01, TWIST + 0.1)])
    h1, h2 = torch.full((4, 4, 4), 1.0), torch.full((4, 4, 4), 3.0)
    com, rec, ws = tf.place_axis([h1, h2], hel, APIX, 20.0, log=None)
    assert len(seen) == 2 and len(seen[0]) == 2 and len(seen[1]) == 1        # the halves (record), then one map
    assert torch.equal(seen[1][0], 0.5 * (h1 + h2))                          # ... their mean: the move applied
    assert float(com["c_a"][0]) == 2.0 and rec["applied"] and len(rec["per_half"]) == 2
    assert hel.halves_sym == [(RISE, TWIST), (RISE * 1.01, TWIST + 0.1)]     # each half keeps its own screw

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-particle amplitude scales and soft per-particle weights in the subtomogram refinement (TomoRefine3D
particle_scale / particle_weight), refinements on the simulated tilt series of tests/test_tomo_refine.py (CPU-capable,
slow: ci_excluded; the fits alone are in test_tomo_particle_scale_fits.py, which CI runs):

- particles simulated with known amplitudes 0.5 - 1.5: the refinement's scales (poses table, summary, figure) recover
  them; a TomoReconstructParticle at its poses applies its scales / weights and remakes its half maps; a TomoRefine3D
  continued from them starts from them (particle_scale on) or says it does not use them (off);
- off: refine() gives what it gave before these settings - a check against the module of a baseline checkout,
  skipped unless CELERIS_TOMO_BEFORE names that revision (it passed, also after the scales were read back from poses
  tables).
"""
import importlib.util
import os
import subprocess
import sys

import mrcfile
import numpy as np
import pytest
import torch

from celeris import tomo_pick as tk
from celeris import tomo_refine as tf
from celeris import tomojobs
from test_tomo_refine import APIX, _lp, project_with_stacks, simulate

BEFORE = os.environ.get("CELERIS_TOMO_BEFORE", "")   # a baseline revision before these settings
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------------------ a refinement
def _ref(tmp_path, vmap):
    ref = str(tmp_path / "ref.mrc")
    with mrcfile.new(ref, overwrite=True) as m:
        m.set_data(_lp(vmap, 30.0).astype(np.float32))
        m.voxel_size = APIX
    return ref


def test_refinement_recovers_simulated_amplitudes(tmp_path):
    star, X, sub, part, vmap = simulate(tmp_path, seed=2, noise=1.0, size=224,
                                        amps=lambda n: np.random.default_rng(7).uniform(0.5, 1.5, n))
    amps = simulate.amps.copy()
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(
        sym="C1", n_iter=5, res_start_a=25.0, reference_map=_ref(tmp_path, vmap), diameter_a=150.0, sharpen=False,
        mask="none", particle_scale=True, particle_weight="fit"))
    s4 = reg["TomoRefine3D"].run(P, j4)
    q = tf.read_poses(P, j4.id)
    from celeris.tomo_extract import TomoParticles
    tp = TomoParticles.load(P, j3.id)
    k = {int(u): i for i, u in enumerate(tp.particles["uid"])}
    truth = (np.asarray(tp.particles["number"]) - 1)[np.array([k[int(u)] for u in q["uid"]])]
    a = np.asarray(q["particle_scale"], np.float64)
    w = np.asarray(q["particle_weight"], np.float64)
    half = np.asarray(q["half"])
    t_ = amps[truth]
    for h in (0, 1):                                   # each half set normalised on its own
        sel = half == h
        assert abs(np.median(a[sel]) - 1.0) < 0.05, np.median(a[sel])
        r = t_[sel] / np.median(t_[sel])
        assert np.median(np.abs(a[sel] / r - 1)) < 0.12, np.c_[a[sel], r]
    assert np.corrcoef(a, t_)[0, 1] > 0.9, np.corrcoef(a, t_)[0, 1]
    assert np.all((w >= 0) & (w <= 1))
    ps = s4["particle_scale"]
    assert abs(ps["median"] - 1) < 0.05 and ps["p05"] < 0.8 and ps["p95"] > 1.2 and 0 <= ps["clipped_share"] <= 1
    assert "mean" in s4["particle_weight"] and s4["particle_weight"]["rule"]
    assert P.job(j4.id).find("particle_scale.png")
    assert s4["resolution_sphere_a"] < 22, s4
    # read back: TomoSet.load gives the poses job's scales / weights, by particle
    S = tf.TomoSet.load(P, j4.id, log=lambda *a: None)
    ku = {int(u): i for i, u in enumerate(q["uid"])}
    ix = np.array([ku[int(u)] for u in S.uid])
    assert np.allclose(S.pscale.numpy(), a[ix]) and np.allclose(S.pweight.numpy(), w[ix])
    # a TomoReconstructParticle at these poses applies them: the refinement's own half maps again
    j5 = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=j4.id), dict(sym="C1", diameter_a=150.0,
                                                                                 mask="none"))
    reg["TomoReconstructParticle"].run(P, j5)
    rd = lambda j, f: mrcfile.read(P.job(j).find(f)).astype(np.float64).ravel()   # noqa: E731
    cc = lambda x, y: float(np.corrcoef(x, y)[0, 1])                               # noqa: E731
    for i, f in enumerate(("half1_unfil.mrc", "half2_unfil.mrc")):
        r4, r5 = rd(j4.id, f), rd(j5.id, f)
        assert r4.size == r5.size
        c_scaled = cc(r4, r5)
        assert c_scaled > 0.999, c_scaled
        b = round(r4.size ** (1 / 3))                                              # without them: another map
        plain = tf.reconstruct_halves(S, b, "C1")[i].real()
        c_plain = cc(r4, plain.cpu().double().numpy().ravel())
        assert c_plain < c_scaled - 1e-4, (c_plain, c_scaled)
    # a refinement continued from these poses: starts from the scales with particle_scale on, says so when off
    for on in (True, False):
        lines = []
        S_ = tf.TomoSet.load(P, j4.id, log=lambda *a: None)
        tf.refine(S_, "reconstruct", sym="C1", n_iter=1, res_start=25.0, diameter_a=150.0, solvent_mask=None,
                  log=lambda *m: lines.append(" ".join(map(str, m))), particle_scale=on)
        text = "\n".join(lines)
        assert ("per-particle scales of" in text and ("the start (median" in text) == on
                and ("not used (particle_scale off)" in text) == (not on)), text


def test_refinement_off_by_default_writes_nothing_new(tmp_path):
    star, X, sub, part, vmap = simulate(tmp_path, seed=1, noise=1.0)
    n = len(X)
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, part, (np.arange(n) % 2 + 1))
    j4 = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3.id), dict(
        sym="C1", n_iter=2, res_start_a=25.0, reference_map=_ref(tmp_path, vmap), diameter_a=150.0, sharpen=False,
        mask="none"))
    s4 = reg["TomoRefine3D"].run(P, j4)
    q = tf.read_poses(P, j4.id)
    assert "particle_scale" not in q and "particle_weight" not in q
    assert "particle_scale" not in s4 and "particle_weight" not in s4


def _before_module():
    """tomo_refine.py at BEFORE, loaded as a module of the package (its relative imports: today's other modules)."""
    try:
        src = subprocess.run(["git", "show", f"{BEFORE}:celeris/tomo_refine.py"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"no git history with {BEFORE} (a shallow checkout)")
    name = "celeris._tomo_refine_before"
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "celeris"
    sys.modules[name] = mod
    exec(compile(src, f"<{BEFORE}:celeris/tomo_refine.py>", "exec"), mod.__dict__)
    return mod


@pytest.mark.skipif(not BEFORE, reason="baseline check: set CELERIS_TOMO_BEFORE to a revision "
                    "before particle_scale; later legitimate changes to refine() make it differ")
@pytest.mark.parametrize("kw", [dict(), dict(global_iters=1, global_offset_a=6.0, drop_frac=0.2)])
def test_off_is_bit_identical_to_before(tmp_path, kw):
    old = _before_module()
    star, X, sub, part, vmap = simulate(tmp_path, seed=1, noise=1.0)
    n = len(X)
    rng = np.random.default_rng(5)
    from test_tomo_refine import small_rotations
    start = tk.euler(small_rotations(n, 3.0, rng) @ tk.matrices(part))
    P, reg, j3 = project_with_stacks(tmp_path, X, sub, start, (np.arange(n) % 2 + 1))
    ref = torch.as_tensor(_lp(vmap, 30.0).astype(np.float32))
    outs = []
    for mod in (old, tf):
        S = tf.TomoSet.load(P, j3.id, dev="cpu")
        torch.manual_seed(0)
        o = mod.refine(S, ref, sym="C1", n_iter=3, res_start=25.0, diameter_a=150.0, solvent_mask=None, dev="cpu",
                       log=lambda *a: None, **kw)
        outs.append((o, S.Mp.clone(), S.off.clone()))
    (a, Mpa, offa), (b, Mpb, offb) = outs
    assert torch.equal(Mpa, Mpb) and torch.equal(offa, offb)
    assert torch.equal(a["fit"], b["fit"]) and torch.equal(a["sigma2"], b["sigma2"])
    assert torch.equal(a["fsc"], b["fsc"]) and torch.equal(a["map"], b["map"])
    assert torch.equal(a["halves"][0], b["halves"][0]) and torch.equal(a["halves"][1], b["halves"][1])
    assert b.get("particle_scale") is None and b.get("particle_weight") is None

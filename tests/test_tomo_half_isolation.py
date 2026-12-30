# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoRefine3D's refinement (tomo_refine_run.refine) keeps the half sets apart, with its default within-half
ref_denmod really applied (not bypassed) on a simulated tilt series of 100 particles (CPU):

- half 1 never sees half 2: the refinement run twice, half 2's images changed in the second, the permitted cross-half
  channels replayed from the first (the half maps' per-shell FSC, ref_denmod's FSC window, the pooled noise spectrum
  and the pooled moved share that sets the common step) - half 1's poses, every ref_denmod input / noise sample /
  output of half 1 stay bit-identical, and a planted leak (half 2's map in half 1's reference) fails the check;
- the noise groups made in the half maps' pass hold that pass's particle set (with particle scales and drop_frac:
  they used the previous pass's, review 045 B4);
- a start from two half maps (TomoRefine3D half_start, a Live refinement's later rounds), half 2's start map changed
  with its images, with and without particle scales: half 1 stays bit-identical (each half map scaled to its own half
  set's data; one scale fitted from half 1's map on both half sets' images failed it), and both halves started from
  one map of the two half maps fails the check.

    CELERIS_DEVICE=cpu pytest -q tests/test_tomo_half_isolation.py
"""
import numpy as np
import pytest
import torch

from celeris import denmod
from celeris import gpu
from celeris import refdenmod as rdm
from celeris import tomo_refine as tf
from celeris import tomo_refine_run as trr
from test_tomo_refine import APIX, project_with_stacks, simulate, small_rotations, tk

pytestmark = pytest.mark.skipif(gpu.is_gpu(gpu.default()),
                                reason="bit-identity needs deterministic sums: CELERIS_DEVICE=cpu")

PERMITTED = [(trr, "half_fsc"), (trr, "_noise_start"), (trr, "noise_update"), (trr, "_moved_share"),
             (rdm, "window_fsc")]


@pytest.fixture(scope="module")
def stacks(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tomohalves")
    rng = np.random.default_rng(5)
    star, X, sub, part, vmap = simulate(tmp, seed=1, noise=1.0, size=320)        # 100 particles
    n = len(X)
    Mp_start = small_rotations(n, 3.0, rng) @ tk.matrices(part)
    P, reg, j3 = project_with_stacks(tmp, X, sub, tk.euler(Mp_start), (np.arange(n) % 2 + 1))
    return P, j3, vmap


def _replayed(real, name, store, replay):
    def w(*a, **k):
        if not replay:
            out = real(*a, **k)
            store.setdefault(name, []).append(out.clone() if torch.is_tensor(out) else out)
            return out
        i = store.setdefault("next_" + name, [0])
        assert i[0] < len(store[name]), f"{name}: called more often than in the first run"
        out = store[name][i[0]]
        i[0] += 1
        return out.clone() if torch.is_tensor(out) else out
    return w


def _half_maps(stacks, S, change):
    """Two half maps of the particle at the working box (the particle and each half's own noise); change: half 2's
    noise drawn again."""
    from celeris.jobs import map_to_box
    b = S.c
    base = torch.as_tensor(map_to_box(stacks[2], APIX, b, S.box_a / b)).float()
    out = []
    for seed in (11, 13 if change else 12):
        g = torch.Generator().manual_seed(seed)
        out.append(base + 0.5 * base.std() * torch.randn(base.shape, generator=g))
    return out


def _run(stacks, monkeypatch, change, store, leak=False, start=None, scales=False):
    P, j3 = stacks[:2]
    replay = bool(store)
    for mod, name in PERMITTED:
        monkeypatch.setattr(mod, name, _replayed(getattr(mod, name), name, store, replay))
    S = tf.TomoSet.load(P, j3.id, torch.device("cpu"))
    two = S.half[S.pid] == 1
    if change:                       # half 2's tilt images: other images, the same every time they are read
        g = torch.Generator().manual_seed(7)
        x = S.img[two]
        S.img[two] = x + torch.randn(x.shape, generator=g).to(x.dtype) * x.std()
    trace = {"refine_half": [], "prior_in": [], "prior_out": []}
    rh = rdm.refine_half

    def rh_(x, *a, **k):
        z = k.get("noise_sample")
        trace["refine_half"].append((k.get("seed"), x.clone(), None if z is None else z.clone()))
        return rh(x, *a, **k)
    monkeypatch.setattr(rdm, "refine_half", rh_)
    hook = denmod.reference_prior(from_a=100.0, stage="half", log=lambda *a: None)
    inner = hook.apply

    def ap(maps, it, ctx):
        trace["prior_in"].append(maps[0].clone())
        out, w_, ch = inner(maps, it, ctx)
        if leak:                     # planted: half 2's map in half 1's reference
            out = [out[0] + 1e-3 * maps[1], out[1]]
        trace["prior_out"].append(out[0].clone())
        return out, w_, ch
    hook.apply = ap
    b = S.c
    r = torch.arange(b, dtype=torch.float32) - b // 2
    zz, yy, xx = torch.meshgrid(r, r, r, indexing="ij")
    mask = ((xx * xx + yy * yy + zz * zz).sqrt() < 0.45 * b).float()
    st = "reconstruct"
    if start is not None:            # two half maps (half 2's changed with its images); "shared": both from their mean
        st = _half_maps(stacks, S, change)
        if start == "shared":
            st = [0.5 * (st[0] + st[1])] * 2
    try:
        trr.refine(S, st, sym="C1", n_iter=4, res_start=25.0, diameter_a=150.0, solvent_mask=mask,
                   ref_prior=hook, drop_frac=0.0, join_halves_a=0.0, dev=torch.device("cpu"), log=lambda *a: None,
                   particle_scale=scales)
    finally:
        monkeypatch.undo()
    one = S.half == 0
    trace.update(M1=S.Mp[one].clone(), o1=S.off[one].clone(), M2=S.Mp[~one].clone())
    trace["halves"] = [h for rec in hook.history for h in rec["halves"] if h["half"] == 1]
    return trace


def _half_one_differs(stacks, monkeypatch, leak=False, start=None, scales=False) -> list:
    store = {}
    a = _run(stacks, monkeypatch, False, store, leak, start, scales)
    b = _run(stacks, monkeypatch, True, store, leak, start, scales)
    assert not torch.equal(a["M2"], b["M2"])                          # (half 2 did change)
    assert a["halves"] and all(h["applied"] for h in a["halves"]), a["halves"]    # applied, not bypassed
    assert a["prior_in"] and len(a["prior_in"]) == len(b["prior_in"])
    bad = [k for k in ("prior_in", "prior_out") if not all(torch.equal(x_, y_) for x_, y_ in zip(a[k], b[k]))]
    h1 = a["refine_half"][0::2]                                       # (half 1 first each time)
    h1b = b["refine_half"][0::2]
    if not (len(h1) == len(h1b) and all(s1 == s2 and torch.equal(x1, x2) and z1 is not None and torch.equal(z1, z2)
                                        for (s1, x1, z1), (s2, x2, z2) in zip(h1, h1b))):
        bad.append("estimator inputs")
    if not (torch.equal(a["M1"], b["M1"]) and torch.equal(a["o1"], b["o1"])):
        bad.append("poses")
    return bad


def test_half_one_never_sees_half_two(stacks, monkeypatch):
    assert _half_one_differs(stacks, monkeypatch) == []


def test_a_planted_leak_fails_the_half_isolation_check(stacks, monkeypatch):
    assert _half_one_differs(stacks, monkeypatch, leak=True) != []


@pytest.mark.parametrize("scales", [False, True])
def test_half_one_never_sees_half_two_from_own_half_maps(stacks, monkeypatch, scales):
    """A start from two half maps (half_start; a Live refinement's later rounds), with and without particle scales:
    half 2's start map and images changed, half 1's poses, references and estimator inputs bit-identical."""
    assert _half_one_differs(stacks, monkeypatch, start="own", scales=scales) == []


def test_a_shared_start_fails_the_half_isolation_check(stacks, monkeypatch):
    """Both halves started from one map made of the two half maps: half 2's start reaches half 1, and the check sees
    it."""
    assert _half_one_differs(stacks, monkeypatch, start="shared") != []


def test_noise_groups_in_the_pass_hold_that_pass_particles(stacks, monkeypatch):
    """particle_scale and drop_frac: the noise groups made with the half maps hold the particles of that
    reconstruction (each pass's main back-projection's set split in two groups), not the previous pass's."""
    P, j3 = stacks[:2]
    S = tf.TomoSet.load(P, j3.id, torch.device("cpu"))
    calls = []
    bp = trr.backproject

    def spy(S_, vols, *a, use=None, **k):
        grp = getattr(vols[0], "nch", None) == 4                     # (the noise groups' accumulators)
        calls.append((grp, np.ones(S_.n, bool) if use is None else np.asarray(use, bool).copy()))
        return bp(S_, vols, *a, use=use, **k)
    monkeypatch.setattr(trr, "backproject", spy)
    hook = denmod.reference_prior(from_a=100.0, stage="half", log=lambda *a: None)
    trr.refine(S, "reconstruct", sym="C1", n_iter=4, res_start=25.0, diameter_a=150.0, ref_prior=hook,
               drop_frac=0.25, particle_scale=True, dev=torch.device("cpu"), log=lambda *a: None)
    checked = 0
    for i in range(len(calls) - 2):
        (g0, u0), (g1, u1), (gm, um) = calls[i:i + 3]
        if g0 and g1 and not gm:                                      # groups, then that pass's half maps
            assert np.array_equal(u0 | u1, um) and not (u0 & u1).any()
            checked += 1
    assert checked >= 2 and any(not u.all() for g, u in calls if not g)    # (drop_frac did leave particles out)

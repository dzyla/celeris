# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The in-loop density modification of ONE half map (refdenmod.py, denmod.reference_prior): its noise algebra, its
boundary - of the other half only the global per-shell FSC level reaches it (a poisoned partner, a changed shared mask,
other bodies before it), no code path fits one half's map against the other - the settings it accepts, its weight, and
that it improves a phantom half against the truth. CPU, box 64 (~1 min).

    CELERIS_DEVICE=cpu pytest -q tests/test_refdenmod.py
"""
import ast
import inspect
import math
import re

import pytest
import torch

from celeris import abinitio as ab
from celeris import denmod, gpu, refdenmod as rdm

N, APIX = 64, 1.5


def _phantom(seed=1, natoms=700, rad=15):
    g = torch.Generator().manual_seed(seed)
    pos = []
    while len(pos) < natoms:
        p = (torch.rand(3, generator=g) * 2 - 1) * rad
        if p.norm() < rad:
            pos.append(p)
    idx = (torch.stack(pos) + N // 2).round().long().clamp(0, N - 1)
    d = torch.zeros(N, N, N)
    d[idx[:, 0], idx[:, 1], idx[:, 2]] += 1
    kk = (torch.fft.fftfreq(N)[:, None, None] ** 2 + torch.fft.fftfreq(N)[None, :, None] ** 2
          + torch.fft.rfftfreq(N)[None, None, :] ** 2)
    s = torch.fft.irfftn(torch.fft.rfftn(d) * torch.exp(-2 * math.pi ** 2 * (1.0 / APIX) ** 2 * kk)
                         * torch.exp(-40 / 4 * kk / APIX ** 2), s=d.shape)
    return s / s.std()


def _noise(seed, level=2.0):
    g = torch.Generator().manual_seed(seed)
    kk = torch.sqrt(torch.fft.fftfreq(N)[:, None, None] ** 2 + torch.fft.fftfreq(N)[None, :, None] ** 2
                    + torch.fft.rfftfreq(N)[None, None, :] ** 2)
    col = 1 + 3 * kk
    return level * torch.fft.irfftn(torch.fft.rfftn(torch.randn(N, N, N, generator=g)) * col, s=(N,) * 3) / col.mean()


S = _phantom()
DIAM = 2 * 19 * APIX


def _band_fsc(a, b, lo, hi):
    m = ab.sphere_mask(N, 19, 3, "cpu")
    f = ab.fsc_maps(a * m, b * m)
    box = N * APIX
    return float(f[int(box / lo):int(box / hi) + 1].mean())


# ------------------------------------------------------------------------------------------------ noise algebra
def test_noise_power_is_exact_for_stationary_noise():
    sh, nsh = rdm._shells(N, "cpu")
    kk = rdm.kgrid3(N, "cpu")
    p = (float(N) ** 3) * (0.5 + kk / N) ** 2            # a coloured spectrum (E |FFT z|^2)
    w = ab.sphere_mask(N, 12, 4, "cpu") + 0.3 * ab.sphere_mask(N, 25, 2, "cpu")
    exact = rdm.noise_power(w, p, sh, nsh)
    g = torch.Generator().manual_seed(0)
    mc = 0
    for _ in range(40):
        z = torch.fft.irfftn(torch.fft.rfftn(torch.randn(N, N, N, generator=g)) * (p / float(N) ** 3).sqrt(), s=(N,) * 3)
        Z = torch.fft.rfftn(w * z)
        mc = mc + rdm._ssum(Z.real ** 2 + Z.imag ** 2, sh, nsh) / 40
    r = (mc[3:nsh] / exact[3:nsh]).float()
    assert (r - 1).abs().max() < 0.08, r
    white = rdm.noise_power(w, torch.full_like(kk, float(N) ** 3 * 4.0), sh, nsh)       # sd 2: 4 sum(w^2) per voxel
    cnt = rdm._ssum(torch.ones_like(kk), sh, nsh)
    assert torch.allclose(white / cnt.clamp_min(1), torch.full_like(white, 4.0 * float((w * w).sum())), rtol=1e-3)


def test_noise_spectrum_outside_the_particle():
    sh, nsh = rdm._shells(N, "cpu")
    z = _noise(5)
    reg = rdm._region(N, "cpu", DIAM / APIX, rdm.POLICY)
    p = rdm._noise_psd(z, reg, sh, nsh, rdm.POLICY)
    Z = torch.fft.rfftn(z)
    truth = rdm._ssum(Z.real ** 2 + Z.imag ** 2, sh, nsh) / rdm._ssum(torch.ones_like(Z.real), sh, nsh)
    r = (p[6:nsh - 1] / truth[6:nsh - 1]).float()
    assert (r - 1).abs().median() < 0.1 and (r - 1).abs().max() < 0.35, r


def test_noise_from_groups_has_no_signal_and_the_halfs_noise():
    """Two groups of one half's particles (accumulators u_g = d_g S + noise, den d_g): the surrogate holds no signal
    and the noise power of the half solved from both groups."""
    b = 32
    g = torch.Generator().manual_seed(3)
    vols = [ab.Volume(b, "cpu", pad=2, spectrum=False) for _ in range(4)]
    n = vols[0].G ** 2 * (vols[0].G // 2)
    sig = torch.randn(n, 2, generator=g) * 3
    for q in vols:
        q._acc()
    reps = []
    for rep in range(2):
        d = [torch.rand(n, generator=g) * 2 + 0.5 for _ in range(2)]
        u = [d[i][:, None] * sig + d[i].sqrt()[:, None] * torch.randn(n, 2, generator=g) for i in range(2)]
        reps.append((d, u))
    (d, u), (d_, u_) = reps
    for q, dd, uu in ((vols[0], d[0], u[0]), (vols[1], d[1], u[1])):
        q.acc[:, :2], q.acc[:, 2], q._open = uu, dd, False
    lam = 1.0
    z = rdm.noise_from_groups(vols[0], vols[1], lam)
    # the half: (u1 + u2) / (d1 + d2 + lam), its noise = that minus the same with noise-free accumulators
    half = ab.Volume(b, "cpu", pad=2, spectrum=False)
    half._acc()
    half.acc[:, :2] = (u[0] + u[1]) - (d[0] + d[1])[:, None] * sig
    half.acc[:, 2] = d[0] + d[1]
    half._open = False
    half.solve(lam)
    noise = half.real()
    clean = ab.Volume(b, "cpu", pad=2, spectrum=False)
    clean._acc()
    clean.acc[:, :2], clean.acc[:, 2], clean._open = (d[0] + d[1])[:, None] * sig, d[0] + d[1], False
    clean.solve(lam)
    s_map = clean.real()
    assert abs(float(z.std() / noise.std()) - 1) < 0.1
    cc = float((z * s_map).sum() / (z.norm() * s_map.norm()))
    assert abs(cc) < 0.05, cc


# ------------------------------------------------------------------------------------------------ the estimator
def test_a_half_improves_from_its_own_data():
    y = S + _noise(11)
    u, info = rdm.refine_half(y, APIX, DIAM, seed=1, noise_sample=_noise(12))
    assert info["noise"] == "own particles split" and sum(info["shells_combined"].values()) > 5, info
    for lo, hi in ((6, 4.5), (4.5, 3.6)):
        assert _band_fsc(u, S, lo, hi) > _band_fsc(y, S, lo, hi) + 0.01
    u2, info2 = rdm.refine_half(y, APIX, DIAM, seed=1)                     # the half's solvent noise alone
    assert info2["noise"] == "outside the particle" and _band_fsc(u2, S, 4.5, 3.6) > _band_fsc(y, S, 4.5, 3.6)


def test_change_stays_in_the_halfs_own_band():
    y = S + _noise(11)
    u, info = rdm.refine_half(y, APIX, DIAM, seed=1, noise_sample=_noise(12))
    dU = torch.fft.rfftn(u - y)
    kk = torch.round(rdm.kgrid3(N, "cpu"))
    k_end = info["band_shells"] + 1
    assert float(dU[0, 0, 0].abs()) < 1e-3 * float(torch.fft.rfftn(y).abs().max())
    assert float(dU[kk >= k_end].abs().max()) < 1e-3 * float(dU.abs().max())


def test_strength_and_determinism():
    y = S + _noise(11)
    z = _noise(12)
    u0, _ = rdm.refine_half(y, APIX, DIAM, seed=1, noise_sample=z, strength=0.0)
    assert torch.equal(u0, y)
    a, _ = rdm.refine_half(y, APIX, DIAM, seed=1, noise_sample=z)
    b, _ = rdm.refine_half(y, APIX, DIAM, seed=1, noise_sample=z)
    assert torch.equal(a, b)
    h, _ = rdm.refine_half(y, APIX, DIAM, seed=1, noise_sample=z, strength=0.5)
    assert torch.allclose(h, y + 0.5 * (a - y), atol=1e-5 * float(y.abs().max()))
    with pytest.raises(ValueError):
        rdm.refine_half(y, APIX, DIAM, strength=1.5)


def test_pure_noise_is_left_alone_or_barely_moved():
    y, other = _noise(21), _noise(22)
    try:
        u, _ = rdm.refine_half(y, APIX, DIAM, seed=1, noise_sample=_noise(23))
    except rdm.Bypass:
        return
    for lo, hi in ((8, 5), (5, 3.5)):     # no new agreement with independent noise (no decoy correlation)
        assert abs(_band_fsc(u, other, lo, hi) - _band_fsc(y, other, lo, hi)) < 0.03


# ------------------------------------------------------------------------------------------------ the hook's boundary
@pytest.fixture
def forbid(monkeypatch):
    """The paired machinery of the standalone job must never run inside refinement."""
    def no(*a, **k):
        raise AssertionError("paired density modification called in the loop")
    from celeris import masking, sharpen
    for mod, name in ((denmod, "density_modify"), (denmod, "cross_validated"), (denmod, "_auto_prior"),
                      (denmod, "combine"), (masking, "noise_sigma"), (sharpen, "postprocess")):
        monkeypatch.setattr(mod, name, no)


def _ctx(**k):
    f = torch.full((N // 2 + 1,), 0.5)
    return {**dict(stage="half", res=4.0, apix=APIX, box_a=N * APIX, k_al=20.0, fsc=f, diameter_a=DIAM,
                   mask=ab.sphere_mask(N, 20, 3, "cpu")), **k}


def test_poisoned_partner_changes_nothing(forbid):
    """Without a noise sample of its own the other half does not reach a half at all; the weight is the images' FSC
    raised by the half's own gain, never below it."""
    hook = denmod.reference_prior(from_a=6.0, log=lambda *a: None)
    y0, y1 = S + _noise(31), S + _noise(32)
    ctx = _ctx()
    out_a, w_a, ch_a = ab._apply_ref_prior(hook, [y0, y1], 3, ctx)
    poison = torch.randn(N, N, N) * 100 + 7
    out_b, w_b, _ = ab._apply_ref_prior(hook, [y0, poison], 3, dict(ctx, mask=torch.ones(N, N, N)))
    assert ch_a and torch.equal(out_a[0], out_b[0])                 # half 1: the other half and the shared mask unused
    out_c, _, _ = ab._apply_ref_prior(hook, [poison, y1], 3, ctx)
    assert torch.equal(out_a[1], out_c[1])                          # and the other way round
    for w in w_a:
        assert bool((w >= ctx["fsc"] - 1e-6).all())
    assert len(hook.history) == 3 and all(len(r["halves"]) == 2 for r in hook.history)
    assert all("cross_validated_a" not in r for r in hook.history)


def test_the_partner_reaches_a_half_only_through_the_global_per_shell_level(forbid, monkeypatch):
    """With the halves' own noise samples the other half enters only as refdenmod.fsc_noise_levels - one number per
    Fourier shell from the two halves' FSC. Held at the clean pair's levels, a poisoned partner changes nothing; the
    levels themselves are per-shell vectors (no map, no region of the partner)."""
    y0, y1 = S + _noise(31), S + _noise(32)
    noise = lambda h: _noise(33 + h)                                # noqa: E731 - each half's own sample
    ctx = _ctx(noise=noise)
    real = rdm.fsc_noise_levels
    lv, win = real([y0, y1], DIAM / APIX)
    assert lv.shape == (2, N // 2 + 2) and win.shape == (N, N, N)   # one number per shell (and the corner bin)
    seen = []

    def fixed(maps, diameter_px, smooth=2, window=None):
        seen.append(len(maps))
        return lv, win
    monkeypatch.setattr(rdm, "fsc_noise_levels", fixed)
    hook = denmod.reference_prior(from_a=6.0, log=lambda *a: None)
    out_a, _, ch_a = ab._apply_ref_prior(hook, [y0, y1], 3, ctx)
    out_b, _, _ = ab._apply_ref_prior(hook, [y0, torch.randn(N, N, N) * 100 + 7], 3, dict(ctx, mask=torch.ones(N, N, N)))
    assert ch_a and torch.equal(out_a[0], out_b[0]) and seen == [2, 2]
    assert all(h.get("noise_level_window") == "sphere" for h in hook.history[0]["halves"])
    monkeypatch.setattr(rdm, "fsc_noise_levels", real)
    out_c, _, _ = ab._apply_ref_prior(hook, [y0, torch.randn(N, N, N) * 100 + 7], 3, ctx)
    assert not torch.equal(out_a[0], out_c[0])                      # (the real level does read the partner's FSC)


def test_no_code_path_fits_one_half_against_the_other():
    """The in-loop estimator never forms or minimises a discrepancy between a (filtered / modified) half map and the
    other half: neither refdenmod nor reference_prior calls the standalone job's paired machinery (density_modify,
    cross_validated, combine, _auto_prior, extrapolated_weights) or reads the other half's map other than through the
    global per-shell FSC (refdenmod.fsc_noise_levels and its window_fsc, the only functions given both maps)."""
    import ast
    import inspect
    paired = {"density_modify", "cross_validated", "combine", "_auto_prior", "extrapolated_weights", "_apply",
              "_extrapolated_filter", "postprocess", "noise_sigma"}
    for src in (inspect.getsource(rdm), inspect.getsource(denmod.reference_prior)):
        called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
                  for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)}
        assert not (called & paired), called & paired
    takes_both = [name for name, fn in inspect.getmembers(rdm, inspect.isfunction)
                  if fn.__module__ == rdm.__name__ and "maps" in inspect.signature(fn).parameters]
    assert sorted(takes_both) == ["fsc_noise_levels", "window_fsc"], takes_both     # (window_fsc: their FSC)
    assert "halves" not in denmod.REFERENCE_CONTEXT and "mask" not in denmod.REFERENCE_CONTEXT


def test_each_body_on_its_own_inputs_in_any_order(forbid):
    """No memo between applications: a body's references are the same whatever was modified before it (the
    MultiBody bug of the iteration-only cache), and a repeated iteration is computed again."""
    a = [S + _noise(41), S + _noise(42)]
    b = [0.7 * S.roll(5, 0) + _noise(43), 0.7 * S.roll(5, 0) + _noise(44)]
    one = denmod.reference_prior(log=lambda *x: None)
    oa, _, _ = ab._apply_ref_prior(one, a, 2, _ctx(body=1))
    ob, _, _ = ab._apply_ref_prior(one, b, 2, _ctx(body=2))
    two = denmod.reference_prior(log=lambda *x: None)
    ob2, _, _ = ab._apply_ref_prior(two, b, 2, _ctx(body=2))
    oa2, _, _ = ab._apply_ref_prior(two, a, 2, _ctx(body=1))
    for x, y in zip(oa + ob, oa2 + ob2):
        assert torch.equal(x, y)
    assert not torch.equal(oa[0], ob[0])
    assert [r["body"] for r in one.history] == [1, 2] and [r["body"] for r in two.history] == [2, 1]


def test_gate_and_bypass(forbid):
    hook = denmod.reference_prior(from_a=6.0, log=lambda *a: None)
    y = [S + _noise(51), S + _noise(52)]
    out, w, ch = ab._apply_ref_prior(hook, y, 1, _ctx(res=6.5))
    assert not ch and out[0] is y[0] and w == [None, None] and not hook.history      # coarser than from_a: not run
    out, w, ch = ab._apply_ref_prior(hook, y, 1, _ctx(res=6.0))
    assert ch and hook.history                                                       # at from_a: run (<=)
    out, w, ch = ab._apply_ref_prior(hook, [_noise(53), _noise(54)], 2, _ctx(diameter_a=0.0))
    assert out[0] is not None and w == [None, None] and not ch                       # no geometry: as they are
    assert not any(h["applied"] for h in hook.history[-1]["halves"])


def _names(src: str) -> set:
    """Every name a source mentions (calls, attributes, bare references: an alias `f = denmod.combine` counts)."""
    out = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"[A-Za-z_]\w*", n.value):
            out.add(n.value)             # getattr(denmod, "combine")
    return out


PAIRED = {"density_modify", "cross_validated", "combine", "_auto_prior", "extrapolated_weights", "_apply",
          "_extrapolated_filter", "postprocess", "noise_sigma", "weights", "selection_score"}


def _denmod_refs(src: str, inside_denmod: bool) -> set:
    """The denmod functions a source can reach: denmod.X, `from .denmod import X` (and, inside denmod itself, bare
    names of its module-level functions)."""
    out = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "denmod":
            out.add(n.attr)
        elif isinstance(n, ast.ImportFrom) and (n.module or "").endswith("denmod") and n.module != "refdenmod":
            out.update(a.name for a in n.names)
        elif inside_denmod and isinstance(n, ast.Name):
            out.add(n.id)
    return {x for x in out if inspect.isfunction(getattr(denmod, x, None))
            and getattr(denmod, x).__module__ == denmod.__name__}


def test_no_paired_function_is_reachable_through_denmod_helpers():
    """Hardening of test_refdenmod's AST check: bare references / getattr strings in the estimator's own code, and
    TRANSITIVELY the denmod functions it uses (modify, _gauss, ...): none is or reaches the standalone job's paired
    machinery."""
    roots = [inspect.getsource(rdm), inspect.getsource(denmod.reference_prior)]
    for src in roots:
        assert not (_names(src) & PAIRED - {"weights"}), _names(src) & PAIRED
    todo = [(src, False) for src in roots]
    reached = set()
    while todo:
        src, inside = todo.pop()
        for nm in _denmod_refs(src, inside) - reached - {"reference_prior"}:
            reached.add(nm)
            todo.append((inspect.getsource(getattr(denmod, nm)), True))
    assert "modify" in reached and not (reached & PAIRED), sorted(reached)


def test_callers_hand_the_estimator_no_mask_made_from_both_halves():
    """What the callers put into the context: Refine3D / LocalRefine (abinitio.refine_particles) give fixed_mask only for
    a user's mask (never the dynamic mask, made from both halves), TomoRefine3D only for a tensor solvent mask, MultiBody
    the body's own mask; no caller hands over `halves` or `mask` past REFERENCE_CONTEXT."""
    import inspect as ins
    from celeris import multibody, tomo_refine_run
    src = ins.getsource(ab.refine_particles)
    assert "fixed_mask=cur_masks[0] if fx_ else None" in src
    assert "fx_ = solvent_mask is not None and not isinstance(solvent_mask, str)" in src
    assert "fixed_mask=cur_mask if isinstance(solvent_mask, torch.Tensor) else None" in ins.getsource(tomo_refine_run)
    assert "fixed_mask=masks[k]" in ins.getsource(multibody)
    assert set(denmod.REFERENCE_CONTEXT) == {"stage", "res", "apix", "box_a", "k_al", "diameter_a", "fixed_mask", "within",
                                             "level_window", "var_map", "body", "cls", "round", "noise"}


def test_settings_are_the_measured_ones_only(monkeypatch):
    from dataclasses import replace
    denmod.reference_prior(None, log=lambda *a: None)
    denmod.reference_prior(denmod.REFERENCE_SETTINGS, log=lambda *a: None)
    with pytest.raises(ValueError):
        denmod.reference_prior(replace(denmod.REFERENCE_SETTINGS, components=5), log=lambda *a: None)
    with pytest.raises(ValueError):
        denmod.reference_prior(replace(denmod.REFERENCE_SETTINGS, b_factor=0), log=lambda *a: None)   # int, not float
    with pytest.raises(TypeError):
        denmod.reference_prior(weight="cv", log=lambda *a: None)     # (one weight: the images' SNR + the own gain)
    for bad in (dict(strength=1.5), dict(strength=float("nan")), dict(from_a=0.0), dict(stage="mean")):
        with pytest.raises(ValueError):
            denmod.reference_prior(log=lambda *a: None, **bad)
    # a DensityModifySettings field added later fails closed until it is measured with the hook
    monkeypatch.setattr(rdm, "MEASURED_SETTINGS", {k: v for k, v in rdm.MEASURED_SETTINGS.items() if k != "cycles"})
    with pytest.raises(ValueError):
        denmod.reference_prior(denmod.REFERENCE_SETTINGS, log=lambda *a: None)
    monkeypatch.undo()
    monkeypatch.setenv("CELERIS_REF_DENMOD_PRIOR", "library")
    with pytest.raises(ValueError):
        denmod.reference_prior(log=lambda *a: None)


def test_policy_is_frozen():
    with pytest.raises(Exception):
        rdm.POLICY.probes = 1                       # noqa: B010 - (frozen dataclass)


def test_a_modification_collinear_with_the_half_adds_nothing(monkeypatch):
    """D exactly proportional to the half carries no new information: the guarded solve keeps the raw half (an
    unguarded 2 x 2 solve would put large opposite weights on y and D)."""
    y = S + _noise(61)
    monkeypatch.setattr(denmod, "modify", lambda x, n, m, *a, **k: (2.0 * y.clone(), {}))
    u, info = rdm.refine_half(y, APIX, DIAM, seed=1, noise_sample=_noise(62))
    assert info["shells_combined"] == dict(protein=0, rest=0)
    # (the rest of the envelope is the half x its own signal fraction there - never amplified, no large weights)
    assert float(u.norm()) <= float(y.norm()) * 1.001


def test_only_marked_hooks_take_the_pair_dispatch():
    """A per-half hook that happens to have an `apply` attribute (a torch Module) is called per half as before."""
    calls = []

    class Hook(torch.nn.Module):
        def forward(self, x, h, it, ctx):
            calls.append(h)
            return None
    out, w, ch = ab._apply_ref_prior(Hook(), [S, S], 1, _ctx())
    assert calls == [0, 1] and not ch


def test_the_weight_is_the_images_snr_plus_a_bounded_own_gain():
    """strength 0: the raw half and the images' FSC; otherwise the weight's SNR = the images' + the modification's
    additive own gain (never below the images' FSC). The additive gain stays bounded where the images' FSC is near 0
    (a multiplicative gain there reached 20-200 x on pure noise)."""
    y = [S + _noise(71), S + _noise(72)]
    ctx = _ctx()
    h0 = denmod.reference_prior(strength=0.0, log=lambda *a: None)
    out, w, _ = ab._apply_ref_prior(h0, y, 1, ctx)
    assert torch.equal(out[0], y[0]) and torch.allclose(w[0], ctx["fsc"])       # strength 0: no gain credited
    h1 = denmod.reference_prior(log=lambda *a: None)
    _, w1, _ = ab._apply_ref_prior(h1, y, 1, ctx)
    assert bool((w1[0] >= ctx["fsc"] - 1e-6).all()) and float((w1[0] - ctx["fsc"]).max()) > 0
    low = _ctx(fsc=torch.full((N // 2 + 1,), 0.03))
    h2 = denmod.reference_prior(log=lambda *a: None)
    _, w2, _ = ab._apply_ref_prior(h2, y, 1, low)
    add = max(max(h["snr_add_max"] for h in r["halves"] if h.get("applied")) for r in h2.history)
    odds = lambda f: f / (1 - f)                                                  # noqa: E731
    assert float(odds(w2[0]).max()) <= odds(0.03) + add + 1e-4
    high = _ctx(fsc=torch.full((N // 2 + 1,), 0.9999))     # (above the odds' 0.999 clamp: never lowered)
    h3 = denmod.reference_prior(log=lambda *a: None)
    _, w3, _ = ab._apply_ref_prior(h3, y, 1, high)
    assert all(w_ is None or bool((w_ >= high["fsc"]).all()) for w_ in w3)


def test_old_jobs_say_they_run_the_within_half_estimator():
    from types import SimpleNamespace as NS
    old = NS(type="Refine3D", params=dict(ref_denmod=True, settings_version=11))
    assert "within-half" in rdm.old_job_note(old)
    # a job made without the key runs with its type's default: TomoRefine3D's is on
    assert "within-half" in rdm.old_job_note(NS(type="TomoRefine3D", params=dict(settings_version=6)))
    assert rdm.old_job_note(NS(type="Refine3D", params=dict(settings_version=11))) is None
    for j in (NS(type="Refine3D", params=dict(ref_denmod=True, settings_version=rdm.WITHIN_HALF_SINCE["Refine3D"])),
              NS(type="Refine3D", params=dict(ref_denmod=False, settings_version=1)),
              NS(type="Class3D", params=dict(ref_denmod=True))):
        assert rdm.old_job_note(j) is None
    from celeris import jobspec
    from celeris.jobs_hetero import HeteroRefineSettings
    from celeris.jobs_refine3d import Refine3DSettings
    from celeris.multibody import MultiBodySettings
    from celeris.subtract import LocalRefineSettings
    from celeris.tomo_refine import TomoRefine3DSettings
    for t, cls in (("Refine3D", Refine3DSettings), ("LocalRefine", LocalRefineSettings),
                   ("HeteroRefine", HeteroRefineSettings), ("MultiBody", MultiBodySettings),
                   ("TomoRefine3D", TomoRefine3DSettings)):
        assert jobspec.version_of(cls) >= rdm.WITHIN_HALF_SINCE[t], t    # (LocalRefine 8: later defaults)


def test_noise_from_groups_refuses_an_unsolved_half():
    q = [ab.Volume(16, "cpu", pad=2, spectrum=False) for _ in range(2)]
    with pytest.raises(rdm.Bypass):
        rdm.noise_from_groups(q[0], q[1], None)


def test_noise_from_groups_refuses_groups_that_sample_different_frequencies():
    b = 16
    q = [ab.Volume(b, "cpu", pad=2, spectrum=False) for _ in range(2)]
    for i, v in enumerate(q):
        v._acc()
        v.acc[:, :2] = torch.randn(len(v.acc), 2)
        d = torch.zeros(len(v.acc))
        d[i::2] = 1.0                                 # disjoint coverage
        v.acc[:, 2], v._open = d, False
    with pytest.raises(rdm.Bypass):
        rdm.noise_from_groups(q[0], q[1], 0.1)


def test_probes_drawn_ahead_are_the_seeded_draws():
    """The Stein probes' normal values drawn ahead on a thread (refdenmod._DrawAhead) are the draws of the seeded CPU
    generator made when needed: the noise realisations are the same."""
    n, sh_ = 24, rdm._shells(24, torch.device("cpu"))
    p = torch.rand(n, n, n // 2 + 1) + 0.5
    noise = rdm._Noise([(None, p)], None, n, *sh_)
    g = torch.Generator().manual_seed(7)
    want = [noise.draw(g) for _ in range(3)]
    ahead = rdm._DrawAhead(7, n, 3)
    got = [noise.draw(ahead) for _ in range(3)]
    assert all(torch.equal(a, b) for a, b in zip(want, got))


def test_probes_ahead_are_bounded_and_stop():
    """At most one probe waits drawn ahead (host memory 2 n^3 floats, not k), and the thread ends when the half no
    longer needs them (a bypass before the probes: close or the object going)."""
    import time as time_
    a = rdm._DrawAhead(3, 8, 1000)
    time_.sleep(0.3)
    assert a._q.qsize() <= 1
    a()
    a.close()
    a._t.join(2.0)
    assert not a._t.is_alive()
    b = rdm._DrawAhead(3, 8, 1000)
    t_ = b._t
    del b
    t_.join(2.0)
    assert not t_.is_alive()


def test_filled_frequencies_are_hermitian(monkeypatch):
    """combine_groups' fill on the x = 0 plane: a filled value and its mate (-y, -z) are drawn together (the mate the
    conjugate at its own variance), a self-conjugate point is real; sums in gpu.wide (float32 here, as on MPS: no
    float64 tensor is made)."""
    G, H, pad = 16, 8, 2
    P = G * G * H
    g = torch.Generator().manual_seed(1)
    diff = torch.randn(P, 2, generator=g)
    scale = torch.rand(P, generator=g) + 0.5
    pl = scale.view(G, G, H)[:, :, 0]
    pl.copy_(0.5 * (pl + ab.Volume._mirror_yz(pl)))          # (a finished accumulator: Hermitian weights on the plane)
    one = torch.zeros(P, dtype=torch.bool)
    one.view(G, G, H)[:6, :, 0] = True                          # (filled points on the plane, with mates)
    one.view(G, G, H)[:, :, 0] |= ab.Volume._mirror_yz(one.view(G, G, H)[:, :, 0].clone())
    one.view(G, G, H)[G // 2, G // 2, 0] = True                 # (the origin: self-conjugate)
    one.view(G, G, H)[3:5, 2:9, 3] = True                       # (off the plane)
    ok = ~one
    made = []
    real_zeros = torch.zeros

    def no64(*a, **k):
        made.append(k.get("dtype"))
        return real_zeros(*a, **k)
    monkeypatch.setattr(gpu, "wide", lambda dev=None: torch.float32)
    monkeypatch.setattr(torch, "zeros", no64)
    rdm._fill_one_group(diff, scale, ok, one, G, pad, seed=4)
    monkeypatch.setattr(torch, "zeros", real_zeros)
    assert torch.float64 not in made
    d = diff.view(G, G, H, 2)[:, :, 0]
    m = ab.Volume._mirror_yz(d.clone())
    f = one.view(G, G, H)[:, :, 0]
    s0 = scale.view(G, G, H)[:, :, 0]
    sm = ab.Volume._mirror_yz(s0.clone())
    r = (s0 / sm).sqrt()
    assert torch.allclose(d[..., 0][f], (m[..., 0] * r)[f], atol=1e-5)
    assert torch.allclose(d[..., 1][f], (-m[..., 1] * r)[f], atol=1e-5)
    assert float(d[G // 2, G // 2, 1]) == 0.0 and float(d[G // 2, G // 2, 0]) != 0.0


@pytest.mark.skipif(not gpu.is_gpu(gpu.default()) or gpu.kind() == "mps",
                    reason="both halves at once only on a GPU with side streams (none on MPS: one after the other)")
def test_both_halves_at_once_give_the_numbers_one_after_the_other(monkeypatch):
    """denmod.reference_prior's apply runs the two halves at once (side streams) when both fit: the modified halves
    and the records are those of running them one after the other (CELERIS_REFDENMOD_PARALLEL=0)."""
    dev = gpu.default()
    n1, n2 = _noise(3), _noise(4)
    maps = [(S + n1).to(dev), (S + n2).to(dev)]
    fsc = ab.fsc_maps(maps[0], maps[1]).float()

    def run(par):
        monkeypatch.setenv("CELERIS_REFDENMOD_PARALLEL", par)
        hook = denmod.reference_prior(from_a=30.0, log=lambda *a: None)
        ctx = dict(stage="half", res=6.0, apix=APIX, box_a=N * APIX, k_al=N / 2 - 1, diameter_a=DIAM, fsc=fsc,
                   noise=lambda h: ((n1 - n2) * 0.5 * (1 if h == 0 else -1)).to(dev))
        out, w, _ = hook.apply(maps, 3, ctx)
        rec = hook.history[-1]["halves"]
        return [o.cpu() for o in out], [{k: v for k, v in r.items() if k != "seconds"} for r in rec], hook
    (a, ra, h0), (b, rb, h1) = run("0"), run("1")
    assert h0.parallel_runs == 0 and h1.parallel_runs == 1        # (the side streams did run)
    assert all(r["applied"] for r in ra), ra
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert ra == rb


@pytest.mark.skipif(not gpu.is_gpu(gpu.default()) or gpu.kind() == "mps",
                    reason="both halves at once only on a GPU with side streams (none on MPS: one after the other)")
def test_both_halves_at_once_retry_after_out_of_memory(monkeypatch):
    """A half whose noise sample ran out of memory beside the other is made again alone - its sample too (not the
    stored out-of-memory error raised a second time) - and gives the numbers of one after the other."""
    dev = gpu.default()
    n1, n2 = _noise(3), _noise(4)
    maps = [(S + n1).to(dev), (S + n2).to(dev)]
    fsc = ab.fsc_maps(maps[0], maps[1]).float()
    real_ = rdm.scale_sample_to_level
    fail = {"n": 0}

    def once_oom(z, *a, **k):
        if fail["n"] == 0:
            fail["n"] += 1
            raise gpu.OutOfMemoryError("test: out of memory")
        return real_(z, *a, **k)

    def run(par, oom):
        monkeypatch.setenv("CELERIS_REFDENMOD_PARALLEL", par)
        monkeypatch.setattr(rdm, "scale_sample_to_level", once_oom if oom else real_)
        hook = denmod.reference_prior(from_a=30.0, log=lambda *a: None)
        ctx = dict(stage="half", res=6.0, apix=APIX, box_a=N * APIX, k_al=N / 2 - 1, diameter_a=DIAM, fsc=fsc,
                   noise=lambda h: ((n1 - n2) * 0.5 * (1 if h == 0 else -1)).to(dev))
        out, w, _ = hook.apply(maps, 3, ctx)
        return [o.cpu() for o in out], hook
    (a, _), (b, hb) = run("0", False), run("1", True)
    assert fail["n"] == 1 and hb.parallel_runs == 1
    assert all(h["applied"] for h in hb.history[-1]["halves"]), hb.history[-1]["halves"]
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_multibody_noise_comes_from_outside_the_particle():
    """MultiBody hands the estimator no noise sample (its documented fallback, docs/wiki/multibody.md): each body's
    half is modified with its noise measured outside the particle, and the record says so."""
    from celeris import multibody
    src = inspect.getsource(multibody)
    call = src[src.index("_apply_ref_prior(ref_prior, hr, it, dict("):]
    call = call[:call.index("))") + 2]
    assert "noise" not in call, call
    y = [S + _noise(81), S + _noise(82)]
    hook = denmod.reference_prior(log=lambda *a: None)
    ab._apply_ref_prior(hook, y, 1, {k: v for k, v in _ctx().items() if k != "noise"})
    halves = hook.history[-1]["halves"]
    assert all(h["applied"] and h.get("noise") == "outside the particle" for h in halves), halves



def _variance_ratio(pref: bool, R: int = 20, b: int = 24, n: int = 300, apart_deg: float = 4.0, sym: str = "C1",
                    resample: bool = False):
    """Pure-noise images inserted for real (trilinear, CTF, particle scales, two weighted poses per image - a
    marginalised insertion) into two groups (Volume nch 4, as refine_particles' noise groups): per shell the noise
    sample's power over the half map's (both solved, cropped, rfftn), the per-voxel log ratio's sd, and the share of
    frequencies one group alone sampled. pref: 80 % of the views within 15 deg of one."""
    from celeris.maputil import kgrid3
    g0 = torch.Generator().manual_seed(5)
    rot, psi = torch.rand(n, generator=g0) * 360, torch.rand(n, generator=g0) * 360
    tilt = torch.rad2deg(torch.acos(1 - 2 * torch.rand(n, generator=g0)))
    if pref:
        m = torch.rand(n, generator=g0) < 0.8
        tilt[m] = torch.rand(int(m.sum()), generator=g0) * 15
    A1 = ab.euler_to_matrix(rot, tilt, psi)
    A2 = A1 @ ab.euler_to_matrix(torch.zeros(n), torch.full((n,), float(apart_deg)), torch.zeros(n))
    ops = ab.symmetry_ops(sym).float() if sym != "C1" else None
    w = torch.rand(n, generator=g0) * 0.6 + 0.2
    ps = torch.rand(n, generator=g0) * 0.6 + 0.7
    ctf = torch.rand(n, b, b // 2 + 1, generator=g0) * 0.8 + 0.2
    grp = rdm.group_of(torch.arange(n))
    vh = vz = 0
    for r in range(R):
        x = torch.randn(n, b, b // 2 + 1, dtype=torch.complex64, generator=g0)
        V = [ab.Volume(b, "cpu", pad=2, spectrum=False) for _ in (0, 1)]
        for v in V:
            v.nch = 4
            v.clear()
        for gi in (0, 1):
            s = grp == gi
            for A_, ww in ((A1, w), (A2, 1 - w)):
                a = (ww * ps)[s, None, None]
                V[gi].insert((x * ctf)[s] * a, (ctf * ctf)[s] * (ww * ps ** 2)[s, None, None], A_[s], kmax=b / 2 - 1,
                             v2=(ctf[s] * a) ** 2, ops=None if resample else ops)
        if resample and ops is not None:      # (refine_particles at pad 2: the accumulators resampled once after)
            for v in V:
                v.symmetrize(ops)
        Hh = ab.Volume(b, "cpu", pad=2, spectrum=False)
        Hh.clear()
        Hh.add_acc(V[0])
        Hh.add_acc(V[1])
        reg = ab.own_regulariser(Hh, 0.02)
        Hh.solve(reg)
        q = rdm.combine_groups(V[0], V[1], seed=r)
        z = rdm.solve_noise(q, reg)
        vh = vh + torch.fft.rfftn(Hh.real()).abs() ** 2 / R
        vz = vz + torch.fft.rfftn(z).abs() ** 2 / R
    kk = kgrid3(b, "cpu").round().long()
    ratio = [float(vz[kk == k].mean() / vh[kk == k].mean()) for k in range(2, b // 2 - 1)]
    band = (kk >= 2) & (kk < b // 2 - 1)
    return ratio, float(torch.log(vz[band] / vh[band]).std()), q.filled_share


def test_noise_sample_variance_is_the_halfs_under_real_insertion():
    """The noise sample's variance is the half map's own under real insertion (trilinear, CTF, particle scales,
    marginalised weights): uniform views - every shell within 10 % and the per-voxel spread that of the Monte Carlo
    average itself (sqrt(2 / R)); 80 % of the views within 15 deg of one - the quarter of the frequencies one group
    alone sampled filled with noise of the measured level (not zeros: the shells stay above 0.55; independent draws do
    not carry the trilinear correlation between neighbouring frequencies, so the outer shells read low before the
    sample is raised to the global per-shell level: 0.60 - 0.99 here)."""
    r, sd, filled = _variance_ratio(False)
    assert 0.8 < r[0] < 1.25 and all(0.9 < x < 1.12 for x in r[1:]), r      # (shell 2: few frequencies)
    assert sd < 1.15 * math.sqrt(2 / 20), sd
    r, sd, filled = _variance_ratio(True)
    assert filled > 0.1 and all(x > 0.55 for x in r), (r, filled)


def test_noise_sample_variance_with_correlated_insertions():
    """The fourth channel V counts every inserted point as independent; one image coefficient inserted more than once
    (two marginalised poses on the same voxels, symmetry copies inserted per operator or resampled after) is
    correlated, and V under-counts it. The combination's factor sqrt((V1 + V2) / (V1 / d1^2 + V2 / d2^2)) does not
    change when both groups' V are off by a common factor, and the fill's level is measured relative to V: the sample
    keeps the half's variance where the two groups' under-counts agree (a random split of particles: in expectation).
    Measured: every shell from 3 within 12 %."""
    for kw in (dict(apart_deg=0.0), dict(sym="D2"), dict(sym="C4", resample=True, apart_deg=0.0)):
        r, sd, _ = _variance_ratio(False, **kw)
        assert 0.7 < r[0] < 1.35 and all(0.88 < x < 1.15 for x in r[1:]), (kw, r)
        assert sd < 1.25 * math.sqrt(2 / 20), (kw, sd)
    # unequal group supports with correlated insertions (80 % of views within 15 deg, both poses on the same voxels):
    # as test_noise_sample_variance_is_the_halfs_under_real_insertion's preferred case (0.61 - 0.99 there), the filled
    # outer shells read low (0.53 - 0.99 here) until the sample is raised to the global per-shell level
    r, _, filled = _variance_ratio(True, apart_deg=0.0)
    assert filled > 0.1 and all(x > 0.5 for x in r), (r, filled)

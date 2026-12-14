# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Calibration of density modification's reported resolution: the cross-validated FSC (denmod.py,
fsc_cv = FSC(U1, A2) FSC(U2, A1) / FSC(A1, A2)) against the true FSC of the modified maps with a known truth.

    python scripts/denmod_calibration.py --model m1.cif [--model m2.cif ...] --record out.json \
        [--box 160] [--apix 1.0] [--seeds 5] [--targets 3.5,4.5,6.5] [--shared-fraction 0.1] \
        [--real h1.mrc,h2.mrc,model.cif[,nodock] ...]

Phantoms: truth S = the deposited model's map (modelval.model_map: the model's own B-factors + 10 apix^2, waters
removed, centred in the box), normalised to sd 1. Half maps A_i = S + e_i, e_i white Gaussian noise whose power puts
the masked half-map FSC near 0.143 at the target resolution (signal power of S times a proxy mask - model mask 3 A +
6 A soft edge - against the noise power under the same mask; the auto mask differs, so the measured input crossing is
reported). --model path,box,apix sets a phantom's own grid. Conditions (each
`--seeds` noise draws per model, density_modify with default settings, solvent mask "auto" = masks.auto_mask of the
halves, the DensityModify job's default, unless stated):
    equal       e_1, e_2 independent, equal power, at every target
    unequal     e_2 with twice the power of e_1 (middle target)
    shared_noise  a white component common to both halves = --shared-fraction of each half's noise power
                  (total unchanged); it is signal to every half-map FSC, input included
    shared_feature  a false feature in both halves: a contiguous 3 % of the atoms displaced 4 A (seeded direction),
                  at 0.5 x their density, not in the truth; also its amplitude in the input / modified maps
                  (<X - S, F> / <F, F> where |F| > 5 % of its peak; and F's least-squares coefficient over S's)
    null        no signal: A_i = e_i (middle target's noise), mask = the auto mask of the matching equal case
    truncated   signal only to 8 A (S low-passed, cosine edge 1 shell) + noise; truth = the full S
    mask_tight / mask_loose  as equal (middle target) with a tight mask (model mask 2 A + 2 A soft edge) / a loose
                  sphere (atoms' max radius + 10 A, 6 A soft edge)
True FSCs (plain masked FSC, abinitio.fsc_maps, of X * m with S * m; m = the case's auto mask, also for the mask
conditions, where the same is reported in the job's own mask too; and in the model mask, 3 A + 3 A soft edge, the
region a map-model FSC scores: truth_atoms - the estimates are still the solvent-mask curves; there also rel_cv
with the truth as a perfect model, the phantom value of the real-map ratio below):
    true_half    c(U1) c(U2): the FSC two independent halves of the modified halves' quality would have - what
                 fsc_cv estimates (c = correlation with the truth per shell)
    true_full    C = c(avg(U1, U2)); C^2 is the FSC two independent full maps of that quality would have; its
                 half-map equivalent C^2 / (2 - C^2) (inverse of 2F / (1 + F)). Lower than true_half when the
                 modified halves' errors are correlated (the final map is their average)
    true_input   c(A1) c(A2): what the input half-map FSC estimates
Reported: resolution at 0.143 (maputil.resolution_from_fsc) of fsc_cv, the modified halves' own FSC (dm), the input
FSC and the true curves; bias = estimate - truth (A, negative: the estimate is optimistic), also in shells (shells_*:
crossing shell of the estimate - of the truth, positive: optimistic); per-shell mean differences from 8 A to 3 shells
past the true crossing.
Real maps (optional, --real, case_01, case_02, ...): density_modify on two refined half maps (auto mask), the model docked into the input
average (scripts/denmod_eval.dock), map-model FSC in the model mask (modelval.validate) of the input average and of
the modified average, against the full-map correlation each half-map FSC predicts, sqrt(2 F / (1 + F)) (input FSC,
fsc_cv, the modified halves' own FSC). Per shell rel_cv = (measured / predicted from fsc_cv for the modified map) /
(measured / predicted from the input FSC for the input map), averaged over bands where the input FSC >= 0.05: 1 if
fsc_cv predicts the modified map as well as the gold-standard FSC predicts the input (the model's own error and the
model-mask / solvent-mask difference divide both); < 1: fsc_cv optimistic, or the modified halves' errors correlated.
The record goes through scripts/public_record.public_arguments (no paths; models as phantom_NN, the real map case_01).
GPU held through the Celeris GPU ledger (gpulock.process_hold).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from celeris import denmod, gpu, modelval  # noqa: E402
from celeris.abinitio import fsc_maps  # noqa: E402
from celeris.maputil import read_mrc, resolution_from_fsc  # noqa: E402
from celeris.masks import auto_mask  # noqa: E402
from public_record import public_arguments  # noqa: E402

QUIET = lambda *a, **k: None  # noqa: E731


def _r(x, d=4):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def _curve(v):
    return [None if not np.isfinite(x) else round(float(x), 4) for x in np.asarray(v, float)]


def load_model(path):
    m = modelval.read_model(path)
    keep = ~np.isin(m.resname.astype(str), ("HOH", "WAT", "DOD"))
    return modelval.subset(m, keep)


def shell_power(S, n, dev):
    sh = denmod._shell_index(n, dev)
    F = torch.fft.rfftn(S)
    p = denmod._ssum(F.abs() ** 2, sh, n // 2 + 1)
    c = denmod._ssum(torch.ones_like(F.real), sh, n // 2 + 1)
    return (p / c.clamp_min(1)).cpu().numpy()


def lowpass(S, n, apix, res_a):
    sh = denmod._shell_index(n, S.device).reshape(n, n, n // 2 + 1).double()
    k0 = n * apix / res_a
    w = torch.clamp(sh - k0 + 0.5, 0, 1)                      # cosine edge over one shell
    w = 0.5 * (1 + torch.cos(math.pi * w))
    return torch.fft.irfftn(torch.fft.rfftn(S) * w.float(), s=(n,) * 3)


def sphere(n, apix, radius_a, soft_a, dev):
    o = (torch.arange(n, device=dev) - n // 2).float() * apix
    z, y, x = torch.meshgrid(o, o, o, indexing="ij")
    d = torch.sqrt(x * x + y * y + z * z)
    e = torch.clamp((d - radius_a) / soft_a, 0, 1)
    return 0.5 * (1 + torch.cos(math.pi * e))


def amask(A1, A2, apix, dev):
    """The DensityModify job's automatic mask (masks.auto_mask) of two half maps on dev."""
    return auto_mask(A1.cpu().numpy(), A2.cpu().numpy(), apix, dev=dev)[0]


def fsc(a, b, m):
    return fsc_maps(a * m, b * m).double().cpu().numpy()


def res(f, box_a):
    return float(resolution_from_fsc(np.asarray(f, float), box_a))


def half_equivalent(C):
    c2 = np.clip(C, 0, 1) ** 2
    return c2 / (2 - c2)


ATOMS = {}      # the current phantom's model mask (modelval.model_mask, 3 A + 3 A soft edge: modelval.validate's)


def one_case(S, A1, A2, mask, ref_mask, apix, dev, keep_curves=False, feature=None):
    """density_modify on (A1, A2) in `mask`; true curves in ref_mask (and in mask when it differs)."""
    n = S.shape[0]
    box_a = n * apix
    t0 = time.perf_counter()
    r = denmod.density_modify(A1, A2, mask, apix, dev=dev, log=QUIET)
    secs = time.perf_counter() - t0
    u1, u2 = (torch.as_tensor(r[k], device=dev) for k in ("half1", "half2"))
    cv, dm, inp = (np.asarray(r["fsc"][k], float) for k in ("cv", "dm", "input"))
    out = dict(seconds=round(secs, 2), resolution_input_a=_r(r["resolution_input_a"], 3),
               resolution_cv_a=_r(r["resolution_a"], 3), resolution_dm_a=_r(r["resolution_dm_a"], 3),
               mask_fraction=_r(float(mask.mean()), 4), skipped_halves=[int(x) for x in r.get("skipped", [])],
               warnings=list(r.get("warnings", [])))
    masks = dict(ref=ref_mask) if mask is ref_mask else dict(ref=ref_mask, own=mask)
    if ATOMS.get("mask") is not None:   # where the atoms are: the region a map-model FSC scores
        masks["atoms"] = ATOMS["mask"]
    curves = dict(cv=cv, dm=dm, input=inp)
    for tag, mm in masks.items():
        cA1, cA2, cU1, cU2 = (fsc(x, S, mm) for x in (A1, A2, u1, u2))
        cavg = fsc(0.5 * (u1 + u2), S, mm)
        t = dict(true_half=cU1 * cU2, true_full=half_equivalent(cavg), true_input=cA1 * cA2,
                 true_u1=np.clip(cU1, 0, 1) ** 2, true_u2=np.clip(cU2, 0, 1) ** 2)
        k_true = int(round(box_a / max(res(t["true_half"], box_a), 1e-3)))
        lo, hi = int(math.ceil(box_a / 8.0)), min(len(cv), k_true + 4)
        sel = slice(lo, hi)
        d = {}
        for k, v in t.items():
            d[f"resolution_{k}_a"] = _r(res(v, box_a), 3)
        d["bias_cv_vs_true_half_a"] = _r(out["resolution_cv_a"] - d["resolution_true_half_a"], 3)
        d["bias_cv_vs_true_full_a"] = _r(out["resolution_cv_a"] - d["resolution_true_full_a"], 3)
        d["bias_dm_vs_true_half_a"] = _r(out["resolution_dm_a"] - d["resolution_true_half_a"], 3)
        d["bias_input_vs_true_input_a"] = _r(out["resolution_input_a"] - d["resolution_true_input_a"], 3)
        ks = lambda x: int(round(box_a / x))  # noqa: E731 - shell of a crossing
        d["shells_cv_minus_true_half"] = ks(out["resolution_cv_a"]) - ks(d["resolution_true_half_a"])
        d["shells_dm_minus_true_half"] = ks(out["resolution_dm_a"]) - ks(d["resolution_true_half_a"])
        d["shells_input_minus_true_input"] = ks(out["resolution_input_a"]) - ks(d["resolution_true_input_a"])
        d["shell_mean_cv_minus_true_half"] = _r(np.nanmean(cv[sel] - t["true_half"][sel]))
        d["shell_mean_cv_minus_true_full"] = _r(np.nanmean(cv[sel] - t["true_full"][sel]))
        d["shell_mean_dm_minus_true_half"] = _r(np.nanmean(dm[sel] - t["true_half"][sel]))
        d["shell_mean_input_minus_true_input"] = _r(np.nanmean(inp[sel] - t["true_input"][sel]))
        d["shell_band_a"] = [round(box_a / lo, 2), round(box_a / max(hi - 1, 1), 2)]
        if tag == "atoms":      # the real-map check's ratio with the truth as a perfect model: rel_cv = (C(avg U) /
            # pred(fsc_cv)) / (C(avg A) / pred(input FSC)) per shell, 6 A .. input FSC >= 0.05 (cf. real_case)
            pr = lambda f: np.sqrt(2 * np.clip(np.nan_to_num(f), 0, 1) / (1 + np.clip(np.nan_to_num(f), 0, 1)))  # noqa
            cin = fsc(0.5 * (A1 + A2), S, mm)
            k6 = int(math.ceil(box_a / 6.0))
            low = np.nonzero(np.nan_to_num(inp[k6:], nan=-1) < 0.05)[0]
            kv = k6 + int(low[0]) if len(low) else len(inp)
            if kv > k6:
                rel = (cavg / np.maximum(pr(cv), 1e-6)) / (cin / np.maximum(pr(inp), 1e-6))
                d["rel_cv_6a_to_valid"] = _r(np.nanmean(rel[k6:kv]))
                k_in = min(kv, int(box_a / max(out["resolution_input_a"], 1e-3)) + 1)
                if k_in > k6:
                    d["rel_cv_6a_to_input_res"] = _r(np.nanmean(rel[k6:k_in]))
                if kv > k_in:
                    d["rel_cv_input_res_to_valid"] = _r(np.nanmean(rel[k_in:kv]))
        out["truth_" + tag] = d
        if tag == "ref":
            curves.update(t)
    if feature is not None:     # the false feature's amplitude in each map: <X - S, F> / <F, F> where F is (1: as input)
        reg = (feature.abs() > 0.05 * feature.abs().max()).float()
        ff = float((feature * feature * reg).sum())
        for k, x in (("input_avg", 0.5 * (A1 + A2)), ("denmod_avg", 0.5 * (u1 + u2)), ("denmod_half1", u1)):
            out[f"feature_amplitude_{k}"] = _r(float(((x - S) * feature * reg).sum()) / ff)
        # the same for the modified average filtered as the final map is (scale-free): least squares on S + F
        x = (0.5 * (u1 + u2) * reg).flatten().double()
        B = torch.stack([(S * reg).flatten(), (feature * reg).flatten()], 1).double()
        c = torch.linalg.lstsq(B, x[:, None]).solution.flatten()
        out["feature_over_truth_scale_denmod_avg"] = _r(float(c[1] / c[0]))
        x = (0.5 * (A1 + A2) * reg).flatten().double()
        c = torch.linalg.lstsq(B, x[:, None]).solution.flatten()
        out["feature_over_truth_scale_input_avg"] = _r(float(c[1] / c[0]))
    if keep_curves:
        out["curves"] = {k: _curve(v) for k, v in curves.items()}
    out["_curves"] = curves
    return out


def phantom_runs(spec, label, a, dev, log):
    path, *rest = spec.split(",")
    n, apix = (int(rest[0]), float(rest[1])) if rest else (a.box, a.apix)
    box_a = n * apix
    m = load_model(path)
    c = m.xyz.mean(0)
    origin = c - (n // 2) * apix
    S = modelval.model_map(m, n, apix, origin, dev=dev)
    S = S / S.std()
    norm = float(modelval.model_map(m, n, apix, origin, dev=dev).std())
    rmax = float(np.sqrt(((m.xyz - c) ** 2).sum(1)).max())
    # the noise level of a target is set on the masked FSC: S times a proxy solvent mask (model mask 3 A + 6 A soft
    # edge), its shell power against white noise times the same mask (n^3 sigma^2 <m^2> per coefficient)
    proxy = modelval.model_mask(m, n, apix, origin, radius_a=3.0, soft_a=6.0, dev=dev)
    P = shell_power(S * proxy, n, dev)
    m2 = float((proxy ** 2).mean())
    targets = [float(t) for t in a.targets.split(",")]
    mid = targets[len(targets) // 2]

    def sigma(d):
        k0 = int(round(box_a / d))
        p = float(np.mean(P[k0 - 1:k0 + 2]))
        return math.sqrt(p * (1 - 0.143) / 0.143 / n ** 3 / m2)

    tight = modelval.model_mask(m, n, apix, origin, radius_a=2.0, soft_a=2.0, dev=dev)
    ATOMS["mask"] = modelval.model_mask(m, n, apix, origin, radius_a=3.0, soft_a=3.0, dev=dev)
    loose = sphere(n, apix, min(rmax + 10.0, box_a / 2 - 7.0), 6.0, dev)
    rec = dict(phantom=label, atoms=int(len(m)), box=n, apix=apix, max_radius_a=round(rmax, 1),
               b_factor_percentiles_5_50_95=[round(float(x), 1) for x in np.percentile(m.b, [5, 50, 95])],
               targets_a=targets, sigma={str(t): _r(sigma(t), 5) for t in targets}, runs=[])
    S_lp = lowpass(S, n, apix, 8.0)

    def noise(seed, s):
        g = torch.Generator(device=dev).manual_seed(int(seed))
        return s * torch.randn((n,) * 3, generator=g, device=dev)

    def add(cond, seed, target, r, extra=None):
        r = dict(condition=cond, seed=seed, target_a=target, **(extra or {}), **r)
        r.pop("_curves", None)
        rec["runs"].append(r)
        tr = r["truth_ref"]
        log(f"[{label}] {cond:15s} seed {seed} target {target}: input {r['resolution_input_a']:.2f} "
            f"(true {tr['resolution_true_input_a']:.2f}), cv {r['resolution_cv_a']:.2f} vs true half "
            f"{tr['resolution_true_half_a']:.2f} / full {tr['resolution_true_full_a']:.2f}, dm "
            f"{r['resolution_dm_a']:.2f} ({r['seconds']} s)")

    want = (lambda c: True) if not a.only else (lambda c: c in a.only.split(","))
    for seed in range(a.seeds):
        base = 1000 * seed + 17
        for ti, t in enumerate(targets):
            s = sigma(t)
            A1, A2 = S + noise(base + 2 * ti, s), S + noise(base + 2 * ti + 1, s)
            mk = torch.as_tensor(amask(A1, A2, apix, dev), device=dev)
            if want("equal"):
                r = one_case(S, A1, A2, mk, mk, apix, dev, keep_curves=seed == 0)
                add("equal", seed, t, r)
            if t != mid:
                continue
            for cond, mm in (("mask_tight", tight), ("mask_loose", loose)):
                if want(cond):
                    r = one_case(S, A1, A2, mm, mk, apix, dev, keep_curves=seed == 0)
                    add(cond, seed, t, r)
            if not want("null"):
                continue
            # null: no signal, the same noise, this case's auto mask
            try:
                r = one_case(S, A1 - S, A2 - S, mk, mk, apix, dev, keep_curves=seed == 0)
            except RuntimeError as e:   # recorded (a finding about density_modify on null data)
                rec.setdefault("errors", []).append(dict(condition="null", seed=seed, target_a=t,
                                                         error=type(e).__name__, message=str(e)[:200]))
                log(f"[{label}] null seed {seed}: density_modify raised {type(e).__name__}: {str(e)[:120]}")
                continue
            cvv = np.asarray(r["_curves"]["cv"], float)
            dmv = np.asarray(r["_curves"]["dm"], float)
            inv = np.asarray(r["_curves"]["input"], float)
            null = dict(cv_mean_abs_from_shell4=_r(np.nanmean(np.abs(cvv[4:]))),
                        cv_max_from_shell4=_r(np.nanmax(cvv[4:])),
                        cv_shells_above_0143_from_shell4=int(np.nansum(cvv[4:] > 0.143)),
                        dm_max_from_shell4=_r(np.nanmax(dmv[4:])),
                        input_max_from_shell4=_r(np.nanmax(inv[4:])),
                        input_shells_above_0143_from_shell4=int(np.nansum(inv[4:] > 0.143)),
                        dm_shells_above_0143_from_shell4=int(np.nansum(dmv[4:] > 0.143)),
                        shells_from4=int(np.sum(np.isfinite(cvv[4:]))),
                        halves_skipped=int(sum(r.get("skipped_halves") or [])),
                        cv_equals_input=bool(np.allclose(cvv, inv, equal_nan=True)))
            add("null", seed, t, r, dict(null=null))
        s = sigma(mid)
        if want("unequal"):
            A1, A2 = S + noise(base + 101, s), S + noise(base + 102, math.sqrt(2) * s)
            mk = torch.as_tensor(amask(A1, A2, apix, dev), device=dev)
            add("unequal", seed, mid, one_case(S, A1, A2, mk, mk, apix, dev, keep_curves=seed == 0))
        f = a.shared_fraction
        if want("shared_noise"):
            common = noise(base + 103, math.sqrt(f) * s)
            A1 = S + common + noise(base + 104, math.sqrt(1 - f) * s)
            A2 = S + common + noise(base + 105, math.sqrt(1 - f) * s)
            mk = torch.as_tensor(amask(A1, A2, apix, dev), device=dev)
            add("shared_noise", seed, mid, one_case(S, A1, A2, mk, mk, apix, dev, keep_curves=seed == 0),
                dict(shared_fraction_of_noise_power=f))
        if want("shared_feature"):
            rng = np.random.default_rng(base + 106)
            cnt = max(1, int(0.03 * len(m)))
            i0 = int(rng.integers(0, len(m) - cnt))
            d = rng.standard_normal(3)
            d = 4.0 * d / np.linalg.norm(d)
            from dataclasses import replace
            sel = np.zeros(len(m), bool)
            sel[i0:i0 + cnt] = True
            seg = modelval.subset(m, sel)
            seg = replace(seg, xyz=seg.xyz + d[None])
            Ff = 0.5 * modelval.model_map(seg, n, apix, origin, dev=dev) / norm
            A1, A2 = S + Ff + noise(base + 107, s), S + Ff + noise(base + 108, s)
            mk = torch.as_tensor(amask(A1, A2, apix, dev), device=dev)
            r = one_case(S, A1, A2, mk, mk, apix, dev, keep_curves=seed == 0, feature=Ff)
            add("shared_feature", seed, mid, r,
                dict(feature_atoms=int(cnt), feature_shift_a=4.0, feature_scale=0.5,
                     feature_power_vs_truth=_r(float((Ff ** 2).sum() / (S ** 2).sum()), 5)))
        if want("truncated_8A"):
            # signal only to 8 A; truth = the full map
            A1, A2 = S_lp + noise(base + 109, s), S_lp + noise(base + 110, s)
            mk = torch.as_tensor(amask(A1, A2, apix, dev), device=dev)
            r = one_case(S, A1, A2, mk, mk, apix, dev, keep_curves=seed == 0)
            cvv = np.asarray(r["_curves"]["cv"], float)
            th = np.asarray(r["_curves"]["true_half"], float)
            tf = np.asarray(r["_curves"]["true_full"], float)
            lo, hi = int(math.ceil(box_a / 8.0)) + 2, int(box_a / 4.0) + 1
            past = dict(band_a=[round(box_a / lo, 2), round(box_a / (hi - 1), 2)],
                        cv_mean=_r(np.nanmean(cvv[lo:hi])), true_half_mean=_r(np.nanmean(th[lo:hi])),
                        true_full_mean=_r(np.nanmean(tf[lo:hi])))
            add("truncated_8A", seed, mid, r, dict(past_8a=past))
        gpu.empty_cache()
    return rec


def summarise(records):
    rows = {}
    for rec in records:
        for r in rec["runs"]:
            key = f"{r['condition']}@{r['target_a']:g}"
            rows.setdefault(key, []).append(r)
    out = {}
    for key, rs in rows.items():
        def stat(get):
            v = np.array([get(r) for r in rs if get(r) is not None], float)
            return None if not len(v) else dict(mean=_r(v.mean(), 3), sd=_r(v.std(ddof=1) if len(v) > 1 else 0, 3),
                                                 median=_r(np.median(v), 3), within_1=_r(np.mean(np.abs(v) <= 1), 3),
                                                 min=_r(v.min(), 3), max=_r(v.max(), 3), n=int(len(v)))
        tr = lambda k: (lambda r: r["truth_ref"][k])  # noqa: E731
        o = dict(resolution_input_a=stat(lambda r: r["resolution_input_a"]),
                 resolution_true_input_a=stat(tr("resolution_true_input_a")),
                 resolution_cv_a=stat(lambda r: r["resolution_cv_a"]),
                 resolution_true_half_a=stat(tr("resolution_true_half_a")),
                 resolution_true_full_a=stat(tr("resolution_true_full_a")),
                 resolution_dm_a=stat(lambda r: r["resolution_dm_a"]),
                 bias_cv_vs_true_half_a=stat(tr("bias_cv_vs_true_half_a")),
                 bias_cv_vs_true_full_a=stat(tr("bias_cv_vs_true_full_a")),
                 bias_dm_vs_true_half_a=stat(tr("bias_dm_vs_true_half_a")),
                 bias_input_vs_true_input_a=stat(tr("bias_input_vs_true_input_a")),
                 shells_cv_minus_true_half=stat(tr("shells_cv_minus_true_half")),
                 shells_dm_minus_true_half=stat(tr("shells_dm_minus_true_half")),
                 shells_input_minus_true_input=stat(tr("shells_input_minus_true_input")),
                 shell_mean_cv_minus_true_half=stat(tr("shell_mean_cv_minus_true_half")),
                 shell_mean_cv_minus_true_full=stat(tr("shell_mean_cv_minus_true_full")),
                 shell_mean_dm_minus_true_half=stat(tr("shell_mean_dm_minus_true_half")),
                 shell_mean_input_minus_true_input=stat(tr("shell_mean_input_minus_true_input")))
        if "truth_own" in rs[0]:
            to = lambda k: (lambda r: r["truth_own"][k])  # noqa: E731
            o.update(own_mask_resolution_true_half_a=stat(to("resolution_true_half_a")),
                     own_mask_bias_cv_vs_true_half_a=stat(to("bias_cv_vs_true_half_a")),
                     own_mask_bias_input_vs_true_input_a=stat(to("bias_input_vs_true_input_a")))
        if "truth_atoms" in rs[0]:
            ta = lambda k: (lambda r: r["truth_atoms"][k])  # noqa: E731
            o.update(atoms_resolution_true_half_a=stat(ta("resolution_true_half_a")),
                     atoms_resolution_true_full_a=stat(ta("resolution_true_full_a")),
                     atoms_resolution_true_input_a=stat(ta("resolution_true_input_a")),
                     atoms_bias_cv_vs_true_half_a=stat(ta("bias_cv_vs_true_half_a")),
                     atoms_shells_cv_minus_true_half=stat(ta("shells_cv_minus_true_half")),
                     atoms_shell_mean_cv_minus_true_half=stat(ta("shell_mean_cv_minus_true_half")),
                     atoms_shell_mean_cv_minus_true_full=stat(ta("shell_mean_cv_minus_true_full")),
                     atoms_shell_mean_input_minus_true_input=stat(ta("shell_mean_input_minus_true_input")),
                     atoms_rel_cv_6a_to_valid=stat(lambda r: r["truth_atoms"].get("rel_cv_6a_to_valid")),
                     atoms_rel_cv_6a_to_input_res=stat(lambda r: r["truth_atoms"].get("rel_cv_6a_to_input_res")),
                     atoms_rel_cv_input_res_to_valid=stat(lambda r: r["truth_atoms"].get("rel_cv_input_res_to_valid")))
        if "null" in rs[0]:
            for k in rs[0]["null"]:
                o["null_runs_completed"] = len(rs)
                o["null_" + k] = stat(lambda r, k=k: r["null"][k])
        for k in rs[0]:
            if k.startswith("feature_"):
                o[k] = stat(lambda r, k=k: r[k])
        if "past_8a" in rs[0]:
            for k in ("cv_mean", "true_half_mean", "true_full_mean"):
                o["past_8a_" + k] = stat(lambda r, k=k: r["past_8a"][k])
            o["past_8a_band_a"] = rs[0]["past_8a"]["band_a"]
        out[key] = o
    return out


def real_case(spec, case, dev, log):
    import denmod_eval
    p1, p2, pm, *flag = spec.split(",")
    h1, apix = read_mrc(p1)
    h2, _ = read_mrc(p2)
    mask, _ = auto_mask(h1, h2, apix)
    n = h1.shape[0]
    box_a = n * apix
    r = denmod.density_modify(h1, h2, mask, apix, dev=dev, log=log)
    before = 0.5 * (h1 + h2)
    if flag and flag[0] == "nodock":         # the model already placed in the map's frame (origin 0)
        md = load_model(pm)
    else:
        md = denmod_eval.dock(load_model(pm), before, apix, mask, log=log)
    curves = dict(input=r["fsc"]["input"], cv=r["fsc"]["cv"], dm=r["fsc"]["dm"])
    mm = {}
    for k, v in (("input", before), ("denmod", r["full"])):
        vr = modelval.validate(v, md, apix, q=False, log=QUIET)
        mm[k] = np.asarray(vr["curves"]["map_model_masked"], float)
        mm[k + "_fsc05_a"] = vr["summary"]["map_model_masked_0.5_a"]
    pred = {k: np.sqrt(2 * np.clip(v, 0, 1) / (1 + np.clip(v, 0, 1))) for k, v in curves.items()}
    res_in = r["resolution_input_a"]
    out = dict(case=case, docked=not (flag and flag[0] == "nodock"), box=n, apix=round(apix, 4), mask_fraction=_r(float(mask.mean())),
               resolution_input_a=_r(res_in, 3), resolution_cv_a=_r(r["resolution_a"], 3),
               resolution_dm_a=_r(r["resolution_dm_a"], 3),
               map_model_fsc05_input_a=_r(mm["input_fsc05_a"], 3), map_model_fsc05_denmod_a=_r(mm["denmod_fsc05_a"], 3))
    # Per shell, where the input's FSC is >= 0.05 (its predicted correlation >= 0.31; past that the ratios divide
    # noise): rel_cv = (map-model(denmod) / predicted(fsc_cv)) / (map-model(input) / predicted(input FSC)). The input's
    # ratio holds the model's own error and the mask difference (model mask vs solvent mask); 1 = fsc_cv predicts the
    # modified map's agreement with the model as well as the gold-standard FSC predicts the input's.
    # The model-calibrated half-map-equivalent FSC of the modified average: C = map-model(denmod) / (map-model(input) /
    # predicted(input)), F = C^2 / (2 - C^2).
    fin = np.nan_to_num(np.asarray(curves["input"], float), nan=-1)
    k6 = int(math.ceil(box_a / 6.0))
    low = np.nonzero(fin[k6:] < 0.05)[0]
    k_valid = k6 + int(low[0]) if len(low) else len(fin)
    rho = mm["input"] / np.maximum(pred["input"], 1e-6)
    rel_cv = (mm["denmod"] / np.maximum(pred["cv"], 1e-6)) / rho
    rel_dm = (mm["denmod"] / np.maximum(pred["dm"], 1e-6)) / rho
    f_est = half_equivalent(mm["denmod"] / np.maximum(rho, 1e-6))
    f_est[:k6] = np.nan
    f_est[k_valid:] = np.nan
    out["valid_to_a"] = _r(box_a / max(k_valid - 1, 1), 3)
    for name, (d0, d1) in (("6_to_3.5A", (6.0, 3.5)), ("3.5A_to_res", (3.5, res_in)), ("res_to_valid", (res_in, 0))):
        lo = int(math.ceil(box_a / d0))
        hi = min(k_valid, int(box_a / d1) + 1) if d1 > 0 else k_valid
        if hi <= lo:
            continue
        sl = slice(lo, hi)
        cvv = np.asarray(curves["cv"], float)
        out["band_" + name] = dict(
            band_a=[round(box_a / lo, 2), round(box_a / (hi - 1), 2)], shells=int(hi - lo),
            map_model_input=_r(np.nanmean(mm["input"][sl])), map_model_denmod=_r(np.nanmean(mm["denmod"][sl])),
            ratio_input=_r(np.nanmean(rho[sl])),
            rel_cv=_r(np.nanmean(rel_cv[sl])), rel_dm=_r(np.nanmean(rel_dm[sl])),
            fsc_cv=_r(np.nanmean(cvv[sl])), model_calibrated_half_fsc=_r(np.nanmean(f_est[sl])))
    below = np.nonzero(np.nan_to_num(f_est[k6:k_valid], nan=1) < 0.143)[0]
    out["model_calibrated_crossing_a"] = _r(box_a / max(k6 + int(below[0]) - 1, 1), 3) if len(below) else None
    out["note_model_calibrated"] = ("model-calibrated half-map FSC valid from 6 A to valid_to_a (input FSC >= 0.05); "
                                    "crossing None: it stays above 0.143 to valid_to_a")
    out["curves"] = dict(fsc_input=_curve(curves["input"]), fsc_cv=_curve(curves["cv"]), fsc_dm=_curve(curves["dm"]),
                         map_model_input=_curve(mm["input"]), map_model_denmod=_curve(mm["denmod"]),
                         model_calibrated_true_full=_curve(f_est))
    log(f"[{case}] input {res_in:.3f} A, cv {r['resolution_a']:.3f}, dm {r['resolution_dm_a']:.3f}, "
        f"model-calibrated crossing {out['model_calibrated_crossing_a']} (valid to {out['valid_to_a']}); bands {json.dumps({k: v for k, v in out.items() if k.startswith('band_')})}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[],
                    help="deposited model for a phantom, optionally path,box,apix (repeatable)")
    ap.add_argument("--box", type=int, default=160)
    ap.add_argument("--apix", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--targets", default="3.5,4.5,6.5", help="target resolutions (A) of the masked half-map FSC")
    ap.add_argument("--shared-fraction", type=float, default=0.10,
                    help="shared_noise: the common share of each half's noise power")
    ap.add_argument("--real", action="append", default=[],
                    help="half1.mrc,half2.mrc,model.cif[,nodock]: a real map checked against an independent model "
                         "(repeatable); nodock: the model is already in the map's frame")
    ap.add_argument("--only", default="", help="only these conditions (comma list: equal, mask_tight, mask_loose, null, "
                                                 "unequal, shared_noise, shared_feature, truncated_8A); default all")
    ap.add_argument("--record", required=True)
    a = ap.parse_args(argv)
    from eval_gpu import held_gpu
    with held_gpu("density-modification calibration") as dev:     # (gpu.device / gpu.set_device: any backend)
        return _main(a, dev)


def _main(a, dev):
    try:
        rev = subprocess.run(["git", "-C", os.path.join(HERE, ".."), "rev-parse", "--short=8", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
    except Exception:
        rev = ""
    t0 = time.perf_counter()
    rec = dict(arguments=public_arguments(a), revision=rev, torch=torch.__version__,
               device=gpu.name(torch.device(dev).index or 0) if gpu.is_gpu(dev) else "cpu",
               settings=dict(vars(denmod.DensityModifySettings())), phantoms=[])
    for i, p in enumerate(a.model, 1):
        rec["phantoms"].append(phantom_runs(p, f"phantom_{i:02d}", a, dev, print))
    rec["summary"] = summarise(rec["phantoms"])
    rec["real"] = [real_case(sp, f"case_{i:02d}", dev, print) for i, sp in enumerate(a.real, 1)]
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    with open(a.record, "w") as f:
        json.dump(rec, f, indent=1, allow_nan=False)
    print(json.dumps(rec["summary"], indent=1))


if __name__ == "__main__":
    main()

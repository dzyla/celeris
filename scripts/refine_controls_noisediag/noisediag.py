# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Diagnosis of the E1 pure-noise readings of the refine-controls record (descriptive, maps that exist only).

For one E1 set: every pure-noise half-map pair (Celeris rf_* arms, cryoSPARC NU / homogeneous, RELION plain / mask /
Blush) and the unrandomised rf_on_s1 pair, measured in three masks (none, a soft sphere of 1.1 x the particle radius,
the record's fixed mask), raw and against an explicit null (each map's phases randomised past the start's shell k_s,
independently, 4 draws), plus controls (white Gaussian noise, the start map itself, the start map times the run's own
mask). CPU only. Usage: python noisediag.py SET OUT.json
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

from celeris import abinitio as ab, voltools
from celeris.maputil import kgrid3, read_mrc

torch.set_num_threads(int(os.environ.get("LSB_DJOB_NUMPROC", "8")))
W = os.path.join(os.environ.get("RC_ROOT", "."), "work")
SETS = {
    "E1-sir": dict(diameter=170.0, truth="emd_45359.map", prep=os.path.join(os.environ.get("RC_PREP", "prep"), "sir")),
    "E1-cnga1": dict(diameter=190.0, truth="emd_23306.map",
                     prep=os.path.join(os.environ.get("RC_PREP", "prep"), "cnga1")),
}
NDRAW = 4
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def t(x):
    return torch.as_tensor(np.asarray(x, np.float32))


def fsc(a, b):
    return ab.fsc_maps(a, b).double().numpy()


_SH = {}


def shells(n):
    if n not in _SH:
        _SH[n] = torch.round(kgrid3(n, torch.device("cpu"))).long()
    return _SH[n]


def randomise_past(v, ks, seed):
    """v with the phases of every Fourier coefficient in shells > ks replaced by white noise's (Hermitian-consistent:
    the noise's own rfftn), amplitudes kept."""
    F = torch.fft.rfftn(v)
    g = torch.Generator().manual_seed(int(seed))
    N = torch.fft.rfftn(torch.randn(v.shape, generator=g))
    sel = shells(v.shape[0]) > ks
    F[sel] = F[sel].abs() * N[sel] / N[sel].abs().clamp_min(1e-30)
    return torch.fft.irfftn(F, s=v.shape)


def shell_power(v):
    F = torch.fft.rfftn(v)
    n = v.shape[0]
    k = shells(n)
    ns = n // 2 + 1
    sel = k < ns
    p = torch.zeros(ns, dtype=torch.float64).scatter_add_(0, k[sel], (F.abs() ** 2)[sel].double())
    c = torch.zeros(ns, dtype=torch.float64).scatter_add_(0, k[sel], torch.ones_like(k[sel], dtype=torch.float64))
    return (p / c.clamp_min(1)).numpy()


def gauss_lowpass(v, k0):
    """abinitio.lowpass's filter (half amplitude at shell k0), on a real map."""
    F = torch.fft.rfftn(v)
    k = kgrid3(v.shape[0], torch.device("cpu"))
    F *= torch.exp(-math.log(2) * (k / k0) ** 2)
    return torch.fft.irfftn(F, s=v.shape)


def crossing(c, box_a, thr):
    """(RELION's shell rule: box_a / last shell >= thr before the first below; the shell; interpolated shell)."""
    c = [float(x) if x is not None and np.isfinite(x) else np.nan for x in c]
    for k in range(1, len(c)):
        if not np.isfinite(c[k]) or c[k] < thr:
            ki = k - 1
            if np.isfinite(c[k]) and k >= 2 and np.isfinite(c[k - 1]) and c[k - 1] != c[k]:
                ki = (k - 1) + (c[k - 1] - thr) / (c[k - 1] - c[k])
            return dict(res_a=round(box_a / max(k - 1, 1), 2), shell=k - 1, interp_shell=round(ki, 2),
                        interp_a=round(box_a / max(ki, 1e-6), 2))
    return dict(res_a=round(box_a / (len(c) - 1), 2), shell=len(c) - 1, interp_shell=len(c) - 1,
                interp_a=round(box_a / (len(c) - 1), 2))


def window(c, ks):
    c = np.asarray(c, float)
    w = c[ks + 3:ks + 13]
    w = w[np.isfinite(w)]
    return dict(mean=round(float(w.mean()), 4) if len(w) else None, max=round(float(w.max()), 4) if len(w) else None,
                shells=[round(float(x), 4) if np.isfinite(x) else None for x in c[ks - 1:ks + 13]])


def corr(raw, null, ks):
    raw, null = np.asarray(raw, float), np.asarray(null, float)
    out = raw.copy()
    sel = np.arange(len(raw)) > ks
    out[sel] = (raw[sel] - null[sel]) / np.maximum(1 - null[sel], 1e-6)
    return out


def r4(c):
    return [None if not np.isfinite(x) else round(float(x), 4) for x in np.asarray(c, float)]


def masked_set(a, b, masks):
    return {name: fsc(a * m, b * m) if m is not None else fsc(a, b) for name, m in masks.items()}


def main():
    sname, out = sys.argv[1], sys.argv[2]
    cs = SETS[sname]
    wd = os.path.join(W, sname)
    S0, sap = read_mrc(os.path.join(cs["prep"], "start.mrc"))
    M, _ = read_mrc(os.path.join(wd, "fixed_mask_file.mrc"))
    n = M.shape[0]
    j_on = glob.glob(os.path.join(wd, "prj_noise/jobs/*_refine3d_rf_on_noise_s1"))[0]
    h1, apix = read_mrc(glob.glob(os.path.join(j_on, "maps/j*_half1_unfil.mrc"))[0])
    apix = float(apix)
    box_a = n * apix
    ks = int(round(box_a / 30.0))
    S0 = np.asarray(S0, np.float32)
    if S0.shape[0] != n:
        S0 = voltools.resample(S0, float(sap), apix, n)[0].cpu().numpy()
    Tv, tap = read_mrc(os.path.join(wd, cs["truth"]))
    Tv = np.asarray(Tv, np.float32)
    if Tv.shape[0] != n or abs(float(tap) - apix) > 1e-3 * apix:
        Tv = voltools.resample(Tv, float(tap), apix, n)[0].cpu().numpy()
    S0, M, Tt = t(S0), t(M), t(Tv)
    r_px = 1.1 * cs["diameter"] / 2 / apix
    SPH = ab.sphere_mask(n, r_px, 3.0, torch.device("cpu"))
    masks = dict(none=None, sphere=SPH, fixed=M)
    log(sname, "box", n, "apix", apix, "box_a", box_a, "k_s", ks, "sphere radius px", round(r_px, 1),
        "fixed-mask volume share", round(float(M.mean()), 4), "sphere share", round(float(SPH.mean()), 4))
    res = dict(set=sname, box=n, apix=apix, box_a=box_a, k_s=ks, sphere_radius_a=round(r_px * apix, 1),
               sphere_radius_px=round(r_px, 1), fixed_mask_share=round(float(M.mean()), 4),
               sphere_share=round(float(SPH.mean()), 4), code=open(os.path.expanduser(
                   os.path.join(os.environ.get("RC_CODE", "."), "COMMIT"))).read().strip(), maps={}, controls={})

    # ---- (E) the start map: power per shell, its FSC with the structure, the job's Gaussian low-pass
    ps = shell_power(S0)
    pmax = ps[1:].max()
    pT = shell_power(Tt)
    res["start"] = dict(rel_power=[float(f"{x / pmax:.3e}") for x in ps[:25]],
                        truth_rel_power=[float(f"{x / pT[1:].max():.3e}") for x in pT[:25]],
                        fsc_truth_unmasked=r4(fsc(S0, Tt)[:25]),
                        gauss_factor_30=[round(math.exp(-math.log(2) * (k / (box_a / 30.0)) ** 2), 4) for k in range(25)])
    log("start power rel shells 6-14", res["start"]["rel_power"][6:15])

    # ---- controls through the masks
    ctl = {}
    for name, m in masks.items():
        g_t, g_s, g_g = [], [], []
        for d in range(NDRAW):
            g = torch.randn((n, n, n), generator=torch.Generator().manual_seed(1000 + d))
            g2 = torch.randn((n, n, n), generator=torch.Generator().manual_seed(2000 + d))
            mm = 1.0 if m is None else m
            g_t.append(fsc(g * mm, Tt * mm))
            g_s.append(fsc(g * mm, S0 * mm))
            g_g.append(fsc(g * mm, g2 * mm))
        ctl[f"gauss_vs_truth_{name}"] = dict(mean_draws=r4(np.mean(g_t, 0)), max_draws=r4(np.max(g_t, 0)),
                                             window=window(np.max(g_t, 0), ks))
        ctl[f"gauss_vs_start_{name}"] = dict(window=window(np.max(g_s, 0), ks))
        ctl[f"gauss_vs_gauss_{name}"] = dict(window=window(np.max(g_g, 0), ks))
        mm = 1.0 if m is None else m
        ctl[f"start_vs_truth_{name}"] = dict(curve=r4(fsc(S0 * mm, Tt * mm)), window=window(fsc(S0 * mm, Tt * mm), ks))
        log("control", name, "gauss-truth max", ctl[f"gauss_vs_truth_{name}"]["window"]["max"],
            "start-truth", ctl[f"start_vs_truth_{name}"]["window"]["mean"], ctl[f"start_vs_truth_{name}"]["window"]["max"])
    res["controls"] = ctl

    # ---- the maps
    maps = []
    for lab in ("rf_on_noise_s1", "rf_off_noise_s1", "rf_rd_noise_s1", "rf_on_noise_best_s1", "rf_on_noise_norescue_s1"):
        j = glob.glob(os.path.join(wd, f"prj_noise/jobs/*_refine3d_{lab}"))[0]
        maps.append((lab, glob.glob(os.path.join(j, "maps/j*_half1_unfil.mrc"))[0],
                     glob.glob(os.path.join(j, "maps/j*_half2_unfil.mrc"))[0], glob.glob(os.path.join(j, "maps/j*_mask.mrc"))[0]))
    j = glob.glob(os.path.join(wd, "prj_orig/jobs/*_refine3d_rf_on_s1"))[0]
    maps.append(("rf_on_s1 (unrandomised)", glob.glob(os.path.join(j, "maps/j*_half1_unfil.mrc"))[0],
                 glob.glob(os.path.join(j, "maps/j*_half2_unfil.mrc"))[0], glob.glob(os.path.join(j, "maps/j*_mask.mrc"))[0]))
    for p in ("nu", "homo"):
        maps.append((f"cs_{p}_noise_s1", os.path.join(wd, f"csnoise/{p}_s1_half_A.mrc"),
                     os.path.join(wd, f"csnoise/{p}_s1_half_B.mrc"), None))
    for p in ("plain", "mask", "blush"):
        maps.append((f"relion_{p}_noise_s1", os.path.join(wd, f"relion/{p}_noise_s1/run_half1_class001_unfil.mrc"),
                     os.path.join(wd, f"relion/{p}_noise_s1/run_half2_class001_unfil.mrc"), None))
    for lab, f1, f2, fm in maps:
        a1, _ = read_mrc(f1)
        a2, _ = read_mrc(f2)
        a1, a2 = t(a1), t(a2)
        if a1.shape[0] != n:
            log("skip (box)", lab, a1.shape)
            continue
        av = 0.5 * (a1 + a2)
        r = dict(files=[f1, f2])
        # (H) half 1 vs half 2
        raw = masked_set(a1, a2, masks)
        nul = {k: [] for k in masks}
        for d in range(NDRAW):
            b1, b2 = randomise_past(a1, ks, 10 * d + 1), randomise_past(a2, ks, 10 * d + 2)
            for k, v in masked_set(b1, b2, masks).items():
                nul[k].append(v)
        hh = {}
        for k in masks:
            nm = np.mean(nul[k], 0)
            cc = corr(raw[k], nm, ks)
            hh[k] = dict(raw=r4(raw[k][:40]), null_mean=r4(nm[:40]), null_max=r4(np.max(nul[k], 0)[:40]),
                         corrected=r4(cc[:40]),
                         raw_143=crossing(raw[k], box_a, 0.143), raw_05=crossing(raw[k], box_a, 0.5),
                         corr_143=crossing(cc, box_a, 0.143), corr_05=crossing(cc, box_a, 0.5),
                         null_143=crossing(nm, box_a, 0.143))
        pk = ab.corrected_masked_fsc(a1, a2, SPH, k_r=ks, bridge=False, note=False).double().numpy()
        hh["sphere_pkg_corrected_ks"] = dict(curve=r4(pk[:40]), c143=crossing(pk, box_a, 0.143),
                                             c05=crossing(pk, box_a, 0.5))
        r["halves"] = hh
        # A2 structure curve and start curve
        st = {}
        rawT = masked_set(av, Tt, masks)
        nT = {k: [] for k in masks}
        for d in range(NDRAW):
            bv = randomise_past(av, ks, 100 + d)
            for k, v in masked_set(bv, Tt, masks).items():
                nT[k].append(v)
        for k in masks:
            nm = np.mean(nT[k], 0)
            cc = corr(rawT[k], nm, ks)
            st[k] = dict(raw=window(rawT[k], ks), null_mean=window(nm, ks), null_max=window(np.max(nT[k], 0), ks),
                         corrected=window(cc, ks))
        pkT = ab.corrected_masked_fsc(av, Tt, SPH, k_r=ks, bridge=False, note=False).double().numpy()
        st["sphere_pkg_corrected_ks"] = window(pkT, ks)
        r["structure"] = st
        sc = masked_set(av, S0, masks)
        r["start_curve"] = {k: window(v, ks) for k, v in sc.items()}
        # (M / H) the start times the run's own mask: how much of the halves' shared content past k_s it is
        if fm is not None:
            Mj, _ = read_mrc(fm)
            Mj = t(Mj)
            C = gauss_lowpass(S0 * Mj, 1.15 * 12 + 3)          # the reference's Gaussian low-pass at align 20.4 / 20.26 A
            pc = shell_power(C)
            r["masked_start"] = dict(
                rel_power=[float(f"{x / pc[1:].max():.3e}") for x in pc[:25]],
                fsc_av=window(fsc(av, C), ks), fsc_h1=window(fsc(a1, C), ks), fsc_h2=window(fsc(a2, C), ks),
                fsc_truth=window(fsc(C, Tt), ks),
                fsc_av_plain_start_mask=window(fsc(av, S0 * Mj), ks),
                job_mask_share=round(float(Mj.mean()), 4))
            mj_t = dict(job=Mj)
            r["structure"]["job_mask"] = dict(raw=window(fsc(av * Mj, Tt * Mj), ks))
            r["halves"]["job_mask_raw"] = window(fsc(a1 * Mj, a2 * Mj), ks)
            del Mj, C, mj_t
        res["maps"][lab] = r
        log(lab, "halves none/sphere/fixed raw 0.143:", hh["none"]["raw_143"]["res_a"], hh["sphere"]["raw_143"]["res_a"],
            hh["fixed"]["raw_143"]["res_a"], "corrected:", hh["sphere"]["corr_143"]["res_a"], hh["fixed"]["corr_143"]["res_a"],
            "| structure max raw none/sphere/fixed", st["none"]["raw"]["max"], st["sphere"]["raw"]["max"],
            st["fixed"]["raw"]["max"], "corr", st["sphere"]["corrected"]["max"], st["fixed"]["corrected"]["max"])
        with open(out + ".tmp", "w") as fh:
            json.dump(res, fh)
        os.replace(out + ".tmp", out)
    log("done")


if __name__ == "__main__":
    main()

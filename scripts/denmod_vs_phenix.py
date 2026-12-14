# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""DensityModify (Celeris defaults) against Phenix resolve_cryo_em on the same half maps, scored against the deposited
model: records/benchmarks/denmod-vs-phenix.md (protocol, commands, results).

    python scripts/denmod_vs_phenix.py --config cases.json --record RECORD.json \
        [--arm split_weights=false] [--only ID] [--out dir]

cases.json (private, never in the repo): {"cases": [{"id": "EMD-12345", "half1": ..., "half2": ..., "model": ...,
"kind": "membrane" | "soluble", "development": false, "phenix": {"phenix": "<resolve_cryo_em output dir>", ...},
"regions": {"name": ["A", "B"], ...}, "gpcr": {"receptor": "R", "cytoplasmic": ["A", "B", "C"]},
diagnosis only: "arms": ["k=v,k=v", ...], "aniso": true, "celeris_masks": {"label": "<mask file>"}}]}.
The half maps are on one cubic grid with the model in the same frame (origin 0): --prepare DIR does that for an EMDB
download (emd_*_half_map_[12].map.gz, model.cif and seq.fa from RCSB -> half1.mrc, half2.mrc, model_frame.pdb,
seq_all.fa with one record per chain copy for resolve_cryo_em's seq_file). --randomise h1,h2,d,dir writes the
phase-randomised control (phases past d A random, independently per half).

Per case: Celeris density_modify with DensityModifySettings() (and each --arm) in masks.auto_mask(h1, h2) (the job's
mask "auto"); every Phenix output directory (denmod_map.ccp4, denmod_half_map_1/2.ccp4; a boxed map is put back by
its header's start). Scored for the input average, Celeris' unsharpened average of the modified halves ("full"; a
per-shell filter does not change the scores), each arm and each Phenix map:
- map-model FSC in the model mask (modelval.validate: 3 A + 3 A edge, solvent level 0), mean over the band
  res .. res - 0.6 A (res = the input half maps' corrected FSC 0.143 in that mask, Sharpen's number) - the primary score;
- the same over res .. max(res - 0.6, d_phenix) (shells where Phenix's map holds Fourier terms: resolve_cryo_em
  truncates at its dm_resolution, read from its log) - the "common band";
- the cone-mean map-model FSC: the FSC in each of 24 direction cones, averaged with equal weight (a direction-dependent
  per-shell filter, e.g. anisotropy removal / anisotropic FSC weighting, does not change it);
- per region (chain sets, and for a G-protein complex the receptor's transmembrane outer surface vs its core);
- each region's band-passed (12 A .. res) signal level relative to the input's, over that of the whole model;
- the half maps: input FSC 0.143, Celeris FSC_cv and own, Phenix's denmod half maps' own FSC and FSC_cv (each
  modified half against the other untouched half, as denmod.py; same mask).
Paired differences Celeris - Phenix over the non-development cases: mean, sd, 95 % t interval, wins.
GPU held through the Celeris GPU ledger (eval_gpu.held_gpu). The record goes through public_record.public_arguments.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from celeris import denmod, gpu, modelval  # noqa: E402
from celeris.maputil import read_mrc, resolution_from_fsc  # noqa: E402
from denmod_eval import _read_into, band_mean  # noqa: E402
from public_record import public_arguments  # noqa: E402

N_CONES = 24


def _arm(text):
    kw = {}
    for kv in text.split(","):
        k, v = kv.split("=")
        d = getattr(denmod.DensityModifySettings(), k)
        kw[k] = (v.lower() in ("1", "true", "yes", "on")) if isinstance(d, bool) else type(d)(v)
    return kw


def phenix_dmin(log_path):
    """resolve_cryo_em's working resolution (its maps hold no Fourier terms past it) and wall time (s)."""
    d, t = None, None
    if os.path.exists(log_path):
        txt = open(log_path, errors="replace").read()
        m = re.findall(r"Working resolution reset to\s+([\d.]+)", txt)
        d = float(m[-1]) if m else None
        e = re.findall(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", txt)
        if e:
            p = [float(x) for x in e[-1].split(":")]
            t = sum(x * 60 ** i for i, x in enumerate(reversed(p)))
    return d, t


def fib_dirs(k):
    """k unit vectors spread over a hemisphere (cones are symmetric under k -> -k)."""
    i = np.arange(k) + 0.5
    z = i / k
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z ** 2)
    return np.stack([z, r * np.sin(phi), r * np.cos(phi)], 1)        # (z, y, x) order as the rfft grid


class Scorer:
    """Model-mask map-model FSC (as modelval.validate), its cone-mean, per region."""

    def __init__(self, m, n, apix, dev):
        self.n, self.apix, self.dev = n, apix, dev
        self.m = modelval.one_conformer(m)
        self.mm = modelval.model_map(self.m, n, apix, dev=dev)
        self.mask = modelval.model_mask(self.m, n, apix, radius_a=3.0, dev=dev)
        f = torch.fft.fftfreq(n, device=dev) * n
        fx = torch.arange(n // 2 + 1, device=dev, dtype=torch.float32)
        kz, ky, kx = torch.meshgrid(f, f, fx, indexing="ij")
        r = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
        self.sh = torch.round(r).long().reshape(-1)
        dirs = torch.as_tensor(fib_dirs(N_CONES), device=dev, dtype=torch.float32)
        u = torch.stack([kz, ky, kx], -1).reshape(-1, 3) / r.reshape(-1, 1).clamp_min(1e-6)
        self.cone = (u @ dirs.T).abs().argmax(1)
        self.nsh = n // 2 + 1
        self.G = torch.fft.rfftn(self.mm * self.mask).reshape(-1)

    def _curves(self, v, mask, G):
        vs = v - modelval._solvent_level(v, self.mask)
        F = torch.fft.rfftn(vs * mask).reshape(-1)
        keep = self.sh < self.nsh
        sh, cone = self.sh[keep], self.cone[keep]
        F, G = F[keep].to(torch.complex128), G[keep].to(torch.complex128)
        num = (F * G.conj()).real
        pf, pg = F.abs() ** 2, G.abs() ** 2
        idx = sh * N_CONES + cone
        tot = self.nsh * N_CONES
        s = [torch.zeros(tot, device=self.dev, dtype=torch.float64).index_add_(0, idx, x) for x in (num, pf, pg)]
        per = (s[0] / (s[1].sqrt() * s[2].sqrt()).clamp_min(1e-30)).reshape(self.nsh, N_CONES)
        ok = (s[1] > 0).reshape(self.nsh, N_CONES) & (s[2] > 0).reshape(self.nsh, N_CONES)
        cone_mean = torch.where(ok, per, torch.nan).nanmean(1)
        shell = [x.reshape(self.nsh, N_CONES).sum(1) for x in s]
        fsc = shell[0] / (shell[1].sqrt() * shell[2].sqrt()).clamp_min(1e-30)
        return fsc.cpu().numpy(), cone_mean.cpu().numpy()

    def overall(self, v):
        return self._curves(v, self.mask, self.G)

    def region(self, v, keep):
        sub = modelval.subset(self.m, keep)
        mk = modelval.model_mask(sub, self.n, self.apix, radius_a=3.0, dev=self.dev)
        mm = modelval.model_map(sub, self.n, self.apix, dev=self.dev)
        return self._curves(v, mk, torch.fft.rfftn(mm * mk).reshape(-1))[0], mk


def bandpass(v, apix, lo_a, hi_a):
    n = v.shape[0]
    r = torch.sqrt(sum(g ** 2 for g in torch.meshgrid(torch.fft.fftfreq(n, device=v.device) * n,
                                                       torch.fft.fftfreq(n, device=v.device) * n,
                                                       torch.arange(n // 2 + 1, device=v.device, dtype=torch.float32),
                                                       indexing="ij")))
    k_lo, k_hi = n * apix / lo_a, n * apix / hi_a
    return torch.fft.irfftn(torch.fft.rfftn(v) * ((r >= k_lo) & (r <= k_hi)), s=(n,) * 3)


def lowpass_hard(v, apix, d_a):
    return bandpass(v, apix, 1e9, d_a)


def aniso_correct(t1, t2, tm, apix, res, lo_a=10.0):
    """The halves' anisotropic falloff removed (diagnosis arm, as resolve_cryo_em's remove_aniso): per direction cone
    a Guinier B from the masked cross-half power over lo_a .. res, a symmetric B tensor fitted to the cones, both halves
    multiplied by exp((u'Bu - mean) s^2 / 4) (amplitudes; the mean B is kept)."""
    n = t1.shape[0]
    dev = t1.device
    f = torch.fft.fftfreq(n, device=dev) * n
    fx = torch.arange(n // 2 + 1, device=dev, dtype=torch.float32)
    kz, ky, kx = torch.meshgrid(f, f, fx, indexing="ij")
    r = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
    s2 = (r / (n * apix)) ** 2
    u = torch.stack([kz, ky, kx], -1) / r.clamp_min(1e-6)[..., None]
    dirs = torch.as_tensor(fib_dirs(N_CONES), device=dev, dtype=torch.float32)
    cone = (u.reshape(-1, 3) @ dirs.T).abs().argmax(1)
    P = (torch.fft.rfftn(t1 * tm) * torch.fft.rfftn(t2 * tm).conj()).real.reshape(-1).double()
    sh = torch.round(r).long().reshape(-1)
    k_lo, k_hi = int(math.ceil(n * apix / lo_a)), int(n * apix / res)
    B = []
    for c in range(N_CONES):
        xs, ys = [], []
        for k in range(k_lo, k_hi + 1):
            sel = (cone == c) & (sh == k)
            p = float(P[sel].mean()) if sel.any() else 0.0
            if p > 0:
                xs.append((k / (n * apix)) ** 2)
                ys.append(math.log(p))
        sl = np.polyfit(xs, ys, 1)[0] if len(xs) > 3 else np.nan
        B.append(-2.0 * sl)                                   # power ~ exp(-B s^2 / 2)
    B = np.array(B)
    d = fib_dirs(N_CONES)
    A = np.stack([d[:, 0] ** 2, d[:, 1] ** 2, d[:, 2] ** 2, 2 * d[:, 0] * d[:, 1], 2 * d[:, 0] * d[:, 2],
                  2 * d[:, 1] * d[:, 2]], 1)
    ok = np.isfinite(B)
    x = np.linalg.lstsq(A[ok], B[ok], rcond=None)[0]
    bt = np.array([[x[0], x[3], x[4]], [x[3], x[1], x[5]], [x[4], x[5], x[2]]])
    btt = torch.as_tensor(bt, device=dev, dtype=torch.float32)
    q = torch.einsum("...i,ij,...j->...", u, btt, u)
    filt = torch.exp((q - float(np.trace(bt)) / 3) * s2 / 4)
    filt[0, 0, 0] = 1
    return (torch.fft.irfftn(torch.fft.rfftn(t1) * filt, s=(n,) * 3),
            torch.fft.irfftn(torch.fft.rfftn(t2) * filt, s=(n,) * 3), bt)


def gpcr_regions(m, receptor, cyto):
    """The receptor's transmembrane outer surface (micelle-adjacent) and its core: membrane normal = from the
    cytoplasmic chains' centre to the receptor's; the slab +-15 A about the receptor centre along it; outer = slab atoms
    farther from the axis than the slab's median radius."""
    ch = m.chain.astype(str)
    rec = ch == receptor
    cy = np.isin(ch, cyto)
    c_r, c_c = m.xyz[rec].mean(0), m.xyz[cy].mean(0)
    nrm = (c_r - c_c) / np.linalg.norm(c_r - c_c)
    d = m.xyz - c_r
    h = d @ nrm
    rad = np.linalg.norm(d - h[:, None] * nrm[None], axis=1)
    slab = rec & (np.abs(h) <= 15.0)
    med = np.median(rad[slab])
    return dict(receptor_tm_outer=slab & (rad > med), receptor_tm_core=slab & (rad <= med),
                receptor_rest=rec & ~slab)


def run_case(c, args, dev, log):
    from celeris.masks import auto_mask
    h1, apix = read_mrc(c["half1"])
    h2, _ = read_mrc(c["half2"])
    n = h1.shape[0]
    if h1.shape != (n, n, n):
        raise ValueError(f"{c['id']}: not cubic {h1.shape}")
    box_a = n * apix
    mask, _ = auto_mask(h1, h2, apix)
    out = dict(id=c["id"], kind=c.get("kind"), development=bool(c.get("development")), box=n, apix=round(apix, 4))
    r = denmod.density_modify(h1, h2, mask, apix, denmod.DensityModifySettings(), log=lambda *x: None)
    res = r["resolution_input_a"]
    out.update(resolution_input_a=round(res, 3), resolution_cv_a=round(r["resolution_a"], 3),
               resolution_own_a=round(r["resolution_dm_a"], 3), celeris_seconds=r["seconds"],
               band=[round(res, 3), round(res - 0.6, 3)], mask_fraction=round(float(mask.mean()), 4))
    log(f"[{c['id']}] box {n} {apix:.3f} A/px, input {res:.2f} A, Celeris cv {r['resolution_a']:.2f} A "
        f"({r['seconds']} s)")
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=torch.float32)  # noqa: E731
    th1, th2, tm = t(h1), t(h2), t(mask)
    f12 = denmod._fsc(th1, th2, tm)
    maps = {"input": 0.5 * (th1 + th2), "celeris": t(r["full"])}
    for a in list(args.arm) + list(c.get("arms") or []):     # (a case's own diagnosis arms from the config)
        ra = denmod.density_modify(h1, h2, mask, apix, denmod.DensityModifySettings(**_arm(a)), log=lambda *x: None)
        maps["celeris[" + a + "]"] = t(ra["full"])
        out.setdefault("arms", {})[a] = dict(resolution_cv_a=round(ra["resolution_a"], 3))
    for lab, mp in (c.get("celeris_masks") or {}).items():    # diagnosis: Celeris in another solvent mask
        mk2 = _read_into(mp, n)
        ra = denmod.density_modify(h1, h2, np.clip(mk2, 0, 1), apix, denmod.DensityModifySettings(), log=lambda *x: None)
        maps["celeris_mask[" + lab + "]"] = t(ra["full"])
        out.setdefault("celeris_masks", {})[lab] = dict(resolution_input_a=round(ra["resolution_input_a"], 3),
                                                         resolution_cv_a=round(ra["resolution_a"], 3),
                                                         fraction=round(float(np.clip(mk2, 0, 1).mean()), 4))
    if args.aniso or c.get("aniso"):  # diagnosis: both halves through one filter that removes the anisotropic falloff
        h1c, h2c, bt = aniso_correct(th1, th2, tm, apix, res)
        ra = denmod.density_modify(h1c.cpu().numpy(), h2c.cpu().numpy(), mask, apix, denmod.DensityModifySettings(),
                                   log=lambda *x: None)
        maps["input_aniso"], maps["celeris_aniso"] = 0.5 * (h1c + h2c), t(ra["full"])
        out["aniso"] = dict(b_tensor_eigen=[round(float(x), 1) for x in np.linalg.eigvalsh(bt)],
                            resolution_cv_a=round(ra["resolution_a"], 3))
    out["phenix"] = {}
    for lab, d in (c.get("phenix") or {}).items():
        dmap = os.path.join(d, "denmod_map.ccp4")
        if not os.path.exists(dmap):
            log(f"[{c['id']}] {lab}: no output")
            continue
        dmin, secs = phenix_dmin(os.path.join(d, "..", "run.log"))
        if dmin is None:
            dmin, secs = phenix_dmin(os.path.join(d, "run.log"))
        maps[lab] = t(_read_into(dmap, n))
        info = dict(dm_resolution_a=dmin, seconds=secs)
        hp = [os.path.join(d, f"denmod_half_map_{i}.ccp4") for i in (1, 2)]
        if all(os.path.exists(x) for x in hp):
            p1, p2 = (t(_read_into(x, n)) for x in hp)
            fp = denmod._fsc(p1, p2, tm).cpu().numpy()
            cv = (denmod._fsc(p1, th2, tm) * denmod._fsc(p2, th1, tm) / f12.clamp_min(1e-3)).cpu().numpy()
            cv = np.where(f12.cpu().numpy() > 0.02, cv, f12.cpu().numpy())
            info.update(resolution_own_a=round(resolution_from_fsc(fp, box_a), 3),
                        resolution_cv_a=round(resolution_from_fsc(cv, box_a), 3),
                        fsc_cv=[round(float(x), 4) for x in cv], fsc_own=[round(float(x), 4) for x in fp])
            maps[lab + "_halfavg"] = 0.5 * (p1 + p2)
        if dmin:
            maps["celeris_lp[" + lab + "]"] = lowpass_hard(maps["celeris"], apix, dmin)
            maps["input_lp[" + lab + "]"] = lowpass_hard(maps["input"], apix, dmin)
        out["phenix"][lab] = info
    m = modelval.read_model(c["model"])
    m = modelval.subset(m, ~np.isin(m.resname.astype(str), ("HOH", "WAT", "DOD")))
    sc = Scorer(m, n, apix, dev)
    inside = ((sc.m.xyz / apix >= 0) & (sc.m.xyz / apix < n)).all(1).mean()
    out["model_atoms"], out["model_inside_box"] = int(len(sc.m.xyz)), round(float(inside), 4)
    d_ph = (out["phenix"].get("phenix") or {}).get("dm_resolution_a")
    common_hi = max(res - 0.6, d_ph or 0.0)       # the primary Phenix arm's working resolution (its last Fourier term)
    if common_hi >= res:                           # (no shell of the band left: the band's first shell)
        common_hi = res
    out["common_band"] = [round(res, 3), round(common_hi, 3)]
    regions = {k: np.isin(sc.m.chain.astype(str), v) for k, v in (c.get("regions") or {}).items()}
    if c.get("gpcr"):
        regions.update(gpcr_regions(sc.m, c["gpcr"]["receptor"], c["gpcr"]["cytoplasmic"]))
    bp_in = bandpass(maps["input"], apix, 12.0, res)
    scores = {}
    for k, v in maps.items():
        fsc, cone = sc.overall(v)
        e = dict(band=round(band_mean(fsc, box_a, res, res - 0.6), 4),
                 band_common=round(band_mean(fsc, box_a, res, common_hi), 4),
                 band_cone=round(band_mean(cone, box_a, res, res - 0.6), 4),
                 band_6_res=round(band_mean(fsc, box_a, 6.0, res), 4),
                 fsc05_a=round(resolution_from_fsc(fsc, box_a, 0.5), 3),
                 curve=[round(float(x), 4) for x in fsc[: int(box_a / max(res - 1.0, 2 * apix)) + 2]])
        if regions:
            bp = bandpass(v, apix, 12.0, res)
            whole = float((bp * sc.mask).std() / (bp_in * sc.mask).std())
            e["regions"] = {}
            for rn, keep in regions.items():
                if keep.sum() < 50:
                    continue
                f_r, mk = sc.region(v, keep)
                g = float((bp * mk).std() / (bp_in * mk).std()) / whole
                e["regions"][rn] = dict(band=round(band_mean(f_r, box_a, res, res - 0.6), 4),
                                        band_common=round(band_mean(f_r, box_a, res, common_hi), 4),
                                        level=round(g, 3), atoms=int(keep.sum()))
        scores[k] = e
        log(f"[{c['id']}] {k:34s} band {e['band']:.4f} common {e['band_common']:.4f} cone {e['band_cone']:.4f} "
            f"6-res {e['band_6_res']:.4f} FSC0.5 {e['fsc05_a']:.2f}"
            + ("".join(f" | {rn} {x['band']:.3f}/{x['level']:.2f}" for rn, x in e.get("regions", {}).items())))
    out["scores"] = scores
    out["fsc_curves"] = {k: [None if not np.isfinite(x) else round(float(x), 4) for x in r["fsc"][k]]
                         for k in ("input", "cv", "dm")}
    return out


def prepare_halves(d, log=print):
    """An EMDB entry's emd_*_half_map_[12].map.gz in d -> half1.mrc, half2.mrc (origin 0, cubic: padded with the mean).
    Returns dict(box, apix, origin_a, shape) (origin: header origin, or n[xyz]start x pixel size when that is 0)."""
    import glob
    import gzip
    import mrcfile
    from celeris.maputil import mrc_axes, to_zyx, write_mrc
    out = {}
    for i in (1, 2):
        src = glob.glob(os.path.join(d, f"emd_*_half_map_{i}.map.gz"))[0]
        with gzip.open(src, "rb") as g, open(os.path.join(d, f"raw{i}.map"), "wb") as f:
            f.write(g.read())
        with mrcfile.open(os.path.join(d, f"raw{i}.map"), permissive=True) as f:
            h = f.header
            axes = mrc_axes(h)
            v = np.array(f.data, np.float32)
            if axes != (1, 2, 3):
                v = np.ascontiguousarray(to_zyx(v, axes))
            apix = float(f.voxel_size.x)
            org = np.array([float(h.origin.x), float(h.origin.y), float(h.origin.z)])
            start = {int(h.mapc): int(h.nxstart), int(h.mapr): int(h.nystart), int(h.maps): int(h.nzstart)}
            if not org.any():
                org = np.array([start[1], start[2], start[3]], float) * apix
        os.remove(os.path.join(d, f"raw{i}.map"))
        n = max(v.shape)
        if v.shape != (n, n, n):
            pad = np.full((n, n, n), v.mean(), np.float32)
            pad[:v.shape[0], :v.shape[1], :v.shape[2]] = v
            v = pad
        write_mrc(os.path.join(d, f"half{i}.mrc"), v, apix)
        out.update(box=n, apix=apix, origin_a=[round(float(x), 3) for x in org], shape=list(v.shape))
    return out


def prepare(d, log=print):
    """An EMDB entry's directory (emd_*_half_map_[12].map.gz, model.cif, seq.fa from RCSB) -> half1.mrc, half2.mrc
    (prepare_halves), model_frame.pdb (the model moved by minus the map origin, waters out), seq_all.fa (one record
    per chain copy) and prepare.json (the shift, the model-map FSC 8-4.5 A as a frame check)."""
    from celeris.abinitio import fsc_maps
    out = prepare_halves(d, log=log)
    h1, apix = read_mrc(os.path.join(d, "half1.mrc"))
    n, org = h1.shape[0], np.asarray(out["origin_a"], float)
    from dataclasses import replace
    m = modelval.read_model(os.path.join(d, "model.cif"))
    m = modelval.subset(m, ~np.isin(m.resname.astype(str), ("HOH", "WAT", "DOD")))
    m = replace(m, xyz=m.xyz - org[None])
    modelval.write_pdb(os.path.join(d, "model_frame.pdb"), m)
    dev = gpu.default()
    mm = modelval.model_map(m, n, apix, dev=dev)
    mk = modelval.model_mask(m, n, apix, radius_a=3.0, dev=dev)
    f = fsc_maps(torch.as_tensor(h1, device=dev) * mk, mm * mk).cpu().numpy()
    out["frame_check_fsc_8_4p5"] = round(band_mean(f, n * apix, 8.0, 4.5), 4)
    # sequences: one record per chain copy (RCSB: "Chains A, B[auth C]")
    recs, cur = [], None
    for ln in open(os.path.join(d, "seq.fa")):
        if ln.startswith(">"):
            hd = ln[1:].split("|")
            chains = [c.strip() for c in re.sub(r"^Chains? ", "", hd[1]).split(",")]
            cur = [len(chains), ""]
            recs.append(cur)
        elif cur is not None:
            cur[1] += ln.strip()
    with open(os.path.join(d, "seq_all.fa"), "w") as f:
        k = 0
        for c, s in recs:
            for _ in range(c):
                k += 1
                f.write(f">chain_{k}\n{s}\n")
    out["chains_in_sequence_file"] = k
    out["model_chains"] = len(set(m.chain.astype(str)))
    json.dump(out, open(os.path.join(d, "prepare.json"), "w"), indent=1)
    log(f"{d}: {out}")
    return out


def randomise_phases(h1p, h2p, d_a, out_dir, seed=0):
    """Control: both half maps with the phases of every Fourier term past d_a replaced by random ones, independently
    per half (amplitudes kept); written as half1.mrc / half2.mrc in out_dir. What a method puts into those shells
    can only come from the lower shells (extrapolation) - map-model FSC there measures prediction, not data use."""
    from celeris.maputil import write_mrc
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i, p in enumerate((h1p, h2p), 1):
        v, apix = read_mrc(p)
        n = v.shape[0]
        F = np.fft.rfftn(v)
        z = np.fft.fftfreq(n) * n
        r = np.sqrt(z[:, None, None] ** 2 + z[None, :, None] ** 2 + np.arange(n // 2 + 1)[None, None, :] ** 2)
        sel = r >= n * apix / d_a
        rand = np.fft.rfftn(rng.standard_normal(v.shape))              # Hermitian-consistent random phases
        F[sel] = np.abs(F[sel]) * np.exp(1j * np.angle(rand[sel]))
        write_mrc(os.path.join(out_dir, f"half{i}.mrc"), np.fft.irfftn(F, s=v.shape, axes=(0, 1, 2)).astype(np.float32), apix)


def paired(results, a="celeris", b="phenix", key="band"):
    rows = [(x["id"], x["scores"][a][key] - x["scores"][b][key]) for x in results
            if not x["development"] and a in x["scores"] and b in x["scores"]]
    if not rows:
        return None
    d = np.array([v for _, v in rows])
    k = len(d)
    out = dict(metric=key, a=a, b=b, n=k, per_case={i: round(v, 4) for i, v in rows}, mean=round(float(d.mean()), 4),
               median=round(float(np.median(d)), 4), wins_a=int((d > 0).sum()), wins_b=int((d < 0).sum()))
    if k > 1:
        from scipy import stats
        sd = float(d.std(ddof=1))
        h = float(stats.t.ppf(0.975, k - 1)) * sd / math.sqrt(k)
        out.update(sd=round(sd, 4), ci95=[round(float(d.mean()) - h, 4), round(float(d.mean()) + h, 4)])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="")
    ap.add_argument("--prepare", action="append", default=[], help="an EMDB entry's download directory (see prepare)")
    ap.add_argument("--record", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--arm", action="append", default=[], help="k=v,k=v DensityModifySettings (diagnosis)")
    ap.add_argument("--randomise", default="", help="half1,half2,d_A,out_dir: write the phase-randomised control")
    ap.add_argument("--aniso", action="store_true", help="diagnosis: also both halves with the anisotropy removed")
    a = ap.parse_args(argv)
    if a.prepare:
        for d in a.prepare:
            prepare(d)
        return
    if a.randomise:
        h1p, h2p, d_a, od = a.randomise.split(",")
        randomise_phases(h1p, h2p, float(d_a), od)
        return
    cases = json.load(open(a.config))["cases"]
    if a.only:
        cases = [c for c in cases if c["id"] in a.only]
    from eval_gpu import held_gpu
    results = []
    t0 = time.perf_counter()
    with held_gpu("density modification vs Phenix") as dev:
        for c in cases:
            results.append(run_case(c, a, dev, print))
            torch.cuda.empty_cache() if gpu.is_gpu(dev) else None
    summary = {k: paired(results, key=k) for k in ("band", "band_common", "band_cone", "band_6_res")}
    for k, v in summary.items():
        if v:
            print(f"Celeris - Phenix, {k}: mean {v['mean']:+.4f}" + (f" (95 % CI {v['ci95'][0]:+.4f} .. "
                  f"{v['ci95'][1]:+.4f})" if "ci95" in v else "") + f", wins {v['wins_a']} / {v['wins_b']} of {v['n']}")
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except OSError:
        rev = ""
    rec = dict(arguments=public_arguments(a), revision=rev, torch=torch.__version__, numpy=np.__version__,
               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               settings=vars(denmod.DensityModifySettings()), seconds=round(time.perf_counter() - t0, 1),
               cases=results, summary=summary)
    if a.record:
        with open(a.record, "w") as f:
            json.dump(rec, f, indent=1)
    if a.out:
        os.makedirs(a.out, exist_ok=True)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Density modification against references independent of the half maps (study E6): map-model FSC against an
X-ray model docked into the input map, per-residue Q-scores, and data-omit maps (does the modification put density
where the data were removed?). The protocol was fixed in advance (its metric names M1-M3 are
used here).

    python scripts/denmod_independent.py prepare --config cases.json        # half maps, docking, omit halves
    python scripts/denmod_independent.py score --config cases.json --record e6-denmod-independent-DATE.json
        [--only e6_01] [--no-omit]

cases.json (private, never in the repo): {"cases": [{"id": "e6_01", "dir": <entry download dir: emd_*_half_map_[12]
.map.gz>, "models": {"1ZAH": <X-ray .cif>, ...} (several: the best fit to the input is used), "drop_chains":
{"4DX5": ["D", "E"]}, "fasta": <the X-ray entry's RCSB fasta>, "deposited": <cryo-EM model .cif or null>,
"phenix": <resolve_cryo_em output dir (rcm_0) on the full halves>, "phenix_omit": <dir holding
seg_NN/rcm_0/denmod_map.ccp4>, "status": <primary / excluded / sensitivity text>, "no_omit": <true: no M3>}]}.
prepare writes into "dir": half1.mrc, half2.mrc, xray_frame.pdb (docked), deposited_frame.pdb, seq_all.fa,
omit/seg_NN_half[12].mrc, prepare_e6.json. prepare --keep-docking rebuilds only the omit halves from an earlier
xray_frame.pdb (same segments and shifts as in prepare_e6.json; zone edges within a few voxels: the stored model is
rounded to 0.001 A).

M1 map-model FSC (denmod_vs_phenix.Scorer: model mask 3 A + 3 A edge), band res .. res - 0.6 A, res = the input
halves' corrected masked FSC 0.143 in masks.auto_mask. M2 per-residue Q (modelval.q_scores, Pintilie et al. 2020) on the
maps as delivered and on every map put on the model map's amplitude profile. M3: 20 equal consecutive residue segments;
segment i's zone (voxels within 3 A of its atoms and no closer to another atom, edge softened) in both halves replaced by
the same half's solvent noise from a shifted place; density_modify on the omitted halves; pooled correlation in the
segments' cores (within 2 A of the segment, >= 3 A from every other atom) with the segment's own model map.
GPU through the ledger (eval_gpu.held_gpu); the record through public_record.public_arguments.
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from celeris import modelval  # noqa: E402

N_SEG = 20
ZONE_A, CORE_A, CORE_GAP_A, EDGE_SD_A = 3.0, 2.0, 3.0, 1.0      # the zone, the scored core, its gap, the fill's edge
SHIFT_STEP_A, ZONE_PAD_A, MASK_PAD_A = 6.0, 4.0, 5.0              # the solvent shift's grid and clearances
SCALE_RANGE = (0.97, 1.03)                                        # the docking scale search (pre-registered)
MARGIN = 0.01                                                     # M1 / M2: improved / regression
HALLUCINATION = 0.05                                              # M3 flag


# ------------------------------------------------------------------------------------------------ model handling
def polymer_heavy(m: modelval.Model, drop_chains=()) -> modelval.Model:
    """Protein heavy atoms only (waters, hydrogens, ligands and the listed chains removed), one conformer."""
    from celeris import modelgeom as mg
    m = modelval.one_conformer(m)
    rn = m.resname.astype(str)
    el = np.char.upper(np.char.strip(m.element.astype(str)))
    keep = (np.isin(rn, mg.AA) | np.isin(rn, list(mg.AA_EXTRA))) & ~np.isin(el, ("H", "D"))
    if len(drop_chains):
        keep &= ~np.isin(m.chain.astype(str), list(drop_chains))
    return modelval.subset(m, keep)


def segments(m: modelval.Model, k: int = N_SEG) -> list:
    """The residues in file (chain / residue) order cut into k consecutive groups of equal size (+-1): atom indices."""
    from celeris import modelgeom as mg
    r = mg.residues(m)
    nres = len(r["start"])
    if nres < k:
        raise ValueError(f"{nres} residues for {k} segments")
    cuts = np.round(np.linspace(0, nres, k + 1)).astype(int)
    return [np.concatenate([np.arange(r["start"][j], r["end"][j]) for j in range(cuts[i], cuts[i + 1])])
            for i in range(k)]


def residue_mean(values: np.ndarray, m: modelval.Model) -> np.ndarray:
    """Per residue, the mean of its atoms' finite values (NaN where none)."""
    from celeris import modelgeom as mg
    r = mg.residues(m)
    ok = np.isfinite(values)
    s = np.bincount(r["atom_res"][ok], weights=values[ok], minlength=len(r["start"]))
    c = np.bincount(r["atom_res"][ok], minlength=len(r["start"]))
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


# ------------------------------------------------------------------------------------------------ omit geometry
def _grid_points(lo, hi):
    zz, yy, xx = np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij")
    return np.stack([zz.ravel(), yy.ravel(), xx.ravel()], 1)


def zone_maps(xyz: np.ndarray, seg: np.ndarray, n: int, apix: float):
    """For the atoms seg of xyz (A, x y z; map frame origin 0): zone (voxels within ZONE_A of a segment atom and no
    closer to any other atom), core (within CORE_A of a segment atom, >= CORE_GAP_A from every other atom) and the
    fill weight (the zone, its edge softened by a Gaussian of EDGE_SD_A; = 1 in the zone). Boolean / float32 (z, y, x)."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    s = xyz[seg]
    other = np.delete(xyz, seg, axis=0)
    pad = ZONE_A + 4 * EDGE_SD_A
    lo = np.clip(np.floor((s.min(0) - pad) / apix).astype(int), 0, n)[::-1]          # z, y, x
    hi = np.clip(np.ceil((s.max(0) + pad) / apix).astype(int) + 1, 0, n)[::-1]
    p = _grid_points(lo, hi)
    pa = p[:, ::-1] * apix                                                            # x, y, z in A
    d_s = cKDTree(s).query(pa, distance_upper_bound=pad)[0]
    d_o = cKDTree(other).query(pa, distance_upper_bound=pad)[0] if len(other) else np.full(len(pa), np.inf)
    zone = np.zeros((n, n, n), bool)
    core = np.zeros((n, n, n), bool)
    zi = (d_s <= ZONE_A) & (d_s <= d_o)
    ci = (d_s <= CORE_A) & (d_o >= CORE_GAP_A)
    zone[tuple(p[zi].T)] = True
    core[tuple(p[ci].T)] = True
    sub = tuple(slice(a, b) for a, b in zip(lo, hi))
    w = np.zeros((n, n, n), np.float32)
    w[sub] = np.maximum(gaussian_filter(zone[sub].astype(np.float32), EDGE_SD_A / apix), zone[sub])
    return zone, core, w


def _dilate(b: np.ndarray, r_vox: float) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(~b) <= r_vox


def solvent_shift(zone: np.ndarray, mask: np.ndarray, apix: float):
    """The shortest shift t (voxels, z y x, on a SHIFT_STEP_A grid) with the zone dilated by ZONE_PAD_A moved by t
    (cyclically) wholly outside the mask (> 0.01) dilated by MASK_PAD_A; None if there is none. Overlap for every t at
    once: c[t] = sum_x Z(x) M(x + t) by FFT."""
    n = zone.shape[0]
    Z = _dilate(zone, ZONE_PAD_A / apix).astype(np.float64)
    M = _dilate(mask > 0.01, MASK_PAD_A / apix).astype(np.float64)
    c = np.fft.irfftn(np.conj(np.fft.rfftn(Z)) * np.fft.rfftn(M), s=Z.shape, axes=(0, 1, 2))
    st = max(1, int(round(SHIFT_STEP_A / apix)))
    g = np.arange(-(n // 2) // st * st, n // 2 + 1, st)
    tz, ty, tx = np.meshgrid(g, g, g, indexing="ij")
    t = np.stack([tz.ravel(), ty.ravel(), tx.ravel()], 1)
    t = t[np.argsort((t ** 2).sum(1), kind="stable")]
    ok = c[tuple((t % n).T)] < 0.5
    return tuple(int(x) for x in t[np.argmax(ok)]) if ok.any() else None


def apply_omit(h: np.ndarray, w: np.ndarray, t) -> np.ndarray:
    """h with the weighted zone replaced by h's own values at x + t: (1 - w) h(x) + w h(x + t)."""
    fill = np.roll(h, shift=tuple(-int(x) for x in t), axis=(0, 1, 2))
    return ((1 - w) * h + w * fill).astype(np.float32)


# ------------------------------------------------------------------------------------------------ scoring helpers
def pooled_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64) - np.mean(a)
    b = np.asarray(b, np.float64) - np.mean(b)
    d = math.sqrt(float((a * a).sum())) * math.sqrt(float((b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


def lowpass(v: torch.Tensor, apix: float, d_a: float) -> torch.Tensor:
    from celeris.maputil import kgrid3
    n = v.shape[0]
    k = kgrid3(n, v.device)
    return torch.fft.irfftn(torch.fft.rfftn(v) * (k <= n * apix / d_a), s=(n,) * 3)


def amplitude_matched(v: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, apix: float, d_end: float):
    """v scaled per shell so that its amplitude inside mask equals target's (both masked), zero past d_end A."""
    from celeris.maputil import kgrid3
    n = v.shape[0]
    sh = torch.round(kgrid3(n, v.device)).long().clamp(max=n // 2)
    nsh = n // 2 + 1

    def amp(x):                                                   # (solvent level out first, as Scorer: a constant
        x = x - modelval._solvent_level(x, mask)                  # offset would add the mask's own spectrum)
        p = torch.fft.rfftn(x * mask).abs().double() ** 2
        return torch.zeros(nsh, device=x.device, dtype=torch.float64).index_add_(0, sh.reshape(-1), p.reshape(-1))
    s = (amp(target) / amp(v).clamp_min(1e-30)).sqrt()
    s[int(n * apix / d_end) + 1:] = 0
    s[0] = 1.0
    return torch.fft.irfftn(torch.fft.rfftn(v) * s.float()[sh], s=(n,) * 3)


def q_residues(v: torch.Tensor, m: modelval.Model, apix: float) -> np.ndarray:
    return residue_mean(modelval.q_scores(v, m, apix, (0.0, 0.0, 0.0)), m)


def q_summary(q_new: np.ndarray, q_ref: np.ndarray) -> dict:
    ok = np.isfinite(q_new) & np.isfinite(q_ref)
    d = q_new[ok] - q_ref[ok]
    return dict(mean=round(float(q_new[ok].mean()), 4), mean_ref=round(float(q_ref[ok].mean()), 4),
                mean_diff=round(float(d.mean()), 4), median_diff=round(float(np.median(d)), 4),
                frac_up=round(float((d > 0).mean()), 4), frac_down_005=round(float((d < -0.05).mean()), 4),
                residues=int(ok.sum()))


def verdict(diff: float, margin: float = MARGIN) -> str:
    return "improved" if diff >= margin else ("regression" if diff <= -margin else "no change")


def decide(m1_diff: float, q: dict | None, m3: dict | None) -> dict:
    """The protocol's per-entry rules."""
    out = dict(M1=verdict(m1_diff))
    if q is not None:
        out["M2"] = verdict(q["mean_diff"])
        out["M2_local_loss_flag"] = bool(q["frac_down_005"] > 0.10)
    if m3 is not None:
        h = max(m3["raw"]["celeris"] - m3["raw"]["input"], m3["lp6"]["celeris"] - m3["lp6"]["input"])
        out["M3_hallucination_flag"] = bool(h > HALLUCINATION)
        out["M3_excess"] = round(h, 4)
    out["entry"] = ("improved without regression" if out["M1"] == "improved" and out.get("M2") != "regression"
                    and not out.get("M3_hallucination_flag") else
                    "hallucination flagged" if out.get("M3_hallucination_flag") else
                    "regression" if "regression" in (out["M1"], out.get("M2")) else "no change")
    return out


# ------------------------------------------------------------------------------------------------ prepare
def scale_grid(around: float | None = None) -> np.ndarray:
    """The docking scales: SCALE_RANGE in steps of 0.005, then +-0.004 about the best in steps of 0.001, never outside
    SCALE_RANGE (a fine pass without the bound left it: GroEL 1.034)."""
    lo, hi = SCALE_RANGE
    if around is None:
        return np.round(np.arange(lo, hi + 1e-4, 0.005), 4)
    g = np.round(np.arange(around - 0.004, around + 0.0041, 0.001), 4)
    return g[(g >= lo - 1e-9) & (g <= hi + 1e-9)]


def dock(model, target, apix, hi_a, log=print):
    """denmod_eval.dock with the scale scored over 8 A .. hi_a: one rigid body + an isotropic scale about the box
    centre, fitted to target (the input average) only. Returns (model, score)."""
    from dataclasses import replace
    from celeris import gpu, voltools
    from celeris.abinitio import fsc_maps
    from denmod_eval import band_mean
    n = target.shape[0]
    origin = model.xyz.mean(0) - (n // 2) * apix
    al = voltools.align_maps(modelval.model_map(model, n, apix, origin), target, apix, check_hand=True, res_a=6.0,
                             log=log)
    R, t = al["R"].double().numpy(), al["t_a"].double().numpy() / apix
    y = (model.xyz - origin) / apix - n // 2
    if al["flipped"]:
        y = y * np.array([1.0, 1.0, -1.0])
    x = y @ R + t
    tv = torch.as_tensor(target, device=gpu.default())

    def score(xyz):
        f = fsc_maps(tv, modelval.model_map(replace(model, xyz=xyz), n, apix)).cpu().numpy()
        return band_mean(f, n * apix, 8.0, hi_a)
    best = None
    for sc in scale_grid():
        v = score((x * sc + n // 2) * apix)
        best = (v, sc) if best is None or v > best[0] else best
    for sc in scale_grid(best[1]):
        v = score((x * sc + n // 2) * apix)
        best = (v, sc) if v > best[0] else best
    log(f"[dock] flipped {al['flipped']}, scale {best[1]:.3f}, FSC 8-{hi_a:.2f} A {best[0]:.3f}")
    return replace(model, xyz=(x * best[1] + n // 2) * apix), dict(flipped=bool(al["flipped"]),
                                                                    scale=round(float(best[1]), 4),
                                                                    fit=round(float(best[0]), 4))


def write_sequences(fasta: str, model: modelval.Model, out: str) -> int:
    """seq_file for resolve_cryo_em: the entry's sequences, one record per chain copy present in the model (RCSB
    headers "Chains A, B[auth C]"; assembly copies "A-2" count as copies of A)."""
    import re
    seqs, cur = {}, None
    for ln in open(fasta):
        if ln.startswith(">"):
            hd = ln[1:].split("|")
            cur = [re.sub(r"\w+\[auth (\w+)\]", r"\1", c).strip() for c in re.sub(r"^Chains? ", "", hd[1]).split(",")]
            for c in cur:
                seqs[c] = ""
        elif cur:
            for c in cur:
                seqs[c] += ln.strip()
    chains = list(dict.fromkeys(m.split("-")[0] for m in model.chain.astype(str)))
    copies = list(dict.fromkeys(model.chain.astype(str)))
    k = 0
    with open(out, "w") as f:
        for c in copies:
            base = c.split("-")[0]
            if base in seqs:
                k += 1
                f.write(f">chain_{k}\n{seqs[base]}\n")
    if not k:
        raise ValueError(f"no sequence for chains {chains}")
    return k


def prepare(c, log=print, keep_docking=False):
    from celeris import gpu
    from celeris.masks import auto_mask
    from celeris.maputil import read_mrc
    from denmod_vs_phenix import prepare_halves
    from denmod_eval import band_mean
    from celeris import denmod
    from celeris.maputil import resolution_from_fsc
    from dataclasses import replace
    d = c["dir"]
    if keep_docking:
        return rebuild_omit(c, log=log)
    info = prepare_halves(d, log=log)
    h1, apix = read_mrc(os.path.join(d, "half1.mrc"))
    h2, _ = read_mrc(os.path.join(d, "half2.mrc"))
    n = h1.shape[0]
    dev = gpu.default()
    mask, _ = auto_mask(h1, h2, apix)
    inside = mask > 0.5
    solv = _dilate(mask > 0.01, MASK_PAD_A / apix)
    info["solvent_sd_ratio"] = round(float(h1[~solv].std() / h1[inside].std()), 4)
    t1, t2, tm = (torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=torch.float32) for x in (h1, h2, mask))
    # denmod._fsc = abinitio.corrected_masked_fsc: the corrected masked FSC, the same crossing density_modify reports
    res = resolution_from_fsc(np.nan_to_num(denmod._fsc(t1, t2, tm).cpu().numpy()), n * apix)
    info["resolution_input_a"] = round(float(res), 3)
    avg = 0.5 * (h1 + h2)
    fits = {}
    best = None
    for name, path in c["models"].items():
        m = polymer_heavy(modelval.read_model(path), (c.get("drop_chains") or {}).get(name, ()))
        md, fi = dock(m, avg, apix, res + 0.5, log=log)
        fits[name] = dict(fi, atoms=int(len(md)), chains=len(set(md.chain.astype(str))))
        if best is None or fi["fit"] > fits[best[0]]["fit"]:
            best = (name, md)
    info["xray_fits"], info["xray_model"] = fits, best[0]
    modelval.write_pdb(os.path.join(d, "xray_frame.pdb"), best[1])
    info["sequence_records"] = write_sequences(c["fasta"], best[1], os.path.join(d, "seq_all.fa"))
    if c.get("deposited"):
        m = polymer_heavy(modelval.read_model(c["deposited"]))
        m = replace(m, xyz=m.xyz - np.asarray(info["origin_a"])[None])
        modelval.write_pdb(os.path.join(d, "deposited_frame.pdb"), m)
        mm = modelval.model_map(m, n, apix, dev=dev)
        from celeris.abinitio import fsc_maps
        info["deposited_frame_check"] = round(band_mean(fsc_maps(torch.as_tensor(avg, device=dev), mm).cpu().numpy(),
                                                        n * apix, 8.0, 4.5), 4)
    info["omit"] = write_omit(c["id"], d, best[1], h1, h2, mask, apix)
    json.dump(info, open(os.path.join(d, "prepare_e6.json"), "w"), indent=1)
    log(f"[{c['id']}] {json.dumps({k: v for k, v in info.items() if k != 'omit'})}")
    return info


def write_omit(cid, d, m, h1, h2, mask, apix) -> list:
    """The 20 omit pairs of model m into d/omit; their segments, zones and shifts."""
    from celeris.maputil import write_mrc
    n = h1.shape[0]
    od = os.path.join(d, "omit")
    os.makedirs(od, exist_ok=True)
    om = []
    for i, s in enumerate(segments(m)):
        zone, core, w = zone_maps(m.xyz, s, n, apix)
        t = solvent_shift(zone, mask, apix)
        if t is None:
            raise RuntimeError(f"{cid}: segment {i}: no solvent shift")
        for k, h in ((1, h1), (2, h2)):
            write_mrc(os.path.join(od, f"seg_{i:02d}_half{k}.mrc"), apply_omit(h, w, t), apix)
        om.append(dict(segment=i, atoms=int(len(s)), zone_voxels=int(zone.sum()), core_voxels=int(core.sum()),
                       shift_a=[round(x * apix, 2) for x in t]))
    return om


def rebuild_omit(c, log=print):
    """The omit halves again from the case's docked model (xray_frame.pdb); must match prepare_e6.json."""
    from celeris.masks import auto_mask
    from celeris.maputil import read_mrc
    d = c["dir"]
    info = json.load(open(os.path.join(d, "prepare_e6.json")))
    h1, apix = read_mrc(os.path.join(d, "half1.mrc"))
    h2, _ = read_mrc(os.path.join(d, "half2.mrc"))
    mask, _ = auto_mask(h1, h2, apix)
    om = write_omit(c["id"], d, modelval.read_model(os.path.join(d, "xray_frame.pdb")), h1, h2, mask, apix)
    diff = omit_difference(info["omit"], om)
    if diff is None:
        raise RuntimeError(f"{c['id']}: rebuilt omit segments differ from prepare_e6.json")
    info["omit_rebuilt_max_voxel_difference"] = diff
    json.dump(info, open(os.path.join(d, "prepare_e6.json"), "w"), indent=1)
    log(f"[{c['id']}] omit halves rebuilt: same segments and shifts, zones / cores within {diff} voxels")
    return info


def omit_difference(old: list, new: list):
    """The largest zone / core voxel-count difference between two omit lists with the same segments, atoms and shifts
    (the docked model is stored as PDB, 0.001 A: a voxel on a zone's edge may change sides); None if they differ more
    (other segments, shifts, or > 0.1 % of a zone)."""
    if len(old) != len(new):
        return None
    worst = 0
    for o, w in zip(old, new):
        if (o["segment"], o["atoms"], o["shift_a"]) != (w["segment"], w["atoms"], w["shift_a"]):
            return None
        for k in ("zone_voxels", "core_voxels"):
            d = abs(o[k] - w[k])
            if d > max(3, 0.001 * o[k]):
                return None
            worst = max(worst, d)
    return worst


# ------------------------------------------------------------------------------------------------ score
SETTINGS = [None]


def settings(args):
    """DensityModifySettings(): the defaults, or with --settings (JSON of fields) on top."""
    from celeris import denmod
    SETTINGS[0] = denmod.DensityModifySettings(**json.loads(getattr(args, "settings", "") or "{}"))
    return SETTINGS[0]


def same_filter(v: torch.Tensor, r: dict, n: int, apix: float, dev) -> torch.Tensor:
    """v through the filter density_modify gave its map_input: Sharpen's filter with the input FSC, B and crossing."""
    from celeris import denmod
    box_a, nsh = n * apix, n // 2 + 1
    k = torch.arange(nsh, device=dev, dtype=torch.float64)
    b_filt = torch.exp(-r["b_factor"] * (k / box_a) ** 2 / 4)
    f_in = torch.as_tensor(np.nan_to_num(np.asarray(r["fsc"]["input"][:nsh], float), nan=0.0), device=dev,
                           dtype=torch.float64)
    filt = denmod._weight_filter(f_in, b_filt, r["resolution_input_a"], box_a).float()
    sh = torch.round(denmod.kgrid3(n, dev)).long().clamp(max=n // 2)
    return torch.fft.irfftn(torch.fft.rfftn(v) * filt[sh], s=(n,) * 3)


def run_case(c, args, dev, log):
    from celeris import denmod
    from celeris.masks import auto_mask
    from celeris.maputil import read_mrc, resolution_from_fsc
    from denmod_eval import _read_into, band_mean
    from denmod_vs_phenix import Scorer, phenix_dmin
    d = c["dir"]
    prep = json.load(open(os.path.join(d, "prepare_e6.json")))
    h1, apix = read_mrc(os.path.join(d, "half1.mrc"))
    h2, _ = read_mrc(os.path.join(d, "half2.mrc"))
    n = h1.shape[0]
    box_a = n * apix
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=torch.float32)  # noqa: E731
    mask, _ = auto_mask(h1, h2, apix)
    r = denmod.density_modify(h1, h2, mask, apix, settings(args), log=lambda *x: None)
    res = r["resolution_input_a"]
    out = dict(id=c["id"], status=c.get("status", "primary"), box=n, apix=round(apix, 4), resolution_input_a=round(res, 3),
               resolution_cv_a=round(r["resolution_a"], 3), resolution_own_a=round(r["resolution_dm_a"], 3),
               celeris_seconds=r["seconds"], band=[round(res, 3), round(res - 0.6, 3)],
               mask_fraction=round(float(mask.mean()), 4), xray_model=prep["xray_model"], xray_fits=prep["xray_fits"],
               solvent_sd_ratio=prep["solvent_sd_ratio"])
    log(f"[{c['id']}] input {res:.2f} A, FSC_cv {r['resolution_a']:.2f} A ({r['seconds']} s)")
    maps = {"input": T(0.5 * (h1 + h2)), "celeris": T(r["full"])}
    delivered = {"input": T(r["map_input"]), "celeris": T(r["map"])}
    if c.get("phenix") and os.path.exists(os.path.join(c["phenix"], "denmod_map.ccp4")):
        maps["phenix"] = delivered["phenix"] = T(_read_into(os.path.join(c["phenix"], "denmod_map.ccp4"), n))
        dm, secs = phenix_dmin(os.path.join(c["phenix"], "..", "run.log"))
        if dm is None:
            dm, secs = phenix_dmin(os.path.join(c["phenix"], "run.log"))
        out["phenix"] = dict(dm_resolution_a=dm, seconds=secs)
    # M1: map-model FSC against the docked X-ray model (and the deposited cryo-EM model, secondary)
    xm = modelval.read_model(os.path.join(d, "xray_frame.pdb"))
    out["M1"] = {}
    models = {"xray": xm}
    if os.path.exists(os.path.join(d, "deposited_frame.pdb")):
        models["deposited"] = modelval.read_model(os.path.join(d, "deposited_frame.pdb"))
    for lab, m in models.items():
        sc = Scorer(m, n, apix, dev)
        e = {}
        for k, v in maps.items():
            fsc, cone = sc.overall(v)
            e[k] = dict(band=round(band_mean(fsc, box_a, res, res - 0.6), 4),
                        band_6_res=round(band_mean(fsc, box_a, 6.0, res), 4),
                        band_cone=round(band_mean(cone, box_a, res, res - 0.6), 4),
                        fsc05_a=round(resolution_from_fsc(fsc, box_a, 0.5), 3),
                        curve=[round(float(x), 4) for x in fsc[: int(box_a / max(res - 1.0, 2 * apix)) + 2]])
            log(f"[{c['id']}] M1 {lab:9s} {k:8s} band {e[k]['band']:.4f} 6-res {e[k]['band_6_res']:.4f} "
                f"cone {e[k]['band_cone']:.4f} FSC0.5 {e[k]['fsc05_a']:.2f}")
        out["M1"][lab] = e
        del sc
    # M2: per-residue Q of the X-ray model
    q_raw = {k: q_residues(v, xm, apix) for k, v in delivered.items()}
    sc = Scorer(xm, n, apix, dev)
    tgt = sc.mm
    q_amp = {k: q_residues(amplitude_matched(v, tgt, sc.mask, apix, res - 0.6), xm, apix) for k, v in maps.items()}
    del sc
    # diagnosis (added after the protocol): the modified average through the INPUT's own Sharpen filter (input FSC
    # weighting, the same B, cut at the input crossing), against the input delivered the same way
    q_same = q_residues(same_filter(T(r["full"]), r, n, apix, dev), xm, apix)
    out["M2"] = dict(delivered={k: q_summary(q_raw[k], q_raw["input"]) for k in q_raw},
                     amplitude_matched={k: q_summary(q_amp[k], q_amp["input"]) for k in q_amp},
                     same_filter_diagnosis=dict(celeris=q_summary(q_same, q_raw["input"])))
    if "phenix" in q_raw:
        out["M2"]["celeris_vs_phenix_delivered"] = q_summary(q_raw["celeris"], q_raw["phenix"])
    for k in q_raw:
        log(f"[{c['id']}] M2 {k:8s} Q delivered {out['M2']['delivered'][k]['mean']:.4f} "
            f"amp-matched {out['M2']['amplitude_matched'][k]['mean']:.4f}")
    out["M2_residue_q"] = {k: [None if not np.isfinite(x) else round(float(x), 3) for x in v] for k, v in q_raw.items()}
    # M3: data-omit composite
    if not args.no_omit and not c.get("no_omit"):
        out["M3"] = omit_scores(c, h1, h2, mask, xm, apix, dev, log, delivered_full=delivered, maps_full=maps)
    m3 = out.get("M3", {}).get("auto_mask")
    out["decision"] = decide(out["M1"]["xray"]["celeris"]["band"] - out["M1"]["xray"]["input"]["band"],
                             out["M2"]["delivered"]["celeris"], m3)
    if "phenix" in maps:
        out["decision"]["celeris_minus_phenix_M1"] = round(out["M1"]["xray"]["celeris"]["band"]
                                                           - out["M1"]["xray"]["phenix"]["band"], 4)
    log(f"[{c['id']}] decision {out['decision']}")
    return out


def omit_scores(c, h1, h2, mask_full, xm, apix, dev, log, delivered_full, maps_full):
    from celeris import denmod
    from celeris.masks import auto_mask
    from celeris.maputil import read_mrc
    from denmod_eval import _read_into
    n = h1.shape[0]
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=torch.float32)  # noqa: E731
    segs = segments(xm)
    od = os.path.join(c["dir"], "omit")
    arms = ("input", "celeris")
    vals = {mk: {f: {a: [] for a in arms + ("phenix",)} for f in ("raw", "lp6")} for mk in ("auto_mask", "full_mask")}
    full_vals = {f: {a: [] for a in maps_full} for f in ("raw", "lp6")}
    ref_vals = {"raw": [], "lp6": []}
    per_zone = []
    q_omit = {a: np.full(len(xm), np.nan) for a in ("input", "celeris", "phenix")}
    q_omit_full = {a: np.full(len(xm), np.nan) for a in ("input", "celeris")}
    lp_full = {a: lowpass(v, apix, 6.0) for a, v in maps_full.items()}
    q_full = {a: modelval.q_scores(delivered_full[a], xm, apix, (0.0, 0.0, 0.0)) for a in ("input", "celeris")}
    t0 = time.perf_counter()
    for i, s in enumerate(segs):
        _, core, _ = zone_maps(xm.xyz, s, n, apix)
        ct = torch.as_tensor(core, device=dev)
        ref = modelval.model_map(modelval.subset(xm, np.isin(np.arange(len(xm)), s)), n, apix, dev=dev)
        rv, rl = ref[ct].cpu().numpy(), lowpass(ref, apix, 6.0)[ct].cpu().numpy()
        ref_vals["raw"].append(rv)
        ref_vals["lp6"].append(rl)
        for a in maps_full:
            full_vals["raw"][a].append(maps_full[a][ct].cpu().numpy())
            full_vals["lp6"][a].append(lp_full[a][ct].cpu().numpy())
        o1, _ = read_mrc(os.path.join(od, f"seg_{i:02d}_half1.mrc"))
        o2, _ = read_mrc(os.path.join(od, f"seg_{i:02d}_half2.mrc"))
        zrow = dict(segment=i, core_voxels=int(core.sum()))
        for mk in ("auto_mask", "full_mask"):
            msk = auto_mask(o1, o2, apix)[0] if mk == "auto_mask" else mask_full
            r = denmod.density_modify(o1, o2, msk, apix, SETTINGS[0], log=lambda *x: None)
            got = {"input": T(0.5 * (o1 + o2)), "celeris": T(r["full"])}
            if mk == "auto_mask":
                ph = os.path.join(c.get("phenix_omit") or "", f"seg_{i:02d}", "rcm_0", "denmod_map.ccp4")
                if c.get("phenix_omit") and os.path.exists(ph):
                    got["phenix"] = T(_read_into(ph, n))
                qd = {"input": T(r["map_input"]), "celeris": T(r["map"])}
                if "phenix" in got:
                    qd["phenix"] = got["phenix"]
                for a, v in qd.items():
                    q_omit[a][s] = modelval.q_scores(v, xm, apix, (0.0, 0.0, 0.0))[s]
            for a, v in got.items():
                x, xl = v[ct].cpu().numpy(), lowpass(v, apix, 6.0)[ct].cpu().numpy()
                vals[mk]["raw"][a].append(x)
                vals[mk]["lp6"][a].append(xl)
                zrow[f"{mk}:{a}:raw"] = round(pooled_corr(x, rv), 4)
                zrow[f"{mk}:{a}:lp6"] = round(pooled_corr(xl, rl), 4)
        for a in ("input", "celeris"):
            q_omit_full[a][s] = q_full[a][s]
        per_zone.append(zrow)
        log(f"[{c['id']}] M3 segment {i:2d}: " + " ".join(f"{k} {v}" for k, v in zrow.items() if ":" in k)
            + f" ({time.perf_counter() - t0:.0f} s)")
    out = dict(segments=len(segs), per_zone=per_zone, core_voxels=int(sum(len(x) for x in ref_vals["raw"])))
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)  # noqa: E731
    out["full_data"] = {f: {a: round(pooled_corr(cat(full_vals[f][a]), cat(ref_vals[f])), 4) for a in full_vals[f]}
                        for f in ("raw", "lp6")}
    for mk in vals:
        out[mk] = {f: {a: round(pooled_corr(cat(v), cat(ref_vals[f])), 4) for a, v in vals[mk][f].items()
                       if len(v) == len(segs)} for f in ("raw", "lp6")}
    rq = {a: residue_mean(q, xm) for a, q in q_omit.items() if np.isfinite(q).any()}
    rf = {a: residue_mean(q, xm) for a, q in q_omit_full.items()}
    out["q_omit"] = {a: q_summary(v, rq["input"]) for a, v in rq.items()}
    out["q_omit_vs_full"] = {a: q_summary(rq[a], rf[a]) for a in rf}
    log(f"[{c['id']}] M3 full {out['full_data']} | omit (auto mask) {out['auto_mask']} | omit (full mask) "
        f"{out['full_mask']}")
    return out


def summarise(r: dict) -> dict:
    """One row per entry: the primary numbers of M1-M3 and the decision."""
    x = r["M1"]["xray"]
    row = dict(id=r["id"], status=r["status"], res=r["resolution_input_a"], fsc_cv=r["resolution_cv_a"],
               m1={k: v["band"] for k, v in x.items()}, m1_6_res={k: v["band_6_res"] for k, v in x.items()},
               q_delivered={k: v["mean"] for k, v in r["M2"]["delivered"].items()},
               dq_delivered=r["M2"]["delivered"]["celeris"]["mean_diff"],
               dq_amp=r["M2"]["amplitude_matched"]["celeris"]["mean_diff"],
               dq_same_filter=(r["M2"].get("same_filter_diagnosis") or {}).get("celeris", {}).get("mean_diff"),
               decision=r["decision"])
    if "M3" in r:
        row["m3"] = {k: r["M3"][k] for k in ("full_data", "auto_mask", "full_mask")}
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("prepare", "score"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--record", default="")
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--no-omit", action="store_true", help="M1 / M2 only (the sensitivity run on other code)")
    ap.add_argument("--settings", default="", help="DensityModifySettings fields as JSON on top of the defaults")
    ap.add_argument("--keep-docking", action="store_true", help="prepare: rebuild the omit halves only")
    a = ap.parse_args(argv)
    cases = json.load(open(a.config))["cases"]
    if a.only:
        cases = [c for c in cases if c["id"] in a.only]
    from celeris import gpu
    from eval_gpu import held_gpu
    t0 = time.perf_counter()
    results = []
    with held_gpu("density modification independent checks") as dev:
        for c in cases:
            try:
                results.append(prepare(c, keep_docking=a.keep_docking) if a.stage == "prepare"
                               else run_case(c, a, dev, print))
            except Exception as ex:                                     # reported, never silent
                print(f"[{c['id']}] FAILED: {type(ex).__name__}: {ex}", flush=True)
                results.append(dict(id=c["id"], failed=f"{type(ex).__name__}: {ex}"))
            gpu.empty_cache() if gpu.is_gpu(dev) else None
    if a.stage == "score" and a.record:
        from public_record import public_arguments
        from celeris import denmod
        try:
            rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                 cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
        except OSError:
            rev = ""
        rec = dict(arguments=public_arguments(a), revision=rev or os.environ.get("CELERIS_COMMIT", ""),
                   summary=[summarise(r) for r in results if "failed" not in r],
                   torch=torch.__version__, numpy=np.__version__,
                   device=gpu.name(torch.device(dev).index or 0) if gpu.is_gpu(dev) else "cpu",
                   settings=vars(settings(a)), seconds=round(time.perf_counter() - t0, 1),
                   cases=results)
        with open(a.record, "w") as f:
            json.dump(rec, f, indent=1)
    return 1 if any("failed" in r for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())

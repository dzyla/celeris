# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The phantoms behind the simulated numbers of docs/wiki/fsc.md: a focus mask cut through connected density (the
dips of the corrected FSC past the randomisation shell, the mask edge's effect on them, the comparison with
relion_postprocess) and the simulated rows of the mask-edge check's calibration table. Every map is built from fixed
seeds and computed on the CPU with the functions the page describes.

    python scripts/fsc_wiki_phantoms.py OUT.json [--part focus|edge|all] [--mrc DIR] [--relion] [--threads 8]

--part focus   the focus-mask phantom: curves past k_r with and without fill_recovering, the second correction's
               shells, four noise seeds, the mask binarised at 0.5 with outward cosine edges of 2 / 4 / 8 / 12 / 16 px.
--part edge    the mask-edge check (fscset.mask_edge_check) on half maps with and without a shared imprint at the
               mask's edge (box 80), and on an ordered particle with a flexible surface in automatic masks and with a
               focus mask on a disordered belt (box 360; about 5 GB of memory on the CPU).
--mrc DIR      also write the focus phantom's half maps and mask (seed 0) there as MRC files.
--relion       run relion_postprocess (on PATH) on those files with --random_seed 1 .. 4 and compare its corrected
               curve with the phase-randomisation-only curve (fscset.relion_curve); needs --mrc.

The page's numbers: records/data/fsc-wiki-phantoms.json (--part all --relion, relion_postprocess 5.1.0; about 4 min
on 12 CPU threads).

The focus phantom (box 256 at 1.32 A/px): a body of 6,944 Gaussian atoms (sigma 1.2 A) placed at random about its
centre (standard deviation 20 A per axis) under a B-factor of 60 A^2, and a domain of 2,314 atoms (11.6 A per axis)
whose centre lies 51 A from the body's, low-passed to 12 A (a flexible domain averaged to low resolution); the domain
touches the body, so density connects them. Each half map adds its own white Gaussian noise of 3 x the map's standard
deviation. The focus mask: the body alone low-passed to 8 A, thresholded at 5 % of its maximum, the largest connected
part, 3 A of ones and a 2 A cosine edge: it cuts the connected density between body and domain. Variants: the noise
scaled in space by 1 + 2 e (e: the map low-passed to 15 A over its maximum; rms 1), three times stronger at the
particle than in the solvent; the mask made from body and domain together. Truth: the half-map FSC implied by the
correlation C of the masked average with the masked map, F = C^2 / (2 - C^2). Dip depth: the largest rise
fill_recovering makes (the value the curve recovers to minus its lowest shell), span: the shells it raises.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celeris import abinitio as ab, fscset  # noqa: E402
from celeris.maputil import (bridge_rule_scope, fsc_crossing, kgrid3, resolution_from_fsc,  # noqa: E402
                             write_mrc)

EDGES_PX = (2, 4, 8, 12, 16)
NOISE_SEEDS = (0, 1, 2, 3)

# fill_recovering's calls (shells raised, values before and after), recorded as scripts/fsc_dip_eval.py does
CALLS: list = []
_fill = ab.fill_recovering


def _recorded(f, cap, start, end, stop=None):
    o, filled = _fill(f, cap, start, end, stop)
    if filled:
        CALLS.append(dict(start=int(start), filled=filled, before=[round(float(f[i]), 4) for i in filled],
                          after=[round(float(o[i]), 4) for i in filled]))
    return o, filled


ab.fill_recovering = _recorded


def _filt(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.fft.irfftn(torch.fft.rfftn(v) * w, s=v.shape)


def _s(n: int, apix: float) -> torch.Tensor:
    """Spatial frequency (1/A) of each coefficient of an n^3 rfftn grid."""
    return kgrid3(n, "cpu") / (n * apix)


def atoms(n: int, apix: float, rng, count: int, centre, spread) -> torch.Tensor:
    """count unit points at normal positions (A) about centre, binned to the n^3 grid (Gaussian atoms after _filt)."""
    v = np.zeros((n,) * 3, np.float32)
    c = rng.normal(0, 1, (count, 3)) * np.asarray(spread, float) + np.asarray(centre, float)
    ij = np.round(c / apix + n // 2).astype(int)
    ij = ij[((ij >= 0) & (ij < n)).all(1)]
    np.add.at(v, (ij[:, 0], ij[:, 1], ij[:, 2]), 1.0)
    return torch.as_tensor(v)


def gauss_atom(s: torch.Tensor, sigma_a: float = 1.2) -> torch.Tensor:
    return torch.exp(-2 * (np.pi * sigma_a) ** 2 * s ** 2)


def soft_from_binary(binary: np.ndarray, apix: float, ones_a: float, edge_a: float) -> torch.Tensor:
    """1 within ones_a of the binary region, a raised-cosine fall to 0 over edge_a beyond it (distances in A)."""
    from scipy import ndimage
    d = ndimage.distance_transform_edt(~binary) * apix
    m = np.where(d <= ones_a, 1.0, np.where(d <= ones_a + edge_a, 0.5 * (1 + np.cos(np.pi * (d - ones_a) / edge_a)),
                                            0.0))
    return torch.as_tensor(m, dtype=torch.float32)


def largest(binary: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    lab, nl = ndimage.label(binary)
    if nl <= 1:
        return binary
    return lab == 1 + int(np.argmax(ndimage.sum(binary, lab, range(1, nl + 1))))


def implied(c: torch.Tensor) -> np.ndarray:
    """The half-map FSC a full map's correlation with the truth implies: F = C^2 / (2 - C^2)."""
    c = np.clip(c.numpy().astype(np.float64), -0.999, 0.999)
    f = c ** 2 / (2 - c ** 2) * np.sign(c)
    f[0] = 1.0
    return f


# ---------------------------------------------------------------- the focus mask through connected density

FOCUS = dict(n=256, apix=1.32, body_atoms=6944, body_sd=20.0, body_b=60.0, domain_atoms=2314, domain_sd=11.6,
             domain_offset=51.0, domain_lowpass=12.0, noise=3.0, noise_conc=0.0, mask_lowpass=8.0, mask_thr=0.05,
             mask_ones=3.0, mask_edge=2.0, mask_of="body")
VARIANTS = {"noise 3x at the particle": dict(noise_conc=2.0), "mask on body and domain": dict(mask_of="all")}
RELION_SEEDS = (1, 2, 3, 4)


def focus_phantom(noise_seed: int = 0, p: dict = FOCUS):
    """(truth, half 1, half 2, focus mask, numbers): module docstring."""
    n, apix = p["n"], p["apix"]
    s = _s(n, apix)
    rng = np.random.default_rng(0)
    zb = -0.27 * p["domain_offset"]                         # body and domain centres p["domain_offset"] apart
    body = _filt(atoms(n, apix, rng, p["body_atoms"], (0, 0, zb), (p["body_sd"],) * 3),
                 gauss_atom(s) * torch.exp(-p["body_b"] * s ** 2 / 4))
    dom = _filt(atoms(n, apix, rng, p["domain_atoms"], (0, 0, zb + p["domain_offset"]), (p["domain_sd"],) * 3),
                gauss_atom(s) * (s <= 1 / p["domain_lowpass"]).float())
    sc = float((body + dom).std())
    body, dom = body / sc, dom / sc
    t = body + dom
    env = _filt(t, (s <= 1 / 15.0).float()).clamp_min(0)
    w = 1 + p["noise_conc"] * env / env.max()
    w = w / float(torch.sqrt((w ** 2).mean()))
    g = torch.Generator().manual_seed(100 + noise_seed)
    sd = p["noise"] * float(t.std())
    h1 = t + sd * w * torch.randn(t.shape, generator=g)
    h2 = t + sd * w * torch.randn(t.shape, generator=g)
    low_b = _filt(body if p["mask_of"] == "body" else t, (s <= 1 / p["mask_lowpass"]).float()).numpy()
    m = soft_from_binary(largest(low_b > p["mask_thr"] * low_b.max()), apix, p["mask_ones"], p["mask_edge"])
    low_t = np.clip(_filt(t, (s <= 1 / p["mask_lowpass"]).float()).numpy(), 0, None)
    nums = dict(mask_share=round(float(m.mean()), 4),
                density_outside=round(float((low_t * (1 - m.numpy())).sum() / low_t.sum()), 4),
                noise_centre_over_solvent=round(float(w.max() / w.min()), 2))
    return t, h1, h2, m, nums


def outward_edge(m0: torch.Tensor, w_px: float) -> torch.Tensor:
    """The mask binarised at 0.5, then a raised-cosine edge of w_px voxels outward."""
    from scipy import ndimage
    b = m0.numpy() > 0.5
    d = ndimage.distance_transform_edt(~b)
    return torch.as_tensor(np.where(b, 1.0, np.where(d <= w_px, 0.5 * (1 + np.cos(np.pi * d / w_px)), 0.0)),
                           dtype=torch.float32)


def focus_curves(h1, h2, m, box_a: float, t=None) -> dict:
    """The headline curve as computed (fill off, the default), with fill_recovering, and the phase-randomisation-only
    curve; per shell from k_r to k_r + 10 and at the second correction's k_l .. k_l + 3."""
    with bridge_rule_scope(2, leak=2, relion=1):
        info: dict = {}
        f, f_m, f_r, f_un, k_r = ab.corrected_masked_fsc(h1, h2, m, parts=True, info=info, fill=False, note=False)
        CALLS.clear()
        info_f: dict = {}
        ff = ab.corrected_masked_fsc(h1, h2, m, info=info_f, fill=True, note=False)
        calls = [dict(c) for c in CALLS]
        rel = fscset.relion_curve(h1, h2, m, info)
    v = {k: x.numpy().astype(float) for k, x in dict(f=f, fill=ff, m=f_m, r=f_r, un=f_un).items()}
    rel = None if rel is None else rel.numpy().astype(float)
    k_l = info.get("leak_k")
    first = [c for c in calls if c["start"] == k_r + 1]
    second = [c for c in calls if k_l is not None and c["start"] == k_l]
    out = dict(k_r=int(k_r), k_r_a=round(box_a / k_r, 2), k_l=k_l, k_l_a=None if k_l is None else round(box_a / k_l, 2),
               source=info.get("source", "masked"), first_fill=first[0] if first else None,
               second_fill=second[0] if second else None,
               resolution_a=resolution_from_fsc(v["f"], box_a), resolution_fill_a=resolution_from_fsc(v["fill"], box_a),
               interp_a=round(box_a / fsc_crossing(v["f"]), 3), interp_fill_a=round(box_a / fsc_crossing(v["fill"]), 3),
               unmasked_a=resolution_from_fsc(v["un"], box_a))
    if rel is not None:
        out.update(relion_a=resolution_from_fsc(rel, box_a), relion_interp_a=round(box_a / fsc_crossing(rel), 3),
                   relion_curve=[round(float(x), 4) for x in rel])
    rows = []
    shells = list(range(max(1, k_r - 1), min(k_r + 11, len(v["f"]))))
    if k_l is not None:
        shells += [k for k in range(k_l - 1, min(k_l + 4, len(v["f"]))) if k not in shells]
    tr = None
    if t is not None:
        tr = implied(ab.fsc_maps(0.5 * (h1 + h2) * m, t * m))
        out["truth_interp_a"] = round(box_a / fsc_crossing(tr), 3)
    for k in shells:
        r = dict(shell=k, res_a=round(box_a / k, 2), unmasked=round(v["un"][k], 4), masked=round(v["m"][k], 4),
                 randomised=round(v["r"][k], 4), corrected=round(v["f"][k], 4), filled=round(v["fill"][k], 4))
        if rel is not None:
            r["relion_curve"] = round(float(rel[k]), 4)
        if tr is not None:
            r["truth"] = round(float(tr[k]), 4)
        rows.append(r)
    out["shells"] = rows
    return out


def dip_numbers(c: dict) -> dict:
    """Depth (largest rise the fill made) and span (shells raised) of the first and the second correction's dip."""
    out = {}
    for key in ("first_fill", "second_fill"):
        d = c.get(key)
        out[key.split("_")[0]] = None if not d else dict(
            shells=d["filled"], span=len(d["filled"]),
            depth=round(max(a - b for a, b in zip(d["after"], d["before"])), 4), before=d["before"], after=d["after"])
    return out


def part_focus(res: dict, mrc_dir: str | None, relion: bool) -> None:
    p = FOCUS
    box_a = p["n"] * p["apix"]
    t, h1, h2, m, nums = focus_phantom(0)
    c = focus_curves(h1, h2, m, box_a, t)
    c.update(nums, dips=dip_numbers(c))
    res["focus"] = dict(params=p, seed0=c)
    print("focus: mask %.1f %% of the box, %.1f %% of the 8 A low-passed density outside it; k_r %d (%.1f A); "
          "resolution %.2f A (interp %.2f), with fill %.2f (interp %.2f); dips %s" % (
              100 * nums["mask_share"], 100 * nums["density_outside"], c["k_r"], c["k_r_a"], c["resolution_a"],
              c["interp_a"], c["resolution_fill_a"], c["interp_fill_a"], json.dumps(c["dips"])), flush=True)
    seeds = []
    for sd in NOISE_SEEDS:
        _, a1, a2, _, _ = focus_phantom(sd)
        cs = focus_curves(a1, a2, m, box_a)
        seeds.append(dict(seed=sd, k_r=cs["k_r"], resolution_a=cs["resolution_a"], resolution_fill_a=cs["resolution_fill_a"],
                          interp_a=cs["interp_a"], dips=dip_numbers(cs)))
    res["focus"]["noise_seeds"] = seeds
    print("focus, noise seeds:", json.dumps(seeds), flush=True)
    edges = []
    for w in EDGES_PX:
        me = outward_edge(m, w)
        ce = focus_curves(h1, h2, me, box_a)
        edges.append(dict(edge_px=w, edge_a=w * p["apix"], mask_share=round(float(me.mean()), 4),
                          resolution_a=ce["resolution_a"], interp_a=ce["interp_a"], k_r=ce["k_r"], dips=dip_numbers(ce)))
        print("focus, outward edge %d px: %s" % (w, json.dumps(edges[-1])), flush=True)
    res["focus"]["edges"] = edges
    var = {}
    for name, ch in VARIANTS.items():
        tv, v1, v2, mv, nv = focus_phantom(0, dict(p, **ch))
        cv = focus_curves(v1, v2, mv, box_a, tv)
        var[name] = dict(change=ch, **nv, resolution_a=cv["resolution_a"], interp_a=cv["interp_a"],
                         truth_interp_a=cv["truth_interp_a"], k_r=cv["k_r"], dips=dip_numbers(cv),
                         shells=[r for r in cv["shells"] if cv["k_r"] <= r["shell"] <= cv["k_r"] + 8])
        print("focus, %s: %s" % (name, json.dumps({k: x for k, x in var[name].items() if k != "shells"})), flush=True)
    res["focus"]["variants"] = var
    if mrc_dir:
        os.makedirs(mrc_dir, exist_ok=True)
        for name, v in (("half1", h1), ("half2", h2), ("mask", m)):
            write_mrc(os.path.join(mrc_dir, f"focus_{name}.mrc"), v.numpy(), p["apix"])
    if relion:
        res["focus"]["relion_postprocess"] = run_relion(mrc_dir, p["apix"], c)


def read_star_fsc(path: str) -> tuple:
    """(corrected FSC per shell, final resolution) from relion_postprocess's postprocess.star."""
    lines = open(path).read().splitlines()
    final = None
    for ln in lines:
        if ln.startswith("_rlnFinalResolution"):
            final = float(ln.split()[1])
    i = lines.index("data_fsc")
    cols, rows = [], []
    for ln in lines[i + 1:]:
        s = ln.strip()
        if s.startswith("_rln"):
            cols.append(s.split()[0])
        elif cols and s and not s.startswith(("loop_", "data_", "#")):
            rows.append(s.split())
        elif cols and rows and (not s or s.startswith("data_")):
            break
    j = cols.index("_rlnFourierShellCorrelationCorrected")
    return np.array([float(r[j]) for r in rows]), final


def run_relion(mrc_dir: str | None, apix: float, ours: dict) -> dict:
    exe = shutil.which("relion_postprocess")
    if not exe or not mrc_dir:
        return dict(error="relion_postprocess not on PATH or no --mrc directory")
    ver = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.splitlines()[:1]
    curve = np.array(ours["relion_curve"])
    k_r = ours["k_r"]
    runs = []
    for seed in RELION_SEEDS:
        o = os.path.join(mrc_dir, f"pp_seed{seed}")
        os.makedirs(o, exist_ok=True)
        subprocess.run([exe, "--i", os.path.join(mrc_dir, "focus_half1.mrc"),
                        "--i2", os.path.join(mrc_dir, "focus_half2.mrc"), "--mask", os.path.join(mrc_dir, "focus_mask.mrc"),
                        "--angpix", str(apix), "--random_seed", str(seed), "--o", os.path.join(o, "postprocess")],
                       check=True, capture_output=True, text=True)
        f, final = read_star_fsc(os.path.join(o, "postprocess.star"))
        k = min(len(f), len(curve))
        d = np.abs(f[1:k] - curve[1:k])
        runs.append(dict(seed=seed, final_resolution_a=final, largest_shell_difference=round(float(d.max()), 4),
                         at_shell=int(np.argmax(d)) + 1,
                         dip=[round(float(x), 4) for x in f[k_r: k_r + 8]]))
        print("relion_postprocess seed %d: %s" % (seed, json.dumps(runs[-1])), flush=True)
    return dict(version=ver[0] if ver else None, phase_randomisation_only_dip=[round(float(x), 4) for x in curve[k_r: k_r + 8]],
                phase_randomisation_only_a=ours.get("relion_a"), runs=runs)


# ---------------------------------------------------------------- the mask-edge check

def radius_grid(n: int, apix: float) -> torch.Tensor:
    g = (torch.arange(n, dtype=torch.float32) - n // 2) * apix
    return torch.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)


def soft_sphere(n: int, apix: float, r_half: float, edge: float = 6.0) -> torch.Tensor:
    x = ((radius_grid(n, apix) - (r_half - edge / 2)) / edge).clamp(0, 1)
    return 0.5 * (1 + torch.cos(np.pi * x))


def ball_atoms(n, apix, rng, count, rmax, rmin=0.0):
    """count unit points uniform in the shell rmin <= r <= rmax (A) about the centre."""
    pts = []
    while sum(len(x) for x in pts) < count:
        c = rng.uniform(-rmax, rmax, (4 * count, 3))
        r = np.linalg.norm(c, axis=1)
        pts.append(c[(r <= rmax) & (r >= rmin)])
    c = np.concatenate(pts)[:count]
    v = np.zeros((n,) * 3, np.float32)
    ij = np.round(c / apix + n // 2).astype(int)
    np.add.at(v, (ij[:, 0], ij[:, 1], ij[:, 2]), 1.0)
    return torch.as_tensor(v)


def edge_record(h1, h2, m, apix: float) -> dict:
    """The reported resolution (corrected masked FSC in the whole mask, the headline's rules) and the mask-edge check's
    record with it, as report_halves computes them."""
    n = h1.shape[0]
    with bridge_rule_scope(2, leak=2, relion=1):
        f = ab.corrected_masked_fsc(h1, h2, m, note=False)
        rep = resolution_from_fsc(f.numpy(), n * apix)
        rec = fscset.mask_edge_check(h1, h2, m, apix, res_a=rep)["record"]
    keep = ("measured", "reason", "warn", "resolution_core_a", "resolution_edge_a", "band_z", "core_share",
            "depth_a", "ratio", "shells_apart")
    return dict(reported_a=round(rep, 2), mask_share=round(float(m.mean()), 4), **{k: rec.get(k) for k in keep})


SMALL = dict(n=80, apix=2.0, r_particle=34.0, atoms=1200, mask_r=39.0, mask_edge=6.0, shared_lowpass=15.0,
             imprint_band=6.0, imprint_res=6.0, imprint_amp=1.5, noise=1.0, decoy_lowpass=20.0, decoy_amp=0.5)


def small_rows() -> list:
    """Box 80 at 2 A/px, a soft spherical mask of 6 % of the box (half-height radius 39 A, 6 A edge) about a lumpy
    particle (1,200 Gaussian atoms of sigma 1.2 A uniform in a 34 A sphere). The imprint: a field of white noise
    low-passed to 6 A, 1.5 times the particle's standard deviation, in a band 6 A wide about the mask's half-height
    surface (weight 1 at the surface, 0 from 3 A away), the same in both halves; each half its own white noise of the
    particle's standard deviation. Cases (what both halves share): the particle low-passed to 15 A and the imprint;
    no particle, only its 20 A low-pass at half amplitude (the reference the noise was aligned to) and the imprint;
    the particle to 15 A without the imprint; the particle at full detail (to Nyquist, 4 A) without the imprint."""
    p = SMALL
    n, apix = p["n"], p["apix"]
    s = _s(n, apix)
    rng = np.random.default_rng(3)
    part = _filt(ball_atoms(n, apix, rng, p["atoms"], p["r_particle"]), gauss_atom(s))
    part = part / part.std()
    m = soft_sphere(n, apix, p["mask_r"], p["mask_edge"])
    band = 1 - ((radius_grid(n, apix) - p["mask_r"]).abs() / (p["imprint_band"] / 2)).clamp(0, 1)
    gi = torch.Generator().manual_seed(7)
    imp = _filt(torch.randn(n, n, n, generator=gi), (s <= 1 / p["imprint_res"]).float())
    imp = p["imprint_amp"] * imp / imp.std() * band
    low = _filt(part, (s <= 1 / p["shared_lowpass"]).float())
    decoy = p["decoy_amp"] * _filt(part, (s <= 1 / p["decoy_lowpass"]).float())

    def noise(seed):
        g = torch.Generator().manual_seed(seed)
        return p["noise"] * torch.randn(n, n, n, generator=g)
    cases = [
        ("imprint", "the particle to 15 A and the imprint shared", low + imp),
        ("decoy", "no particle: its 20 A low-pass at half amplitude and the imprint shared", decoy + imp),
        ("no imprint", "the particle to 15 A shared, no imprint", low),
        ("full detail", "the particle at full detail shared, no imprint", part),
    ]
    rows = []
    for i, (name, what, shared) in enumerate(cases):
        r = edge_record(shared + noise(20 + 2 * i), shared + noise(21 + 2 * i), m, apix)
        r.update(case=name, shared=what)
        rows.append(r)
        print("edge, box 80, %s: %s" % (name, json.dumps(r)), flush=True)
    return rows


LARGE = dict(n=360, apix=1.0, layers=((0, 40, 30.0, 9000), (40, 70, 80.0, 26000), (70, 90, 200.0, 30000)),
             belt=(85.0, 150.0, 60.0, 20.0, 60000), belt_mask=(0.0, 5.0, 3.0, 6.0), noise=1.5, seeds=(0, 1))


def large_rows() -> list:
    """Box 360 at 1 A/px: an ordered particle of Gaussian atoms (sigma 1.2 A) in three radial layers, 0 - 40 A under
    B 30 A^2, 40 - 70 A under B 80 A^2 and 70 - 90 A under B 200 A^2 (a surface more flexible than the interior);
    white noise per half. Automatic masks (masking.auto_mask of the average with the halves' noise, at the reported
    resolution of a soft sphere around the particle); two noise seeds. Then the same particle (noise seed 400) with a
    belt: 60,000 atoms in a ring 85 - 150 A from the axis and 60 A high about the particle's equator, low-passed to
    20 A (a disordered detergent belt), under a focus mask on the belt: half height at 85 - 155 A from the axis and
    33 A from the equator, a 6 A cosine edge; its inner edge runs through the particle's outer layer (to 90 A)."""
    from celeris import masking
    p = LARGE
    n, apix = p["n"], p["apix"]
    s = _s(n, apix)
    rng = np.random.default_rng(5)
    part = torch.zeros(n, n, n)
    for r0, r1, b, cnt in p["layers"]:
        part += _filt(ball_atoms(n, apix, rng, cnt, r1, r0), gauss_atom(s) * torch.exp(-b * s ** 2 / 4))
    sc = float(part.std())
    part = part / sc
    rows = []
    for seed in p["seeds"]:
        g = torch.Generator().manual_seed(300 + seed)
        sd = p["noise"] * float(part.std())
        h1 = part + sd * torch.randn(n, n, n, generator=g)
        h2 = part + sd * torch.randn(n, n, n, generator=g)
        with bridge_rule_scope(2, leak=2, relion=1):
            sph = soft_sphere(n, apix, 100.0, 10.0)
            res0 = resolution_from_fsc(ab.corrected_masked_fsc(h1, h2, sph, note=False).numpy(), n * apix)
        m = masking.auto_mask(0.5 * (h1 + h2), apix, res_a=res0, halves=(h1, h2))
        r = edge_record(h1, h2, m, apix)
        r.update(case=f"automatic mask, noise seed {seed}")
        rows.append(r)
        print("edge, box 360: %s" % json.dumps(r), flush=True)
        del h1, h2, m
    # the belt
    zz = (torch.arange(n, dtype=torch.float32) - n // 2) * apix
    rho = torch.sqrt(zz[None, :, None] ** 2 + zz[None, None, :] ** 2).expand(n, n, n)
    z = zz[:, None, None].expand(n, n, n)
    r_in, r_out, height, lp, cnt = p["belt"]
    cand = rng.uniform(-r_out, r_out, (4 * cnt, 3))
    rr = np.hypot(cand[:, 1], cand[:, 2])
    cand = cand[(rr >= r_in) & (rr <= r_out) & (np.abs(cand[:, 0]) <= height / 2)][:cnt]
    v = np.zeros((n,) * 3, np.float32)
    ij = np.round(cand / apix + n // 2).astype(int)
    np.add.at(v, (ij[:, 0], ij[:, 1], ij[:, 2]), 1.0)
    belt = _filt(torch.as_tensor(v), gauss_atom(s) * (s <= 1 / lp).float()) / sc
    t = part + belt
    g = torch.Generator().manual_seed(400)
    sd = p["noise"] * float(part.std())
    h1 = t + sd * torch.randn(n, n, n, generator=g)
    h2 = t + sd * torch.randn(n, n, n, generator=g)
    m_in, m_out, m_z, e = p["belt_mask"]
    ring = torch.minimum(torch.minimum(((rho - (r_in - m_in - e / 2)) / e).clamp(0, 1),
                                       (((r_out + m_out + e / 2) - rho) / e).clamp(0, 1)),
                         (((height / 2 + m_z + e / 2) - z.abs()) / e).clamp(0, 1))
    m = 0.5 * (1 - torch.cos(np.pi * ring))
    r = edge_record(h1, h2, m, apix)
    r.update(case="focus mask on the belt")
    rows.append(r)
    print("edge, box 360: %s" % json.dumps(r), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--part", default="all", choices=("focus", "edge", "edge80", "edge360", "all"))
    ap.add_argument("--mrc", default=None, help="write the focus phantom's half maps and mask here")
    ap.add_argument("--relion", action="store_true", help="compare with relion_postprocess (needs --mrc)")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    if a.part in ("focus", "all"):
        part_focus(res, a.mrc, a.relion)
        json.dump(res, open(a.out, "w"), indent=1)
    if a.part in ("edge", "edge80", "all"):
        res["edge_box80"] = dict(params=SMALL, rows=small_rows())
        json.dump(res, open(a.out, "w"), indent=1)
    if a.part in ("edge", "edge360", "all"):
        res["edge_box360"] = dict(params={k: v for k, v in LARGE.items()}, rows=large_rows())
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

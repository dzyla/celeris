# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Heterogeneity test bed with known answers: synthetic states that
differ only inside a mask, simulated at the spectral SNR and views of a real beta-galactosidase data set, refined by
our own consensus Refine3D (so every classifier sees realistic pose error), and the baselines on them. Scoring and
helpers from scripts/hetero_bench.py (the earlier, unmasked benchmark on true poses).

    hetero_testbed.py real PROJECT OUT [--particles 4 --reference 5]
        a beta-gal project with an Extract (EMPIAR-10204) and a start map: Refine3D D2 there, then the particles'
        spectral SNR per shell (signal = the map projected with each particle's CTF and fitted scale, times the
        half-map FSC's map-signal share; noise = image minus that), its views, shifts and per-micrograph defoci
        -> OUT/real.npz + real.json
    hetero_testbed.py maps MODEL FITTED REAL OUT
        PDB 6CVM superposed on FITTED (a model docked in the real map's frame, matched by chain / residue CA) and
        centred: the state maps (box 128, 2 A/px, one scale) and each case's focus mask -> OUT/<state>.mrc,
        OUT/mask_<region>.mrc, maps.json
    hetero_testbed.py simulate MAPS REAL OUT --case C [--n 50000 --seed S]
        the case's particles: views = the real refinement's (each with a random D2 copy and 2 deg jitter), shifts and
        defoci drawn from it, CTF, B 50, Gaussian noise coloured so every shell's SNR = the real one (scaled by the
        box area ratio); images scaled to background sd ~1 (0.996: the Nyquist column counted twice; SSNR unaffected). particles.mrcs / particles.star (true poses), sim.npz,
        state.npy, truth.json (oracle accuracy: Bayes rule with the true maps, poses, CTF and noise)
    hetero_testbed.py consensus CASE ROOT [--gpus 0]
        Refine3D C1 on the particles WITHOUT their poses, from the states' mean map low-passed to 25 A (global
        search), then refined.star / refined_h1.star / refined_h2.star (the refined poses, refinement halves) and
        pose_error.json (vs the true poses, also the nearest D2 copy)
    hetero_testbed.py e10180 STAR MASK CRYODRGN OUT     EMPIAR-10180: consensus poses, the stack Fourier-cropped
                                                        320 -> 160 px, the deposited SF3b mask resampled
    hetero_testbed.py e10076 SRC OUT                    the earlier benchmark's EMPIAR-10076 case + a focus mask
                                                        where the published classes' maps differ
    hetero_testbed.py arms CASE ROOT --arms c3,c3m,... --seeds 0,1 [--halves 0] [--gpus 0]
        each arm on the refined poses (full set; with --halves the two refinement halves on their own, each with its
        own consensus map); runs/<arm>/<set>_s<seed>/ labels.npy (case order, -1 = not in the set) + run.json
        (--rpkw JSON: research, keyword arguments added to every several-model refine_particles call; with NAME=BASE)
    hetero_testbed.py score CASE [--runs DIR]   every run folder -> score.json
    hetero_testbed.py relion CASE ARMDIR --set full|h1|h2 --seed s   RELION Class3D command (mask, --skip_align)
    hetero_testbed.py relion_read CASE RUN OUT --set S                a finished RELION run -> labels.npy + run.json
    hetero_testbed.py collect DIR... --out RECORD.json

Arms: c3 = Class3D defaults (no mask); c3m = Class3D with the focus mask, subtract on (default); c3mn = mask,
subtract off; c3mx = c3m with sym_expand D2 (the synthetic particle's symmetry; a particle takes the rarest class among its
copies'); hr = HeteroRefine from K copies of the consensus map; hrm = the same with mask = the focus mask (its
refinement mask, the only mask it takes); m3d = Modes3D (3 modes, the focus mask) then ModeMaps clusters (K);
K = the case's number of states (null case: 2).

Scores (score): ARI; classes matched to states (Hungarian on the overlap) with per-state precision / recall; each
matched class map vs its truth map, FSC inside the focus mask (0.5 crossing, mean 20 - 8 A); frozen = the share of
particles that changed class after the first iteration (Celeris: the run's history; RELION: iteration 1 vs the last);
collapse = the smallest class's share; half-set agreement (halves): each half run's labels vs the full run's on the
same particles (ARI), and the matched classes' populations in the two halves.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from hetero_bench import (_free_axis, _rotation, ari, fsc_curve, match, read_mrc, write_mrc)  # noqa: E402

BOX, APIX = 128, 2.0
B_ENV = 50.0
PER_MIC = 200
DIAMETER = 230.0
HINGE_RES = 736                       # chain A domain 5 = residues 737 - 1023 (7 % of the atoms), turned about the
HINGE_AXIS_DEG = 15.0                 # axis through residue 736's CA that makes the fewest new contacts at 15 deg
PARTNER_SHARE = 0.03                  # a bound partner of 3 % of the mass (~14 kDa, a nanobody's size)
JITTER_DEG = 2.0
# case: states (maps), populations, the focus mask's region, K
CASES = {
    "d05": dict(states=("full", "minus05"), frac=(0.5, 0.5), mask="r05"),
    "d10": dict(states=("full", "minus10"), frac=(0.5, 0.5), mask="r10"),
    "d30": dict(states=("full", "minus30"), frac=(0.5, 0.5), mask="r30"),
    "o20": dict(states=("full", "apo"), frac=(0.2, 0.8), mask="rpartner"),
    "o50": dict(states=("full", "apo"), frac=(0.5, 0.5), mask="rpartner"),
    "h05": dict(states=("full", "hinge05"), frac=(0.5, 0.5), mask="rhinge"),
    "h10": dict(states=("full", "hinge10"), frac=(0.5, 0.5), mask="rhinge"),
    "h15": dict(states=("full", "hinge15"), frac=(0.5, 0.5), mask="rhinge"),
    "n00": dict(states=("full",), frac=(1.0,), mask="r10", k=2),        # null control: one state, K 2
    # an asymmetric particle (phase 2; fixed as a development case before any result): E. coli RNA polymerase sigma70
    # holoenzyme (PDB 4YG2, its first complex: chains A - F), 10 % of the mass absent around beta' SI3 (maps_c1)
    "c10": dict(states=("full", "minus10c"), frac=(0.5, 0.5), mask="rc10", sym="C1"),
}
C1_MODEL = dict(chains="ABCDEF", seed_chain="D", seed_res=(943, 1130), share=0.10, region="rc10", state="minus10c")
ARMS = ("c3", "c3m", "c3mn", "hr", "hrm", "m3d")
# the focused HeteroRefine arm (phase 2), fixed before its first run: pose priors about the consensus (sigma)
FHR = dict(prior_deg=2.0, prior_a=2.0)
# development variants of fhr (tried on development cases only; held-out cases run only the configuration kept)
FHR_VARIANTS = {"fhr_soft": dict(soft=True), "fhr_fine": dict(min_step_deg="0.25"),
                "fhr_wide": dict(prior_deg=5.0, prior_a=4.0), "fhr_r8": dict(res_start_a=8.0),
                "fhr_r8s": dict(res_start_a=8.0, soft=True), "fhr_r6": dict(res_start_a=6.0),
                "fhr_r8t": dict(res_start_a=8.0, prior_deg=1.0, prior_a=1.0),
                "fhr_r8n2": dict(res_start_a=8.0, n_local=2),
                "fhr_r8x": dict(res_start_a=8.0, rescue_iters=(2, 4)),
                "fhr_r6x": dict(res_start_a=6.0, rescue_iters=(2, 4)),
                # the configuration kept (fhr_r6x's settings), run with the final engine (one exterior mask for every
                # class's reference) on every case: the arm the acceptance is read from
                "fhr6": dict(res_start_a=6.0, rescue_iters=(2, 4)),
                # fhr6's settings on the code with the half-set check inside the focus mask (the classification is
                # fhr6's; its summary adds split_reproduced): the gate's measurement
                "fhr6c": dict(res_start_a=6.0, rescue_iters=(2, 4)),
                # fhr6's settings with the gate's corrections (per-half exterior populations, the band-first check
                # beyond the first iteration's shells, the stand-in only for its own partition)
                "fhr7": dict(res_start_a=6.0, rescue_iters=(2, 4)),
                # the same with a further correction (the check excludes the registration's and the global search's shells)
                "fhr8": dict(res_start_a=6.0, rescue_iters=(2, 4))}


def jload(p, default=None):
    return json.load(open(p)) if os.path.exists(p) else default


def jsave(p, d):
    json.dump(d, open(p + ".tmp", "w"), indent=1, default=str)
    os.replace(p + ".tmp", p)


def _dev():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _shells(box, dev):
    import torch
    from celeris.engine import freqs
    fy, fx = freqs(box, dev)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    w = torch.where(fx[None, :].expand_as(r) == 0, 0.5, 1.0)          # kx = 0 column: half weight (Friedel pairs)
    return fy, fx, r, torch.round(r).long(), w


# ------------------------------------------------------------------------------------------------- real data
def cmd_real(a):
    """Spectral SNR, views, shifts and defoci of a real beta-gal refinement (D2)."""
    import torch
    import celeris as cel
    from celeris.abinitio import Volume, euler_to_matrix
    from celeris.engine import ctf_2d, TWO_PI
    from celeris.particlestore import read_images
    from celeris.pipeline import optics_of
    os.makedirs(a.out, exist_ok=True)
    prj = cel.open(a.project)
    ref = None
    for _, row in prj.jobs(type="Refine3D").iterrows():
        if row.get("label") == "tb_real_refine" and row.get("status") == "finished":
            ref = prj.job(int(row["id"]))
    if ref is None:
        ref = prj.run("Refine3D", particles=a.particles, reference=a.reference, sym="D2", label="tb_real_refine",
                      log=False, inline=True, gpus=a.gpus)
    t = ref.particles()
    mp = sorted(glob.glob(os.path.join(prj.root, "jobs", ref.name, "maps", "j*_map_nomask.mrc")))
    hs = [sorted(glob.glob(os.path.join(prj.root, "jobs", ref.name, "maps", f"j*_half{h}*.mrc"))) for h in (1, 2)]
    h1, apix = read_mrc(hs[0][0])
    h2, _ = read_mrc(hs[1][0])
    vol = 0.5 * (h1 + h2)
    box = vol.shape[0]
    dev = _dev()
    opt = optics_of(prj.store, prj.store.job(int(a.particles)))
    # half-map FSC per shell -> the share of the averaged map's power that is signal: 2 F / (1 + F)
    f_half, _ = fsc_curve(h1, h2, np.ones_like(h1), apix)
    f_full = np.clip(2 * f_half / (1 + f_half), 0, 1)
    V = Volume(box, dev)
    V.set_real(torch.as_tensor(vol))
    fy, fx, rr, sh, w = _shells(box, dev)
    box_a = box * apix
    ph = TWO_PI / box_a
    lo, hi = box_a / 30.0, box_a / 6.0
    band = ((rr >= lo) & (rr <= hi)).float() * w
    nsh = box // 2 + 1
    S = torch.zeros(nsh + 1, dtype=torch.float64, device=dev)
    N = torch.zeros(nsh + 1, dtype=torch.float64, device=dev)
    shc = sh.clamp_max(nsh)
    t = t.reset_index(drop=True)
    for path, g in t.groupby("stack_path"):
        rows = g.index.to_numpy()
        x = torch.as_tensor(read_images(path, g["slice"].to_numpy(int)), dtype=torch.float32, device=dev)
        x = x - x.mean((-2, -1), keepdim=True)
        X = torch.fft.rfft2(x, norm="forward")
        A = euler_to_matrix(torch.tensor(g["rot"].to_numpy()), torch.tensor(g["tilt"].to_numpy()),
                            torch.tensor(g["psi"].to_numpy())).float().to(dev)
        p6 = torch.tensor(np.stack([g["defocus_u"], g["defocus_v"], g["defocus_angle"], np.zeros(len(g)),
                                    np.zeros(len(g)), np.ones(len(g))], 1), device=dev, dtype=torch.float32)
        ctf = ctf_2d(p6, opt, fy, fx, box_a, bfactor=False)
        tt = torch.tensor(np.stack([g["shift_x_a"], g["shift_y_a"]], 1), device=dev, dtype=torch.float32)
        e = torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        M = V.project(A) * ctf * e
        sc = (band * (X * M.conj()).real).sum((-2, -1)) / (band * M.abs() ** 2).sum((-2, -1)).clamp_min(1e-30)
        R = X - sc[:, None, None] * M
        sm = (w * (sc[:, None, None] * M).abs() ** 2).double()
        nm = (w * R.abs() ** 2).double()
        for i in range(len(rows)):
            S.index_add_(0, shc.flatten(), sm[i].flatten())
            N.index_add_(0, shc.flatten(), nm[i].flatten())
        print(path, len(rows), flush=True)
    S, N = S.cpu().numpy()[:nsh], N.cpu().numpy()[:nsh]
    ssnr = S * f_full[:nsh] / np.maximum(N, 1e-30)
    freq = np.arange(nsh) / box_a                        # 1/A
    mic = t["movie_id"].to_numpy(int) if "movie_id" in t else np.zeros(len(t), int)
    np.savez(os.path.join(a.out, "real.npz"), freq=freq, ssnr=ssnr, fsc_half=f_half[:nsh], box_a=box_a,
             rot=t["rot"].to_numpy(np.float64), tilt=t["tilt"].to_numpy(np.float64), psi=t["psi"].to_numpy(np.float64),
             shift=np.stack([t["shift_x_a"], t["shift_y_a"]], 1).astype(np.float64),
             du=t["defocus_u"].to_numpy(np.float64), dv=t["defocus_v"].to_numpy(np.float64),
             da=t["defocus_angle"].to_numpy(np.float64), mic=mic,
             kv=float(opt.voltage_kv), cs=float(opt.cs_mm), q0=float(opt.q0))
    keep = [i for i in range(1, nsh) if freq[i] <= 1 / 4.0]
    rec = dict(source="EMPIAR-10204 beta-galactosidase (Extract of the RELION tutorial movies)", particles=int(len(t)),
               apix=round(apix, 4), box=box, refine_resolution_a=(ref.summary or {}).get("resolution_a"),
               optics=dict(kv=opt.voltage_kv, cs=opt.cs_mm, q0=opt.q0),
               ssnr_at=dict((f"{1 / freq[i]:.1f}A", float(f"{ssnr[i]:.4g}")) for i in keep[::4]),
               shift_sd_a=round(float(np.std(t[["shift_x_a", "shift_y_a"]].to_numpy())), 2),
               micrographs=int(len(np.unique(mic))))
    jsave(os.path.join(a.out, "real.json"), rec)
    print(json.dumps(rec))


# ------------------------------------------------------------------------------------------------------ maps
def _kabsch(P, Q):
    """R, d with R P + d ~ Q (rows are points)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def _mass(m):
    tab = {"C": 12.0, "N": 14.0, "O": 16.0, "S": 32.1, "P": 31.0, "SE": 79.0}
    return np.array([tab.get(str(e).upper(), 12.0) for e in m.element])


def _region_mask(region_maps, apix):
    """Soft focus mask: the region's density (every state's copy), Gaussian 3 A, above 5 % of its peak, grown 6 A,
    cosine edge 6 A (the same rule as hetero_bench._mask)."""
    from scipy import ndimage
    u = np.max(np.stack([m / np.abs(m).max() for m in region_maps]), 0)
    core = ndimage.gaussian_filter(u, 3.0 / apix) > 0.05
    d = ndimage.distance_transform_edt(~core) * apix
    return np.where(d <= 6, 1.0, np.where(d <= 12, 0.5 + 0.5 * np.cos(np.pi * (d - 6) / 6), 0.0)).astype(np.float32)


def cmd_maps(a):
    import itertools
    import torch
    from celeris import modelval as mv
    from celeris.modelgeom import WATER, resnum_int
    os.makedirs(a.out, exist_ok=True)
    dev = _dev()
    real = np.load(a.real)
    m = mv.read_model(a.model)
    m = mv.subset(m, np.flatnonzero(~np.isin(m.resname.astype(str), WATER) & ~m.het))
    f = mv.read_model(a.fitted)
    # 6CVM onto the docked model: CA atoms matched by (chain, residue); the chain naming that fits best
    def cas(mm):
        sel = mm.name.astype(str) == "CA"
        return {(c, int(r)): x for c, r, x in zip(mm.chain.astype(str)[sel], resnum_int(mm.resseq)[sel], mm.xyz[sel])}
    cm, cf = cas(m), cas(f)
    chm, chf = sorted({k[0] for k in cm}), sorted({k[0] for k in cf})
    best = None
    for perm in itertools.permutations(chf, len(chm)):
        mp = dict(zip(chm, perm))
        keys = [k for k in cm if (mp[k[0]], k[1]) in cf]
        if len(keys) < 100:
            continue
        P = np.array([cm[k] for k in keys])
        Q = np.array([cf[(mp[k[0]], k[1])] for k in keys])
        R, d = _kabsch(P, Q)
        rms = float(np.sqrt((((P @ R.T + d) - Q) ** 2).sum(1).mean()))
        if best is None or rms < best[0]:
            best = (rms, R, d, len(keys), mp)
    rms, R, d, nca, mp = best
    real_centre = float(real["box_a"]) / 2.0          # the real map's centre voxel (box // 2) in A
    m = mv.moved(m, R, d + (BOX // 2) * APIX - real_centre)
    xyz = np.asarray(m.xyz, float)
    mass = _mass(m)
    num = resnum_int(m.resseq)
    chain = m.chain.astype(str)
    total = mass.sum()
    # residues: (chain, number) -> atoms, centroid
    keys = list(zip(chain, num))
    uniq = {}
    for i, k in enumerate(keys):
        uniq.setdefault(k, []).append(i)
    rkeys = list(uniq)
    rcent = np.array([xyz[uniq[k]].mean(0) for k in rkeys])
    rmass = np.array([mass[uniq[k]].sum() for k in rkeys])

    def ball(seed, share):
        """whole residues nearest the seed point until their mass reaches share of the total."""
        o = np.argsort(((rcent - seed) ** 2).sum(1))
        cum = np.cumsum(rmass[o])
        n = int(np.searchsorted(cum, share * total)) + 1
        sel = np.zeros(len(xyz), bool)
        for j in o[:n]:
            sel[uniq[rkeys[j]]] = True
        return sel
    domA = (chain == "A") & (num > HINGE_RES)
    seedA = xyz[domA].mean(0)
    # the partner's site: the domain 5 centroid of the chain farthest from chain A's
    far = max((c for c in sorted(set(chain)) if c != "A"),
              key=lambda c: float(((xyz[(chain == c) & (num > HINGE_RES)].mean(0) - seedA) ** 2).sum()))
    seedP = xyz[(chain == far) & (num > HINGE_RES)].mean(0)
    regions = {"r05": ball(seedA, 0.05), "r10": ball(seedA, 0.10), "r30": ball(seedA, 0.30),
               "rpartner": ball(seedP, PARTNER_SHARE)}
    # hinge: chain A domain 5 turned about one axis (found at 15 deg) by 5 / 10 / 15 deg
    piv = xyz[np.flatnonzero((chain == "A") & (num == HINGE_RES) & (m.name.astype(str) == "CA"))[0]]
    axis, clashes = _free_axis(xyz, domA, piv, HINGE_AXIS_DEG)
    states, info = {}, dict(model="PDB 6CVM", superposed_on_docked=dict(ca=int(nca), rmsd_a=round(rms, 3)),
                            chain_map=mp, box=BOX, apix=APIX, regions={}, hinge={})
    states["full"] = m
    for nm, sel in regions.items():
        info["regions"][nm] = dict(mass_share=round(float(mass[sel].sum() / total), 4), atoms=int(sel.sum()),
                                   residues=int(len({keys[i] for i in np.flatnonzero(sel)})),
                                   chains=sorted({chain[i] for i in np.flatnonzero(sel)}))
    for nm, sh in (("minus05", "r05"), ("minus10", "r10"), ("minus30", "r30"), ("apo", "rpartner")):
        states[nm] = mv.subset(m, np.flatnonzero(~regions[sh]))
    hinge_parts = []
    for deg in (5, 10, 15):
        x = xyz.copy()
        x[domA] = (x[domA] - piv) @ _rotation(axis, deg).T + piv
        hm = mv.subset(m, np.arange(len(m)))
        hm.xyz = x
        states[f"hinge{deg:02d}"] = hm
        disp = np.sqrt(((x[domA] - xyz[domA]) ** 2).sum(1))
        info["hinge"][f"{deg}"] = dict(mean_a=round(float(disp.mean()), 2), max_a=round(float(disp.max()), 2))
        hinge_parts.append(mv.subset(hm, np.flatnonzero(domA)))
    info["hinge"].update(axis=[round(float(v), 4) for v in axis], new_contacts_15=int(clashes),
                         mass_share=round(float(mass[domA].sum() / total), 4))
    maps = {k: mv.model_map(v, BOX, APIX, (0.0, 0.0, 0.0), dev=dev).float().cpu().numpy() for k, v in states.items()}
    s = float(maps["full"].std())
    for k, v in maps.items():
        write_mrc(os.path.join(a.out, f"{k}.mrc"), v / s, APIX)
    rmaps = {k: [mv.model_map(mv.subset(m, np.flatnonzero(sel)), BOX, APIX, (0.0, 0.0, 0.0), dev=dev).float().cpu().numpy()]
             for k, sel in regions.items()}
    rmaps["rhinge"] = [mv.model_map(mv.subset(m, np.flatnonzero(domA)), BOX, APIX, (0.0, 0.0, 0.0), dev=dev).float().cpu().numpy()] + \
        [mv.model_map(p, BOX, APIX, (0.0, 0.0, 0.0), dev=dev).float().cpu().numpy() for p in hinge_parts]
    for k, ms in rmaps.items():
        mk = _region_mask(ms, APIX)
        write_mrc(os.path.join(a.out, f"mask_{k}.mrc"), mk, APIX)
        info["regions"].setdefault(k, {})["mask_volume_share"] = round(float(mk.mean()), 4)
    jsave(os.path.join(a.out, "maps.json"), info)
    print(json.dumps(info))


def cmd_maps_c1(a):
    """The asymmetric case's maps (C1_MODEL): the model's chains centred in the box (mass centroid at the centre voxel),
    the region = whole residues nearest the seed residues' centroid until their mass reaches the share (the rule of
    cmd_maps' regions), states full / without the region, the focus mask by _region_mask; one common scale."""
    from celeris import modelval as mv
    from celeris.modelgeom import WATER, resnum_int
    os.makedirs(a.out, exist_ok=True)
    dev = _dev()
    cfg = C1_MODEL
    m = mv.read_model(a.model)
    ch = m.chain.astype(str)
    m = mv.subset(m, np.flatnonzero(~np.isin(m.resname.astype(str), WATER) & ~m.het & np.isin(ch, list(cfg["chains"]))))
    mass = _mass(m)
    xyz = np.asarray(m.xyz, float)
    m = mv.moved(m, np.eye(3), (BOX // 2) * APIX - (xyz * mass[:, None]).sum(0) / mass.sum())
    xyz = np.asarray(m.xyz, float)
    chain, num = m.chain.astype(str), resnum_int(m.resseq)
    keys = list(zip(chain, num))
    uniq = {}
    for i, k in enumerate(keys):
        uniq.setdefault(k, []).append(i)
    rkeys = list(uniq)
    rcent = np.array([xyz[uniq[k]].mean(0) for k in rkeys])
    rmass = np.array([mass[uniq[k]].sum() for k in rkeys])
    lo, hi = cfg["seed_res"]
    seed = xyz[(chain == cfg["seed_chain"]) & (num >= lo) & (num <= hi)].mean(0)
    o = np.argsort(((rcent - seed) ** 2).sum(1))
    nres = int(np.searchsorted(np.cumsum(rmass[o]), cfg["share"] * mass.sum())) + 1
    sel = np.zeros(len(xyz), bool)
    for j in o[:nres]:
        sel[uniq[rkeys[j]]] = True
    full = mv.model_map(m, BOX, APIX, (0.0, 0.0, 0.0), dev=dev).float().cpu().numpy()
    minus = mv.model_map(mv.subset(m, np.flatnonzero(~sel)), BOX, APIX, (0.0, 0.0, 0.0), dev=dev).float().cpu().numpy()
    region = mv.model_map(mv.subset(m, np.flatnonzero(sel)), BOX, APIX, (0.0, 0.0, 0.0), dev=dev).float().cpu().numpy()
    sd = float(full.std())
    write_mrc(os.path.join(a.out, "full.mrc"), full / sd, APIX)
    write_mrc(os.path.join(a.out, f"{cfg['state']}.mrc"), minus / sd, APIX)
    mk = _region_mask([region], APIX)
    write_mrc(os.path.join(a.out, f"mask_{cfg['region']}.mrc"), mk, APIX)
    ext = xyz.max(0) - xyz.min(0)
    info = dict(model="PDB 4YG2 (first complex, chains " + cfg["chains"] + ")", atoms=int(len(m)),
                mass_kda=round(float(mass.sum()) / 1000.0, 1), extent_a=[round(float(v), 1) for v in ext],
                box=BOX, apix=APIX, region=dict(name=cfg["region"], mass_share=round(float(mass[sel].sum() / mass.sum()), 4),
                                                residues=int(nres), chains=sorted({chain[i] for i in np.flatnonzero(sel)}),
                                                mask_volume_share=round(float(mk.mean()), 4)))
    jsave(os.path.join(a.out, "maps.json"), info)
    print(json.dumps(info))


# ------------------------------------------------------------------------------------------------- simulate
def _star(path, rows, apix, box, q0, cs, kv, with_poses=True):
    cols = ["rlnImageName", "rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY", "rlnDefocusU", "rlnDefocusV",
            "rlnDefocusAngle"]
    if with_poses:
        cols += ["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst"]
    cols += ["rlnOpticsGroup", "rlnRandomSubset"]
    head = ("\n# version 30001\n\ndata_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnOpticsGroupName #2\n"
            "_rlnAmplitudeContrast #3\n_rlnSphericalAberration #4\n_rlnVoltage #5\n_rlnImagePixelSize #6\n"
            f"_rlnImageSize #7\n_rlnImageDimensionality #8\n1 opticsGroup1 {q0} {cs} {kv} {apix:.5f} {box} 2\n\n"
            "\n# version 30001\n\ndata_particles\n\nloop_\n" + "".join(f"_{c} #{i + 1}\n" for i, c in enumerate(cols)))
    with open(path + ".tmp", "w") as fh:
        fh.write(head)
        for r in rows:
            fh.write(" ".join(str(v) for v in r) + "\n")
    os.replace(path + ".tmp", path)


def _star_rows(sim, idx, rot, tilt, psi, sx, sy, half, with_poses=True):
    out = []
    for i, j in enumerate(idx):
        q = j % PER_MIC
        r = [f"{j + 1:06d}@particles.mrcs", f"mic{int(sim['mic'][j]):04d}.mrc", 200 + 300 * (q % 15), 200 + 300 * (q // 15),
             f"{sim['du'][j]:.1f}", f"{sim['dv'][j]:.1f}", f"{sim['da'][j]:.2f}"]
        if with_poses:
            r += [f"{rot[i]:.4f}", f"{tilt[i]:.4f}", f"{psi[i]:.4f}", f"{-sx[i]:.4f}", f"{-sy[i]:.4f}"]
        r += [1, int(half[i]) + 1]
        out.append(r)
    return out


def cmd_simulate(a):
    import torch
    from celeris.abinitio import Volume, euler_to_matrix, matrix_to_euler, symmetry_ops
    from celeris.engine import Optics, ctf_2d, TWO_PI
    cfg = CASES[a.case]
    states, frac = cfg["states"], cfg["frac"]
    K = cfg.get("k", len(states))
    os.makedirs(a.out, exist_ok=True)
    dev = _dev()
    rng = np.random.default_rng(a.seed)
    real = np.load(a.real)
    n = a.n
    vols = []
    for s in states:
        v, pa = read_mrc(os.path.join(a.maps, f"{s}.mrc"))
        V = Volume(BOX, dev)
        V.set_real(torch.as_tensor(v))
        vols.append(V)
    counts = np.round(np.asarray(frac) * n).astype(int)
    counts[0] += n - counts.sum()
    state = rng.permutation(np.repeat(np.arange(len(states)), counts))
    # views: the real refinement's, each times a random D2 copy (the map is D2 there), jittered
    nr = len(real["rot"])
    pick = rng.integers(0, nr, n)
    Ar = euler_to_matrix(torch.tensor(real["rot"][pick]), torch.tensor(real["tilt"][pick]),
                         torch.tensor(real["psi"][pick])).double()
    S = symmetry_ops("D2").double().cpu()
    Ar = Ar @ S[torch.as_tensor(rng.integers(0, len(S), n))]
    ax = torch.as_tensor(rng.normal(size=(n, 3)))
    ax = ax / ax.norm(dim=1, keepdim=True)
    ang = torch.as_tensor(np.radians(rng.normal(0, JITTER_DEG, n)))
    Kx = torch.zeros(n, 3, 3, dtype=torch.float64)
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    Kx = Kx - Kx.transpose(1, 2)
    Rj = torch.eye(3, dtype=torch.float64) + torch.sin(ang)[:, None, None] * Kx + \
        (1 - torch.cos(ang))[:, None, None] * (Kx @ Kx)
    Atrue = Ar @ Rj
    rot, tilt, psi = (x.numpy() for x in matrix_to_euler(Atrue.float()))
    sh = real["shift"][rng.integers(0, nr, n)] + rng.normal(0, 0.5, (n, 2))       # model shift t (A)
    # defocus: one real micrograph per simulated micrograph (its particles' median), +- 100 A per particle
    nmic = int(math.ceil(n / PER_MIC))
    mic = np.arange(n) // PER_MIC
    rm = real["mic"]
    um = np.unique(rm)
    src = um[rng.integers(0, len(um), nmic)]
    mdu = np.array([np.median(real["du"][rm == s]) for s in src])
    mdv = np.array([np.median(real["dv"][rm == s]) for s in src])
    mda = np.array([np.median(real["da"][rm == s]) for s in src])
    du = (mdu[mic] + rng.normal(0, 100, n)).astype(np.float32)
    dv = (du - (mdu - mdv)[mic]).astype(np.float32)
    da = mda[mic].astype(np.float32)
    half = rng.permutation(np.arange(n) % 2)
    kv, cs, q0 = float(real["kv"]), float(real["cs"]), float(real["q0"])
    opt = Optics(kv, cs, q0)
    fy, fx, rr, shl, w = _shells(BOX, dev)
    box_a = BOX * APIX
    ph = TWO_PI / box_a
    A_all = Atrue.float()

    def clean(j):
        A = A_all[j].to(dev)
        p6 = torch.tensor(np.stack([du[j], dv[j], da[j], np.zeros(len(j)), np.full(len(j), B_ENV), np.ones(len(j))], 1),
                          device=dev, dtype=torch.float32)
        ctf = ctf_2d(p6, opt, fy, fx, box_a, bfactor=True)
        t = torch.tensor(sh[j], device=dev, dtype=torch.float32)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
        return torch.stack([V.project(A) * ctf * e for V in vols], 1)              # (b, K, BOX, BOX//2+1), norm forward
    # signal power per shell of the first state (mean |CTF P|^2 over 2,000 particles) -> noise per shell from the
    # real SSNR at the same spatial frequency; per-bin SNR scales with 1 / box area (A^2): x (box_real / box)^2
    nsh = BOX // 2 + 1
    shc = shl.clamp_max(nsh)
    sig = torch.zeros(nsh + 1, dtype=torch.float64, device=dev)
    cnt = torch.zeros(nsh + 1, dtype=torch.float64, device=dev)
    j0 = np.arange(min(2000, n))
    for i in range(0, len(j0), 500):
        C = clean(j0[i:i + 500])[:, 0]
        sig.index_add_(0, shc.flatten(), (w * C.abs() ** 2).sum(0).double().flatten())
    cnt.index_add_(0, shc.flatten(), w.double().flatten())
    sig = (sig / (cnt * len(j0)).clamp_min(1e-30)).cpu().numpy()[:nsh]
    fq = np.arange(nsh) / box_a
    rs = np.interp(fq, real["freq"], np.maximum(real["ssnr"], 1e-6))
    target = rs * (float(real["box_a"]) / box_a) ** 2
    target = np.maximum(target, 1e-4)
    noise = sig / target
    noise[0] = noise[1]
    Nmap = torch.as_tensor(noise, device=dev, dtype=torch.float32)[shl.clamp_max(nsh - 1)]     # per Fourier bin
    pix_var = float((w * Nmap).sum() * 2) * 1.0                                   # Parseval (norm forward): var per pixel
    scale = 1.0 / math.sqrt(pix_var)                                              # background sd 1
    gen = torch.Generator(device=dev).manual_seed(int(a.seed) + 11)
    imgs = np.zeros((n, BOX, BOX), np.float32)
    rmax = BOX * APIX / 8.0
    band8 = (rr <= rmax) & (rr >= 1)
    hw = w * band8
    hw_full = w * (rr >= 1)
    logp = torch.log(torch.tensor(np.asarray(frac, np.float64), device=dev)).float()
    hits = dict(full=0, band8=0)
    conf = np.zeros((len(states), len(states)), int)
    for i in range(0, n, 1000):
        j = np.arange(i, min(n, i + 1000))
        C = clean(j)
        st = torch.as_tensor(state[j], device=dev)
        X = C[torch.arange(len(j), device=dev), st]
        wn = torch.randn((len(j), BOX, BOX), device=dev, generator=gen)
        Wn = torch.fft.rfft2(wn, norm="forward") * torch.sqrt(Nmap * BOX * BOX)
        X = X + Wn
        imgs[j] = (torch.fft.irfft2(X, s=(BOX, BOX), norm="forward") * scale).cpu().numpy()
        if len(states) > 1:
            d2 = (X[:, None] - C).abs() ** 2 / Nmap
            for key, wt in (("full", hw_full), ("band8", hw)):
                ll = -(wt * d2).sum((-2, -1)) + logp
                pr = ll.argmax(1)
                hits[key] += int((pr == st).sum())
                if key == "band8":
                    np.add.at(conf, (st.cpu().numpy(), pr.cpu().numpy()), 1)
    write_mrc(os.path.join(a.out, "particles.mrcs"), imgs, APIX)
    del imgs
    sim = dict(mic=mic, du=du, dv=dv, da=da)
    _star(os.path.join(a.out, "particles.star"), _star_rows(sim, np.arange(n), rot, tilt, psi, sh[:, 0], sh[:, 1], half),
          APIX, BOX, q0, cs, kv)
    _star(os.path.join(a.out, "particles_nopose.star"),
          _star_rows(sim, np.arange(n), rot, tilt, psi, sh[:, 0], sh[:, 1], half, with_poses=False), APIX, BOX, q0, cs, kv,
          with_poses=False)
    np.savez(os.path.join(a.out, "sim.npz"), rot=rot, tilt=tilt, psi=psi, shift=sh, du=du, dv=dv, da=da, mic=mic,
             half=half, state=state)
    np.save(os.path.join(a.out, "state.npy"), state.astype(np.int16))
    for s in states:                     # the truth maps next to the case (the scorer reads them there)
        shutil.copy(os.path.join(a.maps, f"{s}.mrc"), os.path.join(a.out, f"{s}.mrc"))
    shutil.copy(os.path.join(a.maps, f"mask_{cfg['mask']}.mrc"), os.path.join(a.out, "mask.mrc"))
    mean = sum(f * read_mrc(os.path.join(a.maps, f"{s}.mrc"))[0] for s, f in zip(states, frac))
    write_mrc(os.path.join(a.out, "start.mrc"), _lowpass(mean, APIX, 25.0), APIX)
    rec = dict(case=a.case, states=list(states), k=K, populations=list(frac), counts=[int(c) for c in counts], n=n,
               seed=a.seed, box=BOX, apix=APIX, b_env=B_ENV, mask=cfg["mask"], kv=kv, cs=cs, q0=q0,
               ssnr_rule="real SSNR per shell x (real box / box)^2", noise_scale=scale,
               ssnr_at={f"{1 / fq[k]:.1f}A": float(f"{target[k]:.4g}") for k in (4, 8, 16, 32, 48, 64) if k < nsh},
               oracle_accuracy_full=round(hits["full"] / n, 4) if len(states) > 1 else None,
               oracle_accuracy_8a=round(hits["band8"] / n, 4) if len(states) > 1 else None,
               oracle_recall_8a=[round(float(conf[k, k] / max(conf[k].sum(), 1)), 4) for k in range(len(states))]
               if len(states) > 1 else None)
    jsave(os.path.join(a.out, "truth.json"), rec)
    print(json.dumps(rec))


def _lowpass(v, apix, res):
    import torch
    F = torch.fft.rfftn(torch.as_tensor(v))
    n = v.shape[0]
    kz = torch.fft.fftfreq(n) * n
    kx = torch.arange(n // 2 + 1).float()
    r = torch.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2) / (n * apix)
    g = torch.exp(-math.log(2.0) * (r * res) ** 2)       # Gaussian low-pass, 0.5 at 1 / res
    return torch.fft.irfftn(F * g, s=v.shape).numpy().astype(np.float32)


# ------------------------------------------------------------------------------------------------ consensus
def _find(prj, label, typ):
    for _, row in prj.jobs(type=typ).iterrows():
        if row.get("label") == label and row.get("status") == "finished":
            return prj.job(int(row["id"]))
    return None


def _angle(Ra, Rb):
    c = (np.einsum("nij,nij->n", Ra, Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def cmd_consensus(a):
    import torch
    import celeris as cel
    from celeris.abinitio import euler_to_matrix, symmetry_ops
    tr = jload(os.path.join(a.case, "truth.json"))
    sim = dict(np.load(os.path.join(a.case, "sim.npz")))          # (arrays in memory: NpzFile reads on every access)
    prj = cel.open(os.path.join(a.root, "cons"), create=True)
    imp = _find(prj, "tb_import", "ImportParticles") or prj.run(
        "ImportParticles", path=os.path.join(a.case, "particles_nopose.star"), invert="no", particle_a=DIAMETER,
        label="tb_import", log=False, inline=True)
    st = _find(prj, "tb_start", "ImportMap") or prj.run("ImportMap", path=os.path.join(a.case, "start.mrc"),
                                                        label="tb_start", log=False, inline=True)
    t0 = time.time()
    ref = _find(prj, "tb_refine", "Refine3D") or prj.run("Refine3D", particles=imp, reference=st, sym="C1",
                                                         label="tb_refine", log=False, inline=True, gpus=a.gpus)
    wall = time.time() - t0
    t = ref.particles()
    idx = t["slice"].to_numpy(int)
    n = int(tr["n"])
    rot, tilt, psi = (np.full(n, np.nan) for _ in range(3))
    sx, sy, half = np.zeros(n), np.zeros(n), np.zeros(n, int)
    rot[idx], tilt[idx], psi[idx] = t["rot"], t["tilt"], t["psi"]
    sx[idx], sy[idx], half[idx] = t["shift_x_a"], t["shift_y_a"], t["half"]
    ok = np.isfinite(rot)
    Rt = euler_to_matrix(torch.tensor(sim["rot"][ok]), torch.tensor(sim["tilt"][ok]), torch.tensor(sim["psi"][ok])).double().numpy()
    Rr = euler_to_matrix(torch.tensor(rot[ok]), torch.tensor(tilt[ok]), torch.tensor(psi[ok])).double().numpy()
    err = _angle(Rt, Rr)
    S = symmetry_ops(CASES.get(tr.get("case"), {}).get("sym", "D2")).double().cpu().numpy()    # the particle's own
    mate = np.min(np.stack([_angle(Rt @ s, Rr) for s in S]), 0)
    serr = np.sqrt(((np.stack([sx[ok], sy[ok]], 1) - sim["shift"][ok]) ** 2).sum(1))
    lab = np.load(os.path.join(a.case, "state.npy"))[ok]
    pe = dict(particles=int(ok.sum()), refine_job=ref.name, seconds=(ref.summary or {}).get("seconds"), wall_s=round(wall, 1),
              resolution_a=(ref.summary or {}).get("resolution_a"),
              angle_median_deg=round(float(np.median(err)), 2), angle_p90_deg=round(float(np.percentile(err, 90)), 2),
              share_gt5=round(float((err > 5).mean()), 4), share_gt20=round(float((err > 20).mean()), 4),
              share_d2_copy=round(float(((err > 20) & (mate < 10)).mean()), 4),
              nearest_copy_median_deg=round(float(np.median(mate)), 2),
              shift_median_a=round(float(np.median(serr)), 2),
              by_state={str(s): dict(angle_median_deg=round(float(np.median(err[lab == s])), 2),
                                     share_gt20=round(float((err[lab == s] > 20).mean()), 4),
                                     share_d2_copy=round(float(((err > 20) & (mate < 10))[lab == s].mean()), 4))
                        for s in np.unique(lab)})
    jsave(os.path.join(a.case, "pose_error.json"), pe)
    np.savez(os.path.join(a.case, "refined.npz"), rot=rot, tilt=tilt, psi=psi, sx=sx, sy=sy, half=half)
    for name, sel in (("refined", ok), ("refined_h1", ok & (half == 0)), ("refined_h2", ok & (half == 1))):
        j = np.flatnonzero(sel)
        _star(os.path.join(a.case, f"{name}.star"), _star_rows(sim, j, rot[j], tilt[j], psi[j], sx[j], sy[j], half[j]),
              APIX, BOX, tr["q0"], tr["cs"], tr["kv"])
    print(json.dumps(pe))


def cmd_oracle(a):
    """The Bayes classifier with the TRUE maps, CTF and noise spectrum, to 8 A, at the true poses and at the consensus
    refinement's poses: what the refined poses alone cost (a reference for fixed-pose classifiers, not a strict ceiling:
    learned class maps can absorb part of a systematic pose error; the any-copy variant takes the best copy, not the
    sum over copies). The 8 A band only (the full band would see Nyquist terms the saved images do not keep)."""
    import torch
    from celeris.abinitio import Volume, euler_to_matrix
    from celeris.engine import Optics, ctf_2d, TWO_PI
    import mrcfile
    tr = jload(os.path.join(a.case, "truth.json"))
    sim = dict(np.load(os.path.join(a.case, "sim.npz")))
    ref = dict(np.load(os.path.join(a.case, "refined.npz")))
    st = np.load(os.path.join(a.case, "state.npy")).astype(int)
    dev = _dev()
    S = len(tr["states"])
    vols = []
    for s in tr["states"]:
        V = Volume(BOX, dev)
        V.set_real(torch.as_tensor(read_mrc(os.path.join(a.case, f"{s}.mrc"))[0]))
        vols.append(V)
    opt = Optics(tr["kv"], tr["cs"], tr["q0"])
    fy, fx, rr, shl, w = _shells(BOX, dev)
    box_a = BOX * APIX
    ph = TWO_PI / box_a
    band = w * ((rr <= box_a / 8.0) & (rr >= 1))
    nsh = BOX // 2 + 1
    shc = shl.clamp_max(nsh)
    stack = mrcfile.mmap(os.path.join(a.case, "particles.mrcs"), mode="r", permissive=True).data
    logp = torch.log(torch.tensor(np.asarray(tr["populations"], np.float64), device=dev)).float()

    def models(j, rot, tilt, psi, sx, sy):
        A = euler_to_matrix(torch.tensor(rot[j]), torch.tensor(tilt[j]), torch.tensor(psi[j])).to(dev)
        p6 = torch.tensor(np.stack([sim["du"][j], sim["dv"][j], sim["da"][j], np.zeros(len(j)), np.full(len(j), B_ENV),
                                    np.ones(len(j))], 1), device=dev, dtype=torch.float32)
        ctf = ctf_2d(p6, opt, fy, fx, box_a, bfactor=True)
        t = torch.tensor(np.stack([sx[j], sy[j]], 1), device=dev, dtype=torch.float32)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
        return torch.stack([V.project(A) * ctf * e for V in vols], 1) * float(tr["noise_scale"])
    # the noise spectrum from the residuals at the true poses (2,000 particles)
    N = torch.zeros(nsh + 1, dtype=torch.float64, device=dev)
    C = torch.zeros(nsh + 1, dtype=torch.float64, device=dev)
    j0 = np.arange(2000)
    X = torch.fft.rfft2(torch.as_tensor(np.asarray(stack[j0]), device=dev), norm="forward")
    M = models(j0, sim["rot"], sim["tilt"], sim["psi"], sim["shift"][:, 0], sim["shift"][:, 1])
    R = X - M[torch.arange(len(j0), device=dev), torch.as_tensor(st[j0], device=dev)]
    N.index_add_(0, shc.flatten(), (w * R.abs() ** 2).sum(0).double().flatten())
    C.index_add_(0, shc.flatten(), (w.expand_as(R) * 1.0).sum(0).double().flatten())
    Nmap = (N / C.clamp_min(1)).float()[shl.clamp_max(nsh - 1)]
    out = {}
    ok = np.isfinite(ref["rot"])
    from celeris.abinitio import matrix_to_euler, symmetry_ops
    Sop = symmetry_ops(CASES.get(tr.get("case"), {}).get("sym", "D2")).double().cpu()     # C1: the pose itself
    Ar = euler_to_matrix(torch.tensor(ref["rot"][ok]), torch.tensor(ref["tilt"][ok]), torch.tensor(ref["psi"][ok])).double()
    copies = []                          # the refined pose times each D2 operator (the particle is D2 but for the region)
    for s_ in Sop:
        e = [np.full(len(st), np.nan) for _ in range(3)]
        r_, t_, p_ = (x.numpy() for x in matrix_to_euler((Ar @ s_).float()))
        for arr, v in zip(e, (r_, t_, p_)):
            arr[ok] = v
        copies.append(e)
    for key, poses in (
            ("true_poses", [(sim["rot"], sim["tilt"], sim["psi"])]),
            ("refined_poses", [(ref["rot"], ref["tilt"], ref["psi"])]),
            ("refined_poses_any_d2_copy", copies)):
        sx, sy = (sim["shift"][:, 0], sim["shift"][:, 1]) if key == "true_poses" else (ref["sx"], ref["sy"])
        pred = np.full(len(st), -1)
        for i in range(0, len(st), 1000):
            j = np.arange(i, min(len(st), i + 1000))
            j = j[ok[j]]
            X = torch.fft.rfft2(torch.as_tensor(np.asarray(stack[j]), device=dev), norm="forward")
            ll = None
            for rot, tilt, psi in poses:      # each state at its best copy (the classifier may choose the copy)
                M = models(j, rot, tilt, psi, sx, sy)
                l_ = -(band * (X[:, None] - M).abs() ** 2 / Nmap).sum((-2, -1))
                ll = l_ if ll is None else torch.maximum(ll, l_)
            pred[j] = (ll + logp).argmax(1).cpu().numpy()
        g = pred >= 0
        m, _ = match(st[g], pred[g], S)
        out[key] = dict(accuracy=round(float((pred[g] == st[g]).mean()), 4), ari=round(ari(st[g], pred[g]), 4),
                        recall=[round(float(((pred == k) & (st == k)).sum() / max((st == k).sum(), 1)), 4) for k in range(S)])
    tr["oracle_8a"] = out
    jsave(os.path.join(a.case, "truth.json"), tr)
    print(a.case, json.dumps(out))


LADDER_STEPS = (0.5, 1.0)             # deg: the rotation grid's step in the pose-marginal oracle ladder
LADDER_SHIFT_PX = 0.5                 # its 3 x 3 shift grid's step (pixels)


def ladder_grid(step_deg: float):
    """The ladder's rotation neighbours: rotation vectors on {-2 .. 2}^3 x step (125 operators, identity included) and
    the masks of its 7 (identity +- one step per axis), 27 and 125 member sets; the 3 x 3 shift grid in pixels and
    the mask of its centre."""
    import torch
    g = torch.stack(torch.meshgrid(*[torch.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
    v = g.double() * math.radians(step_deg)
    K = torch.zeros(len(v), 3, 3, dtype=torch.float64)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    K = K - K.transpose(1, 2)
    sets = {7: g.abs().sum(1) <= 1, 27: g.abs().amax(1) <= 1, 125: torch.ones(len(g), dtype=torch.bool)}
    sh = torch.stack(torch.meshgrid(*[torch.arange(-1, 2)] * 2, indexing="ij"), -1).reshape(-1, 2).double()
    return torch.linalg.matrix_exp(K), sets, sh * LADDER_SHIFT_PX, (sh == 0).all(1)


def ladder_rows(ll, sets, centre, logp, copy="best"):
    """Class predictions of every rung from ll [n, copies, rotations, shifts, states] (log-likelihoods up to a term
    common to a particle's rows): the neighbours combined by the log of their mean likelihood ("mean": the class score
    marginalised over the neighbourhood, uniform weights) or by the best one ("best": what a local search does), with
    and without the shift grid; the copies of a symmetric particle by the best copy (as the any-copy oracle row).
    copy "mean": the copies as a nuisance instead, each class's score the log of the mean of its copies' likelihoods
    (Class3D relax_sum). -> {rung: predictions [n]}"""
    import torch

    def over(x):                    # [n, copies, states] -> [n, states]
        return x.amax(1) if copy == "best" else torch.logsumexp(x, 1) - math.log(x.shape[1])
    out = {"pose": (over(ll[:, :, ll.shape[2] // 2][:, :, centre][:, :, 0]) + logp).argmax(1)}   # the identity
    for n_rot, keep in sets.items():
        for shifts in (False, True):
            x = ll[:, :, keep][:, :, :, (centre if not shifts else torch.ones_like(centre))]
            x = x.flatten(2, 3)                                                   # [n, copies, neighbours, states]
            tag = f"{n_rot}" + ("+shifts" if shifts else "")
            out[f"mean {tag}"] = (over(torch.logsumexp(x, 2) - math.log(x.shape[2])) + logp).argmax(1)
            out[f"best {tag}"] = (over(x.amax(2)) + logp).argmax(1)
    return out


def cmd_oracle_ladder(a):
    """The pose-marginal oracle ladder (E2 of the HeteroRefine plan): the Bayes classifier with the TRUE maps, CTF and
    noise spectrum to 8 A, as `oracle`, with the class likelihood taken (a) at the pose, (b) as the mean likelihood over
    7 / 27 / 125 rotation neighbours (steps LADDER_STEPS) with and without 3 x 3 half-pixel shifts, (c) at the best
    neighbour; around the consensus refinement's poses (and, for a symmetric particle, the best symmetry copy of them)
    and around the true poses (the control: a neighbourhood must cost nothing where the pose is right).
    -> printed and, with --out, a record without paths (the case folder is left as it is)."""
    import torch
    from celeris.abinitio import Volume, euler_to_matrix, symmetry_ops
    from celeris.engine import Optics, ctf_2d, TWO_PI
    import mrcfile
    tr = jload(os.path.join(a.case, "truth.json"))
    sim = dict(np.load(os.path.join(a.case, "sim.npz")))
    ref = dict(np.load(os.path.join(a.case, "refined.npz")))
    st = np.load(os.path.join(a.case, "state.npy")).astype(int)
    dev = _dev()
    S = len(tr["states"])
    vols = []
    for s in tr["states"]:
        V = Volume(BOX, dev)
        V.set_real(torch.as_tensor(read_mrc(os.path.join(a.case, f"{s}.mrc"))[0]))
        vols.append(V)
    opt = Optics(tr["kv"], tr["cs"], tr["q0"])
    fy, fx, rr, shl, w = _shells(BOX, dev)
    box_a = BOX * APIX
    ph = TWO_PI / box_a
    band = w * ((rr <= box_a / 8.0) & (rr >= 1))
    idx = torch.nonzero(band.flatten() > 0).flatten()
    nsh = BOX // 2 + 1
    shc = shl.clamp_max(nsh)
    stack = mrcfile.mmap(os.path.join(a.case, "particles.mrcs"), mode="r", permissive=True).data
    logp = torch.log(torch.tensor(np.asarray(tr["populations"], np.float64), device=dev))

    def ctf_shift(j, sx, sy):
        p6 = torch.tensor(np.stack([sim["du"][j], sim["dv"][j], sim["da"][j], np.zeros(len(j)), np.full(len(j), B_ENV),
                                    np.ones(len(j))], 1), device=dev, dtype=torch.float32)
        t = torch.tensor(np.stack([sx[j], sy[j]], 1), device=dev, dtype=torch.float32)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
        return ctf_2d(p6, opt, fy, fx, box_a, bfactor=True) * e * float(tr["noise_scale"])
    # the noise spectrum from the residuals at the true poses (2,000 particles), as `oracle`
    j0 = np.arange(2000)
    X = torch.fft.rfft2(torch.as_tensor(np.asarray(stack[j0]), device=dev), norm="forward")
    A0 = euler_to_matrix(torch.tensor(sim["rot"][j0]), torch.tensor(sim["tilt"][j0]), torch.tensor(sim["psi"][j0])).to(dev)
    cs = ctf_shift(j0, sim["shift"][:, 0], sim["shift"][:, 1])
    M = torch.stack([V.project(A0) * cs for V in vols], 1)
    R = X - M[torch.arange(len(j0), device=dev), torch.as_tensor(st[j0], device=dev)]
    N = torch.zeros(nsh + 1, dtype=torch.float64, device=dev)
    C = torch.zeros(nsh + 1, dtype=torch.float64, device=dev)
    N.index_add_(0, shc.flatten(), (w * R.abs() ** 2).sum(0).double().flatten())
    C.index_add_(0, shc.flatten(), (w.expand_as(R) * 1.0).sum(0).double().flatten())
    wn = (band / (N / C.clamp_min(1)).float()[shl.clamp_max(nsh - 1)]).flatten()[idx]      # band weight / noise
    del X, M, R

    ok = np.isfinite(ref["rot"])
    rows = np.nonzero(ok)[0]
    if a.n and a.n < len(rows):
        rows = np.sort(np.random.default_rng(0).choice(rows, a.n, replace=False))
    sym = CASES.get(tr.get("case"), {}).get("sym", "D2")
    Sop = symmetry_ops(sym).double()
    poses = dict(consensus=(ref["rot"], ref["tilt"], ref["psi"], ref["sx"], ref["sy"]),
                 true=(sim["rot"], sim["tilt"], sim["psi"], sim["shift"][:, 0], sim["shift"][:, 1]))
    out = dict(case=tr.get("case"), n=int(len(rows)), symmetry=sym, band_a=8.0, shift_step_px=LADDER_SHIFT_PX, rungs={})
    for step in [float(x) for x in a.steps.split(",")]:
        dR, sets, sh, centre = ladder_grid(step)
        es = torch.exp(1j * ph * APIX * (fx[None, None, :] * sh[:, 0, None, None].to(dev).float()
                                         + fy[None, :, None] * sh[:, 1, None, None].to(dev).float())
                       ).flatten(1)[:, idx]                                   # the image shifted back by each offset
        for key, (rot, tilt, psi, sx, sy) in poses.items():
            for copies in ((False, True) if (key == "consensus" and len(Sop) > 1) else (False,)):
                ops = Sop if copies else Sop[:1]
                pred = {}
                for i in range(0, len(rows), a.batch):
                    j = rows[i:i + a.batch]
                    X = torch.fft.rfft2(torch.as_tensor(np.asarray(stack[j]), device=dev), norm="forward").flatten(1)[:, idx]
                    Xs = (X[:, None] * es[None]) * wn                                              # [b, shifts, F]
                    cs = ctf_shift(j, sx, sy).flatten(1)[:, idx]
                    A = euler_to_matrix(torch.tensor(rot[j]), torch.tensor(tilt[j]), torch.tensor(psi[j])).double()
                    ll = torch.empty(len(j), len(ops), len(dR), len(sh), S, dtype=torch.float64, device=dev)
                    for c, op in enumerate(ops):
                        for k0 in range(0, len(dR), a.rot_chunk):
                            d_ = dR[k0:k0 + a.rot_chunk]
                            Ak = (d_[None] @ (A @ op)[:, None]).reshape(-1, 3, 3).float().to(dev)   # [b * k, 3, 3]
                            for q, V in enumerate(vols):
                                M = V.project(Ak).flatten(1)[:, idx].reshape(len(j), len(d_), -1) * cs[:, None]
                                m2 = (wn * M.abs() ** 2).sum(-1).double()                           # [b, k]
                                cr = torch.einsum("bsf,bkf->bks", Xs, M.conj()).real.double()       # [b, k, shifts]
                                ll[:, c, k0:k0 + len(d_), :, q] = 2 * cr - m2[:, :, None]
                    forms = {"": ll}
                    if copies:      # the copy as a nuisance (mean), and the copy nearest the true orientation
                        At = euler_to_matrix(torch.tensor(sim["rot"][j]), torch.tensor(sim["tilt"][j]),
                                             torch.tensor(sim["psi"][j])).double()
                        near = torch.einsum("bcij,bij->bc", A[:, None] @ ops[None], At).argmax(1).to(dev)   # largest trace
                        forms = {", best symmetry copy": ll, ", mean over symmetry copies": ll,
                                 ", the symmetry copy nearest the true pose": ll[torch.arange(len(j), device=dev), near][:, None]}
                    for form, ll_ in forms.items():
                        for name, p_ in ladder_rows(ll_, sets, centre.to(dev), logp,
                                                    copy="mean" if form.startswith(", mean") else "best").items():
                            pred.setdefault((form, name), []).append(p_.cpu().numpy())
                for (form, name), p_ in pred.items():
                    tag = f"{key} poses{form}, step {step:g} deg"
                    p_ = np.concatenate(p_)
                    out["rungs"][f"{tag}: {name}"] = dict(
                        accuracy=round(float((p_ == st[rows]).mean()), 4), ari=round(ari(st[rows], p_), 4),
                        recall=[round(float(((p_ == k) & (st[rows] == k)).sum() / max((st[rows] == k).sum(), 1)), 4)
                                for k in range(S)])
                    print(f"{tr.get('case')} {tag}: {name}: {json.dumps(out['rungs'][f'{tag}: {name}'])}", flush=True)
    if a.out:        # (the case folder is not written: its files are checksummed)
        from public_record import public_arguments
        jsave(a.out, dict(record="hetero-e2-oracle-ladder", arguments=public_arguments(a, case=tr.get("case")), **out))


# ----------------------------------------------------------------------------------------------- real cases
def cmd_e10076(a):
    """The earlier benchmark's EMPIAR-10076 case (published poses; published major classes 0-4) + a focus mask: where
    the published classes' maps differ (per-voxel sd across them, low-passed 15 A, above 25 % of its peak; the largest
    pieces, grown 6 A, 6 A cosine edge). Images, star and maps are linked, not copied."""
    from scipy import ndimage
    os.makedirs(a.out, exist_ok=True)
    tr = jload(os.path.join(a.src, "truth.json"))
    for f in ("particles.mrcs", "particles.star", "state.npy", "consensus.mrc") + tuple(f"{s}.mrc" for s in tr["states"]):
        d = os.path.join(a.out, f)
        if not os.path.exists(d):
            os.symlink(os.path.abspath(os.path.join(a.src, f)), d)
    if not os.path.exists(os.path.join(a.out, "refined.star")):
        os.symlink("particles.star", os.path.join(a.out, "refined.star"))
    maps = [read_mrc(os.path.join(a.src, f"{s}.mrc"))[0] for s in tr["states"]]
    apix = float(tr["apix"])
    lp = [_lowpass(m / m.std(), apix, 15.0) for m in maps]
    sd = np.std(np.stack(lp), 0)
    core = sd > 0.25 * sd.max()
    lab, nl = ndimage.label(core)
    sizes = ndimage.sum(core, lab, range(1, nl + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.1 * sizes.max()))
    dd = ndimage.distance_transform_edt(~keep) * apix
    mk = np.where(dd <= 6, 1.0, np.where(dd <= 12, 0.5 + 0.5 * np.cos(np.pi * (dd - 6) / 6), 0.0)).astype(np.float32)
    write_mrc(os.path.join(a.out, "mask.mrc"), mk, apix)
    tr2 = dict(tr, case="e10076", k=5, mask="published classes' sd", mask_volume_share=round(float(mk.mean()), 4),
               kv=300.0, cs=2.7, q0=0.1, poses="published (cryoSPARC consensus of the cryoDRGN deposit)")
    jsave(os.path.join(a.out, "truth.json"), tr2)
    _halves_from_star(a.out, "refined.star")
    print(json.dumps({k: v for k, v in tr2.items() if k != "states"}))


def _halves_from_star(case, star):
    """refined_h1 / _h2.star: the rows of each rlnRandomSubset."""
    from celeris.star import read_star, write_star
    b = read_star(os.path.join(case, star))
    p = b["particles"]
    for h in (1, 2):
        write_star(os.path.join(case, f"refined_h{h}.star"), dict(b, particles=p[p["rlnRandomSubset"].astype(int) == h]
                                                                  .reset_index(drop=True)))


def _normalise_stack(path, record):
    """Divide a stack in place by one constant so its background (outside 0.45 x box) has sd ~1: the MEDIAN over the
    images of each one's background sd (a deposit's few absurd images would set a mean ~1e26 too large); those images
    (background sd beyond 100 x / below 1 / 100 of the median) are listed in RECORD and left out of the star. Idempotent:
    a stack already at sd ~1 is divided by ~1."""
    import mrcfile
    if os.path.exists(record):
        return jload(record)["bad"]
    m = mrcfile.mmap(path, mode="r+", permissive=True)
    d = m.data
    n, bb = d.shape[0], d.shape[-1]
    yy, xx = np.mgrid[:bb, :bb] - bb // 2
    ring = np.hypot(yy, xx) > 0.45 * bb
    sd = np.zeros(n)
    for i in range(0, n, 5000):
        x = np.asarray(d[i:i + 5000], np.float64)
        sd[i:i + len(x)] = np.where(np.isfinite(x).all((1, 2)), np.nan_to_num(x)[:, ring].std(1), np.inf)
    med = float(np.median(sd[np.isfinite(sd)]))
    bad = np.flatnonzero(~((sd < 100 * med) & (sd > med / 100)))
    for i in range(0, n, 5000):
        d[i:i + 5000] = (np.asarray(d[i:i + 5000], np.float64) / med).astype(np.float32)
    m.flush()
    m.close()
    jsave(record, dict(divided_by=med, bad=[int(v) for v in bad]))
    print("stack divided by", med, "images left out", len(bad), flush=True)
    return [int(v) for v in bad]


def cmd_e10180(a):
    """EMPIAR-10180 (pre-catalytic spliceosome; the deposited RELION consensus, Example/consensus_data.star): images
    Fourier-cropped 320 -> 160 px (1.7 -> 3.4 A/px) into one stack, divided by one constant (background sd 1); the star
    with the consensus poses; the deposited SF3b mask on that grid; cryoDRGN's published latent coordinates (z.49) of
    its filtered particles mapped to the star's rows."""
    import mrcfile
    import torch
    from celeris.class3d import rebox
    from celeris.star import read_star, write_star
    from hetero_real import load_pkl
    os.makedirs(a.out, exist_ok=True)
    b = read_star(a.star)
    key = "particles" if "particles" in b else list(b)[-1]
    p = b[key].reset_index(drop=True)
    n = len(p)
    root = os.path.dirname(os.path.dirname(os.path.abspath(a.star)))       # image names are relative to the deposit
    names = p["rlnImageName"].astype(str)
    sl = np.array([int(s.split("@")[0]) - 1 for s in names])
    fn = np.array([s.split("@")[1] for s in names])
    b0, bb, apix0 = 320, a.box, float(a.apix)
    apix = apix0 * b0 / bb
    out = os.path.join(a.out, "particles.mrcs")
    if not os.path.exists(out):
        dst = mrcfile.new_mmap(out + ".tmp", shape=(n, bb, bb), mrc_mode=2, overwrite=True)
        lo = (b0 - bb) // 2
        t0 = time.time()
        done = 0
        for f in np.unique(fn):
            j = np.flatnonzero(fn == f)
            with mrcfile.mmap(os.path.join(root, f), mode="r", permissive=True) as src:
                x = np.asarray(src.data[sl[j]], np.float32).reshape(len(j), b0, b0)
            F = np.fft.fftshift(np.fft.fft2(x), axes=(-2, -1))[:, lo:lo + bb, lo:lo + bb]
            dst.data[j] = np.fft.ifft2(np.fft.ifftshift(F, axes=(-2, -1))).real * (bb / b0) ** 2
            done += len(j)
            if done % 10000 < len(j):
                print(f"{done} / {n} {time.time() - t0:.0f} s", flush=True)
        dst.voxel_size = apix
        dst.close()
        os.replace(out + ".tmp", out)
    bad = _normalise_stack(out, os.path.join(a.out, "bad_images.json"))
    q = p.copy()
    q["rlnImageName"] = [f"{i + 1:06d}@particles.mrcs" for i in range(n)]
    # RELION 3.0 star: pixel origins -> A, the optics table (RELION 3.1 form)
    for ax in ("X", "Y"):
        if f"rlnOrigin{ax}" in q:
            q[f"rlnOrigin{ax}Angst"] = q[f"rlnOrigin{ax}"].astype(float) * apix0
            q = q.drop(columns=[f"rlnOrigin{ax}"])
    drop = [c for c in q.columns if c in ("rlnVoltage", "rlnSphericalAberration", "rlnAmplitudeContrast",
                                          "rlnMagnification", "rlnDetectorPixelSize", "rlnOriginXPrior",
                                          "rlnOriginYPrior", "rlnOriginalParticleName")]
    kv, cs, q0 = (float(p[c].iloc[0]) for c in ("rlnVoltage", "rlnSphericalAberration", "rlnAmplitudeContrast"))
    q = q.drop(columns=drop)
    q["rlnOpticsGroup"] = 1
    import pandas as pd
    optics = pd.DataFrame(dict(rlnOpticsGroup=[1], rlnOpticsGroupName=["opticsGroup1"], rlnAmplitudeContrast=[q0],
                               rlnSphericalAberration=[cs], rlnVoltage=[kv], rlnImagePixelSize=[apix],
                               rlnImageSize=[bb], rlnImageDimensionality=[2]))
    ind = np.asarray(load_pkl(os.path.join(a.cryodrgn, "filtered.ind.pkl"))).astype(int)
    keep = np.ones(n, bool)
    keep[bad] = False                    # images the deposit holds with absurd values (left out for every arm)
    if a.filtered:                       # cryoDRGN's published filter (images keep their slices in the full stack)
        sel = np.zeros(n, bool)
        sel[ind] = True
        keep &= sel
    q = q.iloc[np.flatnonzero(keep)].reset_index(drop=True)
    write_star(os.path.join(a.out, "refined.star"), {"optics": optics, "particles": q})
    _halves_from_star(a.out, "refined.star")
    m, ap_m = read_mrc(a.mask)
    mk = rebox(torch.as_tensor(m), int(round(m.shape[0] * ap_m / apix)), "cpu", values=True).numpy()
    if mk.shape[0] != bb:
        o = (mk.shape[0] - bb) // 2
        mk = mk[o:o + bb, o:o + bb, o:o + bb] if o > 0 else np.pad(mk, ((-o, bb - mk.shape[0] + o),) * 3)
    write_mrc(os.path.join(a.out, "mask.mrc"), np.clip(mk, 0, 1).astype(np.float32), apix)
    # cryoDRGN's latent coordinates (8-D, its filtered particles) on the star's rows
    z = np.asarray(load_pkl(os.path.join(a.zfile)))
    zz = np.full((n, z.shape[1]), np.nan, np.float32)
    if len(z) == len(ind):
        zz[ind] = z
    elif len(z) == n:
        zz[:] = z
    np.save(os.path.join(a.out, "cryodrgn_z.npy"), zz)
    rec = dict(case="e10180", source="EMPIAR-10180 (deposited RELION consensus, Example/consensus_data.star)", n=int(n),
               states=None, k=a.k, box=bb, apix=round(apix, 4), box_from=b0, mask="deposited SF3b mask (Mask-and-Ref)",
               mask_volume_share=round(float(mk.mean()), 4), kv=kv, cs=cs, q0=q0, poses="deposited consensus",
               particles_used=int(len(q)), subset="cryoDRGN's published filter" if a.filtered else "all",
               images_left_out=dict(stack=int(len(bad)), in_subset=int(np.isin(np.asarray(bad, int), ind).sum())),
               cryodrgn_z=dict(dim=int(z.shape[1]), particles=int(np.isfinite(zz[:, 0]).sum())))
    jsave(os.path.join(a.out, "truth.json"), rec)
    print(json.dumps(rec))


# ---------------------------------------------------------------------------------------------------- arms
def _project(a, which):
    """The arms project: per set (full / h1 / h2) an import of the refined star and a Reconstruct (that set's
    consensus map, its poses job); the focus mask as ImportMap + MaskCreate (for the jobs that take only a MaskCreate)."""
    import celeris as cel
    tr = jload(os.path.join(a.case, "truth.json"))
    prj = cel.open(os.path.join(a.root, "arms"), create=True)
    dia = a.diameter or (280.0 if tr.get("case") == "e10076" else (360.0 if tr.get("case") == "e10180" else DIAMETER))
    star = dict(full="refined.star", h1="refined_h1.star", h2="refined_h2.star")[which]
    imp = _find(prj, f"tb_imp_{which}", "ImportParticles") or prj.run(
        "ImportParticles", path=os.path.join(a.case, star), invert="no", particle_a=dia, label=f"tb_imp_{which}",
        log=False, inline=True)
    rc = _find(prj, f"tb_cons_{which}", "Reconstruct") or prj.run(
        "Reconstruct", particles=imp, gpus=a.gpus, label=f"tb_cons_{which}", log=False, inline=True)
    im = _find(prj, "tb_maskmap", "ImportMap") or prj.run("ImportMap", path=os.path.join(a.case, "mask.mrc"),
                                                          label="tb_maskmap", log=False, inline=True)
    mk = _find(prj, "tb_mask", "MaskCreate") or prj.run("MaskCreate", map=im, lowpass_a=2.0 * float(tr["apix"]) + 0.01,
                                                        threshold=0.5, extend_a=0.0, soft_a=6.0, label="tb_mask",
                                                        log=False, inline=True)
    return prj, imp, rc, mk, tr


def _slices(t):
    return np.array([int(str(s).split("@")[0]) - 1 for s in t["image"]])


def cmd_arms(a):
    tr = jload(os.path.join(a.case, "truth.json"))
    K = int(tr.get("k") or len(tr["states"]))
    n = int(tr["n"])
    mask_file = os.path.abspath(os.path.join(a.case, "mask.mrc"))
    sets = ["full"] + (["h1", "h2"] if a.halves else [])
    rpkw = json.loads(getattr(a, "rpkw", "") or "{}")
    if rpkw:        # (research) keyword arguments added to every several-model refine_particles call of these arms
        from celeris import abinitio
        orig_refine = abinitio.refine_particles

        def refine_wrap(clf, idx, A, t, inits, *x, **kw):
            if isinstance(inits, (list, tuple)) and len(inits) > 1:
                kw.update({k_: (tuple(v_) if isinstance(v_, list) else v_) for k_, v_ in rpkw.items()})
            return orig_refine(clf, idx, A, t, inits, *x, **kw)
        for k_, v_ in orig_refine.__dict__.items():
            setattr(refine_wrap, k_, v_)
        abinitio.refine_particles = refine_wrap
    if getattr(a, "sets", ""):           # (only these sets, e.g. to run them in parallel jobs)
        sets = [x for x in a.sets.split(",") if x]
    made = {}
    for which in sets:                   # every set's consensus first (the RELION bundle waits for these maps)
        made[which] = _project(a, which)
        prj, imp, rc, mk, tr = made[which]
        cm = sorted(glob.glob(os.path.join(prj.root, "jobs", rc.name, "maps", "j*_map_nomask.mrc")))
        if cm and not os.path.exists(os.path.join(a.case, f"consensus_{which}.mrc")):    # (RELION's reference)
            shutil.copy(cm[0], os.path.join(a.case, f"consensus_{which}.mrc"))
    for which in sets:
        prj, imp, rc, mk, tr = made[which]
        seeds = [int(s) for s in a.seeds.split(",")] if which == "full" else [int(a.half_seed)]
        for arm_ in [x for x in a.arms.split(",") if x]:         # (empty: only the sets' consensus maps)
            arm, base = arm_.split("=", 1) if "=" in arm_ else (arm_, arm_)     # NAME=BASE: arm BASE run as NAME
            for seed in seeds:
                out = os.path.join(a.case, "runs", arm, f"{which}_s{seed}")
                if os.path.exists(os.path.join(out, "run.json")):
                    continue
                os.makedirs(out, exist_ok=True)
                t0 = time.time()
                lab_tag = f"tb_{arm}_{which}_s{seed}"
                try:
                    r, extra = _run_arm(prj, base, imp, rc, mk, mask_file, K, seed, a.gpus, lab_tag, a.extra,
                                        name=arm)
                except Exception as e:   # noqa: BLE001 - a failed arm is a result
                    jsave(os.path.join(out, "failed.json"), dict(error=f"{type(e).__name__}: {e}"[:2000]))
                    print("FAILED", arm, which, seed, e, flush=True)
                    continue
                wall = time.time() - t0
                t = r.particles()
                lab = np.full(n, -1, np.int64)
                sl, cl = _slices(t), np.asarray(t["cls"], np.int64)
                if "copy" in t and len(np.unique(t["copy"])) > 1:
                    cc = np.stack([sl, np.asarray(t["copy"]), cl], 1)
                    np.save(os.path.join(out, "copy_classes.npy"), cc)
                    lab = _copy_labels(cc, n, K)
                else:
                    lab[sl] = cl
                np.save(os.path.join(out, "labels.npy"), lab)
                maps = []
                for k in range(K):
                    hit = sorted(glob.glob(os.path.join(prj.root, "jobs", r.name, "maps",
                                                        f"j*_class{k + 1:02d}_map_nomask.mrc"))) or \
                        sorted(glob.glob(os.path.join(prj.root, "jobs", r.name, "maps", f"j*_class{k + 1:02d}*map*.mrc")))
                    if hit:
                        shutil.copy(hit[0], os.path.join(out, f"class{k + 1:02d}.mrc"))
                    maps.append(f"class{k + 1:02d}.mrc" if hit else "")
                summ = r.summary or {}
                secs = summ.get("seconds")
                if extra is not None:
                    secs = (secs or 0) + ((extra.summary or {}).get("seconds") or 0)
                gpu = ""
                try:
                    import torch
                    gpu = torch.cuda.get_device_name(0)
                except Exception:   # noqa: BLE001
                    pass
                jsave(os.path.join(out, "run.json"), dict(
                    arm=arm, set=which, seed=seed, job=r.name, extra_job=getattr(extra, "name", None), wall_s=round(wall, 1),
                    seconds=secs, gpu=gpu, maps=maps, history=summ.get("history"),
                    reproducibility=summ.get("reproducibility") or summ.get("half_reproducibility"),
                    split_reproduced=summ.get("split_reproduced"),
                    warnings=summ.get("warnings")))
                print(arm, which, seed, r.name, f"{wall:.0f} s", np.bincount(lab[lab >= 0], minlength=K), flush=True)


def _copy_labels(cc, n, K, info=None):
    """Symmetry-expanded rows (slice, copy, class) -> one class per particle: the rarest class (by its copy count over
    all rows) among its copies' classes - one copy of an absent / moved region in a particle whose other copies are
    intact names its state. Invariant to the class numbering: classes with equal copy counts share a rank; among a
    particle's tied rarest classes the one with fewer of its copies wins; a particle still tied is left unassigned
    (-1). info (a dict) gets count_tie (two classes with equal copy counts) and particles_tied."""
    sl, cl = cc[:, 0].astype(np.int64), cc[:, 2].astype(np.int64)
    tot = np.bincount(cl, minlength=K)
    rank = np.unique(tot, return_inverse=True)[1].reshape(-1)        # equal counts, equal rank; 0 = the rarest
    lab = np.full(n, -1, np.int64)
    own = np.zeros((n, K), np.int64)                                 # each particle's copies per class
    np.add.at(own, (sl, cl), 1)
    have = own > 0
    rk = np.where(have, rank[None, :], np.iinfo(np.int64).max)
    best = rk.min(1)
    cand = have & (rk == best[:, None])                              # its rarest classes
    oc = np.where(cand, own, np.iinfo(np.int64).max)
    win = cand & (oc == oc.min(1)[:, None])                          # ... with the fewest of its copies
    nwin = win.sum(1)
    seen = have.any(1)
    one = seen & (nwin == 1)
    lab[one] = win[one].argmax(1)
    if info is not None:
        info["count_tie"] = bool(len(np.unique(tot[tot > 0])) < int((tot > 0).sum()))
        info["particles_tied"] = int((seen & (nwin > 1)).sum())
    return lab


def _run_arm(prj, arm, imp, rc, mk, mask_file, K, seed, gpus, label, extra_json, name=None):
    exj = json.loads(extra_json or "{}")
    ex = exj.get(name, exj.get(arm, {})) if name else exj.get(arm, {})
    kw = dict(label=label, log=False, inline=True)
    if arm in ("c3", "c3m", "c3mn", "c3mx", "c3mv3"):      # (c3mv3: c3m at Class3D settings version 3)
        s = dict(n_classes=K, seed=seed, gpus=gpus)
        if arm != "c3":
            s.update(mask=mask_file, subtract=(arm in ("c3m", "c3mx", "c3mv3")))
        if arm == "c3mx":                # the synthetic particle is D2 (6CVM): every copy classified in the mask
            s["sym_expand"] = "D2"
        s.update(ex)
        return prj.run("Class3D", particles=imp, poses=rc, **s, **kw), None
    if arm in ("fhr6d", "fhr7d", "fhr", "hrc", "hrcm", "hr", "hrm") or arm in FHR_VARIANTS:
        raise SystemExit(f"arm {arm}: HeteroRefine from one map given K times or from the input poses (focus_mask, pose "
                         f"priors, global_search off) is not a mode of the job (records/benchmarks/hetero-folds.md); its records "
                         f"stay")
    if arm == "m3d":
        s = dict(n_modes=3, seed=seed, gpus=gpus)
        s.update(ex)
        m = prj.run("Modes3D", particles=imp, poses=rc, mask=mk, **s, label=label + "_modes", log=False, inline=True)
        return prj.run("ModeMaps", modes3d=m, kind="clusters", n_clusters=K, seed=seed, gpus=gpus, **kw), m
    raise SystemExit(f"unknown arm {arm}")


# ------------------------------------------------------------------------------------------------- scoring
def _ari0(a, b):
    """ARI with the degenerate cases defined: two constant labelings agree (1), one constant labeling against a split
    does not (0)."""
    ua, ub = len(np.unique(a)), len(np.unique(b))
    if ua == 1 or ub == 1:
        return 1.0 if ua == ub else 0.0
    return ari(a, b)


def _hist_frozen(hist):
    """share of particles that changed class after the first iteration (sum over iterations 2..), from a Celeris
    run's history; None when the history has no such numbers."""
    if not hist:
        return None
    key = "changed" if "changed" in hist[0] else ("switched" if "switched" in hist[0] else None)
    if key is None:
        return None
    return round(float(sum(h.get(key) or 0 for h in hist[1:])), 4)


def _fsc_in(v, truth, mask, apix):
    f, res = fsc_curve(v, truth, mask, apix)
    i5 = next((i for i in range(1, len(f)) if f[i] < 0.5), len(f) - 1)
    return dict(fsc05_a=round(float(res[max(i5 - 1, 1)]), 2),
                fsc_20_8=round(float(f[(res <= 20) & (res >= 8)].mean()), 4))


def score_run(case, run_dir, tr, truth, mask, tmaps, zlat=None):
    from hetero_bench import _fit_box
    run = jload(os.path.join(run_dir, "run.json"))
    K = int(tr.get("k") or len(tr["states"]))
    ccp = os.path.join(run_dir, "copy_classes.npy")
    tie = None
    if os.path.exists(ccp):              # (labels from the copies, by the current rule)
        tie = {}
        np.save(os.path.join(run_dir, "labels.npy"), _copy_labels(np.load(ccp), int(tr["n"]), K, tie))
    lab = np.load(os.path.join(run_dir, "labels.npy")).astype(int)
    ok = lab >= 0
    sizes = np.bincount(lab[ok], minlength=K)
    row = dict(case=tr.get("case"), arm=run.get("arm"), set=run.get("set"), seed=run.get("seed"),
               n=int(ok.sum()), class_sizes=[int(v) for v in sizes],
               min_class_share=round(float(sizes.min() / max(sizes.sum(), 1)), 4),
               seconds=run.get("seconds"), wall_s=run.get("wall_s"), gpu=run.get("gpu"),
               moved_after_it1=run.get("moved_after_it1", _hist_frozen(run.get("history"))),
               iterations=len(run.get("history") or []) or run.get("iterations"))
    if tie is not None:
        row["copy_rule"] = tie
    rp = run.get("reproducibility")
    if isinstance(rp, dict):
        row["check_halves"] = {k: rp.get(k) for k in ("reproduced", "n_reproduced", "pairs", "verdict", "mask", "band_a",
                                                     "coarse_band", "note", "start_partition", "no_band",
                                                     "start_check") if k in rp}
    if "split_reproduced" in run:
        row["split_reproduced"] = run["split_reproduced"]
    if truth is not None and len(np.unique(truth)) > 1:
        S = len(tr["states"])
        m, _ = match(truth[ok], lab[ok], S)
        row["ari"] = round(ari(truth[ok], lab[ok]), 4)
        row["states"] = m
        apix = tmaps[0][1]
        cm = {}
        for s in m:
            p = run["maps"][s["cls"]] if s["cls"] < len(run.get("maps") or []) else ""
            p = os.path.join(run_dir, p) if p else ""
            if p and os.path.exists(p):
                v, ap = read_mrc(p)
                v = _fit_box(v, ap, tmaps[0][0].shape[0], apix)
                cm[s["state"]] = v
                s.update({f"mask_{k}": val for k, val in _fsc_in(v, tmaps[s["state"]][0], mask, apix).items()})
        if len(cm) == S:
            # the state's own difference in the mask: (class map - the classes' mean) vs (truth - the truths' mean),
            # each map low-passed to 8 A and scaled to sd 1 over the box; correlation over the mask's voxels (weighted)
            pops = np.asarray(tr["populations"], float)
            lp = {k: _lowpass(v, apix, 8.0) for k, v in cm.items()}
            lp = {k: v / v.std() for k, v in lp.items()}
            tl = [_lowpass(t[0], apix, 8.0) for t in tmaps]
            tl = [v / v.std() for v in tl]
            cmean = sum(pops[k] * lp[k] for k in range(S))
            tmean = sum(pops[k] * tl[k] for k in range(S))
            for s in m:
                dc, dt = (lp[s["state"]] - cmean) * mask, (tl[s["state"]] - tmean) * mask
                s["mask_diff_cc"] = round(float((dc * dt).sum() / max(np.sqrt((dc ** 2).sum() * (dt ** 2).sum()), 1e-30)), 4)
    elif truth is not None:
        row["ari"] = None                                    # null case: one state
        row["larger_class_share"] = round(float(sizes.max() / max(sizes.sum(), 1)), 4)
    if zlat is not None:
        row["latent"] = _latent_agreement(zlat, lab, K)
    return row


def _latent_agreement(z, lab, K, k_nn=20, seed=0):
    """How well a published latent space predicts the classes: held-out k-NN accuracy of the labels from z (half the
    particles train, half test) vs the share of the largest class; and the ARI of the labels with a K-component
    Gaussian mixture of z."""
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import KNeighborsClassifier
    ok = np.isfinite(z[:, 0]) & (lab >= 0)
    if ok.sum() < 1000:
        return None
    zz, ll = z[ok], lab[ok]
    rng = np.random.default_rng(seed)
    tr_ = rng.random(len(ll)) < 0.5
    knn = KNeighborsClassifier(k_nn).fit(zz[tr_], ll[tr_])
    acc = float((knn.predict(zz[~tr_]) == ll[~tr_]).mean())
    base = float(np.bincount(ll[~tr_]).max() / (~tr_).sum())
    g = GaussianMixture(K, random_state=seed, n_init=3).fit(zz)
    return dict(particles=int(ok.sum()), knn_accuracy=round(acc, 4), majority=round(base, 4),
                ari_vs_mixture=round(ari(g.predict(zz), ll), 4))


def cmd_score(a):
    tr = jload(os.path.join(a.case, "truth.json"))
    sp = os.path.join(a.case, "state.npy")
    truth = np.load(sp).astype(int) if os.path.exists(sp) else None
    mask = read_mrc(os.path.join(a.case, "mask.mrc"))[0]
    tmaps = [read_mrc(os.path.join(a.case, f"{s}.mrc")) for s in tr["states"]] if tr.get("states") else None
    zp = os.path.join(a.case, "cryodrgn_z.npy")
    zlat = np.load(zp) if os.path.exists(zp) else None
    rows = {}
    for rj in sorted(glob.glob(os.path.join(a.runs or os.path.join(a.case, "runs"), "*", "*", "run.json"))):
        d = os.path.dirname(rj)
        row = score_run(a.case, d, tr, truth, mask, tmaps, zlat)
        jsave(os.path.join(d, "score.json"), row)
        rows[(row["arm"], row["set"], row["seed"])] = (row, np.load(os.path.join(d, "labels.npy")))
    # half-set agreement: each half run vs the full run of the same arm (seed of the half run) on the same particles
    for (arm, st, seed), (row, lab) in rows.items():
        if st == "full":
            continue
        full = rows.get((arm, "full", seed))
        if full is None:
            continue
        fl = full[1]
        ok = (lab >= 0) & (fl >= 0)
        row["agree_full_ari"] = round(_ari0(fl[ok], lab[ok]), 4) if ok.sum() > 10 else None
        jsave(os.path.join(a.runs or os.path.join(a.case, "runs"), arm, f"{st}_s{seed}", "score.json"), row)
    for (arm, st, seed), (row, _) in sorted(rows.items()):
        print(arm, st, seed, row.get("ari"), row["class_sizes"], row.get("moved_after_it1"), row.get("agree_full_ari"),
              row.get("seconds"))


# ------------------------------------------------------------------------------------------------- RELION
def cmd_relion(a):
    """RELION Class3D at fixed poses with the focus mask: the GUI's defaults (T 4, 25 iterations, initial low-pass
    60 A, first iteration CC, flatten solvent, zero mask) plus --solvent_mask (the focus mask) and --skip_align; the
    set's consensus map (consensus_<set>.mrc) as reference. Run in the case folder."""
    tr = jload(os.path.join(a.case, "truth.json"))
    K = int(tr.get("k") or len(tr["states"]))
    star = dict(full="refined.star", h1="refined_h1.star", h2="refined_h2.star")[a.set]
    d = a.diameter or (280.0 if tr.get("case") == "e10076" else (360.0 if tr.get("case") == "e10180" else DIAMETER))
    cmd = (f"relion_refine --o {a.out}/run --i {star} --ref consensus_{a.set}.mrc --firstiter_cc --ini_high 60 "
           f"--dont_combine_weights_via_disc --pool 30 --pad 2 --ctf --iter 25 --tau2_fudge 4 "
           f"--particle_diameter {d:.0f} --K {K} --flatten_solvent --zero_mask --solvent_mask mask.mrc "
           f"--oversampling 1 --sym C1 --norm --scale --random_seed {a.seed + 1} --j {a.threads} --skip_align")
    print(cmd)


def cmd_relion_read(a):
    import re
    from celeris.star import read_star
    tr = jload(os.path.join(a.case, "truth.json"))
    K = int(tr.get("k") or len(tr["states"]))
    data = sorted(glob.glob(os.path.join(a.run, "run_it*_data.star")))
    last = data[-1]
    it = re.search(r"run_it(\d+)_data", last).group(1)

    def labels(path):
        p = read_star(path)["particles"]
        idx = np.array([int(str(s).split("@")[0]) - 1 for s in p["rlnImageName"]])
        lab = np.full(int(tr["n"]), -1, np.int64)
        lab[idx] = p["rlnClassNumber"].to_numpy(int) - 1
        return lab
    lab = labels(last)
    first = [d for d in data if re.search(r"run_it001_data", d)]
    moved = None
    if first:
        l1 = labels(first[0])
        ok = (l1 >= 0) & (lab >= 0)
        moved = round(float((l1[ok] != lab[ok]).mean()), 4)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "labels.npy"), lab)
    maps = []
    for k in range(K):
        src = os.path.join(a.run, f"run_it{it}_class{k + 1:03d}.mrc")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(a.out, f"class{k + 1:02d}.mrc"))
        maps.append(f"class{k + 1:02d}.mrc")
    tj = jload(os.path.join(a.run, "time.json"), {})
    jsave(os.path.join(a.out, "run.json"), dict(arm="relion_m", set=a.set, seed=a.seed, iterations=int(it),
                                                seconds=tj.get("seconds"), gpu=tj.get("host", "CPU"), maps=maps,
                                                moved_after_it1=moved))
    print(a.run, it, np.bincount(lab[lab >= 0], minlength=K), moved)


# ------------------------------------------------------------------------------------------------- collect
def cmd_collect(a):
    from public_record import public_arguments
    rows = []
    for d in a.dirs:
        for root, _, files in os.walk(d):
            if "score.json" in files:
                rows.append(jload(os.path.join(root, "score.json")))
    cases = {}
    for d in a.dirs:
        for tj in glob.glob(os.path.join(d, "**", "truth.json"), recursive=True):
            t = jload(tj)
            pe = jload(os.path.join(os.path.dirname(tj), "pose_error.json"))
            cases[t.get("case")] = dict({k: t.get(k) for k in ("states", "populations", "n", "k", "mask", "apix",
                                                                "oracle_accuracy_full", "oracle_accuracy_8a",
                                                                "oracle_recall_8a", "ssnr_at", "mask_volume_share",
                                                                "poses", "oracle_8a")}, pose_error=pe)
    groups = {}
    for r in rows:
        if r.get("set") == "full":
            groups.setdefault((r["case"], r["arm"]), []).append(r)
    summary = []
    for (case, arm), rs in sorted(groups.items()):
        s = dict(case=case, arm=arm, seeds=sorted(r["seed"] for r in rs))
        if rs[0].get("ari") is not None:
            v = np.array([r["ari"] for r in rs])
            s.update(ari_mean=round(float(v.mean()), 4), ari_min=round(float(v.min()), 4), ari_max=round(float(v.max()), 4))
            st = rs[0]["states"]
            mino = min(range(len(st)), key=lambda k: (st[k]["true"], k))
            s["minority_state"] = mino
            s["minority_recall"] = round(float(np.mean([r["states"][mino]["recall"] for r in rs])), 4)
            s["minority_precision"] = round(float(np.mean([r["states"][mino]["precision"] for r in rs])), 4)
            for key in ("mask_fsc05_a", "mask_fsc_20_8", "mask_diff_cc"):
                vals = [x.get(key) for r in rs for x in r["states"] if x.get(key) is not None]
                s[key + "_mean"] = round(float(np.mean(vals)), 3) if vals else None
        if rs[0].get("larger_class_share") is not None:
            s["larger_class_share"] = round(float(np.mean([r["larger_class_share"] for r in rs])), 4)
        s["min_class_share"] = round(float(min(r["min_class_share"] for r in rs)), 4)
        rep = [r["check_halves"].get("reproduced") for r in rs if r.get("check_halves")]
        s["check_halves_reproduced"] = rep or None
        mv = [r.get("moved_after_it1") for r in rs if r.get("moved_after_it1") is not None]
        s["moved_after_it1_mean"] = round(float(np.mean(mv)), 4) if mv else None
        secs = [r["seconds"] for r in rs if r.get("seconds") is not None]
        s["seconds_mean"] = round(float(np.mean(secs)), 1) if secs else None
        gs_ = sorted({str(r.get("gpu") or "?") for r in rs})       # one label per GPU model; several: named as mixed
        s["gpu"] = gs_[0] if len(gs_) == 1 else "mixed: " + " / ".join(gs_)
        hs = [r for r in rows if r["case"] == case and r["arm"] == arm and r.get("set") in ("h1", "h2")]
        if hs:
            ag = [r.get("agree_full_ari") for r in hs if r.get("agree_full_ari") is not None]
            s["half_agree_full_ari"] = round(float(np.mean(ag)), 4) if ag else None
            if hs[0].get("ari") is not None:
                s["half_ari_vs_truth"] = round(float(np.mean([r["ari"] for r in hs])), 4)
            ch = [r.get("check_halves") for r in rs if r.get("check_halves")]
        lt = [r.get("latent") for r in rs if r.get("latent")]
        if lt:
            s["latent_knn"] = round(float(np.mean([x["knn_accuracy"] for x in lt])), 4)
            s["latent_majority"] = round(float(np.mean([x["majority"] for x in lt])), 4)      # (each seed's own)
            s["latent_pairs"] = [(x["knn_accuracy"], x["majority"]) for x in lt]               # per seed: (kNN, majority)
            s["latent_ari_mixture"] = round(float(np.mean([x["ari_vs_mixture"] for x in lt])), 4)
        summary.append(s)
    rec = dict(arguments=public_arguments(dict(dirs=a.dirs)), cases=cases,
               rows=sorted(rows, key=lambda r: (r["case"], r["arm"], r.get("set", ""), r["seed"])), summary=summary)
    jsave(a.out, rec)
    for s in summary:
        print(json.dumps(s))


ARM_NAMES = dict(c3="Class3D, no mask", c3m="Class3D, mask + subtract", c3mn="Class3D, mask, no subtract",
                 c3mx="Class3D, mask + subtract, sym_expand D2", hr="HeteroRefine", hrm="HeteroRefine, mask",
                 hrc="HeteroRefine from the c3m classes, local (diagnosis)",
                 hrcm="HeteroRefine from the c3m classes, local, mask (diagnosis)",
                 fhr="HeteroRefine focused: focus_mask, priors, relax_sym, from c3mx / c3m",
                 fhr6="HeteroRefine focused (kept): + res_start 6 A, rescues 2, 4",
                 fhr6c="HeteroRefine focused (fhr6), half-set check in the focus mask",
                 fhr6d="HeteroRefine focused (fhr6) from a Class3D in the project (start partition's check)",
                 fhr7="HeteroRefine focused (fhr6's settings), with the review gate",
                 fhr7d="HeteroRefine focused (fhr7) from a Class3D in the project (start partition's check)",
                 fhr8="HeteroRefine focused (fhr6's settings), a later engine",
                 c3mv3="Class3D, mask + subtract, settings version 3",
                 m3d="Modes3D + ModeMaps clusters", relion_m="RELION Class3D, mask, skip_align")


def _f(v, fmt="{:.3f}"):
    return "-" if v is None else fmt.format(v)


def cmd_tables(a):
    """The record's tables as markdown (cases, then per case every arm)."""
    rec = jload(a.record)
    out = ["| case | states (populations) | oracle to 8 A, true poses: accuracy / ARI | oracle to 8 A, refined poses: "
           "accuracy / ARI | ... refined poses, any D2 copy | consensus res (A) | asymmetric state: median angle error, "
           "share at a wrong D2 copy |", "|---|---|--:|--:|--:|--:|---|"]
    for c, t in sorted(rec["cases"].items()):
        pe = t.get("pose_error") or {}
        st = pe.get("by_state") or {}
        asym = "; ".join(f"{t['states'][int(k)]}: {v['angle_median_deg']} deg, {v['share_d2_copy']:.3f}"
                         for k, v in st.items() if t.get("states") and t["states"][int(k)] != "full")
        pops = " / ".join(f"{s} {p:g}" for s, p in zip(t.get("states") or [], t.get("populations") or []))
        o = t.get("oracle_8a") or {}
        ot, orf, oc = o.get("true_poses") or {}, o.get("refined_poses") or {}, o.get("refined_poses_any_d2_copy") or {}
        out.append(f"| {c} | {pops} | {_f(ot.get('accuracy'))} / {_f(ot.get('ari'))} | "
                   f"{_f(orf.get('accuracy'))} / {_f(orf.get('ari'))} | {_f(oc.get('accuracy'))} / {_f(oc.get('ari'))} | "
                   f"{_f(pe.get('resolution_a'), '{}')} | {asym or '-'} |")
    out += ["", "| case | arm | ARI mean [min, max] | minority R / P | class maps in mask: state-difference cc / FSC 20-8 A "
            "| moved after it 1 | smallest class | half runs: ARI vs full / vs truth | check_halves reproduced | s (GPU) |",
            "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for s in rec["summary"]:
        if s.get("ari_mean") is not None:
            ari_ = f"{s['ari_mean']:.3f} [{s['ari_min']:.3f}, {s['ari_max']:.3f}]"
        elif s.get("larger_class_share") is not None:
            ari_ = f"larger class {s['larger_class_share']:.3f}"
        elif s.get("latent_knn") is not None:
            ari_ = f"kNN {s['latent_knn']:.3f} (majority {s['latent_majority']:.3f}), mix ARI {s['latent_ari_mixture']:.3f}"
            if s.get("latent_pairs"):
                ari_ += " [per seed kNN / majority " + ", ".join(f"{k:.3f} / {m:.3f}" for k, m in s["latent_pairs"]) + "]"
        else:
            ari_ = "-"
        rp = f"{s['minority_recall']:.3f} / {s['minority_precision']:.3f}" if s.get("minority_recall") is not None else "-"
        fs = f"{_f(s.get('mask_diff_cc_mean'))} / {_f(s.get('mask_fsc_20_8_mean'))}"
        hv = f"{_f(s.get('half_agree_full_ari'))} / {_f(s.get('half_ari_vs_truth'))}"
        ch = ", ".join(str(x) for x in s.get("check_halves_reproduced") or []) or "-"
        gpu = (s.get('gpu') or '').replace('NVIDIA ', '').replace(' Generation', '')
        out.append(f"| {s['case']} | {ARM_NAMES.get(s['arm'], s['arm'])} | {ari_} | {rp} | {fs} | "
                   f"{_f(s.get('moved_after_it1_mean'), '{:.3f}')} | {s['min_class_share']:.3f} | {hv} | {ch} | "
                   f"{_f(s.get('seconds_mean'), '{:.0f}')} ({gpu}) |")
    txt = "\n".join(out)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


DEV_CASES, HELD_CASES, REAL_CASES = ("d05", "d10", "o50", "h10", "h15", "c10"), ("o20", "h05", "d30", "n00"), \
    ("e10076", "e10180")
REPRO_ARI = 0.3          # n00: a split "reproduced" when the half runs (own consensus) agree with the full run at this ARI
MIN_SEEDS = 2            # acceptance and gate: every case needs this many distinct seeds (its reference arm too)


def cmd_accept(a):
    """Phase 2's acceptance (fixed before any result; hetero-twomask-2026-11.md) of arm a.arm from a record: per case
    the arm's ARI (mean, seeds) against the reference arm (c3mx; c3m for C1 / real cases) and the any-copy oracle; n00:
    the half runs' agreement with the full run below REPRO_ARI; e10180 (no labels): kNN accuracy from cryoDRGN's
    coordinates minus the largest class's share, against c3m's."""
    rec = jload(a.record)
    by = {(s["case"], s["arm"]): s for s in rec["summary"]}
    rows, ok_all = [], True
    for c in DEV_CASES + HELD_CASES + REAL_CASES:
        me = by.get((c, a.arm))
        sym = CASES.get(c, {}).get("sym", "D2") if c in CASES else "C1"
        refarm = "c3mx" if sym != "C1" else "c3m"
        ref = by.get((c, refarm))
        t = rec["cases"].get(c) or {}
        oc = ((t.get("oracle_8a") or {}).get("refined_poses_any_d2_copy") or {}).get("ari")
        r = dict(case=c, kind="development" if c in DEV_CASES else ("held out" if c in HELD_CASES else "real"),
                 reference=refarm, seconds=None if me is None else me.get("seconds_mean"))
        if me is None:
            r.update(verdict="missing")
            ok_all = False
            rows.append(r)
            continue
        few = [x for x in ((a.arm, me), (refarm, ref)) if x[1] is None or len(set(x[1].get("seeds") or [])) < MIN_SEEDS]
        if few:
            r.update(seeds={x[0]: sorted(set((x[1] or {}).get("seeds") or [])) for x in few},
                     verdict=f"fail (fewer than {MIN_SEEDS} distinct seeds)")
            ok_all = False
            rows.append(r)
            continue
        if c == "n00":
            agree = me.get("half_agree_full_ari")
            r.update(larger_class=me.get("larger_class_share"), half_agree=agree,
                     verdict="pass" if agree is not None and agree < REPRO_ARI else "fail")
        elif c == "e10180":
            g = lambda s: None if s is None or s.get("latent_knn") is None else s["latent_knn"] - s["latent_majority"]  # noqa: E731
            r.update(value=g(me), ref_value=g(ref), verdict="pass" if g(me) is not None and g(ref) is not None
                     and g(me) >= g(ref) else "fail")
        else:
            r.update(value=me.get("ari_mean"), value_min=me.get("ari_min"), value_max=me.get("ari_max"),
                     ref_value=None if ref is None else ref.get("ari_mean"), oracle_any_copy=oc)
            if c in DEV_CASES:
                good = ref is not None and oc is not None and me["ari_min"] > ref["ari_max"] and me["ari_min"] > oc
            else:
                good = ref is not None and me["ari_mean"] >= ref["ari_mean"]
            r["verdict"] = "pass" if good else "fail"
        ok_all &= r["verdict"] == "pass"
        rows.append(r)
    out = dict(arm=a.arm, rule="development: every seed above the reference arm's best seed and the any-copy oracle; "
                               "held out / e10076: mean not below the reference arm's; n00: half runs vs full run ARI < "
                               f"{REPRO_ARI}; e10180: kNN - majority not below c3m's", rows=rows, accepted=bool(ok_all))
    jsave(a.out, out) if a.out else None
    for r in rows:
        print(json.dumps(r))
    print("ACCEPTED" if ok_all else "NOT ACCEPTED")


GATE_MUST_REPRODUCE = ("d10", "h15", "c10", "e10076")       # (named by the request: reproduced where c3m is)
# the only cases allowed to read not measured, each with its reason; every other case - the null control n00 and the
# named two-state cases first - must be measured (a band and a verdict) or the gate fails
GATE_NOT_MEASURED_OK = {"e10076": "Nyquist 6.55 A: no shell beyond those compared with the shared starts"}


def _recorded_seed(d):
    """The seed a run recorded (its score.json, else its run.json), else None - never the folder's name alone."""
    for f in ("score.json", "run.json"):
        v = (jload(os.path.join(d, f)) or {}).get("seed") if os.path.exists(os.path.join(d, f)) else None
        if v is not None:
            return int(v)
    return None


def _replayed_verdict(sc):
    """split_reproduced by the focused HeteroRefine's last rule (not a job mode; the rule kept
    here, _split_verdict) from what the run recorded - its check (pairs, note) and class sizes."""
    ch = dict(sc.get("check_halves") or {})
    if not ch:
        return sc.get("split_reproduced")
    n_ = int(sc.get("n") or sum(sc.get("class_sizes") or []) or 0)
    return _split_verdict(ch, list(sc.get("class_sizes") or []), max(20, int(0.005 * n_)))


def _split_verdict(repro, particles, min_k: int, decoys=()):
    """None (not measured) without a check, without pairs or with symmetry registered, or when any class but a decoy
    ended with fewer than min_k particles; else whether at least min(2, pairs) classes reproduced."""
    if repro is None or not repro.get("pairs") or repro.get("symmetry_registered"):
        return None
    if [k + 1 for k, n_ in enumerate(particles) if k + 1 not in set(decoys) and n_ < min_k]:
        return None
    return bool(repro["reproduced"] >= min(2, len(repro["pairs"])))


def cmd_gate(a):
    """The focused HeteroRefine's half-set check as a gate (fixed before measuring; hetero-twomask-2026-11.md): per case
    and seed, the arm's split_reproduced (>= 2 classes with r >= 0.3 inside the focus mask, beyond every shell the
    shared start references were compared at), replayed by the current rule from the run's record. Pass: n00 not
    reproduced on every seed; every case whose focused Class3D (c3mv3; c3m for the real case: no c3mv3 there)
    reproduces on every seed reads reproduced on every seed, the four named cases among them. Every case must be
    measured (a band and a verdict on every seed) except those in GATE_NOT_MEASURED_OK, which must then read not
    measured; a gate with no case passing fails. Seeds: at least
    MIN_SEEDS distinct ones recorded by the arm's runs, and the reference arm's recorded seeds the same set."""
    rows, ok_all, not_measured = [], True, []
    for c in DEV_CASES + HELD_CASES + ("e10076",):
        arm_ = (getattr(a, "real_arm", "") or a.arm) if c in REAL_CASES else a.arm
        out = dict(case=c, arm=arm_, seeds=[])
        for d in sorted(glob.glob(os.path.join(a.data, c, "runs", arm_, "full_s*"))):
            if not os.path.exists(os.path.join(d, "score.json")):
                continue
            sc = jload(os.path.join(d, "score.json"))
            ch = sc.get("check_halves") or {}
            rep_ = _replayed_verdict(sc)
            out["seeds"].append(dict(seed=_recorded_seed(d), split_reproduced=rep_,
                                     stored=sc.get("split_reproduced"), no_band=bool(ch.get("no_band")) or (
                                         not ch.get("pairs") and "no band" in str(ch.get("note") or "")),
                                     r=[p_["r"] for p_ in ch.get("pairs") or []], band_a=ch.get("band_a"),
                                     coarse=(ch.get("coarse_band") or {}).get("r"), note=ch.get("note"),
                                     ari=sc.get("ari")))
        ref = "c3mv3" if os.path.isdir(os.path.join(a.data, c, "runs", "c3mv3")) else "c3m"
        rr, rseeds = [], []
        for d in sorted(glob.glob(os.path.join(a.data, c, "runs", ref, "full_s*"))):
            if not os.path.exists(os.path.join(d, "run.json")):
                continue
            rp = (jload(os.path.join(d, "run.json")) or {}).get("reproducibility") or {}
            rr.append(rp.get("reproduced"))
            rseeds.append(_recorded_seed(d))
        k = int(CASES.get(c, {}).get("k", 2)) if c in CASES else 5
        out.update(reference=ref, reference_reproduced=rr, reference_seeds=rseeds)
        want = False if c == "n00" else (True if rr and all((x or 0) >= min(2, k) for x in rr) else None)
        got = [s_["split_reproduced"] for s_ in out["seeds"]]
        seeds_ = [s_["seed"] for s_ in out["seeds"]]
        out["expected"] = want
        if not got:
            out["verdict"] = "missing"
        elif None in seeds_ or len(set(seeds_)) < MIN_SEEDS or len(set(seeds_)) != len(seeds_):
            out["verdict"] = f"fail (fewer than {MIN_SEEDS} distinct recorded seeds)"
        elif c != "n00" and (None in rseeds or len(set(rseeds)) != len(rseeds) or set(rseeds) != set(seeds_)):
            out["verdict"] = "fail (the reference arm's recorded seeds are not distinct or not the arm's)"
        elif any(g is None for g in got):
            if c in GATE_NOT_MEASURED_OK and all(g is None for g in got):
                out["verdict"] = f"not measured (listed exception: {GATE_NOT_MEASURED_OK[c]})"
                not_measured.append(c)
            else:
                out["verdict"] = "fail (not measured: " + "; ".join(
                    sorted({str(s_["note"] or "no verdict") for s_ in out["seeds"] if s_["split_reproduced"] is None})) + ")"
        elif c in GATE_MUST_REPRODUCE and want is not True:
            out["verdict"] = "fail (named case without a focused Class3D reproduced on every seed)"
        elif want is None:
            out["verdict"] = "not judged (the focused Class3D does not reproduce either)"
        else:
            out["verdict"] = "pass" if all(g is want for g in got) else "fail"
        ok_all &= out["verdict"] == "pass" or out["verdict"].startswith(("not judged", "not measured (listed"))
        rows.append(out)
    ok_all &= any(r_["verdict"] == "pass" for r_ in rows)      # (nothing measured is no pass)
    res = dict(arm=a.arm, real_arm=getattr(a, "real_arm", "") or a.arm, rows=rows, passed=bool(ok_all),
               not_measured=not_measured)
    if a.out:
        jsave(a.out, res)
    for r in rows:
        print(json.dumps(r))
    print(("GATE PASSED" if ok_all else "GATE FAILED")
          + (f" (not measured, no band of their own: {', '.join(not_measured)})" if not_measured else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("real"); p.add_argument("project"); p.add_argument("out")
    p.add_argument("--particles", default="4"); p.add_argument("--reference", default="5"); p.add_argument("--gpus", default="0")
    p = sub.add_parser("maps"); p.add_argument("model"); p.add_argument("fitted"); p.add_argument("real"); p.add_argument("out")
    p = sub.add_parser("maps_c1"); p.add_argument("model"); p.add_argument("out")
    p = sub.add_parser("simulate"); p.add_argument("maps"); p.add_argument("real"); p.add_argument("out")
    p.add_argument("--case", required=True); p.add_argument("--n", type=int, default=50000); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("consensus"); p.add_argument("case"); p.add_argument("root"); p.add_argument("--gpus", default="0")
    p = sub.add_parser("oracle"); p.add_argument("case")
    p = sub.add_parser("oracle_ladder"); p.add_argument("case"); p.add_argument("--steps", default=",".join(str(x) for x in LADDER_STEPS))
    p.add_argument("--n", type=int, default=0); p.add_argument("--batch", type=int, default=100)
    p.add_argument("--rot-chunk", type=int, default=25); p.add_argument("--out", default="")
    p = sub.add_parser("e10076"); p.add_argument("src"); p.add_argument("out")
    p = sub.add_parser("e10180"); p.add_argument("star"); p.add_argument("mask"); p.add_argument("cryodrgn"); p.add_argument("out")
    p.add_argument("--zfile", required=True); p.add_argument("--box", type=int, default=160); p.add_argument("--apix", type=float, default=1.7)
    p.add_argument("--k", type=int, default=3); p.add_argument("--filtered", type=int, default=1)
    p = sub.add_parser("arms"); p.add_argument("case"); p.add_argument("root"); p.add_argument("--arms", default="c3,c3m,c3mn,m3d")
    p.add_argument("--seeds", default="0,1"); p.add_argument("--halves", type=int, default=0); p.add_argument("--half-seed", default="0")
    p.add_argument("--gpus", default="0"); p.add_argument("--diameter", type=float, default=0.0); p.add_argument("--extra", default="{}")
    p.add_argument("--sets", default=""); p.add_argument("--rpkw", default="{}")
    p = sub.add_parser("score"); p.add_argument("case"); p.add_argument("--runs", default="")
    p = sub.add_parser("relion"); p.add_argument("case"); p.add_argument("out"); p.add_argument("--set", default="full")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--threads", type=int, default=12); p.add_argument("--diameter", type=float, default=0.0)
    p = sub.add_parser("relion_read"); p.add_argument("case"); p.add_argument("run"); p.add_argument("out")
    p.add_argument("--set", default="full"); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("collect"); p.add_argument("dirs", nargs="+"); p.add_argument("--out", required=True)
    p = sub.add_parser("tables"); p.add_argument("record"); p.add_argument("--out", default="")
    p = sub.add_parser("accept"); p.add_argument("record"); p.add_argument("--arm", default="fhr6"); p.add_argument("--out", default="")
    p = sub.add_parser("gate"); p.add_argument("data"); p.add_argument("--arm", default="fhr8"); p.add_argument("--out", default="")
    p.add_argument("--real-arm", default="", help="the arm read for the real case (e.g. fhr7d: its Class3D in the project)")
    a = ap.parse_args(argv)
    dict(real=cmd_real, maps=cmd_maps, maps_c1=cmd_maps_c1, simulate=cmd_simulate, consensus=cmd_consensus, oracle=cmd_oracle, oracle_ladder=cmd_oracle_ladder, e10076=cmd_e10076,
         e10180=cmd_e10180, arms=cmd_arms, score=cmd_score, relion=cmd_relion, relion_read=cmd_relion_read,
         collect=cmd_collect, tables=cmd_tables, accept=cmd_accept, gate=cmd_gate)[a.cmd](a)


if __name__ == "__main__":
    main()

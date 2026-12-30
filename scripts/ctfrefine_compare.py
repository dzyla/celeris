# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine against cryoSPARC's CTF refinement and RELION's CtfRefine at one set of poses
(records/benchmarks/ctfrefine-vs-others.md; protocol there).

Every arm is a set of the SAME particles at the SAME poses and half sets, differing only in its CTF: R0 the start as
imported, RX Celeris CtfRefine (defaults) on it, RC cryoSPARC's CTF (a .cs written by its CTF refinement, or a star made
from one by `star`), RR RELION CtfRefine's output star, R0s the start exported and imported back (the control of that
path). Each arm is reconstructed at the common poses (and optionally refined by one Refine3D of identical settings) and
scored against a model docked once into R0's map, in R0's mask (map-model FSC band means; half-map FSC in that mask).

    # a synthetic set with planted beam tilt, trefoil, anisotropic magnification and defocus errors
    python scripts/ctfrefine_compare.py sim OUT [--n 6000 --mics 60 --noise 3]
    # a RELION star of a cryoSPARC refinement's poses (+ its CTF) joined to the star its particles were imported from
    python scripts/ctfrefine_compare.py star --cs POSES.cs [--ctf-cs CTF.cs] --star IMPORTED.star --root PROJECT \
        --out start.star [--ctf-out cs.star]
    # the Celeris arms (case file: see CASE_KEYS); then the RELION arm; then the imported arms again; then scores
    python scripts/ctfrefine_compare.py arms CASE.json
    python scripts/ctfrefine_compare.py relion CASE.json
    python scripts/ctfrefine_compare.py score CASE.json [--refine]
    python scripts/ctfrefine_compare.py collect CASE.json ... --out records/data/ctfrefine-vs-others.json

The case file (private: it names local paths) holds name, root (the Celeris project made for it), work, start (a .cs
or .star with poses), cryosparc (optional: a .cs or .star with the other program's CTF), particle_a, invert, sym,
model, bands ["lo,hi", ...], relion_bin, threads, truth (sim's truth.json for a synthetic case), refine (Refine3D
settings for --refine); optional start_job (an existing refinement of the project `root` as the common start, in
place of start: no import, export control or other programs' arms), ctf_label, ctf_settings, ctf_variants (label, settings, patch, from: a refinement
label, second: the label of an earlier CtfRefine arm - this arm then fits on top of it, against its particles
reconstructed at the common poses with its correction), extra_arms, context.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

CASE_KEYS = ("name", "root", "work", "start", "cryosparc", "particle_a", "invert", "sym", "model", "bands",
             "relion_bin", "threads", "truth", "refine")


def log(*a):
    print(*a, flush=True)


def load_case(path):
    with open(path, encoding="utf-8") as fh:
        c = json.load(fh)
    os.makedirs(c["work"], exist_ok=True)
    return c


# ------------------------------------------------------------------------------------------------ synthetic data
def cmd_sim(a):
    """Particles of a synthetic atom map (no symmetry) on `mics` micrographs, CTF with the true per-particle defocus,
    the planted optics in Celeris's image model (optics.py: m(k) = sin(chi(k)) exp(i odd(k)) V(A^T M k)), white noise.
    Writes sim.mrcs, nominal.star (the micrographs' nominal defocus, no optics, true poses and halves), truth.mrc and
    truth.json (planted optics, per-particle true defocus)."""
    import mrcfile
    import pandas as pd
    import torch
    from celeris import abinitio as ab
    from celeris import optics as op
    from celeris.engine import TWO_PI, Optics
    from celeris.star import write_star
    os.makedirs(a.out, exist_ok=True)
    B, apix, N, M_ = a.box, a.apix, a.n, a.mics
    O = Optics(300.0, 2.7, 0.1)
    s_max = 1 / 3.0
    from celeris import gpu
    dev = gpu.default()
    g = np.random.default_rng(a.seed)
    # map: atoms in an asymmetric ellipsoid
    r = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    vol = torch.zeros(B, B, B)
    pts = g.uniform(-1, 1, (20000, 3))
    pts = pts[(pts ** 2).sum(1) < 1][:a.atoms] * (0.36 * B) * np.array([1.0, 0.75, 0.55])
    for cx, cy, cz in pts:
        i, j, k = int(round(cz)) + B // 2, int(round(cy)) + B // 2, int(round(cx)) + B // 2
        w = (slice(i - 4, i + 5), slice(j - 4, j + 5), slice(k - 4, k + 5))
        vol[w] += torch.exp(-((x[w] - cx) ** 2 + (y[w] - cy) ** 2 + (z[w] - cz) ** 2) / (2 * 0.7 ** 2))
    mrcfile.new(os.path.join(a.out, "truth.mrc"), vol.numpy(), overwrite=True).close()
    with mrcfile.open(os.path.join(a.out, "truth.mrc"), "r+") as f:
        f.voxel_size = apix
    # planted optics (Celeris convention: odd rad at s_max; mag samples the projection at M k)
    lam, cs = O.wavelength, O.cs_mm * 1e7
    coma = 2 * math.pi * cs * lam ** 2 * s_max ** 3              # rad at s_max per rad of beam tilt
    tilt = np.array(a.tilt_mrad) * 1e-3
    th = math.radians(a.aniso_axis_deg)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    M = R @ np.diag([1 + a.aniso_pct / 200, 1 - a.aniso_pct / 200]) @ R.T
    fit = op.OpticsFit(mag=M.tolist(), odd=[[0.0, 0.0, coma * tilt[0], coma * tilt[1], a.trefoil[0], a.trefoil[1]]],
                       even=[0.0] * 8, s_max=s_max)
    # poses, halves, micrographs, defocus
    gt = torch.Generator().manual_seed(a.seed)
    A = ab.euler_to_matrix(torch.rand(N, generator=gt) * 360,
                           torch.rad2deg(torch.arccos(torch.rand(N, generator=gt) * 2 - 1)),
                           torch.rand(N, generator=gt) * 360).float()
    rot, tlt, psi = (v.numpy().astype(float) for v in ab.matrix_to_euler(A))
    t = (torch.rand(N, 2, generator=gt) - 0.5) * 6
    mic = np.arange(N) * M_ // N
    nominal = g.uniform(8000, 22000, M_)
    e_mic = g.normal(0, a.mic_sd, M_)
    grad = g.normal(0, a.plane_sd, (M_, 2))                       # A of defocus per micrograph half-width
    # positions on a jittered grid per micrograph (no two closer than ImportParticles' duplicate distance)
    per = np.bincount(mic, minlength=M_)
    side = int(math.ceil(math.sqrt(per.max())))
    xy = np.zeros((N, 2))
    for m in range(M_):
        r_ = np.flatnonzero(mic == m)
        cell = g.permutation(side * side)[:len(r_)]
        xy[r_] = (np.stack([cell % side, cell // side], 1) + 0.5) * (4096 / side) + g.uniform(-60, 60, (len(r_), 2))
    plane = (grad[mic] * (xy / 2048 - 1)).sum(1)
    e_part = g.normal(0, a.part_sd, N)
    true_df = nominal[mic] + e_mic[mic] + plane + e_part
    astig, ang = 250.0, g.uniform(0, 180, M_)
    ctfp = torch.zeros(N, 6)
    ctfp[:, 0] = torch.as_tensor(true_df + astig, dtype=torch.float32)
    ctfp[:, 1] = torch.as_tensor(true_df - astig, dtype=torch.float32)
    ctfp[:, 2] = torch.as_tensor(ang[mic], dtype=torch.float32)
    ctfp[:, 5] = 1.0
    # images: formed in a box pad x B (the CTF's delocalised fringes reach past the particle box) and cut to B, as
    # particles cut from a micrograph (pad 1: periodic images, the fringes wrapped into the box)
    Bs = B * a.pad
    vp = torch.zeros(Bs, Bs, Bs)
    c0 = Bs // 2 - B // 2
    vp[c0:c0 + B, c0:c0 + B, c0:c0 + B] = vol
    V = ab.Volume(Bs, dev)
    V.set_real(vp.to(dev))
    box_a = Bs * apix
    fy = torch.fft.fftfreq(Bs, d=1.0 / Bs, device=dev)
    fx = torch.arange(Bs // 2 + 1, device=dev, dtype=torch.float32)
    kx, ky = fx[None, :].expand(Bs, -1).reshape(-1), fy[:, None].expand(-1, Bs // 2 + 1).reshape(-1)
    s = torch.sqrt(kx ** 2 + ky ** 2) / box_a
    u, ang_k = s / s_max, torch.atan2(ky, kx)
    odd = torch.exp(1j * fit.odd_phase(u, ang_k, 0, applied=True))
    bfac = torch.exp(-a.bfactor / 4 * s ** 2)
    out = np.zeros((N, B, B), np.float32)
    for i in range(0, N, 128):
        j = min(i + 128, N)
        V.mag = torch.tensor(fit.mag, device=dev, dtype=torch.float32)
        P = V.project(A[i:j].to(dev)).reshape(j - i, -1)
        V.mag = None
        chi, env = op.ctf_phase(ctfp[i:j].to(dev), O, kx, ky, box_a)
        tt = t[i:j].to(dev)
        e = torch.exp(-1j * TWO_PI / box_a * (kx * tt[:, 0, None] + ky * tt[:, 1, None]))
        X = (P * env * bfac * torch.sin(chi) * odd * e).reshape(j - i, Bs, -1)
        out[i:j] = torch.fft.irfft2(X, s=(Bs, Bs), norm="forward")[:, c0:c0 + B, c0:c0 + B].cpu().numpy()
    sd = float(out.std())
    out += g.normal(0, a.noise * sd, out.shape).astype(np.float32)
    from celeris.particlestore import write_stack
    write_stack(os.path.join(a.out, "sim.mrcs"), out, apix, "mrcs", "float32")
    optics = pd.DataFrame([dict(rlnOpticsGroupName="opticsGroup1", rlnOpticsGroup=1,
                                rlnMicrographOriginalPixelSize=apix, rlnVoltage=O.voltage_kv,
                                rlnSphericalAberration=O.cs_mm, rlnAmplitudeContrast=O.q0, rlnImagePixelSize=apix,
                                rlnImageSize=B, rlnImageDimensionality=2, rlnCtfDataAreCtfPremultiplied=0)])
    half = g.permutation(np.arange(N) % 2) + 1
    part = pd.DataFrame(dict(rlnCoordinateX=xy[:, 0], rlnCoordinateY=xy[:, 1],
                             rlnImageName=[f"{i + 1:06d}@{os.path.abspath(os.path.join(a.out, 'sim.mrcs'))}"
                                           for i in range(N)],
                             rlnMicrographName=[f"mic{m:03d}.mrc" for m in mic], rlnOpticsGroup=1,
                             rlnDefocusU=nominal[mic] + astig, rlnDefocusV=nominal[mic] - astig,
                             rlnDefocusAngle=ang[mic], rlnAngleRot=rot, rlnAngleTilt=tlt, rlnAnglePsi=psi,
                             rlnOriginXAngst=-t[:, 0].numpy(), rlnOriginYAngst=-t[:, 1].numpy(),
                             rlnRandomSubset=half))
    write_star(os.path.join(a.out, "nominal.star"), dict(optics=optics, particles=part))
    truth = dict(fit=fit.to_json(), tilt_mrad=list(a.tilt_mrad), trefoil_rad=list(a.trefoil), aniso_pct=a.aniso_pct,
                 aniso_axis_deg=a.aniso_axis_deg, mag=M.tolist(), true_defocus=true_df.round(2).tolist(),
                 nominal_defocus=nominal[mic].round(2).tolist(), micrograph=mic.tolist(),
                 sd=dict(mic=a.mic_sd, plane=a.plane_sd, part=a.part_sd), noise=a.noise, box=B, apix=apix, n=N,
                 mics=M_, seed=a.seed, bfactor=a.bfactor, pad=a.pad)
    with open(os.path.join(a.out, "truth.json"), "w") as fh:
        json.dump(truth, fh)
    log(f"simulated {N} particles on {M_} micrographs, box {B} at {apix} A/px, noise {a.noise} x signal sd")


# ------------------------------------------------------------------------------------- stars from cryoSPARC .cs
UID_PREFIX = re.compile(r"^\d{21}_")


def cmd_star(a):
    """start.star: the particles of the star they were imported into cryoSPARC from (micrographs, coordinates, CTF),
    with the poses and half sets of a cryoSPARC refinement (POSES.cs), images named by absolute path under ROOT;
    --ctf-out: the same with the CTF of CTF.cs (per-particle defocus, its exposure groups' fitted optics as RELION
    columns, sources.CryosparcSource / optics.relion_row_from_cryosparc)."""
    from celeris.sources import CryosparcSource
    from celeris.star import read_star, write_star
    blocks = read_star(a.star)
    df = blocks["particles"].copy()
    key = [f"{os.path.basename(n.split('@', 1)[1])}#{int(n.split('@', 1)[0])}" for n in df["rlnImageName"]]
    row_of = {k: i for i, k in enumerate(key)}

    def keys(src):
        return [f"{UID_PREFIX.sub('', os.path.basename(src.file_list[f]))}#{int(s) + 1}"
                for f, s in zip(src.file_idx, src.slices)]
    sp = CryosparcSource(a.cs, project_dir=a.cs_root or None)
    ps = sp.poses()
    kp = keys(sp)
    keep = np.ones(len(kp), bool)
    if a.ctf_cs:                                    # (the particles both refinements kept)
        sc = CryosparcSource(a.ctf_cs, project_dir=a.cs_root or None)
        at = {k: i for i, k in enumerate(keys(sc))}
        keep = np.array([k in at for k in kp])
    kp = [k for k, ok in zip(kp, keep) if ok]
    rows = np.array([row_of[k] for k in kp])
    out = df.iloc[rows].reset_index(drop=True)
    out["rlnImageName"] = [f"{n.split('@', 1)[0]}@{os.path.abspath(os.path.join(a.root, n.split('@', 1)[1]))}"
                           for n in out["rlnImageName"]]
    out["rlnAngleRot"], out["rlnAngleTilt"], out["rlnAnglePsi"] = ps["rot"][keep], ps["tilt"][keep], ps["psi"][keep]
    out["rlnOriginXAngst"], out["rlnOriginYAngst"] = -ps["shift_x_a"][keep], -ps["shift_y_a"][keep]
    out["rlnRandomSubset"] = ps["half"][keep] + 1
    write_star(a.out, dict(optics=blocks["optics"], particles=out))
    log(f"{os.path.basename(a.out)}: {len(out)} of {len(df)} particles with the poses of the .cs ({int((~keep).sum())} not in both)")
    if a.ctf_cs:
        idx = np.array([at[k] for k in kp])
        o2 = out.copy()
        o2["rlnDefocusU"], o2["rlnDefocusV"], o2["rlnDefocusAngle"] = (sc.ctf[idx, 0], sc.ctf[idx, 1],
                                                                        sc.ctf[idx, 2])
        opt = sc._extra_blocks["optics"].copy()
        base = blocks["optics"].iloc[0].to_dict()
        for k in ("rlnMicrographOriginalPixelSize", "rlnMicrographPixelSize", "rlnImagePixelSize", "rlnImageSize"):
            if k in base:
                opt[k] = base[k]
        o2["rlnOpticsGroup"] = sc.optics_group[idx]
        write_star(a.ctf_out, dict(optics=opt, particles=o2))
        log(f"{os.path.basename(a.ctf_out)}: defocus change median {np.median(np.abs(o2['rlnDefocusU'] - out['rlnDefocusU'])):.1f} A; "
            f"optics {opt.drop(columns=[c for c in opt.columns if not c.startswith(('rlnBeam', 'rlnOdd', 'rlnEven', 'rlnMag'))]).to_dict('records')}")


# ------------------------------------------------------------------------------------------------ Celeris arms
def _job(P, label):
    df = P.jobs(status="finished")
    hit = df[df["label"] == label]
    return P.job(int(hit["id"].iloc[-1])) if len(hit) else None


def _parts(P, imp):
    """The particles job (number) an ImportParticles job made."""
    return P.job(imp.summary["particles_job"]).id


def _import(P, case, path, label):
    j = _job(P, label)
    if j is None:
        j = P.import_particles(path=path, particle_a=float(case["particle_a"]), invert=case.get("invert", "auto"),
                               sym=case.get("sym", "C1"), relion_optics="apply", label=label, inline=True, log=True)
    return j


def _reconstruct(P, particles, poses, label, sym):
    j = _job(P, label)
    if j is None:
        j = P.reconstruct(particles=particles, poses=poses, sym=sym, label=label, inline=True, log=True,
                          sharpen=False)
    return j


def _start_refine(case, imp, rec):
    """A Refine3D job at the import's poses and half sets with the reconstruction's maps (what CtfRefine and Refine3D
    take as a refinement; cf. scripts/cryosparc_optics_blackbox.py)."""
    import shutil
    from celeris.project import Project
    prj = Project(case["root"])
    df = prj.jobs()
    hit = df[(df["label"] == "start") & (df["status"] == "finished")]
    if len(hit):
        return prj.job(int(hit["id"].iloc[-1]))
    s = prj.summary_of(prj.job(imp.id))
    ext = prj.job(s["particles_job"])
    t = prj.table(prj.job(imp.id), "particles").read()
    p = prj.particles(ext)
    mv = dict(zip(p["uid"].to_numpy(np.int64), p["movie_id"].to_numpy(np.int64)))
    uid = np.asarray(t["uid"], np.int64)
    rj = prj.new_job("Refine3D", dict(particles=ext.id, sym=case.get("sym", "C1")), [ext], "start")
    prj.table(rj, "particles").write(dict(uid=uid, rot=t["rot"], tilt=t["tilt"], psi=t["psi"], shift_x_a=t["shift_x_a"],
                                          shift_y_a=t["shift_y_a"], half=np.asarray(t["half"]).astype(np.uint8),
                                          fit=np.ones(len(uid), np.float32), used=np.ones(len(uid), bool)),
                                     np.array([mv[u] for u in uid]))
    rec_j = prj.job(rec.id)
    for nm in ("mask.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "map.mrc", "map_nomask.mrc"):
        hit = rec_j.find(nm)                       # (by its exact name: a "*mask.mrc" pattern also finds map_nomask)
        if hit:
            shutil.copy(hit, rj.out(nm))
    rs = prj.summary_of(rec_j)
    prj.set_status(rj, "finished", dict(resolution_a=rs["resolution_a"], fsc_solvent=rs.get("fsc_solvent"),
                                        box=rs.get("box"), apix=rs.get("apix"), sym=case.get("sym", "C1")))
    return prj.job(rj.id)


def _fake_refine(case, parts_id, poses, rec, label):
    """A Refine3D job holding the particles of job `parts_id` at the poses, half sets and particle scales of refinement
    `poses`, with the maps of Reconstruct `rec` (a second CtfRefine pass: the first pass's particles reconstructed at
    the common poses with its correction, as the reference of the second). The `second` variant's `from` must be the
    first pass's (its poses and half sets)."""
    import shutil
    from celeris.project import Project
    prj = Project(case["root"])
    df = prj.jobs()
    hit = df[(df["label"] == label) & (df["status"] == "finished")]
    if len(hit):
        return prj.job(int(hit["id"].iloc[-1]))
    pj = prj.job(parts_id)
    t = prj.table(prj.job(poses.id), "particles").read()
    p = prj.particles(pj)
    mv = dict(zip(p["uid"].to_numpy(np.int64), p["movie_id"].to_numpy(np.int64)))
    uid = np.asarray(t["uid"], np.int64)
    keep = np.array([u in mv for u in uid])
    rj = prj.new_job("Refine3D", dict(particles=pj.id, sym=case.get("sym", "C1")), [pj], label)
    cols = {k: np.asarray(t[k])[keep] for k in ("rot", "tilt", "psi", "shift_x_a", "shift_y_a")}
    for k in ("scale", "copy", "fit"):             # (the per-particle scales Reconstruct weights by, symmetry copies
        if k in t:                                 # and their scores, which pick a copy's pose: as the first pass's
            cols[k] = np.asarray(t[k])[keep]       # reconstruction at `poses` had them)
    prj.table(rj, "particles").write(dict(uid=uid[keep], **cols, half=np.asarray(t["half"])[keep].astype(np.uint8),
                                          **({} if "fit" in cols else {"fit": np.ones(int(keep.sum()), np.float32)}),
                                          used=np.ones(int(keep.sum()), bool)),
                                     np.array([mv[u] for u in uid[keep]]))
    rec_j = prj.job(rec.id)
    for nm in ("mask.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "map.mrc", "map_nomask.mrc"):
        f = rec_j.find(nm)                         # (by its exact name: a "*mask.mrc" pattern also finds map_nomask)
        if f:
            shutil.copy(f, rj.out(nm))
    rs = prj.summary_of(rec_j)
    prj.set_status(rj, "finished", dict(resolution_a=rs["resolution_a"], fsc_solvent=rs.get("fsc_solvent"),
                                        box=rs.get("box"), apix=rs.get("apix"), sym=case.get("sym", "C1")))
    return prj.job(rj.id)


def _other_arms(P, case, st, sym):
    """R0s (the start exported and imported back), the other programs' arms and the extra arms."""
    star0 = os.path.join(case["work"], "start_export.star")
    if not os.path.exists(star0):
        from celeris import export as ex
        from celeris.project import Project
        prj = Project(case["root"])
        out = ex.export(prj, prj.job(st.id), "relion")
        import shutil
        shutil.copy(out, star0)
    imp0s = _import(P, case, star0, "imp0s")
    _reconstruct(P, _parts(P, imp0s), imp0s.id, "rec_0s", sym)
    if case.get("cryosparc"):
        imc = _import(P, case, case["cryosparc"], "imp_cs")
        _reconstruct(P, _parts(P, imc), imc.id, "rec_cs", sym)
    rel = os.path.join(case["work"], "relion", "pass3", "particles_ctf_refine.star")
    if os.path.exists(rel):
        imr = _import(P, case, rel, "imp_rel")
        _reconstruct(P, _parts(P, imr), imr.id, "rec_rel", sym)
    for extra in case.get("extra_arms", []):       # (diagnostic arms: label, star / .cs)
        im = _import(P, case, extra["path"], f"imp_{extra['label']}")
        _reconstruct(P, _parts(P, im), im.id, f"rec_{extra['label']}", sym)


def cmd_arms(a):
    import celeris as cel
    case = load_case(a.case)
    P = cel.open(case["root"], create=True)
    sym = case.get("sym", "C1")
    t0 = time.time()
    if case.get("start_job"):                       # (an existing refinement of the project as the common start)
        from celeris.project import Project
        st = P.job(case["start_job"])                # (a job number or label)
        from celeris.jobinputs import images_of
        prj_ = Project(case["root"])
        _reconstruct(P, images_of(prj_, prj_.job(st.id)).id, st.id, "rec0", sym)
    else:
        imp0 = _import(P, case, case["start"], "imp0")
        ext0 = _parts(P, imp0)
        rec0 = _reconstruct(P, ext0, imp0.id, "rec0", sym)
        st = _start_refine(case, imp0, rec0)
    cl = ctf_label(case)
    ctf = _job(P, cl)
    if ctf is None:
        ctf = P.ctf_refine(refine=st.id, label=cl, inline=True, log=True, **case.get("ctf_settings", {}))
    _reconstruct(P, ctf.id, st.id, f"rec_{cl}", sym)
    if not case.get("start_job"):                   # (with start_job: no export / import control, other programs'
        _other_arms(P, case, st, sym)              # arms or extra arms)
    for v in case.get("ctf_variants", []):           # (diagnostic CtfRefine variants: label, settings, patch, from)
        src = _job(P, v["from"]) if v.get("from") else st          # (from: a refinement of this project instead)
        if src is None:
            log(f"{v['label']}: {v['from']} not there yet: skipped")
            continue
        if v.get("second"):                          # (a second pass on top of CtfRefine `second`, against its
            first, rec_f = _job(P, v["second"]), _job(P, f"rec_{v['second']}")     # particles' reconstruction)
            if first is None or rec_f is None:
                log(f"{v['label']}: {v['second']} not there yet: skipped")
                continue
            src = _fake_refine(case, first.id, src, rec_f, f"start_{v['label']}")
        cv = _job(P, v["label"])
        if cv is None:
            with _patched(v.get("patch"), case):
                cv = P.ctf_refine(refine=src.id, label=v["label"], inline=True, log=True,
                                  **{**case.get("ctf_settings", {}), **v.get("settings", {})})
        _reconstruct(P, cv.id, src.id, f"rec_{v['label']}", sym)
    log(f"arms done in {time.time() - t0:.0f} s")


class _patched:
    """Diagnostic patches of the optics fit for one CtfRefine run: mag_det1 = the fitted magnification without its
    isotropic part (M / sqrt(det M)) after every magnification stage; truth = every optics fit replaced by the
    simulated set's planted optics (odd terms and magnification; the defocus search and corrections are CtfRefine's)."""

    def __init__(self, name, case=None):
        self.name, self.case = name, case

    def __enter__(self):
        from celeris import optics as op
        self.op, self.orig, self.orig_ro = op, op.fit_mag, op.refine_optics
        if self.name == "truth" or str(self.name).startswith(("fit:", "truth_coma:", "truth_mag:")):
            tr = json.load(open(self.case["truth"]))
            tf = dict(tr["fit"], odd=[list(tr["fit"]["odd"][0])], mag=tr["mag"])
            if str(self.name).startswith("fit:"):                 # an OpticsFit's JSON (odd at its s_max, mag)
                tf = json.load(open(self.name[4:]))
            elif str(self.name).startswith("truth_coma:"):        # the planted optics with the odd terms scaled
                tf["odd"] = [[float(c) * float(self.name.split(":")[1]) for c in tf["odd"][0]]]
            elif str(self.name).startswith("truth_mag:"):         # the planted optics with the anisotropy scaled
                Mt = np.asarray(tf["mag"], float)
                tf["mag"] = (np.eye(2) + float(self.name.split(":")[1]) * (Mt - np.eye(2))).tolist()

            def refine_optics(d, *aa, **kw):
                f = self.orig_ro(d, *aa, **kw)
                r = f.s_max / tf["s_max"]
                odd = [float(c) * r ** k for c, k in zip(tf["odd"][0], (1, 1, 3, 3, 3, 3))]
                f.odd = [odd + [0.0] * (len(f.odd[0]) - len(odd)) for _ in f.odd]
                f.mag = [list(map(float, row)) for row in tf["mag"]]
                f.even = [0.0] * len(f.even)
                return f
            op.refine_optics = refine_optics
            return self
        if self.name == "mag_det1":
            def fit_mag(d, fit, *aa, **kw):
                f = self.orig(d, fit, *aa, **kw)
                M = np.asarray(f.mag, float)
                f.mag = (M / math.sqrt(abs(np.linalg.det(M)))).tolist()
                return f
            op.fit_mag = fit_mag
        elif self.name:
            raise ValueError(f"unknown patch {self.name}")
        return self

    def __exit__(self, *exc):
        self.op.fit_mag, self.op.refine_optics = self.orig, self.orig_ro
        return False


# ------------------------------------------------------------------------------------------------ RELION arm
def cmd_relion(a):
    """RELION 5 CtfRefine on the start's export, as its tutorial runs it (three passes on the same reference):
    anisotropic magnification; beam tilt + trefoil + 4th-order aberrations; per-particle defocus with per-micrograph
    astigmatism. Reference: relion_reconstruct of each half of the export, relion_postprocess in R0's mask."""
    import mrcfile
    case = load_case(a.case)
    rb = case["relion_bin"]
    j = str(case.get("threads", 8))
    w = os.path.join(case["work"], "relion")
    os.makedirs(w, exist_ok=True)
    star0 = os.path.join(case["work"], "start_export.star")

    def run(*args, **kw):
        t0 = time.time()
        log("+", " ".join(str(x) for x in args))
        subprocess.run([os.path.join(rb, args[0])] + [str(x) for x in args[1:]], check=True, cwd=w, **kw)
        log(f"  ({time.time() - t0:.0f} s)")
        return time.time() - t0
    times = {}
    sym = case.get("sym", "C1")
    for h in (1, 2):
        if not os.path.exists(os.path.join(w, f"half{h}.mrc")):
            times[f"reconstruct{h}"] = run("relion_reconstruct", "--i", star0, "--o", f"half{h}.mrc", "--subset", h,
                                           "--ctf", "--sym", sym, "--j", j)
    import celeris as cel
    P = cel.open(case["root"])
    rec0 = _job(P, "rec0")
    m, _ = rec0.mask()
    m = np.asarray(m, np.float32)
    with mrcfile.open(os.path.join(w, "half1.mrc"), permissive=True) as f:
        apix = float(f.voxel_size.x)
        h1 = np.asarray(f.data, np.float32)
    if m.shape != h1.shape:
        raise SystemExit(f"mask {m.shape} vs RELION map {h1.shape}")
    with mrcfile.new(os.path.join(w, "mask.mrc"), m, overwrite=True) as f:
        f.voxel_size = apix
    # (check the frame: R0's map against RELION's half 1 inside the mask)
    c1, _, _ = rec0.half_maps()
    c1 = np.asarray(c1, np.float32)
    cc = float(np.corrcoef((c1 * m).ravel(), (h1 * m).ravel())[0, 1])
    log(f"RELION half 1 vs Celeris half 1 in the mask: r {cc:.3f}")
    if not os.path.exists(os.path.join(w, "pp", "postprocess.star")):
        os.makedirs(os.path.join(w, "pp"), exist_ok=True)
        times["postprocess"] = run("relion_postprocess", "--i", "half1.mrc", "--i2", "half2.mrc", "--mask", "mask.mrc",
                                   "--o", "pp/postprocess", "--auto_bfac", "--angpix", apix)
    ref = ["--f", "pp/postprocess.star", "--m1", "half1.mrc", "--m2", "half2.mrc", "--mask", "mask.mrc",
           "--angpix_ref", apix, "--j", j]
    passes = [("pass1", ["--fit_aniso", "--kmin_mag", 30]),
              ("pass2", ["--fit_beamtilt", "--kmin_tilt", 30, "--odd_aberr_max_n", 3, "--fit_aberr", "--kmin_aberr", 30]),
              ("pass3", ["--fit_defocus", "--kmin_defocus", 30, "--fit_mode", "fpmfm"])]
    inp = star0
    for name, opts in passes:
        out = os.path.join(w, name, "particles_ctf_refine.star")
        if not os.path.exists(out):
            times[name] = run("relion_ctf_refine", "--i", inp, "--o", name + "/", *ref, *opts)
        inp = out
    with open(os.path.join(w, "times.json"), "w") as fh:
        json.dump(dict(times=times, frame_r=cc), fh)


# ------------------------------------------------------------------------------------------------ scoring
def ctf_label(case):
    """The label of the CtfRefine arm RX (case "ctf_label", default ctf: a new label runs the arm again)."""
    return case.get("ctf_label", "ctf")


def arm_sets(case, refined=False):
    cl = ctf_label(case)
    if refined:
        return (("R0", "r3d_0"), ("RX", f"r3d_{cl}"), ("RC", "r3d_cs"), ("RR", "r3d_rel"))
    return (("R0", "rec0"), ("RX", f"rec_{cl}"), ("RC", "rec_cs"), ("RR", "rec_rel"), ("R0s", "rec_0s"))


def _band_mean(c, box_a, lo, hi):
    c = np.asarray(c, float)
    return float(np.nanmean(c[int(math.ceil(box_a / lo)):int(box_a / hi) + 1]))


def _dock(case, P):
    from celeris import modelfit, modelval
    fp = os.path.join(case["work"], "fit.cif")
    dj = os.path.join(case["work"], "dock.json")
    if os.path.exists(fp):
        with open(dj) as fh:
            return fp, json.load(fh)["flipped"]
    rec0 = _job(P, "rec0")
    h1, h2, apix = rec0.half_maps()
    avg = 0.5 * (np.asarray(h1, np.float32) + np.asarray(h2, np.float32))
    m = modelval.read_model(case["model"])
    m = modelval.subset(m, ~np.isin(m.resname.astype(str), ("HOH", "WAT", "DOD")))
    fit = modelfit.fit_model(m, avg, apix, resolution_a=float(rec0.summary.get("resolution_a") or 4.0),
                             check_hand=True, log=lambda *x: None)
    modelval.write_cif(fp, fit["model"])
    d = dict(cc=float(fit["cc"]), flipped=bool(fit.get("hand_flipped")), cc_other_hand=fit.get("cc_other_hand"))
    with open(dj, "w") as fh:
        json.dump(d, fh, default=float)
    log(f"docked: {d}")
    return fp, d["flipped"]


def _truth_fsc(case, h1, h2, apix):
    import mrcfile
    with mrcfile.open(os.path.join(os.path.dirname(case["truth"]), "truth.mrc"), permissive=True) as f:
        tr = np.asarray(f.data, np.float32)
    avg = 0.5 * (h1 + h2)
    B = avg.shape[0]
    fa, fb = np.fft.rfftn(avg), np.fft.rfftn(tr)
    k = [np.fft.fftfreq(B) for _ in range(2)] + [np.fft.rfftfreq(B)]
    r = np.sqrt(k[0][:, None, None] ** 2 + k[1][None, :, None] ** 2 + k[2][None, None, :] ** 2) / apix
    # FSC per shell (one voxel wide, denominators sqrt(p1) sqrt(p2)), then the mean of the shells in each band
    sh = np.rint(r * B * apix).astype(np.int64).ravel()
    n = int(sh.max()) + 1
    num = np.bincount(sh, (fa * fb.conj()).real.ravel(), n)
    fsc = num / np.maximum(np.sqrt(np.bincount(sh, (abs(fa) ** 2).ravel(), n))
                           * np.sqrt(np.bincount(sh, (abs(fb) ** 2).ravel(), n)), 1e-30)
    k = np.arange(n) / (B * apix)
    out = {}
    for lo, hi in ((6.0, 4.0), (4.0, 3.0), (3.0, 2.4)):
        out[f"truth_{lo:g}_{hi:g}"] = round(float(fsc[(k >= 1 / lo) & (k <= 1 / hi)].mean()), 4)
    return out


def _optics_of(prj, job_id):
    """The optics a reader of this particle job applies (polish.particle_optics), as phases at |q| = s_max."""
    from celeris.polish import particle_optics
    j = prj.job(job_id)
    uid = prj.particles(j, ["uid"])["uid"].to_numpy(np.int64)
    po = particle_optics(prj, j, uid)
    f = po["fit"]
    if f is None:
        return None
    o = np.asarray(f.odd[0], float)
    return dict(odd=o.tolist(), mag=np.asarray(f.mag, float).tolist(), s_max=float(f.s_max),
                beam_tilt_mrad=f.beam_tilt_mrad[:1] if f.beam_tilt_mrad else None,
                anisotropy_pct=f.anisotropy_pct, axis_deg=f.anisotropy_axis_deg)


def _odd_err(o, truth):
    """rms difference (rad) of the odd phase (coma + trefoil) at |q| = s_max over the circle; coma and trefoil apart."""
    tf = np.asarray(truth["fit"]["odd"][0], float)
    ov = np.zeros(6) if o is None else np.asarray(o["odd"], float)
    sm_t = truth["fit"]["s_max"]
    sm = sm_t if o is None else o["s_max"]
    ov = ov * np.array([(sm_t / sm) ** n for n in (1, 1, 3, 3, 3, 3)])    # (rad at the truth's s_max)
    d = ov - tf
    return dict(coma_rad=round(float(np.hypot(d[2], d[3]) / math.sqrt(2)), 4),
                trefoil_rad=round(float(np.hypot(d[4], d[5]) / math.sqrt(2)), 4))


def _mag_err(o, truth):
    Mt = np.asarray(truth["mag"], float)
    M = np.eye(2) if o is None else np.asarray(o["mag"], float)
    return round(float(np.abs(M - Mt).max() * 100), 3)


def _defocus_err(prj, job_id, truth):
    """Per-particle mean defocus against the simulated truth (rows by their image's slice in the simulated stack): rms
    about the common mean offset, and that offset (A)."""
    j = prj.job(job_id)
    p = prj.particles(j)
    if not {"defocus_u", "defocus_v", "slice"} <= set(p.columns):
        return None
    df = 0.5 * (p["defocus_u"].to_numpy(float) + p["defocus_v"].to_numpy(float))
    tr = np.asarray(truth["true_defocus"], float)[p["slice"].to_numpy(np.int64)]
    d = df - tr
    return dict(rms_a=round(float(np.sqrt(np.mean((d - d.mean()) ** 2))), 1), mean_a=round(float(d.mean()), 1),
                n=int(len(d)))


def cmd_hybrid(a):
    """Diagnostic arms (stars imported by the next `arms`): CX = Celeris's CtfRefine exported (columns: optics table,
    per-particle defocus; the control of this path), CXiso = CX with the magnification's isotropic part taken out
    (M / sqrt(det M)), CXoRd = CX's optics with RELION's per-particle mean defocus (each star's own astigmatism), RoCXd =
    RELION's optics with CX's per-particle mean defocus; simulated sets add R0Td / CXoTd / RRoTd: no optics, CX's,
    RELION's with the true defocus and astigmatism (taken to each star's frame by its magnification)."""
    import celeris as cel
    from celeris import export as ex
    from celeris.project import Project
    from celeris.star import read_star, write_star
    case = load_case(a.case)
    P = cel.open(case["root"])
    prj = Project(case["root"])
    w = case["work"]
    cx = os.path.join(w, f"celeris_{ctf_label(case)}.star")
    if not os.path.exists(cx):
        out = ex.export(prj, prj.job(_job(P, ctf_label(case)).id), "relion")
        b = read_star(out)
        st = read_star(os.path.join(w, "start_export.star"))["particles"].set_index("rlnImageName")
        df = b["particles"]
        for c in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst", "rlnRandomSubset"):
            if c not in df.columns:
                df[c] = st.loc[df["rlnImageName"], c].to_numpy()
        write_star(cx, b)
    arms = [("CX", cx)]
    b = read_star(cx)
    o = b["optics"].copy()
    if "rlnMagMat00" in o.columns:
        for i in range(len(o)):
            M = np.array([[o.loc[i, "rlnMagMat00"], o.loc[i, "rlnMagMat01"]],
                          [o.loc[i, "rlnMagMat10"], o.loc[i, "rlnMagMat11"]]], float)
            M = M / math.sqrt(abs(np.linalg.det(M)))
            o.loc[i, ["rlnMagMat00", "rlnMagMat01", "rlnMagMat10", "rlnMagMat11"]] = M.ravel()
        p_ = os.path.join(w, "hyb_CXiso.star")
        write_star(p_, dict(optics=o, particles=b["particles"]))
        arms.append(("CXiso", p_))
    rel = os.path.join(w, "relion", "pass3", "particles_ctf_refine.star")
    if os.path.exists(rel):
        r = read_star(rel)
        rp = r["particles"].set_index("rlnImageName")
        cp = b["particles"].copy()

        def mean_df(df):
            return 0.5 * (df["rlnDefocusU"].astype(float) + df["rlnDefocusV"].astype(float))
        d = (mean_df(rp.loc[cp["rlnImageName"]]).to_numpy() - mean_df(cp).to_numpy())
        h = cp.copy()
        h["rlnDefocusU"] = cp["rlnDefocusU"].astype(float) + d
        h["rlnDefocusV"] = cp["rlnDefocusV"].astype(float) + d
        p_ = os.path.join(w, "hyb_CXoRd.star")
        write_star(p_, dict(optics=b["optics"], particles=h))
        arms.append(("CXoRd", p_))
        rr = r["particles"].copy()
        cpi = cp.set_index("rlnImageName")
        d2 = (mean_df(cpi.loc[rr["rlnImageName"]]).to_numpy() - mean_df(rr).to_numpy())
        rr["rlnDefocusU"] = rr["rlnDefocusU"].astype(float) + d2
        rr["rlnDefocusV"] = rr["rlnDefocusV"].astype(float) + d2
        p_ = os.path.join(w, "hyb_RoCXd.star")
        write_star(p_, dict(optics=r["optics"], particles=rr))
        arms.append(("RoCXd", p_))
    if os.path.exists(rel):
        bb = read_star(rel)
        if {"rlnCtfBfactor", "rlnCtfScalefactor"} & set(bb["particles"].columns):     # RELION's star without B / scale
            nb = os.path.join(w, "hyb_RRnoB.star")
            write_star(nb, dict(bb, particles=bb["particles"].drop(
                columns=[c for c in ("rlnCtfBfactor", "rlnCtfScalefactor") if c in bb["particles"].columns])))
            arms.append(("RRnoB", nb))
    if case.get("truth"):               # oracle defocus (simulated set): each arm's optics with the true defocus
        from celeris.optics import transform_defocus
        tr = json.load(open(case["truth"]))
        nom = read_star(case["start"])["particles"]
        ang_of = dict(zip(nom["rlnImageName"].str.split("@").str[0].astype(int), nom["rlnDefocusAngle"].astype(float)))
        tdf = np.asarray(tr["true_defocus"], float)

        def oracle(src_star, out_name):
            bb = read_star(src_star)
            pp = bb["particles"].copy()
            sl = pp["rlnImageName"].str.split("@").str[0].astype(int).to_numpy()
            M = np.eye(2)
            o_ = bb.get("optics")
            if o_ is not None and "rlnMagMat00" in o_.columns:
                M = np.array([[o_["rlnMagMat00"].iloc[0], o_["rlnMagMat01"].iloc[0]],
                              [o_["rlnMagMat10"].iloc[0], o_["rlnMagMat11"].iloc[0]]], float)
            astig = 250.0
            du, dv, an = transform_defocus(tdf[sl - 1] + astig, tdf[sl - 1] - astig,
                                           np.array([ang_of[int(k)] for k in sl]), M)
            pp["rlnDefocusU"], pp["rlnDefocusV"], pp["rlnDefocusAngle"] = du, dv, an
            out = os.path.join(w, out_name)
            write_star(out, dict(bb, particles=pp))
            return out
        arms.append(("R0Td", oracle(os.path.join(w, "start_export.star"), "hyb_R0Td.star")))
        arms.append(("CXoTd", oracle(cx, "hyb_CXoTd.star")))
        if os.path.exists(rel):
            arms.append(("RRoTd", oracle(rel, "hyb_RRoTd.star")))
            bb = read_star(rel)                     # RELION's odd terms and magnification, no even ones
            if "rlnEvenZernike" in bb["optics"].columns:
                o_ = bb["optics"].copy()
                o_["rlnEvenZernike"] = ["[" + ",".join(["0"] * len(str(v).strip("[]").split(","))) + "]"
                                        for v in o_["rlnEvenZernike"]]
                ne = os.path.join(w, "hyb_RRnoEven.star")
                write_star(ne, dict(bb, optics=o_))
                arms.append(("RRnoEvenTd", oracle(ne, "hyb_RRnoEvenTd.star")))
            nb = os.path.join(w, "hyb_RRnoB.star")
            if os.path.exists(nb):
                arms.append(("RRnoBTd", oracle(nb, "hyb_RRnoBTd.star")))
    case["extra_arms"] = [dict(label=k, path=v) for k, v in arms]
    with open(a.case, "w", encoding="utf-8") as fh:
        json.dump(case, fh, indent=1)
    log(f"hybrid arms: {', '.join(k for k, _ in arms)}")


def cmd_score(a):
    import celeris as cel
    import torch
    from celeris import gpu, modelval
    from celeris.abinitio import corrected_masked_fsc, fsc_maps
    from celeris.project import Project
    from celeris.voltools import flip_hand
    case = load_case(a.case)
    P = cel.open(case["root"])
    prj = Project(case["root"])
    rec0 = _job(P, "rec0")
    m0, _ = rec0.mask()
    m0 = np.asarray(m0, np.float32)
    bands = [tuple(float(x) for x in b.split(",")) for b in case.get("bands", [])]
    model = flip = None
    if case.get("model"):
        fp, flip = _dock(case, P)
        model = modelval.read_model(fp)
    truth = None
    if case.get("truth"):
        with open(case["truth"]) as fh:
            truth = json.load(fh)
    dev = gpu.default()
    rows = []

    def maps_row(h1, h2, apix, row):
        h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
        n = h1.shape[0]
        box_a = n * apix
        if m0.shape != h1.shape:                     # (no unmasked fallback: a row is scored in R0's mask or not)
            raise ValueError(f"box {h1.shape} is not R0's {m0.shape}")
        mk = m0
        mt = torch.as_tensor(mk, device=dev)
        fh = corrected_masked_fsc(torch.as_tensor(h1, device=dev), torch.as_tensor(h2, device=dev), mt).cpu().numpy()
        if model is not None:
            if flip:
                h1, h2, mk = flip_hand(h1), flip_hand(h2), flip_hand(mk)
            avg = torch.as_tensor(np.ascontiguousarray(0.5 * (h1 + h2)), device=dev)
            mt2 = torch.as_tensor(np.ascontiguousarray(mk), device=dev)
            mm = modelval.model_map(model, n, apix, dev=dev)
            f = fsc_maps(avg * mt2, mm * mt2).cpu().numpy()
            for lo, hi in bands:
                row[f"mm_{lo:g}_{hi:g}"] = round(_band_mean(f, box_a, lo, hi), 4)
            del avg, mm, mt2
        for lo, hi in bands:
            row[f"half_{lo:g}_{hi:g}"] = round(_band_mean(fh, box_a, lo, hi), 4)
        return row

    sets = list(arm_sets(case)) + [(e["label"], f"rec_{e['label']}") for e in case.get("extra_arms", [])] \
        + [(v["label"], f"rec_{v['label']}") for v in case.get("ctf_variants", [])] \
        + (list(arm_sets(case, refined=True)) if a.refine else [])
    for arm, lab in sets:
        j = _job(P, lab)
        if j is None:
            continue
        h1, h2, apix = j.half_maps()
        if np.asarray(h1).shape != m0.shape:
            log(f"{lab}: box {np.asarray(h1).shape} is not R0's {m0.shape}: not scored")
            continue
        row = dict(arm=arm, label=lab, kind="refined" if lab.startswith("r3d") else "fixed",
                   resolution_a=j.summary.get("resolution_a"), resolution_interp_a=j.summary.get("resolution_interp_a"))
        maps_row(h1, h2, apix, row)
        if truth is not None:
            row.update(_truth_fsc(case, np.asarray(h1, np.float32), np.asarray(h2, np.float32), apix))
        src = {"R0": "imp0", "RX": ctf_label(case), "RC": "imp_cs", "RR": "imp_rel", "R0s": "imp0s"}.get(
            arm, arm if any(v["label"] == arm for v in case.get("ctf_variants", [])) else f"imp_{arm}")
        sj = _job(P, src) if src else None
        if sj is not None and not lab.startswith("r3d"):
            pid = sj.id if not src.startswith("imp") else _parts(P, sj)
            o = _optics_of(prj, pid)
            row["optics"] = o
            if truth is not None:
                row["odd_err"] = _odd_err(o, truth)
                row["mag_err_pct"] = _mag_err(o, truth)
                row["defocus_err"] = _defocus_err(prj, pid, truth)
        rows.append(row)
        log(json.dumps(row, default=float))
        gpu.empty_cache()
    # the other program's own maps (context only: other poses and regularisation), when on R0's grid
    from celeris.maputil import read_mrc
    c0 = np.asarray(rec0.half_maps()[0], np.float32)
    for lab, (p1, p2) in (case.get("context") or {}).items():
        h1, apix = read_mrc(p1)
        h2, _ = read_mrc(p2)
        h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
        if h1.shape != c0.shape:
            log(f"{lab}: box {h1.shape} is not R0's {c0.shape}: not scored")
            continue
        r = float(np.corrcoef((h1 * m0).ravel(), (c0 * m0).ravel())[0, 1])
        row = maps_row(h1, h2, float(apix), dict(arm=lab, label=lab, kind="context", r_with_R0=round(r, 3)))
        rows.append(row)
        log(json.dumps(row, default=float))
    ctf = _job(P, ctf_label(case))
    extra = {}
    if ctf is not None:
        s = ctf.summary
        extra = {k: s.get(k) for k in ("optics_heldout_z", "optics_fit_gain_pct", "delta_abs_median_a", "defocus_verdict",
                                        "optics_applied", "seconds") if k in s}
        extra["optics_summary"] = {k: (s.get("optics") or {}).get(k) for k in
                                   ("beam_tilt_mrad", "trefoil_rad", "anisotropy_pct", "anisotropy_axis_deg",
                                    "applied", "images")}
    rt = os.path.join(case["work"], "relion", "times.json")
    out = dict(case=case["name"], rows=rows, celeris_ctfrefine=extra,
               relion=json.load(open(rt)) if os.path.exists(rt) else None)
    with open(os.path.join(case["work"], "score.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)


def cmd_refine(a):
    """One Refine3D per arm at identical settings, from the common poses (each arm's own particles, poses and its
    fixed-pose reconstruction as the reference)."""
    import celeris as cel
    case = load_case(a.case)
    P = cel.open(case["root"])
    st = _job(P, "start")
    if st is None:
        raise SystemExit("run arms first")
    sym = case.get("sym", "C1")
    kw = dict(case.get("refine", {}))
    plan = [("r3d_0", _parts(P, _job(P, "imp0")), st.id, "rec0"),
            (f"r3d_{ctf_label(case)}", _job(P, ctf_label(case)).id if _job(P, ctf_label(case)) else None, st.id,
             f"rec_{ctf_label(case)}")]
    for lab, imp, rec in (("r3d_cs", "imp_cs", "rec_cs"), ("r3d_rel", "imp_rel", "rec_rel")):
        j = _job(P, imp)
        if j is not None:
            plan.append((lab, _parts(P, j), j.id, rec))
    if case.get("refine_arms"):
        plan = [p_ for p_ in plan if p_[0] in case["refine_arms"]]
    for lab, parts, poses, rec in plan:
        if parts is None or _job(P, lab) is not None or _job(P, rec) is None:
            continue
        t0 = time.time()
        P.refine3d(particles=parts, poses=poses, reference=_job(P, rec).id, sym=sym, label=lab, inline=True,
                   log=True, **kw)
        log(f"{lab}: {time.time() - t0:.0f} s")


def cmd_resample(a):
    """Check of the magnification correction on noise-free copies of simulated particles (sim's planted optics):
    correlation (4-2.5 A, 8-4 A) of optics.correct_images' resampled spectrum with the exact corrected one
    (projection at k, CTF at M^-1 k), and of the CTF taken to the corrected frame (transform_defocus, k^4 terms at
    M^-1 k) with the exact one. Images formed as sim formed them (pad x box, then cut)."""
    import mrcfile
    import torch
    from celeris import abinitio as ab
    from celeris import optics as op
    from celeris.engine import TWO_PI, Optics
    from celeris.star import read_star
    tr = json.load(open(os.path.join(a.sim, "truth.json")))
    st = read_star(os.path.join(a.sim, "nominal.star"))["particles"]
    n, B, apix, pad = a.n, tr["box"], tr["apix"], int(tr.get("pad", 1))
    Bs, box_a = B * pad, B * tr["apix"]
    O = Optics(300.0, 2.7, 0.1)
    fit = op.OpticsFit(**tr["fit"])
    M = np.asarray(tr["mag"], float)
    vol = torch.as_tensor(mrcfile.read(os.path.join(a.sim, "truth.mrc")).copy()).float()
    vp = torch.zeros(Bs, Bs, Bs)
    c0 = Bs // 2 - B // 2
    vp[c0:c0 + B, c0:c0 + B, c0:c0 + B] = vol
    V = ab.Volume(Bs, "cpu")
    V.set_real(vp)
    ang3 = [torch.as_tensor(st[c].to_numpy(float)[:n]) for c in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi")]
    A = ab.euler_to_matrix(*ang3).float()
    t = torch.as_tensor(-st[["rlnOriginXAngst", "rlnOriginYAngst"]].to_numpy(float)[:n]).float()
    tdf = np.asarray(tr["true_defocus"], float)[:n]
    ang = st["rlnDefocusAngle"].to_numpy(float)[:n]

    def grid(b):
        fy = torch.fft.fftfreq(b, d=1.0 / b)
        fx = torch.arange(b // 2 + 1, dtype=torch.float32)
        return fx[None, :].expand(b, -1).reshape(-1), fy[:, None].expand(-1, b // 2 + 1).reshape(-1)

    def ctf(kx, ky, ba, du, dv, an, optics):
        p = torch.zeros(n, 6)
        p[:, 0], p[:, 1], p[:, 2], p[:, 5] = (torch.as_tensor(du), torch.as_tensor(dv), torch.as_tensor(an), 1.0)
        chi, env = op.ctf_phase(p, optics, kx, ky, ba)
        return env * torch.sin(chi)

    def form(mag, ctf_of, odd_on):                   # clean images as sim forms them: (n, B, B)
        kx, ky = grid(Bs)
        s = torch.sqrt(kx ** 2 + ky ** 2) / (Bs * apix)
        V.mag = None if mag is None else torch.tensor(mag, dtype=torch.float32)
        P_ = V.project(A).reshape(n, -1)
        V.mag = None
        odd = torch.exp(1j * fit.odd_phase(s / fit.s_max, torch.atan2(ky, kx), 0, applied=True)) if odd_on else 1.0
        e = torch.exp(-1j * TWO_PI / (Bs * apix) * (kx * t[:, 0, None] + ky * t[:, 1, None]))
        X = (P_ * ctf_of(kx, ky, Bs * apix) * odd * e).reshape(n, Bs, -1)
        return torch.fft.irfft2(X, s=(Bs, Bs), norm="forward")[:, c0:c0 + B, c0:c0 + B]

    C_det = lambda kx, ky, ba: ctf(kx, ky, ba, tdf + 250, tdf - 250, ang, O)
    Ni = np.linalg.inv(M)
    Mi = torch.tensor(Ni, dtype=torch.float32)
    # the exact corrected image: projection at k, the detector's CTF at M^-1 k, no odd phase
    C_exact = lambda kx, ky, ba: ctf(Mi[0, 0] * kx + Mi[0, 1] * ky, Mi[1, 0] * kx + Mi[1, 1] * ky, ba,
                                     tdf + 250, tdf - 250, ang, O)
    du, dv, an = op.transform_defocus(tdf + 250, tdf - 250, ang, M)
    O2 = Optics(300.0, 2.7, 0.1, ctf_mag=tuple(Ni.ravel().tolist()))
    C_model = lambda kx, ky, ba: ctf(kx, ky, ba, du, dv, an, O2)
    raw = form(M, C_det, True)
    Y = torch.fft.rfft2(op.correct_images(raw, fit, box_a), norm="forward").reshape(n, -1)
    Yex = torch.fft.rfft2(form(None, C_exact, False), norm="forward").reshape(n, -1)
    Ymo = torch.fft.rfft2(form(None, C_model, False), norm="forward").reshape(n, -1)
    kx, ky = grid(B)
    s = torch.sqrt(kx ** 2 + ky ** 2) / box_a

    def cc(X, m, lo, hi):
        sel = (s > 1 / lo) & (s < 1 / hi)
        a_ = (X[:, sel] * m[:, sel].conj()).real.sum(1)
        return round(float((a_ / (torch.sqrt((X[:, sel].abs() ** 2).sum(1))
                                  * torch.sqrt((m[:, sel].abs() ** 2).sum(1)))).mean()), 4)
    # how well each reconstruction model on the particle box's own grid describes the images: the corrected image
    # against projection x CTF in the corrected frame (Celeris), the raw image against the projection at M k x the
    # detector's CTF x the odd phase (the magnification in the model, no resampling), the raw image with only the odd
    # phase taken out against projection x detector CTF (no magnification correction)
    W = ab.Volume(B, "cpu")
    W.set_real(vol)
    P0 = W.project(A).reshape(n, -1)
    W.mag = torch.tensor(M, dtype=torch.float32)
    Pm = W.project(A).reshape(n, -1)
    W.mag = None
    e = torch.exp(-1j * TWO_PI / box_a * (kx * t[:, 0, None] + ky * t[:, 1, None]))
    odd = torch.exp(1j * fit.odd_phase(s / fit.s_max, torch.atan2(ky, kx), 0, applied=True))
    Xr = torch.fft.rfft2(raw, norm="forward").reshape(n, -1)
    fit0 = op.OpticsFit(**{**tr["fit"], "mag": np.eye(2).tolist()})
    Xo = torch.fft.rfft2(op.correct_images(raw, fit0, box_a), norm="forward").reshape(n, -1)
    m_cel, m_mod, m_no = P0 * C_model(kx, ky, box_a) * e, Pm * C_det(kx, ky, box_a) * odd * e, P0 * C_det(kx, ky, box_a) * e
    out = dict(pad=pad, n=n, resampled_vs_exact={"4-2.5": cc(Y, Yex, 4, 2.5), "8-4": cc(Y, Yex, 8, 4)},
               ctf_model_vs_exact={"4-2.5": cc(Ymo, Yex, 4, 2.5), "8-4": cc(Ymo, Yex, 8, 4)},
               model_fit_corrected_images={"4-2.5": cc(Y, m_cel, 4, 2.5), "8-4": cc(Y, m_cel, 8, 4)},
               model_fit_mag_in_model={"4-2.5": cc(Xr, m_mod, 4, 2.5), "8-4": cc(Xr, m_mod, 8, 4)},
               model_fit_no_mag={"4-2.5": cc(Xo, m_no, 4, 2.5), "8-4": cc(Xo, m_no, 8, 4)})
    log(json.dumps(out))


def cmd_collect(a):
    from public_record import public_arguments
    rec = dict(record="ctfrefine-vs-others", script="scripts/ctfrefine_compare.py",
               arguments=public_arguments(dict(cases=[os.path.basename(c) for c in a.cases])), cases={})
    for path in a.cases:
        c = load_case(path)
        with open(os.path.join(c["work"], "score.json")) as fh:
            rec["cases"][c["name"]] = json.load(fh)
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1, default=float)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("out")
    s.add_argument("--n", type=int, default=6000)
    s.add_argument("--mics", type=int, default=60)
    s.add_argument("--box", type=int, default=128)
    s.add_argument("--apix", type=float, default=1.0)
    s.add_argument("--atoms", type=int, default=3000)
    s.add_argument("--noise", type=float, default=3.0, help="noise sd / clean image sd")
    s.add_argument("--bfactor", type=float, default=40.0)
    s.add_argument("--tilt-mrad", type=float, nargs=2, default=(0.6, -0.4))
    s.add_argument("--trefoil", type=float, nargs=2, default=(0.8, -0.5), help="rad at 3 A (cos, sin)")
    s.add_argument("--aniso-pct", type=float, default=1.2)
    s.add_argument("--aniso-axis-deg", type=float, default=30.0)
    s.add_argument("--mic-sd", type=float, default=250.0)
    s.add_argument("--plane-sd", type=float, default=60.0)
    s.add_argument("--part-sd", type=float, default=80.0)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--pad", type=int, default=1, help="images formed in a box pad x box, then cut (1: periodic)")
    s = sub.add_parser("star")
    s.add_argument("--cs", required=True)
    s.add_argument("--ctf-cs", default="")
    s.add_argument("--cs-root", default="")
    s.add_argument("--star", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--ctf-out", default="")
    for n in ("arms", "relion", "refine", "hybrid"):
        sub.add_parser(n).add_argument("case")
    s = sub.add_parser("score")
    s.add_argument("case")
    s.add_argument("--refine", action="store_true")
    s = sub.add_parser("resample")
    s.add_argument("sim")
    s.add_argument("--n", type=int, default=300)
    s = sub.add_parser("collect")
    s.add_argument("cases", nargs="+")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fn = dict(sim=cmd_sim, star=cmd_star, arms=cmd_arms, relion=cmd_relion, score=cmd_score, refine=cmd_refine,
              collect=cmd_collect, hybrid=cmd_hybrid, resample=cmd_resample)[a.cmd]
    if a.cmd in ("sim", "score", "resample"):        # (work on the GPU in this process: a ledger slot first)
        from eval_gpu import held_gpu
        with held_gpu(f"ctfrefine_compare {a.cmd}"):
            fn(a)
    else:
        fn(a)


if __name__ == "__main__":
    main()

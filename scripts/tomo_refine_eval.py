# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoReconstructParticle / TomoRefine3D against RELION 5 on the same tilt-stack particles.

usage:
  python scripts/tomo_refine_eval.py setup <RELION project> <workdir> --particles Refine3D/job015/run_it000_data.star
         [--tomograms Denoise/job008/tomograms.star] [--bin 2 --box 256 --crop 128 --max-dose 50] [--label bin2]
      TomoImport (the RELION tomograms star), TomoPick (mode star: the particles, origins applied) and TomoExtract in a
      project at <workdir>; prints the job numbers.
  python scripts/tomo_refine_eval.py extract <workdir> <picks or refine job> [--tilts N --bin 1 --box 384 --crop 192]
  python scripts/tomo_refine_eval.py tiltfit <workdir> <refine job>      (TomoCtfRefine, then TomoPolish on it)
  python scripts/tomo_refine_eval.py finer <workdir> <refine job> [--tiltfit --bin 1 --box 384 --crop 192 --sym C6]
      (per-tilt fits, re-extraction with / without them + reconstructions, refinement of the corrected particles)
  python scripts/tomo_refine_eval.py reconstruct <workdir> <extract or refine job> [--sym C6]
  python scripts/tomo_refine_eval.py refine <workdir> <extract or refine job> [--reference map.mrc | --ref-job N]
         [--sym C6 --n-iter 10 --res-start 20 --mask auto --sigma-tilt 0]
  python scripts/tomo_refine_eval.py compare <workdir> <refine job> <RELION project> --relion Refine3D/job015/run_data.star
         [--start Refine3D/job015/run_it000_data.star] [--model Refine3D/job015/run_model.star] [--sym C6]
      Per particle (RELION's name <series>/<n>): angle between our refined orientation (A_sub A_particle) and RELION's,
      minimised over the symmetry group, and between each and the common start; origin difference (Å, both as the
      particle's position in the tomogram); our FSC vs RELION's gold-standard FSC (its model star) per shell.
      Writes <workdir>/refine_eval_<job>.json.
  python scripts/tomo_refine_eval.py conventions <workdir> <extract job> [--sym C6] [--n 4000]
      Reconstructs a subset with the composite orientation A_t X(Ms) Y(Mp) for X, Y in {M, M^T}: the convention whose
      half maps agree (FSC) is RELION's.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from celeris import abinitio as ab
from celeris import tomo_refine as tf
from celeris import tomojobs
from celeris.project import Project
from celeris.star import read_star


def run(P, jtype, inputs, settings, label=""):
    j = tomojobs.new_job(P, jtype, inputs, settings, label)
    t0 = time.time()
    s = tomojobs.tomo_registry()[jtype].run(P, j)
    print(f"{j.name}: {time.time() - t0:.1f} s", {k: s.get(k) for k in ("particles", "resolution_a",
                                                                     "resolution_solvent_mask_a", "resolution_sphere_a",
                                                                     "frames_mean", "picks")})
    return j


def cmd_setup(a):
    P = Project(a.workdir)
    tomo = os.path.join(a.relion, a.tomograms)
    rows = P.jobs()
    imp = [int(r.id) for r in rows.itertuples() if r.type == "TomoImport" and r.status == "finished"] if len(rows) else []
    j1 = P.job(imp[0]) if imp else None
    if j1 is None:
        j1 = run(P, "TomoImport", {}, dict(star=tomo), "5ts")
    j2 = run(P, "TomoPick", dict(tomograms=j1.id), dict(mode="star", star=os.path.join(a.relion, a.particles)),
             a.label or "relion")
    j3 = run(P, "TomoExtract", dict(picks=j2.id), dict(bin=a.bin, box=a.box, crop=a.crop, max_dose=a.max_dose,
                                                       layout="series"), a.label or "")
    print("extract job", j3.id)


def cmd_extract(a):
    P = Project(a.workdir)
    j = run(P, "TomoExtract", dict(picks=a.job, tilts=a.tilts or None),
            dict(bin=a.bin, box=a.box, crop=a.crop, max_dose=a.max_dose, layout="series"), a.label)
    print("extract job", j.id)


def cmd_tiltfit(a):
    P = Project(a.workdir)
    j = run(P, "TomoCtfRefine", dict(stacks=a.job), dict(max_res_a=a.max_res))
    j2 = run(P, "TomoPolish", dict(stacks=a.job, tilts=j.id), dict(max_res_a=a.max_res))
    print("tilt series job", j2.id)


def cmd_finer(a):
    """From a refinement: per-tilt CTF and shifts, re-extraction at a finer binning with and without them (a
    reconstruction of each at the refined poses), then a refinement of the corrected particles from its map."""
    P = Project(a.workdir)
    ex = dict(bin=a.bin, box=a.box, crop=a.crop, max_dose=a.max_dose, layout="series")
    tilts = None
    if a.tiltfit:
        jc = run(P, "TomoCtfRefine", dict(stacks=a.job), {})
        tilts = run(P, "TomoPolish", dict(stacks=a.job, tilts=jc.id), {}).id
    if a.plain:
        jp = run(P, "TomoExtract", dict(picks=a.job), ex, f"bin{a.bin:g}_plain")
        run(P, "TomoReconstructParticle", dict(stacks=jp.id), dict(sym=a.sym, diameter_a=a.diameter))
    je = run(P, "TomoExtract", dict(picks=a.job, tilts=tilts), ex, f"bin{a.bin:g}" + ("_corrected" if tilts else ""))
    if a.plain:
        run(P, "TomoReconstructParticle", dict(stacks=je.id), dict(sym=a.sym, diameter_a=a.diameter))
    run(P, "TomoRefine3D", dict(stacks=je.id, reference=a.job),
        dict(sym=a.sym, n_iter=a.n_iter, res_start_a=a.res_start, step_start_deg=a.step_start, min_step_deg=a.min_step,
             diameter_a=a.diameter, sigma_tilt_deg=a.sigma_tilt, drop_frac=a.drop_frac), f"bin{a.bin:g}")


def cmd_reconstruct(a):
    P = Project(a.workdir)
    run(P, "TomoReconstructParticle", dict(stacks=a.job), dict(sym=a.sym, diameter_a=a.diameter))


def cmd_refine(a):
    P = Project(a.workdir)
    s = dict(sym=a.sym, n_iter=a.n_iter, res_start_a=a.res_start, mask=a.mask, sigma_tilt_deg=a.sigma_tilt,
             duplicate_distance_a=a.duplicates,
             diameter_a=a.diameter, reference_map=a.reference or "", min_step_deg=a.min_step,
             step_start_deg=a.step_start, max_res_a=a.max_res)
    # --variants "local_radius_a=500;local_radius_a=500,drop_frac=0.15": one refinement per variant, in turn
    for v in (a.variants.split(";") if a.variants else [""]):
        extra = {k: float(x) for k, x in (kv.split("=") for kv in v.split(",") if kv)}
        run(P, "TomoRefine3D", dict(stacks=a.job, reference=a.ref_job or None), dict(s, **extra),
            a.label + "".join(f"_{k.split('_')[0]}{x:g}" for k, x in extra.items()))


def relion_matrices(df):
    from celeris.tomo_pick import matrices
    Ms = matrices(df[["rlnTomoSubtomogramRot", "rlnTomoSubtomogramTilt", "rlnTomoSubtomogramPsi"]].to_numpy(float))
    Mp = matrices(df[["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]].to_numpy(float))
    return Ms, Mp


def sym_angle(A, B, ops):
    """Angle (deg) between rotations A and B (n, 3, 3), the smallest over B S (S in ops)."""
    best = np.full(len(A), 180.0)
    for S in ops:
        tr = np.einsum("nij,nij->n", A, B @ S)
        best = np.minimum(best, np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))))
    return best


def cmd_compare(a):
    P = Project(a.workdir)
    job = P.job(a.job)
    q = tf.read_poses(P, job)
    from celeris.tomo_extract import TomoParticles
    from celeris.tomo_pick import matrices
    tp = TomoParticles.load(P, tf.extraction_of(P, job))
    names = {}
    for i, (t, nr) in enumerate(zip(tp.particles["ts"], tp.particles["number"])):
        names[(int(t), int(tp.particles["uid"][i]))] = i
    k = np.array([names[(int(t), int(u))] for t, u in zip(q["ts"], q["uid"])])
    # our particle <series>/<number> is row <number> of that series in the star it was picked from: RELION's name there
    pick = read_star(os.path.join(a.relion, a.picks_star))["particles"]
    pname = {}
    for ser, g in pick.groupby(pick["rlnTomoName"].astype(str), sort=False):
        for i, nm in enumerate(g["rlnTomoParticleName"].astype(str)):
            pname[(ser, i + 1)] = nm
    sname = [tp.ts_set.series[int(t)]["name"] for t in np.asarray(tp.particles["ts"])[k]]
    ours = {pname[(sn, int(nr))]: j for j, (sn, nr) in enumerate(zip(sname, np.asarray(tp.particles["number"])[k]))}
    rel = read_star(os.path.join(a.relion, a.relion_star))["particles"]
    rel_names = list(rel["rlnTomoParticleName"].astype(str))
    m = [(j, ours[n]) for j, n in enumerate(rel_names) if n in ours]
    ri, oi = np.array([x[0] for x in m]), np.array([x[1] for x in m])
    print(f"{len(m)} of {len(rel)} RELION particles matched")
    ops = ab.symmetry_ops(a.sym).double().numpy()
    Ms_r, Mp_r = relion_matrices(rel.iloc[ri])
    R_rel = Ms_r @ Mp_r
    Ms_o = matrices(np.c_[tp.particles["sub_rot"], tp.particles["sub_tilt"], tp.particles["sub_psi"]][k[oi]])
    Mp_o = matrices(np.c_[q["rot"], q["tilt"], q["psi"]][oi])
    R_our = Ms_o @ Mp_o
    d = sym_angle(R_our, R_rel, ops)
    out = dict(matched=len(m), angle_vs_relion_deg=dict(median=float(np.median(d)), p90=float(np.percentile(d, 90)),
                                                        under_2=float((d < 2).mean()), under_5=float((d < 5).mean())))
    if a.start:
        st = read_star(os.path.join(a.relion, a.start))["particles"]
        Ms_s, Mp_s = relion_matrices(st.iloc[ri])
        R_s = Ms_s @ Mp_s
        out["relion_moved_deg_median"] = float(np.median(sym_angle(R_rel, R_s, ops)))
        out["ours_moved_deg_median"] = float(np.median(sym_angle(R_our, R_s, ops)))
    # positions: RELION's X - Ms o vs ours
    Xr = rel.iloc[ri][["rlnCenteredCoordinateXAngst", "rlnCenteredCoordinateYAngst", "rlnCenteredCoordinateZAngst"]].to_numpy(float)
    orr = rel.iloc[ri][["rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst"]].to_numpy(float)
    Xr = Xr - np.einsum("nij,nj->ni", Ms_r, orr)
    Xo = np.c_[tp.particles["x_a"], tp.particles["y_a"], tp.particles["z_a"]][k[oi]].astype(float)
    z0 = np.array([float((tp.ts_set.series[int(t)].get("tomogram") or {}).get("z_offset_a") or 0.0)
                   for t in np.asarray(tp.particles["ts"])[k[oi]]])
    Xo[:, 2] -= z0
    oo = np.c_[q["origin_x_a"], q["origin_y_a"], q["origin_z_a"]][oi]
    Xo = Xo - np.einsum("nij,nj->ni", Ms_o, oo)
    dx = np.linalg.norm(Xo - Xr, axis=1)
    out["position_vs_relion_a"] = dict(median=float(np.median(dx)), p90=float(np.percentile(dx, 90)))
    summ = P.summary_of(job)
    out["ours"] = {k_: summ.get(k_) for k_ in ("resolution_a", "resolution_solvent_mask_a", "resolution_sphere_a",
                                               "resolution_unmasked_a", "seconds", "apix", "box")}
    if a.model:
        md = read_star(os.path.join(a.relion, a.model))
        cl = md.get("model_class_1")
        g = md.get("model_general")
        if cl is not None and "rlnGoldStandardFsc" in cl:
            out["relion_fsc"] = dict(resolution_a=[float(x) for x in cl["rlnAngstromResolution"]],
                                     fsc=[float(x) for x in cl["rlnGoldStandardFsc"]])
        if g is not None:
            out["relion_resolution_a"] = float(g["rlnCurrentResolution"].iloc[0])
    fj = job.find("fsc.json")
    if fj:
        out["ours_fsc_file"] = fj
    print(json.dumps({k_: v for k_, v in out.items() if k_ != "relion_fsc"}, indent=1))
    with open(os.path.join(a.workdir, f"refine_eval_{job.id:03d}.json"), "w") as f:
        json.dump(out, f, indent=1)


def cmd_conventions(a):
    P = Project(a.workdir)
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    S = tf.TomoSet.load(P, a.job, dev)
    keep = torch.zeros(S.n, dtype=torch.bool)
    keep[torch.randperm(S.n, generator=torch.Generator().manual_seed(0))[:a.n]] = True
    Ms0, Mp0 = S.Ms.clone(), S.Mp.clone()
    sphere = tf.sphere_for(S, S.c, a.diameter or 0.8 * S.box_a, dev)
    for xs in ("M", "MT"):
        for yp in ("M", "MT"):
            S.Ms = Ms0 if xs == "M" else Ms0.transpose(1, 2).contiguous()
            S.Mp = Mp0 if yp == "M" else Mp0.transpose(1, 2).contiguous()
            h = tf.reconstruct_halves(S, S.c, a.sym, use=keep.numpy(), dev=dev)
            f = tf.half_fsc(h[0].real(), h[1].real(), sphere)
            print(f"Ms {xs:2s} Mp {yp:2s}: resolution {ab.resolution_from_fsc(f, S.box_a):.1f} Å, FSC mean over "
                  f"shells 3..{S.c // 4}: {float(f[3:S.c // 4].mean()):.3f}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("setup")
    s.add_argument("relion")
    s.add_argument("workdir")
    s.add_argument("--particles", default="Refine3D/job015/run_it000_data.star")
    s.add_argument("--tomograms", default="Denoise/job008/tomograms.star")
    s.add_argument("--bin", type=float, default=2.0)
    s.add_argument("--box", type=int, default=256)
    s.add_argument("--crop", type=int, default=128)
    s.add_argument("--max-dose", type=float, default=50.0)
    s.add_argument("--label", default="")
    s = sp.add_parser("extract")
    s.add_argument("workdir")
    s.add_argument("job", type=int)
    s.add_argument("--tilts", type=int, default=0)
    s.add_argument("--bin", type=float, default=1.0)
    s.add_argument("--box", type=int, default=384)
    s.add_argument("--crop", type=int, default=192)
    s.add_argument("--max-dose", type=float, default=50.0)
    s.add_argument("--label", default="")
    s = sp.add_parser("tiltfit")
    s.add_argument("workdir")
    s.add_argument("job", type=int)
    s.add_argument("--max-res", type=float, default=0.0)
    s = sp.add_parser("finer")
    s.add_argument("workdir")
    s.add_argument("job", type=int)
    s.add_argument("--tiltfit", action="store_true")
    s.add_argument("--plain", action="store_true", help="also cut without the tilt corrections and reconstruct both")
    s.add_argument("--drop-frac", type=float, default=0.0)
    s.add_argument("--bin", type=float, default=1.0)
    s.add_argument("--box", type=int, default=384)
    s.add_argument("--crop", type=int, default=192)
    s.add_argument("--max-dose", type=float, default=50.0)
    s.add_argument("--sym", default="C6")
    s.add_argument("--diameter", type=float, default=230.0)
    s.add_argument("--n-iter", type=int, default=10)
    s.add_argument("--res-start", type=float, default=8.0)
    s.add_argument("--step-start", type=float, default=1.0)
    s.add_argument("--min-step", type=float, default=0.25)
    s.add_argument("--sigma-tilt", type=float, default=10.0)
    for name in ("reconstruct", "refine", "conventions"):
        s = sp.add_parser(name)
        s.add_argument("workdir")
        s.add_argument("job", type=int)
        s.add_argument("--sym", default="C6")
        s.add_argument("--diameter", type=float, default=0.0)
        if name == "refine":
            s.add_argument("--reference", default="")
            s.add_argument("--ref-job", type=int, default=0)
            s.add_argument("--n-iter", type=int, default=10)
            s.add_argument("--res-start", type=float, default=20.0)
            s.add_argument("--max-res", type=float, default=0.0)
            s.add_argument("--mask", default="auto")
            s.add_argument("--sigma-tilt", type=float, default=0.0)
            s.add_argument("--duplicates", type=float, default=0.0)
            s.add_argument("--variants", default="")
            s.add_argument("--min-step", type=float, default=0.5)
            s.add_argument("--step-start", type=float, default=0.0)
            s.add_argument("--label", default="")
        if name == "conventions":
            s.add_argument("--n", type=int, default=4000)
    s = sp.add_parser("compare")
    s.add_argument("workdir")
    s.add_argument("job", type=int)
    s.add_argument("relion")
    s.add_argument("--relion-star", default="Refine3D/job015/run_data.star")
    s.add_argument("--start", default="")
    s.add_argument("--picks-star", default="Refine3D/job015/run_it000_data.star")
    s.add_argument("--model", default="")
    s.add_argument("--sym", default="C6")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    sys.exit(main())

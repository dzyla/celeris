# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Black-box measurement of cryoSPARC's per-exposure-group aberration fields (ctf/tilt_A, ctf/trefoil_A, ctf/tetra_A,
ctf/cs_mm) on cryoSPARC's own output: the evidence for the field model in celeris/optics.py (relion_row_from_cryosparc,
cryosparc_odd, cryosparc_even) and for tests/test_cryosparc_optics.py's _cs_odd / _cs_quartic.

measure: the particles of a cryoSPARC .cs written by a refinement that fitted the fields are imported WITHOUT applying
the fields (ImportParticles relion_optics keep); a refinement is set up at cryoSPARC's poses whose half maps are
cryoSPARC's own (--ref-dir: *volume_map_half_A / _B.mrc of that job; corrected for the aberrations by cryoSPARC, so the
reference holds none of them) or a Celeris reconstruction at those poses; a CtfRefine then fits beam tilt, trefoil,
magnification and the even terms from the images, in Celeris's own optics convention (optics.py), with no use of any
mapping of the cryoSPARC fields. The fit is written as JSON.

compare: the fit against the fields of the same .cs, phase coefficients at |q| = s_max (rad), for the model in
celeris/optics.py and its alternatives (signs, factors, component order); a public record (anonymous case ID, no paths:
scripts/public_record.public_arguments).

    python scripts/cryosparc_optics_blackbox.py measure --cs J_particles.cs --work DIR --particle-a 190 \
        [--ref-dir CS_JOB_DIR] [--res-a 3.2] [--gpu 0] [--n-optics 40000]
    python scripts/cryosparc_optics_blackbox.py compare --case c1 --cs J_particles.cs --fit DIR/fit.json \
        [--out record.json]

Model under test (wave aberration W = Re{B2 w conj(w)^2 + 1/3 A2 conj(w)^3 + 1/4 C3 |w|^4 + S3 w conj(w)^3 +
1/4 A3 conj(w)^4}, w = lambda (qx + i qy), phase 2 pi / lambda W; odd part as the phase of exp(i phi), even part with
the opposite sign in our chi): odd at |q| = s, angle t: 2 pi lambda^2 s^3 (tilt . (cos t, sin t) + 1/3 trefoil .
(cos 3t, sin 3t)); even beyond the data set's Cs: -pi lambda^3 s^4 (2 (t0 cos 2t + t1 sin 2t) + 1/2 (t2 cos 4t +
t3 sin 4t)).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)


def measure(a):
    from celeris import gpulock
    if a.gpu is not None:
        table = gpulock.gpu_table(0.0)
        gpulock.process_hold(uuids=[gpulock.uuid_of_index(a.gpu, table)], label="cryosparc_optics_blackbox",
                             timeout=1800)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    from celeris import abinitio as ab
    from celeris import ctfrefine as cr
    from celeris import export as ex
    from celeris import jobs
    from celeris.maputil import read_mrc
    from celeris.optics import OpticsFit
    from celeris.polish import particle_optics
    from celeris.project import Project
    from celeris.scheduler import queue_job, run_job
    log = lambda *x: print(*x, flush=True)                                   # noqa: E731
    prj = Project(os.path.join(a.work, "prj"))
    j = queue_job(prj, "ImportParticles", {}, dict(path=a.cs, particle_a=a.particle_a, invert="no",
                                                   relion_optics="keep"), "import_keep")
    run_job(prj, j, log=log)
    s = prj.summary_of(j)
    if not s.get("poses"):
        raise SystemExit("the .cs holds no 3D poses")
    ext, imp = prj.job(s["particles_job"]), prj.job(j.id)
    rec = jobs.new_job(prj, "Reconstruct", {"particles": ext.id, "poses": imp.id}, dict(sharpen=False), label="rec")
    jobs.registry()["Reconstruct"].run(prj, rec)
    rec = prj.job(rec.id)
    rs = prj.summary_of(rec)
    t = prj.table(imp, "particles").read()
    p = prj.particles(ext)
    mv = dict(zip(p["uid"].to_numpy(np.int64), p["movie_id"].to_numpy(np.int64)))
    uid = np.asarray(t["uid"], np.int64)
    rj = prj.new_job("Refine3D", dict(particles=ext.id, sym="C1"), [ext], "cs_poses")
    prj.table(rj, "particles").write(dict(uid=uid, rot=t["rot"], tilt=t["tilt"], psi=t["psi"], shift_x_a=t["shift_x_a"],
                                          shift_y_a=t["shift_y_a"], half=np.asarray(t["half"]).astype(np.uint8),
                                          fit=np.ones(len(uid), np.float32), used=np.ones(len(uid), bool)),
                                     np.array([mv[u] for u in uid]))
    names = ["mask.mrc"]
    if a.ref_dir:
        hA, aA = read_mrc(glob.glob(os.path.join(a.ref_dir, "*volume_map_half_A.mrc"))[0])
        hB, _ = read_mrc(glob.glob(os.path.join(a.ref_dir, "*volume_map_half_B.mrc"))[0])
        hA, hB = torch.as_tensor(hA).float(), torch.as_tensor(hB).float()
        for nm, v in (("half1_unfil.mrc", hA), ("half2_unfil.mrc", hB), ("map.mrc", 0.5 * (hA + hB)),
                      ("map_nomask.mrc", 0.5 * (hA + hB))):
            ab._save_mrc(rj.out(nm), v, float(aA))
    else:
        names += ["half1_unfil.mrc", "half2_unfil.mrc", "map.mrc", "map_nomask.mrc"]
    for nm in names:
        shutil.copy(glob.glob(os.path.join(rec.path, "maps", f"*{nm}"))[0], rj.out(nm))
    res = float(a.res_a or rs["resolution_a"])
    prj.set_status(rj, "finished", dict(resolution_a=res, fsc_solvent=rs.get("fsc_solvent"), box=rs.get("box"),
                                        apix=rs.get("apix")))
    c = cr.ctf_refine_job(prj, prj.job(rj.id), cr.CtfRefineSettings(
        optics_apply="threshold", fit_tilt=True, fit_trefoil=True, fit_mag=True, fit_spherical=True, fit_astig4=True,
        fit_tetrafoil=True, optics_particles=a.n_optics, optics_images="on_the_fly", given_tilt="ignore"), label="fit")
    cr.run_ctf_refine(prj, c, log=log)
    c = prj.job(c.id)
    po = particle_optics(prj, c, prj.particles(c, ["uid"])["uid"].to_numpy(np.int64))
    fit, even = po["fit"], po["even"]
    if fit is None:                          # (not applied under optics_apply threshold: the fit as the job reports it)
        o = prj.summary_of(c)["optics"]
        fit = OpticsFit(mag=o["mag"], odd=o["odd"], even=o["even"], s_max=o["s_max"])
        even = (list(o["even"][3:]), float(o["s_max"]))
    d, rest = ex.odd_at_q(fit, 0)
    ref = "cryoSPARC half maps" if a.ref_dir else "Celeris reconstruction"
    out = dict(n=int(len(uid)), resolution_a=res, reference=ref, s_max=float(fit.s_max),
               odd_at_q=[float(v) for v in d], odd_rest=float(rest),
               mag=np.asarray(fit.mag).tolist(), even_u4=None if even is None else [float(v) for v in even[0]],
               even_s=None if even is None else float(even[1]),
               heldout_z=prj.summary_of(c).get("optics_heldout_z"), gain_pct=prj.summary_of(c).get("optics_fit_gain_pct"))
    with open(os.path.join(a.work, "fit.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    log(json.dumps(out))


def predicted(fields: dict, lam: float, s: float, variant: dict) -> dict:
    """Coefficients (rad at |q| = s) of the fields' phases under a model variant: odd (coma cos, coma sin, trefoil
    cos 3t, trefoil sin 3t) and even (cos 2t, sin 2t, cos 4t, sin 4t) beyond the data set's Cs."""
    t, r, e = (np.asarray(fields[k], np.float64) for k in ("tilt_A", "trefoil_A", "tetra_A"))
    f = 2 * math.pi * lam ** 2 * s ** 3
    odd = np.r_[variant["tilt_sign"] * f * t, variant["trefoil_sign"] * variant["trefoil_factor"] * f * r]
    l4 = math.pi * lam ** 3 * s ** 4
    pair_a, pair_b = (e[:2], e[2:]) if variant["tetra_order"] == "star_first" else (e[2:], e[:2])
    even = -variant["tetra_sign"] * l4 * np.r_[2 * pair_a, 0.5 * pair_b]
    return dict(odd=odd.tolist(), even=even.tolist())


VARIANTS = {
    "model": dict(tilt_sign=1, trefoil_sign=1, trefoil_factor=1 / 3, tetra_sign=1, tetra_order="star_first"),
    "tilt sign flipped": dict(tilt_sign=-1, trefoil_sign=1, trefoil_factor=1 / 3, tetra_sign=1, tetra_order="star_first"),
    "trefoil sign flipped": dict(tilt_sign=1, trefoil_sign=-1, trefoil_factor=1 / 3, tetra_sign=1,
                                 tetra_order="star_first"),
    "trefoil factor 1": dict(tilt_sign=1, trefoil_sign=1, trefoil_factor=1.0, tetra_sign=1, tetra_order="star_first"),
    "tetra sign flipped": dict(tilt_sign=1, trefoil_sign=1, trefoil_factor=1 / 3, tetra_sign=-1,
                               tetra_order="star_first"),
    "tetra pairs swapped": dict(tilt_sign=1, trefoil_sign=1, trefoil_factor=1 / 3, tetra_sign=1,
                                tetra_order="fourfold_first"),
}


def compare(a):
    from celeris.engine import Optics
    from public_record import public_arguments
    cs = np.load(a.cs, allow_pickle=False)
    fields = {}
    for k, n in (("tilt_A", 2), ("trefoil_A", 2), ("tetra_A", 4)):
        v = np.asarray(cs[f"ctf/{k}"], np.float64).reshape(len(cs), n)
        fields[k] = np.median(v, 0).tolist()
    fields["cs_mm"] = float(np.median(cs["ctf/cs_mm"]))
    kv = float(np.median(cs["ctf/accel_kv"]))
    groups = np.unique(cs["ctf/exp_group_id"]).tolist()
    lam = Optics(kv, fields["cs_mm"], 0.1).wavelength
    with open(a.fit) as fh:
        fit = json.load(fh)
    s = fit["s_max"]
    meas_odd = np.asarray(fit["odd_at_q"], np.float64)
    # the even fit's u^4 terms (1, cos 2t, sin 2t, cos 4t, sin 4t) at u = s / even_s: at |q| = s
    meas_even = None if fit.get("even_u4") is None else \
        (np.asarray(fit["even_u4"], np.float64)[1:5] * (s / fit["even_s"]) ** 4)
    rows = {}
    for name, v in VARIANTS.items():
        p = predicted(fields, lam, s, v)
        po, pe = np.asarray(p["odd"]), np.asarray(p["even"])
        row = dict(predicted_odd=np.round(po, 5).tolist(), odd_rms_residual=float(np.sqrt(np.mean((meas_odd - po) ** 2))))
        if meas_even is not None:
            row.update(predicted_even=np.round(pe, 5).tolist(),
                       even_rms_residual=float(np.sqrt(np.mean((meas_even - pe) ** 2))))
        rows[name] = row
    rec = dict(arguments=public_arguments(a, case=a.case), voltage_kv=kv, exposure_groups=len(groups),
               fields=fields, particles=fit["n"], reference=fit["reference"], band_to_a=fit["resolution_a"],
               s_max=s, measured_odd=np.round(meas_odd, 5).tolist(),
               measured_even=None if meas_even is None else np.round(meas_even, 5).tolist(),
               measured_mag=fit["mag"], heldout_z=fit.get("heldout_z"), gain_pct=fit.get("gain_pct"),
               order="odd: coma cos, coma sin, trefoil cos 3t, trefoil sin 3t; even: cos 2t, sin 2t, cos 4t, sin 4t "
                     "(rad at |q| = s_max, beyond the data set's Cs)",
               variants=rows)
    print(json.dumps(rec, indent=1))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rec, fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--cs", required=True)
    m.add_argument("--work", required=True)
    m.add_argument("--particle-a", type=float, required=True)
    m.add_argument("--ref-dir")
    m.add_argument("--res-a", type=float)
    m.add_argument("--gpu", type=int)
    m.add_argument("--n-optics", type=int, default=40000)
    c = sub.add_parser("compare")
    c.add_argument("--case", required=True)
    c.add_argument("--cs", required=True)
    c.add_argument("--fit", required=True)
    c.add_argument("--out")
    a = ap.parse_args()
    measure(a) if a.cmd == "measure" else compare(a)


if __name__ == "__main__":
    main()

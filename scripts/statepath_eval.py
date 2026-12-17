# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Validation of StatePathway ("Landscape and pathway") on data with a known answer.

    python scripts/statepath_eval.py synthetic ROOT [--n 20000] [--iters 12] [--bootstrap 50]
    python scripts/statepath_eval.py model ROOT --cif 6cvm.cif [--res 8] [--n 30000] [--bootstrap 30]

synthetic: scripts/latent_demo_project.py --states (domain A of a blob particle in three states of KNOWN populations
0.6 / 0.3 / 0.1 at u = 0 / -0.6 / +0.6, i.e. true Delta G 0.69 and 1.79 kT, order B - A - C), images with CTF and noise,
Modes3D solved on them; then a StatePathway job on that Modes3D job, its particles reconstructed from the simulated
images (the job's session and particle loading replaced by the simulation: no stacks on disk). Prints the recovered
populations, Delta G with errors, barriers, the order, the direction with and without an anchor, and the same landscape
without deconvolution.

model: an atomic model with a known domain motion (modelmorph_eval's 6CVM case: chain A, domain 5 turned 0 / 7.5 / 15
degrees about a hinge) as a three-state system written as a Modes3D-like job (mean = the 7.5 degree map, one mode = the
difference of the end states' maps) whose particles sit in three states of known populations (0.3 / 0.6 / 0.1, stored
posterior sd); the StatePathway job docks the model into the mean map and queues a Model along a motion job on its
states, run here, which must recover the rotation of the moving domain in each state (no images: the states' maps are
the latent model's).
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from celeris import statepath as sp  # noqa: E402
from celeris.project import Project  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _demo():
    import importlib.util
    spec = importlib.util.spec_from_file_location("latent_demo", os.path.join(HERE, "latent_demo_project.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fake_posed(prj, ex, ref, n, keep):
    """The posed particles of the simulation (as jobs._posed_particles would give them from stacks)."""
    import pandas as pd
    t = prj.table(ref, "particles").read()
    parts = pd.DataFrame(dict(celUid=np.asarray(t["uid"], np.int64), celMovie=np.asarray(t["movie"], np.int64)))
    src = SimpleNamespace(parts=parts, apix=float(keep["clf"].box_a / keep["clf"].bmax), N=n, box=keep["clf"].bmax)

    def posed(project, job, C, s, log):
        row, ok = sp._match(parts["celUid"].to_numpy(), C["uid"])
        assert ok.all()
        poses = dict(rot=np.asarray(t["rot"], np.float32), tilt=np.asarray(t["tilt"], np.float32),
                     psi=np.asarray(t["psi"], np.float32), fit=np.ones(n, np.float32))
        tt = np.stack([np.asarray(t["shift_x_a"]), np.asarray(t["shift_y_a"])], 1)
        return dict(pj=ex, qj=ref, src=src, poses=poses, t_start=tt, half=np.asarray(t["half"]), row=row)

    def session(project, job, P, s, max_res, log):
        return SimpleNamespace(clf=keep["clf"]), keep["clf"], {}
    return posed, session


def synthetic(root, n=20000, iters=12, bootstrap=50, log=print):
    if os.path.exists(root):
        raise SystemExit(f"{root} exists")
    m = _demo()
    keep = {}
    t0 = time.time()
    out = m.build(root, n=n, iters=iters, states=True, keep=keep, log=log)
    prj = Project(root)
    v = prj.job(out["modes3d"])
    ex, ref = prj.job(out["extract"]), prj.job(out["poses"])
    tab = prj.table(v, "particles").read()
    truth = np.asarray(tab["true_state"]).astype(int)
    pops_true = np.bincount(truth, minlength=3) / len(truth)
    log(f"[eval] simulated {n:,} particles in {time.time() - t0:.0f} s; drawn populations {np.round(pops_true, 4)}; "
        f"halves |cc| {out['half_cc']}")
    clf = keep["clf"]
    clf.p = SimpleNamespace(diameter_a=240.0)
    posed, session = fake_posed(prj, ex, ref, n, keep)
    uid_t = np.asarray(tab["uid"], np.int64)

    def match(j, summ):
        """each state matched to the true state of most of its core particles"""
        jt = prj.table(j, "particles").read()
        core = np.asarray(jt["cls"]).astype(int)
        row, ok = sp._match(np.asarray(jt["uid"], np.int64), uid_t)
        tr = truth[row]
        rows = []
        for r in summ["class_table"]:
            m_ = core == r["cls"] - 1
            maj = int(np.bincount(tr[m_], minlength=3).argmax()) if m_.any() else -1
            rows.append(dict(state=r["cls"], true_state="ABC"[maj] if maj >= 0 else "-", population=r["population"],
                             population_err=r["population_err"],
                             true_population=round(float(pops_true[maj]), 4) if maj >= 0 else None,
                             dG_kT=r["dG_kT"], dG_err_kT=r["dG_err_kT"],
                             true_dG_kT=round(float(-np.log(pops_true[maj] / pops_true.max())), 3) if maj >= 0 else None,
                             core=r["particles"], core_purity=round(float((tr[m_] == maj).mean()), 4) if m_.any() else None,
                             resolution_a=r.get("resolution_a")))
        names = {r["state"]: r["true_state"] for r in rows}
        sad = [dict(between=names.get(x["a"], "?") + "-" + names.get(x["b"], "?"),
                    barriers_kT=[x["barrier_from_a_kT"], x["barrier_from_b_kT"]],
                    errors_kT=[x["barrier_from_a_err_kT"], x["barrier_from_b_err_kT"]]) for x in summ["saddles"]]
        return dict(states=rows, route=[names.get(k, "?") for k in summ["route"]], directed=summ["directed"],
                    reason=summ["direction_reason"], saddles=sad, smoothing=summ["smoothing"], dims=summ["dims"],
                    noise_source=summ["noise_source"], observed_barriers=summ["observed_barriers"], names=names)
    runs = [("2D (reproducible modes)", dict(), True), ("1D (mode 1)", dict(modes="1"), True),
            ("1D, no deconvolution", dict(modes="1", deconvolve=False), False),
            ("1D, anchored: B first", dict(modes="1"), False)]
    rep = dict(n=n, drawn=np.round(pops_true, 4).tolist(), half_cc=out["half_cc"],
               truth="A u=0 (pop 0.6), B u=-0.6 (0.3), C u=+0.6 (0.1); order B - A - C")
    for name, kw, recon in runs:
        s = sp.StatePathwaySettings(bootstrap=bootstrap, reconstruct=recon, **kw)
        if name.startswith("1D, anchored"):
            names = rep["1D (mode 1)"]["names"]
            s.anchor_state = next(k for k, v in names.items() if v == "B")
        j = sp.state_pathway_job(prj, v.id, s=s, label=name.split(" ")[0] + "_" + str(len(rep)))
        t1 = time.time()
        summ = sp.state_pathway(prj, j, s, log=lambda *a: None, session=session, posed=posed)
        prj.set_status(j, "finished", summ)
        rep[name] = match(j, summ)
        rep[name]["seconds"] = round(time.time() - t1, 1)
        log(f"[eval] {name}: {summ['states']} states, route {rep[name]['route']} ({time.time() - t1:.0f} s)")
    for v_ in rep.values():
        if isinstance(v_, dict):
            v_.pop("names", None)
    print(json.dumps(rep, indent=1))
    return rep


def model_case(root, cif, res=8.0, n=30000, bootstrap=30, log=print, **settings):
    """A Modes3D-like job of a known domain motion (6CVM chain A, domain 5 turned 0 -> 15 degrees about its hinge;
    modelmorph_eval.Hinge): mean = the map at 7.5 degrees, one mode = map(15) - map(0); particles in three states at
    z = -1.5 / 0 / +1.5 (0, 7.5 and 15 degrees; populations 0.3 / 0.6 / 0.1, spread 0.15, measurement noise 0.3 as a
    stored posterior sd). The job docks chain A (theta 0) into the mean map, fits it along the route and must recover
    each state's domain angle."""
    import importlib.util
    from celeris import gpu
    from celeris import modelmorph as mm
    from celeris import modelval as mv
    spec = importlib.util.spec_from_file_location("mm_eval", os.path.join(HERE, "modelmorph_eval.py"))
    me = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(me)
    if os.path.exists(root):
        raise SystemExit(f"{root} exists")
    dev = gpu.default()
    t0 = time.time()
    H = me.Hinge(cif)
    maps = {th: H.map(th, res, dev).cpu().numpy() for th in (0.0, 7.5, 15.0)}
    mean = maps[7.5]
    D = maps[15.0] - maps[0.0]
    nrm = float(np.sqrt((D.astype(np.float64) ** 2).sum()))
    u = (D / nrm).astype(np.float32)
    sd = nrm / 3.0
    true_angles = {th: H.true_angle(th)[0] for th in (0.0, 7.5, 15.0)}
    log(f"[eval] model maps at {res:g} A ({time.time() - t0:.0f} s); true domain angles {true_angles}")
    rng = np.random.default_rng(3)
    states = ((-1.5, 0.3, 0.0), (0.0, 0.6, 7.5), (1.5, 0.1, 15.0))
    k = rng.choice(3, n, p=[s[1] for s in states])
    z = np.array([s[0] for s in states])[k] + 0.15 * rng.standard_normal(n)
    v = 0.3 ** 2
    zhat = z + np.sqrt(v) * rng.standard_normal(n)
    s2 = v / (1 + v)
    ez = zhat * (1 - s2)
    prj = Project(root)
    uid = np.arange(1, n + 1, dtype=np.int64) * 104729 + 7
    movie = (np.arange(n) // 60).astype(np.int64) + 1
    half = (np.arange(n) % 2).astype(np.uint8)
    ex = prj.new_job("Extract", dict(note="model case: uids only"), [], "model_case")
    prj.table(ex, "particles").write(dict(uid=uid), movie)
    prj.set_status(ex, "finished", dict(particles=n))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "poses")
    zero = np.zeros(n, np.float32)
    prj.table(ref, "particles").write(dict(uid=uid, rot=zero, tilt=zero, psi=zero, shift_x_a=zero, shift_y_a=zero,
                                           half=half), movie)
    prj.write_mrc(ref.out("map.mrc"), mean, me.APIX)
    prj.set_status(ref, "finished", dict(particles=n, resolution_a=res))
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=1, filter_res_a=res, particles=ex.id, poses=ref.id, mask=None,
                                     half_check=True), [ex, ref], "hinge")
    prj.write_mrc(mj.out("mean.mrc"), mean, me.APIX)
    prj.write_mrc(mj.out("mode_01.mrc"), u, me.APIX)
    prj.table(mj, "particles").write(dict(uid=uid, mode_1=ez.astype(np.float32),
                                          mode_1_sd=np.full(n, np.sqrt(s2), np.float32),
                                          true_state=k.astype(np.float32)), movie)
    prj.set_status(mj, "finished", dict(particles=n, n_modes=1, filter_res_a=res, map_box=me.BOX, map_apix=me.APIX,
                                        modes=[dict(mode=1, sd=sd, sd_rel_mean=0.1, half_cc=0.9, status="reproducible",
                                                    display_res_a=res)]))
    mpath = os.path.join(root, "chainA_theta0.cif")
    mv.write_cif(mpath, H.m, "chainA")
    s = sp.StatePathwaySettings(model=mpath, bootstrap=bootstrap, reconstruct=False, iters=100, **settings)
    j = sp.state_pathway_job(prj, mj.id, s=s, label="hinge")
    t1 = time.time()
    summ = sp.state_pathway(prj, j, s, log=log)
    prj.set_status(j, "finished", summ)
    # the models of the states: the Model along a motion job the pathway queued on its states, run here
    mj2 = prj.job(summ["models_job"])
    ms = mm.run_model_morph(prj, mj2, log=log)
    prj.set_status(mj2, "finished", ms)
    # each state's model against the truth: domain 5's angle relative to the rest, from the theta 0 model
    tab = summ["class_table"]
    jt = prj.table(j, "particles").read()
    core = np.asarray(jt["cls"]).astype(int)
    row, _ = sp._match(np.asarray(jt["uid"], np.int64), uid)
    tr = k[row]
    out = dict(res_a=res, n=n, true_angles=true_angles, drawn=np.round(np.bincount(k) / n, 4).tolist(), states=[],
               seconds=round(time.time() - t1, 1), placement=summ["presence"]["placement"],
               consensus=summ["presence"].get("consensus"), route=summ["route"], models_job=mj2.name)
    idx = H.res["idx"]
    keys = H.res["key"]
    P0 = H.m.xyz[idx]
    for r in tab:
        m_ = core == r["cls"] - 1
        maj = int(np.bincount(tr[m_], minlength=3).argmax())
        th = states[maj][2]
        f = r["cls"]
        fi = summ["route"].index(f) if f in summ["route"] else None
        if fi is None:
            continue
        mk = mv.read_model(os.path.join(mj2.path, "frames", f"frame_{fi:02d}.pdb"))
        rk = mm.residue_atoms(mk)
        pos = {kk: i for i, kk in enumerate(rk["key"].tolist())}
        sel = np.array([pos.get(kk, -1) for kk in keys.tolist()])
        ok = sel >= 0
        Q = np.full_like(P0, np.nan)
        Q[ok] = mk.xyz[rk["idx"][sel[ok]]]
        rest, mov = H.res_rest & ok, H.res_move & ok
        rel = mm.relative_motion(P0[rest], Q[rest], P0[mov], Q[mov])
        T = H.at(th).xyz[idx]
        R_, t_ = mm.kabsch(Q[rest], T[rest])
        rms5 = float(np.sqrt(((((Q[mov] @ R_.T) + t_) - T[mov]) ** 2).sum(1).mean()))
        ft = (ms.get("frames_table") or [{}] * (fi + 1))[fi]
        out["states"].append(dict(state=f, true_theta=th, true_angle=round(true_angles[th], 2),
                                  recovered_angle=round(float(rel["angle_deg"]), 2), domain5_rmsd_a=round(rms5, 2),
                                  population=r["population"], population_err=r["population_err"],
                                  true_population=round(float((k == maj).mean()), 4), dG_kT=r["dG_kT"],
                                  dG_err_kT=r["dG_err_kT"], cc_mask=ft.get("cc_mask")))
        log(f"[eval] state {f} (theta {th}): domain 5 at {rel['angle_deg']:.2f} deg (truth {true_angles[th]:.2f}), "
            f"rmsd {rms5:.2f} A after superposing the rest")
    out["bodies"] = ms.get("bodies")
    print(json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("synthetic")
    a1.add_argument("root")
    a1.add_argument("--n", type=int, default=20000)
    a1.add_argument("--iters", type=int, default=12)
    a1.add_argument("--bootstrap", type=int, default=50)
    a2 = sub.add_parser("model")
    a2.add_argument("root")
    a2.add_argument("--cif", required=True)
    a2.add_argument("--res", type=float, default=8.0)
    a2.add_argument("--n", type=int, default=30000)
    a2.add_argument("--bootstrap", type=int, default=30)
    a2.add_argument("--rigid-bodies", default=None, help="rigid_bodies passed to the Model along a motion job")
    a = ap.parse_args(argv)
    if a.cmd == "synthetic":
        synthetic(a.root, a.n, a.iters, a.bootstrap)
    else:
        kw = {} if a.rigid_bodies is None else dict(rigid_bodies=a.rigid_bodies)
        model_case(a.root, a.cif, a.res, a.n, a.bootstrap, **kw)


if __name__ == "__main__":
    main()

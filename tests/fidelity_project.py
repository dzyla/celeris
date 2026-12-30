# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A synthetic project of catalog entries, particle tables and small map files for tests/test_job_fidelity.py: one job
of every kind a job form offers as an input (an extraction, a 2D classification and selections of it, a refinement,
3D classifications with classes, a multi-model ab initio, a sharpening, masks, CTF refinement, polishing, symmetry
expansion, subtraction, ...). Nothing runs, no GPU."""
import json
import os

import numpy as np
import torch

from celeris import jobs, jobspec
from celeris.project import Project

N = 60


def poses(n, rng, **extra):
    return dict(uid=np.arange(n, dtype=np.int64), rot=rng.uniform(-180, 180, n).astype(np.float32),
                tilt=rng.uniform(0, 180, n).astype(np.float32), psi=rng.uniform(-180, 180, n).astype(np.float32),
                shift_x_a=np.zeros(n, np.float32), shift_y_a=np.zeros(n, np.float32),
                half=(np.arange(n) % 2).astype(np.uint8), fit=np.ones(n, np.float32), **extra)


def maps(job, prefix="", box=24, apix=2.0):
    from celeris import abinitio as ab
    g = torch.linspace(-1, 1, box)
    r = torch.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    v = torch.exp(-(r / 0.4) ** 2)
    for nm in ("map", "map_nomask", "half1_unfil", "half2_unfil"):
        ab._save_mrc(job.out(f"{prefix}{nm}.mrc"), v, apix)
    ab._save_mrc(job.out(f"{prefix}mask.mrc"), (r < 0.8).float(), apix)


def classes3d(prj, j, n, sizes, rng, res=None):
    """Particle table with a cls column (0-based), classNN_ maps and fsc files, a class table in the summary."""
    tab = []
    cls = np.concatenate([np.full(k, i, np.int16) for i, k in enumerate(sizes)])
    prj.table(j, "particles").write(poses(len(cls), rng, cls=cls), np.ones(len(cls), np.uint32))
    for k in range(1, n + 1):
        maps(j, f"class{k:02d}_")
        r = (res or [3.5 + k for k in range(n)])[k - 1]
        tab.append(dict(cls=k, particles=int(sizes[k - 1]), share=round(sizes[k - 1] / sum(sizes), 3), resolution_a=r))
        with open(j.out(f"class{k:02d}_fsc.json"), "w", encoding="utf-8") as f:
            json.dump(dict(box_a=48.0, resolution_a=r, curves=dict(corrected=[1.0] * 13)), f)
    prj.set_status(j, "finished", dict(particles=int(sum(sizes)), classes=n, class_table=tab, box=24, apix=2.0))


def build(root) -> dict:
    rng = np.random.default_rng(1)
    prj = Project(str(root))
    mc = prj.new_job("MotionCtf", dict(movies=99, apix=1.0, bin=1, kv=300.0, cs_mm=2.7, amp_contrast=0.1), [], "m")
    prj.set_status(mc, "finished", dict(micrographs=3))
    pk = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=40.0), [mc], "p")
    prj.set_status(pk, "finished", dict(picks=N))
    ex = prj.new_job("Extract", dict(picks=pk.id, micrographs=mc.id, box=24, out_apix=2.0, box_a_used=48.0,
                                     particle_a=30.0, dark=True), [pk], "fake")
    prj.table(ex, "particles").write(dict(uid=np.arange(N, dtype=np.int64), x_a=np.arange(N, dtype=np.float32) * 100,
                                          y_a=np.zeros(N, np.float32)), np.ones(N, np.uint32))
    prj.set_status(ex, "finished", dict(particles=N, box=24))
    c2 = prj.new_job("Class2D", jobspec.params_of(jobs.Class2DSettings()) | dict(particles=ex.id, n_classes=5), [ex], "c2")
    prj.table(c2, "particles").write(dict(uid=np.arange(N, dtype=np.int64), cls=(np.arange(N) % 5).astype(np.int16)),
                                     np.ones(N, np.uint32))
    prj.write_mrc(c2.out("classes.mrcs"), np.zeros((5, 8, 8), np.float32), 1.0)
    prj.set_status(c2, "finished", dict(particles=N, classes=5))
    sel = prj.select(c2, np.arange(50), "kept")                                  # Select of 2D classes
    prj.update_params(sel, classes=[1, 2, 3, 4])
    r3 = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(particles=sel.id), [sel], "r3")
    prj.table(r3, "particles").write(poses(50, rng), np.ones(50, np.uint32))
    maps(r3)
    prj.set_status(r3, "finished", dict(resolution_a=3.2, sym="C1", particles=50, box=24, apix=2.0,
                                        fsc_solvent=[1.0] * 13))
    het = prj.new_job("HeteroRefine", dict(particles=sel.id, poses=r3.id, references=[str(r3.id)] * 3), [sel, r3],
                      "het")
    classes3d(prj, het, 3, [17, 17, 16], rng, res=[3.5, 6.0, 9.0])
    c3 = prj.new_job("Class3D", jobspec.params_of(__import__("celeris.class3d", fromlist=["x"]).Class3DSettings())
                     | dict(particles=sel.id, poses=r3.id, n_classes=4), [sel, r3], "c3")
    classes3d(prj, c3, 4, [20, 10, 10, 10], rng)
    mask = prj.new_job("MaskCreate", dict(map=r3.id), [r3], "m")
    from celeris import abinitio as ab
    ab._save_mrc(mask.out("mask.mrc"), torch.ones(24, 24, 24), 2.0)
    prj.set_status(mask, "finished", {})
    sh = prj.new_job("Sharpen", dict(refine=r3.id), [r3], "sh")
    ab._save_mrc(sh.out("sharpened.mrc"), torch.ones(24, 24, 24), 2.0)
    prj.set_status(sh, "finished", dict(resolution_a=3.2))
    ctf = prj.new_job("CtfRefine", dict(refine=r3.id, particles=ex.id, select=sel.id, picks=pk.id, micrographs=mc.id,
                                        box=24, out_apix=2.0, box_a_used=48.0, particle_a=30.0, dark=True), [r3, sel],
                      "ctf")                                       # (the extraction's params, as ctf_refine_job copies them)
    prj.set_status(ctf, "finished", dict(refined=50))
    pol = prj.new_job("Polish", dict(refine=r3.id, particles=ex.id, picks=pk.id, micrographs=mc.id, box=24, out_apix=2.0),
                      [r3, sel], "pol")
    prj.set_status(pol, "finished", dict(particles=50, box=24))
    sx = prj.new_job("SymExpand", dict(poses=r3.id, particles=sel.id, sym="C2"), [sel, r3], "sx")
    prj.table(sx, "particles").write(poses(50, rng, copy=np.zeros(50, np.int16)), np.ones(50, np.uint32))
    prj.set_status(sx, "finished", dict(particles=50, rows=100, copies=2))
    im = prj.new_job("InitialModel", dict(class2d=c2.id, n_models=1), [c2], "im")
    prj.table(im, "particles").write(poses(40, rng), np.ones(40, np.uint32))
    maps(im)
    prj.set_status(im, "finished", dict(resolution_a=8.0, particles=40))
    im2 = prj.new_job("InitialModel", dict(class2d=c2.id, n_models=2), [c2], "im2")
    classes3d(prj, im2, 2, [20, 20], rng, res=[9.0, 10.0])
    sel3 = prj.select(c3, np.arange(0, 20), "c3_class1")                            # Select of 3D classes
    prj.update_params(sel3, classes=[1])
    q3 = prj.new_job("Class3D", dict(particles=sel.id, poses=r3.id, n_classes=3), [sel, r3], "queued")
    prj.set_status(q3, "queued")
    pj = prj.new_job("Projections", dict(map=r3.id, mode="views"), [r3], "pj")      # Generate projections: 6 views
    prj.write_mrc(pj.out("projections.mrcs"), np.zeros((6, 24, 24), np.float32), 2.0)
    prj.set_status(pj, "finished", dict(projections=6, box=24, apix=2.0, sym="C1", mode="views"))
    return dict(pj=pj, prj=prj, mc=mc, pk=pk, ex=ex, c2=c2, sel=sel, r3=r3, het=het, c3=c3, mask=mask, sh=sh, ctf=ctf,
                pol=pol, sx=sx, im=im, im2=im2, sel3=sel3, q3=q3)


# ------------------------------------------------------------------------------------------------ every job type
# build_all: the project above plus one finished job of every registered job type (and the variants whose holdings
# differ: a VolumeTools job that moved poses and one that did not, an ImportMap with and without half maps / mask),
# each with the files its holdings need (poses tables, maps, masks, picks, models, tilt series). The job connection
# audit (scripts/job_connections_audit.py, tests/test_job_connections.py) makes every job type on each of them.
CIF = """data_m
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
ATOM 1 N N ALA A 1 20.0 24.0 24.0 1.0 30.0 1 A
ATOM 2 C CA ALA A 1 21.4 24.0 24.0 1.0 30.0 1 A
ATOM 3 C C ALA A 1 22.0 25.4 24.0 1.0 30.0 1 A
ATOM 4 O O ALA A 1 21.3 26.4 24.0 1.0 30.0 1 A
ATOM 5 N N ALA A 2 23.3 25.5 24.0 1.0 30.0 2 A
ATOM 6 C CA ALA A 2 24.0 26.8 24.0 1.0 30.0 2 A
ATOM 7 C C ALA A 2 25.5 26.6 24.0 1.0 30.0 2 A
ATOM 8 O O ALA A 2 26.0 25.5 24.0 1.0 30.0 2 A
"""


def _done(prj, j, **summary):
    prj.set_status(j, "finished", dict(summary))
    return prj.job(j.id)


def _poses_job(prj, j, n=50, rng=None, maps_=True, **summary):
    prj.table(j, "particles").write(poses(n, rng or np.random.default_rng(j.id)), np.ones(n, np.uint32))
    if maps_:
        maps(j)
    return _done(prj, j, **{**dict(resolution_a=4.0, sym="C1", particles=n, box=24, apix=2.0), **summary})


def build_all(root) -> dict:
    """build() and one finished job of every job type (J[type]; variants J["type:variant"])."""
    from celeris import abinitio as ab
    P = build(root)
    prj = P["prj"]
    rng = np.random.default_rng(2)
    J = {}
    mc, pk, ex, c2, sel, r3 = (P[k] for k in ("mc", "pk", "ex", "c2", "sel", "r3"))
    for t, k in (("MotionCtf", "mc"), ("Pick", "pk"), ("Extract", "ex"), ("Class2D", "c2"), ("Select", "sel"),
                 ("Select:3d", "sel3"), ("Refine3D", "r3"), ("HeteroRefine", "het"), ("Class3D", "c3"),
                 ("MaskCreate", "mask"), ("Sharpen", "sh"), ("CtfRefine", "ctf"), ("Polish", "pol"), ("SymExpand", "sx"),
                 ("InitialModel", "im"), ("InitialModel:2", "im2"), ("Projections", "pj")):
        J[t] = prj.job(P[k].id)

    def new(t, params, ins=(), label="x"):
        return prj.new_job(t.split(":")[0], params, list(ins), label)

    # -- movies, micrographs, picks
    # three movies with a micrograph each in mc (the particles' tables put every particle on movie 1): positions a
    # learned picker trains on lie on mc's micrographs (deeppick.positives_problem)
    J["Import"] = prj.import_movies([f"/nonexistent/m{i}.tif" for i in (1, 2, 3)], "/nonexistent",
                                    params=dict(movies="/nonexistent/*.tif"), label="x", fingerprint="path")
    prj.add_micrographs(mc, [(int(m), mc.per_movie("Micrographs", prj.movie(int(m)), ".mrc"), 1.0, (512, 512), None, {})
                             for m in prj.movies(J["Import"])["id"]])
    prj.update_params(mc, movies=J["Import"].id)
    J["DownloadEMPIAR"] = _done(prj, new("DownloadEMPIAR", dict(entry="10025")))
    J["ImportMicrographs"] = _done(prj, new("ImportMicrographs", dict(micrographs_job=mc.id)), micrographs=3)
    # RefitCtf: its job is stored as a MotionCtf job (refit_from); J holds it as its form made it (ctfrefit.form_view)
    from celeris import ctfrefit
    J["RefitCtf"] = ctfrefit.form_view(_done(prj, ctfrefit.refit_job(prj, mc.id, ctfrefit.RefitCtfSettings()),
                                             micrographs=3))
    for t in ("Curate", "Starred", "BestMicrographs", "MicrographSubset"):
        J[t] = _done(prj, new(t, dict(micrographs=mc.id, particles=sel.id, poses=r3.id,
                                        **({"sets": [mc.id]} if t == "MicrographSubset" else {})), [mc]), micrographs=2,
                     accepted=2, set_micrographs=2)
    picks = dict(x_a=np.array([100.0, 200.0], np.float32), y_a=np.array([100.0, 200.0], np.float32),
                 score=np.ones(2, np.float32), keep=np.ones(2, np.uint8))

    def picks_table(j):                              # two kept picks on movie 1 (a micrograph of mc)
        prj.table(j, "picks").write(picks, np.ones(2, np.uint32))
    picks_table(pk)
    for k in ("ctf", "pol"):                         # the particles they corrected (r3's, by uid)
        prj.table(P[k], "particles").write(dict(uid=np.arange(50, dtype=np.int64)), np.ones(50, np.uint32))
    for t in ("ManualPick", "DeepPick", "ReviewPicks", "FilamentPick", "FilamentNet", "ImportPicks"):
        J[t] = new(t, dict(micrographs=mc.id, picks=pk.id, diameter_a=40.0), [mc])
        picks_table(J[t])
        J[t] = _done(prj, J[t], picks=2)
    J["TemplateMatch"] = new("TemplateMatch", dict(micrographs=mc.id, template=r3.id, diameter_a=40.0), [mc, r3])
    maps(J["TemplateMatch"])
    ab._save_mrc(J["TemplateMatch"].out("template.mrc"), torch.ones(24, 24, 24), 2.0)
    picks_table(J["TemplateMatch"])
    J["TemplateMatch"] = _poses_job(prj, J["TemplateMatch"], maps_=False, picks=50)
    J["ExportPicks"] = _done(prj, new("ExportPicks", dict(picks=pk.id), [pk]))
    # -- particles
    imx = new("Extract", dict(imported=True, micrographs=mc.id, picks=0, box=24, out_apix=2.0, box_a_used=48.0), [mc],
              "imported")
    prj.table(imx, "particles").write(dict(uid=np.arange(N, dtype=np.int64) + 1000, x_a=np.zeros(N, np.float32),
                                           y_a=np.zeros(N, np.float32)), np.ones(N, np.uint32))
    imx = _done(prj, imx, particles=N, box=24)
    ip = new("ImportParticles", dict(particles=imx.id, path="/nonexistent/x.star"), [imx])
    p_ = poses(N, rng)
    p_["uid"] = p_["uid"] + 1000
    prj.table(ip, "particles").write(p_, np.ones(N, np.uint32))
    J["ImportParticles"] = _done(prj, ip, particles=N, box=24, apix=2.0)
    J["Extract:imported"] = imx
    ps = new("ParticleSets", dict(particles=[sel.id], poses=r3.id, source=ex.id), [ex, sel, r3])
    prj.table(ps, "particles").write(dict(uid=np.arange(50, dtype=np.int64)), np.ones(50, np.uint32))
    J["ParticleSets"] = _done(prj, ps, particles=50)
    J["ClassAverages"] = new("ClassAverages", dict(class2d=c2.id, particles=ex.id, classes_job=c2.id), [c2, ex])
    prj.write_mrc(J["ClassAverages"].out("classes.mrcs"), np.zeros((5, 24, 24), np.float32), 2.0)
    J["ClassAverages"] = _done(prj, J["ClassAverages"], classes=5)
    J["RebalanceViews"] = new("RebalanceViews", dict(particles=r3.id, poses=r3.id), [r3])
    rsel = prj.select(r3, np.arange(30), "rebalanced")
    prj.update_params(J["RebalanceViews"], select=rsel.id)
    J["RebalanceViews"] = _done(prj, J["RebalanceViews"], kept=30)
    J["Select:rebalanced"] = prj.job(rsel.id)
    for t in ("Reconstruct", "Sieve"):
        J[t] = _poses_job(prj, new(t, dict(particles=sel.id, poses=r3.id, refine=r3.id, sym="C1"), [sel, r3]))
    J["LocalRefine"] = _poses_job(prj, new("LocalRefine", dict(particles=sel.id, poses=r3.id, mask=P["mask"].id,
                                                               reference=r3.id), [sel, r3, P["mask"]]))
    sub = new("Subtract", dict(particles=sel.id, poses=r3.id, mask=P["mask"].id, source=ex.id), [sel, r3, P["mask"]])
    J["Subtract"] = _poses_job(prj, sub, maps_=False)
    sp = new("SubParticles", dict(particles=sel.id, poses=r3.id, reconstruct=True, sym="C1"), [sel, r3])
    J["SubParticles"] = _poses_job(prj, sp)
    sp2 = new("SubParticles", dict(particles=sel.id, poses=r3.id, reconstruct=False, sym="C1"), [sel, r3], "norec")
    J["SubParticles:no_map"] = _poses_job(prj, sp2, maps_=False)
    J["MultiBody"] = new("MultiBody", dict(particles=sel.id, poses=r3.id, masks=[P["mask"].id]), [sel, r3])
    for nm in ("composite_map", "map", "map_nomask", "half1_unfil", "half2_unfil"):
        ab._save_mrc(J["MultiBody"].out(f"{nm}.mrc"), torch.ones(24, 24, 24), 2.0)
    J["MultiBody"] = _done(prj, J["MultiBody"], resolution_a=4.5, box=24, apix=2.0)
    J["RefineChain"] = _done(prj, new("RefineChain", dict(refine=r3.id), [r3]))
    md = new("Modes3D", dict(particles=sel.id, poses=r3.id, n_modes=2), [sel, r3])
    prj.table(md, "particles").write(dict(uid=np.arange(50, dtype=np.int64), mode_1=np.zeros(50, np.float32),
                                          mode_2=np.zeros(50, np.float32)), np.ones(50, np.uint32))
    maps(md)
    J["Modes3D"] = _done(prj, md, n_modes=2, particles=50, box=24, apix=2.0,
                         modes=[dict(mode=1, half_cc=0.9), dict(mode=2, half_cc=0.8)])
    for t in ("ModeMaps", "StatePathway"):
        j = new(t, dict(modes3d=md.id, latent=md.id, particles=sel.id, poses=r3.id, kind="clusters", n_classes=2),
                [md, sel, r3])
        classes3d(prj, j, 2, [25, 25], rng)
        J[t] = prj.job(j.id)
    for t in ("MapScore", "ParticleCurve", "ExportParticles"):
        J[t] = _done(prj, new(t, dict(particles=sel.id, poses=r3.id, map=r3.id), [sel, r3]), particles=50)
    J["AmyloidInitialModel"] = new("AmyloidInitialModel", dict(class2d=c2.id), [c2])
    maps(J["AmyloidInitialModel"])
    J["AmyloidInitialModel"] = _done(prj, J["AmyloidInitialModel"], crossover_a=780.0, twist_deg=-1.1, rise_a=4.75)
    # -- maps
    J["DensityModify"] = new("DensityModify", dict(maps=r3.id), [r3])
    maps(J["DensityModify"])
    J["DensityModify"] = _done(prj, J["DensityModify"], resolution_a=3.7, box=24, apix=2.0)
    vt = new("VolumeTools", dict(operation="flip_hand", map=r3.id), [r3])
    maps(vt)
    J["VolumeTools"] = _done(prj, vt, operation="flip_hand", box=24, apix=2.0)
    vp = new("VolumeTools", dict(operation="shift_map", map=r3.id, move_poses=True, poses_from=r3.id), [r3], "moved")
    J["VolumeTools:poses"] = _poses_job(prj, vp, operation="shift_map")
    from celeris.jobinputs import images_of
    prj.update_params(vp, particles=images_of(prj, r3).id, aligned_to=prj.aligned_particles(r3).id, poses_from=r3.id,
                      poses_class=0)         # as voltools.move_poses records them
    im = new("ImportMap", dict(path="/nonexistent/x.mrc", sym="C1"), [], "full")
    maps(im)
    J["ImportMap"] = _done(prj, im, box=24, apix=2.0, sym="C1", half_maps=True)
    imb = new("ImportMap", dict(path="/nonexistent/y.mrc", sym="C1"), [], "bare")
    ab._save_mrc(imb.out("map.mrc"), torch.ones(24, 24, 24), 2.0)
    J["ImportMap:bare"] = _done(prj, imb, box=24, apix=2.0, sym="C1")
    hs = new("HelicalSearch", dict(map=r3.id), [r3])
    ab._save_mrc(hs.out("map.mrc"), torch.ones(24, 24, 24), 2.0)
    with open(hs.out("candidates.json"), "w", encoding="utf-8") as f:
        json.dump(dict(best=dict(rise_a=4.75, twist_deg=-1.0, sym="C1"), candidates=[]), f)
    J["HelicalSearch"] = _done(prj, hs, rise_a=4.75, twist_deg=-1.0)
    J["HelicalIndex"] = _done(prj, new("HelicalIndex", dict(segments=c2.id), [c2]))
    J["ModelMap"] = new("ModelMap", dict(model="m.cif", resolution_a=8.0), [])
    maps(J["ModelMap"])
    J["ModelMap"] = _done(prj, J["ModelMap"], box=24, apix=2.0, resolution_a=8.0)
    # -- atomic models
    for t in ("FitModel", "ModelFromSequence", "RefineModel", "ModelValidate", "Structor"):
        j = new(t, dict(map=r3.id, model="6CVM"), [r3])
        with open(j.out("fitted.cif"), "w", encoding="utf-8") as f:
            f.write(CIF)
        J[t] = _done(prj, j, cc_mask=0.8)
    for t in ("Interfaces", "LigandReport", "UnexplainedDensity", "ModelMorph", "PlaceMolecules"):
        J[t] = _done(prj, new(t, dict(model_job=J["FitModel"].id, map=r3.id), [J["FitModel"]]))
    # -- tomography
    tilts = {}
    for t, src in (("TomoImport", None), ("TomoMotionCtf", "TomoImport"), ("TomoAlign", "TomoMotionCtf"),
                   ("TomoReconstruct", "TomoAlign")):
        j = new(t, dict(tilts=tilts[src].id if src else None), [tilts[src]] if src else [])
        with open(j.out("tilt_series.json"), "w", encoding="utf-8") as f:
            json.dump(dict(series=[dict(ts="TS_01", n_tilts=3)]), f)
        tilts[t] = J[t] = _done(prj, j, series=1)
    for t, ins in (("TomoPick", dict(tomograms=tilts["TomoReconstruct"].id)),
                   ("TomoHandPick", dict(tomograms=tilts["TomoReconstruct"].id)),
                   ("MembraneSegment", dict(tomograms=tilts["TomoReconstruct"].id)),
                   ("TomoDewedge", dict(tomograms=tilts["TomoReconstruct"].id)),
                   ("Denoise", dict(tomograms=tilts["TomoReconstruct"].id))):
        J[t] = _done(prj, new(t, ins, [tilts["TomoReconstruct"]]))
    J["TomoExtract"] = _done(prj, new("TomoExtract", dict(picks=J["TomoPick"].id, tilts=tilts["TomoAlign"].id),
                                      [J["TomoPick"]]), particles=10)
    for t in ("TomoReconstructParticle", "TomoRefine3D"):
        j = new(t, dict(stacks=J["TomoExtract"].id, extract=J["TomoExtract"].id), [J["TomoExtract"]])
        maps(j)
        J[t] = _done(prj, j, resolution_a=8.0, box=24, apix=2.0)
    for t in ("TomoCtfRefine", "TomoPolish"):
        j = new(t, dict(stacks=J["TomoRefine3D"].id, extract=J["TomoExtract"].id), [J["TomoRefine3D"]])
        with open(j.out("tilt_series.json"), "w", encoding="utf-8") as f:
            json.dump(dict(series=[dict(ts="TS_01", n_tilts=3)]), f)
        J[t] = _done(prj, j, series=1)
    tc = new("TomoClass3D", dict(stacks=J["TomoRefine3D"].id, extract=J["TomoExtract"].id, n_classes=2),
             [J["TomoRefine3D"]])
    classes3d(prj, tc, 2, [5, 5], rng)
    J["TomoClass3D"] = prj.job(tc.id)
    # -- job types added later (at the end: the jobs above keep their numbers, tests/data/job-connections.csv its messages)
    # a refinement of the CTF-refined particles from r3's poses: a chain AttributeGains takes apart (r3 its start)
    rc = new("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(particles=P["ctf"].id, poses=r3.id),
             [P["ctf"], r3], "chain")
    J["Refine3D:chain"] = _poses_job(prj, rc, resolution_a=3.0)
    J["AttributeGains"] = _done(prj, new("AttributeGains", dict(refine=rc.id, start=r3.id), [rc, r3]), steps=[])
    J["HelicalScan"] = _done(prj, new("HelicalScan", dict(segments=c2.id), [c2]))
    J["TomoImportDynamo"] = _done(prj, new("TomoImportDynamo", dict(table="particles.tbl", tomograms="tomograms.doc",
                                                                    series=tilts["TomoReconstruct"].id), []),
                                  picks=3, tomograms=1)          # linked to a tilt-series set: TomoExtract takes it
    J["TomoCropSubvolumes"] = _done(prj, new("TomoCropSubvolumes", dict(picks=J["TomoImportDynamo"].id),
                                             [J["TomoImportDynamo"]]), particles=3, box=64)
    j = new("SubtomoRefine", dict(subvolumes=J["TomoCropSubvolumes"].id), [J["TomoCropSubvolumes"]])
    maps(j)
    J["SubtomoRefine"] = _done(prj, j, resolution_a=20.0, box=24, apix=2.0, particles=3, sym="C1")
    J["TomoExportDynamo"] = _done(prj, new("TomoExportDynamo", dict(picks=J["SubtomoRefine"].id), [J["SubtomoRefine"]]),
                                  picks=3, tomograms=1)
    J["TomoExportWarp"] = _done(prj, new("TomoExportWarp", dict(picks=J["TomoPick"].id), [J["TomoPick"]]),
                                picks=3, tomograms=1)
    # a download that placed points in its fetched tomogram: tomograms.json + the picks table, as czportal writes them
    # (a finished download holds picks only with its picks table)
    from celeris import czportal, dynamo_import
    dz = new("DownloadCZPortal", dict(dataset=10000), [])
    tomo = os.path.join(dz.data_path, "TS_1", "Tomograms", "TS_1.mrc")
    os.makedirs(os.path.dirname(tomo), exist_ok=True)
    ab._save_mrc(tomo, torch.zeros(16, 16, 16), 10.0)
    dynamo_import.write_picks(prj, dz, {1: czportal.picks_columns("TS_1", np.repeat([[4.0], [8.0], [12.0]], 3, 1), None, (16, 16, 16),
                                                                    10.0)},
                              {1: dict(path=tomo, shape_zyx=[16, 16, 16], apix=10.0, series=None, name="TS_1",
                                       z_offset_a=0.0, frame="own")})
    J["DownloadCZPortal"] = _done(prj, dz, picks=3, tomograms=1)
    J["SimulateParticles"] = _done(prj, new("SimulateParticles", dict(map=r3.id), [r3]), particles=10, box=24)
    J["SymmetryHint"] = _done(prj, new("SymmetryHint", dict(map=r3.id), [r3]), suggestion="C1")
    # the one helical symmetry job (segments and a searched map: it holds the map and, by its best family, the helix)
    hy = new("HelicalSymmetry", dict(segments=c2.id, map=r3.id), [c2, r3])
    ab._save_mrc(hy.out("map.mrc"), torch.ones(24, 24, 24), 2.0)
    with open(hy.out("candidates.json"), "w", encoding="utf-8") as f:
        json.dump(dict(best=dict(rise_a=4.75, twist_deg=-1.0, sym="C1"), candidates=[]), f)
    J["HelicalSymmetry"] = _done(prj, hy, rise_a=4.75, twist_deg=-1.0, helical_sym="C1",
                                 routes=["layer_lines", "map_search"])
    P["J"] = J
    # (last: added after the matrix was first written, so the other jobs keep their numbers in its messages)
    J["MergePicks"] = new("MergePicks", dict(picks=[pk.id, J["DeepPick"].id], micrographs=mc.id, diameter_a=40.0),
                          [pk, J["DeepPick"]])
    picks_table(J["MergePicks"])
    J["MergePicks"] = _done(prj, J["MergePicks"], picks=2)
    J["LigandRestraints"] = _done(prj, new("LigandRestraints", dict(model_job=J["FitModel"].id), [J["FitModel"]]))
    return P

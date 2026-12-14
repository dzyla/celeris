# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Preprint figure tm_ribosomes3d: the Celeris jobs behind it, in a new project of its own.

    python tm3d_jobs.py PROJECT IMAGES_DIR TEMPLATE.mrc [--emdb 4474] [--gpus 1]

1. ImportMicrographs of the motion-corrected images in IMAGES_DIR (EMPIAR-11544: 1.06 A/px, 300 kV, Cs 2.7 mm),
   Celeris's own CTF fit, copied into the project (read in place, these (1, ny, nx) MRC files fail in
   TemplateMatch: pipeline._load_mic does not drop the axis of length 1) (ImportMicrographs makes an Import and a MotionCtf job; TemplateMatch reads the MotionCtf).
2. ImportMap of TEMPLATE (the deposited cisTEM 60S template simulated from PDB 6Q8Y).
3. TemplateMatch with that template: the job's defaults (fast mode = the cascade with the low-rank sieve, 3.5 A,
   2.5 / 1.5 deg, 13 defocus planes over +-1,200 A, C1, automatic threshold for one false pick per micrograph).
4. Extract of the picks (box 512 px cut, 384 px saved) and Reconstruct at the TemplateMatch poses (compared with the
   template): a map of what the picks are - 80S ribosomes - in the template's frame.
5. ImportMap of an 80S map from EMDB (--emdb), VolumeTools align of it onto that reconstruction (the 80S in the
   frame of the 60S template's poses; aligned onto the 60S template itself it fails: score 0.26, other hand).
6. Reconstruct again with keep_duplicates (every pick: Reconstruct drops picks closer than 68 A in the image before its
   half split, but TemplateMatch keeps two picks there when they lie at different depths - stacked ribosomes), and
   PlaceMolecules of its particles (the TemplateMatch poses, each pick's own defocus) at their poses and depths on the
   micrographs of 1, drawn with the aligned 80S map, every micrograph.
7. With --seg (tm3d_segment.py's folder): ImportMap of the subunit maps (the aligned 80S and the reconstruction, each
   split into 60S and 40S), a second identical Reconstruct (a job's particles connect only once), and two
   PlaceMolecules jobs (80S parts; reconstruction parts) with two types at the same poses: 60S ice cyan, 40S amber.
Prints one JSON line per job (id, name, key numbers, summary). Re-running reuses finished jobs with the same label.
"""
import argparse
import json
import os

import celeris as cel

ap = argparse.ArgumentParser()
ap.add_argument("project")
ap.add_argument("images")
ap.add_argument("template")
ap.add_argument("--emdb", default="4474")
ap.add_argument("--gpus", default="auto")
ap.add_argument("--seg", default="", help="tm3d_segment.py's output folder: the subunit maps, a second "
                "PlaceMolecules job with them")
a = ap.parse_args()

prj = cel.open(a.project, create=True)


def done(label):
    j = prj.jobs()
    j = j[(j["label"] == label) & (j["status"] == "finished")] if len(j) else j
    return prj.job(int(j["id"].iloc[-1])) if len(j) else None


def show(r):
    print(json.dumps(dict(id=r.id, name=r.name, key=r.key, summary={k: v for k, v in (r.summary or {}).items()
                                                                     if not isinstance(v, (list, dict))})))
    return r


mics = done("lamella_images") or prj.import_micrographs(micrographs=a.images, kv=300.0, cs_mm=2.7, copy_micrographs=True,
                                                        label="lamella_images", gpus=a.gpus)
show(mics)
mics = prj.job(mics.summary["micrographs_job"])        # the MotionCtf job ImportMicrographs made (TemplateMatch's input)
show(mics)
tpl = done("6Q8Y_60S_template") or prj.import_map(path=a.template, label="6Q8Y_60S_template")
show(tpl)
tm = done("60S_defaults") or prj.template_match(mics, template=tpl, label="60S_defaults", gpus=a.gpus)
show(tm)
ex = done("tm_picks_box512_bin384") or prj.extract(tm, raw_box=512, box_px=384, label="tm_picks_box512_bin384",
                                                   gpus=a.gpus)
show(ex)
rec = done("tm_poses") or prj.reconstruct(ex, poses=tm, compare=tpl, label="tm_poses", gpus=a.gpus)
show(rec)
m80 = done(f"EMD{a.emdb}_80S") or prj.import_map(emdb_id=a.emdb, label=f"EMD{a.emdb}_80S", emdb_halves=False)
show(m80)
al = done("80S_on_tm_poses") or prj.volume_tools(map=m80, reference=rec, operation="align", label="80S_on_tm_poses",
                                                 gpus=a.gpus)
show(al)
rec_all = done("tm_poses_all") or prj.reconstruct(ex, poses=tm, compare=tpl, keep_duplicates=True, label="tm_poses_all",
                                                  gpus=a.gpus)
show(rec_all)
pm = done("ribosomes_all") or prj.place_molecules(particles=[rec_all.name], maps=[al.name], micrographs=mics,
                                                  series="all", label="ribosomes_all", gpus=a.gpus)
show(pm)

if a.seg:
    lv = json.load(open(f"{a.seg}/levels.json"))["maps"]
    parts = []
    for m in ("map80s", "rec"):
        for sub in ("60S", "40S"):
            lab = f"{m}_{sub}_{os.path.basename(a.seg.rstrip('/'))}"
            parts.append((done(lab) or prj.import_map(path=f"{a.seg}/{m}_{sub}.mrc", label=lab), lv[m]["level"]))
            show(parts[-1][0])
    # a job's particles connect once: the second subunit's type takes a second, identical Reconstruct of the same poses
    rec_b = done("tm_poses_all_b") or prj.reconstruct(ex, poses=tm, keep_duplicates=True, label="tm_poses_all_b",
                                                      gpus=a.gpus)
    show(rec_b)
    sfx = os.path.basename(a.seg.rstrip("/"))
    for tag, pp in ((f"ribosomes_80s_{sfx}", parts[:2]), (f"ribosomes_rec_{sfx}", parts[2:])):
        show(done(tag) or prj.place_molecules(
            particles=[rec_all.name, rec_b.name], maps=[j.name for j, _ in pp],
            levels=",".join(f"{x:.6g}" for _, x in pp), colors="#3CCFE0,#F2B33D", micrographs=mics, series="all",
            label=tag, gpus=a.gpus))

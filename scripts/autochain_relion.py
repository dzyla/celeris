# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RELION 5 comparator for the auto chain study (records/benchmarks/auto-chain.md, amendment 2): the
on-the-fly route of RELION's Schemes (relion_it.py: the "prep" and "proc" Schemes), unattended, on the study's five
sets, with RELION's resolution and boxes limited for speed, scored by scripts/autochain_rescore.py.

    python scripts/autochain_relion.py prep SET --out DIR     # Import, MotionCorr, CtfFind (CPU), or link earlier ones
    python scripts/autochain_relion.py proc SET --out DIR     # the proc Scheme + Extract again, Refine3D, MaskCreate,
                                                              # PostProcess (GPU)

Data folder: $CELERIS_BENCH_ROOT (else the current folder); the sets' movie and link paths in SETS are read under it.

Settings: every job's options are those of the Scheme's own job.star (RELION 5.0.1 distribution, scripts/Schemes/<scheme>/
<job>/job.star; path SCHEMES) with relion_it.py's values on top (its defaults, its automatic box sizes, the user's
inputs: pixel size, kV, Cs, dose per frame, gain and its orientation, binning of super-resolution movies, the particle
diameter, the symmetry). The Schemes run a loop that waits for new movies; with every movie present from the start
and one pass of each Scheme they make exactly the jobs below, in this order, which is what this driver makes with
relion_pipeliner (one pass, no wait):

  prep: Import -> MotionCorr (RELION's own) -> CtfFind (CTFFIND 4.1.14 on MotionCorr's power spectra)
  proc: Select micrographs (CTF max resolution <= 6 A) -> AutoPick (LoG, d / 1.2 .. d) -> Extract (box 1.5 d, scaled
        to the first of RELION's small boxes under 3.75 A/px) -> Class2D (VDAM, 100 classes, 200 mini-batches, mask
        1.1 d) -> Select (class ranker, minimum score 0.25) -> [>= 5,000 particles] -> InitialModel (3 classes, the
        largest kept, symmetry applied) -> Refine3D (on the selected particles)
  added (not in the Schemes, the comparator's end point): Extract again (the selected particles, re-centred, the same
        1.5 d box scaled to REFINE_APIX: Nyquist 2 x REFINE_APIX) -> the initial model rescaled to that grid ->
        Refine3D (the proc Scheme's refine3d options) -> MaskCreate (GUI defaults) -> PostProcess (automatic B).

Automatic relaxations (each one a flag in route.json, never a human choice): the class ranker's 0.25 keeping no
particle -> 0.15, then 0.05; the proc Scheme's 5,000-particle gate (it would wait for more movies) passed with fewer;
MaskCreate's 0.02 threshold giving a mask outside 0.2-50 % of the box -> 0.01, 0.005, 0.04, 0.08 (the panel run's
ladder). Speed: MotionCorr 4 MPI x 4 threads (the Scheme: 1 x 16), Refine3D 3 MPI ranks on one GPU, particle copies in a
scratch folder of the LSF job's own ($RELION_SCRATCH_DIR; the site default is shared by every RELION job on a node).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shlex
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import panel_relion as plr  # noqa: E402  (Route, env, sh, star_table, mask_fraction; RELION / CTFFIND paths)

SCHEMES = os.environ.get("RELION_SCHEMES", "")    # scripts/Schemes of the RELION 5.0.1 distribution (required)
REFINE_APIX = 1.75          # the added Refine3D's pixel: Nyquist 3.5 A on every set
RANK_THRESHOLD = 0.25       # relion_it.py's proc__select_parts__rank_threshold
RANK_LADDER = (0.15, 0.05)  # only when 0.25 keeps nothing (flag)
MIN_PARTS_3D = 5000         # relion_it.py's proc__min_nr_parts_3d
MASK_LADDER = (0.02, 0.01, 0.005, 0.04, 0.08)
# particle copies: a folder of this LSF job's own (a shared default scratch folder is used by every RELION job on a
# node: files of other jobs there can make relion_refine stop when it cannot remove them)
SCRATCH = os.environ.get("RELION_SCRATCH_DIR", "")
ROOT = os.environ.get("CELERIS_BENCH_ROOT", os.path.expanduser("~/celeris_runs"))   # the data folder (autochain_run.py)
# the user's inputs (the auto chain study's, section 1) and the gain orientation in RELION's terms: beta-gal's gain is
# the RELION tutorial's own; T20S's movies are a subset of EMPIAR-10025's session (orientation measured by
# relion_estimate_gain for the panel run, records/benchmarks/panel-relion.md); the three panel sets reuse
# that run's MotionCorr / CtfFind jobs, whose options equal the prep Scheme's (bfactor 150, 5 x 5 patches, dose
# weighting, power spectra of 4 frames, float16) and whose gain orientations were measured the same way.
SETS = {
    "betagal": dict(movies=f"{ROOT}/relion30_tutorial/Movies/*.tiff", apix=0.885, bin=1, kv=200.0,
                    cs=1.4, dose=30.6, gain=f"{ROOT}/relion30_tutorial/Movies/gain.mrc",
                    grot=0, gflip=0, d=150.0, sym="D2"),
    "t20s": dict(movies=f"{ROOT}/EMPIAR-10025-subset/*.frames.tif", apix=0.6575, bin=2, kv=300.0, cs=2.7,
                 dose=53.0, gain=f"{ROOT}/EMPIAR-10025-subset/norm-amibox05-0.mrc", grot=0, gflip=1,
                 d=150.0, sym="D7"),
    "10028": dict(link=f"{ROOT}/relion_panel/EMPIAR-10028", apix=1.34, bin=1, d=280.0, sym="C1"),
    "10345": dict(link=f"{ROOT}/relion_panel/EMPIAR-10345", apix=0.6725, bin=2, d=150.0, sym="C1"),
    "10444": dict(link=f"{ROOT}/relion_panel/EMPIAR-10444", apix=0.83, bin=1, d=110.0, sym="C8"),
}
SMALL_BOXES = (48, 64, 96, 128, 160, 192, 256, 288, 300, 320, 360, 384, 400, 420, 450, 480, 512, 640, 768, 896, 1024)
DROP = {"qsub", "qsubscript", "queuename", "min_dedicated", "do_queue", "other_args", "python_exe", "fn_motioncor2_exe",
        "fn_gctf_exe", "fn_topaz_exec", "scratch_dir"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def scheme_options(scheme, job):
    """(job type, {option: value}) of the Scheme's job.star (options with an empty value and site paths left out)."""
    if not SCHEMES:
        raise SystemExit("set RELION_SCHEMES to the scripts/Schemes folder of the RELION 5.0.1 distribution")
    path = os.path.join(SCHEMES, scheme, job, "job.star")
    jtype, opts, on = None, {}, False
    for line in open(path):
        s = line.strip()
        if s.startswith("_rlnJobTypeLabel"):
            jtype = s.split()[1]
        if s.startswith("_rlnJobOptionValue"):
            on = True
            continue
        if on and s and not s.startswith(("#", "_", "data_", "loop_")):
            parts = shlex.split(s)
            if len(parts) >= 2 and parts[0] not in DROP and parts[1] != "":
                opts[parts[0]] = " ".join(parts[1:])
    return jtype, opts


def relion_it_boxes(d, mic_apix):
    """relion_it.py's automatic boxes: 1.5 x the longest diameter (even), and the first small box under 3.75 A/px."""
    b = int(math.ceil(1.5 * d / mic_apix))
    b += b % 2
    for s in SMALL_BOXES:
        if s > b:
            return b, b
        if mic_apix * b / s < 3.75:
            return b, s
    raise ValueError("box too large")


class Route(plr.Route):
    def scheme_job(self, stage, scheme, job, folder, over, gpu=False):
        jtype, opts = scheme_options(scheme, job)
        opts.update({k: str(v) for k, v in over.items()})
        self.rec.setdefault("options", {})[stage] = dict(type=jtype, scheme=f"{scheme}/{job}", options=opts)
        return self.job(stage, jtype, folder, opts, gpu=gpu)

    def flag(self, text):
        log("[flag]", text)
        self.rec.setdefault("flags", []).append(text)
        self.save()


def frames_of(pattern):
    import tifffile
    f = sorted(glob.glob(pattern))[0]
    with tifffile.TiffFile(f) as t:
        return len(t.pages)


def prep(a):
    c = SETS[a.set]
    R = Route(a.set, a.out)
    R.rec.update(set=a.set, inputs=c, schemes=SCHEMES, host=os.uname().nodename)
    t0 = time.time()
    if c.get("link"):                       # the panel run's MotionCorr / CtfFind (identical options)
        src = json.load(open(os.path.join(c["link"], "route.json")))
        st = {s["stage"]: s for s in src["stages"]}
        for k in ("import", "motioncorr", "ctffind"):
            top = st[k]["dir"].split("/")[0]
            if not os.path.exists(top):
                os.symlink(os.path.join(c["link"], top), top)
        if not os.path.exists("Movies") and os.path.exists(os.path.join(c["link"], "Movies")):
            os.symlink(os.readlink(os.path.join(c["link"], "Movies")), "Movies")
        R.rec["prep"] = dict(linked=c["link"], ctf_star=st["ctffind"]["dir"] + "micrographs_ctf.star",
                             seconds={k: st[k].get("seconds") for k in ("import", "motioncorr", "ctffind")},
                             options={k: st[k].get("options") for k in ("motioncorr", "ctffind")},
                             gain_check=src.get("gain_check"))
        R.save()
        log("linked", c["link"])
        return
    if not os.path.islink("Movies"):
        os.symlink(os.path.dirname(c["movies"]), "Movies")
    nfr = frames_of(c["movies"])
    R.rec["frames"] = nfr
    imp = R.scheme_job("import", "prep", "importmovies", "Import", dict(
        fn_in_raw="Movies/" + os.path.basename(c["movies"]), angpix=c["apix"], kV=c["kv"], Cs=c["cs"], Q0=0.1,
        is_multiframe="Yes", do_raw="Yes"))
    mc = R.scheme_job("motioncorr", "prep", "motioncorr", "MotionCorr", dict(
        input_star_mics=imp + "movies.star", fn_gain_ref=c["gain"], gain_rot=plr.ROT[c["grot"]],
        gain_flip=plr.FLIP[c["gflip"]], bin_factor=c["bin"], dose_per_frame=round(c["dose"] / nfr, 4),
        nr_mpi=4, nr_threads=4))
    ctf = R.scheme_job("ctffind", "prep", "ctffind", "CtfFind", dict(
        input_star_mics=mc + "corrected_micrographs.star", fn_ctffind_exe=plr.CTFFIND, nr_mpi=8))
    R.rec["prep"] = dict(ctf_star=ctf + "micrographs_ctf.star", seconds=round(time.time() - t0, 1))
    R.save()


def count(path, block=None):
    """Rows of the file's particles / micrographs table (0 when the file holds only its optics table: a Select that
    kept nothing writes one)."""
    from celeris.star import read_star
    block = block or ("micrographs" if "micrograph" in os.path.basename(path) else "particles")
    try:
        b = read_star(path) if os.path.exists(path) else {}
    except Exception:                          # noqa: BLE001
        return 0
    return next((len(v) for k, v in b.items() if block in k and hasattr(v, "columns")), 0)


def proc(a):
    c = SETS[a.set]
    R = Route(a.set, a.out)
    R.rec["gpu_host"] = os.uname().nodename
    R.rec["gpus"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    t0 = time.time()
    d = c["d"]
    mic_apix = c["apix"] * c["bin"]
    box, small = relion_it_boxes(d, mic_apix)
    mask_d = round(1.1 * d, 1)
    rbox = int(round(box * mic_apix / REFINE_APIX / 2)) * 2
    R.rec["boxes"] = dict(box=box, small=small, small_apix=round(box * mic_apix / small, 4), mask_diameter=mask_d,
                          refine_box=rbox, refine_apix=round(box * mic_apix / rbox, 4))
    ctf = R.rec["prep"]["ctf_star"]
    sm = R.scheme_job("select_mics", "proc", "select_mics", "Select", dict(fn_mic=ctf, select_maxval=6))
    mics = sm + "micrographs.star"
    R.rec["micrographs"] = dict(all=count(ctf), selected=count(mics))
    pk = R.scheme_job("autopick", "proc", "autopick", "AutoPick", dict(
        fn_input_autopick=mics, do_log="Yes", do_topaz="No", log_diam_min=round(d / 1.2, 1), log_diam_max=d,
        log_adjust_thr=0, use_gpu="No", nr_mpi=4))
    ex = R.scheme_job("extract", "proc", "extract", "Extract", dict(
        star_mics=mics, coords_suffix=pk + "autopick.star", extract_size=box, do_rescale="Yes", rescale=small,
        do_fom_threshold="No", nr_mpi=4))
    c2 = R.scheme_job("class2d", "proc", "class2d", "Class2D", dict(
        fn_img=ex + "particles.star", particle_diameter=mask_d, gpu_ids="0", nr_threads=12, scratch_dir=SCRATCH),
        gpu=True)
    opt = sorted(glob.glob(c2 + "run_it*_optimiser.star"))[-1]
    sel, nsel = None, 0
    for i, thr in enumerate((RANK_THRESHOLD,) + RANK_LADDER):
        sel = R.scheme_job(f"select_parts_{thr}", "proc", "select_parts", "Select", dict(fn_model=opt,
                                                                                          rank_threshold=thr))
        nsel = count(sel + "particles.star")
        R.rec[f"selected_{thr}"] = nsel
        if nsel > 0:
            break
        R.flag(f"class ranker at {thr} kept no particles: threshold lowered")
    R.rec["particles"] = dict(extracted=count(ex + "particles.star"), selected=nsel)
    R.rec["rank_scores"] = rank_scores(sel)
    if nsel == 0:
        raise RuntimeError("the class ranker kept no particles at any threshold")
    if nsel < MIN_PARTS_3D:
        R.flag(f"{nsel} particles selected: under the proc Scheme's {MIN_PARTS_3D} for 3D (the Scheme would wait "
               "for more movies); the route went on")
    im = R.scheme_job("initialmodel", "proc", "inimodel3d", "InitialModel", dict(
        fn_img=sel + "particles.star", sym_name=c["sym"], particle_diameter=mask_d, gpu_ids="0", nr_threads=12,
        scratch_dir=SCRATCH),
        gpu=True)
    ex2 = R.job("reextract", "relion.extract", "Extract", dict(
        star_mics=mics, do_reextract="Yes", fndata_reextract=sel + "particles.star", do_recenter="Yes",
        extract_size=box, do_rescale="Yes", rescale=rbox, do_invert="Yes", do_norm="Yes", do_float16="Yes", nr_mpi=8))
    small_apix, refine_apix = box * mic_apix / small, box * mic_apix / rbox
    ref = os.path.abspath("initial_model_rescaled.mrc")
    if not os.path.exists(ref):
        r = plr.sh(f"relion_image_handler --i {im}initial_model.mrc --angpix {small_apix:.5f} --rescale_angpix "
                   f"{refine_apix:.5f} --new_box {rbox} --o {ref}")
        if not os.path.exists(ref):
            raise RuntimeError("relion_image_handler: " + r.stderr[-1500:])
    rf = R.scheme_job("refine3d", "proc", "refine3d", "Refine3D", dict(
        fn_img=ex2 + "particles.star", fn_ref=ref, sym_name=c["sym"], particle_diameter=mask_d, gpu_ids="0",
        nr_mpi=3, nr_threads=6, scratch_dir=SCRATCH), gpu=True)
    mk = None
    for thr in MASK_LADDER:
        mk = R.job(f"maskcreate_{thr}", "relion.maskcreate", "MaskCreate", dict(
            fn_in=rf + "run_class001.mrc", inimask_threshold=thr, nr_threads=12))
        frac = plr.mask_fraction(mk + "mask.mrc")
        R.rec[f"mask_fraction_{thr}"] = round(frac, 5)
        if 0.002 <= frac <= 0.5:
            break
        R.flag(f"MaskCreate threshold {thr}: mask {frac:.4f} of the box: next threshold")
    pp = R.job("postprocess", "relion.postprocess", "PostProcess", dict(
        fn_in=rf + "run_half1_class001_unfil.mrc", fn_mask=mk + "mask.mrc", do_auto_bfac="Yes"))
    R.rec["files"] = dict(half1=rf + "run_half1_class001_unfil.mrc", half2=rf + "run_half2_class001_unfil.mrc",
                          mask=mk + "mask.mrc", postprocess=pp + "postprocess.star", refine=rf, select=sel)
    R.rec["route_seconds"] = round(time.time() - t0, 1)
    R.save()
    plr.summarise(R)


def rank_scores(sel):
    """The class ranker's scores (rank_model.star) of the classes: count and how many reach each threshold."""
    import numpy as np
    for f in glob.glob(sel + "rank_model.star"):
        try:
            from celeris.star import read_star
            b = read_star(f)
            for v in b.values():
                if hasattr(v, "columns") and "rlnClassScore" in v.columns:
                    s = np.asarray(v["rlnClassScore"], float)
                    return dict(classes=int(len(s)), max=round(float(s.max()), 3),
                                **{f"ge_{t}": int((s >= t).sum()) for t in (0.5, 0.25, 0.15, 0.05)})
        except Exception as e:                  # noqa: BLE001
            return dict(error=str(e))
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("prep", "proc"))
    ap.add_argument("set", choices=tuple(SETS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    try:
        dict(prep=prep, proc=proc)[a.cmd](a)
    except Exception as e:                      # noqa: BLE001
        import traceback
        p = os.path.join(a.out, f"EMPIAR-{a.set}", "route.json")
        rec = json.load(open(p)) if os.path.exists(p) else {}
        rec.setdefault("errors", []).append(dict(cmd=a.cmd, error=f"{type(e).__name__}: {e}",
                                                 traceback=traceback.format_exc()[-3000:]))
        with open(p, "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
        raise


if __name__ == "__main__":
    main()

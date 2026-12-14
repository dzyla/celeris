# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RELION 5 default route on one EMPIAR panel entry (records/benchmarks/panel-relion.md), scored with the Celeris panel
scorer (e2e_bench.score + panel_run's modelfit fallback, both hands). One LSF job per entry:

    python scripts/panel_relion.py run ID --out DIR      # the RELION route (relion_pipeliner jobs), then `score`
    python scripts/panel_relion.py score ID --out DIR    # score the finished route only

The panel folder (panel.json and projects_rerun1202/EMPIAR-<id>.json, the Celeris arm's records) is --panel DIR or
$CELERIS_PANEL_DIR; there is no default.

Route (every job made by relion_pipeliner --addJob, so its command is the GUI's): Import -> MotionCorr (RELION's own,
dose weighting, 5 x 5 patches) -> CtfFind (CTFFIND 4.1.14, MotionCorr power spectra) -> AutoPick (LoG, 0.8 d .. d)
-> Extract (the Celeris box in A, rescaled to ~3.5 A/px) -> Class2D (VDAM, 100 classes, 200 mini-batches) -> Select
(relion_class_ranker, threshold 0.5) -> InitialModel (VDAM, C1 then the stated symmetry by relion_align_symmetry)
-> Extract again (selected particles, re-centred, the Celeris box, rescaled to 384 px when larger) -> Refine3D (the
stated symmetry, solvent-flattened FSC) -> MaskCreate (defaults) -> PostProcess (auto B). Every other value is the
GUI default; deviations are listed in route.json. The user's inputs are those Celeris got (panel_run.ENTRY and
panel.json): pixel size, kV, Cs, dose, binning, gain, diameter d, symmetry.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

PANEL = os.environ.get("CELERIS_PANEL_DIR", "")   # the panel folder: --panel or $CELERIS_PANEL_DIR (no default)
RELION = os.environ.get("RELION_BIN", "")          # RELION 5.0's bin folder ("": relion_* from PATH)
CTFFIND = os.environ.get("CTFFIND", "ctffind")     # the CTFFIND 4.1.14 executable
CUDA_HOME = os.environ.get("CUDA_HOME", "")        # its bin / lib64 go on PATH / LD_LIBRARY_PATH when given
MODELANGELO_WEIGHTS = os.environ.get("MODELANGELO_WEIGHTS", "")   # TORCH_HOME for ModelAngelo when given
WORK_APIX = 3.5            # 2D / ab initio pixel (the tutorial's 3.54 A)
MAX_REFINE_BOX = 384       # Refine3D box cap (rescaled; a typical user's choice for speed and memory)
# the Celeris arm's extraction box (px at the motion-corrected pixel) of the second panel re-run
# (records/benchmarks/panel-rerun-second.md), per entry
BOX = {"10025": 288, "10216": 576, "10028": 450, "10097": 256, "10671": 320, "10345": 288, "10444": 360}
ROT = ["No rotation (0)", "90 degrees (1)", "180 degrees (2)", "270 degrees (3)"]
FLIP = ["No flipping (0)", "Flip upside down (1)", "Flip left to right (2)"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def search_path(*parts) -> str:
    """PATH-style list of the non-empty parts."""
    return ":".join(p for p in parts if p)


def relion_lib(relion_bin: str) -> str:
    """RELION's lib folder beside its bin folder ("" without one)."""
    return os.path.join(os.path.dirname(relion_bin.rstrip("/")), "lib") if relion_bin else ""


def env():
    e = dict(os.environ)
    e["PATH"] = search_path(RELION, "/usr/lib64/openmpi/bin", CUDA_HOME and os.path.join(CUDA_HOME, "bin"), e.get("PATH", ""))
    e["LD_LIBRARY_PATH"] = search_path(relion_lib(RELION), "/usr/lib64/openmpi/lib",
                                       CUDA_HOME and os.path.join(CUDA_HOME, "lib64"), e.get("LD_LIBRARY_PATH", ""))
    e.update(RELION_QUEUE_USE="no", RELION_MINIMUM_DEDICATED="1", RELION_ERROR_LOCAL_MPI="64",
             RELION_MPIRUN="mpirun --oversubscribe --bind-to none", RELION_CTFFIND_EXECUTABLE=CTFFIND)
    if MODELANGELO_WEIGHTS:
        e["TORCH_HOME"] = MODELANGELO_WEIGHTS
    for k in ("RELION_QSUB_COMMAND", "RELION_QSUB_TEMPLATE"):
        e.pop(k, None)
    return e


def sh(cmd, **kw):
    log("$", cmd)
    return subprocess.run(cmd, shell=True, env=env(), text=True, capture_output=True, **kw)


class Route:
    def __init__(self, eid, out):
        self.eid, self.root = eid, os.path.join(out, f"EMPIAR-{eid}")
        os.makedirs(self.root, exist_ok=True)
        os.chdir(self.root)
        self.rec_path = os.path.join(self.root, "route.json")
        self.rec = json.load(open(self.rec_path)) if os.path.exists(self.rec_path) else \
            dict(entry=eid, stages=[], deviations=[], notes=[])
        if not os.path.exists("default_pipeline.star"):
            with open("default_pipeline.star", "w") as f:
                f.write("\n# version 50001\n\ndata_pipeline_general\n\n_rlnPipeLineJobCounter 1\n\n")

    def save(self):
        with open(self.rec_path + ".tmp", "w") as f:
            json.dump(self.rec, f, indent=1, default=str)
        os.replace(self.rec_path + ".tmp", self.rec_path)

    def note(self, kind, text):
        log(f"[{kind}]", text)
        self.rec["deviations" if kind == "deviation" else "notes"].append(text)
        self.save()

    def counter(self):
        for line in open("default_pipeline.star"):
            if line.startswith("_rlnPipeLineJobCounter"):
                return int(line.split()[1])
        return 1

    def job(self, stage, jtype, folder, opts, gpu=False):
        """Add a job of jtype with these options (plus local running), run it, wait for its exit file."""
        done = [s for s in self.rec["stages"] if s["stage"] == stage and s.get("status") == "success"]
        if done:
            return done[-1]["dir"]
        n = self.counter()
        d = f"{folder}/job{n:03d}/"
        base = dict(do_queue="No", min_dedicated="1")
        base.update(opts)
        import re
        for _ in range(40):                                 # (a Scheme's job.star names options of older versions)
            o = ";".join(f"{k} == {v}" for k, v in base.items())
            r = sh(f"relion_pipeliner --addJob {jtype} --addJobOptions \"{o}\"")
            m = re.search(r"does not contain label: (\w+)", r.stdout + r.stderr)
            if os.path.isdir(d) or not m:
                break
            base.pop(m.group(1), None)                         # an option this job type does not have
            opts.pop(m.group(1), None)
        if not os.path.isdir(d):
            raise RuntimeError(f"{stage}: job not made: {r.stdout[-1500:]} {r.stderr[-1500:]}")
        t0 = time.time()
        sh(f"relion_pipeliner --RunJobs \"{d}\"")
        while not any(os.path.exists(d + x) for x in ("RELION_JOB_EXIT_SUCCESS", "RELION_JOB_EXIT_FAILURE",
                                                      "RELION_JOB_EXIT_ABORTED")):
            time.sleep(20)
        ok = os.path.exists(d + "RELION_JOB_EXIT_SUCCESS")
        cmd = open(d + "note.txt").read()[-3000:] if os.path.exists(d + "note.txt") else ""
        rec = dict(stage=stage, dir=d, type=jtype, status="success" if ok else "failure", seconds=round(time.time() - t0, 1),
                   gpus=gpu, options=opts, command=" && ".join(x.strip() for x in cmd.splitlines() if "which relion" in x or "relion_" in x)[-1500:])
        self.rec["stages"].append(rec)
        self.save()
        log(stage, d, rec["status"], rec["seconds"], "s")
        if not ok:
            err = open(d + "run.err").read()[-2500:] if os.path.exists(d + "run.err") else ""
            raise RuntimeError(f"{stage} {d} failed: {err}")
        return d


def entry(eid):
    import panel_run as pr
    p = json.load(open(os.path.join(PANEL, "panel.json")))
    ent = next(e for e in p["entries"] if str(e["id"]) == eid)
    over = pr.ENTRY[eid]
    cel = json.load(open(os.path.join(PANEL, "projects_rerun1202", f"EMPIAR-{eid}.json")))
    frames = int(cel["frames"].get("import_says") or cel["frames"]["expected"])
    return ent, over, cel, frames


def star_table(path, block_hint="particles"):
    from celeris.star import read_star
    b = read_star(path)
    for k, v in b.items():
        if block_hint in k and hasattr(v, "columns"):
            return v
    return [v for v in b.values() if hasattr(v, "columns")][-1]


def gain_orientation(R, gain, movies_star, nframes):
    """RELION's gain rotation / flip for this gain: relion_estimate_gain on the movies (RELION's own reading of the
    frames), correlated with the given gain under each candidate (what a user takes from the facility)."""
    import mrcfile
    import numpy as np
    est = "gain_check/estimated.mrc"
    os.makedirs("gain_check", exist_ok=True)
    if not os.path.exists(est):
        r = sh(f"relion_estimate_gain --i {movies_star} --o {est} --j 16 --max_frames {nframes} --random")
        if not os.path.exists(est):
            raise RuntimeError("relion_estimate_gain failed: " + r.stderr[-1500:])
    e = np.asarray(mrcfile.read(est), np.float64).squeeze()
    g = np.asarray(mrcfile.read(gain), np.float64).squeeze()
    cands = {(0, 0): g, (0, 1): g[::-1], (0, 2): g[:, ::-1], (2, 0): g[::-1, ::-1],
             (1, 0): np.rot90(g, -1), (3, 0): np.rot90(g, 1)}
    sc = {}
    for k, v in cands.items():
        if v.shape != e.shape:
            continue
        a, b = v - v.mean(), e - e.mean()
        sc[k] = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    best = max(sc, key=sc.get)
    R.rec["gain_check"] = {f"rot{k[0]}_flip{k[1]}": round(s, 4) for k, s in sc.items()}
    R.note("note", f"gain orientation from relion_estimate_gain vs the given gain: {R.rec['gain_check']} -> "
                   f"{ROT[best[0]]}, {FLIP[best[1]]}")
    return ROT[best[0]], FLIP[best[1]]


def mask_fraction(path):
    import mrcfile
    import numpy as np
    m = np.asarray(mrcfile.read(path), np.float32)
    return float((m > 0.5).mean())


def run(a):
    eid = a.id
    ent, over, cel, frames = entry(eid)
    R = Route(eid, a.out)
    t_start = time.time()
    R.rec.setdefault("started", time.strftime("%Y-%m-%d %H:%M:%S"))
    R.rec.pop("error", None)
    R.rec.pop("traceback", None)
    R.rec["host"] = os.uname().nodename
    R.rec["gpus"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    apix, binf = float(ent["apix"]), int(over.get("bin") or 1)
    cs = float(ent["cs_mm"] or 2.7)
    d = float(over["diameter_a"])
    mic_apix = apix * binf
    sym = over["sym"]
    R.rec["inputs"] = dict(apix=apix, bin=binf, kv=ent["kv"], cs_mm=cs, dose_total=ent["dose_total"], frames=frames,
                           diameter_a=d, sym=sym, gain=ent.get("gain"), movies=ent["movies"]["glob"])
    n_mov = len(glob.glob(ent["movies"]["glob"]))
    if n_mov != 100:
        R.note("note", f"{n_mov} movies match the glob (expected 100)")
    R.save()
    if not os.path.islink("Movies"):                          # RELION imports by a relative path only
        os.symlink(os.path.dirname(ent["movies"]["glob"]), "Movies")
    imp = R.job("import", "relion.import", "Import", dict(
        do_raw="Yes", fn_in_raw="Movies/" + os.path.basename(ent["movies"]["glob"]), is_multiframe="Yes", angpix=apix, kV=ent["kv"], Cs=cs, Q0=0.1))
    movies = imp + "movies.star"
    # gain: the deposited gain in RELION's orientation; 10097's sessions have no reference of their own (Celeris
    # estimated one from the movies): RELION's own estimate from the movies
    gain, grot, gflip = "", ROT[0], FLIP[0]
    if over.get("gain") == "estimate":
        gain = os.path.abspath("gain_check/estimated_all.mrc")
        if not os.path.exists(gain):
            os.makedirs("gain_check", exist_ok=True)
            t0 = time.time()
            r = sh(f"relion_estimate_gain --i {movies} --o {gain} --j 16")
            if not os.path.exists(gain):
                raise RuntimeError("relion_estimate_gain failed: " + r.stderr[-1500:])
            R.rec["stages"].append(dict(stage="estimate_gain", seconds=round(time.time() - t0, 1), status="success"))
        R.note("deviation", "gain: relion_estimate_gain from the 100 movies (the movies' session has no gain reference; "
                            "Celeris estimated one from the movies too)")
    elif ent.get("gain"):
        gain = ent["gain"][0]
        grot, gflip = gain_orientation(R, gain, movies, 20 * frames)
    mc = R.job("motioncorr", "relion.motioncorr", "MotionCorr", dict(
        input_star_mics=movies, do_own_motioncor="Yes", first_frame_sum=1, last_frame_sum=-1, bfactor=150,
        patch_x=5, patch_y=5, group_frames=1, bin_factor=binf, fn_gain_ref=gain, gain_rot=grot, gain_flip=gflip,
        do_dose_weighting="Yes", dose_per_frame=round(float(ent["dose_total"]) / frames, 4), pre_exposure=0,
        do_save_ps="Yes", group_for_ps=4, do_float16="Yes", nr_mpi=4, nr_threads=4))
    ctf = R.job("ctffind", "relion.ctffind", "CtfFind", dict(
        input_star_mics=mc + "corrected_micrographs.star", use_given_ps="Yes", fn_ctffind_exe=CTFFIND,
        nr_mpi=8, nr_threads=1))
    mics = ctf + "micrographs_ctf.star"
    pick = R.job("autopick", "relion.autopick", "AutoPick", dict(
        fn_input_autopick=mics, do_log="Yes", log_diam_min=round(0.8 * d), log_diam_max=round(d), nr_mpi=4))
    box = BOX[eid]
    small = int(round(box * mic_apix / WORK_APIX / 2)) * 2
    ex1 = R.job("extract", "relion.extract", "Extract", dict(
        star_mics=mics, coords_suffix=pick + "autopick.star", extract_size=box, do_rescale="Yes", rescale=small,
        nr_mpi=8))
    mask_d = round(1.2 * d)
    if a.until == "extract":
        R.rec["cpu_part_seconds"] = round(time.time() - t_start, 1)
        R.save()
        log("stopped after extract (--until extract)")
        return
    c2 = R.job("class2d", "relion.class2d", "Class2D", dict(
        fn_img=ex1 + "particles.star", nr_classes=100, do_grad="Yes", nr_iter_grad=200, particle_diameter=mask_d,
        nr_pool=30, scratch_dir=os.environ.get("RELION_SCRATCH_DIR", ""), use_gpu="Yes", gpu_ids="0", nr_threads=12), gpu=True)
    opt = sorted(glob.glob(c2 + "run_it*_optimiser.star"))[-1]
    sel, nsel = None, 0
    for thr in (0.5, 0.21, 0.1):
        sel = R.job(f"select_{thr}", "relion.select", "Select", dict(fn_model=opt, do_class_ranker="Yes",
                                                                       rank_threshold=thr))
        nsel = len(star_table(sel + "particles.star")) if os.path.exists(sel + "particles.star") else 0
        R.rec[f"selected_{thr}"] = nsel
        if nsel >= 1000:
            break
        R.note("deviation", f"class ranker at threshold {thr} kept {nsel} particles (< 1,000): threshold lowered "
                            "as in the RELION tutorial (0.21, then 0.1)")
    R.save()
    im = R.job("initialmodel", "relion.initialmodel", "InitialModel", dict(
        fn_img=sel + "particles.star", nr_iter=200, nr_classes=1, sym_name=sym, do_run_C1="Yes",
        particle_diameter=mask_d, nr_pool=30, scratch_dir=os.environ.get("RELION_SCRATCH_DIR", ""), use_gpu="Yes", gpu_ids="0", nr_threads=12), gpu=True)
    rbox = min(box, MAX_REFINE_BOX)
    ropts = dict(star_mics=mics, do_reextract="Yes", fndata_reextract=sel + "particles.star", do_recenter="Yes",
                 extract_size=box, nr_mpi=8)
    if rbox < box:
        ropts.update(do_rescale="Yes", rescale=rbox)
        R.note("deviation", f"Refine3D particles rescaled {box} -> {rbox} px (box > {MAX_REFINE_BOX}; pixel "
                            f"{box * mic_apix / rbox:.3f} A)")
    ex2 = R.job("reextract", "relion.extract", "Extract", ropts)
    small_apix, refine_apix = box * mic_apix / small, box * mic_apix / rbox
    ref = os.path.abspath("initial_model_rescaled.mrc")
    if not os.path.exists(ref):
        r = sh(f"relion_image_handler --i {im}initial_model.mrc --angpix {small_apix:.5f} --rescale_angpix "
               f"{refine_apix:.5f} --new_box {rbox} --o {ref}")
        if not os.path.exists(ref):
            raise RuntimeError("relion_image_handler: " + r.stderr[-1500:])
    rf = R.job("refine3d", "relion.refine3d", "Refine3D", dict(
        fn_img=ex2 + "particles.star", fn_ref=ref, ref_correct_greyscale="No", sym_name=sym, particle_diameter=mask_d,
        do_solvent_fsc="Yes", nr_pool=30, scratch_dir=os.environ.get("RELION_SCRATCH_DIR", ""), use_gpu="Yes", gpu_ids="0", nr_mpi=3, nr_threads=6), gpu=True)
    mk = None
    for thr in (0.02, 0.01, 0.005, 0.04, 0.08):
        mk = R.job(f"maskcreate_{thr}", "relion.maskcreate", "MaskCreate", dict(
            fn_in=rf + "run_class001.mrc", inimask_threshold=thr, nr_threads=12))
        frac = mask_fraction(mk + "mask.mrc")
        R.rec[f"mask_fraction_{thr}"] = round(frac, 5)
        if 0.002 <= frac <= 0.5:
            break
        R.note("deviation", f"MaskCreate threshold {thr}: mask {frac:.4f} of the box: next threshold")
    pp = R.job("postprocess", "relion.postprocess", "PostProcess", dict(
        fn_in=rf + "run_half1_class001_unfil.mrc", fn_mask=mk + "mask.mrc", do_auto_bfac="Yes"))
    R.rec["files"] = dict(half1=rf + "run_half1_class001_unfil.mrc", half2=rf + "run_half2_class001_unfil.mrc",
                          mask=mk + "mask.mrc", postprocess=pp + "postprocess.star", refine=rf, select=sel)
    R.rec["route_seconds"] = round(time.time() - t_start, 1)
    R.save()
    summarise(R)
    score(a)


def summarise(R):
    """Particles per stage, reported resolution, RELION's warnings."""
    import re
    rec = R.rec
    st = {s["stage"]: s["dir"] for s in rec["stages"] if s.get("dir")}
    cnt = {}
    for k, f in (("picked_extracted", st.get("extract", "") + "particles.star"),
                 ("selected", rec["files"]["select"] + "particles.star"),
                 ("refined", rec["files"]["refine"] + "run_data.star")):
        try:
            cnt[k] = len(star_table(f))
        except Exception:                                      # noqa: BLE001
            cnt[k] = None
    rec["particles"] = cnt
    pp = open(rec["files"]["postprocess"]).read()
    m = re.search(r"_rlnFinalResolution\s+([0-9.]+)", pp)
    rec["resolution_a"] = float(m.group(1)) if m else None
    b = re.search(r"_rlnBfactorUsedForSharpening\s+(-?[0-9.]+)", pp)
    rec["bfactor"] = float(b.group(1)) if b else None
    warn = []
    for s in rec["stages"]:
        for f in ("run.out", "run.err"):
            p = (s.get("dir") or "") + f
            if s.get("dir") and os.path.exists(p):
                for line in open(p, errors="ignore"):
                    if "WARNING" in line.upper() and len(warn) < 60:
                        warn.append(f"{s['stage']}: {line.strip()[:300]}")
    rec["relion_warnings"] = warn
    rec["stage_seconds"] = {s["stage"]: s.get("seconds") for s in rec["stages"]}
    rec["gpu_seconds"] = sum((s.get("seconds") or 0) for s in rec["stages"] if s.get("gpus"))
    R.save()


def score(a):
    """The Celeris panel scorer on RELION's half maps (+ mask): docked both hands, modelfit's global search when the
    docked model does not fit (map-model FSC 0.5 coarser than 10 A); correct = map-model <= 2 x reported and <= 12 A."""
    import numpy as np
    import e2e_bench as eb
    import panel_run as pr
    from celeris import modelfit, modelval
    from celeris.maputil import read_mrc
    from celeris.voltools import flip_hand
    eid = a.id
    root = os.path.join(a.out, f"EMPIAR-{eid}")
    rec = json.load(open(os.path.join(root, "route.json")))
    os.chdir(root)
    cfg = pr.entry_cfg(os.path.join(PANEL, "panel.json"), eid, root)
    cfg["model_dir"] = os.path.join(root, "models")
    if cfg.get("map", "").endswith(".gz"):
        cfg["map"] = pr._gunzip(cfg["map"], cfg["model_dir"])
    f = rec["files"]
    t0 = time.time()
    sc = eb.score(cfg, "", [], [f"relion={f['half1']},{f['half2']},{f['mask']}"], os.path.join(root, "score.json"),
                  hold=False)
    row = sc["rows"][0]
    row["docking"] = "dock"
    res = float(rec.get("resolution_a") or 0)
    mm = row.get("mm_fsc05_a")
    if mm is None or not np.isfinite(mm) or mm > 10.0:
        h1, apix = read_mrc(f["half1"])
        h2, _ = read_mrc(f["half2"])
        h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
        avg = 0.5 * (h1 + h2)
        m = modelval.read_model(cfg["model"])
        model = modelval.subset(m, ~np.isin(m.resname.astype(str), ("HOH", "WAT", "DOD")))

        def fl(v):
            w = flip_hand(v)
            return np.asarray(w.cpu() if hasattr(w, "cpu") else w, np.float32)
        best = None
        for r_ in sorted({float(pr.DOCK_RES_A), max(res, float(pr.DOCK_RES_A))}):
            f_ = modelfit.fit_model(model, avg, float(apix), resolution_a=r_, search="global", copies=1,
                                    check_hand=True, log=lambda *x: None)
            a_, b1_, b2_ = (fl(avg), fl(h1), fl(h2)) if f_["hand_flipped"] else (avg, h1, h2)
            r_v = modelval.validate(a_, f_["model"], float(apix), b1_, b2_, q=False, log=lambda *x: None)
            cc_ = float(r_v["summary"].get("cc_model_mask") or -1)
            if best is None or cc_ > best[0]:
                best = (cc_, r_, f_, r_v)
        _, dres, ff, rv = best
        cv = np.asarray(rv["curves"]["map_model_masked"], float)
        box_a = avg.shape[0] * float(apix)
        row.update(docking="fitmodel", dock_res_a=dres, cc_mask=rv["summary"].get("cc_model_mask"), fit_cc=ff.get("cc"),
                   fit_cc_other_hand=ff.get("cc_other_hand"), hand_mirrored=bool(ff["hand_flipped"]),
                   mm_fsc05_a=round(box_a / max(float(pr.sustained_crossing(cv, 0.5)), 1e-6), 3))
    mm = row.get("mm_fsc05_a")
    row["reported_a"] = res
    row["correct"] = bool(mm is not None and np.isfinite(mm) and res > 0 and mm <= 2 * res and mm <= 12.0)
    row["score_seconds"] = round(time.time() - t0, 1)
    rec["score"] = row
    with open(os.path.join(root, "route.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    log("SCORE", json.dumps(row, default=str))


def main():
    global PANEL
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--until", default="", help="extract: stop after the CPU stages (a GPU job resumes the route)")
    ap.add_argument("--panel", default=PANEL, help="the panel folder (panel.json, projects_rerun1202/); "
                    "default $CELERIS_PANEL_DIR")
    a = ap.parse_args()
    if not a.panel:
        ap.error("no panel folder: give --panel DIR or set CELERIS_PANEL_DIR")
    PANEL = os.path.abspath(a.panel)
    a.out = os.path.abspath(a.out)
    if a.cmd == "run":
        try:
            run(a)
        except Exception as e:                                 # noqa: BLE001
            import traceback
            p = os.path.join(a.out, f"EMPIAR-{a.id}", "route.json")
            rec = json.load(open(p)) if os.path.exists(p) else {}
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()[-3000:]
            with open(p, "w") as fh:
                json.dump(rec, fh, indent=1, default=str)
            raise
    else:
        score(a)


if __name__ == "__main__":
    main()

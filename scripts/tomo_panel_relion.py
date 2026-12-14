# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RELION 5 arm of the tomography panel, modelled on the single-particle
panel's scripts/panel_relion.py: one entry of panel.json through RELION 5's own tomography route, every job made by
`relion_pipeliner --addJob` (so its command is the GUI's, GUI defaults for every option not listed below), then
scored with the same relion_postprocess and the same mask as the Celeris arms of that entry.

    python scripts/tomo_panel_relion.py run KEY --panel PANEL_JSON --out DIR [--until ctffind]
    python scripts/tomo_panel_relion.py score KEY --panel PANEL_JSON --out DIR --celeris CELERIS_RUN_DIR
    python scripts/tomo_panel_relion.py table --out DIR --celeris CELERIS_RUN_DIR [--md FILE]   (every entry, all arms)

Route (per entry, the chosen tilt series of panel.json only):
  Import (tilt movies + mdoc) -> MotionCorr (RELION's own) -> CtfFind (CTFFIND 4.1.14) -> [ExcludeTiltImages:
  interactive (napari), none excluded: not run] -> AlignTiltSeries (AreTomo2 1.1.3) -> ReconstructTomograms ->
  the deposited picks in these tomograms (registered onto the deposited tomogram as the panel's scorer does; no
  deposited tomogram: the deposited RELION 5 coordinates as they are) -> Import coordinates -> Extract (bin 2, box 256,
  crop 128: the Celeris arm's "Bin 2 for refinement") -> Reconstruct particle -> Refine3D (reference = the Celeris
  arm's template map, the stated symmetry and diameter) -> PostProcess (the entry's bin-2 mask) -> CtfRefine ->
  FrameAlign -> Extract (bin 1, box 384, crop 192: "Bin 1 for high resolution") -> Refine3D (reference = the bin-2 map)
  -> PostProcess (the entry's bin-1 mask).

The user's inputs are those the Celeris arm got (panel.json): pixel size, kV, Cs, dose per tilt (stated, else the
mdoc's ExposureDose), the mdoc's tilt axis, the binning of super-resolution movies, the gain, the diameter, the
symmetry, the template. Every deviation from a GUI default is in route.json `deviations`; times per stage with the
cores and GPUs each used (CPU and GPU hours) in `stages`.

Mask (one per entry, used for both arms): the template map put on the bin-1 (bin-2) grid, low-passed to 15 A
(relion_image_handler), binarised at the level that encloses the volume the template's EMDB-recommended contour
encloses, extended 3 px with a 6 px soft edge (relion_mask_create). `score` runs relion_postprocess (auto B) with it
on RELION's and on Celeris' final half maps (each first put on that grid and aligned onto the template when not in its
frame) and the FSC at 0.5 against the entry's deposited answer map in the same mask, both hands.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

RELION = os.environ.get("RELION_BIN", "")          # RELION 5.0's bin folder ("": relion_* from PATH)
CTFFIND = os.environ.get("CTFFIND", "ctffind")     # the CTFFIND 4.1.14 executable
CUDA_HOME = os.environ.get("CUDA_HOME", "")        # its bin / lib64 go on PATH / LD_LIBRARY_PATH when given
# AreTomo2 1.1.3 built here for sm_75 - sm_89: the installed build holds code for sm_52 -
# sm_75 only and no PTX, so on the RTX 4500 Ada nodes (sm_89) its kernels do not run - every tilt read as mean 0 / std
# 0, all removed as dark, and RELION's AlignTiltSeries still ends "success" with empty tilt-series stars
ARETOMO2 = os.environ.get("ARETOMO2", "")                    # the AreTomo2 binary (no default: refused when unset)
IMOD = os.environ.get("IMOD_DIR", "/usr/local/IMOD")          # 4.11.25 (batchruntomo for an entry aligned with IMOD)
CORES = int(os.environ.get("LSB_DJOB_NUMPROC") or os.environ.get("RELION_CORES") or 16)
BIN2 = dict(binning=2, box_size=256, crop_size=128)           # = TomoExtract "Bin 2 for refinement"
BIN1 = dict(binning=1, box_size=384, crop_size=192)           # = TomoExtract "Bin 1 for high resolution"


def entry_bins(e: dict) -> tuple[dict, dict]:
    """The two extractions' binning / box / crop: the presets above, with what the panel entry states for the Celeris
    arm's TomoExtract stages (extract2 / extract1: bin, box, crop - e.g. a large particle's box), so both arms cut the
    same boxes."""
    out = []
    for st, base in (("extract2", BIN2), ("extract1", BIN1)):
        x, o = dict(base), e.get(st) or {}
        for kc, kr in (("bin", "binning"), ("box", "box_size"), ("crop", "crop_size")):
            if kc in o:
                v = float(o[kc])
                x[kr] = int(v) if v.is_integer() else v
        out.append(x)
    return out[0], out[1]
MASK_LOWPASS_A, MASK_EXTEND_PX, MASK_SOFT_PX = 15.0, 3, 6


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
    e["PATH"] = search_path(RELION, f"{IMOD}/bin", "/usr/lib64/openmpi/bin", CUDA_HOME and os.path.join(CUDA_HOME, "bin"),
                            e.get("PATH", ""))
    e["LD_LIBRARY_PATH"] = search_path(relion_lib(RELION), f"{IMOD}/lib", "/usr/lib64/openmpi/lib",
                                       CUDA_HOME and os.path.join(CUDA_HOME, "lib64"), e.get("LD_LIBRARY_PATH", ""))
    e.update(IMOD_DIR=IMOD, RELION_QUEUE_USE="no", RELION_MINIMUM_DEDICATED="1", RELION_ERROR_LOCAL_MPI="64",
             RELION_MPIRUN="mpirun --oversubscribe --bind-to none", RELION_CTFFIND_EXECUTABLE=CTFFIND)
    for k in ("RELION_QSUB_COMMAND", "RELION_QSUB_TEMPLATE"):
        e.pop(k, None)
    return e


def sh(cmd, **kw):
    log("$", cmd)
    return subprocess.run(cmd, shell=True, env=env(), text=True, capture_output=True, **kw)


def series_key(name: str) -> str:
    """A series name without its file suffixes (TS_43.mrc -> ts_43), as tomo_panel_run._series_key."""
    import tomo_panel_run as tr
    return tr._series_key(name)


# ------------------------------------------------------------------------------------------------ the route
class Route:
    def __init__(self, key, out):
        self.key, self.root = key, os.path.join(out, key)
        os.makedirs(self.root, exist_ok=True)
        os.chdir(self.root)
        self.rec_path = os.path.join(self.root, "route.json")
        self.rec = json.load(open(self.rec_path)) if os.path.exists(self.rec_path) else \
            dict(entry=key, stages=[], deviations=[], notes=[])
        if not os.path.exists("default_pipeline.star"):
            with open("default_pipeline.star", "w") as f:
                f.write("\n# version 50001\n\ndata_pipeline_general\n\n_rlnPipeLineJobCounter 1\n\n")

    def save(self):
        with open(self.rec_path + ".tmp", "w") as f:
            json.dump(self.rec, f, indent=1, default=str)
        os.replace(self.rec_path + ".tmp", self.rec_path)

    def note(self, kind, text):
        log(f"[{kind}]", text)
        lst = self.rec["deviations" if kind == "deviation" else "notes"]
        if text not in lst:
            lst.append(text)
        self.save()

    def done(self, stage):
        d = [s for s in self.rec["stages"] if s["stage"] == stage and s.get("status") == "success"]
        return d[-1]["dir"] if d else None

    def counter(self):
        for line in open("default_pipeline.star"):
            if line.startswith("_rlnPipeLineJobCounter"):
                return int(line.split()[1])
        return 1

    def job(self, stage, jtype, folder, opts, gpu=False, cores=1):
        """Add a job of jtype with these options (local running), run it, wait for its exit file. cores: the CPU
        cores it uses (MPI ranks x threads), for the CPU hours."""
        d0 = self.done(stage)
        if d0:
            return d0
        n = self.counter()
        d = f"{folder}/job{n:03d}/"
        base = dict(do_queue="No", min_dedicated="1")
        base.update(opts)
        o = ";".join(f"{k} == {v}" for k, v in base.items())
        if jtype.endswith(".tomo"):     # (--addJob cannot make the tomography form of a job: its type label has no
            # ".tomo" - "Job does not contain label: in_optimisation"; a job.star header with rlnJobIsTomo 1 does)
            js = os.path.abspath(f".{stage}_tomo_job.star")
            with open(js, "w") as f:
                f.write(f"\n# version 50001\n\ndata_job\n\n_rlnJobTypeLabel {jtype[:-5]}\n_rlnJobIsContinue 0\n"
                        "_rlnJobIsTomo 1\n\n")
            r = sh(f"relion_pipeliner --addJobFromStar {js} --addJobOptions \"{o}\"")
        else:
            r = sh(f"relion_pipeliner --addJob {jtype} --addJobOptions \"{o}\"")
        if not os.path.isdir(d):
            raise RuntimeError(f"{stage}: job not made: {r.stdout[-1500:]} {r.stderr[-1500:]}")
        t0 = time.time()
        sh(f"relion_pipeliner --RunJobs \"{d}\"")
        while not any(os.path.exists(d + x) for x in ("RELION_JOB_EXIT_SUCCESS", "RELION_JOB_EXIT_FAILURE",
                                                      "RELION_JOB_EXIT_ABORTED")):
            time.sleep(20)
        ok = os.path.exists(d + "RELION_JOB_EXIT_SUCCESS")
        cmd = open(d + "note.txt").read()[-3000:] if os.path.exists(d + "note.txt") else ""
        sec = round(time.time() - t0, 1)
        rec = dict(stage=stage, dir=d, type=jtype, status="success" if ok else "failure", seconds=sec, gpu=gpu,
                   cores=cores, cpu_h=round(sec * cores / 3600, 3), gpu_h=round(sec / 3600, 3) if gpu else 0.0,
                   options=opts, command=" && ".join(x.strip() for x in cmd.splitlines() if "relion_" in x)[-2000:])
        self.rec["stages"].append(rec)
        self.save()
        log(stage, d, rec["status"], sec, "s")
        if not ok:
            err = open(d + "run.err").read()[-2500:] if os.path.exists(d + "run.err") else ""
            out = open(d + "run.out").read()[-1500:] if os.path.exists(d + "run.out") else ""
            raise RuntimeError(f"{stage} {d} failed: {err} {out}")
        return d

    def step(self, stage, fn, gpu=False, cores=1):
        """A step that is not a RELION job (the harness' own: coordinates, masks), timed and recorded like one."""
        d0 = self.done(stage)
        if d0:
            return d0
        t0 = time.time()
        out = fn()
        sec = round(time.time() - t0, 1)
        self.rec["stages"].append(dict(stage=stage, dir=out, status="success", seconds=sec, gpu=gpu, cores=cores,
                                       cpu_h=round(sec * cores / 3600, 3), gpu_h=0.0, harness=True))
        self.save()
        return out


# ------------------------------------------------------------------------------------------------ inputs
def entry(panel, key):
    p = json.load(open(panel))
    return next(e for e in p["entries"] if e["key"] == key)


def mdoc_value(path, key):
    """A value of an mdoc's header or first section: `key = x`, or a title line `[T = ... key = x, ...]`."""
    pat = re.compile(rf"{key}\s*=\s*([-+0-9.eE]+)", re.I)
    for line in open(path, errors="ignore"):
        m = pat.search(line)
        if m:
            return float(m.group(1))
    return None


def mdoc_column(path, key):
    pat = re.compile(rf"^\s*{key}\s*=\s*(.+)$")
    out = []
    for line in open(path, errors="ignore"):
        m = pat.match(line)
        if m:
            out.append(m.group(1).strip())
    return out


def prepare_inputs(R, e):
    """Frames/ (links to the entry's linked movies) and Mdoc/ (the chosen series' mdocs; a SubFramePath whose file is
    not there under that name but under the same stem - EMPIAR-13735's _EER.tif for .eer files - pointed at it, as a
    user would edit the mdoc for RELION's exact-name match). Returns per-series facts (axis, dose, frames, size)."""
    imp = e["import"]
    frames = imp.get("frames")
    os.makedirs("Mdoc", exist_ok=True)
    have = {os.path.basename(f): f for f in glob.glob(os.path.join(frames, "*")) if os.path.exists(f)}
    by_stem = {os.path.splitext(k)[0]: k for k in have}
    keys = {series_key(s) for s in e["series"]}
    info, renamed, prefixed, links = {}, 0, 0, {}
    for m in sorted(glob.glob(os.path.join(imp["mdoc"], "*.mdoc"))):
        name = os.path.basename(m)
        stem = name.split(".")[0]
        if series_key(stem) not in keys:
            continue
        text = open(m, errors="ignore").read()

        def fix(mt):
            nonlocal renamed, prefixed
            path = mt.group(2).strip()
            b = path.replace("\\", "/").rsplit("/", 1)[-1]
            if b not in have and os.path.splitext(b)[0] in by_stem:
                renamed += 1
                b = by_stem[os.path.splitext(b)[0]]
            if b not in have:
                return mt.group(0)
            # RELION 5.0.1's import keeps a series only when its mdoc's stem is part of a movie's name (EMPIAR-13735:
            # J-013.mdoc, movies G9_Position_4_2_*.eer - "Wrote STAR files for 0 tilt-series"): such movies are linked
            # under the series' name
            ln = b if stem in os.path.splitext(b)[0] else f"{stem}_{b}"
            prefixed += ln != b
            links[ln] = have[b]
            return mt.group(1) + path[: len(path) - len(path.replace("\\", "/").rsplit("/", 1)[-1])] + ln
        text = re.sub(r"^(\s*SubFramePath\s*=\s*)(.+)$", fix, text, flags=re.M)
        with open(os.path.join("Mdoc", name), "w") as f:
            f.write(text)
    if prefixed:                                   # Frames/ = links under the names RELION matches
        if os.path.islink("Frames"):
            os.unlink("Frames")
        os.makedirs("Frames", exist_ok=True)
        for ln, src in links.items():
            if not os.path.lexists(os.path.join("Frames", ln)):
                os.symlink(src, os.path.join("Frames", ln))
        R.note("deviation", f"{prefixed} movies linked into Frames/ under '<series>_<file name>': RELION 5.0.1's import "
                            "drops a series whose mdoc name is not part of its movies' names")
    elif not os.path.lexists("Frames"):
        os.symlink(frames, "Frames")
    have = {**have, **links}
    for m in sorted(glob.glob(os.path.join("Mdoc", "*.mdoc"))):
        name = os.path.basename(m)
        subs = [p.replace("\\", "/").rsplit("/", 1)[-1] for p in mdoc_column(os.path.join("Mdoc", name), "SubFramePath")]
        nsub = [float(x) for x in mdoc_column(m, "NumSubFrames") if x]
        dose = [float(x) for x in mdoc_column(m, "ExposureDose") if x]
        size = mdoc_column(m, "ImageSize")
        info[name.split(".")[0]] = dict(
            mdoc=name, axis=mdoc_value(m, "TiltAxisAngle") if mdoc_value(m, "TiltAxisAngle") is not None
            else mdoc_value(m, "Tilt axis angle"), tilts=len(subs), found=sum(s in have for s in subs),
            frames=float(np.median(nsub)) if nsub else None, dose=float(np.median(dose)) if dose else None,
            size=[int(x) for x in size[0].split()[:2]] if size else None, ext=os.path.splitext(subs[0])[1] if subs else "")
    if renamed:
        R.note("deviation", f"mdoc: {renamed} SubFramePath entries name a file that is on disk under another "
                            "extension (RELION's import matches the exact name): pointed at the file on disk")
    R.rec["series_inputs"] = info
    R.save()
    return info


def frames_of(path):
    """Frames in one movie (MRC: nz; TIFF / EER: pages)."""
    if path.lower().endswith((".mrc", ".mrcs")):
        import mrcfile
        with mrcfile.open(path, header_only=True, permissive=True) as m:
            return int(m.header.nz)
    import tifffile
    with tifffile.TiffFile(path) as t:
        return len(t.pages)


def aretomo_wrapper(R) -> str:
    """AreTomo2 behind a wrapper that passes -Gpu 0: RELION 5.0.1's AlignTiltSeries runs it with
    --gpu ${CUDA_VISIBLE_DEVICES} whatever gpu_ids says, and under a scheduler that sets CUDA_VISIBLE_DEVICES to the
    card's physical number (LSF here) that index does not exist in the job ("GPU 3 is invalid"); device 0 is the one
    card the job sees."""
    if not ARETOMO2:
        raise SystemExit("set ARETOMO2 to the AreTomo2 binary (no default; RELION's AlignTiltSeries runs it)")
    w = os.path.abspath("aretomo2_gpu0.sh")
    with open(w, "w") as f:
        f.write("#!/bin/bash\n# AreTomo2 on the job's one visible GPU (scripts/tomo_panel_relion.py aretomo_wrapper)\n"
                "a=()\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-Gpu\" ]; then a+=(-Gpu 0); shift\n"
                "    while [ $# -gt 0 ] && [[ \"$1\" =~ ^[0-9]+$ ]]; do shift; done; continue; fi\n"
                "  a+=(\"$1\"); shift\ndone\n"
                f"exec {ARETOMO2} \"${{a[@]}}\"\n")
    os.chmod(w, 0o755)
    R.note("deviation", "AreTomo2 called through a wrapper passing -Gpu 0: RELION 5.0.1's AlignTiltSeries passes "
                        "$CUDA_VISIBLE_DEVICES (the card's physical number under LSF) as AreTomo2's device index, which "
                        "does not exist inside the job, and ignores gpu_ids")
    return w


def gain_mrc(R, gain):
    """The gain as MRC (IMOD dm2mrc for a .dm4: the conversion a RELION user makes)."""
    if not gain:
        return ""
    if gain.lower().endswith((".mrc", ".mrcs")):
        return gain
    out = os.path.abspath("gain/" + os.path.splitext(os.path.basename(gain))[0] + ".mrc")
    if not os.path.exists(out):
        os.makedirs("gain", exist_ok=True)
        r = sh(f"dm2mrc {gain} {out}")
        if not os.path.exists(out):
            raise RuntimeError("dm2mrc: " + r.stdout[-800:] + r.stderr[-800:])
    R.note("deviation", f"gain {os.path.basename(gain)} converted to MRC with IMOD dm2mrc (RELION reads MRC / TIFF gains)")
    return out


def gain_orientation(R, gain, movies, nframes):
    """RELION's gain rotation / flip for this gain: relion_estimate_gain on tilt movies (RELION's own reading of their
    frames) correlated with the given gain under each candidate, as panel_relion.gain_orientation."""
    import mrcfile
    ROT = ["No rotation (0)", "90 degrees (1)", "180 degrees (2)", "270 degrees (3)"]
    FLIP = ["No flipping (0)", "Flip upside down (1)", "Flip left to right (2)"]
    os.makedirs("gain_check", exist_ok=True)
    est = "gain_check/estimated.mrc"
    if not os.path.exists(est):
        with open("gain_check/movies.star", "w") as f:
            f.write("\ndata_optics\n\nloop_\n_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnMicrographOriginalPixelSize #3\n"
                    "_rlnVoltage #4\n_rlnSphericalAberration #5\n_rlnAmplitudeContrast #6\n")
            f.write("opticsGroup1 1 1.0 300 2.7 0.1\n\n\ndata_movies\n\nloop_\n_rlnMicrographMovieName #1\n_rlnOpticsGroup #2\n")
            for m in movies:
                f.write(f"{m} 1\n")
        r = sh(f"relion_estimate_gain --i gain_check/movies.star --o {est} --j {CORES} --max_frames {nframes}")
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
    R.note("deviation", f"gain orientation from relion_estimate_gain on {len(movies)} tilt movies vs the given gain: "
                        f"{R.rec['gain_check']} -> {ROT[best[0]]}, {FLIP[best[1]]}")
    return ROT[best[0]], FLIP[best[1]]


def empty_tilt_series(job_dir) -> list:
    """Names of the tilt series an AlignTiltSeries job left without a tilt (its per-series star missing, empty or with
    no data row) - RELION 5.0.1 ends such a job "success" (AreTomo2 removing every tilt as dark) and only
    ReconstructTomograms fails, reading them."""
    out = []
    glob_star = os.path.join(job_dir, "aligned_tilt_series.star")
    rows = [ln.split() for ln in open(glob_star) if ln.strip() and not ln.lstrip().startswith(("#", "_", "data_", "loop_"))]
    for r in rows:
        if len(r) < 2:
            continue
        f = r[1] if os.path.isabs(r[1]) else os.path.join(os.path.dirname(os.path.dirname(os.path.normpath(job_dir))), r[1])
        if not os.path.exists(f):
            f = os.path.join(job_dir, "tilt_series", os.path.basename(r[1]))
        n = 0
        if os.path.exists(f):
            n = sum(1 for ln in open(f) if ln.strip() and not ln.lstrip().startswith(("#", "_", "data_", "loop_")))
        if n == 0:
            out.append(r[0])
    return out


# ------------------------------------------------------------------------------------------------ star helpers
def read_star(path):
    from celeris.star import read_star as rs
    return rs(path)


def tomograms(tomo_dir):
    """{RELION tomo name: (tomogram path, size xyz unbinned, binned pixel)} of a ReconstructTomograms job."""
    b = read_star(tomo_dir + "tomograms.star")
    df = next(v for v in b.values() if hasattr(v, "columns") and "rlnTomoName" in v.columns)
    out = {}
    for r in df.itertuples(index=False):
        d = r._asdict()
        out[str(d["rlnTomoName"])] = (d.get("rlnTomoReconstructedTomogram"),
                                      [int(d.get(f"rlnTomoSize{a}", 0)) for a in "XYZ"],
                                      float(d.get("rlnTomoTomogramBinning", 1)) * float(d["rlnTomoTiltSeriesPixelSize"]))
    return out


def deposited_in_frame(e, name, tomo_path, tomo_apix, log=log):
    """The deposited picks of one series in Å about this tomogram's centre (x, y, z), and how they were brought
    there: registration of the tomogram onto the deposited one (tomo_panel_score.register_volumes, as the panel scores
    picks), or - no deposited tomogram, picks already RELION 5 centred coordinates (hiv: RELION's tutorial) - as they
    are. None where neither holds (stacks-only 10045: voxel picks without their tomogram's frame)."""
    import mrcfile
    import tomo_panel_run as tr
    import tomo_panel_score as ps
    spec = e.get("truth") or {}
    gt, frame = tr.truth_points(spec, name)
    if gt is None:
        return None, dict(error="no deposited picks for this series")
    pat = spec.get("tomograms")
    files = sorted(glob.glob(pat.format(series=name))) if pat else []
    via = str((e.get("relion") or {}).get("frame_via") or "")
    if via and frame == "centred_a" and not files:
        from tomo_panel_build import expand
        via = expand(via, series=name)             # ({TOMO_PANEL_CELERIS_RUN}: refused when unset)
    bridge = sorted(glob.glob(via)) if via and frame == "centred_a" and not files else []
    if bridge:
        # centred coordinates of another alignment's gauge (hiv: RELION's tutorial alignment) and no tomogram of it:
        # registered through a tomogram in whose frame the coordinates are known to hold (entry relion.frame_via,
        # z offset 0), so they land in this alignment's tomogram where they lie in that one
        with mrcfile.mmap(tomo_path, permissive=True) as f:
            ours = np.array(f.data, np.float32)
        with mrcfile.mmap(bridge[0], permissive=True) as f:
            ref = np.array(f.data, np.float32)
            ref_apix = float(f.voxel_size.x)
        r = ps.register_volumes(ours, tomo_apix, ref, ref_apix, voxel_a=float(spec.get("register_voxel_a") or 40.0))
        pts = r["map"](gt / ref_apix + np.array(ref.shape[::-1]) // 2)
        how = {k: v for k, v in r.items() if k != "map"}
        how.update(registration="through a tomogram in the coordinates' frame", frame_via=bridge[0])
        log("registered via", name, json.dumps({k: how[k] for k in ("cc", "proper_cc", "improper_cc", "mirror")}))
        return pts, how
    if not files:
        if frame == "centred_a":
            return gt, dict(registration="none: deposited RELION 5 centred coordinates used as they are")
        return None, dict(error="no deposited tomogram to bring voxel picks into this frame")
    with mrcfile.mmap(tomo_path, permissive=True) as f:
        ours = np.array(f.data, np.float32)
    with mrcfile.mmap(files[0], permissive=True) as f:
        dep = np.array(f.data, np.float32)
        hdr = float(f.voxel_size.x)
    dep_apix = float(spec.get("tomogram_apix") or hdr)
    r = ps.register_volumes(ours, tomo_apix, dep, dep_apix, voxel_a=float(spec.get("register_voxel_a") or 40.0))
    if frame == "centred_a":
        gt = gt / dep_apix + np.array(dep.shape[::-1]) // 2
    pts = r["map"](gt)
    how = {k: v for k, v in r.items() if k != "map"}
    how.update(registration="tomogram", deposited_file=os.path.basename(files[0]))
    log("registered", name, json.dumps({k: how[k] for k in ("cc", "proper_cc", "improper_cc", "mirror")}))
    return pts, how


def write_centred_star(path, rows):
    """rows: [(tomo name, (N, 3) Å about the tomogram centre)] -> what relion_tomo_import_coordinates reads: one star
    per tomogram (beside path, in <path stem>/<name>.star: rlnTomoName + centred coordinates) and at path the index
    (rlnTomoName, rlnTomoImportParticleFile) - one star of all coordinates is refused ("does not contain coordinate
    file names (rlnTomoImportParticleFile)")."""
    d = os.path.splitext(path)[0]
    os.makedirs(d, exist_ok=True)
    index = []
    for name, p in rows:
        fn = os.path.join(d, f"{name}.star")
        with open(fn, "w") as f:
            f.write("\n# version 50001\n\ndata_particles\n\nloop_\n_rlnTomoName #1\n_rlnCenteredCoordinateXAngst #2\n"
                    "_rlnCenteredCoordinateYAngst #3\n_rlnCenteredCoordinateZAngst #4\n")
            for x, y, z in np.asarray(p, float):
                f.write(f"{name} {x:.2f} {y:.2f} {z:.2f}\n")
        index.append((name, fn))
    with open(path, "w") as f:
        f.write("\n# version 50001\n\ndata_\n\nloop_\n_rlnTomoName #1\n_rlnTomoImportParticleFile #2\n")
        for name, fn in index:
            f.write(f"{name} {fn}\n")


# ------------------------------------------------------------------------------------------------ maps, masks
def emdb_contour(emdb_id):
    import urllib.request
    url = f"https://www.ebi.ac.uk/emdb/api/entry/map/EMD-{emdb_id}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "panel/1.0"}), timeout=60) as r:
        j = json.load(r)
    c = j["map"]["contour_list"]["contour"]
    c = c[0] if isinstance(c, list) else c
    return float(c["level"])


def on_grid(path, apix, box, out):
    """A map (non-cubic: padded to a cube, voltools._read) on this grid (celeris jobs.map_to_box: exact Fourier)."""
    from celeris.jobs import map_to_box
    from celeris.maputil import write_mrc
    from celeris.voltools import _read
    v, a = _read(path)
    m = map_to_box(v, float(a), int(box), float(apix)).numpy().astype(np.float32)
    write_mrc(out, m, float(apix))
    return out


def entry_masks(R, e, grids, out_dir):
    """One mask per grid (name -> (apix, box)) from the template (module docstring); recorded in route.json."""
    import mrcfile
    from celeris.voltools import _read
    os.makedirs(out_dir, exist_ok=True)
    p = e["particle"]
    tv, ta = _read(p["template"])
    level = None
    try:
        level = emdb_contour(p["template_emdb"])
    except Exception as x:                                         # noqa: BLE001
        R.note("note", f"EMDB contour of EMD-{p['template_emdb']} not read ({x}): mean + 3 sd used")
    if level is None:
        level = float(tv.mean() + 3 * tv.std())
    vol_a3 = float((tv > level).sum()) * float(ta) ** 3
    out = {}
    for name, (apix, box) in grids.items():
        ref = on_grid(p["template"], apix, box, os.path.join(out_dir, f"template_{name}.mrc"))
        lp = os.path.join(out_dir, f"template_{name}_lp{int(MASK_LOWPASS_A)}.mrc")
        if not os.path.exists(lp):
            sh(f"relion_image_handler --i {ref} --o {lp} --lowpass {MASK_LOWPASS_A} --angpix {apix}")
        v = np.asarray(mrcfile.read(lp), np.float32)
        n_in = max(1, int(round(vol_a3 / apix ** 3)))
        thr = float(np.sort(v.ravel())[::-1][min(n_in, v.size) - 1])
        mk = os.path.join(out_dir, f"mask_{name}.mrc")
        if not os.path.exists(mk):
            r = sh(f"relion_mask_create --i {lp} --o {mk} --ini_threshold {thr:.6g} --extend_inimask {MASK_EXTEND_PX} "
                   f"--width_soft_edge {MASK_SOFT_PX} --angpix {apix} --j {CORES}")
            if not os.path.exists(mk):
                raise RuntimeError("relion_mask_create: " + r.stderr[-1500:])
        frac = float((np.asarray(mrcfile.read(mk)) > 0.5).mean())
        out[name] = dict(mask=mk, template=ref, apix=apix, box=box, threshold=thr, fraction=round(frac, 5))
    R.rec["masks"] = dict(out, template_level=level, template_volume_a3=round(vol_a3))
    R.save()
    return out


# ------------------------------------------------------------------------------------------------ run
def state_axes(R, e: dict, info: dict) -> None:
    """The entry's relion.tilt_axis_for_mdoc {mdoc axis: stated axis}: each series' mdoc axis replaced by the stated one
    (in place), and the deviation recorded."""
    stated = {round(float(k), 2): float(v) for k, v in ((e.get("relion") or {}).get("tilt_axis_for_mdoc") or {}).items()}
    if stated:                    # (the mdoc's axis is not the images' one: the axis a RELION user states at Import)
        for v in info.values():
            if v["axis"] is not None and round(v["axis"], 2) in stated:
                v["axis"] = stated[round(v["axis"], 2)]
        R.note("deviation", f"Import tilt axis: the images' axis stated in place of the mdoc's ({stated}: mdoc -> "
                            "stated). With the mdoc's, AreTomo2 kept it (+-6 deg) and the tomograms matched neither "
                            "the deposited ones nor ours (registration cc 0.02-0.06); the values are the axes Celeris' "
                            "TomoMotionCtf found in the images (its summary's axis note)")


def run(a):
    e = entry(a.panel, a.key)
    B2, B1 = entry_bins(e)
    R = Route(a.key, a.out)
    t_start = time.time()
    R.rec.setdefault("started", time.strftime("%Y-%m-%d %H:%M:%S"))
    R.rec.pop("error", None)
    R.rec["host"], R.rec["gpus"] = os.uname().nodename, os.environ.get("CUDA_VISIBLE_DEVICES")
    imp, p = e["import"], e["particle"]
    if not imp.get("mdoc") or not imp.get("frames"):
        raise SystemExit(f"{a.key}: RELION 5's import takes tilt movies (or images) with an mdoc; this entry has "
                         "tilt stacks only")
    info = prepare_inputs(R, e)
    apix, binf = float(imp["apix"]), int(float((e.get("motion") or {}).get("bin") or 1))
    tilt_apix = apix * binf
    first = next(iter(info.values()))
    sub0 = mdoc_column(os.path.join("Mdoc", first["mdoc"]), "SubFramePath")[0].replace("\\", "/").rsplit("/", 1)[-1]
    movie0 = os.path.realpath(os.path.join("Frames", sub0))
    ext = os.path.splitext(movie0)[1].lower()
    dose = float(imp.get("dose_per_tilt") or 0) or float(np.median([v["dose"] for v in info.values() if v["dose"]]))
    if not imp.get("dose_per_tilt"):
        R.note("note", f"dose per tilt {dose:.3f} e/A^2: the mdocs' ExposureDose (as Celeris reads it)")
    state_axes(R, e, info)
    axes = sorted({round(v["axis"], 2) for v in info.values() if v["axis"] is not None})
    axis = float(imp.get("tilt_axis_deg") if imp.get("tilt_axis_deg") is not None else
                 max(axes, key=lambda x: sum(round(v["axis"], 2) == x for v in info.values())))
    R.rec["inputs"] = dict(apix=apix, bin=binf, kv=imp["kv"], cs_mm=imp["cs_mm"], dose_per_tilt=dose, tilt_axis=axis,
                           axes=axes, diameter_a=p["diameter_a"], sym=p["sym"], template=p["template"], ext=ext)
    R.save()
    ip = R.job("import", "relion.importtomo", "Import", dict(
        movie_files=f"Frames/*{ext}", mdoc_files="Mdoc/*.mdoc", angpix=apix, kV=imp["kv"], Cs=imp["cs_mm"], Q0=0.1,
        dose_rate=round(dose, 4), dose_is_per_movie_frame="No", tilt_axis_angle=axis), cores=1)
    got = sorted(os.path.splitext(os.path.basename(x))[0] for x in glob.glob(ip + "tilt_series/*.star"))
    if len(got) != len(info):
        raise RuntimeError(f"RELION's import wrote {len(got)} of {len(info)} tilt series ({got})")
    if len(axes) > 1:                                              # one Import value; each series its own mdoc's axis
        fixed = []
        for st in glob.glob(ip + "tilt_series/*.star"):
            nm = os.path.splitext(os.path.basename(st))[0]
            v = next((x for k, x in info.items() if series_key(k) == series_key(nm)), None)
            if v is None or v["axis"] is None or abs(v["axis"] - axis) < 0.01:
                continue
            txt = open(st).read()
            lines = txt.splitlines()
            hdr = [ln for ln in lines if ln.startswith("_rln")]
            col = next(i for i, ln in enumerate(hdr) if ln.split()[0] == "_rlnTomoNominalTiltAxisAngle")
            out, seen = [], False
            for ln in lines:
                f = ln.split()
                if seen and len(f) == len(hdr) and not ln.startswith("_"):
                    f[col] = f"{v['axis']:.6f}"
                    ln = " ".join(f)
                if ln.startswith("_rln") and ln.split()[0] == hdr[-1].split()[0]:
                    seen = True
                out.append(ln)
            open(st, "w").write("\n".join(out) + "\n")
            fixed.append(f"{nm} {v['axis']}")
        R.note("deviation", f"the series come from sessions with different mdoc tilt axes {axes}: Import's one value "
                            f"{axis} and, in the series' own star files, its mdoc's value ({fixed}) - as two imports "
                            "would give")
    nfr = int(round(first["frames"] or frames_of(movie0)))
    if ext == ".eer":
        hw = frames_of(movie0)
        nfr = hw // 32
        R.note("note", f"EER: {hw} hardware frames, grouping 32 (default): {nfr} fractions")
    gain, grot, gflip = gain_mrc(R, (e.get("motion") or {}).get("gain")), "No rotation (0)", "No flipping (0)"
    if gain:
        movies = sorted(glob.glob(f"Frames/*{ext}"))[:: max(1, len(glob.glob(f'Frames/*{ext}')) // 24)][:24]
        grot, gflip = gain_orientation(R, gain, [os.path.abspath(m) for m in movies], 20 * nfr)
    if binf > 1:
        R.note("note", f"MotionCorr binning {binf} (super-resolution movies, as stated for Celeris)")
    mc = R.job("motioncorr", "relion.motioncorr.own", "MotionCorr", dict(
        input_star_mics=ip + "tilt_series.star", do_own_motioncor="Yes", bin_factor=binf, fn_gain_ref=gain,
        gain_rot=grot, gain_flip=gflip, dose_per_frame=round(dose / max(nfr, 1), 4), nr_mpi=4,
        nr_threads=max(1, CORES // 4)), cores=CORES)
    ctf = R.job("ctffind", "relion.ctffind.ctffind4", "CtfFind", dict(
        input_star_mics=mc + "corrected_tilt_series.star", fn_ctffind_exe=CTFFIND, nr_mpi=CORES), cores=CORES)
    R.note("deviation", "CtfFind: CTFFIND 4.1.14 (the site GUI's default path is 4.1.5; the RELION 5 tutorial uses 4.1.14)")
    R.note("deviation", "ExcludeTiltImages not run: it is an interactive napari job; no tilt excluded (CtfFind's "
                        "tilt_series_ctf.star goes to AlignTiltSeries)")
    if a.until == "ctffind":
        R.rec["cpu_part_seconds"] = round(time.time() - t_start, 1)
        R.save()
        return
    rl = e.get("relion") or {}
    xa = str(rl.get("aretomo_args") or "")          # (an entry where the default step failed)
    if rl.get("align") == "imod_patch":             # AreTomo2 failed on the entry: IMOD patch tracking, RELION's defaults
        os.environ.setdefault("IMOD_DIR", IMOD)
        os.environ["PATH"] = f"{IMOD}/bin:" + os.environ.get("PATH", "")
        al = R.job("align", "relion.aligntiltseries", "AlignTiltSeries", dict(
            in_tiltseries=ctf + "tilt_series_ctf.star", do_aretomo2="No", do_imod_patchtrack="Yes",
            fn_batchtomo_exe=f"{IMOD}/bin/batchruntomo", nr_mpi=1), cores=CORES)
        R.note("deviation", "AlignTiltSeries: IMOD 4.11.25 patch tracking (RELION's default patch size and overlap) "
               "instead of AreTomo2: " + str(rl.get("align_why") or "AreTomo2 failed on this entry"))
    else:
        al = R.job("align", "relion.aligntiltseries", "AlignTiltSeries", dict(
            in_tiltseries=ctf + "tilt_series_ctf.star", do_aretomo2="Yes", fn_aretomo_exe=aretomo_wrapper(R),
            gpu_ids="0", **({"other_aretomo_args": xa} if xa else {})), gpu=True, cores=1)
    if xa and rl.get("align") != "imod_patch":
        R.note("deviation", f"AlignTiltSeries: AreTomo2 given '{xa}': "
               + str(rl.get("aretomo_args_why") or "the default run failed"))
    if rl.get("align") != "imod_patch":
        R.note("deviation", f"AlignTiltSeries: AreTomo2 1.1.3 at {ARETOMO2}, built for sm_75 - sm_89 (the GUI's default "
                            "path does not exist on these nodes; the installed build has no code for sm_89 and reads "
                            "every tilt as 0 there; IMOD is installed too, AreTomo2 needs no fiducials)")
    gone = empty_tilt_series(al)
    if gone:                            # (RELION ends the job "success"; make it a failure that a rerun redoes)
        for st in R.rec["stages"]:
            if st["stage"] == "align" and st.get("status") == "success":
                st["status"] = "failure_empty_tilt_series"
        R.save()
        raise RuntimeError(f"AlignTiltSeries left no tilt in {gone} (every tilt removed as dark): see the AreTomo2 logs "
                           "in its external/ folder")
    sizes = {tuple(v["size"]) for v in info.values() if v.get("size")}
    nx, ny = sorted(sizes)[0] if sizes else (4000, 4000)
    import mrcfile
    mics = sorted(glob.glob(mc + "**/*.mrc", recursive=True))
    if mics:
        with mrcfile.open(mics[0], header_only=True, permissive=True) as m:
            nx, ny = int(m.header.nx), int(m.header.ny)
    tr_ = R.job("tomograms", "relion.reconstructtomograms", "Tomograms", dict(
        in_tiltseries=al + "aligned_tilt_series.star", xdim=nx, ydim=ny, nr_mpi=1, nr_threads=CORES, do_fourier="No"),
        cores=CORES)
    R.note("deviation", "ReconstructTomograms: Fourier inversion off (weighted back-projection): the GUI's default "
                        "Fourier inversion reads even / odd frame sums, which MotionCorr does not write by default "
                        "('tomogramTable ... does not contain a rlnTomoMicrographNameEven label')")
    R.note("deviation", f"ReconstructTomograms: x / y = the tilt images' size {nx} x {ny} (the GUI's 4000 x 4000 is "
                        "the tutorial's); z 2000, 10 A voxels: defaults")
    T = tomograms(tr_)

    def coords():
        rows, how = [], {}
        for name, (path, size, tapix) in T.items():
            ser = next((s for s in e["series"] if series_key(s) == series_key(name)), name)
            pts, h = deposited_in_frame(e, ser, path, tapix)
            how[name] = h
            if pts is not None:
                rows.append((name, pts))
        R.rec["coordinates"] = dict(how=how, particles={n: len(p_) for n, p_ in rows})
        if (e.get("relion") or {}).get("frame_via"):
            R.note("deviation", "coordinates: the deposited centred coordinates registered into RELION's tomograms "
                   "through the Celeris arm's tomograms, in whose frame they hold: "
                   + str(e["relion"].get("frame_via_why") or ""))
        if not rows:
            raise RuntimeError(f"no deposited picks in RELION's frame: {how}")
        write_centred_star(os.path.abspath("deposited_coordinates.star"), rows)
        return "deposited_coordinates.star"
    R.step("coordinates", coords, cores=1)
    ic = R.job("import_coords", "relion.importtomo", "Import", dict(
        do_coords="Yes", in_coords="deposited_coordinates.star", is_center="Yes"), cores=1)
    parts = (glob.glob(ic + "*particles*.star") or [ic + "particles.star"])[0]
    ex2 = R.job("extract2", "relion.pseudosubtomo", "Extract", dict(
        use_direct_entries="Yes", in_particles=parts, in_tomograms=tr_ + "tomograms.star", nr_mpi=max(1, CORES // 2),
        nr_threads=2, **B2), cores=CORES)
    R.note("deviation", f"Extract: binning / box / crop {B2['binning']} / {B2['box_size']} / {B2['crop_size']} and "
                        f"{B1['binning']} / {B1['box_size']} / {B1['crop_size']} = the Celeris arm's (its presets, or the entry's "
                        "stated boxes)")
    d = float(p["diameter_a"])
    R.job("reconstruct_particle", "relion.reconstructparticletomo", "Reconstruct", dict(
        in_optimisation=ex2 + "optimisation_set.star", sym_name=p["sym"], nr_mpi=max(1, CORES // 2), nr_threads=2,
        **B2), cores=CORES)
    a2, a1 = B2["binning"] * tilt_apix, B1["binning"] * tilt_apix
    masks = R.step("masks", lambda: (entry_masks(R, e, dict(bin2=(a2, B2["crop_size"]), bin1=(a1, B1["crop_size"])),
                                                  os.path.abspath("masks")), "masks")[1], cores=CORES)
    masks = R.rec["masks"]
    scratch = os.environ.get("RELION_SCRATCH_DIR", "")
    rf2 = R.job("refine2", "relion.refine3d.tomo", "Refine3D", dict(          # (.tomo: --ios; relion.refine3d's
        in_optimisation=ex2 + "optimisation_set.star",                         # --i fails on a version-5 star)
        fn_ref=masks["bin2"]["template"], sym_name=p["sym"],
        particle_diameter=round(d), use_gpu="Yes", gpu_ids="0", nr_mpi=3, nr_threads=max(1, CORES // 3),
        scratch_dir=scratch), gpu=True, cores=CORES)
    R.note("deviation", "Refine3D: reference = the Celeris arm's template map on the extraction grid; "
                        "particle diameter = the stated diameter; GPU; 3 MPI ranks on one GPU")
    pp2 = R.job("postprocess2", "relion.postprocess", "PostProcess", dict(
        fn_in=rf2 + "run_half1_class001_unfil.mrc", fn_mask=masks["bin2"]["mask"]), cores=1)
    half = rf2 + "run_half1_class001_unfil.mrc"
    cr = R.job("ctfrefine", "relion.ctfrefinetomo", "CtfRefine", dict(
        in_optimisation=rf2 + "run_optimisation_set.star", in_halfmaps=half, in_refmask=masks["bin2"]["mask"],
        in_post=pp2 + "postprocess.star", nr_mpi=max(1, CORES // 2), nr_threads=2), cores=CORES)
    fa = R.job("framealign", "relion.framealigntomo", "Polish", dict(
        in_optimisation=cr + "optimisation_set.star", in_halfmaps=half, in_refmask=masks["bin2"]["mask"],
        in_post=pp2 + "postprocess.star", nr_mpi=max(1, CORES // 2), nr_threads=2), cores=CORES)
    ex1 = R.job("extract1", "relion.pseudosubtomo", "Extract", dict(
        in_optimisation=fa + "optimisation_set.star", nr_mpi=max(1, CORES // 2), nr_threads=2, **B1), cores=CORES)
    ref1 = os.path.abspath("refine2_on_bin1.mrc")
    if not os.path.exists(ref1):
        on_grid(rf2 + "run_class001.mrc", a1, B1["crop_size"], ref1)
    rf1 = R.job("refine1", "relion.refine3d.tomo", "Refine3D", dict(
        in_optimisation=ex1 + "optimisation_set.star", fn_ref=ref1, sym_name=p["sym"], particle_diameter=round(d),
        use_gpu="Yes", gpu_ids="0", nr_mpi=3, nr_threads=max(1, CORES // 3), scratch_dir=scratch), gpu=True, cores=CORES)
    pp1 = R.job("postprocess1", "relion.postprocess", "PostProcess", dict(
        fn_in=rf1 + "run_half1_class001_unfil.mrc", fn_mask=masks["bin1"]["mask"]), cores=1)
    R.rec["files"] = dict(half1=rf1 + "run_half1_class001_unfil.mrc", half2=rf1 + "run_half2_class001_unfil.mrc",
                          postprocess=pp1 + "postprocess.star", refine1=rf1, refine2=rf2, postprocess2=pp2 + "postprocess.star")
    R.rec["route_seconds"] = round(time.time() - t_start, 1)
    summarise(R)


def pp_resolution(star):
    t = open(star).read()
    m = re.search(r"_rlnFinalResolution\s+([0-9.]+)", t)
    b = re.search(r"_rlnBfactorUsedForSharpening\s+(-?[0-9.]+)", t)
    return (float(m.group(1)) if m else None), (float(b.group(1)) if b else None)


def summarise(R):
    rec = R.rec
    st = {s["stage"]: s for s in rec["stages"]}
    cnt = {}
    for k in ("extract2", "extract1"):
        try:
            b = read_star(st[k]["dir"] + "particles.star")
            cnt[k] = int(sum(len(v) for kk, v in b.items() if hasattr(v, "columns") and "particles" in kk))
        except Exception:                                          # noqa: BLE001
            cnt[k] = None
    rec["particles"] = cnt
    for k in ("postprocess2", "postprocess1"):
        if k in st:
            rec[f"resolution_{k}_a"], rec[f"bfactor_{k}"] = pp_resolution(st[k]["dir"] + "postprocess.star")
    rec["cpu_h"] = round(sum(s.get("cpu_h") or 0 for s in rec["stages"]), 2)
    rec["gpu_stage_h"] = round(sum(s.get("gpu_h") or 0 for s in rec["stages"]), 2)
    warn = []
    for s in rec["stages"]:
        for f in ("run.out", "run.err"):
            pth = (s.get("dir") or "") + f
            if s.get("dir") and os.path.exists(pth):
                for line in open(pth, errors="ignore"):
                    if "WARNING" in line.upper() and len(warn) < 60:
                        warn.append(f"{s['stage']}: {line.strip()[:300]}")
    rec["relion_warnings"] = warn
    R.save()


# ------------------------------------------------------------------------------------------------ score
def score_arm(R, arm, h1p, h2p, e, out_dir, grid="bin1"):
    """relion_postprocess with the entry's bin-1 mask on one arm's half maps (first put on the mask's grid and, when
    not in the template's frame, aligned onto it - one transform for both halves), and the FSC at 0.5 against the
    deposited answer map in that mask, both hands."""
    import tomo_panel_score as ps
    from celeris.jobs import map_to_box
    from celeris.maputil import read_mrc, write_mrc
    from celeris.voltools import align_maps
    mk = R.rec["masks"][grid]
    apix, box = float(mk["apix"]), int(mk["box"])
    os.makedirs(out_dir, exist_ok=True)
    h1, a1 = read_mrc(h1p)
    h2, _ = read_mrc(h2p)
    on = [map_to_box(h, float(a1), box, apix).numpy().astype(np.float32) for h in (h1, h2)]
    tmpl, _ = read_mrc(mk["template"])
    mask, _ = read_mrc(mk["mask"])
    avg = 0.5 * (on[0] + on[1])
    al = align_maps(avg, tmpl, apix, check_hand=True, log=lambda *x: None)
    R_, t = np.asarray(al["R"], float), np.asarray(al["t_a"], float)
    moved = bool(np.degrees(np.arccos(np.clip((np.trace(R_) - 1) / 2, -1, 1))) > 1.0 or np.linalg.norm(t) > apix
                 or al.get("flipped"))
    rec = dict(source=[h1p, h2p], source_apix=float(a1), grid=[apix, box], align=dict(
        angle_deg=round(float(np.degrees(np.arccos(np.clip((np.trace(R_) - 1) / 2, -1, 1)))), 2),
        shift_a=[round(float(x), 2) for x in t], flipped=bool(al.get("flipped")), score=al.get("score"), applied=moved))
    if moved:                                                       # the same transform on both halves
        chk = _apply(avg, al, apix)
        ref = np.asarray(al["aligned"].cpu() if hasattr(al["aligned"], "cpu") else al["aligned"], np.float32)
        rec["align"]["check_cc"] = round(float(np.corrcoef(chk.ravel(), ref.ravel())[0, 1]), 4)
        on = [_apply(h, al, apix).astype(np.float32) for h in on]
    f1, f2 = os.path.join(out_dir, "half1_class001_unfil.mrc"), os.path.join(out_dir, "half2_class001_unfil.mrc")
    write_mrc(f1, on[0], apix)
    write_mrc(f2, on[1], apix)
    r = sh(f"relion_postprocess --mask {mk['mask']} --i {f1} --o {out_dir}/postprocess --angpix {apix} --auto_bfac "
           f"--autob_lowres 10")
    res, bf = pp_resolution(f"{out_dir}/postprocess.star") if os.path.exists(f"{out_dir}/postprocess.star") else (None, None)
    rec.update(relion_postprocess_a=res, bfactor=bf, postprocess_err=None if res else r.stderr[-800:], mask_grid=grid,
               at_nyquist=bool(res and res <= 2.02 * apix))   # (the FSC never fell: a bound, not a measurement)
    A = e.get("answer") or {}
    if A.get("map") and os.path.exists(A["map"]):
        ev, ea = read_mrc(A["map"])
        body = A.get("mask") == "body"                              # (a deposited map of part of the particle)
        rec["vs_answer"] = ps.map_scores(0.5 * (on[0] + on[1]), apix, ev, ea, float(e["particle"]["diameter_a"]),
                                         mask=None if body else mask, mask_apix=apix, log=lambda *x: None,
                                         mask_on_ours=not body, answer_body=body)
        rec["answer_map"] = os.path.basename(A["map"])
        add_via_template(R.root, grid, 0.5 * (on[0] + on[1]), apix, tmpl, mask, e, rec, A["map"])
    return rec


def add_via_template(root, grid, avg, apix, tmpl, mask, e, rec, answer_path):
    """rec["vs_answer"]["via_template"]: the map (on the template's grid and frame) against the answer placed once onto
    the template (tomo_panel_score.answer_on_template, cached per grid in <root>/score/), in the entry's mask - or, for an
    answer of part of the particle, in that answer's own mask."""
    import tomo_panel_score as ps
    from celeris.maputil import read_mrc, write_mrc
    f = os.path.join(root, "score", f"answer_on_template_{grid}.mrc")
    meta = f[:-4] + ".json"
    if os.path.exists(f) and os.path.exists(meta):
        placed, _ = read_mrc(f)
        placed = np.asarray(placed, np.float32)
        info = json.load(open(meta))
    else:
        ev, ea = read_mrc(answer_path)
        r = ps.answer_on_template(np.asarray(tmpl, np.float32), np.asarray(ev, np.float32), float(ea), apix,
                                  float(e["particle"]["diameter_a"]))
        placed = r["map"]
        info = dict(answer_flipped=bool(r["answer_flipped"]), template_ncc=round(float(r["sphere_ncc"]), 4),
                    angle_deg=round(float(r.get("angle_deg") or 0), 2), search=r["search"])
        os.makedirs(os.path.dirname(f), exist_ok=True)
        write_mrc(f, placed, apix)
        json.dump(info, open(meta, "w"), indent=1)
    body = (e.get("answer") or {}).get("mask") == "body"
    mk = ps.body_mask(placed, apix) if body else np.clip(np.asarray(mask, np.float32), 0, 1)
    sph = ps.soft_sphere(avg.shape[0], apix, 0.6 * float(e["particle"]["diameter_a"]))
    rec.setdefault("vs_answer", {})["via_template"] = dict(
        ps.scores_against_placed(avg, placed, apix, mk, sph), **info,
        mask="the answer's own automatic mask" if body else "the entry's mask")


def _apply(h, al, apix):
    """al's transform (align_maps: aligned(x) = mov_h(R (x - t))) applied to another map of the same grid."""
    from scipy import ndimage as ndi
    from celeris.voltools import flip_hand
    v = np.asarray(flip_hand(h) if al.get("flipped") else h, np.float32)
    n = v.shape[0]
    c = np.array([n // 2] * 3, float)
    R_ = np.asarray(al["R"], float)
    t = np.asarray(al["t_a"], float)[::-1] / apix                  # x, y, z A -> z, y, x voxels
    Rz = R_[::-1, ::-1]                                             # x y z -> z y x
    off = c - Rz @ (c + t)
    return ndi.affine_transform(v, Rz, offset=off, order=3, mode="constant", cval=float(v.mean()))


def score(a):
    e = entry(a.panel, a.key)
    R = Route(a.key, a.out)
    sc = R.rec.setdefault("score", {})
    f = R.rec.get("files") or {}
    out = os.path.join(R.root, "score")
    if f.get("half1") and os.path.exists(f["half1"]):
        sc["relion"] = score_arm(R, "relion", f["half1"], f["half2"], e, os.path.join(out, "relion"))
    # the bin-2 refinement too (the stage every arm reaches; a route still running or stopped later has this one)
    rf2, pp2 = _success_dir(R.rec, "refine2"), _success_dir(R.rec, "postprocess2")
    if rf2 and os.path.exists(rf2 + "run_half1_class001_unfil.mrc"):
        sc["relion_bin2"] = score_arm(R, "relion_bin2", rf2 + "run_half1_class001_unfil.mrc",
                                      rf2 + "run_half2_class001_unfil.mrc", e, os.path.join(out, "relion_bin2"), "bin2")
        if pp2 and os.path.exists(pp2 + "postprocess.star"):
            R.rec["resolution_postprocess2_a"] = pp_resolution(pp2 + "postprocess.star")[0]
    if a.celeris:
        import celeris as cel
        from celeris.jobs import half_map_files
        prj = cel.open(os.path.join(a.celeris, "projects", a.key))
        res = json.load(open(os.path.join(a.celeris, "results", f"{a.key}.json")))
        for arm, stage in (("celeris_template", "refine1"), ("celeris_deposited", "drefine1"),
                           ("celeris_template_bin2", "refine2"), ("celeris_deposited_bin2", "drefine2")):
            r = (res.get("stages") or {}).get(stage) or {}
            if r.get("status") != "finished" or not r.get("job"):
                sc[arm] = dict(status=r.get("status") or "not run")
                continue
            j = prj.store.job(int(r["job"]))
            h1, h2 = half_map_files(j)
            # (bin-2 maps in the same mask sampled on the bin-2 grid: put on the bin-1 grid, both halves are zero past
            # their own Nyquist and relion_postprocess read the bin-1 grid's Nyquist)
            sc[arm] = score_arm(R, arm, h1, h2, e, os.path.join(out, arm), "bin2" if arm.endswith("_bin2") else "bin1")
            sc[arm]["celeris_reported_a"] = (r.get("score") or {}).get("resolution_a")
    R.save()
    # (also a file of its own: a route still running saves its own record after each stage, without these)
    json.dump(dict(score=sc, resolution_postprocess2_a=R.rec.get("resolution_postprocess2_a"),
                   particles_extract2=_count(_success_dir(R.rec, "extract2"))),
              open(os.path.join(R.root, "score.json"), "w"), indent=1, default=str)
    log("SCORE", json.dumps({k: {kk: v.get(kk) for kk in ("relion_postprocess_a",)} for k, v in sc.items()}))


def _count(d):
    try:
        b = read_star(d + "particles.star")
        return int(sum(len(v) for kk, v in b.items() if hasattr(v, "columns") and "particles" in kk))
    except Exception:                                              # noqa: BLE001
        return None


def score_answer_only(a):
    """Adds vs_answer.via_template to every arm already scored (score.json beside the route): reads the arm's halves as
    score_arm left them on the template's grid and frame, the entry's mask and template from <out>/<key>/masks/, and the
    answer from the panel's path or --answers-dir. Needs Python and the Celeris env only (no RELION), so it runs on
    a copy of those files anywhere."""
    from celeris.maputil import read_mrc
    e = entry(a.panel, a.key)
    root = os.path.join(a.out, a.key)
    sp = os.path.join(root, "score.json")
    sj = json.load(open(sp))
    A = e.get("answer") or {}
    ans = A.get("map") or ""
    if not os.path.exists(ans) and getattr(a, "answers_dir", ""):
        ans = os.path.join(a.answers_dir, os.path.basename(ans))
    for arm, rec in (sj.get("score") or {}).items():
        d = os.path.join(root, "score", arm)
        f1, f2 = os.path.join(d, "half1_class001_unfil.mrc"), os.path.join(d, "half2_class001_unfil.mrc")
        if not (isinstance(rec, dict) and os.path.exists(f1) and os.path.exists(f2) and os.path.exists(ans)):
            continue
        grid = rec.get("mask_grid") or "bin1"
        h1, apix = read_mrc(f1)
        h2, _ = read_mrc(f2)
        tmpl, _ = read_mrc(os.path.join(root, "masks", f"template_{grid}.mrc"))
        mask, _ = read_mrc(os.path.join(root, "masks", f"mask_{grid}.mrc"))
        avg = 0.5 * (np.asarray(h1, np.float32) + np.asarray(h2, np.float32))
        add_via_template(root, grid, avg, float(apix), np.asarray(tmpl, np.float32), np.asarray(mask, np.float32), e,
                         rec, ans)
        log(a.key, arm, json.dumps(rec["vs_answer"]["via_template"]))
    json.dump(sj, open(sp, "w"), indent=1, default=str)


RIGHT_FACTOR = 2.0       # "right": FSC 0.5 against the answer map (better hand, the entry's mask) <= this x headline


def _success_dir(rec, stage):
    """The folder of a route's last successful run of a stage (RELION job folders are relative to the route's root)."""
    d = [x.get("dir") for x in rec.get("stages") or [] if x.get("stage") == stage and x.get("status") == "success"]
    return d[-1] if d and d[-1] else None


def _best(va):
    """FSC 0.5 against the answer and how it was found: through the template when scored that way (the answer placed
    once onto the template, the arm's map in the template's frame), else the better hand of the arm's own search."""
    vt = (va or {}).get("via_template") or {}
    if vt.get("fsc05_a"):
        return vt["fsc05_a"], "via template" + (", answer mirrored" if vt.get("answer_flipped") else "")
    ok = {h: v for h, v in (va or {}).items() if isinstance(v, dict) and v.get("fsc05_a") and h != "via_template"}
    if not ok:
        return None, None
    h = min(ok, key=lambda k: ok[k]["fsc05_a"])
    return ok[h]["fsc05_a"], h


def table(a):
    """One markdown table over every entry run here: per arm the resolution it reports itself, relion_postprocess in
    the entry's one mask (the headline), FSC 0.5 against the answer map in that mask (better hand), the time, and
    right = that FSC 0.5 within RIGHT_FACTOR x the headline."""
    rows = ["| entry | arm | particles | own report (A) | headline: relion_postprocess, one mask (A) | vs answer FSC 0.5 "
            "(A, hand) | right? | wall h | GPU h | CPU h |", "|---|---|---|---|---|---|---|---|---|---|"]
    cel, recs = {}, []
    for k in sorted(os.listdir(a.out)):
        rp = os.path.join(a.out, k, "route.json")
        if not os.path.exists(rp) or k.startswith("superseded"):
            continue
        r = json.load(open(rp))
        cel = {}
        if a.celeris and os.path.exists(os.path.join(a.celeris, "results", f"{k}.json")):
            cel = json.load(open(os.path.join(a.celeris, "results", f"{k}.json"))).get("stages") or {}
        sp = os.path.join(a.out, k, "score.json")
        sj = json.load(open(sp)) if os.path.exists(sp) else {}
        sc = sj.get("score") or r.get("score") or {}
        r.setdefault("resolution_postprocess2_a", sj.get("resolution_postprocess2_a"))
        r.setdefault("particles", {}).setdefault("extract2", sj.get("particles_extract2"))
        last_of = {}
        for s in r.get("stages") or []:                 # a stage's last record (superseded runs of it left out)
            if not str(s.get("status")).startswith("superseded"):
                last_of[s["stage"]] = s.get("status")
        failed = [x for x, v in last_of.items() if v != "success"]
        done = {s["stage"] for s in r.get("stages") or [] if s.get("status") == "success"}
        wall = sum(float(s.get("seconds") or 0) for s in r.get("stages") or []) / 3600
        st_ = r.get("stages") or []
        upto = lambda name: sum(float(s.get("seconds") or 0) for s in st_[:max(
            [i for i, s in enumerate(st_) if s.get("stage") == name and s.get("status") == "success"] or [-1]) + 1]) / 3600
        gpu_upto = lambda name: sum(float(s.get("gpu_h") or 0) for s in st_[:max(
            [i for i, s in enumerate(st_) if s.get("stage") == name and s.get("status") == "success"] or [-1]) + 1])
        arms = [("RELION 5", sc.get("relion") or {}, r.get("resolution_postprocess1_a"),
                 (r.get("particles") or {}).get("extract1"), wall, r.get("gpu_stage_h"), r.get("cpu_h"),
                 None if "postprocess1" in done else (f"stopped at {failed[-1]}" if failed else "not finished (running, or stopped by hand)")),
                ("RELION 5, bin 2", sc.get("relion_bin2") or {}, r.get("resolution_postprocess2_a"),
                 (r.get("particles") or {}).get("extract2"), upto("postprocess2") if "postprocess2" in done else wall,
                 gpu_upto("postprocess2") if "postprocess2" in done else None, None,
                 None if "postprocess2" in done else (f"stopped at {failed[-1]}" if failed else "not finished (running, or stopped by hand)"))]
        for arm, chain in (("Celeris, template picks", ("import", "motion", "align", "reconstruct", "pick", "extract2",
                                                         "refine2", "ctfrefine", "polish", "extract1", "refine1")),
                           ("Celeris, deposited picks", ("import", "motion", "align", "reconstruct", "dpick",
                                                         "dextract2", "drefine2", "dctfrefine", "dpolish", "dextract1",
                                                         "drefine1")),
                           ("Celeris, template picks, bin 2", ("import", "motion", "align", "reconstruct", "pick",
                                                               "extract2", "refine2")),
                           ("Celeris, deposited picks, bin 2", ("import", "motion", "align", "reconstruct", "dpick",
                                                                "dextract2", "drefine2"))):
            last = chain[-1]
            ss = [cel.get(x) or {} for x in chain]
            w = sum(float(x.get("job_seconds") or x.get("seconds") or 0) for x in ss) / 3600
            g = sum(float(x.get("gpu_h") or 0) for x in ss)
            ls = (cel.get(last) or {}).get("score") or {}
            stop = None if (cel.get(last) or {}).get("status") == "finished" else \
                next((f"{x}: {cel.get(x, {}).get('status', 'not run')}" for x in chain
                      if (cel.get(x) or {}).get("status") != "finished"), "")
            arms.append((arm, sc.get(("celeris_template" if "template" in arm else "celeris_deposited")
                                     + ("_bin2" if "bin 2" in arm else "")) or {},
                         ls.get("resolution_a"), ls.get("particles"), w, g, None, stop))
        for arm, s_, own, n, w, g, c, stop in arms:
            head = s_.get("relion_postprocess_a")
            f05, hand = _best(s_.get("vs_answer"))
            right = "-" if not (head and f05) else ("yes" if f05 <= RIGHT_FACTOR * head else "no")
            fmt = lambda x, d=2: "-" if x is None else (f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x))
            nyq = " (at the grid's Nyquist)" if s_.get("at_nyquist") else ""
            recs.append(dict(entry=k, arm=arm, particles=n, own_report_a=own, relion_postprocess_a=head,
                             headline_at_nyquist=bool(s_.get("at_nyquist")),
                             vs_answer_fsc05_a=f05, hand=hand, right=None if stop or right == "-" else right == "yes",
                             stopped=stop, wall_h=None if w is None else round(w, 2),
                             gpu_h=None if g is None else round(float(g), 2), cpu_h=None if c is None else round(float(c), 1),
                             deviations=(r.get("deviations") or []) if arm == "RELION 5" else None))
            rows.append(f"| {k} | {arm} | {fmt(n, 0)} | {fmt(own)} | {fmt(head)}{nyq} | "
                        f"{fmt(f05)}{' (' + hand + ')' if hand else ''} | {right if not stop else stop} | {fmt(w, 1)} | "
                        f"{fmt(g, 2)} | {fmt(c, 1)} |")
    txt = "\n".join(rows) + "\n"
    print(txt)
    if a.md:
        open(a.md, "w").write(txt)
    if getattr(a, "json", ""):
        json.dump(dict(record="Tomography panel: RELION 5 and Celeris from the same series", rule=f"right = FSC 0.5 "
                       f"against the answer map <= {RIGHT_FACTOR:g} x the relion_postprocess resolution (one mask per "
                       "entry, both arms)", rows=recs), open(a.json, "w"), indent=1, default=str)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--out", required=True)
    t.add_argument("--celeris", default="")
    t.add_argument("--md", default="")
    t.add_argument("--json", default="")
    for n in ("run", "score"):
        s = sub.add_parser(n)
        s.add_argument("key")
        s.add_argument("--panel", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--until", default="")
        s.add_argument("--celeris", default="")
        s.add_argument("--answer-only", action="store_true", help="score: only add vs_answer.via_template to the "
                       "arms in score.json (no RELION needed)")
        s.add_argument("--answers-dir", default="", help="score --answer-only: where the answer maps are, when the "
                       "panel's paths do not exist here")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    if a.cmd == "table":
        return table(a)
    try:
        (run if a.cmd == "run" else score_answer_only if getattr(a, "answer_only", False) else score)(a)
    except Exception as x:                                         # noqa: BLE001 - a failure is a result
        import traceback
        rp = os.path.join(a.out, a.key, "route.json")
        if os.path.exists(rp):
            rec = json.load(open(rp))
            rec.update(error=f"{type(x).__name__}: {x}"[:3000], traceback=traceback.format_exc()[-5000:])
            json.dump(rec, open(rp, "w"), indent=1, default=str)
        raise


if __name__ == "__main__":
    main()

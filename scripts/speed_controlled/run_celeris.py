# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""C5: the Celeris chain of docs/benchmark-bgal-movies.md (job defaults except the inputs named there), in the RELION
tutorial's order of the late steps (Refine3D -> CtfRefine -> Refine3D -> Polish -> Refine3D -> Sharpen), timed per
step. One new project per run.

    python run_celeris.py PROJECT MOVIE_DIR --gpus 0 [--no-evict]
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c5mon  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("movies")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--no-evict", action="store_true")
    a = ap.parse_args()
    import celeris as cel
    gpus = [int(x) for x in a.gpus.split(",")]
    logf = a.project.rstrip("/") + "_c5_times.json"
    R = dict(steps={}, machine=c5mon.machine(), gpus=gpus, commit=os.popen(
        f"git -C {os.path.dirname(cel.__file__)}/.. rev-parse --short HEAD").read().strip())
    files = sorted(glob.glob(f"{a.movies}/*.tiff")) + [f"{a.movies}/gain.mrc"]
    R["movies_cached_fraction_before"] = c5mon.cached_fraction(files)
    if not a.no_evict:
        R["movies_cached_fraction_after_evict"] = c5mon.evict(files)
    print("[c5] page cache of the movies:", R, flush=True)
    R["t_start"] = time.time()
    prj = cel.open(a.project, create=True)
    smp = c5mon.Sampler(gpus)
    g = a.gpus

    def step(name, fn, gpu=True, **kw):
        t0 = time.time()
        smp.start(pid=os.getpid())
        r = fn(**kw, gpus=g, log=False) if gpu else fn(**kw, log=False)
        mon = smp.stop()
        sm = r.summary or {}
        R["steps"][name] = dict(job=r.name, type=r.type, wall_s=round(time.time() - t0, 1),
                                seconds=sm.get("seconds"), key=r.key if hasattr(r, "key") else None,
                                settings=r.settings, t0=t0, **mon)
        c5mon.dump(logf, R)
        print(f"[c5] {name}: {R['steps'][name]['wall_s']} s (job {sm.get('seconds')} s) {R['steps'][name]['key']} "
              f"load {mon['load_mean']} gpu {mon['gpu_mem_peak_gb']} foreign {mon['foreign_gpu_procs']}", flush=True)
        return r

    imp = step("ImportMovies", prj.import_movies, gpu=False, movies=a.movies + "/*.tiff", label="Movies")
    mc = step("MotionCtf", prj.motion_ctf, movies=imp, preset="Match RELION (TIFF, flip y)",
              gain=a.movies + "/gain.mrc", apix=0.885, kv=200.0, cs_mm=1.4, amp_contrast=0.1, dose_total=30.648,
              label="0.885apx")
    pk = step("Pick", prj.pick, micrographs=mc, diameter_a=150.0, threshold=0.15, label="blob150_th0.15")
    ex1 = step("Extract binned", prj.extract, picks=pk, particle_a=180.0, raw_box=384, box_px=96, label="340A_3.54apx")
    c2 = step("Class2D K50", prj.class2d, particles=ex1, n_classes=50, label="K50")
    sel = step("Select auto", prj.select, gpu=False, source=c2, mode="auto", label="auto")
    im = step("InitialModel D2", prj.initial_model, class2d=sel, sym="D2", label="D2")
    ex2 = step("Extract re-centred", prj.extract, picks=pk, recenter=im, particle_a=180.0, raw_box=360, box_px=256,
               label="319A_1.24apx_rc")
    r1 = step("Refine3D 1", prj.refine3d, particles=ex2, poses=im, reference=im, sym="D2", mask="auto", label="D2_r1")
    ct = step("CtfRefine", prj.ctf_refine, refine=r1, label="on_r1")
    r2 = step("Refine3D 2", prj.refine3d, particles=ct, poses=r1, reference=r1, sym="D2", mask="auto",
              label="D2_r2_ctf")
    po = step("Polish", prj.polish, refine=r2, label="on_r2")
    r3 = step("Refine3D 3", prj.refine3d, particles=po, poses=r2, reference=r2, sym="D2", mask="auto",
              label="D2_r3_polished")
    step("Sharpen", prj.sharpen, refine=r3, label="on_r3")
    R["t_end"] = time.time()
    c5mon.dump(logf, R)
    print("[c5] done", round(R["t_end"] - R["t_start"], 1), "s", flush=True)


if __name__ == "__main__":
    main()

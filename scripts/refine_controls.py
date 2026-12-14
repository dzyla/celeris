# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D FSC-inflation controls and local regularisation against other programs
(records/benchmarks/refine-controls.md: the protocol, fixed before any run; amendment 7: prefix,
noisestar, extrelion, mask / truth files, rusage reservation).

    python scripts/refine_controls.py stacks CONFIG CASE --mode phase|noise [--gpu]   # replaced copies of the stacks
    python scripts/refine_controls.py copy CONFIG CASE --mode phase|noise             # project copy on those stacks
    python scripts/refine_controls.py startmap CONFIG CASE                            # the start map file (+ ImportMap)
    python scripts/refine_controls.py refine CONFIG CASE --arm on --cond orig [--seed 0] [--start poses|map]
    python scripts/refine_controls.py measure CONFIG CASE --labels L ... [--relion-env F]   # part A measurements
    python scripts/refine_controls.py score CONFIG CASE --labels L ...                 # C6 scorer, Celeris jobs
    python scripts/refine_controls.py export CONFIG CASE                               # .star for other programs
    python scripts/refine_controls.py relion CONFIG CASE --arm blush|ss --seed S [--queue Q] [--hosts H] [--submit]   # an LSF job
    python scripts/refine_controls.py scoreext CONFIG CASE --program P --seed S --h1 F --h2 F
    python scripts/refine_controls.py cs CSCONFIG PLAN.json                            # cryoSPARC NU (workstation)
    python scripts/refine_controls.py collect CONFIG --out RECORD.json                 # analysis + public record

CONFIG.json (machine-specific, not in the repository):

    {"work": "/path/work", "relion_env": "/path/relion-5.0.sh",
     "cases": [{"name": "H1", "kind": "lr", "project": "/path/p", "extract": 13, "im": 12, "mask_job": "14",
                "sym": "C4", "cut": 3.9, "d": 3.10, "bands": ["3.6,2.8", "6,3.6"], "model": "/path/fit.cif",
                "flip": true, "diameter": 182, "stacks": "data" | "list"},
               {"name": "E1-sir", "kind": "e1", "prep": "/path/prep/sir", "sym": "C1", "cut": 3.5, "d": 2.78,
                "diameter": 170}]}

Arms (part A and B): on = Refine3D defaults; off = local_reg False, membrane off; rd = defaults + ref_denmod (pure
noise: ref_denmod_from_a 30). Conditions: orig (the stacks as they are), phase (phases past the case's cutoff from
white noise, amplitudes kept), noise (each image white noise with its own radially averaged power). Labels:
rc_<arm>[map]_<cond>_s<seed> (orig runs of part B: rc_<arm>_s<seed> / rc_<arm>map_s<seed>).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

ARMS = {"on": {}, "off": {"local_reg": False, "membrane": "off"}, "rd": {"ref_denmod": True}}
NOISE_EXTRA = {"rd": {"ref_denmod_from_a": 30.0}}           # pure noise: the modification runs from iteration 1
SEED_BASE = {"phase": 1000, "noise": 2000}
JITTER = (1.0, 0.5)
POSE_COLS = ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginX",
             "rlnOriginY", "rlnRandomSubset", "rlnClassNumber", "rlnLogLikeliContribution",
             "rlnMaxValueProbDistribution", "rlnNrOfSignificantSamples", "rlnNormCorrection", "rlnHelicalTubeID")


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


PFX = "rc"          # label prefix of this config's Celeris runs (config "prefix"; "rc" = the record's first runs)
SFX = ""            # suffix of its result files (measure / scores / ... ; "" for prefix rc)


def wf(case, name):
    """A result file of the case under this config's prefix: name.jsonl -> name_<prefix>.jsonl (prefix rc: as is)."""
    b, e = os.path.splitext(name)
    return os.path.join(case["_work"], f"{b}{SFX}{e}")


def load(path, name=None):
    global PFX, SFX
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    PFX = cfg.get("prefix", "rc")
    SFX = "" if PFX == "rc" else f"_{PFX}"
    for c in cfg["cases"]:
        c["_work"] = os.path.join(cfg["work"], c["name"])
        os.makedirs(c["_work"], exist_ok=True)
    if name is None:
        return cfg
    return cfg, next(c for c in cfg["cases"] if c["name"] == name)


def label(arm, cond, seed, start="poses"):
    a = arm + ("map" if start == "map" else "")
    return f"{PFX}_{a}_s{seed}" if cond == "orig" else f"{PFX}_{a}_{cond}_s{seed}"


def project_of(case, cond):
    if case["kind"] == "e1":
        return os.path.join(case["_work"], f"prj_{cond}")
    return case["project"] if cond == "orig" else os.path.join(case["_work"], f"prj_{cond}")


def append(path, row):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=float) + "\n")


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------- stacks
def source_stacks(case):
    """[(source path, path relative to the copy's root)] of the case's particle stacks."""
    if case["kind"] == "e1":
        return [(f, os.path.basename(f)) for f in sorted(glob.glob(os.path.join(case["prep"], "stacks", "*.mrcs")))]
    root = case["project"]
    ej = glob.glob(os.path.join(root, "jobs", f"{int(case['extract']):03d}_*"))[0]
    if case["stacks"] == "list":
        with open(os.path.join(ej, "stacks.json"), encoding="utf-8") as fh:
            st = json.load(fh)["stacks"]
        pre = os.path.commonpath(st)
        return [(f, os.path.relpath(f, pre)) for f in st]
    d = os.path.join(root, "data", f"{int(case['extract']):03d}", "Particles")
    return [(f, os.path.basename(f)) for f in sorted(glob.glob(os.path.join(d, "*.mrcs")))]


def replace_images(x, apix, mode, beyond, gen):
    """x (B, ny, nx) float32 tensor -> the images with phases past `beyond` A replaced by white noise's (mode phase,
    amplitudes kept) or every frequency but k = 0 replaced by white noise scaled to the image's own mean power per
    integer shell (mode noise)."""
    import torch
    b, ny, nx = x.shape
    dev = x.device
    ky = torch.fft.fftfreq(ny, d=apix, device=dev)
    kx = torch.fft.rfftfreq(nx, d=apix, device=dev)
    kr2 = ky[:, None] ** 2 + kx[None, :] ** 2
    F = torch.fft.rfft2(x)
    P = torch.fft.rfft2(torch.randn((b, ny, nx), generator=gen, device=dev))
    if mode == "phase":
        sel = kr2 > (1.0 / beyond) ** 2
        F = torch.where(sel, F.abs() * P / P.abs().clamp_min(1e-20), F)
    else:
        sel = kr2 > 0
        shell = torch.round(torch.sqrt(kr2) * nx * apix).long()
        ns = int(shell.max()) + 1
        idx = shell.reshape(1, -1).expand(b, -1)
        pf = torch.zeros(b, ns, device=dev).scatter_add_(1, idx, (F.abs() ** 2).reshape(b, -1))
        pp = torch.zeros(b, ns, device=dev).scatter_add_(1, idx, (P.abs() ** 2).reshape(b, -1))
        ratio = torch.sqrt(pf / pp.clamp_min(1e-30))
        F = torch.where(sel, P * ratio[:, shell], F)
    return torch.fft.irfft2(F, s=(ny, nx))


def cmd_stacks(a):
    import mrcfile
    import numpy as np
    import torch
    _, case = load(a.config, a.case)
    beyond = float(case["cut"]) if a.mode == "phase" else 1e4
    out = os.path.join(case["_work"], f"stacks_{a.mode}")
    os.makedirs(out, exist_ok=True)
    src = source_stacks(case)
    dev = torch.device("cuda") if a.gpu and torch.cuda.is_available() else torch.device("cpu")
    mapping, t0, n_img = {}, time.time(), 0
    for i, (f, rel) in enumerate(src):
        dst = os.path.join(out, rel)
        mapping[f] = dst
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with mrcfile.mmap(f, permissive=True, mode="r") as m:
            data = np.asarray(m.data)
            vs = m.voxel_size.copy()
            apix = float(case.get("apix") or vs.x)     # the case's pixel size: some stacks' headers say 0
            if not apix > 0:
                raise SystemExit(f"{f}: no pixel size (header {vs.x}); set apix in the case")
            dtype = data.dtype
            shape = data.shape
            x = data.reshape((-1,) + data.shape[-2:])
            gen = torch.Generator(device=dev)
            gen.manual_seed(SEED_BASE[a.mode] * 100003 + i)
            y = np.empty(x.shape, dtype=dtype)
            for s in range(0, len(x), a.batch):
                t = torch.as_tensor(np.asarray(x[s:s + a.batch], np.float32), device=dev)
                y[s:s + a.batch] = replace_images(t, apix, a.mode, beyond, gen).cpu().numpy().astype(dtype)
        with mrcfile.new(dst + ".tmp", overwrite=True) as m:
            m.set_data(y.reshape(shape))
            m.voxel_size = vs
        os.replace(dst + ".tmp", dst)
        n_img += len(x)
        if i % 50 == 0:
            log(f"{i + 1}/{len(src)} stacks, {n_img} images, {time.time() - t0:.0f} s")
    with open(os.path.join(out, "mapping.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(mode=a.mode, beyond_a=beyond, seed_base=SEED_BASE[a.mode], stacks=mapping), fh)
    log(f"stacks {a.mode} past {beyond:g} A: {len(src)} files ({n_img} images written now) in {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------------------- copy
def cmd_copy(a):
    """A project copy whose Extract job reads the replaced stacks: catalog and the input jobs copied, every other job
    and data folder linked (read-only use), the Extract's stacks (data/NNN/Particles or stacks.json) replaced."""
    _, case = load(a.config, a.case)
    src = case["project"]
    dst = project_of(case, a.mode)
    if os.path.exists(os.path.join(dst, "project.db")):
        log("copy exists", dst)
        return
    with open(os.path.join(case["_work"], f"stacks_{a.mode}", "mapping.json"), encoding="utf-8") as fh:
        mapping = json.load(fh)["stacks"]
    os.makedirs(os.path.join(dst, "jobs"))
    os.makedirs(os.path.join(dst, "data"))
    shutil.copy2(os.path.join(src, "project.json"), dst)
    s = sqlite3.connect(os.path.join(src, "project.db"))
    d = sqlite3.connect(os.path.join(dst, "project.db"))
    s.backup(d)
    d.execute("PRAGMA journal_mode=DELETE")
    d.close()
    s.close()
    ex = int(case["extract"])
    keep = {ex, int(case["im"])}
    for jd in sorted(glob.glob(os.path.join(src, "jobs", "*"))):
        name = os.path.basename(jd)
        try:
            jid = int(name[:3])
        except ValueError:
            continue
        if jid in keep:
            shutil.copytree(jd, os.path.join(dst, "jobs", name), symlinks=True)
        else:
            os.symlink(jd, os.path.join(dst, "jobs", name))
    for dd in sorted(glob.glob(os.path.join(src, "data", "*"))):
        name = os.path.basename(dd)
        if name == f"{ex:03d}" and case["stacks"] == "data":
            os.makedirs(os.path.join(dst, "data", name))
            for e in os.listdir(dd):
                if e == "Particles":
                    os.symlink(os.path.join(case["_work"], f"stacks_{a.mode}"), os.path.join(dst, "data", name, e))
                else:
                    os.symlink(os.path.join(dd, e), os.path.join(dst, "data", name, e))
        else:
            os.symlink(dd, os.path.join(dst, "data", name))
    if case["stacks"] == "list":
        ej = glob.glob(os.path.join(dst, "jobs", f"{ex:03d}_*"))[0]
        p = os.path.join(ej, "stacks.json")
        with open(p, encoding="utf-8") as fh:
            st = json.load(fh)
        st["stacks"] = [mapping[f] for f in st["stacks"]]
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    log("copy made", dst)


# --------------------------------------------------------------------------------------------------------- startmap
def cmd_startmap(a):
    """The start map of the map-alone arms: the InitialModel job's map resampled to the particles' box and pixel size
    (H cases; E1: the prep's start.mrc as it is), and an ImportMap job of it in the project (label rc_start)."""
    import numpy as np
    import celeris as cel
    from celeris import voltools
    from celeris.maputil import write_mrc
    import soft_insert_eval as sie
    _, case = load(a.config, a.case)
    out = os.path.join(case["_work"], "start.mrc")
    prj = cel.open(case["project"])
    if getattr(a, "cond", "orig") != "orig":      # the same file imported into a condition's copy (amendment 7)
        if not os.path.exists(out):
            raise SystemExit("start map of the original project first")
        prj = cel.open(project_of(case, a.cond))
    if not os.path.exists(out):
        im = prj.job(int(case["im"]))
        vol, apix_in = im.map()
        on = sie.job_by_label(prj, "rc_on_s0") or sie.job_by_label(prj, "lrr_on_s0")
        box, apix = int(on.summary["box"]), float(on.summary["apix"])
        v, ap = voltools.resample(np.asarray(vol, np.float32), float(apix_in), apix, box)
        write_mrc(out, np.asarray(v.cpu().numpy(), np.float32), apix)
        log(f"start map: InitialModel {im.name} {np.asarray(vol).shape[0]} px at {float(apix_in):.4f} -> {box} px at "
            f"{ap:.4f} A/px")
    if sie.job_by_label(prj, "rc_start") is None:
        j = prj.run("ImportMap", path=out, sym=case["sym"], label="rc_start", log=False)
        log("ImportMap", j.name, j.status)


# ----------------------------------------------------------------------------------------------------------- refine
def e1_project(case, cond):
    """The E1 case's project for a condition: ImportParticles of the prep's star (stack paths of the condition) and
    ImportMap of the prep's start map, made once."""
    import celeris as cel
    import soft_insert_eval as sie
    from celeris.star import read_star, write_star
    root = project_of(case, cond)
    prj = cel.open(root, create=True)
    p, m = sie.job_by_label(prj, "rc_particles"), sie.job_by_label(prj, "rc_start")
    if p is None:
        star = os.path.join(case["prep"], "particles.star")
        if cond != "orig":
            b = read_star(star)
            key = next(k for k in b if "rlnImageName" in b[k].columns)
            new = os.path.join(case["_work"], f"stacks_{cond}")

            def repl(v):
                i, f = v.split("@", 1)
                f = f if os.path.isabs(f) else os.path.join(case["prep"], f)
                return f"{i}@{os.path.join(new, os.path.basename(f))}"
            b[key]["rlnImageName"] = b[key]["rlnImageName"].map(repl)
            star = os.path.join(case["_work"], f"particles_{cond}.star")
            write_star(star, b)
        extra = {}
        if cond != "orig" and case.get("invert"):   # given (a host without the orig project: its decision)
            extra["invert"] = case["invert"]
        elif cond != "orig":            # the contrast the original import decided (auto cannot decide on noise)
            oj = sie.job_by_label(cel.open(project_of(case, "orig")), "rc_particles")
            if oj is None:
                raise SystemExit("the orig project's import first (its contrast decision is used)")
            extra["invert"] = "yes" if (oj.summary or {}).get("inverted") else "no"
        p = prj.run("ImportParticles", path=star, particle_a=float(case["diameter"]), label="rc_particles", log=False,
                    **extra)
    if m is None:
        m = prj.run("ImportMap", path=os.path.join(case["prep"], "start.mrc"), sym=case["sym"], label="rc_start",
                    log=False)
    return root, p, m


def cmd_refine(a):
    import celeris as cel
    import soft_insert_eval as sie
    from celeris import gpu
    cfg, case = load(a.config, a.case)
    lab = label(a.arm, a.cond, a.seed, a.start)
    if a.tag:                           # a conditional arm of the protocol (its own label)
        lab = lab.replace(f"_s{int(a.seed)}", f"_{a.tag}_s{int(a.seed)}")
    st = dict(ARMS[a.arm])
    if a.cond == "noise":
        st.update(NOISE_EXTRA.get(a.arm, {}))
    st.update(json.loads(a.extra) if a.extra else {})
    ns = SimpleNamespace(label=lab, sym=case["sym"], common="", frozen="", poses="", reference="", jitter="",
                         work=os.path.join(case["_work"], "state"), out=wf(case, "sie_refine.jsonl"))
    if case["kind"] == "e1":
        root, p, m = e1_project(case, a.cond)
        st["split_seed"] = int(a.seed)
        ns.project, ns.particles, ns.reference = root, str(p.id), str(m.id)
    elif a.start == "map":
        root = project_of(case, a.cond)
        m = sie.job_by_label(cel.open(root), "rc_start")
        if m is None:
            raise SystemExit("no rc_start job: run startmap first")
        st["split_seed"] = int(a.seed)
        ns.project, ns.particles, ns.reference = root, str(case["extract"]), str(m.id)
    else:
        root = project_of(case, a.cond)
        ns.project, ns.particles, ns.poses, ns.reference = root, str(case["extract"]), str(case["im"]), str(case["im"])
        ns.jitter = f"{JITTER[0]},{JITTER[1]},{int(a.seed)}"
    ns.set = ",".join(f"{k}={v}" for k, v in st.items())
    os.makedirs(ns.work, exist_ok=True)
    t0 = time.time()
    err = None
    try:
        sie.cmd_refine(ns)
    except BaseException as e:          # noqa: BLE001  (recorded; the row says what failed)
        err = f"{type(e).__name__}: {str(e)[:500]}"
        log("FAILED", lab, err)
    prj = cel.open(root)
    j = sie.job_by_label(prj, lab)
    s = (j.summary if j is not None else {}) or {}
    row = dict(case=case["name"], label=lab, arm=a.arm, cond=a.cond, seed=int(a.seed), start=a.start,
               settings=st, ok=j is not None and err is None, error=err, job=None if j is None else int(j.id),
               name=None if j is None else j.name, resolution_a=s.get("resolution_a"),
               resolution_interp_a=s.get("resolution_interp_a"), res_start_a=s.get("res_start_a"),
               seconds=s.get("seconds"), wall_s=round(time.time() - t0, 1), particles_used=s.get("particles_used"),
               membrane=(s.get("membrane") or {}).get("detected") if isinstance(s.get("membrane"), dict) else None,
               validation={k: (s.get("validation") or {}).get(k) for k in ("status", "shared_reference_a", "start")},
               iterations=len(s.get("history") or []), host=os.uname().nodename,
               gpu=gpu.device_name(gpu.default()) if hasattr(gpu, "device_name") else None,
               commit=cfg.get("commit"))
    append(wf(case, "runs.jsonl"), row)
    log("[rc]", json.dumps({k: row[k] for k in ("label", "ok", "job", "resolution_a", "seconds")}))
    if err:
        sys.exit(1)


# ---------------------------------------------------------------------------------------------------------- measure
def null_sigma(null, w=5, scatter=False):
    """RMS of the null curve over shells k - w .. k + w (shells 1 ..); scatter: about its running mean there
    (amendment 2, descriptive: the curve's spread without the offset that unequal half powers give it)."""
    import numpy as np
    z = np.asarray(null, float)
    out = np.full(len(z), np.nan)
    for k in range(1, len(z)):
        v = z[max(1, k - w):k + w + 1]
        v = v[np.isfinite(v)]
        if scatter and len(v):
            v = v - v.mean()
        out[k] = float(np.sqrt(np.mean(v ** 2))) if len(v) else np.nan
    return out


def relion_postprocess(h1, h2, mask, apix, out_dir, env):
    from celeris.star import read_star
    os.makedirs(out_dir, exist_ok=True)
    cmd = (f"source {env} && relion_postprocess --mask {mask} --i {h1} --i2 {h2} --o {out_dir}/postprocess "
           f"--angpix {apix} --auto_bfac --autob_lowres 10")
    p = subprocess.run(cmd, shell=True, executable="/bin/bash", capture_output=True, text=True)
    if p.returncode:
        return dict(error=(p.stdout + p.stderr)[-500:])
    b = read_star(os.path.join(out_dir, "postprocess.star"))
    g = b["general"]
    val = lambda k: float(g[k].iloc[0]) if hasattr(g[k], "iloc") else float(g[k])          # noqa: E731
    f = b["fsc"]
    rand_from = None
    for ln in p.stdout.splitlines():
        if "randomiz" in ln.lower():
            rand_from = ln.strip()
    return dict(res_a=round(val("rlnFinalResolution"), 3), randomise_line=rand_from,
                corrected=[round(float(x), 4) for x in f["rlnFourierShellCorrelationCorrected"]],
                randomised=[round(float(x), 4) for x in f["rlnCorrectedFourierShellCorrelationPhaseRandomizedMaskedMaps"]]
                if "rlnCorrectedFourierShellCorrelationPhaseRandomizedMaskedMaps" in f else None)


def shell_power(v):
    """Mean power per integer Fourier shell of a cubic map (tensor)."""
    import torch
    from celeris.maputil import kgrid3
    F = torch.fft.rfftn(v)
    n = v.shape[0]
    k = torch.round(kgrid3(n, v.device)).long()
    ns = n // 2 + 1
    sel = k < ns
    p = torch.zeros(ns, device=v.device).scatter_add_(0, k[sel], (F.abs() ** 2)[sel].float())
    c = torch.zeros(ns, device=v.device).scatter_add_(0, k[sel], torch.ones_like(k[sel], dtype=torch.float32))
    return (p / c.clamp_min(1)).cpu().numpy()


def truth_map(case, n, apix):
    """(amendment 1) The high-resolution structure a pure-noise run is compared with: H cases the C6 reference
    refinement's half-map average, E1 cases the deposited EMDB map; on the run's grid (None if missing)."""
    import gzip
    import numpy as np
    import celeris as cel
    from celeris import voltools
    from celeris.maputil import read_mrc
    if case["kind"] == "e1":
        f = case.get("truth")
        if not f or not os.path.exists(f):
            return None
        if f.endswith(".gz"):
            g = os.path.join(case["_work"], os.path.basename(f)[:-3])
            if not os.path.exists(g):
                with gzip.open(f, "rb") as fi, open(g + ".tmp", "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                os.replace(g + ".tmp", g)
            f = g
        v, ap = read_mrc(f)
    elif case.get("truth_file"):        # (amendment 7) the same map as a file: no project opened while others write
        v, ap = read_mrc(case["truth_file"])
    else:
        h1, h2, ap = cel.open(case["project"]).job(int(case["mask_job"])).half_maps()
        v = 0.5 * (np.asarray(h1, np.float32) + np.asarray(h2, np.float32))
    v = np.asarray(v, np.float32)
    if v.shape[0] != n or abs(float(ap) - apix) > 1e-3 * apix:
        v = voltools.resample(v, float(ap), apix, n)[0].cpu().numpy()
    return v


def fixed_mask(case):
    """The part-A mask of a case: the C6 common mask (H) or the unrandomised `on` run's mask (E1)."""
    import numpy as np
    import celeris as cel
    import soft_insert_eval as sie
    if case.get("mask_file"):           # the same mask as a file (a host without the orig project)
        from celeris.maputil import read_mrc
        return np.asarray(read_mrc(case["mask_file"])[0], np.float32)
    if case["kind"] == "e1":
        prj = cel.open(project_of(case, "orig"))
        j = sie.job_by_label(prj, label("on", "orig", 1))
    else:
        j = sie.job_by_label(cel.open(case["project"]), str(case["mask_job"]))
    m, _ = j.mask()
    return np.asarray(m, np.float32)


def cmd_measure(a):
    import numpy as np
    import torch
    import celeris as cel
    import soft_insert_eval as sie
    from celeris import abinitio as ab, gpu, voltools
    from celeris.maputil import read_mrc, write_mrc
    cfg, case = load(a.config, a.case)
    out = wf(case, "measure.jsonl")
    done = {r["label"] for r in rows(out)}
    mk = fixed_mask(case)
    mfile = os.path.join(case["_work"], "fixed_mask.mrc")
    dev = gpu.default()
    for lab in a.labels:
        if lab in done and not a.again:
            continue
        cond = "noise" if "_noise_" in lab else "phase" if "_phase_" in lab else "orig"
        prj = cel.open(project_of(case, cond))
        j = sie.job_by_label(prj, lab)
        if j is None:
            log("no finished job", lab)
            continue
        h1, h2, apix = j.half_maps()
        h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
        n = h1.shape[0]
        if not os.path.exists(mfile):
            write_mrc(mfile, mk, apix)
        s = j.summary or {}
        t1, t2, tm = (torch.as_tensor(x, device=dev) for x in (h1, h2, mk))
        nl, inf = [], []
        cm = ab.corrected_masked_fscs(t1, t2, [tm], nulls=nl, infos=inf)[0].cpu().numpy()
        plain = ab.fsc_maps(t1 * tm, t2 * tm).cpu().numpy()
        unm = ab.fsc_maps(t1, t2).cpu().numpy()
        nul = nl[0]["fsc"].cpu().numpy() if torch.is_tensor(nl[0]["fsc"]) else np.asarray(nl[0]["fsc"])
        try:
            cv = j.fsc().curves
            own = [None if not np.isfinite(x) else round(float(x), 4) for x in cv["corrected"].to_numpy(float)]
        except Exception as e:          # noqa: BLE001
            own = f"unavailable: {type(e).__name__}"
        row = dict(label=lab, cond=cond, job=int(j.id), box=n, apix=round(float(apix), 5),
                   resolution_a=s.get("resolution_a"), resolution_interp_a=s.get("resolution_interp_a"),
                   res_start_a=s.get("res_start_a"), validation=s.get("validation", {}).get("status")
                   if isinstance(s.get("validation"), dict) else None,
                   shared_reference_a=(s.get("validation") or {}).get("shared_reference_a"),
                   k_r=int(nl[0].get("k_r")) if nl[0].get("k_r") is not None else None,
                   info={k: v for k, v in (inf[0] if inf else {}).items() if isinstance(v, (int, float, str, bool))},
                   fixed_corrected=[round(float(x), 4) for x in cm], fixed_plain=[round(float(x), 4) for x in plain],
                   unmasked=[round(float(x), 4) for x in unm], null=[round(float(x), 4) for x in nul], own=own)
        if cond == "noise":
            sf = os.path.join(case["prep"], "start.mrc") if case["kind"] == "e1" else os.path.join(case["_work"],
                                                                                                    "start.mrc")
            sv, sap = read_mrc(sf)
            sv = np.asarray(sv, np.float32)
            if sv.shape[0] != n:
                sv = voltools.resample(sv, float(sap), float(apix), n)[0].cpu().numpy()
            av = torch.as_tensor(0.5 * (h1 + h2), device=dev)
            st_t = torch.as_tensor(sv, device=dev)
            sp = shell_power(st_t)
            f = ab.fsc_maps(av * tm, st_t * tm).cpu().numpy()
            # (amendment 1) shells where the start map holds no power: the FSC there is 0 / 0, not a measurement
            row["start_fsc"] = [None if sp[k] < 1e-8 * sp[1:].max() else round(float(f[k]), 4) for k in range(len(f))]
            row["start_file"] = os.path.basename(sf)
            tv = truth_map(case, n, float(apix))
            if tv is not None:
                tt = torch.as_tensor(tv, device=dev)
                row["truth_fsc"] = [round(float(x), 4) for x in ab.fsc_maps(av * tm, tt * tm).cpu().numpy()]
                # (amendment 4, descriptive) the same corrected for the correlation the shared mask makes by itself:
                # phases of both maps randomised from the start's shell (Chen et al. 2013), as corrected_masked_fsc
                ks = shell_of(n * float(apix), float(s.get("res_start_a") or 30.0))
                row["truth_fsc_corrected"] = [round(float(x), 4) for x in ab.corrected_masked_fsc(
                    av, tt, tm, k_r=ks, bridge=False, note=False).cpu().numpy()]
        if a.relion_env or cfg.get("relion_env"):
            hd = os.path.join(case["_work"], "pp", lab)
            os.makedirs(hd, exist_ok=True)
            f1, f2 = os.path.join(hd, "h1.mrc"), os.path.join(hd, "h2.mrc")
            write_mrc(f1, h1, apix)
            write_mrc(f2, h2, apix)
            row["relion_postprocess"] = relion_postprocess(f1, f2, mfile, round(float(apix), 5), hd,
                                                           a.relion_env or cfg["relion_env"])
            for f in (f1, f2):
                os.remove(f)
        append(out, row)
        log("[measure]", lab, row.get("resolution_a"), (row.get("relion_postprocess") or {}).get("res_a"))
        del t1, t2, tm
        gpu.empty_cache()


def cmd_measureext(a):
    """Part A's measurements for half maps of another program (amendment 5): the fixed mask, corrected / plain /
    unmasked FSC and the null, relion_postprocess, the FSC with the start map and the structure."""
    import numpy as np
    import torch
    from celeris import abinitio as ab, gpu, voltools
    from celeris.maputil import read_mrc, write_mrc
    cfg, case = load(a.config, a.case)
    out = wf(case, "measure_ext.jsonl")
    if any(r["label"] == a.label for r in rows(out)):
        log("measured already", a.label)
        return
    mk = fixed_mask(case)
    h1, ap = read_mrc(a.h1)
    h2, _ = read_mrc(a.h2)
    h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
    n = h1.shape[0]
    apix = float(a.apix or ap)
    dev = gpu.default()
    t1, t2, tm = (torch.as_tensor(x, device=dev) for x in (h1, h2, mk))
    nl = []
    cm = ab.corrected_masked_fscs(t1, t2, [tm], nulls=nl)[0].cpu().numpy()
    row = dict(label=a.label, cond="noise", program=a.program, seed=int(a.seed), box=n, apix=round(apix, 5),
               resolution_a=a.resolution or None, res_start_a=float(a.res_start), validation="none",
               fixed_corrected=[round(float(x), 4) for x in cm],
               fixed_plain=[round(float(x), 4) for x in ab.fsc_maps(t1 * tm, t2 * tm).cpu().numpy()],
               unmasked=[round(float(x), 4) for x in ab.fsc_maps(t1, t2).cpu().numpy()],
               null=[round(float(x), 4) for x in (nl[0]["fsc"].cpu().numpy() if torch.is_tensor(nl[0]["fsc"]) else nl[0]["fsc"])])
    row["celeris_corrected_143_a"] = crossing(row["fixed_corrected"], n * apix)
    av = torch.as_tensor(0.5 * (h1 + h2), device=dev)
    sf = os.path.join(case["prep"], "start.mrc") if case["kind"] == "e1" else os.path.join(case["_work"], "start.mrc")
    sv, sap = read_mrc(sf)
    sv = np.asarray(sv, np.float32)
    if sv.shape[0] != n:
        sv = voltools.resample(sv, float(sap), apix, n)[0].cpu().numpy()
    st_t = torch.as_tensor(sv, device=dev)
    sp = shell_power(st_t)
    f = ab.fsc_maps(av * tm, st_t * tm).cpu().numpy()
    row["start_fsc"] = [None if sp[k] < 1e-8 * sp[1:].max() else round(float(f[k]), 4) for k in range(len(f))]
    tv = truth_map(case, n, apix)
    if tv is not None:
        tt = torch.as_tensor(tv, device=dev)
        row["truth_fsc"] = [round(float(x), 4) for x in ab.fsc_maps(av * tm, tt * tm).cpu().numpy()]
        ks = shell_of(n * apix, float(a.res_start))
        row["truth_fsc_corrected"] = [round(float(x), 4) for x in ab.corrected_masked_fsc(
            av, tt, tm, k_r=ks, bridge=False, note=False).cpu().numpy()]
    if cfg.get("relion_env"):
        hd = os.path.join(case["_work"], "pp", a.label)
        mfile = os.path.join(case["_work"], "fixed_mask.mrc")
        if not os.path.exists(mfile):
            write_mrc(mfile, mk, apix)
        row["relion_postprocess"] = relion_postprocess(a.h1, a.h2, mfile, round(apix, 5), hd, cfg["relion_env"])
    row["criteria"] = criteria_noise(row)
    append(out, row)
    log("[measureext]", a.label, row["resolution_a"], row["celeris_corrected_143_a"],
        (row.get("relion_postprocess") or {}).get("res_a"), row["criteria"]["passed"])


# ------------------------------------------------------------------------------------------------------------ score
def cmd_score(a):
    import soft_insert_eval as sie
    _, case = load(a.config, a.case)
    sie.cmd_score(SimpleNamespace(project=case["project"], jobs=a.labels, model=case["model"], flip=bool(case["flip"]),
                                  mask_job=str(case["mask_job"]), bands=case["bands"],
                                  out=wf(case, "scores.jsonl")))


def score_maps(case, h1, h2, apix, tag, out_rows, refit=True):
    """The C6 scorer's numbers (soft_insert_eval.cmd_score's body) for two half maps already in the reference frame,
    plus (refit) the same with the fixed placement refined as one rigid body against this map."""
    import numpy as np
    import torch
    import celeris as cel
    import soft_insert_eval as sie
    from celeris import gpu, modelfit, modelval
    from celeris.abinitio import corrected_masked_fsc, fsc_maps
    from celeris.voltools import flip_hand
    model = modelval.read_model(case["model"])
    bands = [tuple(float(x) for x in b.split(",")) for b in case["bands"]]
    mb = sie.job_by_label(cel.open(case["project"]), str(case["mask_job"]))
    m0 = np.asarray(mb.mask()[0], np.float32)
    mk = m0 if m0.shape == h1.shape else None
    if case["flip"]:
        h1, h2 = np.asarray(flip_hand(h1)), np.asarray(flip_hand(h2))
        mk = None if mk is None else np.asarray(flip_hand(mk))
    n = h1.shape[0]
    box_a = n * apix
    avg = 0.5 * (h1 + h2)
    dev = gpu.default()
    r = modelval.validate(avg, model, apix, h1, h2, q=False, log=lambda *x: None)
    c = r["curves"]["map_model_masked"]
    row = dict(tag=tag, apix=round(apix, 4), box=n, cc_mask=r["summary"].get("cc_model_mask"),
               mm_fsc05_a=sie.crossing_a(c, box_a, 0.5))
    for lo, hi in bands:
        row[f"mm_{lo:g}_{hi:g}"] = sie.band_mean(c, box_a, lo, hi)
    if mk is not None:
        mt = torch.as_tensor(mk, device=dev)
        av = torch.as_tensor(avg, device=dev)
        mm = modelval.model_map(model, n, apix, dev=dev)
        f = fsc_maps(av * mt, mm * mt).cpu().numpy()
        fh = corrected_masked_fsc(torch.as_tensor(h1, device=dev), torch.as_tensor(h2, device=dev), mt).cpu().numpy()
        row["cm_fsc05_a"] = sie.crossing_a(f, box_a, 0.5)
        row["half_cm_143_a"] = sie.crossing_a(fh, box_a, 0.143)
        for lo, hi in bands:
            row[f"cm_{lo:g}_{hi:g}"] = sie.band_mean(f, box_a, lo, hi)
    if refit:
        fit = modelfit.fit_model(model, avg, apix, resolution_a=float(case["d"]), search="local", check_hand=False,
                                 log=lambda *x: None)
        r2 = modelval.validate(avg, fit["model"], apix, h1, h2, q=False, log=lambda *x: None)
        c2 = r2["curves"]["map_model_masked"]
        for lo, hi in bands:
            row[f"refit_mm_{lo:g}_{hi:g}"] = sie.band_mean(c2, box_a, lo, hi)
        row["refit_mm_fsc05_a"] = sie.crossing_a(c2, box_a, 0.5)
    out_rows.append(row)
    gpu.empty_cache()
    return row


def align_to_reference(case, h1, h2, apix):
    """Half maps of another program put in the frame of the case's rc_on_s0 map (local search; global when the local
    NCC is below 0.6). Returns (h1, h2, record)."""
    import numpy as np
    import torch
    import celeris as cel
    import soft_insert_eval as sie
    from celeris import voltools
    ref = sie.job_by_label(cel.open(case["project"]), f"{PFX}_on_s0")
    r1, r2, rap = ref.half_maps()
    rav = 0.5 * (np.asarray(r1, np.float32) + np.asarray(r2, np.float32))
    av = 0.5 * (h1 + h2)
    if av.shape != rav.shape or abs(apix - rap) > 1e-3 * rap:
        h1 = voltools.resample(h1, apix, float(rap), rav.shape[0])[0].cpu().numpy()
        h2 = voltools.resample(h2, apix, float(rap), rav.shape[0])[0].cpu().numpy()
        av, apix = 0.5 * (h1 + h2), float(rap)
    al = voltools.align_maps(av, rav, apix, check_hand=False, local=True, max_angle_deg=10.0, log=lambda *x: None)
    how = "local"
    if al["score"] < 0.6:
        g = voltools.align_maps(av, rav, apix, check_hand=False, log=lambda *x: None)
        if g["score"] > al["score"]:
            al, how = g, "global"
    t = np.asarray(al["t_a"], float)
    rec = dict(how=how, score=al["score"], angle_deg=al["angle_deg"], shift_a=[round(float(x), 3) for x in t],
               applied=False)
    if al["angle_deg"] > 2.0 or float(np.linalg.norm(t)) > 1.0:
        tp = torch.as_tensor(t / apix, dtype=torch.float32)
        if al["angle_deg"] > 2.0:
            h1 = voltools.transform_map(h1, al["R"], tp).cpu().numpy()
            h2 = voltools.transform_map(h2, al["R"], tp).cpu().numpy()
        else:
            whole = np.round(t / apix)
            h1 = np.roll(h1, tuple(int(x) for x in whole[::-1]), axis=(0, 1, 2))
            h2 = np.roll(h2, tuple(int(x) for x in whole[::-1]), axis=(0, 1, 2))
        rec["applied"] = True
    return h1, h2, apix, rec


def cmd_scoreext(a):
    import numpy as np
    from celeris.maputil import read_mrc
    _, case = load(a.config, a.case)
    if any(r.get("program") == a.program and str(r.get("seed")) == str(a.seed)
           for r in rows(wf(case, "scores_ext.jsonl"))):
        log("scored already", a.program, a.seed)
        return
    h1, ap1 = read_mrc(a.h1)
    h2, _ = read_mrc(a.h2)
    h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
    h1, h2, apix, rec = align_to_reference(case, h1, h2, float(a.apix or ap1))
    out = []
    row = score_maps(case, h1, h2, apix, f"{a.program}_s{a.seed}", out)
    row.update(program=a.program, seed=int(a.seed), alignment=rec, resolution_own_a=a.resolution or None)
    append(wf(case, "scores_ext.jsonl"), row)
    log("[scoreext]", json.dumps(row, default=float))


def cmd_refit(a):
    """The secondary score (each map's own placement) of Celeris jobs, by label."""
    import numpy as np
    import celeris as cel
    import soft_insert_eval as sie
    _, case = load(a.config, a.case)
    for lab in a.labels:
        j = sie.job_by_label(cel.open(case["project"]), lab)
        if j is None:
            continue
        h1, h2, apix = j.half_maps()
        out = []
        row = score_maps(case, np.asarray(h1, np.float32), np.asarray(h2, np.float32), float(apix), lab, out)
        row.update(program="Celeris", label=lab, job=int(j.id))
        append(wf(case, "scores_refit.jsonl"), row)
        log("[refit]", json.dumps(row, default=float))


# ----------------------------------------------------------------------------------------------------------- export
def cmd_export(a):
    """particles.star for RELION / cryoSPARC: the rows of rc_on_s0 (Celeris's duplicate rule applied), poses, classes
    and halves removed; the start map and the solvent mask beside it."""
    import numpy as np
    import celeris as cel
    import soft_insert_eval as sie
    from celeris.maputil import write_mrc
    from celeris.star import read_star, write_star
    _, case = load(a.config, a.case)
    prj = cel.open(case["project"])
    j = sie.job_by_label(prj, a.source or "rc_on_s0")
    ext = os.path.join(case["_work"], "ext")
    os.makedirs(ext, exist_ok=True)
    path = j.export("relion")
    b = read_star(path)
    key = next(k for k in b if "rlnImageName" in b[k].columns)
    df = b[key]
    df = df[[c for c in df.columns if c not in POSE_COLS]].copy()
    root = case["project"]

    def absolute(v):
        i, f = v.split("@", 1) if "@" in v else ("", v)
        f = f if os.path.isabs(f) else os.path.join(root, f)
        return f"{i}@{f}" if i else f
    df["rlnImageName"] = df["rlnImageName"].map(absolute)
    if "rlnMicrographName" in df:
        df["rlnMicrographName"] = df["rlnMicrographName"].map(absolute)
    b[key] = df
    write_star(os.path.join(ext, "particles.star"), b)
    m, apix = prj.job(int(case["mask_job"])).mask()
    write_mrc(os.path.join(ext, "mask.mrc"), np.clip(np.asarray(m, np.float32), 0, 1), float(apix))
    shutil.copy2(os.path.join(case["_work"], "start.mrc"), os.path.join(ext, "start.mrc"))
    rec = dict(source=j.name, rows=int(len(df)), columns=list(df.columns), star_sha256=sha256(os.path.join(ext, "particles.star")))
    if a.check:
        k = sie.job_by_label(prj, a.check)
        if k is not None:
            u1 = set(j.particles()["uid"].tolist())
            u2 = set(k.particles()["uid"].tolist())
            rec["uid_check"] = dict(against=k.name, equal=u1 == u2, only_source=len(u1 - u2), only_other=len(u2 - u1))
    with open(os.path.join(ext, "export.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    log("export", json.dumps(rec)[:400])


# ----------------------------------------------------------------------------------------------------------- relion
BLUSH_WRAPPER = r"""#!/bin/bash
# relion_python_blush on the node's third GPU (the followers hold GPUs 0 and 1; exclusive-process GPUs), retried while
# the other half's call still holds it. Nothing else changed.
real=$(dirname $(which relion_refine))/relion_python_blush
args=(); skip=0
for a in "$@"; do
  if [ $skip = 1 ]; then skip=0; continue; fi
  if [ "$a" = "--gpu" ]; then skip=1; continue; fi
  args+=("$a")
done
args+=(--gpu "$BLUSH_GPU")
for try in $(seq 1 20); do
  out=$("$real" "${args[@]}" 2>>${BLUSH_LOG:-/dev/null}); rc=$?
  case "$out" in *success*) break;; esac
  sleep $((5 + RANDOM % 10))
done
echo "$out"
exit $rc
"""


def cmd_relion(a):
    cfg, case = load(a.config, a.case)
    ext = os.path.join(case["_work"], "ext")
    star = a.star or f"{ext}/particles.star"
    start = a.start_map or f"{ext}/start.mrc"
    mask = a.mask_file or f"{ext}/mask.mrc"
    tag = f"_{a.tag}" if a.tag else ""
    d = os.path.join(case["_work"], "relion", f"{a.arm}{tag}_s{a.seed}")
    os.makedirs(d, exist_ok=True)
    stack_gb = float(a.stack_gb)
    name = f"{a.name_prefix}{case['name']}_{a.arm}{a.tag}{a.seed}"
    scratch = os.path.join(a.scratch, name.replace(":", "_"))     # RELION reads "a:b" in an image path as a suffix
    io = "--preread_images" if stack_gb <= 16 else f"--scratch_dir {scratch}"
    ng = 3 if a.arm == "blush" else 2
    extra = {"blush": "--blush", "ss": "--external_reconstruct", "plain": "", "mask": ""}[a.arm]
    masking = "" if a.arm == "plain" else f"--solvent_mask {mask} --solvent_correct_fsc "
    env = ""
    if a.arm == "blush":
        wdir = os.path.join(cfg["work"], "rbin")
        os.makedirs(wdir, exist_ok=True)
        wf = os.path.join(wdir, "relion_python_blush")
        with open(wf, "w") as fh:
            fh.write(BLUSH_WRAPPER)
        os.chmod(wf, 0o750)
        env = f"export PATH={wdir}:$PATH BLUSH_GPU=2 BLUSH_LOG={d}/blush_retry.log"
    elif a.arm == "ss":
        with open(os.path.join(d, "job.star"), "w") as fh:     # what sidesplitter_wrapper.sh reads
            fh.write(f"fn_mask {mask}\nnr_threads 4\n")
        env = (f"export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE={cfg['sidesplitter_wrapper']} "
               f"SIDESPLITTER={cfg['sidesplitter']}")
    else:
        env = ""
    cmd = (f"mpirun --oversubscribe -np 3 relion_refine_mpi --o {d}/run --auto_refine --split_random_halves "
           f"--i {star} --ref {start} --firstiter_cc --ini_high 30 --dont_combine_weights_via_disc "
           f"{io} --pool 30 --pad 2 --ctf --particle_diameter {case['diameter']} --flatten_solvent --zero_mask "
           f"{masking}--oversampling 1 --healpix_order 2 "
           f"--auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --sym {case['sym']} "
           f"--low_resol_join_halves 40 --norm --scale --j 4 --gpu \"0:1\" --random_seed {a.seed} {extra}")
    hosts = f'#BSUB -m "{a.hosts}"\n' if a.hosts else ""      # (no --queue / --hosts: LSF's default queue, any host)
    queue = f"#BSUB -q {a.queue}\n" if a.queue else ""
    # (amendment 7) a reservation in GB (LSF_UNIT_FOR_LIMITS=GB on the cluster; per job: RESOURCE_RESERVE_PER_TASK=N)
    mem_req = f'#BSUB -R "rusage[mem={a.mem_gb}]"\n' if a.mem_gb else ""
    script = f"""#!/bin/bash
#BSUB -J {name}
{queue}#BSUB -gpu "num={ng}"
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -M {a.mem_mb}
{mem_req}{hosts}#BSUB -o {d}/lsf.out
#BSUB -e {d}/lsf.err
source {cfg['relion_env']}
{env}
unset CELERIS_DEVICE
echo "host $(hostname -s) $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\\n' ';') $(date +%F_%T)"
relion_refine --version 2>&1 | head -3
mkdir -p {scratch}
cd {d}
t0=$(date +%s)
{cmd} > {d}/stdout.txt 2> {d}/stderr.txt
rc=$?
rm -rf {scratch}
echo "END $rc $(date +%F_%T) seconds $(( $(date +%s) - t0 ))"
"""
    sf = os.path.join(d, "run.bsub")
    with open(sf, "w") as fh:
        fh.write(script)
    log("wrote", sf)
    if a.submit:
        p = subprocess.run(f"bsub < {sf}", shell=True, capture_output=True, text=True)
        log(p.stdout.strip(), p.stderr.strip())


# ---------------------------------------------------------------------------------------------------------- collect
def shell_of(box_a, res_a):
    return int(round(box_a / res_a))


def criteria_phase(m, case):
    """A1 for one phase-randomised run (measure row m)."""
    import numpy as np
    box_a = m["box"] * m["apix"]
    kc = shell_of(box_a, float(case["cut"]))
    ny = m["box"] // 2
    cm = np.asarray(m["fixed_corrected"], float)
    sig = null_sigma(m["null"])
    res = m.get("resolution_a")
    a = res is not None and res >= box_a / (kc + 2) - 1e-6
    w = cm[kc + 3:kc + 13]
    b = bool(len(w) and np.nanmean(w) <= 0.05 and np.nanmax(w) < 0.143)
    hi = int(0.95 * ny)
    sl = slice(kc + 3, hi + 1)
    over = np.sum(cm[sl] > 3 * sig[sl])
    frac = float(over) / max(1, len(cm[sl]))
    sig2 = null_sigma(m["null"], scatter=True)
    frac2 = float(np.sum(cm[sl] > 3 * sig2[sl])) / max(1, len(cm[sl]))
    return dict(k_c=kc, a=bool(a), b=b, c=frac <= 0.02, mean_10=round(float(np.nanmean(w)), 4) if len(w) else None,
                max_10=round(float(np.nanmax(w)), 4) if len(w) else None, frac_above_3sigma=round(frac, 4),
                frac_above_3sigma_scatter=round(frac2, 4), passed=bool(a and b and frac <= 0.02))


def criteria_noise(m):
    """A2 for one pure-noise run: (a) the reported resolution; (b, c) on the FSC with the high-resolution structure
    (amendment 1; truth_fsc) and, where it holds power, with the start map (start_fsc); a curve passes when both do."""
    import numpy as np
    box_a = m["box"] * m["apix"]
    ks = shell_of(box_a, float(m["res_start_a"]))
    ny = m["box"] // 2
    sig = null_sigma(m["null"])
    res = m.get("resolution_a")
    a = res is None or res >= box_a / (ks + 2) - 1e-6
    out = dict(k_s=ks, a=bool(a))
    ok = bool(a)
    for name in ("truth_fsc", "start_fsc", "truth_fsc_corrected"):
        if name not in m:
            continue
        f = np.asarray([np.nan if x is None else x for x in m[name]], float)
        w = f[ks + 3:ks + 13]
        w = w[np.isfinite(w)]
        sl = slice(ks + 3, int(0.95 * ny) + 1)
        fs, ss = f[sl], sig[sl]
        fin = np.isfinite(fs)
        frac = float(np.sum(fs[fin] > 3 * ss[fin])) / max(1, int(fin.sum()))
        s2 = null_sigma(m["null"], scatter=True)[sl]
        frac2 = float(np.sum(fs[fin] > 3 * s2[fin])) / max(1, int(fin.sum()))
        b = bool(len(w) == 0 or (np.mean(w) <= 0.05 and np.max(w) < 0.143))
        c = frac <= 0.02
        out[name] = dict(b=b, c=c, shells_measured=int(fin.sum()), mean_10=round(float(np.mean(w)), 4) if len(w) else None,
                         max_10=round(float(np.max(w)), 4) if len(w) else None, frac_above_3sigma=round(frac, 4),
                         frac_above_3sigma_scatter=round(frac2, 4))
        if name != "truth_fsc_corrected":         # (amendment 4: descriptive only)
            ok = ok and b and c
    out["passed"] = ok
    return out


def crossing(curve, box_a, thr=0.143, start=1):
    """RELION's shell rule: box_a / the last shell at or above thr before the first below (from shell `start`)."""
    c = list(curve)
    for k in range(start, len(c)):
        if c[k] is None or not math.isfinite(c[k]) or c[k] < thr:
            return round(box_a / max(k - 1, 1), 3)
    return round(box_a / (len(c) - 1), 3)


def fsc_true(t, n, kc):
    import numpy as np
    t, n = np.asarray(t, float), np.asarray(n, float)
    out = t.copy()
    sel = np.arange(len(t)) > kc
    out[sel] = (t[sel] - n[sel]) / np.maximum(1 - n[sel], 1e-6)
    return out


def floor_reading(x, y):
    """Part B's rule for arms with per-seed scores x, y (lists): D = median x - median y, F = max(2 x larger spread,
    0.004); and E1's rule (worst above best)."""
    if not x or not y:
        return None
    d = statistics.median(x) - statistics.median(y)
    sx, sy = max(x) - min(x), max(y) - min(y)
    f = max(2 * max(sx, sy), 0.004)
    e1 = "ahead" if min(x) > max(y) else "behind" if max(x) < min(y) else "within the spread"
    return dict(D=round(d, 4), floor=round(f, 4), spread_x=round(sx, 4), spread_y=round(sy, 4),
                reading="ahead" if d > f else "behind" if d < -f else "within the floor", e1_rule=e1)


def cmd_collect(a):
    from public_record import public_arguments
    cfg = load(a.config)
    record = dict(protocol="records/benchmarks/refine-noise-controls.md", arguments=public_arguments(a),
                  commit=cfg.get("commit"), prefix=PFX, cases=[])
    for case in cfg["cases"]:
        own = lambda lab: bool(lab) and lab.startswith(PFX + "_")         # noqa: E731  (this config's runs only)
        runs = {r["label"]: r for r in rows(wf(case, "runs.jsonl")) if own(r["label"])}
        meas = {r["label"]: r for r in rows(wf(case, "measure.jsonl")) if own(r["label"])}
        c = dict(case=case["name"], sym=case["sym"], cut_a=case["cut"], d_a=case.get("d"), runs={}, partA={}, partB={})
        for lab, r in runs.items():
            c["runs"][lab] = {k: v for k, v in r.items() if k not in ("host",)}
        seed0 = 1 if case["kind"] == "e1" else 0
        tags = sorted({r["label"].split("_")[3] for r in meas.values() if r["label"].count("_") == 4})
        arms_all = list(ARMS) + [f"on_{t}" for t in tags]
        if case["kind"] == "lr" and label("on", "noise", 1, "map") in meas:
            arms_all.append("onmap")            # amendment 7: Refine3D defaults from the start map alone
        for arm in arms_all:
            def lab_of(cond):
                if arm == "onmap":
                    return label("on", cond, 1, "map")
                if "_" not in arm:
                    return label(arm, cond, seed0)
                b, t = arm.split("_", 1)
                return label(b, cond, seed0).replace(f"_s{seed0}", f"_{t}_s{seed0}")
            t, p, nz = (meas.get(lab_of(cond)) for cond in ("orig", "phase", "noise"))
            ent = {}
            if arm == "onmap":
                t = p = None                    # the map-alone arm has a pure-noise run only
            if p:
                ent["phase"] = criteria_phase(p, case)
                ent["phase"]["resolution_a"] = p.get("resolution_a")
                if t:
                    box_a = t["box"] * t["apix"]
                    ft = fsc_true(t["fixed_plain"], p["fixed_plain"], ent["phase"]["k_c"])
                    dt = t.get("resolution_a")
                    dtr = crossing(ft, box_a)
                    ent["fsc_true"] = dict(d_t=dt, d_true=dtr, inflation_a=None if dt is None else round(dtr - dt, 3),
                                           inflation_shells=None if dt is None else round(box_a / dt - box_a / dtr, 1),
                                           curve=[round(float(x), 4) for x in ft])
            if nz:
                ent["noise"] = criteria_noise(nz)
                ent["noise"].update(resolution_a=nz.get("resolution_a"), res_start_a=nz.get("res_start_a"),
                                    validation=nz.get("validation"), shared_reference_a=nz.get("shared_reference_a"))
            for cond, m in (("orig", t), ("phase", p), ("noise", nz)):
                if m and m.get("relion_postprocess") and m["relion_postprocess"].get("res_a"):
                    box_a = m["box"] * m["apix"]
                    rc = crossing(m["fixed_corrected"], box_a)
                    rp = m["relion_postprocess"]["res_a"]
                    ent.setdefault("a3", {})[cond] = dict(celeris_a=rc, relion_a=rp, shells=round(box_a / rc - box_a / rp, 1),
                                                          within_one_shell=abs(box_a / rc - box_a / rp) <= 1.0 + 1e-6)
            if ent:
                c["partA"][arm] = ent
        if case["kind"] == "lr":
            sc = {r["label"]: r for r in rows(wf(case, "scores.jsonl"))}
            rf = {r["label"]: r for r in rows(wf(case, "scores_refit.jsonl"))}
            ext = rows(wf(case, "scores_ext.jsonl"))
            b1 = "_".join(f"{float(x):g}" for x in case["bands"][0].split(","))
            b2 = "_".join(f"{float(x):g}" for x in case["bands"][1].split(","))
            keys = dict(band1=f"mm_{b1}", band2=f"mm_{b2}", band1_common_mask=f"cm_{b1}", mm_fsc05_a="mm_fsc05_a",
                        half_cm_143_a="half_cm_143_a", band1_refit=f"refit_mm_{b1}")
            tab = {}
            for lab, r in sc.items():
                if lab and lab.startswith((PFX + "_", "lrh_", "lrr_", "lrb_")) and "_phase_" not in lab \
                        and "_noise_" not in lab:
                    arm, seed = lab.rsplit("_s", 1)
                    rr = dict(r, **{k: v for k, v in rf.get(lab, {}).items() if k.startswith("refit_")})
                    tab.setdefault(arm, {})[seed] = {k: rr.get(v) for k, v in keys.items()}
            for r in ext:
                tab.setdefault(r["program"], {})[str(r["seed"])] = dict(
                    {k: r.get(v) for k, v in keys.items()}, alignment=r.get("alignment"),
                    resolution_own_a=r.get("resolution_own_a"))
            c["partB"]["scores"] = tab
            v = lambda k, m="band1": [x[m] for x in tab.get(k, {}).values() if x.get(m) is not None]   # noqa: E731
            P = PFX
            pairs = [(f"{P}_onmap", "NU"), (f"{P}_onmap", "Blush"), (f"{P}_onmap", "SIDESPLITTER"),
                     (f"{P}_onmap", f"{P}_offmap"), (f"{P}_on", f"{P}_off"), (f"{P}_on", f"{P}_onmap"),
                     ("NU", f"{P}_offmap"), ("Blush", f"{P}_offmap"), ("SIDESPLITTER", f"{P}_offmap"),
                     ("lrh_on", "lrh_off"), ("lrr_on", "lrr_off"), ("lrb_on", "lrb_off")]
            c["partB"]["readings"] = {f"{x} vs {y}": floor_reading(v(x), v(y)) for x, y in pairs}
            c["partB"]["readings_refit"] = {f"{x} vs {y}": floor_reading(v(x, "band1_refit"), v(y, "band1_refit"))
                                            for x, y in pairs[:9]}
        others = {}         # other programs' pure-noise runs (amendments 5 and 7) with the A2 criteria
        for r in rows(wf(case, "measure_ext.jsonl")):
            others[r["label"]] = dict(program=r["program"], seed=r["seed"], resolution_own_a=r.get("resolution_a"),
                                      res_start_a=r.get("res_start_a"),
                                      celeris_corrected_143_a=r.get("celeris_corrected_143_a"),
                                      relion_postprocess_a=(r.get("relion_postprocess") or {}).get("res_a"),
                                      criteria=criteria_noise(r), box_a=round(r["box"] * r["apix"], 2))
        if others:
            c["noise_other_programs"] = others
        record["cases"].append(c)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1, default=float)
    log("record", a.out)


def cmd_tables(a):
    """Markdown tables of a collected record (part A per arm and set; part B per set and arm)."""
    rec = json.load(open(a.record))
    f = lambda x, d=4: "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))   # noqa: E731
    yn = lambda b: "-" if b is None else ("pass" if b else "FAIL")                                # noqa: E731
    out = ["### A1 noise substitution (phase-randomised past c)", "",
           "| Case | Arm | c (Å) | reported (Å) | (a) | (b) mean / max, shells k_c+3..+12 | (c) share > 3 sigma | "
           "d_t (Å) | d_true (Å) | inflation (Å, shells) | A1 |", "|---|---|--:|--:|---|---|--:|--:|--:|---|---|"]
    for c in rec["cases"]:
        for arm, e in c["partA"].items():
            p = e.get("phase")
            if not p:
                continue
            t = e.get("fsc_true") or {}
            out.append(f"| {c['case']} | {arm} | {c['cut_a']} | {f(p.get('resolution_a'), 2)} | {yn(p['a'])} | "
                       f"{f(p.get('mean_10'), 3)} / {f(p.get('max_10'), 3)} {yn(p['b'])} | "
                       f"{f(p.get('frac_above_3sigma'), 3)} ({f(p.get('frac_above_3sigma_scatter'), 3)}) {yn(p['c'])} | "
                       f"{f(t.get('d_t'), 2)} | {f(t.get('d_true'), 2)} | {f(t.get('inflation_a'), 2)}, "
                       f"{f(t.get('inflation_shells'), 1)} | {yn(p['passed'])} |")
    out += ["", "### A2 pure noise", "",
            "| Case | Arm | res_start (Å) | reported (Å) | (a) | vs structure: mean / max (b), share > 3 sigma (c) | "
            "vs start map: shells, mean / max (b), (c) | vs structure, mask-corrected (descriptive) | half-set record | A2 |",
            "|---|---|--:|--:|---|---|---|---|---|---|"]
    for c in rec["cases"]:
        for arm, e in c["partA"].items():
            n = e.get("noise")
            if not n:
                continue
            tr, st, tc = n.get("truth_fsc") or {}, n.get("start_fsc") or {}, n.get("truth_fsc_corrected") or {}
            out.append(f"| {c['case']} | {arm} | {f(n.get('res_start_a'), 2)} | {f(n.get('resolution_a'), 2)} | {yn(n['a'])} | "
                       f"{f(tr.get('mean_10'), 3)} / {f(tr.get('max_10'), 3)} {yn(tr.get('b'))}, "
                       f"{f(tr.get('frac_above_3sigma'), 3)} {yn(tr.get('c'))} | {st.get('shells_measured', '-')}, "
                       f"{f(st.get('mean_10'), 3)} / {f(st.get('max_10'), 3)} {yn(st.get('b'))}, {yn(st.get('c'))} | "
                       f"{f(tc.get('mean_10'), 3)} / {f(tc.get('max_10'), 3)}, {f(tc.get('frac_above_3sigma'), 3)} | "
                       f"{n.get('validation')} ({f(n.get('shared_reference_a'), 1)} Å) | {yn(n['passed'])} |")
    out += ["", "### A3 corrected masked FSC 0.143 in the fixed mask: Celeris against relion_postprocess", "",
            "| Case | Arm | Condition | Celeris (Å) | relion_postprocess (Å) | difference (shells) |", "|---|---|---|--:|--:|--:|"]
    for c in rec["cases"]:
        for arm, e in c["partA"].items():
            for cond, x in (e.get("a3") or {}).items():
                out.append(f"| {c['case']} | {arm} | {cond} | {f(x['celeris_a'], 2)} | {f(x['relion_a'], 2)} | "
                           f"{f(x['shells'], 1)}{'' if x['within_one_shell'] else ' (> 1)'} |")
    out += ["", "### B band-1 map-model FSC (model mask, fixed placement): median [min - max] over seeds", ""]
    P = rec.get("prefix", "rc")
    arms = [f"{P}_on", f"{P}_off", f"{P}_onmap", f"{P}_offmap", "NU", "Blush", "SIDESPLITTER", "lrh_on", "lrh_off",
            "lrr_on", "lrr_off", "lrb_on", "lrb_off"]
    out += ["| Case | " + " | ".join(arms) + " |", "|---|" + "--:|" * len(arms)]
    for c in rec["cases"]:
        sc = (c.get("partB") or {}).get("scores")
        if not sc:
            continue
        cells = []
        for arm in arms:
            v = [x["band1"] for x in sc.get(arm, {}).values() if x.get("band1") is not None]
            cells.append("-" if not v else f"{statistics.median(v):.3f} [{min(v):.3f}-{max(v):.3f}] n{len(v)}")
        out.append(f"| {c['case']} | " + " | ".join(cells) + " |")
    out += ["", "### B readings (floor max(2 x larger spread, 0.004); E1 rule beside)", "",
            "| Case | Pair | D | floor | reading | E1 rule | per-map placement |", "|---|---|--:|--:|---|---|---|"]
    for c in rec["cases"]:
        r = (c.get("partB") or {}).get("readings") or {}
        rr = (c.get("partB") or {}).get("readings_refit") or {}
        for k, x in r.items():
            if x:
                y = rr.get(k)
                out.append(f"| {c['case']} | {k} | {x['D']:+.4f} | {x['floor']:.4f} | {x['reading']} | {x['e1_rule']} | "
                           f"{'-' if not y else y['reading'] + f' ({y[chr(68)]:+.4f})'} |")
    out += ["", "### Other programs on the pure-noise stacks (amendments 5 and 7)", "",
            "| Case | Program | res_start (Å) | own (Å) | Celeris corrected (Å) | relion_postprocess (Å) | (a) | "
            "vs structure: mean / max (b), (c) | vs structure, mask-corrected | A2 |", "|---|---|--:|--:|--:|--:|---|---|---|---|"]
    for c in rec["cases"]:
        for lab, x in (c.get("noise_other_programs") or {}).items():
            n = x["criteria"]
            tr, tc = n.get("truth_fsc") or {}, n.get("truth_fsc_corrected") or {}
            out.append(f"| {c['case']} | {x['program']} s{x['seed']} | {f(x.get('res_start_a'), 1)} | "
                       f"{f(x.get('resolution_own_a'), 2)} | {f(x.get('celeris_corrected_143_a'), 2)} | "
                       f"{f(x.get('relion_postprocess_a'), 2)} | {yn(n['a'])} | {f(tr.get('mean_10'), 3)} / "
                       f"{f(tr.get('max_10'), 3)} {yn(tr.get('b'))}, {f(tr.get('frac_above_3sigma'), 3)} "
                       f"{yn(tr.get('c'))} | {f(tc.get('mean_10'), 3)} / {f(tc.get('max_10'), 3)} | {yn(n['passed'])} |")
    txt = "\n".join(out) + "\n"
    if a.out:
        open(a.out, "w").write(txt)
    print(txt)


# --------------------------------------------------------------------------------------------------------------- cs
CS_ACTIVE = ("queued", "launched", "started", "running", "waiting")


def cmd_cs(a):
    """cryoSPARC NU refinement of the plan's items on the workstation: imports once per set, then one refinement at
    a time on a free GPU held in the machine's GPU ledger, only while fewer than `max_active` cryoSPARC jobs are
    queued or running on the whole instance (every project, every user) and the host has min_mem_gb available."""
    from cryosparc.tools import CryoSPARC
    cfg = json.load(open(a.config))
    plan = json.load(open(a.plan))
    c = CryoSPARC(cfg["login"]["base_url"])
    P, W = cfg["project"], cfg["workspace"]
    rowsf = cfg["rows"]

    def done(kind, key):
        for r in rows(rowsf):
            if r.get("step") == kind and r.get("key") == key and r.get("status") == "completed":
                return r["job"]
        return None

    def active():
        return [(j.project_uid, j.uid, j.status) for j in c.api.jobs.find(status=list(CS_ACTIVE))]

    def mem_gb():
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 1e6
        return 0.0

    def gpu_free(u):
        out = subprocess.run(["nvidia-smi", "-i", str(u), "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        return not out.strip()

    def hold_slot(u):
        """The GPU's slot in the machine's GPU ledger, held by a child process (the Celeris environment) until killed."""
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CELERIS_GPU_LOCKS="on", PYTHONPATH=a.ledger_pythonpath)
        h = subprocess.Popen([a.ledger_python, os.path.abspath(__file__), "hold", u], env=env, stdout=subprocess.PIPE,
                             text=True)
        line = h.stdout.readline()
        if "HOLDING" not in line:
            h.kill()
            log("ledger: not held", u, line.strip())
            return None
        return h

    def wait_slot():
        while True:
            act = active()
            if len(act) < a.max_active and mem_gb() >= a.min_mem_gb:
                return act
            log("waiting:", len(act), "cryoSPARC jobs active", act, f"MemAvailable {mem_gb():.0f} GB")
            time.sleep(60)

    import threading
    lock = threading.Lock()
    imports = {}
    for it in plan:                                 # imports first, one per star / start map
        if any(r.get("id") == it["id"] and r.get("final") for r in rows(rowsf)):
            continue
        for kind, key, params, title in (
                ("import_particles", it["star"], dict(particle_meta_path=it["star"], particle_blob_path=it["blobs"],
                                                      psize_A=float(it["psize"])), f"rc import {it['set']}"),
                ("import_volumes", it["volume"], dict(volume_blob_path=it["volume"], volume_psize=float(it["psize"])),
                 f"rc start {it['set']}")):
            uid = done(kind, key)
            if uid is None:
                wait_slot()
                j = c.create_job(P, W, kind, params=params, title=title)
                j.queue(cfg.get("lane", "default"))
                j.wait_for_done()
                j.refresh()
                append(rowsf, dict(step=kind, key=key, job=j.uid, status=j.model.status, t=time.strftime("%F %T")))
                if j.model.status != "completed":
                    raise SystemExit(f"import failed {kind} {key} {j.uid}")
                uid = j.uid
            imports[(kind, key)] = uid
    todo = [it for it in plan if not any(r.get("id") == it["id"] and r.get("final") for r in rows(rowsf))]
    log(len(todo), "NU refinements to run")
    busy = set()

    def worker():
        while True:
            with lock:
                if not todo:
                    return
                it = todo.pop(0)
            pj = imports[("import_particles", it["star"])]
            vj = imports[("import_volumes", it["volume"])]
            for attempt in (1, 2):
                while True:                         # a free GPU and an instance slot, decided under the lock
                    with lock:
                        act = active()
                        ok = len(act) < a.max_active and mem_gb() >= a.min_mem_gb
                        slot = hold = None
                        if ok:
                            for s_, u in zip(a.slots, a.uuids):
                                if u not in busy and gpu_free(u):
                                    hold = hold_slot(u) if a.ledger_python else True
                                    if hold is not None:
                                        slot = s_
                                        busy.add(u)
                                        break
                        if slot is not None:
                            j = c.create_job(P, W, it.get("type", "nonuniform_refine_new"),
                                             connections={"particles": (pj, "imported_particles"),
                                                          "volume": (vj, "imported_volume_1")},
                                             params=dict(refine_symmetry=it["sym"], random_seed=int(it["seed"])),
                                             title=it["id"])
                            t0 = time.time()
                            j.queue(hostname=cfg["hostname"], gpus=[int(slot)])
                            append(rowsf, dict(id=it["id"], step="queued", job=j.uid, slot=slot, active_before=act,
                                               t=time.strftime("%F %T")))
                            break
                    log("waiting:", len(act), "cryoSPARC jobs active", act, f"MemAvailable {mem_gb():.0f} GB")
                    time.sleep(60)
                u = a.uuids[a.slots.index(slot)]
                try:
                    j.wait_for_done()
                    j.refresh()
                finally:
                    if hold is not True:
                        hold.kill()
                    busy.discard(u)
                m = j.model
                st = m.status
                append(rowsf, dict(id=it["id"], set=it["set"], seed=it["seed"], job=j.uid, status=st, slot=slot,
                                   gpu_uuid=u, wall_s=round(time.time() - t0, 1), started_at=str(m.started_at),
                                   completed_at=str(m.completed_at), version=cfg.get("version"),
                                   final=st == "completed" or attempt == 2, attempt=attempt, t=time.strftime("%F %T")))
                log("NU", it["id"], j.uid, st)
                if st == "completed":
                    break

    th = [threading.Thread(target=worker) for _ in range(a.workers)]
    for t in th:
        t.start()
        time.sleep(90)                              # (the first job shows as active before the next one decides)
    for t in th:
        t.join()
    log("CS_DONE")


def cmd_hold(a):
    """Hold one GPU's slot of the machine's GPU ledger until killed (prints HOLDING, or BUSY and exits 3)."""
    from celeris import gpulock
    try:
        h = gpulock.process_hold(uuids=[a.uuid], label="refine-controls cryoSPARC NU", limit=1, timeout=30,
                                 log=lambda *x: None)
    except Exception as e:      # noqa: BLE001
        print("BUSY", type(e).__name__, str(e)[:200], flush=True)
        sys.exit(3)
    if h is None:
        print("BUSY ledger off", flush=True)
        sys.exit(3)
    print("HOLDING", a.uuid, flush=True)
    while True:
        time.sleep(3600)


# ------------------------------------------------------------------------------------------------- amendment 7 helpers
def cmd_noisestar(a):
    """(amendment 7) The other programs' star of an H case on its pure-noise stacks: ext/particles.star (amendment 3's
    rows for H3 / H4) with every image path mapped to the replaced stack (stacks_noise/mapping.json)."""
    from celeris.star import read_star, write_star
    _, case = load(a.config, a.case)
    ext = os.path.join(case["_work"], "ext")
    out = os.path.join(ext, "particles_noise.star")
    with open(os.path.join(case["_work"], "stacks_noise", "mapping.json"), encoding="utf-8") as fh:
        mp = json.load(fh)["stacks"]
    real = {os.path.realpath(k): v for k, v in mp.items()}
    base = {}
    for k, v in mp.items():
        base.setdefault(os.path.basename(k), []).append(v)
    b = read_star(os.path.join(ext, "particles.star"))
    key = next(k for k in b if "rlnImageName" in b[k].columns)
    miss = set()

    def repl(v):
        i, f = v.split("@", 1)
        d = mp.get(f) or real.get(os.path.realpath(f))
        if d is None and len(base.get(os.path.basename(f), [])) == 1:
            d = base[os.path.basename(f)][0]
        if d is None:
            miss.add(f)
            return v
        return f"{i}@{d}"
    b[key]["rlnImageName"] = b[key]["rlnImageName"].map(repl)
    if miss:
        raise SystemExit(f"{len(miss)} stack files without a replaced copy, e.g. {sorted(miss)[:3]}")
    write_star(out, b)
    rec = dict(rows=int(len(b[key])), star=out, star_sha256=sha256(out))
    with open(os.path.join(ext, "noise_star.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    log("noise star", json.dumps(rec))


def relion_maps(d):
    """Half maps and own resolution of a finished RELION auto-refine in folder d (None if not finished)."""
    from celeris.star import read_star
    h1, h2, ms = (os.path.join(d, f) for f in ("run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc",
                                               "run_model.star"))
    if not all(os.path.exists(f) for f in (h1, h2, ms)):
        return None
    g = read_star(ms)["model_general"]
    v = g["rlnCurrentResolution"]
    res = float(v.iloc[0]) if hasattr(v, "iloc") else float(v)
    return h1, h2, res


def cmd_extrelion(a):
    """(amendment 7) Score (part B: scoreext) or measure (pure noise: measureext) a finished RELION run's half maps,
    with its own final resolution (run_model.star)."""
    got = relion_maps(a.dir)
    if got is None:
        raise SystemExit(f"{a.dir}: not finished (no final half maps / run_model.star)")
    h1, h2, res = got
    ns = SimpleNamespace(config=a.config, case=a.case, program=a.program, seed=a.seed, h1=h1, h2=h2, apix=0.0,
                         resolution=res, label=a.label, res_start=a.res_start)
    (cmd_measureext if a.what == "measure" else cmd_scoreext)(ns)


# ------------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stacks")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--mode", choices=("phase", "noise"), required=True)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--batch", type=int, default=512)
    p = sub.add_parser("copy")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--mode", choices=("phase", "noise"), required=True)
    p = sub.add_parser("startmap")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--cond", choices=("orig", "phase", "noise"), default="orig")
    p = sub.add_parser("noisestar")
    p.add_argument("config")
    p.add_argument("case")
    p = sub.add_parser("extrelion")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--dir", required=True)
    p.add_argument("--what", choices=("score", "measure"), required=True)
    p.add_argument("--program", required=True)
    p.add_argument("--seed", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--res-start", type=float, default=30.0)
    p = sub.add_parser("refine")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--arm", choices=tuple(ARMS), required=True)
    p.add_argument("--cond", choices=("orig", "phase", "noise"), default="orig")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", choices=("poses", "map"), default="poses")
    p.add_argument("--extra", default="", help="JSON of further settings (the protocol's conditional arms only)")
    p.add_argument("--tag", default="", help="label tag of a conditional arm (with --extra)")
    p = sub.add_parser("measure")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--relion-env", default="")
    p.add_argument("--again", action="store_true")
    p = sub.add_parser("measureext")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--label", required=True)
    p.add_argument("--program", required=True)
    p.add_argument("--seed", required=True)
    p.add_argument("--h1", required=True)
    p.add_argument("--h2", required=True)
    p.add_argument("--apix", type=float, default=0.0)
    p.add_argument("--resolution", type=float, default=0.0)
    p.add_argument("--res-start", type=float, default=30.0)
    p = sub.add_parser("score")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--labels", nargs="+", required=True)
    p = sub.add_parser("refit")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--labels", nargs="+", required=True)
    p = sub.add_parser("scoreext")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--program", required=True)
    p.add_argument("--seed", required=True)
    p.add_argument("--h1", required=True)
    p.add_argument("--h2", required=True)
    p.add_argument("--apix", type=float, default=0.0)
    p.add_argument("--resolution", type=float, default=0.0)
    p = sub.add_parser("export")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--source", default="")
    p.add_argument("--check", default="")
    p = sub.add_parser("relion")
    p.add_argument("config")
    p.add_argument("case")
    p.add_argument("--arm", choices=("blush", "ss", "plain", "mask"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--star", default="")
    p.add_argument("--start-map", default="")
    p.add_argument("--mask-file", default="")
    p.add_argument("--tag", default="", help="e.g. noise: the amendment-5 arms on pure-noise stacks")
    p.add_argument("--stack-gb", type=float, required=True, help="the stacks' size as float32 (GB)")
    p.add_argument("--scratch", default="/tmp/rc_scratch")
    p.add_argument("--mem-mb", type=int, default=120000, help="-M (the cluster reads it in GB)")
    p.add_argument("--mem-gb", type=int, default=0, help="rusage[mem] reservation in GB (0: none)")
    p.add_argument("--name-prefix", default="rc_", help="LSF job name prefix")
    p.add_argument("--queue", default="", help="LSF queue of the job (-q); empty: the cluster's default queue")
    p.add_argument("--hosts", default="", help="LSF hosts the job may run on (-m, space-separated); empty: any host")
    p.add_argument("--submit", action="store_true")
    p = sub.add_parser("cs")
    p.add_argument("config")
    p.add_argument("plan")
    p.add_argument("--slots", type=int, nargs="+", required=True, help="cryoSPARC GPU numbers (CUDA order)")
    p.add_argument("--uuids", nargs="+", required=True, help="their nvidia-smi UUIDs, same order")
    p.add_argument("--ledger-python", default="", help="python of a Celeris environment: hold each GPU's ledger slot")
    p.add_argument("--ledger-pythonpath", default="")
    p.add_argument("--max-active", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--min-mem-gb", type=float, default=40.0)
    p = sub.add_parser("tables")
    p.add_argument("record")
    p.add_argument("--out", default="")
    p = sub.add_parser("hold")
    p.add_argument("uuid")
    p = sub.add_parser("collect")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(stacks=cmd_stacks, copy=cmd_copy, startmap=cmd_startmap, refine=cmd_refine, measure=cmd_measure,
         score=cmd_score, refit=cmd_refit, scoreext=cmd_scoreext, export=cmd_export, relion=cmd_relion, cs=cmd_cs,
         hold=cmd_hold, tables=cmd_tables, measureext=cmd_measureext, noisestar=cmd_noisestar,
         extrelion=cmd_extrelion, collect=cmd_collect)[a.cmd](a)


if __name__ == "__main__":
    main()
